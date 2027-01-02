// SPDX-License-Identifier: MIT
// Dynamic per-system WASM loader & Hybrid ABI bridge aligned 100% with crates/core/wasm-abi:
// - Control/metadata plane via wasm-bindgen (`export_wasm_machine!` class)
// - Hot per-frame data plane via Raw Linear Memory pointer views with `memory_epoch` growth tracking
// - Sync BlockStorage host callbacks (`host_block_read` / `host_block_write` / `host_block_flush`)
// - Graceful fallback to built-in interactive MockCore when /wasm/wasmulator-<system>.wasm is absent.

import {
  cloneGbDmgPalette,
  packGbDmgPaletteRgb12,
  resolveAmigaNativeFps,
  resolveAtariNativeFps,
  resolveC64NativeFps,
  resolveColecoNativeFps,
  resolveDcNativeFps,
  resolveGbDmgPalette,
  resolveMcdNativeFps,
  resolveNeoGeoNativeFps,
  resolveSaturnNativeFps,
  resolveSega32xNativeFps,
} from "../renderer/calibration.js";
import {
  inspectLynxMediaHeader,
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
import { parseLynxEffectiveOrientationFromVideoOptionsJson } from "../worker/lynx-control.js";
import { INPUT_FRAME_BYTES } from "./input-frame.js";
import {
  amigaProfileDisplayName,
  atariProfileDisplayName,
  c64ProfileDisplayName,
  colecoProfileDisplayName,
  createSystemDescriptor,
  dosProfileDisplayName,
  fmtownsProfileDisplayName,
  lynxProfileDisplayName,
  MockCore,
  msxProfileDisplayName,
  pc88ProfileDisplayName,
  pc98ProfileDisplayName,
  smsProfileDisplayName,
  x68kProfileDisplayName,
} from "./mock-core.js";
import {
  AMIGA_MEDIA_SLOT,
  ATARI_MEDIA_SLOT,
  C64_MEDIA_SLOT,
  COLECO_MEDIA_SLOT,
  createZeroRumbleState,
  CPS_MEDIA_SLOT,
  DC_MEDIA_SLOT,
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
  DOS_FPS_60,
  DOS_FPS_VGA_70,
  DOS_MEDIA_SLOT,
  DOS_RAM_MAX_MB,
  DOS_RAM_MIN_MB,
  FMTOWNS_MEDIA_SLOT,
  FMTOWNS_RAM_MAX_MB,
  FMTOWNS_RAM_MIN_MB,
  GB_DMG_PALETTE_CLASSIC_OLIVE,
  GB_MEDIA_SLOT,
  GBA_MEDIA_SLOT,
  LYNX_MEDIA_SLOT,
  MCD_MEDIA_SLOT,
  MD_MEDIA_SLOT,
  MD_NTSC_FPS,
  MD_PAL_FPS,
  MD_REGION_CODE,
  N64_MEDIA_SLOT,
  N64_NTSC_FPS,
  N64_PAL_FPS,
  NDS_MEDIA_SLOT,
  NEOGEO_MEDIA_SLOT,
  NGP_MEDIA_SLOT,
  normalizeRumbleState,
  PC88_FPS_15KHZ,
  PC88_FPS_24KHZ,
  PC88_MEDIA_SLOT,
  PC98_DISPLAY_HEIGHT_31K,
  PC98_FPS_24KHZ,
  PC98_FPS_31KHZ,
  PC98_MEDIA_SLOT,
  PCE_MEDIA_SLOT,
  PSP_MEDIA_SLOT,
  PSX_MEDIA_SLOT,
  PSX_NTSC_FPS,
  PSX_PAL_FPS,
  SATURN_MEDIA_SLOT,
  SEGA32X_MEDIA_SLOT,
  SMS_FM_MODE_CODE,
  SMS_MEDIA_SLOT,
  SMS_NTSC_FPS,
  SMS_PAL_FPS,
  SMS_PROFILE_CODE,
  smsFmModeFromCode,
  SNES_MEDIA_SLOT,
  SNES_NTSC_FPS,
  SNES_PAL_FPS,
  VB_MEDIA_SLOT,
  WS_MEDIA_SLOT,
  X68K_MEDIA_SLOT,
  X68K_RAM_MAX_MB,
  X68K_RAM_MIN_MB,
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
  type Dc3dScale,
  type DcCableKind,
  type DcMaplePorts,
  type DcMapleSlotKind,
  type DcRegion,
  type DcRuntimeConfig,
  type DcVideoOptions,
  type DisplayDescriptor,
  type DosCowStats,
  type DosJitStats,
  type DosMachineProfile,
  type DosRuntimeConfig,
  type FirmwareSlotDescriptor,
  type FmTownsCowStats,
  type FmTownsJitStats,
  type FmTownsMachineProfile,
  type FmTownsRuntimeConfig,
  type FmTownsScanlineMode,
  type FrameRunSummary,
  type FrameStats,
  type GbDmgPaletteColors,
  type GbDmgPalettePreset,
  type GbHardwareProfile,
  type GbaVideoOptions,
  type InputPortDescriptor,
  type KeyboardLayoutId,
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
  type MediaSlotDescriptor,
  type MsxExpansionAudioConfig,
  type MsxMachineProfile,
  type MsxProfileConfig,
  type MsxRegion,
  type N64ControllerPaks,
  type N64PakKind,
  type N64RdpMode,
  type N64Region,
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
  type RewindStats,
  type RumblePair,
  type RumbleState,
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
  type SmsFmMode,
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

export interface SyncBlockStorageHost {
  read(slotId: number, offset: number, out: Uint8Array): number;
  write(slotId: number, offset: number, data: Uint8Array): number;
  size(slotId: number): number;
  flush?(slotId: number): number;
}

/**
 * Exact `wasm-bindgen` Hybrid ABI instance contract generated by
 * `wasmulator_wasm_bridge::export_wasm_machine!`.
 */
export interface WasmBridgeMachineInstance {
  descriptor_json(): string;
  hot_buffer_layout_json(): string;
  memory_epoch(): number;
  input_buffer_ptr(): number;
  input_buffer_len(): number;
  video_buffer_ptr(displayId: number): number;
  video_buffer_len(displayId: number): number;
  video_width(displayId: number): number;
  video_height(displayId: number): number;
  video_format(displayId: number): number;
  video_field(displayId: number): number;
  audio_buffer_ptr(): number;
  audio_buffer_capacity_samples(): number;
  audio_samples_written(): number;
  gpu_cmd_buffer_ptr(): number;
  gpu_cmd_buffer_len(): number;
  block_io_buffer_ptr(): number;
  block_io_buffer_len(): number;
  set_audio_sample_rate_hz(sampleRateHz: number): void;
  frame_number(): bigint | number;
  persistent_dirty(): boolean;
  last_frame_rumble?(port: number): number;
  last_frame_summary_json?(): string;
  run_frame(drcFillRatio: number, presentVideo: boolean): number;
  reset(hard: boolean): void;
  mount_media(slotId: number, bytes: Uint8Array, writable: boolean): void;
  eject_media(slotId: number): void;
  mount_firmware(slotId: string, bytes: Uint8Array): void;
  clear_firmware?(slotId: string): void;
  flush_persistent_storage(): void;
  save_state(compress: boolean): Uint8Array;
  load_state(bytes: Uint8Array, verifyFingerprint: boolean): void;
  add_cheat(name: string, code: string): number;
  remove_cheat(id: number): boolean;
  set_cheat_enabled(id: number, enabled: boolean): boolean;
  clear_cheats(): void;
  cheats_json(): string;
  set_rewind_config(enabled: boolean, maxMb: number, stride: number): void;
  rewind_frames(count: number): bigint | number;
  rewind_memory_bytes(): number;
  start_movie_recording(embedInitialState: boolean): void;
  stop_movie_recording(): Uint8Array;
  load_movie(bytes: Uint8Array): bigint | number;
  stop_movie_playback(): void;
  debug_memory_regions_json(): string;
  debug_read_memory(regionId: number, offset: number, len: number): Uint8Array;
  debug_write_memory(regionId: number, offset: number, data: Uint8Array): number;
  set_palette?(rgb192: Uint8Array): void;
  set_region?(region: string | number): void;
  set_pad_mode?(sixButton: boolean): void;
  set_profile?(profile: number): void;
  set_msx_profile?(profile: string, region: string): void;
  set_pc88_profile?(profile: string, mode: string, scanlines200: boolean): void;
  pc88_disk_count?(slotId: number): number;
  pc88_current_disk?(slotId: number): number;
  pc88_select_disk?(slotId: number, diskIndex: number): void;
  pc88_disk_names_json?(slotId: number): string;
  pc88_media_slot_dirty?(slotId: number): boolean;
  set_pc98_profile?(profile: string, soundBoard: string, scanlines24k: boolean): void;
  pc98_disk_count?(slotId: number): number;
  pc98_current_disk?(slotId: number): number;
  pc98_select_disk?(slotId: number, diskIndex: number): void;
  pc98_disk_names_json?(slotId: number): string;
  pc98_media_slot_dirty?(slotId: number): boolean;
  import_cow_overlay?(slotId: number, overlayBytes: Uint8Array): void;
  export_cow_overlay?(slotId: number): Uint8Array;
  pc98_cow_stats_json?(): string;
  pc98_jit_stats_json?(): string;
  set_expansion_audio?(msxAudio: boolean, moonsound: boolean): void;
  set_snes_video_options?(pseudoHiresBlend: boolean, deinterlace: string): void;
  set_snes_mouse_port?(port: number): void;
  set_nds_3d_scale?(scale: number): void;
  set_psp_3d_scale?(scale: number): void;
  set_gb_profile?(profile: string): void;
  set_gb_dmg_palette?(rgb12: Uint8Array): void;
  set_gb_color_correction?(enabled: boolean): void;
  set_pce_profile?(profile: string): void;
  set_pce_video_options?(colorSpace: string, spriteLimit: boolean): void;
  set_pce_pad_mode?(mode: string, turboI: boolean, turboII: boolean): void;
  set_x68k_profile?(profile: string): void;
  set_x68k_ram_mb?(ramMb: number): void;
  set_x68k_video_options?(
    textEnabled: boolean,
    gvramEnabled: boolean,
    spritesEnabled: boolean,
    bgEnabled: boolean,
    extendedSpriteLimit: boolean,
  ): void;
  set_n64_rsp_mode?(mode: string): void;
  set_n64_rdp_mode?(mode: string): void;
  set_n64_expansion_pak?(enabled: boolean): void;
  set_n64_video_options?(
    scale: number,
    viAaDivot: boolean,
    viGamma: boolean,
    widescreen16x9: boolean,
  ): void;
  set_n64_controller_pak?(port: number, pak: string): void;
  set_n64_config?(
    rspMode: string,
    rdpMode: string,
    expansionPak: boolean,
    scale: number,
    viAaDivot: boolean,
    viGamma: boolean,
    widescreen16x9: boolean,
  ): void;
  set_dc_cable?(cable: string): void;
  set_dc_video_options?(
    scale: number,
    oitEnabled: boolean,
    modifierVolumes: boolean,
    widescreen16x9: boolean,
    showVmuLcd: boolean,
  ): void;
  set_dc_maple_port?(port: number, slot: string): void;
  set_dc_config?(
    region: string,
    cable: string,
    scale: number,
    oitEnabled: boolean,
    modifierVolumes: boolean,
    widescreen16x9: boolean,
    showVmuLcd: boolean,
  ): void;
  set_saturn_cart_slot?(cartSlot: string): void;
  set_saturn_pad_mode?(padMode: string): void;
  set_saturn_video_options?(
    scale: number,
    meshSmoothAlpha: boolean,
    deinterlaceBob: boolean,
  ): void;
  set_saturn_config?(
    region: string,
    cartSlot: string,
    padMode: string,
    scale: number,
    meshSmoothAlpha: boolean,
    deinterlaceBob: boolean,
    useWasmJit: boolean,
  ): void;
  set_use_wasm_jit?(enabled: boolean): void;
  set_32x_video_options?(compositeBlend: boolean): void;
  set_32x_config?(
    region: string,
    sixButton: boolean,
    compositeBlend: boolean,
    useWasmJit: boolean,
  ): void;
  set_neogeo_config?(
    machineMode: string,
    region: string,
    cropOverscan: boolean,
    spriteLimit: boolean,
    biosMode: string,
    dipSwitches: number,
  ): void;
  set_neogeo_machine_mode?(machineMode: string): void;
  set_neogeo_region?(region: string): void;
  set_neogeo_video_options?(cropOverscan: boolean, spriteLimit: boolean): void;
  set_neogeo_bios_mode?(biosMode: string): void;
  set_neogeo_dip_switches?(dipSwitches: number): void;
  set_cps_config?(
    board: string,
    rotation: string,
    tateRotateControls: boolean,
    players: number,
    region: string,
    qsoundEcho: boolean,
    dipA: number,
    dipB: number,
    dipC: number,
  ): void;
  set_cps_board?(board: string): void;
  set_cps_rotation?(rotation: string, tateRotateControls: boolean): void;
  set_cps_players?(players: number): void;
  set_cps_region?(region: string): void;
  set_cps_qsound_echo?(enabled: boolean): void;
  set_cps_dips?(dipA: number, dipB: number, dipC: number): void;
  set_ws_config?(
    model: string,
    orientation: string,
    autoRotateControls: boolean,
    lcdColorCorrection: boolean,
    lcdPersistence: boolean,
    monoPalette: string,
  ): void;
  set_ws_model?(model: string): void;
  set_ws_orientation?(orientation: string, autoRotateControls: boolean): void;
  set_ws_video_options?(lcdColorCorrection: boolean, lcdPersistence: boolean): void;
  set_ws_mono_palette?(monoPalette: string): void;
  set_ngp_config?(
    model: string,
    language: string,
    lcdColorCorrection: boolean,
    monoPalette: string,
    biosMode: string,
  ): void;
  set_ngp_model?(model: string): void;
  set_ngp_language?(language: string): void;
  set_ngp_video_options?(lcdColorCorrection: boolean, monoPalette: string): void;
  set_ngp_bios_mode?(biosMode: string): void;
  set_vb_config?(
    stereoMode: string,
    eyeSelect: string,
    anaglyphGhosting: number,
    parallaxScale: number,
  ): void;
  set_vb_stereo_mode?(stereoMode: string): void;
  set_vb_eye_select?(eyeSelect: string): void;
  set_vb_anaglyph_ghosting?(ghosting: number): void;
  set_vb_parallax_scale?(scale: number): void;
  set_dos_config?(
    profile: string,
    ramMb: number,
    cgaComposite: boolean,
    useWasmJit: boolean,
  ): void;
  set_dos_profile?(profile: string, ramMb: number): void;
  set_dos_video_options?(cgaComposite: boolean): void;
  dos_media_slot_dirty?(slotId: number): boolean;
  dos_cow_stats_json?(): string;
  dos_jit_stats_json?(): string;
  set_fmtowns_config?(
    profile: string,
    ramMb: number,
    scanlineMode: string,
    useWasmJit: boolean,
  ): void;
  set_fmtowns_profile?(profile: string, ramMb: number): void;
  set_fmtowns_video_options?(scanlineMode: string): void;
  fmtowns_media_slot_dirty?(slotId: number): boolean;
  fmtowns_cow_stats_json?(): string;
  fmtowns_jit_stats_json?(): string;
  set_mcd_config?(
    region: string,
    sixButton: boolean,
    deinterlaceBob: boolean,
    compositeBlend: boolean,
    bramCartEnabled: boolean,
  ): void;
  set_mcd_video_options?(deinterlaceBob: boolean, compositeBlend: boolean): void;
  set_mcd_bram_cart_enabled?(enabled: boolean): void;
  set_c64_config?(
    region: string,
    sidModel: string,
    digiBoost: boolean,
    showBorders: boolean,
    joySwap: boolean,
    mouse1351: boolean,
    trueDrive1541: boolean,
  ): void;
  set_c64_region?(region: string): void;
  set_c64_sid?(sidModel: string, digiBoost: boolean): void;
  set_c64_video_options?(showBorders: boolean): void;
  set_c64_joy_swap?(joySwap: boolean): void;
  set_c64_mouse_1351?(enabled: boolean): void;
  set_c64_true_drive_1541?(enabled: boolean): void;
  c64_media_slot_dirty?(slotId: number): boolean;
  set_amiga_config?(
    model: string,
    region: string,
    chipRamKb: number,
    slowRamKb: number,
    fastRamMb: number,
    deinterlaceBob: boolean,
    audioFilter: string,
    stereoSeparation: number,
    floppyTurbo: boolean,
    cd32Pad: boolean,
  ): void;
  set_amiga_model?(
    model: string,
    chipRamKb: number,
    slowRamKb: number,
    fastRamMb: number,
  ): void;
  set_amiga_region?(region: string): void;
  set_amiga_video_options?(deinterlaceBob: boolean): void;
  set_amiga_audio_options?(audioFilter: string, stereoSeparation: number): void;
  set_amiga_floppy_turbo?(enabled: boolean): void;
  set_amiga_cd32_pad?(enabled: boolean): void;
  amiga_media_slot_dirty?(slotId: number): boolean;
  amiga_cow_stats_json?(): string;
  set_coleco_config?(
    region: string,
    sgm: boolean,
    spriteLimit: boolean,
    overscanBorder: boolean,
    biosMode: string,
    controller: string,
  ): void;
  set_coleco_region?(region: string): void;
  set_coleco_sgm?(enabled: boolean): void;
  set_coleco_video_options?(spriteLimit: boolean, overscanBorder: boolean): void;
  set_coleco_bios_mode?(biosMode: string): void;
  set_coleco_controller?(controller: string): void;
  coleco_config_json?(): string;
  coleco_media_slot_dirty?(slotId: number): boolean;
  set_atari_config?(
    model: string,
    region: string,
    phosphorBlend: boolean,
    artifactColors: boolean,
    controller: string,
    pokey: string,
    hscEnabled: boolean,
  ): void;
  set_atari_model?(model: string): void;
  set_atari_region?(region: string): void;
  set_atari_video_options?(phosphorBlend: boolean, artifactColors: boolean): void;
  set_atari_controller?(controller: string): void;
  set_atari_pokey?(pokey: string): void;
  set_atari_hsc_enabled?(enabled: boolean): void;
  atari_active_model?(): string;
  atari_config_json?(): string;
  atari_media_slot_dirty?(slotId: number): boolean;
  set_lynx_config?(
    model: string,
    orientation: string,
    autoRotateControls: boolean,
    lcdColorCorrection: boolean,
    lcdGrid: boolean,
    biosMode: string,
  ): void;
  set_lynx_model?(model: string): void;
  set_lynx_orientation?(orientation: string, autoRotateControls: boolean): void;
  set_lynx_video_options?(lcdColorCorrection: boolean, lcdGrid: boolean): void;
  set_lynx_bios_mode?(biosMode: string): void;
  video_options_json?(): string;
  lynx_media_slot_dirty?(slotId: number): boolean;
  x68k_cow_stats_json?(): string;
  export_x68k_cow_overlay?(): Uint8Array;
  import_x68k_cow_overlay?(bytes: Uint8Array): void;
  reset_x68k_cow_overlay?(): void;
  set_video_options?(
    arg0: boolean | number,
    arg1?: boolean,
    arg2?: boolean,
    arg3?: boolean,
    arg4?: boolean,
  ): void;
  video_options_json?(): string;
  set_controller_mode?(mode: string): void;
  swap_disc?(bytes: Uint8Array, writable?: boolean): void;
  swap_host_disc?(handle: number, byteLen: number): void;
  mount_gdi_track?(name: string, bytes: Uint8Array): void;
  load_gdi_manifest?(gdiText: string): void;
  mount_cue_track?(name: string, bytes: Uint8Array): void;
  load_cue_manifest?(cueText: string): void;
  swap_cue_manifest?(cueText: string): void;
  poll_utility_dialog_json?(): string;
  respond_utility_dialog_json?(json: string): void;
  mount_host_media?(slotId: number, handle: number, byteLen: number, writable: boolean): void;
  cassette_rewind?(): void;
  cassette_fast_forward?(): void;
  cassette_seek?(offset: number): void;
  cassette_status_json?(): string;
  export_media?(slotId: number): Uint8Array;
  opl4_wavebank_loaded?(): boolean;
  free?(): void;
}

/**
 * Locked Commodore 64 (`WasmulatorC64`) WASM bridge contract including Datasette transport
 * exports (`cassette_rewind`, `cassette_fast_forward`, `cassette_seek`, `cassette_status_json`).
 */
export interface WasmulatorC64Bridge extends WasmBridgeMachineInstance {
  cassette_rewind(): void;
  cassette_fast_forward(): void;
  cassette_seek(offset: number): void;
  cassette_status_json(): string;
}

/**
 * PC-9801 / PC-9821 `WasmulatorPc98` bridge variant whose `mount_host_media` accepts a
 * direct `(offset: bigint, out: Uint8Array) => number` callback matching Rust `js_sys::Function`.
 */
export type WasmPc98BridgeMachineInstance = Omit<
  WasmBridgeMachineInstance,
  "mount_host_media"
> & {
  mount_host_media?(slotId: number, sizeBytes: bigint, readFn: Pc98HostMediaReadFn): void;
};

export type WasmMachineBridge = WasmBridgeMachineInstance | WasmPc98BridgeMachineInstance;

interface RustSystemDescriptorJson {
  display_name?: string;
  native_fps_num?: number;
  native_fps_den?: number;
  displays?: Array<{
    id: number;
    label?: string;
    max_width: number;
    max_height: number;
    par_num: number;
    par_den: number;
    aspect_num: number;
    aspect_den: number;
    touch_capable: boolean;
  }>;
  input_ports?: Array<{
    port_id: number;
    label: string;
    kind:
      | { type: "Gamepad"; buttons: Array<{ id: string }>; axes: Array<{ id: string }> }
      | { type: "KeyboardMatrix"; rows: number; cols: number; layouts: string[] }
      | { type: "Pointer"; display_id: number; relative: boolean; buttons: number }
      | { type: "Microphone" };
  }>;
  media_slots?: Array<{
    slot_id: number;
    name: string;
    extensions: string[];
    writable: boolean;
    required: boolean;
    hot_swappable?: boolean;
  }>;
  firmware_slots?: Array<{
    slot_id: number;
    id: string;
    display_name: string;
    required: boolean;
    hle_available?: boolean;
    expected_size?: number | null;
  }>;
  supports_gpu_3d?: boolean;
  supports_save_state?: boolean;
  default_rewind_stride?: number;
}

function normalizeRustKeyboardLayout(raw: string): KeyboardLayoutId | null {
  const lower = raw.toLowerCase().replace(/[_-]/g, "");
  if (lower === "intl") return "intl";
  if (lower === "jis") return "jis";
  if (lower === "korean2bulsik") return "korean-2bulsik";
  return null;
}

function normalizeExtension(ext: string): string {
  const trimmed = ext.trim().toLowerCase();
  return trimmed.startsWith(".") ? trimmed : `.${trimmed}`;
}

function inferFirmwareCategory(key: string): FirmwareSlotDescriptor["category"] {
  if (key.startsWith("cbios_")) return "cbios";
  if (key.includes("wavebank")) return "wavebank";
  if (
    key === "main" ||
    key === "sub" ||
    key === "disk" ||
    key === "nds-bios7" ||
    key === "nds-bios9" ||
    key === "nds-firmware" ||
    key === "gba-bios" ||
    key === "gb-boot" ||
    key === "gbc-boot" ||
    key === "psx-bios" ||
    key === "pce-syscard" ||
    key === "pc88-n88" ||
    key === "pc88-n88-0" ||
    key === "pc88-n88-1" ||
    key === "pc88-n88-2" ||
    key === "pc88-n88-3" ||
    key === "pc88-n80" ||
    key === "pc88-disk" ||
    key === "pc98-bios" ||
    key === "pc98-sound" ||
    key === "pc98-itf" ||
    key === "sms-bios" ||
    key === "gg-bios" ||
    key === "x68k-ipl" ||
    key === "x68k-scsi" ||
    key === "dc-bios" ||
    key === "dc-flash" ||
    key === "saturn-bios" ||
    key === "neogeo-bios" ||
    key === "ws-boot" ||
    key === "ngp-bios" ||
    key === "32x-g" ||
    key === "32x-m" ||
    key === "32x-s" ||
    key === "dos-bios" ||
    key === "dos-vgabios" ||
    key === "fmtowns-sys" ||
    key === "fmtowns-dos" ||
    key === "mcd-bios-jp" ||
    key === "mcd-bios-us" ||
    key === "mcd-bios-eu" ||
    key === "c64-kernal" ||
    key === "c64-basic" ||
    key === "c64-1541" ||
    key === "amiga-kickstart" ||
    key === "coleco-bios" ||
    key === "a7800-bios" ||
    key === "lynx-boot"
  ) {
    return "bios";
  }
  return "extension";
}

export function normalizeRustDescriptor(slug: SystemSlug, jsonText: string): SystemDescriptor {
  const fallback = createSystemDescriptor(slug);
  try {
    const raw = JSON.parse(jsonText) as RustSystemDescriptorJson;
    const displays: DisplayDescriptor[] =
      raw.displays && raw.displays.length > 0
        ? raw.displays.map((d) => ({
            id: d.id,
            ...(d.label ? { label: d.label } : {}),
            maxWidth: d.max_width,
            maxHeight: d.max_height,
            parNum: d.par_num,
            parDen: d.par_den,
            aspectNum: d.aspect_num,
            aspectDen: d.aspect_den,
            touchCapable: d.touch_capable,
          }))
        : [...fallback.displays];

    const inputPorts: InputPortDescriptor[] =
      raw.input_ports && raw.input_ports.length > 0
        ? raw.input_ports.map((p) => {
            if (p.kind.type === "Gamepad") {
              return {
                portId: p.port_id,
                label: p.label,
                device: {
                  kind: "gamepad",
                  buttons: p.kind.buttons.map((b) => b.id.toUpperCase()),
                  axes: p.kind.axes.map((a) => a.id.toUpperCase()),
                },
              };
            }
            if (p.kind.type === "KeyboardMatrix") {
              const parsedLayouts = p.kind.layouts
                .map(normalizeRustKeyboardLayout)
                .filter((l): l is KeyboardLayoutId => l !== null);
              return {
                portId: p.port_id,
                label: p.label,
                device: {
                  kind: "keyboard-matrix",
                  rows: p.kind.rows,
                  cols: p.kind.cols,
                  layouts:
                    parsedLayouts.length > 0
                      ? parsedLayouts
                      : ["intl", "jis", "korean-2bulsik"],
                },
              };
            }
            if (p.kind.type === "Pointer") {
              return {
                portId: p.port_id,
                label: p.label,
                device: {
                  kind: "pointer",
                  displayId: p.kind.display_id,
                  relative: p.kind.relative,
                  buttons: p.kind.buttons,
                },
              };
            }
            return {
              portId: p.port_id,
              label: p.label,
              device: { kind: "microphone" },
            };
          })
        : [...fallback.inputPorts];

    const mediaSlots: MediaSlotDescriptor[] =
      raw.media_slots && raw.media_slots.length > 0
        ? raw.media_slots.map((m) => ({
            slotId: m.slot_id,
            label: m.name,
            extensions: m.extensions.map(normalizeExtension),
            writable: m.writable,
            required: m.required,
            hotSwappable: m.hot_swappable ?? false,
          }))
        : [...fallback.mediaSlots];

    const firmwareSlots: FirmwareSlotDescriptor[] =
      raw.firmware_slots
        ? raw.firmware_slots.map((f) => ({
            slotId: f.slot_id,
            key: f.id,
            label: f.display_name,
            required: f.required,
            hleAvailable: f.hle_available ?? false,
            expectedSizeBytes: f.expected_size ?? undefined,
            category: inferFirmwareCategory(f.id),
          }))
        : [...fallback.firmwareSlots];

    return {
      id: fallback.id,
      slug,
      displayName: raw.display_name ?? fallback.displayName,
      nativeFpsNum: raw.native_fps_num ?? fallback.nativeFpsNum,
      nativeFpsDen: raw.native_fps_den ?? fallback.nativeFpsDen,
      displays,
      inputPorts,
      mediaSlots,
      firmwareSlots,
      supportsGpu3d: raw.supports_gpu_3d ?? fallback.supportsGpu3d,
      supportsSaveState: raw.supports_save_state ?? fallback.supportsSaveState,
      defaultRewindStride: raw.default_rewind_stride ?? fallback.defaultRewindStride,
    };
  } catch {
    return fallback;
  }
}

/**
 * Decodes a `wasm-abi` packed `u16` rumble word (`low_motor | (high_motor << 8)`)
 * into a `[lowMotor, highMotor]` tuple in `0..255`.
 */
export function decodeRumbleU16(packed: number): RumblePair {
  const u16 = packed >>> 0;
  return [u16 & 0xff, (u16 >>> 8) & 0xff];
}

/**
 * Reads 4-player rumble intensities (`[[low, high]; 4]`) from a `wasm-abi` instance:
 * prefers zero-allocation scalar `last_frame_rumble(port)` (`port 0..3`), falls back to
 * `last_frame_summary_json().rumble` if present, and safely defaults to all zeros when absent.
 */
export function readBridgeRumble(bridge: WasmMachineBridge): RumbleState {
  if (typeof bridge.last_frame_rumble === "function") {
    return [
      decodeRumbleU16(bridge.last_frame_rumble(0)),
      decodeRumbleU16(bridge.last_frame_rumble(1)),
      decodeRumbleU16(bridge.last_frame_rumble(2)),
      decodeRumbleU16(bridge.last_frame_rumble(3)),
    ];
  }
  if (typeof bridge.last_frame_summary_json === "function") {
    try {
      const parsed = JSON.parse(bridge.last_frame_summary_json()) as Partial<FrameRunSummary>;
      if (parsed && parsed.rumble) {
        return normalizeRumbleState(parsed.rumble);
      }
    } catch {
      // Fall through to safe default zeros
    }
  }
  return createZeroRumbleState();
}

/**
 * Wraps a live `wasm-bindgen` Hybrid ABI machine instance (`crates/core/wasm-abi`) with
 * zero-allocation Raw Linear Memory views that refresh safely whenever `memory.grow()`
 * bumps `memory_epoch`.
 */
export class WasmHybridCore implements CoreInstance {
  readonly isMock = false;
  readonly handlesNativeRewind = true;
  descriptor: SystemDescriptor;
  private readonly memory: WebAssembly.Memory;
  private readonly bridge: WasmMachineBridge;
  private readonly blockStorage: SyncBlockStorageHost | null;
  private cachedBuffer: ArrayBufferLike | null = null;
  private cachedEpoch = -1;
  private inputView = new Uint8Array(0);
  private videoView = new Uint8Array(0);
  private videoView1 = new Uint8Array(0);
  private gpuCmdView = new Uint8Array(0);
  private audioCapacityView = new Float32Array(0);
  private drcFillRatio = 0.5;
  private ramRegionId = 0;
  private ramRegionSize = 2048;
  private readonly ramRegionSizes = new Map<number, number>();
  private rewindEnabled: boolean;
  private rewindMaxMiB = 64;
  private rewindStride: number;
  private rewindBufferedFrames = 0;
  private msxProfile: MsxProfileConfig = { profile: "msx2plus", region: "ntsc" };
  private msxExpansionAudio: MsxExpansionAudioConfig = { ...DEFAULT_MSX_EXPANSION_AUDIO };
  private snesRegion: SnesRegion = "ntsc";
  private snesVideoOptions: SnesVideoOptions = { ...DEFAULT_SNES_VIDEO_OPTIONS };
  private snesMousePort: SnesMousePort = -1;
  private nds3dScale: Nds3dScale = 1;
  private psp3dScale: Psp3dScale = 1;
  private gbaVideoOptions: GbaVideoOptions = { ...DEFAULT_GBA_VIDEO_OPTIONS };
  private gbProfile: GbHardwareProfile = "auto";
  private gbDmgPalettePreset: GbDmgPalettePreset = "classic-olive";
  private gbCustomDmgPalette: GbDmgPaletteColors = cloneGbDmgPalette(GB_DMG_PALETTE_CLASSIC_OLIVE);
  private gbColorCorrection = true;
  private psxRegion: PsxRegion = "auto";
  private psxVideoOptions: PsxVideoOptions = { ...DEFAULT_PSX_VIDEO_OPTIONS };
  private psxControllerMode: PsxControllerMode = "dualshock";
  private pceProfile: PceHardwareProfile = "auto";
  private pceVideoOptions: PceVideoOptions = { ...DEFAULT_PCE_VIDEO_OPTIONS };
  private pcePadConfig: PcePadConfig = { ...DEFAULT_PCE_PAD_CONFIG };
  private pc88Config: Pc88RuntimeConfig = { ...DEFAULT_PC88_RUNTIME_CONFIG };
  private pc98Config: Pc98RuntimeConfig = { ...DEFAULT_PC98_RUNTIME_CONFIG };
  private mdRegion: MdRegion = "auto";
  private mdPadMode: MdPadMode = "6button";
  private mdVideoOptions: MdVideoOptions = { ...DEFAULT_MD_VIDEO_OPTIONS };
  private smsProfile: SmsProfile = "auto";
  private smsVideoOptions: SmsVideoOptions = { ...DEFAULT_SMS_VIDEO_OPTIONS };
  private x68kConfig: X68kRuntimeConfig = {
    ...DEFAULT_X68K_RUNTIME_CONFIG,
    videoOptions: { ...DEFAULT_X68K_VIDEO_OPTIONS },
  };
  private x68kHddName: string | null = null;
  private n64Config: N64RuntimeConfig = {
    ...DEFAULT_N64_RUNTIME_CONFIG,
    controllerPaks: [...DEFAULT_N64_RUNTIME_CONFIG.controllerPaks] as N64ControllerPaks,
    videoOptions: { ...DEFAULT_N64_VIDEO_OPTIONS },
  };
  private dcConfig: DcRuntimeConfig = {
    ...DEFAULT_DC_RUNTIME_CONFIG,
    maplePorts: [...DEFAULT_DC_RUNTIME_CONFIG.maplePorts] as DcMaplePorts,
    videoOptions: { ...DEFAULT_DC_VIDEO_OPTIONS },
  };
  private saturnConfig: SaturnRuntimeConfig = {
    ...DEFAULT_SATURN_RUNTIME_CONFIG,
    videoOptions: { ...DEFAULT_SATURN_VIDEO_OPTIONS },
  };
  private sega32xConfig: Sega32xRuntimeConfig = {
    ...DEFAULT_SEGA32X_RUNTIME_CONFIG,
    videoOptions: { ...DEFAULT_SEGA32X_VIDEO_OPTIONS },
  };
  private neogeoConfig: NeoGeoRuntimeConfig = { ...DEFAULT_NEOGEO_RUNTIME_CONFIG };
  private cpsConfig: CpsRuntimeConfig = { ...DEFAULT_CPS_RUNTIME_CONFIG };
  private wsConfig: WsRuntimeConfig = { ...DEFAULT_WS_RUNTIME_CONFIG };
  private ngpConfig: NgpRuntimeConfig = { ...DEFAULT_NGP_RUNTIME_CONFIG };
  private vbConfig: VbRuntimeConfig = { ...DEFAULT_VB_RUNTIME_CONFIG };
  private dosConfig: DosRuntimeConfig = { ...DEFAULT_DOS_RUNTIME_CONFIG };
  private fmtownsConfig: FmTownsRuntimeConfig = { ...DEFAULT_FMTOWNS_RUNTIME_CONFIG };
  private mcdConfig: McdRuntimeConfig = {
    ...DEFAULT_MCD_RUNTIME_CONFIG,
    videoOptions: { ...DEFAULT_MCD_VIDEO_OPTIONS },
  };
  private c64Config: C64RuntimeConfig = { ...DEFAULT_C64_RUNTIME_CONFIG };
  private amigaConfig: AmigaRuntimeConfig = { ...DEFAULT_AMIGA_RUNTIME_CONFIG };
  private colecoConfig: ColecoRuntimeConfig = { ...DEFAULT_COLECO_RUNTIME_CONFIG };
  private atariConfig: AtariRuntimeConfig = { ...DEFAULT_ATARI_RUNTIME_CONFIG };
  private lynxConfig: LynxRuntimeConfig = { ...DEFAULT_LYNX_RUNTIME_CONFIG };
  private lynxCartHeaderOrientation: LynxEffectiveOrientation = "normal";
  private readonly loadedFirmwareKeys = new Set<string>();
  private readonly mountedWritableSlots = new Map<number, Uint8Array>();
  private readonly activeWritableSlotIds = new Set<number>();

  constructor(
    slug: SystemSlug,
    memory: WebAssembly.Memory,
    bridge: WasmMachineBridge,
    blockStorage: SyncBlockStorageHost | null = null,
  ) {
    this.memory = memory;
    this.bridge = bridge;
    this.blockStorage = blockStorage;
    this.descriptor = normalizeRustDescriptor(slug, bridge.descriptor_json());
    this.rewindEnabled = this.descriptor.supportsSaveState;
    this.rewindStride = Math.max(1, this.descriptor.defaultRewindStride);
    if (slug === "dc") {
      // Register all 4 formatted 128 KiB VMUs (A1..D1) at boot so first-boot writes
      // to ports B-D are reported by consumeDirtyMediaSlots() and flushed to OPFS.
      this.activeWritableSlotIds.add(DC_MEDIA_SLOT.VMU_A1);
      this.activeWritableSlotIds.add(DC_MEDIA_SLOT.VMU_B1);
      this.activeWritableSlotIds.add(DC_MEDIA_SLOT.VMU_C1);
      this.activeWritableSlotIds.add(DC_MEDIA_SLOT.VMU_D1);
    } else if (slug === "saturn") {
      // Register Internal 32 KiB + Cartridge Backup RAM slots at boot so first-boot
      // Backup RAM writes are reported by consumeDirtyMediaSlots() and flushed to OPFS.
      this.activeWritableSlotIds.add(SATURN_MEDIA_SLOT.BUP_INTERNAL);
      this.activeWritableSlotIds.add(SATURN_MEDIA_SLOT.BUP_CART);
    } else if (slug === "neogeo") {
      // Register AES Memory Card + MVS NVRAM writable slots at boot so first-boot saves flush to OPFS.
      this.activeWritableSlotIds.add(NEOGEO_MEDIA_SLOT.MEMCARD);
      if (this.descriptor.mediaSlots.some((s) => s.slotId === NEOGEO_MEDIA_SLOT.NVRAM)) {
        this.activeWritableSlotIds.add(NEOGEO_MEDIA_SLOT.NVRAM);
      }
    } else if (slug === "cps") {
      // Register 93C46 Serial EEPROM / Board NVRAM writable slot at boot.
      this.activeWritableSlotIds.add(CPS_MEDIA_SLOT.EEPROM);
    } else if (slug === "ws") {
      this.activeWritableSlotIds.add(WS_MEDIA_SLOT.SRAM);
    } else if (slug === "ngp") {
      this.activeWritableSlotIds.add(NGP_MEDIA_SLOT.FLASH);
    } else if (slug === "vb") {
      this.activeWritableSlotIds.add(VB_MEDIA_SLOT.SRAM);
    } else if (slug === "fmtowns") {
      this.activeWritableSlotIds.add(FMTOWNS_MEDIA_SLOT.CMOS);
    } else if (slug === "mcd") {
      this.activeWritableSlotIds.add(MCD_MEDIA_SLOT.BRAM_INTERNAL);
      this.activeWritableSlotIds.add(MCD_MEDIA_SLOT.BRAM_CART);
    } else if (slug === "coleco") {
      // Register ColecoVision EEPROM / Battery save slot at boot so first-time writes flush to OPFS.
      this.activeWritableSlotIds.add(COLECO_MEDIA_SLOT.SAVE);
    } else if (slug === "atari") {
      // Register Atari 7800 HSC NVRAM (Slot 1) and 32 KiB SaveKey EEPROM (Slot 2) at boot so
      // first-time SaveKey & HSC writes are polled by consumeDirtyMediaSlots() and persisted to OPFS.
      this.activeWritableSlotIds.add(ATARI_MEDIA_SLOT.HSC_NVRAM);
      this.activeWritableSlotIds.add(ATARI_MEDIA_SLOT.SAVEKEY_EEPROM);
    } else if (slug === "lynx") {
      // Register Atari Lynx 93Cxx Serial EEPROM save slot at boot so first-time writes flush to OPFS.
      this.activeWritableSlotIds.add(LYNX_MEDIA_SLOT.EEPROM);
    }
    if (slug === "gba" && typeof bridge.video_options_json === "function") {
      try {
        const parsed = JSON.parse(bridge.video_options_json()) as {
          lcd_color_correction?: boolean;
          lcdColorCorrection?: boolean;
        };
        const rawLcd = parsed.lcd_color_correction ?? parsed.lcdColorCorrection;
        if (typeof rawLcd === "boolean") {
          this.gbaVideoOptions = { lcdColorCorrection: rawLcd };
        }
      } catch {
        // Keep default GBA video options
      }
    } else if (slug === "psx" && typeof bridge.video_options_json === "function") {
      try {
        const parsed = JSON.parse(bridge.video_options_json()) as {
          resolution_scale?: number;
          resolutionScale?: number;
          pgxp_enabled?: boolean;
          pgxpEnabled?: boolean;
          dithering?: boolean;
          true_color_24?: boolean;
          trueColor24?: boolean;
          deinterlace_bob?: boolean;
          deinterlace?: string;
        };
        const rawScale = parsed.resolution_scale ?? parsed.resolutionScale;
        const resolutionScale: 1 | 2 | 3 | 4 =
          rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
        const pgxpEnabled =
          typeof (parsed.pgxp_enabled ?? parsed.pgxpEnabled) === "boolean"
            ? Boolean(parsed.pgxp_enabled ?? parsed.pgxpEnabled)
            : DEFAULT_PSX_VIDEO_OPTIONS.pgxpEnabled;
        const dithering =
          typeof parsed.dithering === "boolean"
            ? parsed.dithering
            : DEFAULT_PSX_VIDEO_OPTIONS.dithering;
        const trueColor24 =
          typeof (parsed.true_color_24 ?? parsed.trueColor24) === "boolean"
            ? Boolean(parsed.true_color_24 ?? parsed.trueColor24)
            : DEFAULT_PSX_VIDEO_OPTIONS.trueColor24;
        const deinterlace =
          parsed.deinterlace === "bob" || parsed.deinterlace_bob === true ? "bob" : "weave";
        this.psxVideoOptions = {
          resolutionScale,
          pgxpEnabled,
          dithering,
          trueColor24,
          deinterlace,
        };
      } catch {
        // Keep default PSX video options
      }
    } else if (slug === "md" && typeof bridge.video_options_json === "function") {
      try {
        const parsed = JSON.parse(bridge.video_options_json()) as {
          deinterlace_bob?: boolean;
          deinterlace?: string;
          composite_blend?: boolean;
          compositeBlend?: boolean;
          sprite_limit?: boolean;
          spriteLimit?: boolean;
          ym2612_ladder?: boolean;
          ym2612Ladder?: boolean;
        };
        const deinterlace =
          parsed.deinterlace === "bob" || parsed.deinterlace_bob === true ? "bob" : "weave";
        const compositeBlend =
          typeof (parsed.composite_blend ?? parsed.compositeBlend) === "boolean"
            ? Boolean(parsed.composite_blend ?? parsed.compositeBlend)
            : DEFAULT_MD_VIDEO_OPTIONS.compositeBlend;
        const spriteLimit =
          typeof (parsed.sprite_limit ?? parsed.spriteLimit) === "boolean"
            ? Boolean(parsed.sprite_limit ?? parsed.spriteLimit)
            : DEFAULT_MD_VIDEO_OPTIONS.spriteLimit;
        const ym2612Ladder =
          typeof (parsed.ym2612_ladder ?? parsed.ym2612Ladder) === "boolean"
            ? Boolean(parsed.ym2612_ladder ?? parsed.ym2612Ladder)
            : DEFAULT_MD_VIDEO_OPTIONS.ym2612Ladder;
        this.mdVideoOptions = {
          deinterlace,
          compositeBlend,
          spriteLimit,
          ym2612Ladder,
        };
      } catch {
        // Keep default MD video options
      }
    } else if (slug === "sms" && typeof bridge.video_options_json === "function") {
      try {
        const parsed = JSON.parse(bridge.video_options_json()) as {
          fm_mode?: number;
          fm_sound_unit?: string;
          fmSoundUnit?: string;
          sprite_limit?: boolean;
          spriteLimit?: boolean;
          gg_lcd_cc?: boolean;
          gg_lcd_color_correction?: boolean;
          ggLcdColorCorrection?: boolean;
        };
        let fmSoundUnit: SmsFmMode = DEFAULT_SMS_VIDEO_OPTIONS.fmSoundUnit;
        const rawFmStr = parsed.fm_sound_unit ?? parsed.fmSoundUnit;
        if (rawFmStr === "on" || rawFmStr === "off" || rawFmStr === "auto") {
          fmSoundUnit = rawFmStr;
        } else if (typeof parsed.fm_mode === "number") {
          fmSoundUnit = smsFmModeFromCode(parsed.fm_mode);
        }
        const spriteLimit =
          typeof (parsed.sprite_limit ?? parsed.spriteLimit) === "boolean"
            ? Boolean(parsed.sprite_limit ?? parsed.spriteLimit)
            : DEFAULT_SMS_VIDEO_OPTIONS.spriteLimit;
        const rawCc =
          parsed.gg_lcd_cc ?? parsed.gg_lcd_color_correction ?? parsed.ggLcdColorCorrection;
        const ggLcdColorCorrection =
          typeof rawCc === "boolean" ? rawCc : DEFAULT_SMS_VIDEO_OPTIONS.ggLcdColorCorrection;
        this.smsVideoOptions = {
          fmSoundUnit,
          spriteLimit,
          ggLcdColorCorrection,
        };
      } catch {
        // Keep default SMS video options
      }
    } else if (slug === "neogeo" && typeof bridge.video_options_json === "function") {
      try {
        const parsed = JSON.parse(bridge.video_options_json()) as {
          crop_overscan?: boolean;
          cropOverscan?: boolean;
          sprite_limit?: boolean;
          spriteLimit?: boolean;
        };
        const cropOverscan =
          typeof (parsed.crop_overscan ?? parsed.cropOverscan) === "boolean"
            ? Boolean(parsed.crop_overscan ?? parsed.cropOverscan)
            : DEFAULT_NEOGEO_RUNTIME_CONFIG.cropOverscan;
        const spriteLimit =
          typeof (parsed.sprite_limit ?? parsed.spriteLimit) === "boolean"
            ? Boolean(parsed.sprite_limit ?? parsed.spriteLimit)
            : DEFAULT_NEOGEO_RUNTIME_CONFIG.spriteLimit;
        this.neogeoConfig = { ...this.neogeoConfig, cropOverscan, spriteLimit };
      } catch {
        // Keep default Neo Geo video options
      }
    } else if (slug === "cps" && typeof bridge.video_options_json === "function") {
      try {
        const parsed = JSON.parse(bridge.video_options_json()) as {
          rotation?: string;
          tate_rotate_controls?: boolean;
          tateRotateControls?: boolean;
          qsound_echo?: boolean;
          qsoundEcho?: boolean;
        };
        const rotation: CpsRotation =
          parsed.rotation === "tate-cw" || parsed.rotation === "tate-ccw"
            ? parsed.rotation
            : DEFAULT_CPS_RUNTIME_CONFIG.rotation;
        const tateRotateControls =
          typeof (parsed.tate_rotate_controls ?? parsed.tateRotateControls) === "boolean"
            ? Boolean(parsed.tate_rotate_controls ?? parsed.tateRotateControls)
            : DEFAULT_CPS_RUNTIME_CONFIG.tateRotateControls;
        const qsoundEcho =
          typeof (parsed.qsound_echo ?? parsed.qsoundEcho) === "boolean"
            ? Boolean(parsed.qsound_echo ?? parsed.qsoundEcho)
            : DEFAULT_CPS_RUNTIME_CONFIG.qsoundEcho;
        this.cpsConfig = { ...this.cpsConfig, rotation, tateRotateControls, qsoundEcho };
      } catch {
        // Keep default CPS video options
      }
    } else if (slug === "lynx" && typeof bridge.video_options_json === "function") {
      try {
        const parsed = JSON.parse(bridge.video_options_json()) as {
          model?: string;
          orientation?: string;
          auto_rotate_controls?: boolean;
          autoRotateControls?: boolean;
          lcd_color_correction?: boolean;
          lcdColorCorrection?: boolean;
          lcd_grid?: boolean;
          lcdGrid?: boolean;
          bios_mode?: string;
          biosMode?: string;
        };
        const model: LynxModel = parsed.model === "lynx1" ? "lynx1" : DEFAULT_LYNX_RUNTIME_CONFIG.model;
        const orientation: LynxOrientation =
          parsed.orientation === "normal" ||
          parsed.orientation === "left-90" ||
          parsed.orientation === "right-90"
            ? parsed.orientation
            : DEFAULT_LYNX_RUNTIME_CONFIG.orientation;
        const autoRotateControls =
          typeof (parsed.auto_rotate_controls ?? parsed.autoRotateControls) === "boolean"
            ? Boolean(parsed.auto_rotate_controls ?? parsed.autoRotateControls)
            : DEFAULT_LYNX_RUNTIME_CONFIG.autoRotateControls;
        const lcdColorCorrection =
          typeof (parsed.lcd_color_correction ?? parsed.lcdColorCorrection) === "boolean"
            ? Boolean(parsed.lcd_color_correction ?? parsed.lcdColorCorrection)
            : DEFAULT_LYNX_RUNTIME_CONFIG.lcdColorCorrection;
        const lcdGrid =
          typeof (parsed.lcd_grid ?? parsed.lcdGrid) === "boolean"
            ? Boolean(parsed.lcd_grid ?? parsed.lcdGrid)
            : DEFAULT_LYNX_RUNTIME_CONFIG.lcdGrid;
        const rawBios = parsed.bios_mode ?? parsed.biosMode;
        const biosMode: LynxBiosMode =
          rawBios === "hle" || rawBios === "bios" ? rawBios : DEFAULT_LYNX_RUNTIME_CONFIG.biosMode;
        this.lynxConfig = {
          model,
          orientation,
          autoRotateControls,
          lcdColorCorrection,
          lcdGrid,
          biosMode,
        };
      } catch {
        // Keep default Lynx video options
      }
    }
    this.detectRamRegionSize();
    this.refreshLinearMemoryViews(true);
  }

  get memoryEpoch(): number {
    return this.bridge.memory_epoch();
  }

  /**
   * Ensures cached TypedArray views over WASM linear memory are never stale/detached
   * after a `memory.grow()` event. Performs zero allocations during steady-state frames.
   */
  refreshLinearMemoryViews(force = false): boolean {
    const epoch = this.bridge.memory_epoch();
    const buf = this.memory.buffer;
    if (!force && buf === this.cachedBuffer && epoch === this.cachedEpoch) {
      return false;
    }
    this.cachedBuffer = buf;
    this.cachedEpoch = epoch;

    const inputPtr = this.bridge.input_buffer_ptr();
    const inputLen = Math.min(INPUT_FRAME_BYTES, this.bridge.input_buffer_len());
    this.inputView = new Uint8Array(buf, inputPtr, inputLen);

    const videoPtr = this.bridge.video_buffer_ptr(0);
    const videoLen = this.bridge.video_buffer_len(0);
    this.videoView = videoLen > 0 ? new Uint8Array(buf, videoPtr, videoLen) : new Uint8Array(0);

    const video1Ptr = this.bridge.video_buffer_ptr(1);
    const video1Len = this.bridge.video_buffer_len(1);
    this.videoView1 =
      video1Len > 0 && video1Ptr + video1Len <= buf.byteLength
        ? new Uint8Array(buf, video1Ptr, video1Len)
        : new Uint8Array(0);

    const gpuPtr = this.bridge.gpu_cmd_buffer_ptr();
    const gpuLen = this.bridge.gpu_cmd_buffer_len();
    this.gpuCmdView =
      gpuLen > 0 && gpuPtr + gpuLen <= buf.byteLength
        ? new Uint8Array(buf, gpuPtr, gpuLen)
        : new Uint8Array(0);

    const audioPtr = this.bridge.audio_buffer_ptr();
    const audioCap = this.bridge.audio_buffer_capacity_samples();
    this.audioCapacityView =
      audioCap > 0 ? new Float32Array(buf, audioPtr, audioCap) : new Float32Array(0);
    return true;
  }

  reset(kind: ResetKind): void {
    this.bridge.reset(kind === "hard");
    this.rewindBufferedFrames = 0;
    this.refreshLinearMemoryViews(true);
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
    this.bridge.mount_media(slotId, bytes, isWritable);
    const isX68kHdd = this.descriptor.slug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0;
    const isPc98Hdd = this.descriptor.slug === "pc98" && slotId === PC98_MEDIA_SLOT.HDD0;
    const isDosHdd = this.descriptor.slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C;
    const isFmTownsHdd = this.descriptor.slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0;
    const isAmigaHdd = this.descriptor.slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0;
    if (isX68kHdd) {
      this.x68kHddName = name || "hdd0.hdf";
    }
    if (this.descriptor.slug === "coleco" && slotId === COLECO_MEDIA_SLOT.CARTRIDGE) {
      this.activeWritableSlotIds.add(COLECO_MEDIA_SLOT.SAVE);
    } else if (this.descriptor.slug === "atari" && slotId === ATARI_MEDIA_SLOT.CARTRIDGE) {
      this.activeWritableSlotIds.add(ATARI_MEDIA_SLOT.HSC_NVRAM);
      this.activeWritableSlotIds.add(ATARI_MEDIA_SLOT.SAVEKEY_EEPROM);
      const active = this.getAtariActiveModel();
      this.descriptor = {
        ...this.descriptor,
        displayName: atariProfileDisplayName(active, this.atariConfig.region),
      };
    } else if (this.descriptor.slug === "lynx" && slotId === LYNX_MEDIA_SLOT.CART) {
      this.activeWritableSlotIds.add(LYNX_MEDIA_SLOT.EEPROM);
      this.lynxCartHeaderOrientation = inspectLynxMediaHeader(name, bytes).headerOrientation;
    }
    if (isWritable) {
      this.activeWritableSlotIds.add(slotId);
      if (!isPc98Hdd && !isX68kHdd && !isDosHdd && !isFmTownsHdd && !isAmigaHdd) {
        this.mountedWritableSlots.set(slotId, new Uint8Array(bytes));
      }
    }
    this.rewindBufferedFrames = 0;
    this.refreshLinearMemoryViews(true);
  }

  ejectMedia(slotId: number): void {
    this.bridge.eject_media(slotId);
    if (this.descriptor.slug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0) {
      this.x68kHddName = null;
    } else if (this.descriptor.slug === "atari" && slotId === ATARI_MEDIA_SLOT.CARTRIDGE) {
      const active = this.getAtariActiveModel();
      this.descriptor = {
        ...this.descriptor,
        displayName: atariProfileDisplayName(active, this.atariConfig.region),
      };
    } else if (this.descriptor.slug === "lynx" && slotId === LYNX_MEDIA_SLOT.CART) {
      this.lynxCartHeaderOrientation = "normal";
    }
    this.mountedWritableSlots.delete(slotId);
    const keepBuiltInSaveSlot =
      (this.descriptor.slug === "coleco" && slotId === COLECO_MEDIA_SLOT.SAVE) ||
      (this.descriptor.slug === "atari" &&
        (slotId === ATARI_MEDIA_SLOT.HSC_NVRAM || slotId === ATARI_MEDIA_SLOT.SAVEKEY_EEPROM)) ||
      (this.descriptor.slug === "lynx" && slotId === LYNX_MEDIA_SLOT.EEPROM);
    if (!keepBuiltInSaveSlot) {
      this.activeWritableSlotIds.delete(slotId);
    }
    this.rewindBufferedFrames = 0;
    this.refreshLinearMemoryViews(true);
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
    this.bridge.mount_firmware(slotKey, bytes);
    this.loadedFirmwareKeys.add(slotKey);
    if (slotKey === "opl4_wavebank") {
      this.msxExpansionAudio = {
        ...this.msxExpansionAudio,
        moonsound: true,
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  clearFirmware(slotKey: string): void {
    this.bridge.clear_firmware?.(slotKey);
    this.loadedFirmwareKeys.delete(slotKey);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  private syncRewindFramesAfterReset(): void {
    if ((this.bridge.rewind_memory_bytes() >>> 0) === 0) {
      this.rewindBufferedFrames = 0;
    }
  }

  setMsxProfile(profile: MsxMachineProfile, region: MsxRegion): void {
    this.msxProfile = { profile, region };
    if (this.bridge.set_msx_profile) {
      this.bridge.set_msx_profile(profile, region);
      this.refreshLinearMemoryViews(true);
    }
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
    this.bridge.set_expansion_audio?.(
      this.msxExpansionAudio.msxAudio,
      this.msxExpansionAudio.moonsound,
    );
    this.refreshLinearMemoryViews(false);
  }

  getMsxExpansionAudio(): MsxExpansionAudioConfig {
    return this.msxExpansionAudio;
  }

  setSnesRegion(region: SnesRegion): void {
    this.snesRegion = region === "pal" ? "pal" : "ntsc";
    if (this.bridge.set_region) {
      this.bridge.set_region(this.snesRegion);
      this.refreshLinearMemoryViews(false);
    }
    if (this.descriptor.slug === "snes") {
      const fps = this.snesRegion === "pal" ? SNES_PAL_FPS : SNES_NTSC_FPS;
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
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
    this.bridge.set_snes_video_options?.(
      this.snesVideoOptions.pseudoHiresBlend,
      this.snesVideoOptions.deinterlace,
    );
    this.refreshLinearMemoryViews(false);
  }

  getSnesVideoOptions(): SnesVideoOptions {
    return this.snesVideoOptions;
  }

  setSnesMousePort(port: SnesMousePort): void {
    this.snesMousePort = port === 0 || port === 1 ? port : -1;
    this.bridge.set_snes_mouse_port?.(this.snesMousePort);
    this.refreshLinearMemoryViews(false);
  }

  getSnesMousePort(): SnesMousePort {
    return this.snesMousePort;
  }

  setNds3dScale(scale: Nds3dScale): void {
    this.nds3dScale = (Math.max(1, Math.min(4, scale | 0)) as Nds3dScale);
    this.bridge.set_nds_3d_scale?.(this.nds3dScale);
    this.refreshLinearMemoryViews(false);
  }

  getNds3dScale(): Nds3dScale {
    return this.nds3dScale;
  }

  setPsp3dScale(scale: Psp3dScale): void {
    this.psp3dScale = (Math.max(1, Math.min(4, scale | 0)) as Psp3dScale);
    this.bridge.set_psp_3d_scale?.(this.psp3dScale);
    this.refreshLinearMemoryViews(false);
  }

  getPsp3dScale(): Psp3dScale {
    return this.psp3dScale;
  }

  setGbaVideoOptions(options: GbaVideoOptions): void {
    this.gbaVideoOptions = {
      lcdColorCorrection: Boolean(options.lcdColorCorrection),
    };
    this.bridge.set_video_options?.(this.gbaVideoOptions.lcdColorCorrection);
    this.refreshLinearMemoryViews(false);
  }

  setVideoOptions(lcdColorCorrection: boolean): void {
    this.setGbaVideoOptions({ lcdColorCorrection });
  }

  getGbaVideoOptions(): GbaVideoOptions {
    return this.gbaVideoOptions;
  }

  pollPspUtilityDialog(): PspUtilityDialogRequest | null {
    if (typeof this.bridge.poll_utility_dialog_json !== "function") {
      return null;
    }
    try {
      const raw = this.bridge.poll_utility_dialog_json();
      if (!raw) return null;
      return JSON.parse(raw) as PspUtilityDialogRequest;
    } catch {
      return null;
    }
  }

  respondPspUtilityDialog(response: PspUtilityDialogResponse): void {
    if (typeof this.bridge.respond_utility_dialog_json === "function") {
      this.bridge.respond_utility_dialog_json(JSON.stringify(response));
    }
  }

  get handlesNativeGbColorCorrection(): boolean {
    return typeof this.bridge.set_gb_color_correction === "function";
  }

  setGbProfile(profile: GbHardwareProfile): void {
    this.gbProfile = profile === "dmg" || profile === "cgb" ? profile : "auto";
    this.bridge.set_gb_profile?.(this.gbProfile);
    if (this.bridge.rewind_memory_bytes() === 0) {
      this.rewindBufferedFrames = 0;
    }
    this.refreshLinearMemoryViews(true);
  }

  getGbProfile(): GbHardwareProfile {
    return this.gbProfile;
  }

  setGbDmgPalette(preset: GbDmgPalettePreset, customColors?: GbDmgPaletteColors): void {
    this.gbDmgPalettePreset =
      preset === "pocket-gray" || preset === "custom" ? preset : "classic-olive";
    if (customColors) {
      this.gbCustomDmgPalette = cloneGbDmgPalette(customColors);
    }
    const resolved = resolveGbDmgPalette(this.gbDmgPalettePreset, this.gbCustomDmgPalette);
    if (this.bridge.set_gb_dmg_palette) {
      this.bridge.set_gb_dmg_palette(packGbDmgPaletteRgb12(resolved));
      this.refreshLinearMemoryViews(false);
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
    this.bridge.set_gb_color_correction?.(this.gbColorCorrection);
    this.refreshLinearMemoryViews(false);
  }

  getGbColorCorrection(): boolean {
    return this.gbColorCorrection;
  }

  setPsxRegion(region: PsxRegion): void {
    this.psxRegion = region === "ntsc" || region === "pal" ? region : "auto";
    if (this.bridge.set_region) {
      this.bridge.set_region(this.psxRegion);
      this.refreshLinearMemoryViews(false);
    }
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
    this.bridge.set_video_options?.(
      this.psxVideoOptions.resolutionScale,
      this.psxVideoOptions.pgxpEnabled,
      this.psxVideoOptions.dithering,
      this.psxVideoOptions.trueColor24,
      this.psxVideoOptions.deinterlace === "bob",
    );
    this.refreshLinearMemoryViews(false);
  }

  getPsxVideoOptions(): PsxVideoOptions {
    return { ...this.psxVideoOptions };
  }

  setPsxControllerMode(mode: PsxControllerMode): void {
    this.psxControllerMode = mode === "digital" ? "digital" : "dualshock";
    this.bridge.set_controller_mode?.(this.psxControllerMode);
    this.refreshLinearMemoryViews(false);
  }

  getPsxControllerMode(): PsxControllerMode {
    return this.psxControllerMode;
  }

  setPc88Profile(profile: Pc88MachineProfile, mode: Pc88BootMode, scanlines200: boolean): void {
    const normProfile: Pc88MachineProfile = profile === "ma" ? "ma" : "mk2sr";
    const normMode: Pc88BootMode =
      mode === "v1h" || mode === "v1s" || mode === "n" ? mode : "v2";
    const normScanlines = Boolean(scanlines200);
    this.pc88Config = {
      profile: normProfile,
      mode: normMode,
      scanlines200: normScanlines,
    };
    this.rewindBufferedFrames = 0;
    if (this.bridge.set_pc88_profile) {
      this.bridge.set_pc88_profile(normProfile, normMode, normScanlines);
      this.refreshLinearMemoryViews(true);
    }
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
    if (typeof this.bridge.pc88_disk_count !== "function") {
      return null;
    }
    const rawCount = this.bridge.pc88_disk_count(slotId) >>> 0;
    const rawCurrent =
      typeof this.bridge.pc88_current_disk === "function"
        ? this.bridge.pc88_current_disk(slotId) >>> 0
        : 0;
    let diskNames: string[] = [];
    if (typeof this.bridge.pc88_disk_names_json === "function") {
      try {
        const parsed = JSON.parse(this.bridge.pc88_disk_names_json(slotId)) as unknown;
        if (Array.isArray(parsed)) {
          diskNames = parsed.map((entry) => (typeof entry === "string" ? entry : ""));
        }
      } catch {
        diskNames = [];
      }
    }
    const diskCount = Math.max(rawCount, diskNames.length);
    if (diskCount === 0) {
      return { slotId, diskCount: 0, currentDisk: 0, diskNames: [] };
    }
    while (diskNames.length < diskCount) {
      diskNames.push("");
    }
    const currentDisk = Math.max(0, Math.min(diskCount - 1, rawCurrent));
    return {
      slotId,
      diskCount,
      currentDisk,
      diskNames: diskNames.slice(0, diskCount),
    };
  }

  selectPc88Disk(slotId: number, diskIndex: number): Pc88DiskSlotInfo | null {
    if (this.descriptor.slug !== "pc88") return null;
    if (slotId !== PC88_MEDIA_SLOT.DRIVE_1 && slotId !== PC88_MEDIA_SLOT.DRIVE_2) {
      return null;
    }
    if (typeof this.bridge.pc88_select_disk === "function") {
      this.bridge.pc88_select_disk(slotId, Math.max(0, diskIndex | 0));
      this.refreshLinearMemoryViews(false);
    }
    return this.getPc88DiskInfo(slotId);
  }

  setPc98Profile(
    profile: Pc98MachineProfile,
    soundBoard: Pc98SoundBoard,
    scanlines24k: boolean,
  ): void {
    const prevProfile = this.pc98Config.profile;
    const prevSound = this.pc98Config.soundBoard;
    const normProfile: Pc98MachineProfile =
      profile === "pc9801vm" || profile === "pc9801vx" ? profile : "pc9821";
    const normSound: Pc98SoundBoard =
      soundBoard === "26k" || soundBoard === "86" || soundBoard === "86-cs4231"
        ? soundBoard
        : "auto";
    const normScanlines = Boolean(scanlines24k);
    const hardwareChanged = prevProfile !== normProfile || prevSound !== normSound;
    this.pc98Config = {
      profile: normProfile,
      soundBoard: normSound,
      scanlines24k: normScanlines,
    };
    if (hardwareChanged) {
      this.rewindBufferedFrames = 0;
    }
    if (this.bridge.set_pc98_profile) {
      this.bridge.set_pc98_profile(normProfile, normSound, normScanlines);
      this.refreshLinearMemoryViews(true);
    }
    if (this.descriptor.slug === "pc98") {
      const videoH = this.bridge.video_height(0);
      const fps =
        normProfile === "pc9821" && videoH >= PC98_DISPLAY_HEIGHT_31K
          ? PC98_FPS_31KHZ
          : PC98_FPS_24KHZ;
      this.descriptor = {
        ...this.descriptor,
        displayName: pc98ProfileDisplayName(normProfile),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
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
    if (typeof this.bridge.pc98_disk_count !== "function") {
      return null;
    }
    const rawCount = this.bridge.pc98_disk_count(slotId) >>> 0;
    const rawCurrent =
      typeof this.bridge.pc98_current_disk === "function"
        ? this.bridge.pc98_current_disk(slotId) >>> 0
        : 0;
    let diskNames: string[] = [];
    if (typeof this.bridge.pc98_disk_names_json === "function") {
      try {
        const parsed = JSON.parse(this.bridge.pc98_disk_names_json(slotId)) as unknown;
        if (Array.isArray(parsed)) {
          diskNames = parsed.map((entry) => (typeof entry === "string" ? entry : ""));
        }
      } catch {
        diskNames = [];
      }
    }
    const diskCount = Math.max(rawCount, diskNames.length);
    if (diskCount === 0) {
      return { slotId, diskCount: 0, currentDisk: 0, diskNames: [] };
    }
    while (diskNames.length < diskCount) {
      diskNames.push("");
    }
    const currentDisk = Math.max(0, Math.min(diskCount - 1, rawCurrent));
    return {
      slotId,
      diskCount,
      currentDisk,
      diskNames: diskNames.slice(0, diskCount),
    };
  }

  selectPc98Disk(slotId: number, diskIndex: number): Pc98DiskSlotInfo | null {
    if (this.descriptor.slug !== "pc98") return null;
    if (slotId !== PC98_MEDIA_SLOT.FDD0 && slotId !== PC98_MEDIA_SLOT.FDD1) {
      return null;
    }
    if (typeof this.bridge.pc98_select_disk === "function") {
      this.bridge.pc98_select_disk(slotId, Math.max(0, diskIndex | 0));
      this.refreshLinearMemoryViews(false);
    }
    return this.getPc98DiskInfo(slotId);
  }

  importCowOverlay(slotId: number, overlayBytes: Uint8Array): void {
    if (typeof this.bridge.import_cow_overlay === "function") {
      this.bridge.import_cow_overlay(slotId, overlayBytes);
      this.syncRewindFramesAfterReset();
      this.refreshLinearMemoryViews(true);
    }
  }

  exportCowOverlay(slotId: number): Uint8Array | null {
    if (typeof this.bridge.export_cow_overlay === "function") {
      const exported = this.bridge.export_cow_overlay(slotId);
      return exported && exported.byteLength > 0 ? new Uint8Array(exported) : null;
    }
    if (typeof this.bridge.export_media === "function") {
      const exported = this.bridge.export_media(slotId);
      return exported && exported.byteLength > 0 ? new Uint8Array(exported) : null;
    }
    return null;
  }

  getPc98CowStats(): Pc98CowStats | null {
    if (this.descriptor.slug !== "pc98") return null;
    if (typeof this.bridge.pc98_cow_stats_json !== "function") {
      return null;
    }
    try {
      const raw = JSON.parse(this.bridge.pc98_cow_stats_json()) as Record<string, unknown>;
      return {
        mounted: Boolean(raw.mounted),
        dirtyBlocks: Number(raw.dirtyBlocks ?? raw.dirty_blocks ?? 0) || 0,
        totalOverlayBytes: Number(raw.totalOverlayBytes ?? raw.total_overlay_bytes ?? 0) || 0,
        baseSizeBytes: Number(raw.baseSizeBytes ?? raw.base_size_bytes ?? 0) || 0,
      };
    } catch {
      return null;
    }
  }

  getPc98JitStats(): Pc98JitStats | null {
    if (this.descriptor.slug !== "pc98") return null;
    if (typeof this.bridge.pc98_jit_stats_json !== "function") {
      return null;
    }
    try {
      const raw = JSON.parse(this.bridge.pc98_jit_stats_json()) as Record<string, unknown>;
      return {
        enabled: Boolean(raw.enabled),
        blocksCompiled: Number(raw.blocksCompiled ?? raw.blocks_compiled ?? 0) || 0,
        blocksExecuted: Number(raw.blocksExecuted ?? raw.blocks_executed ?? 0) || 0,
        smcInvalidations: Number(raw.smcInvalidations ?? raw.smc_invalidations ?? 0) || 0,
        bailouts: Number(raw.bailouts ?? 0) || 0,
      };
    } catch {
      return null;
    }
  }

  mountPc98HostMedia(
    slotId: number,
    _name: string,
    sizeBytes: number,
    readFn: Pc98HostMediaReadFn,
  ): boolean {
    if (
      slotId !== PC98_MEDIA_SLOT.HDD0 &&
      slotId !== PC98_MEDIA_SLOT.CDROM
    ) {
      return false;
    }
    if (typeof this.bridge.mount_host_media !== "function") {
      return false;
    }
    const fn = this.bridge.mount_host_media as (
      slotId: number,
      sizeBytes: bigint,
      readFn: Pc98HostMediaReadFn,
    ) => void;
    fn.call(this.bridge, slotId, BigInt(Math.max(0, Math.floor(sizeBytes))), readFn);
    if (slotId === PC98_MEDIA_SLOT.HDD0) {
      this.activeWritableSlotIds.add(slotId);
    }
    this.rewindBufferedFrames = 0;
    this.refreshLinearMemoryViews(true);
    return true;
  }

  setX68kProfile(profile: X68kMachineProfile, ramMb?: number): void {
    const prevProfile = this.x68kConfig.profile;
    const prevRam = this.x68kConfig.ramMb;
    const normProfile: X68kMachineProfile =
      profile === "x68000-ace" || profile === "x68030" ? profile : "x68000-xvi";
    const normRam =
      ramMb !== undefined && Number.isFinite(ramMb)
        ? Math.max(X68K_RAM_MIN_MB, Math.min(X68K_RAM_MAX_MB, Math.round(ramMb)))
        : prevRam;

    this.x68kConfig = {
      ...this.x68kConfig,
      profile: normProfile,
      ramMb: normRam,
    };
    this.bridge.set_x68k_profile?.(normProfile);
    if (ramMb !== undefined) {
      this.bridge.set_x68k_ram_mb?.(normRam);
    }
    this.syncX68kHardwareRewind(prevProfile !== normProfile || prevRam !== normRam);
  }

  getX68kProfile(): X68kMachineProfile {
    return this.x68kConfig.profile;
  }

  setX68kRamMb(ramMb: number): void {
    const prevRam = this.x68kConfig.ramMb;
    const normRam = Number.isFinite(ramMb)
      ? Math.max(X68K_RAM_MIN_MB, Math.min(X68K_RAM_MAX_MB, Math.round(ramMb)))
      : prevRam;
    this.x68kConfig = {
      ...this.x68kConfig,
      ramMb: normRam,
    };
    this.bridge.set_x68k_ram_mb?.(normRam);
    this.syncX68kHardwareRewind(prevRam !== normRam);
  }

  getX68kRamMb(): number {
    return this.x68kConfig.ramMb;
  }

  setX68kVideoOptions(options: X68kVideoOptions): void {
    const norm: X68kVideoOptions = {
      textEnabled: Boolean(options.textEnabled),
      gvramEnabled: Boolean(options.gvramEnabled),
      spritesEnabled: Boolean(options.spritesEnabled),
      bgEnabled: Boolean(options.bgEnabled),
      extendedSpriteLimit: Boolean(options.extendedSpriteLimit),
    };
    this.x68kConfig = {
      ...this.x68kConfig,
      videoOptions: norm,
    };
    this.bridge.set_x68k_video_options?.(
      norm.textEnabled,
      norm.gvramEnabled,
      norm.spritesEnabled,
      norm.bgEnabled,
      norm.extendedSpriteLimit,
    );
    this.refreshLinearMemoryViews(false);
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

  getX68kCowStats(): X68kCowOverlayStats {
    if (typeof this.bridge.x68k_cow_stats_json === "function") {
      try {
        const raw = JSON.parse(this.bridge.x68k_cow_stats_json()) as Record<string, unknown>;
        const mounted = Boolean(raw.mounted);
        return {
          mounted,
          hddName:
            typeof raw.hddName === "string" && raw.hddName.length > 0
              ? raw.hddName
              : typeof raw.hdd_name === "string" && raw.hdd_name.length > 0
                ? raw.hdd_name
                : mounted
                  ? this.x68kHddName
                  : null,
          blockSizeBytes: Number(raw.blockSizeBytes ?? raw.block_size_bytes ?? 4096) || 4096,
          baseByteLength: Number(raw.baseByteLength ?? raw.base_byte_length ?? 0) || 0,
          dirtyBlockCount: Number(raw.dirtyBlockCount ?? raw.dirty_block_count ?? 0) || 0,
          overlayBytes: Number(raw.overlayBytes ?? raw.overlay_bytes ?? 0) || 0,
          dirty: Boolean(raw.dirty),
        };
      } catch {
        // Fallback to empty stats on malformed JSON
      }
    }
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

  exportX68kCowOverlay(): Uint8Array | null {
    if (typeof this.bridge.export_x68k_cow_overlay !== "function") {
      return null;
    }
    const bytes = this.bridge.export_x68k_cow_overlay();
    return bytes && bytes.byteLength > 0 ? new Uint8Array(bytes) : null;
  }

  importX68kCowOverlay(bytes: Uint8Array): void {
    this.bridge.import_x68k_cow_overlay?.(bytes);
    this.refreshLinearMemoryViews(false);
  }

  resetX68kCowOverlay(): void {
    this.bridge.reset_x68k_cow_overlay?.();
    this.refreshLinearMemoryViews(false);
  }

  private syncX68kHardwareRewind(hardwareChanged: boolean): void {
    if (this.descriptor.slug === "x68k") {
      const { profile, ramMb } = this.x68kConfig;
      const nextStride = ramMb >= 9 ? 6 : profile === "x68030" || ramMb >= 5 ? 5 : 4;
      this.descriptor = {
        ...this.descriptor,
        displayName: x68kProfileDisplayName(profile),
        defaultRewindStride: nextStride,
      };
      if (this.rewindStride !== nextStride) {
        this.setRewindConfig(this.rewindEnabled, this.rewindMaxMiB, nextStride);
      }
    }
    if (hardwareChanged || this.bridge.rewind_memory_bytes() === 0) {
      this.rewindBufferedFrames = 0;
    }
    this.refreshLinearMemoryViews(true);
  }

  swapPsxDisc(_name: string, bytes: Uint8Array, _totalSize?: number): void {
    if (typeof this.bridge.swap_disc === "function") {
      this.bridge.swap_disc(bytes, false);
    } else {
      this.bridge.mount_media(PSX_MEDIA_SLOT.DISC, bytes, false);
    }
    this.refreshLinearMemoryViews(true);
  }

  swapPsxHostDisc(name: string, handle: number, totalSize: number): boolean {
    if (typeof this.bridge.swap_host_disc === "function") {
      this.bridge.swap_host_disc(handle, totalSize);
      this.refreshLinearMemoryViews(true);
      return true;
    }
    return this.mountHostMedia(PSX_MEDIA_SLOT.DISC, name, handle, totalSize, false);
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
    this.bridge.set_pce_profile?.(this.pceProfile);
    if (this.descriptor.slug === "pce") {
      const nextStride = this.pceProfile === "arcade-card" ? 4 : 1;
      this.descriptor = {
        ...this.descriptor,
        defaultRewindStride: nextStride,
      };
      if (this.rewindStride !== nextStride) {
        this.setRewindConfig(this.rewindEnabled, this.rewindMaxMiB, nextStride);
      }
    }
    if (this.bridge.rewind_memory_bytes() === 0) {
      this.rewindBufferedFrames = 0;
    }
    this.refreshLinearMemoryViews(true);
  }

  getPceProfile(): PceHardwareProfile {
    return this.pceProfile;
  }

  setPceVideoOptions(options: PceVideoOptions): void {
    this.pceVideoOptions = {
      colorSpace: options.colorSpace === "composite" ? "composite" : "rgb",
      spriteLimit: Boolean(options.spriteLimit),
    };
    this.bridge.set_pce_video_options?.(
      this.pceVideoOptions.colorSpace,
      this.pceVideoOptions.spriteLimit,
    );
    this.refreshLinearMemoryViews(false);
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
    this.bridge.set_pce_pad_mode?.(
      this.pcePadConfig.mode,
      this.pcePadConfig.turboI,
      this.pcePadConfig.turboII,
    );
    this.refreshLinearMemoryViews(false);
  }

  getPcePadConfig(): PcePadConfig {
    return this.pcePadConfig;
  }

  setMdRegion(region: MdRegion): void {
    const norm: MdRegion =
      region === "ntsc-u" || region === "ntsc-j" || region === "pal" ? region : "auto";
    this.mdRegion = norm;
    if (this.bridge.set_region) {
      this.bridge.set_region(MD_REGION_CODE[norm]);
      this.refreshLinearMemoryViews(false);
    }
    if (this.descriptor.slug === "md") {
      const fps = norm === "pal" ? MD_PAL_FPS : MD_NTSC_FPS;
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
    const norm: MdPadMode = mode === "3button" ? "3button" : "6button";
    this.mdPadMode = norm;
    this.bridge.set_pad_mode?.(norm === "6button");
    this.refreshLinearMemoryViews(false);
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
    this.bridge.set_video_options?.(
      this.mdVideoOptions.deinterlace === "bob",
      this.mdVideoOptions.compositeBlend,
      this.mdVideoOptions.spriteLimit,
      this.mdVideoOptions.ym2612Ladder,
    );
    this.refreshLinearMemoryViews(false);
  }

  getMdVideoOptions(): MdVideoOptions {
    return { ...this.mdVideoOptions };
  }

  get handlesNativeSmsColorCorrection(): boolean {
    return typeof this.bridge.set_video_options === "function";
  }

  setSmsProfile(profile: SmsProfile): void {
    const norm: SmsProfile =
      profile === "sms-ntsc" ||
      profile === "sms-pal" ||
      profile === "sms-japan-fm" ||
      profile === "game-gear" ||
      profile === "sg1000"
        ? profile
        : "auto";
    this.smsProfile = norm;
    this.bridge.set_profile?.(SMS_PROFILE_CODE[norm]);
    if (this.descriptor.slug === "sms") {
      const fps = norm === "sms-pal" ? SMS_PAL_FPS : SMS_NTSC_FPS;
      this.descriptor = {
        ...this.descriptor,
        displayName: smsProfileDisplayName(norm),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    if (this.bridge.rewind_memory_bytes() === 0) {
      this.rewindBufferedFrames = 0;
    }
    this.refreshLinearMemoryViews(true);
  }

  getSmsProfile(): SmsProfile {
    return this.smsProfile;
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
    this.bridge.set_video_options?.(
      SMS_FM_MODE_CODE[this.smsVideoOptions.fmSoundUnit],
      this.smsVideoOptions.spriteLimit,
      this.smsVideoOptions.ggLcdColorCorrection,
    );
    this.refreshLinearMemoryViews(false);
  }

  getSmsVideoOptions(): SmsVideoOptions {
    return { ...this.smsVideoOptions };
  }

  setN64Region(region: N64Region): void {
    const norm: N64Region = region === "ntsc" || region === "pal" ? region : "auto";
    this.n64Config = { ...this.n64Config, region: norm };
    this.bridge.set_region?.(norm);
    if (this.descriptor.slug === "n64") {
      const fps = norm === "pal" ? N64_PAL_FPS : N64_NTSC_FPS;
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    this.refreshLinearMemoryViews(false);
  }

  getN64Region(): N64Region {
    return this.n64Config.region;
  }

  setN64RspMode(mode: N64RspMode): void {
    const norm: N64RspMode = mode === "hle" ? "hle" : "lle";
    this.n64Config = { ...this.n64Config, rspMode: norm };
    this.bridge.set_n64_rsp_mode?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setN64RdpMode(mode: N64RdpMode): void {
    const norm: N64RdpMode = mode === "hle" ? "hle" : "webgpu-lle";
    this.n64Config = {
      ...this.n64Config,
      videoOptions: { ...this.n64Config.videoOptions, rdpMode: norm },
    };
    this.bridge.set_n64_rdp_mode?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setN64ExpansionPak(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.n64Config = { ...this.n64Config, expansionPak: norm };
    this.bridge.set_n64_expansion_pak?.(norm);
    if (this.descriptor.slug === "n64") {
      this.descriptor = {
        ...this.descriptor,
        defaultRewindStride: norm ? 8 : 6,
      };
    }
    this.refreshLinearMemoryViews(true);
  }

  setN64VideoOptions(options: N64VideoOptions): void {
    const rawScale = options.internalScale;
    const internalScale: 1 | 2 | 3 | 4 =
      rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
    const next: N64VideoOptions = {
      internalScale,
      rdpMode: options.rdpMode === "hle" ? "hle" : "webgpu-lle",
      viAaDivot: Boolean(options.viAaDivot),
      viGamma: Boolean(options.viGamma),
      widescreen16x9: Boolean(options.widescreen16x9),
    };
    this.n64Config = { ...this.n64Config, videoOptions: next };
    this.bridge.set_n64_rdp_mode?.(next.rdpMode);
    this.bridge.set_n64_video_options?.(
      next.internalScale,
      next.viAaDivot,
      next.viGamma,
      next.widescreen16x9,
    );
    this.refreshLinearMemoryViews(false);
  }

  setN64ControllerPak(port: number, pak: N64PakKind): void {
    if (port < 0 || port > 3) return;
    const norm: N64PakKind = pak === "mempak" || pak === "rumble" ? pak : "none";
    const nextPaks: N64ControllerPaks = [...this.n64Config.controllerPaks];
    nextPaks[port] = norm;
    this.n64Config = { ...this.n64Config, controllerPaks: nextPaks };
    this.bridge.set_n64_controller_pak?.(port, norm);
    this.refreshLinearMemoryViews(false);
  }

  setN64Config(config: N64RuntimeConfig): void {
    this.setN64Region(config.region);
    this.setN64RspMode(config.rspMode);
    this.setN64ExpansionPak(config.expansionPak);
    this.setN64VideoOptions(config.videoOptions);
    for (let p = 0; p < 4; p++) {
      this.setN64ControllerPak(p, config.controllerPaks[p] ?? "none");
    }
    this.bridge.set_n64_config?.(
      this.n64Config.rspMode,
      this.n64Config.videoOptions.rdpMode,
      this.n64Config.expansionPak,
      this.n64Config.videoOptions.internalScale,
      this.n64Config.videoOptions.viAaDivot,
      this.n64Config.videoOptions.viGamma,
      this.n64Config.videoOptions.widescreen16x9,
    );
    this.refreshLinearMemoryViews(false);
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

  setDcRegion(region: DcRegion): void {
    const norm: DcRegion =
      region === "ntsc-u" || region === "ntsc-j" || region === "pal" ? region : "auto";
    this.dcConfig = { ...this.dcConfig, region: norm };
    this.bridge.set_region?.(norm);
    if (this.descriptor.slug === "dc") {
      const fps = resolveDcNativeFps(norm, this.dcConfig.cable);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    this.refreshLinearMemoryViews(false);
  }

  getDcRegion(): DcRegion {
    return this.dcConfig.region;
  }

  setDcCable(cable: DcCableKind): void {
    const norm: DcCableKind = cable === "rgb" || cable === "composite" ? cable : "vga";
    this.dcConfig = { ...this.dcConfig, cable: norm };
    this.bridge.set_dc_cable?.(norm);
    if (this.descriptor.slug === "dc") {
      const fps = resolveDcNativeFps(this.dcConfig.region, norm);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    this.refreshLinearMemoryViews(false);
  }

  setDcVideoOptions(options: DcVideoOptions): void {
    const rawScale = options.internalScale;
    const internalScale: Dc3dScale =
      rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
    const next: DcVideoOptions = {
      internalScale,
      oitEnabled: Boolean(options.oitEnabled),
      modifierVolumes: Boolean(options.modifierVolumes),
      widescreen16x9: Boolean(options.widescreen16x9),
      showVmuLcd: Boolean(options.showVmuLcd),
    };
    this.dcConfig = { ...this.dcConfig, videoOptions: next };
    this.bridge.set_dc_video_options?.(
      next.internalScale,
      next.oitEnabled,
      next.modifierVolumes,
      next.widescreen16x9,
      next.showVmuLcd,
    );
    this.refreshLinearMemoryViews(false);
  }

  setDcMaplePort(port: number, slot: DcMapleSlotKind): void {
    if (port < 0 || port > 3) return;
    const norm: DcMapleSlotKind =
      slot === "vmu-only" || slot === "rumble-only" || slot === "none" ? slot : "vmu-rumble";
    const nextPorts: DcMaplePorts = [...this.dcConfig.maplePorts];
    nextPorts[port] = norm;
    this.dcConfig = { ...this.dcConfig, maplePorts: nextPorts };
    this.bridge.set_dc_maple_port?.(port, norm);
    this.refreshLinearMemoryViews(false);
  }

  setDcConfig(config: DcRuntimeConfig): void {
    this.setDcRegion(config.region);
    this.setDcCable(config.cable);
    this.setDcVideoOptions(config.videoOptions);
    for (let p = 0; p < 4; p++) {
      this.setDcMaplePort(p, config.maplePorts[p] ?? "vmu-rumble");
    }
    this.bridge.set_dc_config?.(
      this.dcConfig.region,
      this.dcConfig.cable,
      this.dcConfig.videoOptions.internalScale,
      this.dcConfig.videoOptions.oitEnabled,
      this.dcConfig.videoOptions.modifierVolumes,
      this.dcConfig.videoOptions.widescreen16x9,
      this.dcConfig.videoOptions.showVmuLcd,
    );
    this.refreshLinearMemoryViews(false);
  }

  getDcConfig(): DcRuntimeConfig {
    return {
      region: this.dcConfig.region,
      cable: this.dcConfig.cable,
      maplePorts: [...this.dcConfig.maplePorts] as DcMaplePorts,
      videoOptions: { ...this.dcConfig.videoOptions },
    };
  }

  swapDcDisc(_name: string, bytes: Uint8Array, _totalSize?: number): void {
    if (typeof this.bridge.swap_disc === "function") {
      this.bridge.swap_disc(bytes, false);
    } else {
      this.bridge.mount_media(DC_MEDIA_SLOT.DISC, bytes, false);
    }
    this.refreshLinearMemoryViews(true);
  }

  swapDcHostDisc(name: string, handle: number, totalSize: number): boolean {
    if (typeof this.bridge.swap_host_disc === "function") {
      this.bridge.swap_host_disc(handle, totalSize);
      this.refreshLinearMemoryViews(true);
      return true;
    }
    return this.mountHostMedia(DC_MEDIA_SLOT.DISC, name, handle, totalSize, false);
  }

  mountDcGdiTrack(name: string, bytes: Uint8Array): boolean {
    if (typeof this.bridge.mount_gdi_track !== "function") {
      return false;
    }
    this.bridge.mount_gdi_track(name, bytes);
    this.refreshLinearMemoryViews(true);
    return true;
  }

  loadDcGdiManifest(gdiText: string): boolean {
    if (typeof this.bridge.load_gdi_manifest !== "function") {
      return false;
    }
    this.bridge.load_gdi_manifest(gdiText);
    this.rewindBufferedFrames = 0;
    this.refreshLinearMemoryViews(true);
    return true;
  }

  setSaturnRegion(region: SaturnRegion): void {
    const norm: SaturnRegion =
      region === "ntsc-j" || region === "ntsc-u" || region === "pal" ? region : "auto";
    this.saturnConfig = { ...this.saturnConfig, region: norm };
    this.bridge.set_region?.(norm);
    if (this.descriptor.slug === "saturn") {
      const fps = resolveSaturnNativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    this.refreshLinearMemoryViews(false);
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
    this.bridge.set_saturn_cart_slot?.(norm);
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
    this.refreshLinearMemoryViews(true);
  }

  setSaturnPadMode(padMode: SaturnPadMode): void {
    const norm: SaturnPadMode = padMode === "3d-pad" ? "3d-pad" : "standard-6btn";
    this.saturnConfig = { ...this.saturnConfig, padMode: norm };
    this.bridge.set_saturn_pad_mode?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setSaturnUseWasmJit(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.saturnConfig = { ...this.saturnConfig, useWasmJit: norm };
    this.bridge.set_use_wasm_jit?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setSaturnVideoOptions(options: SaturnVideoOptions): void {
    const rawScale = options.internalScale;
    const internalScale: Saturn3dScale =
      rawScale === 2 || rawScale === 3 || rawScale === 4 ? rawScale : 1;
    const next: SaturnVideoOptions = {
      internalScale,
      meshSmoothAlpha: Boolean(options.meshSmoothAlpha),
      deinterlace: options.deinterlace === "bob" ? "bob" : "weave",
    };
    this.saturnConfig = { ...this.saturnConfig, videoOptions: next };
    this.bridge.set_saturn_video_options?.(
      next.internalScale,
      next.meshSmoothAlpha,
      next.deinterlace === "bob",
    );
    this.refreshLinearMemoryViews(false);
  }

  setSaturnConfig(config: SaturnRuntimeConfig): void {
    this.setSaturnRegion(config.region);
    this.setSaturnCartSlot(config.cartSlot);
    this.setSaturnPadMode(config.padMode);
    this.setSaturnUseWasmJit(config.useWasmJit);
    this.setSaturnVideoOptions(config.videoOptions);
    this.bridge.set_saturn_config?.(
      this.saturnConfig.region,
      this.saturnConfig.cartSlot,
      this.saturnConfig.padMode,
      this.saturnConfig.videoOptions.internalScale,
      this.saturnConfig.videoOptions.meshSmoothAlpha,
      this.saturnConfig.videoOptions.deinterlace === "bob",
      this.saturnConfig.useWasmJit,
    );
    this.refreshLinearMemoryViews(false);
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

  swapSaturnDisc(_name: string, bytes: Uint8Array, _totalSize?: number): void {
    if (typeof this.bridge.swap_disc === "function") {
      this.bridge.swap_disc(bytes, false);
    } else {
      this.bridge.mount_media(SATURN_MEDIA_SLOT.DISC, bytes, false);
    }
    this.refreshLinearMemoryViews(true);
  }

  swapSaturnHostDisc(name: string, handle: number, totalSize: number): boolean {
    if (typeof this.bridge.swap_host_disc === "function") {
      this.bridge.swap_host_disc(handle, totalSize);
      this.refreshLinearMemoryViews(true);
      return true;
    }
    return this.mountHostMedia(SATURN_MEDIA_SLOT.DISC, name, handle, totalSize, false);
  }

  mountSaturnCueTrack(name: string, bytes: Uint8Array): boolean {
    if (typeof this.bridge.mount_cue_track !== "function") {
      return false;
    }
    this.bridge.mount_cue_track(name, bytes);
    this.refreshLinearMemoryViews(true);
    return true;
  }

  loadSaturnCueManifest(cueText: string): boolean {
    if (typeof this.bridge.load_cue_manifest !== "function") {
      return false;
    }
    this.bridge.load_cue_manifest(cueText);
    this.rewindBufferedFrames = 0;
    this.refreshLinearMemoryViews(true);
    return true;
  }

  setSega32xRegion(region: Sega32xRegion): void {
    const norm: Sega32xRegion =
      region === "ntsc-u" || region === "ntsc-j" || region === "pal" ? region : "auto";
    this.sega32xConfig = { ...this.sega32xConfig, region: norm };
    this.bridge.set_region?.(norm);
    if (this.descriptor.slug === "32x") {
      const fps = resolveSega32xNativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    this.refreshLinearMemoryViews(false);
  }

  getSega32xRegion(): Sega32xRegion {
    return this.sega32xConfig.region;
  }

  setSega32xPadMode(mode: Sega32xPadMode): void {
    const norm: Sega32xPadMode = mode === "3button" ? "3button" : "6button";
    this.sega32xConfig = { ...this.sega32xConfig, padMode: norm };
    this.bridge.set_pad_mode?.(norm === "6button");
    this.refreshLinearMemoryViews(false);
  }

  getSega32xPadMode(): Sega32xPadMode {
    return this.sega32xConfig.padMode;
  }

  setSega32xUseWasmJit(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.sega32xConfig = { ...this.sega32xConfig, useWasmJit: norm };
    this.bridge.set_use_wasm_jit?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setSega32xVideoOptions(options: Sega32xVideoOptions): void {
    const next: Sega32xVideoOptions = {
      compositeBlend: Boolean(options.compositeBlend),
    };
    this.sega32xConfig = { ...this.sega32xConfig, videoOptions: next };
    if (typeof this.bridge.set_32x_video_options === "function") {
      this.bridge.set_32x_video_options(next.compositeBlend);
    } else {
      this.bridge.set_video_options?.(next.compositeBlend);
    }
    this.refreshLinearMemoryViews(false);
  }

  getSega32xVideoOptions(): Sega32xVideoOptions {
    return { ...this.sega32xConfig.videoOptions };
  }

  setSega32xConfig(config: Sega32xRuntimeConfig): void {
    this.setSega32xRegion(config.region);
    this.setSega32xPadMode(config.padMode);
    this.setSega32xUseWasmJit(config.useWasmJit);
    this.setSega32xVideoOptions(config.videoOptions);
    this.bridge.set_32x_config?.(
      this.sega32xConfig.region,
      this.sega32xConfig.padMode === "6button",
      this.sega32xConfig.videoOptions.compositeBlend,
      this.sega32xConfig.useWasmJit,
    );
    this.refreshLinearMemoryViews(false);
  }

  getSega32xConfig(): Sega32xRuntimeConfig {
    return {
      region: this.sega32xConfig.region,
      padMode: this.sega32xConfig.padMode,
      useWasmJit: this.sega32xConfig.useWasmJit,
      videoOptions: { ...this.sega32xConfig.videoOptions },
    };
  }

  setNeoGeoMachineMode(machineMode: NeoGeoMachineMode): void {
    const norm: NeoGeoMachineMode = machineMode === "mvs" ? "mvs" : "aes";
    this.neogeoConfig = { ...this.neogeoConfig, machineMode: norm };
    this.bridge.set_neogeo_machine_mode?.(norm);
    if (this.descriptor.slug === "neogeo") {
      const fps = resolveNeoGeoNativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setNeoGeoRegion(region: NeoGeoRegion): void {
    const norm: NeoGeoRegion = region === "jp" || region === "eu" ? region : "us";
    this.neogeoConfig = { ...this.neogeoConfig, region: norm };
    if (typeof this.bridge.set_neogeo_region === "function") {
      this.bridge.set_neogeo_region(norm);
    } else {
      this.bridge.set_region?.(norm);
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setNeoGeoVideoOptions(cropOverscan: boolean, spriteLimit: boolean): void {
    const crop = Boolean(cropOverscan);
    const limit = Boolean(spriteLimit);
    this.neogeoConfig = { ...this.neogeoConfig, cropOverscan: crop, spriteLimit: limit };
    if (typeof this.bridge.set_neogeo_video_options === "function") {
      this.bridge.set_neogeo_video_options(crop, limit);
    } else {
      this.bridge.set_video_options?.(crop, limit);
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setNeoGeoBiosMode(biosMode: NeoGeoBiosMode): void {
    const norm: NeoGeoBiosMode =
      biosMode === "hle" || biosMode === "bios" ? biosMode : "auto";
    this.neogeoConfig = { ...this.neogeoConfig, biosMode: norm };
    this.bridge.set_neogeo_bios_mode?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setNeoGeoDipSwitches(dipSwitches: number): void {
    const norm = Math.max(0, Math.min(255, Math.trunc(Number(dipSwitches) || 0)));
    this.neogeoConfig = { ...this.neogeoConfig, dipSwitches: norm };
    this.bridge.set_neogeo_dip_switches?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setNeoGeoConfig(config: NeoGeoRuntimeConfig): void {
    const machineMode: NeoGeoMachineMode = config.machineMode === "mvs" ? "mvs" : "aes";
    const region: NeoGeoRegion =
      config.region === "jp" || config.region === "eu" ? config.region : "us";
    const cropOverscan = Boolean(config.cropOverscan);
    const spriteLimit = Boolean(config.spriteLimit);
    const biosMode: NeoGeoBiosMode =
      config.biosMode === "hle" || config.biosMode === "bios" ? config.biosMode : "auto";
    const dipSwitches = Math.max(0, Math.min(255, Math.trunc(Number(config.dipSwitches) || 0)));
    this.neogeoConfig = {
      machineMode,
      region,
      cropOverscan,
      spriteLimit,
      biosMode,
      dipSwitches,
    };
    if (this.descriptor.slug === "neogeo") {
      const fps = resolveNeoGeoNativeFps(machineMode);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    if (typeof this.bridge.set_neogeo_config === "function") {
      this.bridge.set_neogeo_config(
        machineMode,
        region,
        cropOverscan,
        spriteLimit,
        biosMode,
        dipSwitches,
      );
    } else {
      this.bridge.set_neogeo_machine_mode?.(machineMode);
      if (typeof this.bridge.set_neogeo_region === "function") {
        this.bridge.set_neogeo_region(region);
      } else {
        this.bridge.set_region?.(region);
      }
      if (typeof this.bridge.set_neogeo_video_options === "function") {
        this.bridge.set_neogeo_video_options(cropOverscan, spriteLimit);
      } else {
        this.bridge.set_video_options?.(cropOverscan, spriteLimit);
      }
      this.bridge.set_neogeo_bios_mode?.(biosMode);
      this.bridge.set_neogeo_dip_switches?.(dipSwitches);
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  getNeoGeoConfig(): NeoGeoRuntimeConfig {
    return { ...this.neogeoConfig };
  }

  setCpsBoard(board: CpsBoardProfile): void {
    const norm: CpsBoardProfile =
      board === "cps1" || board === "cps1-qsound" || board === "cps2" ? board : "auto";
    this.cpsConfig = { ...this.cpsConfig, board: norm };
    this.bridge.set_cps_board?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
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
    this.bridge.set_cps_rotation?.(normRot, normCtrl);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setCpsPlayers(players: CpsPlayers): void {
    const norm: CpsPlayers = Number(players) === 4 ? 4 : 2;
    this.cpsConfig = { ...this.cpsConfig, players: norm };
    this.bridge.set_cps_players?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setCpsRegion(region: CpsRegion): void {
    const norm: CpsRegion = region === "jp" || region === "eu" ? region : "us";
    this.cpsConfig = { ...this.cpsConfig, region: norm };
    if (typeof this.bridge.set_cps_region === "function") {
      this.bridge.set_cps_region(norm);
    } else {
      this.bridge.set_region?.(norm);
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setCpsQsoundEcho(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.cpsConfig = { ...this.cpsConfig, qsoundEcho: norm };
    this.bridge.set_cps_qsound_echo?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setCpsDips(dipA: number, dipB: number, dipC: number): void {
    const a = Math.max(0, Math.min(255, Math.trunc(Number(dipA) || 0)));
    const b = Math.max(0, Math.min(255, Math.trunc(Number(dipB) || 0)));
    const c = Math.max(0, Math.min(255, Math.trunc(Number(dipC) || 0)));
    this.cpsConfig = { ...this.cpsConfig, dipA: a, dipB: b, dipC: c };
    this.bridge.set_cps_dips?.(a, b, c);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setCpsConfig(config: CpsRuntimeConfig): void {
    const board: CpsBoardProfile =
      config.board === "cps1" || config.board === "cps1-qsound" || config.board === "cps2"
        ? config.board
        : "auto";
    const rotation: CpsRotation =
      config.rotation === "tate-cw" || config.rotation === "tate-ccw"
        ? config.rotation
        : "normal";
    const tateRotateControls = Boolean(config.tateRotateControls);
    const players: CpsPlayers = Number(config.players) === 4 ? 4 : 2;
    const region: CpsRegion =
      config.region === "jp" || config.region === "eu" ? config.region : "us";
    const qsoundEcho = Boolean(config.qsoundEcho);
    const dipA = Math.max(0, Math.min(255, Math.trunc(Number(config.dipA) || 0)));
    const dipB = Math.max(0, Math.min(255, Math.trunc(Number(config.dipB) || 0)));
    const dipC = Math.max(0, Math.min(255, Math.trunc(Number(config.dipC) || 0)));
    this.cpsConfig = {
      board,
      rotation,
      tateRotateControls,
      players,
      region,
      qsoundEcho,
      dipA,
      dipB,
      dipC,
    };
    if (typeof this.bridge.set_cps_config === "function") {
      this.bridge.set_cps_config(
        board,
        rotation,
        tateRotateControls,
        players,
        region,
        qsoundEcho,
        dipA,
        dipB,
        dipC,
      );
    } else {
      this.bridge.set_cps_board?.(board);
      this.bridge.set_cps_rotation?.(rotation, tateRotateControls);
      this.bridge.set_cps_players?.(players);
      if (typeof this.bridge.set_cps_region === "function") {
        this.bridge.set_cps_region(region);
      } else {
        this.bridge.set_region?.(region);
      }
      this.bridge.set_cps_qsound_echo?.(qsoundEcho);
      this.bridge.set_cps_dips?.(dipA, dipB, dipC);
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  getCpsConfig(): CpsRuntimeConfig {
    return { ...this.cpsConfig };
  }

  setWsModel(model: WsModel): void {
    const norm: WsModel =
      model === "mono" || model === "color" || model === "swancrystal" ? model : "auto";
    this.wsConfig = { ...this.wsConfig, model: norm };
    this.bridge.set_ws_model?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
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
    this.bridge.set_ws_orientation?.(normOri, normRot);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setWsVideoOptions(lcdColorCorrection: boolean, lcdPersistence: boolean): void {
    const cc = Boolean(lcdColorCorrection);
    const pers = Boolean(lcdPersistence);
    this.wsConfig = {
      ...this.wsConfig,
      lcdColorCorrection: cc,
      lcdPersistence: pers,
    };
    if (typeof this.bridge.set_ws_video_options === "function") {
      this.bridge.set_ws_video_options(cc, pers);
    } else {
      this.bridge.set_video_options?.(cc, pers);
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setWsMonoPalette(monoPalette: WsMonoPalette): void {
    const norm: WsMonoPalette =
      monoPalette === "grayscale" || monoPalette === "amber" ? monoPalette : "classic";
    this.wsConfig = { ...this.wsConfig, monoPalette: norm };
    this.bridge.set_ws_mono_palette?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setWsConfig(config: WsRuntimeConfig): void {
    const model: WsModel =
      config.model === "mono" || config.model === "color" || config.model === "swancrystal"
        ? config.model
        : "auto";
    const orientation: WsOrientation =
      config.orientation === "horizontal" || config.orientation === "vertical"
        ? config.orientation
        : "auto";
    const autoRotateControls = Boolean(config.autoRotateControls);
    const lcdColorCorrection = Boolean(config.lcdColorCorrection);
    const lcdPersistence = Boolean(config.lcdPersistence);
    const monoPalette: WsMonoPalette =
      config.monoPalette === "grayscale" || config.monoPalette === "amber"
        ? config.monoPalette
        : "classic";
    this.wsConfig = {
      model,
      orientation,
      autoRotateControls,
      lcdColorCorrection,
      lcdPersistence,
      monoPalette,
    };
    if (typeof this.bridge.set_ws_config === "function") {
      this.bridge.set_ws_config(
        model,
        orientation,
        autoRotateControls,
        lcdColorCorrection,
        lcdPersistence,
        monoPalette,
      );
    } else {
      this.bridge.set_ws_model?.(model);
      this.bridge.set_ws_orientation?.(orientation, autoRotateControls);
      if (typeof this.bridge.set_ws_video_options === "function") {
        this.bridge.set_ws_video_options(lcdColorCorrection, lcdPersistence);
      } else {
        this.bridge.set_video_options?.(lcdColorCorrection, lcdPersistence);
      }
      this.bridge.set_ws_mono_palette?.(monoPalette);
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  getWsConfig(): WsRuntimeConfig {
    return { ...this.wsConfig };
  }

  setNgpModel(model: NgpModel): void {
    const norm: NgpModel = model === "mono" || model === "color" ? model : "auto";
    this.ngpConfig = { ...this.ngpConfig, model: norm };
    this.bridge.set_ngp_model?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setNgpLanguage(language: NgpLanguage): void {
    const norm: NgpLanguage = language === "jp" ? "jp" : "en";
    this.ngpConfig = { ...this.ngpConfig, language: norm };
    this.bridge.set_ngp_language?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setNgpVideoOptions(lcdColorCorrection: boolean, monoPalette: NgpMonoPalette): void {
    const cc = Boolean(lcdColorCorrection);
    const pal: NgpMonoPalette =
      monoPalette === "k1ge-green" ||
      monoPalette === "k1ge-amber" ||
      monoPalette === "k1ge-red"
        ? monoPalette
        : "grayscale";
    this.ngpConfig = { ...this.ngpConfig, lcdColorCorrection: cc, monoPalette: pal };
    this.bridge.set_ngp_video_options?.(cc, pal);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setNgpBiosMode(biosMode: NgpBiosMode): void {
    const norm: NgpBiosMode = biosMode === "hle" || biosMode === "bios" ? biosMode : "auto";
    this.ngpConfig = { ...this.ngpConfig, biosMode: norm };
    this.bridge.set_ngp_bios_mode?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setNgpConfig(config: NgpRuntimeConfig): void {
    const model: NgpModel =
      config.model === "mono" || config.model === "color" ? config.model : "auto";
    const language: NgpLanguage = config.language === "jp" ? "jp" : "en";
    const lcdColorCorrection = Boolean(config.lcdColorCorrection);
    const monoPalette: NgpMonoPalette =
      config.monoPalette === "k1ge-green" ||
      config.monoPalette === "k1ge-amber" ||
      config.monoPalette === "k1ge-red"
        ? config.monoPalette
        : "grayscale";
    const biosMode: NgpBiosMode =
      config.biosMode === "hle" || config.biosMode === "bios" ? config.biosMode : "auto";
    this.ngpConfig = {
      model,
      language,
      lcdColorCorrection,
      monoPalette,
      biosMode,
    };
    if (typeof this.bridge.set_ngp_config === "function") {
      this.bridge.set_ngp_config(model, language, lcdColorCorrection, monoPalette, biosMode);
    } else {
      this.bridge.set_ngp_model?.(model);
      this.bridge.set_ngp_language?.(language);
      this.bridge.set_ngp_video_options?.(lcdColorCorrection, monoPalette);
      this.bridge.set_ngp_bios_mode?.(biosMode);
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  getNgpConfig(): NgpRuntimeConfig {
    return { ...this.ngpConfig };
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
    this.bridge.set_vb_stereo_mode?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setVbEyeSelect(eyeSelect: VbEyeSelect): void {
    const norm: VbEyeSelect = eyeSelect === "right" ? "right" : "left";
    this.vbConfig = { ...this.vbConfig, eyeSelect: norm };
    this.bridge.set_vb_eye_select?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setVbAnaglyphGhosting(ghosting: number): void {
    const norm = Math.max(0, Math.min(100, Math.round(Number(ghosting) || 0)));
    this.vbConfig = { ...this.vbConfig, anaglyphGhosting: norm };
    this.bridge.set_vb_anaglyph_ghosting?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setVbParallaxScale(scale: number): void {
    const raw = Number(scale);
    const norm = Number.isFinite(raw) ? Math.max(0, Math.min(200, Math.round(raw))) : 100;
    this.vbConfig = { ...this.vbConfig, parallaxScale: norm };
    this.bridge.set_vb_parallax_scale?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setVbConfig(config: VbRuntimeConfig): void {
    const stereoMode: VbStereoMode =
      config.stereoMode === "2d-red" ||
      config.stereoMode === "2d-grayscale" ||
      config.stereoMode === "sbs-3d" ||
      config.stereoMode === "anaglyph-red-blue"
        ? config.stereoMode
        : "anaglyph-red-cyan";
    const eyeSelect: VbEyeSelect = config.eyeSelect === "right" ? "right" : "left";
    const rawGhost = Number(config.anaglyphGhosting);
    const anaglyphGhosting = Number.isFinite(rawGhost)
      ? Math.max(0, Math.min(100, Math.round(rawGhost)))
      : DEFAULT_VB_RUNTIME_CONFIG.anaglyphGhosting;
    const rawParallax = Number(config.parallaxScale);
    const parallaxScale = Number.isFinite(rawParallax)
      ? Math.max(0, Math.min(200, Math.round(rawParallax)))
      : DEFAULT_VB_RUNTIME_CONFIG.parallaxScale;
    this.vbConfig = {
      stereoMode,
      eyeSelect,
      anaglyphGhosting,
      parallaxScale,
    };
    if (typeof this.bridge.set_vb_config === "function") {
      this.bridge.set_vb_config(stereoMode, eyeSelect, anaglyphGhosting, parallaxScale);
    } else {
      this.bridge.set_vb_stereo_mode?.(stereoMode);
      this.bridge.set_vb_eye_select?.(eyeSelect);
      this.bridge.set_vb_anaglyph_ghosting?.(anaglyphGhosting);
      this.bridge.set_vb_parallax_scale?.(parallaxScale);
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  getVbConfig(): VbRuntimeConfig {
    return { ...this.vbConfig };
  }

  setDosProfile(profile: DosMachineProfile, ramMb?: number): void {
    const prevProfile = this.dosConfig.profile;
    const prevRam = this.dosConfig.ramMb;
    const normProfile: DosMachineProfile =
      profile === "pcxt8086" || profile === "pcat286" ? profile : "pc386dx";
    const rawRam = ramMb ?? prevRam;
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
    this.bridge.set_dos_profile?.(normProfile, normRam);
    if (this.descriptor.slug === "dos") {
      const fps = normProfile === "pcxt8086" ? DOS_FPS_60 : DOS_FPS_VGA_70;
      const nextStride = normRam >= 32 ? 8 : normRam >= 16 ? 6 : normRam >= 4 ? 5 : 4;
      this.descriptor = {
        ...this.descriptor,
        displayName: dosProfileDisplayName(normProfile),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
        defaultRewindStride: nextStride,
      };
      if (this.rewindStride !== nextStride) {
        this.setRewindConfig(this.rewindEnabled, this.rewindMaxMiB, nextStride);
      }
    }
    if (prevProfile !== normProfile || prevRam !== normRam) {
      this.rewindBufferedFrames = 0;
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setDosVideoOptions(cgaComposite: boolean): void {
    const norm = Boolean(cgaComposite);
    this.dosConfig = { ...this.dosConfig, cgaComposite: norm };
    this.bridge.set_dos_video_options?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setDosUseWasmJit(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.dosConfig = { ...this.dosConfig, useWasmJit: norm };
    this.bridge.set_use_wasm_jit?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setDosConfig(config: DosRuntimeConfig): void {
    const prevProfile = this.dosConfig.profile;
    const prevRam = this.dosConfig.ramMb;
    const profile: DosMachineProfile =
      config.profile === "pcxt8086" || config.profile === "pcat286" ? config.profile : "pc386dx";
    const clamped = Number.isFinite(config.ramMb)
      ? Math.max(DOS_RAM_MIN_MB, Math.min(DOS_RAM_MAX_MB, Math.round(config.ramMb)))
      : DEFAULT_DOS_RUNTIME_CONFIG.ramMb;
    const ramMb =
      profile === "pcxt8086" ? 1 : profile === "pcat286" ? Math.min(4, clamped) : clamped;
    const cgaComposite = Boolean(config.cgaComposite);
    const useWasmJit = Boolean(config.useWasmJit);
    this.dosConfig = { profile, ramMb, cgaComposite, useWasmJit };

    if (typeof this.bridge.set_dos_config === "function") {
      this.bridge.set_dos_config(profile, ramMb, cgaComposite, useWasmJit);
    } else {
      this.bridge.set_dos_profile?.(profile, ramMb);
      this.bridge.set_dos_video_options?.(cgaComposite);
      this.bridge.set_use_wasm_jit?.(useWasmJit);
    }
    if (this.descriptor.slug === "dos") {
      const fps = profile === "pcxt8086" ? DOS_FPS_60 : DOS_FPS_VGA_70;
      const nextStride = ramMb >= 32 ? 8 : ramMb >= 16 ? 6 : ramMb >= 4 ? 5 : 4;
      this.descriptor = {
        ...this.descriptor,
        displayName: dosProfileDisplayName(profile),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
        defaultRewindStride: nextStride,
      };
      if (this.rewindStride !== nextStride) {
        this.setRewindConfig(this.rewindEnabled, this.rewindMaxMiB, nextStride);
      }
    }
    if (prevProfile !== profile || prevRam !== ramMb) {
      this.rewindBufferedFrames = 0;
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  getDosConfig(): DosRuntimeConfig {
    return { ...this.dosConfig };
  }

  getDosCowStats(): DosCowStats | null {
    if (this.descriptor.slug !== "dos") return null;
    if (typeof this.bridge.dos_cow_stats_json !== "function") {
      return null;
    }
    try {
      const raw = JSON.parse(this.bridge.dos_cow_stats_json()) as Record<string, unknown>;
      return {
        mounted: Boolean(raw.mounted),
        dirtyBlocks: Number(raw.dirtyBlocks ?? raw.dirty_blocks ?? 0) || 0,
        totalOverlayBytes: Number(raw.totalOverlayBytes ?? raw.total_overlay_bytes ?? 0) || 0,
        baseSizeBytes: Number(raw.baseSizeBytes ?? raw.base_size_bytes ?? 0) || 0,
      };
    } catch {
      return null;
    }
  }

  getDosJitStats(): DosJitStats | null {
    if (this.descriptor.slug !== "dos") return null;
    if (typeof this.bridge.dos_jit_stats_json !== "function") {
      return null;
    }
    try {
      const raw = JSON.parse(this.bridge.dos_jit_stats_json()) as Record<string, unknown>;
      return {
        enabled: Boolean(raw.enabled),
        blocksCompiled: Number(raw.blocksCompiled ?? raw.blocks_compiled ?? 0) || 0,
        blocksExecuted: Number(raw.blocksExecuted ?? raw.blocks_executed ?? 0) || 0,
        smcInvalidations: Number(raw.smcInvalidations ?? raw.smc_invalidations ?? 0) || 0,
        bailouts: Number(raw.bailouts ?? 0) || 0,
      };
    } catch {
      return null;
    }
  }

  swapDosDisc(_name: string, bytes: Uint8Array, _totalSize?: number): void {
    if (typeof this.bridge.swap_disc === "function") {
      this.bridge.swap_disc(bytes, false);
    } else {
      this.bridge.mount_media(DOS_MEDIA_SLOT.CDROM, bytes, false);
    }
    this.refreshLinearMemoryViews(true);
  }

  swapDosHostDisc(name: string, handle: number, totalSize: number): boolean {
    if (typeof this.bridge.swap_host_disc === "function") {
      this.bridge.swap_host_disc(handle, totalSize);
      this.refreshLinearMemoryViews(true);
      return true;
    }
    return this.mountHostMedia(DOS_MEDIA_SLOT.CDROM, name, handle, totalSize, false);
  }

  mountDosCueTrack(name: string, bytes: Uint8Array): boolean {
    if (typeof this.bridge.mount_cue_track !== "function") {
      return false;
    }
    this.bridge.mount_cue_track(name, bytes);
    this.refreshLinearMemoryViews(true);
    return true;
  }

  loadDosCueManifest(cueText: string): boolean {
    if (typeof this.bridge.load_cue_manifest !== "function") {
      return false;
    }
    this.bridge.load_cue_manifest(cueText);
    this.rewindBufferedFrames = 0;
    this.refreshLinearMemoryViews(true);
    return true;
  }

  swapDosCueManifest(cueText: string): boolean {
    if (typeof this.bridge.swap_cue_manifest === "function") {
      this.bridge.swap_cue_manifest(cueText);
      this.refreshLinearMemoryViews(true);
      return true;
    }
    return this.loadDosCueManifest(cueText);
  }

  setFmTownsProfile(profile: FmTownsMachineProfile, ramMb?: number): void {
    const prevProfile = this.fmtownsConfig.profile;
    const prevRam = this.fmtownsConfig.ramMb;
    const normProfile: FmTownsMachineProfile =
      profile === "fmtowns16" || profile === "fmtowns20" ? profile : "fmtowns33";
    const rawRam = ramMb ?? prevRam;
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
    this.bridge.set_fmtowns_profile?.(normProfile, normRam);
    if (this.descriptor.slug === "fmtowns") {
      const nextStride = normRam >= 16 ? 8 : normRam >= 8 ? 6 : normRam >= 4 ? 5 : 4;
      this.descriptor = {
        ...this.descriptor,
        displayName: fmtownsProfileDisplayName(normProfile),
        defaultRewindStride: nextStride,
      };
      if (this.rewindStride !== nextStride) {
        this.setRewindConfig(this.rewindEnabled, this.rewindMaxMiB, nextStride);
      }
    }
    if (prevProfile !== normProfile || prevRam !== normRam) {
      this.rewindBufferedFrames = 0;
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setFmTownsVideoOptions(scanlineMode: FmTownsScanlineMode): void {
    const norm: FmTownsScanlineMode =
      scanlineMode === "15khz" || scanlineMode === "31khz" ? scanlineMode : "off";
    this.fmtownsConfig = { ...this.fmtownsConfig, scanlineMode: norm };
    this.bridge.set_fmtowns_video_options?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setFmTownsUseWasmJit(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.fmtownsConfig = { ...this.fmtownsConfig, useWasmJit: norm };
    this.bridge.set_use_wasm_jit?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setFmTownsConfig(config: FmTownsRuntimeConfig): void {
    const prevProfile = this.fmtownsConfig.profile;
    const prevRam = this.fmtownsConfig.ramMb;
    const profile: FmTownsMachineProfile =
      config.profile === "fmtowns16" || config.profile === "fmtowns20"
        ? config.profile
        : "fmtowns33";
    const clamped = Number.isFinite(config.ramMb)
      ? Math.max(FMTOWNS_RAM_MIN_MB, Math.min(FMTOWNS_RAM_MAX_MB, Math.round(config.ramMb)))
      : DEFAULT_FMTOWNS_RUNTIME_CONFIG.ramMb;
    const ramMb =
      profile === "fmtowns16"
        ? Math.min(6, clamped)
        : profile === "fmtowns20"
          ? Math.min(10, clamped)
          : clamped;
    const scanlineMode: FmTownsScanlineMode =
      config.scanlineMode === "15khz" || config.scanlineMode === "31khz"
        ? config.scanlineMode
        : "off";
    const useWasmJit = Boolean(config.useWasmJit);
    this.fmtownsConfig = { profile, ramMb, scanlineMode, useWasmJit };

    if (typeof this.bridge.set_fmtowns_config === "function") {
      this.bridge.set_fmtowns_config(profile, ramMb, scanlineMode, useWasmJit);
    } else {
      this.bridge.set_fmtowns_profile?.(profile, ramMb);
      this.bridge.set_fmtowns_video_options?.(scanlineMode);
      this.bridge.set_use_wasm_jit?.(useWasmJit);
    }
    if (this.descriptor.slug === "fmtowns") {
      const nextStride = ramMb >= 16 ? 8 : ramMb >= 8 ? 6 : ramMb >= 4 ? 5 : 4;
      this.descriptor = {
        ...this.descriptor,
        displayName: fmtownsProfileDisplayName(profile),
        defaultRewindStride: nextStride,
      };
      if (this.rewindStride !== nextStride) {
        this.setRewindConfig(this.rewindEnabled, this.rewindMaxMiB, nextStride);
      }
    }
    if (prevProfile !== profile || prevRam !== ramMb) {
      this.rewindBufferedFrames = 0;
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  getFmTownsConfig(): FmTownsRuntimeConfig {
    return { ...this.fmtownsConfig };
  }

  getFmTownsCowStats(): FmTownsCowStats | null {
    if (this.descriptor.slug !== "fmtowns") return null;
    if (typeof this.bridge.fmtowns_cow_stats_json !== "function") {
      return null;
    }
    try {
      const raw = JSON.parse(this.bridge.fmtowns_cow_stats_json()) as Record<string, unknown>;
      return {
        mounted: Boolean(raw.mounted),
        dirtyBlocks: Number(raw.dirtyBlocks ?? raw.dirty_blocks ?? 0) || 0,
        totalOverlayBytes: Number(raw.totalOverlayBytes ?? raw.total_overlay_bytes ?? 0) || 0,
        baseSizeBytes: Number(raw.baseSizeBytes ?? raw.base_size_bytes ?? 0) || 0,
      };
    } catch {
      return null;
    }
  }

  getFmTownsJitStats(): FmTownsJitStats | null {
    if (this.descriptor.slug !== "fmtowns") return null;
    if (typeof this.bridge.fmtowns_jit_stats_json !== "function") {
      return null;
    }
    try {
      const raw = JSON.parse(this.bridge.fmtowns_jit_stats_json()) as Record<string, unknown>;
      return {
        enabled: Boolean(raw.enabled),
        blocksCompiled: Number(raw.blocksCompiled ?? raw.blocks_compiled ?? 0) || 0,
        blocksExecuted: Number(raw.blocksExecuted ?? raw.blocks_executed ?? 0) || 0,
        smcInvalidations: Number(raw.smcInvalidations ?? raw.smc_invalidations ?? 0) || 0,
        bailouts: Number(raw.bailouts ?? 0) || 0,
      };
    } catch {
      return null;
    }
  }

  swapFmTownsDisc(_name: string, bytes: Uint8Array, _totalSize?: number): void {
    if (typeof this.bridge.swap_disc === "function") {
      this.bridge.swap_disc(bytes, false);
    } else {
      this.bridge.mount_media(FMTOWNS_MEDIA_SLOT.CDROM, bytes, false);
    }
    this.refreshLinearMemoryViews(true);
  }

  swapFmTownsHostDisc(name: string, handle: number, totalSize: number): boolean {
    if (typeof this.bridge.swap_host_disc === "function") {
      this.bridge.swap_host_disc(handle, totalSize);
      this.refreshLinearMemoryViews(true);
      return true;
    }
    return this.mountHostMedia(FMTOWNS_MEDIA_SLOT.CDROM, name, handle, totalSize, false);
  }

  mountFmTownsCueTrack(name: string, bytes: Uint8Array): boolean {
    if (typeof this.bridge.mount_cue_track !== "function") {
      return false;
    }
    this.bridge.mount_cue_track(name, bytes);
    this.refreshLinearMemoryViews(true);
    return true;
  }

  loadFmTownsCueManifest(cueText: string): boolean {
    if (typeof this.bridge.load_cue_manifest !== "function") {
      return false;
    }
    this.bridge.load_cue_manifest(cueText);
    this.rewindBufferedFrames = 0;
    this.refreshLinearMemoryViews(true);
    return true;
  }

  swapFmTownsCueManifest(cueText: string): boolean {
    if (typeof this.bridge.swap_cue_manifest === "function") {
      this.bridge.swap_cue_manifest(cueText);
      this.refreshLinearMemoryViews(true);
      return true;
    }
    return this.loadFmTownsCueManifest(cueText);
  }

  setMcdRegion(region: McdRegion): void {
    const norm: McdRegion =
      region === "jp" || region === "us" || region === "eu" ? region : "auto";
    this.mcdConfig = { ...this.mcdConfig, region: norm };
    this.bridge.set_region?.(norm);
    if (this.descriptor.slug === "mcd") {
      const fps = resolveMcdNativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  getMcdRegion(): McdRegion {
    return this.mcdConfig.region;
  }

  setMcdPadMode(mode: McdPadMode): void {
    const norm: McdPadMode = mode === "3button" ? "3button" : "6button";
    this.mcdConfig = { ...this.mcdConfig, padMode: norm };
    this.bridge.set_pad_mode?.(norm === "6button");
    this.refreshLinearMemoryViews(false);
  }

  setMcdVideoOptions(options: McdVideoOptions): void {
    const next: McdVideoOptions = {
      deinterlace: options.deinterlace === "bob" ? "bob" : "weave",
      compositeBlend: Boolean(options.compositeBlend),
    };
    this.mcdConfig = { ...this.mcdConfig, videoOptions: next };
    if (typeof this.bridge.set_mcd_video_options === "function") {
      this.bridge.set_mcd_video_options(next.deinterlace === "bob", next.compositeBlend);
    } else {
      this.bridge.set_video_options?.(next.deinterlace === "bob", next.compositeBlend);
    }
    this.refreshLinearMemoryViews(false);
  }

  setMcdBramCartEnabled(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.mcdConfig = { ...this.mcdConfig, bramCartEnabled: norm };
    this.bridge.set_mcd_bram_cart_enabled?.(norm);
    if (this.descriptor.slug === "mcd") {
      const nextStride = norm ? 2 : 1;
      this.descriptor = {
        ...this.descriptor,
        defaultRewindStride: nextStride,
      };
      if (this.rewindStride !== nextStride) {
        this.setRewindConfig(this.rewindEnabled, this.rewindMaxMiB, nextStride);
      }
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setMcdConfig(config: McdRuntimeConfig): void {
    const region: McdRegion =
      config.region === "jp" || config.region === "us" || config.region === "eu"
        ? config.region
        : "auto";
    const padMode: McdPadMode = config.padMode === "3button" ? "3button" : "6button";
    const deinterlace = config.videoOptions.deinterlace === "bob" ? "bob" : "weave";
    const compositeBlend = Boolean(config.videoOptions.compositeBlend);
    const bramCartEnabled = Boolean(config.bramCartEnabled);
    this.mcdConfig = {
      region,
      padMode,
      bramCartEnabled,
      videoOptions: { deinterlace, compositeBlend },
    };
    if (this.descriptor.slug === "mcd") {
      const fps = resolveMcdNativeFps(region);
      const nextStride = bramCartEnabled ? 2 : 1;
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
        defaultRewindStride: nextStride,
      };
      if (this.rewindStride !== nextStride) {
        this.setRewindConfig(this.rewindEnabled, this.rewindMaxMiB, nextStride);
      }
    }
    if (typeof this.bridge.set_mcd_config === "function") {
      this.bridge.set_mcd_config(
        region,
        padMode === "6button",
        deinterlace === "bob",
        compositeBlend,
        bramCartEnabled,
      );
    } else {
      this.bridge.set_region?.(region);
      this.bridge.set_pad_mode?.(padMode === "6button");
      if (typeof this.bridge.set_mcd_video_options === "function") {
        this.bridge.set_mcd_video_options(deinterlace === "bob", compositeBlend);
      } else {
        this.bridge.set_video_options?.(deinterlace === "bob", compositeBlend);
      }
      this.bridge.set_mcd_bram_cart_enabled?.(bramCartEnabled);
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  getMcdConfig(): McdRuntimeConfig {
    return {
      region: this.mcdConfig.region,
      padMode: this.mcdConfig.padMode,
      bramCartEnabled: this.mcdConfig.bramCartEnabled,
      videoOptions: { ...this.mcdConfig.videoOptions },
    };
  }

  swapMcdDisc(_name: string, bytes: Uint8Array, _totalSize?: number): void {
    if (typeof this.bridge.swap_disc === "function") {
      this.bridge.swap_disc(bytes, false);
    } else {
      this.bridge.mount_media(MCD_MEDIA_SLOT.DISC, bytes, false);
    }
    this.refreshLinearMemoryViews(true);
  }

  swapMcdHostDisc(name: string, handle: number, totalSize: number): boolean {
    if (typeof this.bridge.swap_host_disc === "function") {
      this.bridge.swap_host_disc(handle, totalSize);
      this.refreshLinearMemoryViews(true);
      return true;
    }
    return this.mountHostMedia(MCD_MEDIA_SLOT.DISC, name, handle, totalSize, false);
  }

  mountMcdCueTrack(name: string, bytes: Uint8Array): boolean {
    if (typeof this.bridge.mount_cue_track !== "function") {
      return false;
    }
    this.bridge.mount_cue_track(name, bytes);
    this.refreshLinearMemoryViews(true);
    return true;
  }

  loadMcdCueManifest(cueText: string): boolean {
    if (typeof this.bridge.load_cue_manifest !== "function") {
      return false;
    }
    this.bridge.load_cue_manifest(cueText);
    this.rewindBufferedFrames = 0;
    this.refreshLinearMemoryViews(true);
    return true;
  }

  swapMcdCueManifest(cueText: string): boolean {
    if (typeof this.bridge.swap_cue_manifest === "function") {
      this.bridge.swap_cue_manifest(cueText);
      this.refreshLinearMemoryViews(true);
      return true;
    }
    return this.loadMcdCueManifest(cueText);
  }

  setC64Region(region: C64Region): void {
    const norm: C64Region = region === "ntsc" ? "ntsc" : "pal";
    this.c64Config = { ...this.c64Config, region: norm };
    if (typeof this.bridge.set_c64_region === "function") {
      this.bridge.set_c64_region(norm);
    } else {
      this.bridge.set_region?.(norm);
    }
    if (this.descriptor.slug === "c64") {
      const fps = resolveC64NativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        displayName: c64ProfileDisplayName(norm, this.c64Config.sidModel),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setC64Sid(sidModel: C64SidModel, digiBoost: boolean): void {
    const normSid: C64SidModel = sidModel === "8580" ? "8580" : "6581";
    const normBoost = Boolean(digiBoost);
    this.c64Config = { ...this.c64Config, sidModel: normSid, digiBoost: normBoost };
    this.bridge.set_c64_sid?.(normSid, normBoost);
    if (this.descriptor.slug === "c64") {
      this.descriptor = {
        ...this.descriptor,
        displayName: c64ProfileDisplayName(this.c64Config.region, normSid),
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setC64VideoOptions(showBorders: boolean): void {
    const norm = Boolean(showBorders);
    this.c64Config = { ...this.c64Config, showBorders: norm };
    if (typeof this.bridge.set_c64_video_options === "function") {
      this.bridge.set_c64_video_options(norm);
    } else {
      this.bridge.set_video_options?.(norm);
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(false);
  }

  setC64JoySwap(joySwap: boolean): void {
    const norm = Boolean(joySwap);
    this.c64Config = { ...this.c64Config, joySwap: norm };
    this.bridge.set_c64_joy_swap?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setC64Mouse1351(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.c64Config = { ...this.c64Config, mouse1351: norm };
    this.bridge.set_c64_mouse_1351?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setC64TrueDrive1541(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.c64Config = { ...this.c64Config, trueDrive1541: norm };
    this.bridge.set_c64_true_drive_1541?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setC64Config(config: C64RuntimeConfig): void {
    const region: C64Region = config.region === "ntsc" ? "ntsc" : "pal";
    const sidModel: C64SidModel = config.sidModel === "8580" ? "8580" : "6581";
    const digiBoost = Boolean(config.digiBoost);
    const showBorders = Boolean(config.showBorders);
    const joySwap = Boolean(config.joySwap);
    const mouse1351 = Boolean(config.mouse1351);
    const trueDrive1541 = Boolean(config.trueDrive1541);
    this.c64Config = {
      region,
      sidModel,
      digiBoost,
      showBorders,
      joySwap,
      mouse1351,
      trueDrive1541,
    };
    if (typeof this.bridge.set_c64_config === "function") {
      this.bridge.set_c64_config(
        region,
        sidModel,
        digiBoost,
        showBorders,
        joySwap,
        mouse1351,
        trueDrive1541,
      );
    } else {
      if (typeof this.bridge.set_c64_region === "function") {
        this.bridge.set_c64_region(region);
      } else {
        this.bridge.set_region?.(region);
      }
      this.bridge.set_c64_sid?.(sidModel, digiBoost);
      if (typeof this.bridge.set_c64_video_options === "function") {
        this.bridge.set_c64_video_options(showBorders);
      } else {
        this.bridge.set_video_options?.(showBorders);
      }
      this.bridge.set_c64_joy_swap?.(joySwap);
      this.bridge.set_c64_mouse_1351?.(mouse1351);
      this.bridge.set_c64_true_drive_1541?.(trueDrive1541);
    }
    if (this.descriptor.slug === "c64") {
      const fps = resolveC64NativeFps(region);
      this.descriptor = {
        ...this.descriptor,
        displayName: c64ProfileDisplayName(region, sidModel),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
        defaultRewindStride: 1,
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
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
    const prev = this.amigaConfig;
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
    this.bridge.set_amiga_model?.(normModel, normChip, normSlow, normFast);
    if (this.descriptor.slug === "amiga") {
      const totalMb = (normChip + normSlow) / 1024 + normFast;
      const nextStride =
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
        defaultRewindStride: nextStride,
      };
      if (this.rewindStride !== nextStride) {
        this.setRewindConfig(this.rewindEnabled, this.rewindMaxMiB, nextStride);
      }
    }
    if (
      prev.model !== normModel ||
      prev.chipRamKb !== normChip ||
      prev.slowRamKb !== normSlow ||
      prev.fastRamMb !== normFast
    ) {
      this.rewindBufferedFrames = 0;
    }
    this.syncRewindFramesAfterReset();
    this.detectRamRegionSize();
    this.refreshLinearMemoryViews(true);
  }

  setAmigaRegion(region: AmigaRegion): void {
    const norm: AmigaRegion = region === "ntsc" ? "ntsc" : "pal";
    this.amigaConfig = { ...this.amigaConfig, region: norm };
    if (typeof this.bridge.set_amiga_region === "function") {
      this.bridge.set_amiga_region(norm);
    } else {
      this.bridge.set_region?.(norm);
    }
    if (this.descriptor.slug === "amiga") {
      const fps = resolveAmigaNativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setAmigaVideoOptions(deinterlace: AmigaDeinterlaceMode): void {
    const norm: AmigaDeinterlaceMode = deinterlace === "bob" ? "bob" : "weave";
    this.amigaConfig = { ...this.amigaConfig, deinterlace: norm };
    if (typeof this.bridge.set_amiga_video_options === "function") {
      this.bridge.set_amiga_video_options(norm === "bob");
    } else {
      this.bridge.set_video_options?.(norm === "bob");
    }
    this.refreshLinearMemoryViews(false);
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
    this.bridge.set_amiga_audio_options?.(normFilter, normSep);
    this.refreshLinearMemoryViews(false);
  }

  setAmigaFloppyTurbo(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.amigaConfig = { ...this.amigaConfig, floppyTurbo: norm };
    this.bridge.set_amiga_floppy_turbo?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setAmigaCd32Pad(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.amigaConfig = { ...this.amigaConfig, cd32Pad: norm };
    this.bridge.set_amiga_cd32_pad?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setAmigaConfig(config: AmigaRuntimeConfig): void {
    const prev = this.amigaConfig;
    const model: AmigaModel = config.model === "a1200" ? "a1200" : "a500";
    const defaults = model === "a1200" ? DEFAULT_AMIGA_A1200_CONFIG : DEFAULT_AMIGA_A500_CONFIG;
    const region: AmigaRegion = config.region === "ntsc" ? "ntsc" : "pal";
    const chipRamKb: AmigaChipRamKb =
      model === "a1200"
        ? 2048
        : config.chipRamKb === 512 || config.chipRamKb === 1024 || config.chipRamKb === 2048
          ? config.chipRamKb
          : defaults.chipRamKb;
    const slowRamKb: AmigaSlowRamKb =
      model === "a1200"
        ? 0
        : config.slowRamKb === 0 || config.slowRamKb === 512
          ? config.slowRamKb
          : defaults.slowRamKb;
    const fastRamMb: AmigaFastRamMb =
      config.fastRamMb === 0 ||
      config.fastRamMb === 2 ||
      config.fastRamMb === 4 ||
      config.fastRamMb === 8
        ? config.fastRamMb
        : defaults.fastRamMb;
    const deinterlace: AmigaDeinterlaceMode = config.deinterlace === "bob" ? "bob" : "weave";
    const audioFilter: AmigaAudioFilterMode =
      config.audioFilter === "on" || config.audioFilter === "off" ? config.audioFilter : "auto";
    const stereoSeparation = Number.isFinite(config.stereoSeparation)
      ? Math.max(0, Math.min(100, Math.round(config.stereoSeparation)))
      : defaults.stereoSeparation;
    const floppyTurbo = Boolean(config.floppyTurbo);
    const cd32Pad = Boolean(config.cd32Pad);

    this.amigaConfig = {
      model,
      region,
      chipRamKb,
      slowRamKb,
      fastRamMb,
      deinterlace,
      audioFilter,
      stereoSeparation,
      floppyTurbo,
      cd32Pad,
    };
    if (typeof this.bridge.set_amiga_config === "function") {
      this.bridge.set_amiga_config(
        model,
        region,
        chipRamKb,
        slowRamKb,
        fastRamMb,
        deinterlace === "bob",
        audioFilter,
        stereoSeparation,
        floppyTurbo,
        cd32Pad,
      );
    } else {
      this.bridge.set_amiga_model?.(model, chipRamKb, slowRamKb, fastRamMb);
      if (typeof this.bridge.set_amiga_region === "function") {
        this.bridge.set_amiga_region(region);
      } else {
        this.bridge.set_region?.(region);
      }
      if (typeof this.bridge.set_amiga_video_options === "function") {
        this.bridge.set_amiga_video_options(deinterlace === "bob");
      } else {
        this.bridge.set_video_options?.(deinterlace === "bob");
      }
      this.bridge.set_amiga_audio_options?.(audioFilter, stereoSeparation);
      this.bridge.set_amiga_floppy_turbo?.(floppyTurbo);
      this.bridge.set_amiga_cd32_pad?.(cd32Pad);
    }
    if (this.descriptor.slug === "amiga") {
      const fps = resolveAmigaNativeFps(region);
      const totalMb = (chipRamKb + slowRamKb) / 1024 + fastRamMb;
      const nextStride =
        model === "a1200"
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
        displayName: amigaProfileDisplayName(model),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
        defaultRewindStride: nextStride,
      };
      if (this.rewindStride !== nextStride) {
        this.setRewindConfig(this.rewindEnabled, this.rewindMaxMiB, nextStride);
      }
    }
    if (
      prev.model !== model ||
      prev.region !== region ||
      prev.chipRamKb !== chipRamKb ||
      prev.slowRamKb !== slowRamKb ||
      prev.fastRamMb !== fastRamMb
    ) {
      this.rewindBufferedFrames = 0;
    }
    this.syncRewindFramesAfterReset();
    this.detectRamRegionSize();
    this.refreshLinearMemoryViews(true);
  }

  getAmigaConfig(): AmigaRuntimeConfig {
    return { ...this.amigaConfig };
  }

  getAmigaCowStats(): AmigaCowStats | null {
    if (this.descriptor.slug !== "amiga") return null;
    if (typeof this.bridge.amiga_cow_stats_json !== "function") {
      return null;
    }
    try {
      const raw = JSON.parse(this.bridge.amiga_cow_stats_json()) as Record<string, unknown>;
      return {
        mounted: Boolean(raw.mounted),
        dirtyBlocks: Number(raw.dirtyBlocks ?? raw.dirty_blocks ?? 0) || 0,
        totalOverlayBytes: Number(raw.totalOverlayBytes ?? raw.total_overlay_bytes ?? 0) || 0,
        baseSizeBytes: Number(raw.baseSizeBytes ?? raw.base_size_bytes ?? 0) || 0,
      };
    } catch {
      return null;
    }
  }

  setColecoRegion(region: ColecoRegion): void {
    const norm: ColecoRegion = region === "pal" ? "pal" : "ntsc";
    this.colecoConfig = { ...this.colecoConfig, region: norm };
    if (typeof this.bridge.set_coleco_region === "function") {
      this.bridge.set_coleco_region(norm);
    } else {
      this.bridge.set_region?.(norm);
    }
    if (this.descriptor.slug === "coleco") {
      const fps = resolveColecoNativeFps(norm);
      this.descriptor = {
        ...this.descriptor,
        displayName: colecoProfileDisplayName(norm, this.colecoConfig.sgm),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setColecoSgm(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.colecoConfig = { ...this.colecoConfig, sgm: norm };
    this.bridge.set_coleco_sgm?.(norm);
    if (this.descriptor.slug === "coleco") {
      this.descriptor = {
        ...this.descriptor,
        displayName: colecoProfileDisplayName(this.colecoConfig.region, norm),
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setColecoVideoOptions(spriteLimit: boolean, overscanBorder: boolean): void {
    const normSprite = Boolean(spriteLimit);
    const normOverscan = Boolean(overscanBorder);
    this.colecoConfig = {
      ...this.colecoConfig,
      spriteLimit: normSprite,
      overscanBorder: normOverscan,
    };
    if (typeof this.bridge.set_coleco_video_options === "function") {
      this.bridge.set_coleco_video_options(normSprite, normOverscan);
    } else {
      this.bridge.set_video_options?.(normSprite, normOverscan);
    }
    this.refreshLinearMemoryViews(false);
  }

  setColecoBiosMode(biosMode: ColecoBiosMode): void {
    const norm: ColecoBiosMode =
      biosMode === "hle" || biosMode === "bios" ? biosMode : "auto";
    this.colecoConfig = { ...this.colecoConfig, biosMode: norm };
    this.bridge.set_coleco_bios_mode?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setColecoController(controller: ColecoControllerMode): void {
    const norm: ColecoControllerMode =
      controller === "super-action" || controller === "roller" ? controller : "standard";
    this.colecoConfig = { ...this.colecoConfig, controller: norm };
    this.bridge.set_coleco_controller?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setColecoConfig(config: ColecoRuntimeConfig): void {
    const region: ColecoRegion = config.region === "pal" ? "pal" : "ntsc";
    const sgm = Boolean(config.sgm);
    const spriteLimit = Boolean(config.spriteLimit);
    const overscanBorder = Boolean(config.overscanBorder);
    const biosMode: ColecoBiosMode =
      config.biosMode === "hle" || config.biosMode === "bios" ? config.biosMode : "auto";
    const controller: ColecoControllerMode =
      config.controller === "super-action" || config.controller === "roller"
        ? config.controller
        : "standard";
    this.colecoConfig = { region, sgm, spriteLimit, overscanBorder, biosMode, controller };
    if (typeof this.bridge.set_coleco_config === "function") {
      this.bridge.set_coleco_config(
        region,
        sgm,
        spriteLimit,
        overscanBorder,
        biosMode,
        controller,
      );
    } else {
      if (typeof this.bridge.set_coleco_region === "function") {
        this.bridge.set_coleco_region(region);
      } else {
        this.bridge.set_region?.(region);
      }
      this.bridge.set_coleco_sgm?.(sgm);
      if (typeof this.bridge.set_coleco_video_options === "function") {
        this.bridge.set_coleco_video_options(spriteLimit, overscanBorder);
      } else {
        this.bridge.set_video_options?.(spriteLimit, overscanBorder);
      }
      this.bridge.set_coleco_bios_mode?.(biosMode);
      this.bridge.set_coleco_controller?.(controller);
    }
    if (this.descriptor.slug === "coleco") {
      const fps = resolveColecoNativeFps(region);
      this.descriptor = {
        ...this.descriptor,
        displayName: colecoProfileDisplayName(region, sgm),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
        defaultRewindStride: 1,
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  getColecoConfig(): ColecoRuntimeConfig {
    return { ...this.colecoConfig };
  }

  getAtariActiveModel(): AtariActiveModel {
    if (typeof this.bridge.atari_active_model === "function") {
      const raw = this.bridge.atari_active_model();
      return raw === "atari7800" ? "atari7800" : "atari2600";
    }
    return this.atariConfig.model === "atari7800" ? "atari7800" : "atari2600";
  }

  setAtariModel(model: AtariModel): void {
    const norm: AtariModel =
      model === "atari2600" || model === "atari7800" ? model : "auto";
    this.atariConfig = { ...this.atariConfig, model: norm };
    this.bridge.set_atari_model?.(norm);
    if (this.descriptor.slug === "atari") {
      const active = this.getAtariActiveModel();
      this.descriptor = {
        ...this.descriptor,
        displayName: atariProfileDisplayName(active, this.atariConfig.region),
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setAtariRegion(region: AtariRegion): void {
    const norm: AtariRegion = region === "pal" ? "pal" : "ntsc";
    this.atariConfig = { ...this.atariConfig, region: norm };
    if (typeof this.bridge.set_atari_region === "function") {
      this.bridge.set_atari_region(norm);
    } else {
      this.bridge.set_region?.(norm);
    }
    if (this.descriptor.slug === "atari") {
      const fps = resolveAtariNativeFps(norm);
      const active = this.getAtariActiveModel();
      this.descriptor = {
        ...this.descriptor,
        displayName: atariProfileDisplayName(active, norm),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setAtariVideoOptions(phosphorBlend: boolean, artifactColors: boolean): void {
    const normPhosphor = Boolean(phosphorBlend);
    const normArtifact = Boolean(artifactColors);
    this.atariConfig = {
      ...this.atariConfig,
      phosphorBlend: normPhosphor,
      artifactColors: normArtifact,
    };
    if (typeof this.bridge.set_atari_video_options === "function") {
      this.bridge.set_atari_video_options(normPhosphor, normArtifact);
    } else {
      this.bridge.set_video_options?.(normPhosphor, normArtifact);
    }
    this.refreshLinearMemoryViews(false);
  }

  setAtariController(controller: AtariControllerMode): void {
    const norm: AtariControllerMode =
      controller === "paddle" || controller === "proline" ? controller : "joystick";
    this.atariConfig = { ...this.atariConfig, controller: norm };
    this.bridge.set_atari_controller?.(norm);
    this.refreshLinearMemoryViews(false);
  }

  setAtariPokey(pokey: AtariPokeyMode): void {
    const norm: AtariPokeyMode =
      pokey === "off" || pokey === "4000" || pokey === "0450" ? pokey : "auto";
    this.atariConfig = { ...this.atariConfig, pokey: norm };
    this.bridge.set_atari_pokey?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setAtariHscEnabled(enabled: boolean): void {
    const norm = Boolean(enabled);
    this.atariConfig = { ...this.atariConfig, hscEnabled: norm };
    this.bridge.set_atari_hsc_enabled?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setAtariConfig(config: AtariRuntimeConfig): void {
    const model: AtariModel =
      config.model === "atari2600" || config.model === "atari7800" ? config.model : "auto";
    const region: AtariRegion = config.region === "pal" ? "pal" : "ntsc";
    const phosphorBlend = Boolean(config.phosphorBlend);
    const artifactColors = Boolean(config.artifactColors);
    const controller: AtariControllerMode =
      config.controller === "paddle" || config.controller === "proline"
        ? config.controller
        : "joystick";
    const pokey: AtariPokeyMode =
      config.pokey === "off" || config.pokey === "4000" || config.pokey === "0450"
        ? config.pokey
        : "auto";
    const hscEnabled = Boolean(config.hscEnabled);
    this.atariConfig = {
      model,
      region,
      phosphorBlend,
      artifactColors,
      controller,
      pokey,
      hscEnabled,
    };
    if (typeof this.bridge.set_atari_config === "function") {
      this.bridge.set_atari_config(
        model,
        region,
        phosphorBlend,
        artifactColors,
        controller,
        pokey,
        hscEnabled,
      );
    } else {
      this.bridge.set_atari_model?.(model);
      if (typeof this.bridge.set_atari_region === "function") {
        this.bridge.set_atari_region(region);
      } else {
        this.bridge.set_region?.(region);
      }
      if (typeof this.bridge.set_atari_video_options === "function") {
        this.bridge.set_atari_video_options(phosphorBlend, artifactColors);
      } else {
        this.bridge.set_video_options?.(phosphorBlend, artifactColors);
      }
      this.bridge.set_atari_controller?.(controller);
      this.bridge.set_atari_pokey?.(pokey);
      this.bridge.set_atari_hsc_enabled?.(hscEnabled);
    }
    if (this.descriptor.slug === "atari") {
      const fps = resolveAtariNativeFps(region);
      const active = this.getAtariActiveModel();
      this.descriptor = {
        ...this.descriptor,
        displayName: atariProfileDisplayName(active, region),
        nativeFpsNum: fps.num,
        nativeFpsDen: fps.den,
        defaultRewindStride: 1,
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  getAtariConfig(): AtariRuntimeConfig {
    return { ...this.atariConfig };
  }

  setLynxModel(model: LynxModel): void {
    const norm: LynxModel = model === "lynx1" ? "lynx1" : "lynx2";
    this.lynxConfig = { ...this.lynxConfig, model: norm };
    this.bridge.set_lynx_model?.(norm);
    if (this.descriptor.slug === "lynx") {
      this.descriptor = {
        ...this.descriptor,
        displayName: lynxProfileDisplayName(norm),
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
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
    this.bridge.set_lynx_orientation?.(normOri, normAuto);
    this.refreshLinearMemoryViews(false);
  }

  setLynxVideoOptions(lcdColorCorrection: boolean, lcdGrid: boolean): void {
    const normCc = Boolean(lcdColorCorrection);
    const normGrid = Boolean(lcdGrid);
    this.lynxConfig = {
      ...this.lynxConfig,
      lcdColorCorrection: normCc,
      lcdGrid: normGrid,
    };
    if (typeof this.bridge.set_lynx_video_options === "function") {
      this.bridge.set_lynx_video_options(normCc, normGrid);
    } else {
      this.bridge.set_video_options?.(normCc, normGrid);
    }
    this.refreshLinearMemoryViews(false);
  }

  setLynxBiosMode(biosMode: LynxBiosMode): void {
    const norm: LynxBiosMode =
      biosMode === "hle" || biosMode === "bios" ? biosMode : "auto";
    this.lynxConfig = { ...this.lynxConfig, biosMode: norm };
    this.bridge.set_lynx_bios_mode?.(norm);
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  setLynxConfig(config: LynxRuntimeConfig): void {
    const model: LynxModel = config.model === "lynx1" ? "lynx1" : "lynx2";
    const orientation: LynxOrientation =
      config.orientation === "normal" ||
      config.orientation === "left-90" ||
      config.orientation === "right-90"
        ? config.orientation
        : "auto";
    const autoRotateControls = Boolean(config.autoRotateControls);
    const lcdColorCorrection = Boolean(config.lcdColorCorrection);
    const lcdGrid = Boolean(config.lcdGrid);
    const biosMode: LynxBiosMode =
      config.biosMode === "hle" || config.biosMode === "bios" ? config.biosMode : "auto";
    this.lynxConfig = {
      model,
      orientation,
      autoRotateControls,
      lcdColorCorrection,
      lcdGrid,
      biosMode,
    };
    if (typeof this.bridge.set_lynx_config === "function") {
      this.bridge.set_lynx_config(
        model,
        orientation,
        autoRotateControls,
        lcdColorCorrection,
        lcdGrid,
        biosMode,
      );
    } else {
      this.bridge.set_lynx_model?.(model);
      this.bridge.set_lynx_orientation?.(orientation, autoRotateControls);
      if (typeof this.bridge.set_lynx_video_options === "function") {
        this.bridge.set_lynx_video_options(lcdColorCorrection, lcdGrid);
      } else {
        this.bridge.set_video_options?.(lcdColorCorrection, lcdGrid);
      }
      this.bridge.set_lynx_bios_mode?.(biosMode);
    }
    if (this.descriptor.slug === "lynx") {
      this.descriptor = {
        ...this.descriptor,
        displayName: lynxProfileDisplayName(model),
        defaultRewindStride: 1,
      };
    }
    this.syncRewindFramesAfterReset();
    this.refreshLinearMemoryViews(true);
  }

  getLynxConfig(): LynxRuntimeConfig {
    return { ...this.lynxConfig };
  }

  getLynxEffectiveOrientation(): LynxEffectiveOrientation {
    if (typeof this.bridge.video_options_json === "function") {
      const fromJson = parseLynxEffectiveOrientationFromVideoOptionsJson(
        this.bridge.video_options_json(),
      );
      if (fromJson) {
        return fromJson;
      }
    }
    if (this.lynxConfig.orientation !== "auto") {
      return this.lynxConfig.orientation;
    }
    if (this.lynxCartHeaderOrientation !== "normal") {
      return this.lynxCartHeaderOrientation;
    }
    const vw = this.bridge.video_width(0) >>> 0;
    const vh = this.bridge.video_height(0) >>> 0;
    return vh > vw ? "left-90" : "normal";
  }

  mountHostMedia(
    slotId: number,
    name: string,
    handle: number,
    totalSize: number,
    writable: boolean,
  ): boolean {
    if (typeof this.bridge.mount_host_media !== "function") {
      return false;
    }
    if (this.descriptor.slug === "pc98" && this.blockStorage) {
      const host = this.blockStorage;
      return this.mountPc98HostMedia(slotId, name, totalSize, (offset, out) =>
        host.read(handle, Number(offset), out),
      );
    }
    const fn = this.bridge.mount_host_media as (
      slotId: number,
      handle: number,
      byteLen: number,
      writable: boolean,
    ) => void;
    fn.call(this.bridge, slotId, handle, totalSize, writable);
    if (this.descriptor.slug === "x68k" && slotId === X68K_MEDIA_SLOT.HDD0) {
      this.x68kHddName = name || "hdd0.hdf";
    } else if (
      (this.descriptor.slug === "dos" && slotId === DOS_MEDIA_SLOT.HDD_C) ||
      (this.descriptor.slug === "fmtowns" && slotId === FMTOWNS_MEDIA_SLOT.HDD0) ||
      (this.descriptor.slug === "amiga" && slotId === AMIGA_MEDIA_SLOT.HDF0)
    ) {
      this.activeWritableSlotIds.add(slotId);
    }
    this.rewindBufferedFrames = 0;
    this.refreshLinearMemoryViews(true);
    return true;
  }

  getGpuCommandBuffer(): Uint8Array | null {
    this.refreshLinearMemoryViews(false);
    const len = this.bridge.gpu_cmd_buffer_len() >>> 0;
    if (len < 12) return null;
    const ptr = this.bridge.gpu_cmd_buffer_ptr() >>> 0;
    const buf = this.memory.buffer;
    if (ptr + len > buf.byteLength) return null;
    if (
      this.gpuCmdView.buffer !== buf ||
      this.gpuCmdView.byteOffset !== ptr ||
      this.gpuCmdView.byteLength < len
    ) {
      this.gpuCmdView = new Uint8Array(buf, ptr, len);
    }
    return this.gpuCmdView.subarray(0, len);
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
    if (this.bridge.export_media) {
      try {
        const exported = this.bridge.export_media(slotId);
        if (exported && exported.byteLength > 0) {
          this.mountedWritableSlots.set(slotId, new Uint8Array(exported));
          return exported;
        }
      } catch {
        // Fallback to cached writable slot bytes
      }
    }
    const cached = this.mountedWritableSlots.get(slotId);
    return cached ? new Uint8Array(cached) : null;
  }

  consumeDirtyMediaSlots(): number[] {
    const slotIds =
      this.activeWritableSlotIds.size > 0
        ? Array.from(this.activeWritableSlotIds)
        : Array.from(this.mountedWritableSlots.keys());
    if (slotIds.length === 0) {
      return [];
    }
    if (typeof this.bridge.dos_media_slot_dirty === "function") {
      const dirtySlots: number[] = [];
      for (const slotId of slotIds) {
        if (this.bridge.dos_media_slot_dirty(slotId)) {
          dirtySlots.push(slotId);
        }
      }
      return dirtySlots;
    }
    if (typeof this.bridge.c64_media_slot_dirty === "function") {
      const dirtySlots: number[] = [];
      for (const slotId of slotIds) {
        if (this.bridge.c64_media_slot_dirty(slotId)) {
          dirtySlots.push(slotId);
        }
      }
      return dirtySlots;
    }
    if (typeof this.bridge.amiga_media_slot_dirty === "function") {
      const dirtySlots: number[] = [];
      for (const slotId of slotIds) {
        if (this.bridge.amiga_media_slot_dirty(slotId)) {
          dirtySlots.push(slotId);
        }
      }
      return dirtySlots;
    }
    if (typeof this.bridge.coleco_media_slot_dirty === "function") {
      const dirtySlots: number[] = [];
      for (const slotId of slotIds) {
        if (this.bridge.coleco_media_slot_dirty(slotId)) {
          dirtySlots.push(slotId);
        }
      }
      return dirtySlots;
    }
    if (typeof this.bridge.atari_media_slot_dirty === "function") {
      const dirtySlots: number[] = [];
      for (const slotId of slotIds) {
        if (this.bridge.atari_media_slot_dirty(slotId)) {
          dirtySlots.push(slotId);
        }
      }
      return dirtySlots;
    }
    if (typeof this.bridge.lynx_media_slot_dirty === "function") {
      const dirtySlots: number[] = [];
      for (const slotId of slotIds) {
        if (this.bridge.lynx_media_slot_dirty(slotId)) {
          dirtySlots.push(slotId);
        }
      }
      return dirtySlots;
    }
    if (typeof this.bridge.fmtowns_media_slot_dirty === "function") {
      const dirtySlots: number[] = [];
      for (const slotId of slotIds) {
        if (this.bridge.fmtowns_media_slot_dirty(slotId)) {
          dirtySlots.push(slotId);
        }
      }
      return dirtySlots;
    }
    if (typeof this.bridge.pc98_media_slot_dirty === "function") {
      const dirtySlots: number[] = [];
      for (const slotId of slotIds) {
        if (this.bridge.pc98_media_slot_dirty(slotId)) {
          dirtySlots.push(slotId);
        }
      }
      return dirtySlots;
    }
    if (typeof this.bridge.pc88_media_slot_dirty === "function") {
      const dirtySlots: number[] = [];
      for (const slotId of slotIds) {
        if (this.bridge.pc88_media_slot_dirty(slotId)) {
          dirtySlots.push(slotId);
        }
      }
      return dirtySlots;
    }
    if (!this.bridge.persistent_dirty()) {
      return [];
    }
    return slotIds;
  }

  cassetteControl(
    action: "rewind" | "fast-forward" | "seek",
    blockIndex?: number,
  ): CassetteStatus {
    if (action === "rewind") {
      this.bridge.cassette_rewind?.();
    } else if (action === "fast-forward") {
      this.bridge.cassette_fast_forward?.();
    } else if (action === "seek" && blockIndex !== undefined) {
      this.bridge.cassette_seek?.(blockIndex | 0);
    }
    return this.getCassetteStatus();
  }

  getCassetteStatus(): CassetteStatus {
    if (this.bridge.cassette_status_json) {
      try {
        const parsed = JSON.parse(this.bridge.cassette_status_json()) as Record<string, unknown>;
        return {
          loaded: Boolean(parsed.loaded),
          name: typeof parsed.name === "string" ? parsed.name : null,
          blockIndex: Number(parsed.blockIndex ?? parsed.block_index ?? 0) || 0,
          blockCount: Number(parsed.blockCount ?? parsed.block_count ?? 0) || 0,
          byteOffset: Number(parsed.byteOffset ?? parsed.byte_offset ?? 0) || 0,
          byteLength: Number(parsed.byteLength ?? parsed.byte_length ?? 0) || 0,
          motorOn: Boolean(parsed.motorOn ?? parsed.motor_on),
        };
      } catch {
        // Ignore malformed JSON
      }
    }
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

  getOpl4WavebankLoaded(): boolean {
    if (this.bridge.opl4_wavebank_loaded) {
      return this.bridge.opl4_wavebank_loaded();
    }
    return this.loadedFirmwareKeys.has("opl4_wavebank");
  }

  setPalette(rgb192: Uint8Array | null): void {
    if (rgb192 && this.bridge.set_palette) {
      this.bridge.set_palette(rgb192);
    }
  }

  setAudioSampleRate(sampleRate: number): void {
    this.bridge.set_audio_sample_rate_hz(sampleRate | 0);
  }

  setDrcRatio(ratio: number): void {
    // Convert DRC skew ratio (~0.995..1.005) back to normalized [0.0..1.0] fill ratio
    // where 0.5 = nominal target watermark (0 skew).
    const skew = (ratio - 1.0) / 0.005;
    this.drcFillRatio = Math.max(0.0, Math.min(1.0, 0.5 - skew * 0.5));
  }

  setNormalizedAudioFill(fillRatio01: number): void {
    this.drcFillRatio = Math.max(0.0, Math.min(1.0, fillRatio01));
  }

  runFrame(inputBytes: Uint8Array, skipVideo = false): FrameStats {
    const t0 = performance.now();
    this.refreshLinearMemoryViews(false);
    this.inputView.set(inputBytes.subarray(0, this.inputView.length));
    const audioFrames = this.bridge.run_frame(this.drcFillRatio, !skipVideo);
    this.refreshLinearMemoryViews(false);
    if (this.rewindEnabled && this.descriptor.supportsSaveState) {
      this.rewindBufferedFrames++;
    }
    return {
      frameIndex: Number(this.bridge.frame_number()),
      cyclesExecuted: 0,
      audioFramesProduced: audioFrames >>> 0,
      workerMs: performance.now() - t0,
      dirtyPagesCount: 0,
      rumble: readBridgeRumble(this.bridge),
    };
  }

  getVideoSurface(displayId = 0): VideoSurfaceView {
    this.refreshLinearMemoryViews(false);
    const rawW = this.bridge.video_width(displayId);
    const rawH = this.bridge.video_height(displayId);
    if (displayId > 0 && (rawW <= 0 || rawH <= 0 || this.bridge.video_buffer_len(displayId) <= 0)) {
      return {
        displayId,
        width: 0,
        height: 0,
        strideBytes: 0,
        format: "rgba8888",
        pixels: new Uint8Array(0),
        interlacedField: "progressive",
      };
    }
    const width = Math.max(1, rawW);
    const height = Math.max(1, rawH);
    const byteLen = width * height * 4;
    let pixels: Uint8Array;
    if (displayId === 0) {
      const videoPtr = this.bridge.video_buffer_ptr(0);
      if (this.videoView.byteOffset !== videoPtr || this.videoView.byteLength < byteLen) {
        const videoLen = Math.max(byteLen, this.bridge.video_buffer_len(0));
        this.videoView =
          videoLen > 0 ? new Uint8Array(this.memory.buffer, videoPtr, videoLen) : new Uint8Array(0);
      }
      pixels = this.videoView.subarray(0, byteLen);
    } else if (displayId === 1) {
      const videoPtr = this.bridge.video_buffer_ptr(1);
      if (this.videoView1.byteOffset !== videoPtr || this.videoView1.byteLength < byteLen) {
        const videoLen = Math.max(byteLen, this.bridge.video_buffer_len(1));
        this.videoView1 =
          videoLen > 0 ? new Uint8Array(this.memory.buffer, videoPtr, videoLen) : new Uint8Array(0);
      }
      pixels = this.videoView1.subarray(0, byteLen);
    } else {
      pixels = new Uint8Array(this.memory.buffer, this.bridge.video_buffer_ptr(displayId), byteLen);
    }
    return {
      displayId,
      width,
      height,
      strideBytes: width * 4,
      format: this.bridge.video_format(displayId) === 1 ? "rgb565" : "rgba8888",
      pixels,
      interlacedField:
        this.bridge.video_field(displayId) === 1
          ? "even"
          : this.bridge.video_field(displayId) === 2
            ? "odd"
            : "progressive",
    };
  }

  getAudioSamples(): Float32Array {
    this.refreshLinearMemoryViews(false);
    const written = Math.min(
      this.bridge.audio_samples_written(),
      this.audioCapacityView.length,
    );
    return this.audioCapacityView.subarray(0, written);
  }

  saveState(): Uint8Array {
    return this.bridge.save_state(true);
  }

  loadState(bytes: Uint8Array): void {
    this.bridge.load_state(bytes, false);
    this.rewindBufferedFrames = 0;
    this.refreshLinearMemoryViews(true);
  }

  setRewindConfig(enabled: boolean, maxMiB: number, stride: number): void {
    this.rewindEnabled = enabled;
    this.rewindMaxMiB = Math.max(1, Math.min(512, maxMiB | 0));
    this.rewindStride = Math.max(1, Math.min(10, stride | 0));
    if (!enabled) {
      this.rewindBufferedFrames = 0;
    }
    this.bridge.set_rewind_config(this.rewindEnabled, this.rewindMaxMiB, this.rewindStride);
    this.refreshLinearMemoryViews(false);
  }

  rewindFrames(steps: number): number | null {
    if (this.bridge.rewind_memory_bytes() === 0) {
      this.rewindBufferedFrames = 0;
      return null;
    }
    const count = Math.max(1, steps | 0);
    try {
      let landed = Number(this.bridge.rewind_frames(count));
      this.rewindBufferedFrames = Math.max(0, this.rewindBufferedFrames - count);
      this.refreshLinearMemoryViews(true);

      // Guard for stride-1 2D cores whose rewind_frames() did not re-present video0:
      // step back one additional keyframe and run one presented frame so video_buffer_ptr(0)
      // always contains the refreshed framebuffer for the landed frame.
      if (typeof this.bridge.last_frame_summary_json === "function") {
        let videoUpdated: boolean | undefined;
        try {
          const parsed = JSON.parse(this.bridge.last_frame_summary_json()) as {
            video0_updated?: boolean;
          };
          videoUpdated = parsed.video0_updated;
        } catch {
          videoUpdated = undefined;
        }
        if (videoUpdated === false && this.bridge.rewind_memory_bytes() > 0) {
          try {
            this.bridge.rewind_frames(1);
            this.refreshLinearMemoryViews(true);
            this.inputView.fill(0);
            this.bridge.run_frame(this.drcFillRatio, true);
            this.refreshLinearMemoryViews(true);
            landed = Number(this.bridge.frame_number());
          } catch {
            // Already at the earliest buffered keyframe; keep restored state safely.
          }
        }
      }
      return landed;
    } catch {
      // Reached start of rewind history cleanly
      this.rewindBufferedFrames = 0;
      return null;
    }
  }

  getRewindStats(): RewindStats {
    const usedBytes = this.bridge.rewind_memory_bytes() >>> 0;
    return {
      enabled: this.rewindEnabled,
      bufferedFrames: usedBytes === 0 ? 0 : this.rewindBufferedFrames,
      usedBytes,
      maxBytes: this.rewindMaxMiB * 1024 * 1024,
      stride: this.rewindStride,
    };
  }

  syncCheats(cheats: readonly CheatEntry[]): void {
    this.bridge.clear_cheats();
    for (const c of cheats) {
      if (!c.enabled) continue;
      try {
        this.bridge.add_cheat(c.name, c.code);
      } catch {
        // Ignore unaccepted code format for current system
      }
    }
  }

  readRam(offset: number, length: number, regionId?: number): Uint8Array {
    const targetRegion = regionId !== undefined ? regionId | 0 : this.ramRegionId;
    const baseOffset = offset >>> 0;
    const totalLen = length >>> 0;
    const MAX_WASM_DEBUG_READ_CHUNK = 1024 * 1024;
    if (totalLen <= MAX_WASM_DEBUG_READ_CHUNK) {
      return this.bridge.debug_read_memory(targetRegion, baseOffset, totalLen);
    }
    const chunks: Uint8Array[] = [];
    let collected = 0;
    for (let pos = 0; pos < totalLen; pos += MAX_WASM_DEBUG_READ_CHUNK) {
      const reqLen = Math.min(MAX_WASM_DEBUG_READ_CHUNK, totalLen - pos);
      const chunk = this.bridge.debug_read_memory(targetRegion, (baseOffset + pos) >>> 0, reqLen);
      if (chunk.byteLength > 0) {
        chunks.push(chunk);
        collected += chunk.byteLength;
      }
      if (chunk.byteLength < reqLen) {
        break;
      }
    }
    if (chunks.length === 0) return new Uint8Array(0);
    if (chunks.length === 1) return chunks[0]!;
    const out = new Uint8Array(collected);
    let cursor = 0;
    for (const chunk of chunks) {
      out.set(chunk, cursor);
      cursor += chunk.byteLength;
    }
    return out;
  }

  writeRam(offset: number, data: Uint8Array, regionId?: number): void {
    const targetRegion = regionId !== undefined ? regionId | 0 : this.ramRegionId;
    this.bridge.debug_write_memory(targetRegion, offset >>> 0, data);
  }

  getRamSize(regionId?: number): number {
    if (regionId !== undefined) {
      return this.ramRegionSizes.get(regionId | 0) ?? 0;
    }
    return this.ramRegionSize;
  }

  getBatteryRam(): Uint8Array | null {
    if (this.descriptor.slug === "snes") {
      return this.getMediaBytes(SNES_MEDIA_SLOT.SRAM);
    }
    if (this.descriptor.slug === "nds") {
      return this.getMediaBytes(NDS_MEDIA_SLOT.SAVE_BACKUP);
    }
    if (this.descriptor.slug === "psp") {
      return this.getMediaBytes(PSP_MEDIA_SLOT.MEMORY_STICK);
    }
    if (this.descriptor.slug === "gba") {
      return this.getMediaBytes(GBA_MEDIA_SLOT.SAVE);
    }
    if (this.descriptor.slug === "gb") {
      return this.getMediaBytes(GB_MEDIA_SLOT.SAVE_RAM);
    }
    if (this.descriptor.slug === "psx") {
      return this.getMediaBytes(PSX_MEDIA_SLOT.MC0);
    }
    if (this.descriptor.slug === "pce") {
      return this.getMediaBytes(PCE_MEDIA_SLOT.BRAM);
    }
    if (this.descriptor.slug === "md") {
      return this.getMediaBytes(MD_MEDIA_SLOT.SAVE);
    }
    if (this.descriptor.slug === "sms") {
      return this.getMediaBytes(SMS_MEDIA_SLOT.SAVE);
    }
    if (this.descriptor.slug === "n64") {
      return this.getMediaBytes(N64_MEDIA_SLOT.SAVE);
    }
    if (this.descriptor.slug === "dc") {
      return this.getMediaBytes(DC_MEDIA_SLOT.VMU_A1);
    }
    if (this.descriptor.slug === "saturn") {
      return this.getMediaBytes(SATURN_MEDIA_SLOT.BUP_INTERNAL);
    }
    if (this.descriptor.slug === "32x") {
      return this.getMediaBytes(SEGA32X_MEDIA_SLOT.SAVE);
    }
    if (this.descriptor.slug === "neogeo") {
      return this.getMediaBytes(NEOGEO_MEDIA_SLOT.MEMCARD);
    }
    if (this.descriptor.slug === "cps") {
      return this.getMediaBytes(CPS_MEDIA_SLOT.EEPROM);
    }
    if (this.descriptor.slug === "ws") {
      return this.getMediaBytes(WS_MEDIA_SLOT.SRAM);
    }
    if (this.descriptor.slug === "ngp") {
      return this.getMediaBytes(NGP_MEDIA_SLOT.FLASH);
    }
    if (this.descriptor.slug === "vb") {
      return this.getMediaBytes(VB_MEDIA_SLOT.SRAM);
    }
    if (this.descriptor.slug === "fmtowns") {
      return this.getMediaBytes(FMTOWNS_MEDIA_SLOT.CMOS);
    }
    if (this.descriptor.slug === "mcd") {
      return this.getMediaBytes(MCD_MEDIA_SLOT.BRAM_INTERNAL);
    }
    if (this.descriptor.slug === "c64") {
      return this.getMediaBytes(C64_MEDIA_SLOT.EASYFLASH);
    }
    if (this.descriptor.slug === "coleco") {
      return this.getMediaBytes(COLECO_MEDIA_SLOT.SAVE);
    }
    if (this.descriptor.slug === "atari") {
      return this.getMediaBytes(ATARI_MEDIA_SLOT.HSC_NVRAM);
    }
    if (this.descriptor.slug === "lynx") {
      return this.getMediaBytes(LYNX_MEDIA_SLOT.EEPROM);
    }
    return null;
  }

  loadBatteryRam(bytes: Uint8Array): void {
    if (this.descriptor.slug === "snes" && bytes.byteLength > 0) {
      this.bridge.mount_media(SNES_MEDIA_SLOT.SRAM, bytes, true);
      this.mountedWritableSlots.set(SNES_MEDIA_SLOT.SRAM, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "nds" && bytes.byteLength > 0) {
      this.bridge.mount_media(NDS_MEDIA_SLOT.SAVE_BACKUP, bytes, true);
      this.mountedWritableSlots.set(NDS_MEDIA_SLOT.SAVE_BACKUP, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "psp" && bytes.byteLength > 0) {
      try {
        this.bridge.mount_media(PSP_MEDIA_SLOT.MEMORY_STICK, bytes, true);
        this.mountedWritableSlots.set(PSP_MEDIA_SLOT.MEMORY_STICK, new Uint8Array(bytes));
        this.refreshLinearMemoryViews(false);
      } catch {
        // Non-fatal if core bridge does not expose writable Memory Stick slot 1
      }
    } else if (this.descriptor.slug === "gba" && bytes.byteLength > 0) {
      try {
        this.bridge.mount_media(GBA_MEDIA_SLOT.SAVE, bytes, true);
        this.mountedWritableSlots.set(GBA_MEDIA_SLOT.SAVE, new Uint8Array(bytes));
        this.refreshLinearMemoryViews(false);
      } catch {
        // Non-fatal if core bridge does not expose writable save slot 1
      }
    } else if (this.descriptor.slug === "gb" && bytes.byteLength > 0) {
      this.bridge.mount_media(GB_MEDIA_SLOT.SAVE_RAM, bytes, true);
      this.mountedWritableSlots.set(GB_MEDIA_SLOT.SAVE_RAM, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "psx" && bytes.byteLength > 0) {
      this.bridge.mount_media(PSX_MEDIA_SLOT.MC0, bytes, true);
      this.mountedWritableSlots.set(PSX_MEDIA_SLOT.MC0, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "pce" && bytes.byteLength > 0) {
      this.bridge.mount_media(PCE_MEDIA_SLOT.BRAM, bytes, true);
      this.mountedWritableSlots.set(PCE_MEDIA_SLOT.BRAM, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "md" && bytes.byteLength > 0) {
      this.bridge.mount_media(MD_MEDIA_SLOT.SAVE, bytes, true);
      this.mountedWritableSlots.set(MD_MEDIA_SLOT.SAVE, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "sms" && bytes.byteLength > 0) {
      this.bridge.mount_media(SMS_MEDIA_SLOT.SAVE, bytes, true);
      this.mountedWritableSlots.set(SMS_MEDIA_SLOT.SAVE, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "n64" && bytes.byteLength > 0) {
      this.bridge.mount_media(N64_MEDIA_SLOT.SAVE, bytes, true);
      this.mountedWritableSlots.set(N64_MEDIA_SLOT.SAVE, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "dc" && bytes.byteLength > 0) {
      this.bridge.mount_media(DC_MEDIA_SLOT.VMU_A1, bytes, true);
      this.activeWritableSlotIds.add(DC_MEDIA_SLOT.VMU_A1);
      this.mountedWritableSlots.set(DC_MEDIA_SLOT.VMU_A1, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "saturn" && bytes.byteLength > 0) {
      this.bridge.mount_media(SATURN_MEDIA_SLOT.BUP_INTERNAL, bytes, true);
      this.activeWritableSlotIds.add(SATURN_MEDIA_SLOT.BUP_INTERNAL);
      this.mountedWritableSlots.set(SATURN_MEDIA_SLOT.BUP_INTERNAL, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "32x" && bytes.byteLength > 0) {
      this.bridge.mount_media(SEGA32X_MEDIA_SLOT.SAVE, bytes, true);
      this.mountedWritableSlots.set(SEGA32X_MEDIA_SLOT.SAVE, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "neogeo" && bytes.byteLength > 0) {
      this.bridge.mount_media(NEOGEO_MEDIA_SLOT.MEMCARD, bytes, true);
      this.activeWritableSlotIds.add(NEOGEO_MEDIA_SLOT.MEMCARD);
      this.mountedWritableSlots.set(NEOGEO_MEDIA_SLOT.MEMCARD, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "cps" && bytes.byteLength > 0) {
      this.bridge.mount_media(CPS_MEDIA_SLOT.EEPROM, bytes, true);
      this.activeWritableSlotIds.add(CPS_MEDIA_SLOT.EEPROM);
      this.mountedWritableSlots.set(CPS_MEDIA_SLOT.EEPROM, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "ws" && bytes.byteLength > 0) {
      this.bridge.mount_media(WS_MEDIA_SLOT.SRAM, bytes, true);
      this.activeWritableSlotIds.add(WS_MEDIA_SLOT.SRAM);
      this.mountedWritableSlots.set(WS_MEDIA_SLOT.SRAM, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "ngp" && bytes.byteLength > 0) {
      this.bridge.mount_media(NGP_MEDIA_SLOT.FLASH, bytes, true);
      this.activeWritableSlotIds.add(NGP_MEDIA_SLOT.FLASH);
      this.mountedWritableSlots.set(NGP_MEDIA_SLOT.FLASH, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "vb" && bytes.byteLength > 0) {
      this.bridge.mount_media(VB_MEDIA_SLOT.SRAM, bytes, true);
      this.activeWritableSlotIds.add(VB_MEDIA_SLOT.SRAM);
      this.mountedWritableSlots.set(VB_MEDIA_SLOT.SRAM, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "fmtowns" && bytes.byteLength > 0) {
      this.bridge.mount_media(FMTOWNS_MEDIA_SLOT.CMOS, bytes, true);
      this.activeWritableSlotIds.add(FMTOWNS_MEDIA_SLOT.CMOS);
      this.mountedWritableSlots.set(FMTOWNS_MEDIA_SLOT.CMOS, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "mcd" && bytes.byteLength > 0) {
      this.bridge.mount_media(MCD_MEDIA_SLOT.BRAM_INTERNAL, bytes, true);
      this.activeWritableSlotIds.add(MCD_MEDIA_SLOT.BRAM_INTERNAL);
      this.mountedWritableSlots.set(MCD_MEDIA_SLOT.BRAM_INTERNAL, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "c64" && bytes.byteLength > 0) {
      this.bridge.mount_media(C64_MEDIA_SLOT.EASYFLASH, bytes, true);
      this.activeWritableSlotIds.add(C64_MEDIA_SLOT.EASYFLASH);
      this.mountedWritableSlots.set(C64_MEDIA_SLOT.EASYFLASH, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "coleco" && bytes.byteLength > 0) {
      this.bridge.mount_media(COLECO_MEDIA_SLOT.SAVE, bytes, true);
      this.activeWritableSlotIds.add(COLECO_MEDIA_SLOT.SAVE);
      this.mountedWritableSlots.set(COLECO_MEDIA_SLOT.SAVE, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "atari" && bytes.byteLength > 0) {
      this.bridge.mount_media(ATARI_MEDIA_SLOT.HSC_NVRAM, bytes, true);
      this.activeWritableSlotIds.add(ATARI_MEDIA_SLOT.HSC_NVRAM);
      this.mountedWritableSlots.set(ATARI_MEDIA_SLOT.HSC_NVRAM, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    } else if (this.descriptor.slug === "lynx" && bytes.byteLength > 0) {
      this.bridge.mount_media(LYNX_MEDIA_SLOT.EEPROM, bytes, true);
      this.activeWritableSlotIds.add(LYNX_MEDIA_SLOT.EEPROM);
      this.mountedWritableSlots.set(LYNX_MEDIA_SLOT.EEPROM, new Uint8Array(bytes));
      this.refreshLinearMemoryViews(false);
    }
  }

  consumeBatteryDirty(): boolean {
    const dirty = this.bridge.persistent_dirty();
    if (dirty) {
      try {
        this.bridge.flush_persistent_storage();
      } catch {
        // Non-fatal
      }
    }
    return dirty;
  }

  dispose(): void {
    this.bridge.free?.();
    this.cachedBuffer = null;
  }

  private resolveRegionSizeCap(regionId: number): number {
    if (this.descriptor.slug === "amiga") {
      if (regionId === 1) return 8 * 1024 * 1024; // Fast RAM (up to 8 MiB)
      if (regionId === 2) return 0x180000; // Slow/Ranger RAM (up to 1.5 MiB)
      return 2 * 1024 * 1024; // Chip RAM (up to 2 MiB)
    }
    if (this.descriptor.slug === "psp") return 4 * 1024 * 1024;
    if (this.descriptor.slug === "dos") return 64 * 1024 * 1024;
    if (this.descriptor.slug === "fmtowns") return 32 * 1024 * 1024;
    if (this.descriptor.slug === "dc") return 16 * 1024 * 1024;
    if (this.descriptor.slug === "n64") return 8 * 1024 * 1024;
    if (this.descriptor.slug === "saturn") return 6 * 1024 * 1024;
    return 1024 * 1024;
  }

  private detectRamRegionSize(): void {
    this.ramRegionSizes.clear();
    try {
      const regions = JSON.parse(this.bridge.debug_memory_regions_json()) as Array<{
        id: number;
        name?: string;
        size: number;
      }>;
      for (const r of regions) {
        const rid = r.id ?? 0;
        const size = Math.max(0, Number(r.size) || 0);
        this.ramRegionSizes.set(rid, Math.min(size, this.resolveRegionSizeCap(rid)));
      }
      if (this.descriptor.slug === "psp") {
        // Prefer USER_RAM (Region 1, 0x0880_0000+) instead of Region 0 (empty 8 MiB Kernel RAM)
        const userRam =
          regions.find(
            (r) => typeof r.name === "string" && r.name.toUpperCase() === "USER_RAM" && r.size > 0,
          ) ?? regions.find((r) => r.id === 1 && r.size > 0);
        if (userRam) {
          this.ramRegionId = userRam.id;
          this.ramRegionSize = Math.min(userRam.size, 4 * 1024 * 1024);
          return;
        }
      }
      if (regions[0] && regions[0].size > 0) {
        this.ramRegionId = regions[0].id ?? 0;
        this.ramRegionSize = Math.min(regions[0].size, this.resolveRegionSizeCap(this.ramRegionId));
      }
    } catch {
      this.ramRegionId = 0;
      this.ramRegionSize = 2048;
      this.ramRegionSizes.set(0, 2048);
    }
  }
}

export interface CoreLoadResult {
  readonly core: CoreInstance;
  readonly isMock: boolean;
  readonly sourceUrl: string;
  readonly notice?: string;
}

const WASM_CLASS_BY_SLUG: Record<SystemSlug, string> = {
  nes: "WasmulatorNes",
  msx: "WasmulatorMsx",
  snes: "WasmulatorSnes",
  nds: "WasmulatorNds",
  psp: "WasmulatorPsp",
  gba: "WasmulatorGba",
  gb: "WasmulatorGb",
  psx: "WasmulatorPsx",
  pce: "WasmulatorPce",
  pc88: "WasmulatorPc88",
  md: "WasmulatorMd",
  sms: "WasmulatorSms",
  x68k: "WasmulatorX68k",
  pc98: "WasmulatorPc98",
  n64: "WasmulatorN64",
  dc: "WasmulatorDc",
  saturn: "WasmulatorSaturn",
  "32x": "Wasmulator32x",
  neogeo: "WasmulatorNeoGeo",
  cps: "WasmulatorCps",
  ws: "WasmulatorWs",
  ngp: "WasmulatorNgp",
  vb: "WasmulatorVb",
  dos: "WasmulatorDos",
  fmtowns: "WasmulatorFmTowns",
  mcd: "WasmulatorMcd",
  c64: "WasmulatorC64",
  amiga: "WasmulatorAmiga",
  coleco: "WasmulatorColeco",
  atari: "WasmulatorAtari",
  lynx: "WasmulatorLynx",
};

export function resolveAssetUrl(path: string, baseHref?: string): string {
  const base =
    baseHref ??
    (typeof globalThis !== "undefined" &&
    "location" in globalThis &&
    typeof (globalThis as { location?: { href?: string } }).location?.href === "string"
      ? (globalThis as { location: { href: string } }).location.href
      : undefined);
  if (base) {
    try {
      return new URL(path, base).href;
    } catch {
      return path;
    }
  }
  return path;
}

/**
 * Dynamically loads `/wasm/wasmulator-<system>.js` + `/wasm/wasmulator-<system>.wasm`
 * (produced by `wasm-pack --target web` or `wasm-bindgen --target web` over `crates/core/wasm-abi`).
 * Resolves module URLs to full origin-qualified URLs so Vite dev's `injectQuery` does not append
 * `?import` onto static `public/wasm/*` ES modules (which Vite dev rejects with HTTP 500).
 * Gracefully falls back to the built-in interactive MockCore if the compiled artifact
 * has not been placed in `apps/web/public/wasm/` yet.
 */
export interface GlobalHostBlockBindings {
  __wasmulator_host_block_read?: (
    handle: number,
    offsetLo: number,
    offsetHi: number,
    dstPtr: number,
    len: number,
  ) => number;
  __wasmulator_host_block_write?: (
    handle: number,
    offsetLo: number,
    offsetHi: number,
    srcPtr: number,
    len: number,
  ) => number;
  __wasmulator_host_block_flush?: (handle: number) => number;
}

/**
 * Registers `#[wasm_bindgen(js_namespace = globalThis)]` synchronous host BlockStorage
 * callbacks (`__wasmulator_host_block_read/write/flush`) used by >64 MiB WASM cores
 * (`FileReaderSync` / OPFS `SyncAccessHandle`) without bare `'env'` ESM specifiers.
 */
export function registerGlobalHostBlockCallbacks(
  getMemory: () => WebAssembly.Memory | null,
  blockStorage: SyncBlockStorageHost,
  target: GlobalHostBlockBindings = globalThis as unknown as GlobalHostBlockBindings,
): () => void {
  const prevRead = target.__wasmulator_host_block_read;
  const prevWrite = target.__wasmulator_host_block_write;
  const prevFlush = target.__wasmulator_host_block_flush;

  target.__wasmulator_host_block_read = (
    handle: number,
    offsetLo: number,
    offsetHi: number,
    dstPtr: number,
    len: number,
  ): number => {
    const mem = getMemory();
    if (!mem || len < 0) return -1;
    const ptr = dstPtr >>> 0;
    const byteLen = len >>> 0;
    const buf = mem.buffer;
    if (ptr + byteLen > buf.byteLength) return -1;
    const offset = (offsetLo >>> 0) + (offsetHi >>> 0) * 0x100000000;
    const dst = new Uint8Array(buf, ptr, byteLen);
    return blockStorage.read(handle >>> 0, offset, dst);
  };

  target.__wasmulator_host_block_write = (
    handle: number,
    offsetLo: number,
    offsetHi: number,
    srcPtr: number,
    len: number,
  ): number => {
    const mem = getMemory();
    if (!mem || len < 0) return -1;
    const ptr = srcPtr >>> 0;
    const byteLen = len >>> 0;
    const buf = mem.buffer;
    if (ptr + byteLen > buf.byteLength) return -1;
    const offset = (offsetLo >>> 0) + (offsetHi >>> 0) * 0x100000000;
    const src = new Uint8Array(buf, ptr, byteLen);
    return blockStorage.write(handle >>> 0, offset, src);
  };

  target.__wasmulator_host_block_flush = (handle: number): number => {
    if (typeof blockStorage.flush === "function") {
      return blockStorage.flush(handle >>> 0);
    }
    return 0;
  };

  return () => {
    target.__wasmulator_host_block_read = prevRead;
    target.__wasmulator_host_block_write = prevWrite;
    target.__wasmulator_host_block_flush = prevFlush;
  };
}

export async function loadSystemCore(
  slug: SystemSlug,
  blockStorage: SyncBlockStorageHost,
  basePath = "/wasm",
): Promise<CoreLoadResult> {
  const cleanBase = basePath.replace(/\/$/, "");
  const wasmUrl = resolveAssetUrl(`${cleanBase}/wasmulator-${slug}.wasm`);
  const jsUrl = resolveAssetUrl(`${cleanBase}/wasmulator-${slug}.js`);

  if (typeof fetch !== "function" || typeof WebAssembly === "undefined") {
    return {
      core: new MockCore(slug),
      isMock: true,
      sourceUrl: wasmUrl,
      notice: "WebAssembly unavailable in current environment; using built-in test-pattern core.",
    };
  }

  try {
    // Check WASM binary presence & content-type (guards against SPA servers returning 200 text/html)
    // Support both canonical `wasmulator-<slug>.wasm` and wasm-bindgen default `wasmulator-<slug>_bg.wasm`
    let resolvedWasmUrl = wasmUrl;
    const isValidWasmHead = async (candidate: string): Promise<boolean> => {
      const res = await fetch(candidate, { method: "HEAD" });
      const ct = (res.headers.get("content-type") ?? "").toLowerCase();
      return res.ok && !ct.includes("text/html");
    };

    if (!(await isValidWasmHead(resolvedWasmUrl))) {
      const bgUrl = resolveAssetUrl(`${cleanBase}/wasmulator-${slug}_bg.wasm`);
      if (await isValidWasmHead(bgUrl)) {
        resolvedWasmUrl = bgUrl;
      } else {
        return {
          core: new MockCore(slug),
          isMock: true,
          sourceUrl: wasmUrl,
          notice: `${wasmUrl} not deployed yet; using interactive built-in test-pattern core.`,
        };
      }
    }

    // Load wasm-bindgen JS glue dynamically at runtime using an origin-qualified URL
    // so both Vite dev (5173) and Vite preview/prod (4173) serve it cleanly as raw ESM.
    const mod = (await import(/* @vite-ignore */ jsUrl)) as {
      default?: (
        input?: { module_or_path: string } | string,
      ) => Promise<{ memory: WebAssembly.Memory }>;
      [key: string]: unknown;
    };

    if (typeof mod.default !== "function") {
      return {
        core: new MockCore(slug),
        isMock: true,
        sourceUrl: resolvedWasmUrl,
        notice: `${jsUrl} missing wasm-bindgen init export; falling back to built-in test-pattern core.`,
      };
    }

    const wasmInit = await mod.default({ module_or_path: resolvedWasmUrl });
    const ctorName = WASM_CLASS_BY_SLUG[slug];
    const MachineCtor = (mod[ctorName] ??
      Object.values(mod).find(
        (v) =>
          typeof v === "function" &&
          v !== mod.default &&
          typeof (v as { prototype?: { run_frame?: unknown } }).prototype?.run_frame === "function",
      )) as (new () => WasmBridgeMachineInstance) | undefined;

    if (!MachineCtor || !wasmInit?.memory) {
      return {
        core: new MockCore(slug),
        isMock: true,
        sourceUrl: wasmUrl,
        notice: `${jsUrl} missing Hybrid ABI class '${ctorName}'; falling back to built-in test-pattern core.`,
      };
    }

    registerGlobalHostBlockCallbacks(() => wasmInit.memory, blockStorage);
    const instance = new MachineCtor();
    return {
      core: new WasmHybridCore(slug, wasmInit.memory, instance, blockStorage),
      isMock: false,
      sourceUrl: wasmUrl,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      core: new MockCore(slug),
      isMock: true,
      sourceUrl: wasmUrl,
      notice: `Could not load ${wasmUrl} (${msg}); using interactive built-in test-pattern core.`,
    };
  }
}
