// SPDX-License-Identifier: MIT
// Main-thread client bridging the Dedicated Emulator Web Worker, OffscreenCanvas (or main-thread
// WebGPU/WebGL2 fallback), and SAB/Transferable dual-mode transport.

import {
  createZeroRumbleState,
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
  type GbDmgPaletteColors,
  type GbDmgPalettePreset,
  type GbHardwareProfile,
  type GbRuntimeConfig,
  type GbaRuntimeConfig,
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
  type MdRuntimeConfig,
  type MdVideoOptions,
  type MovieStats,
  type MsxExpansionAudioConfig,
  type MsxMachineProfile,
  type MsxProfileConfig,
  type MsxRegion,
  type N643dScale,
  type N64ControllerPaks,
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
  type PspMpegPrefetchStats,
  type PspRuntimeConfig,
  type PspUtilityDialogRequest,
  type PspUtilityDialogResponse,
  type Psx3dScale,
  type PsxControllerMode,
  type PsxRegion,
  type PsxRuntimeConfig,
  type PsxVideoOptions,
  type RamSearchHit,
  type RamSearchOp,
  type RendererBackendKind,
  type ResetKind,
  type RewindStats,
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
  type X68kMachineProfile,
  type X68kRuntimeConfig,
  type X68kVideoOptions,
} from "../abi/types.js";
import type { CalibrationConfig } from "../renderer/calibration.js";
import { createHostRenderer } from "../renderer/create-renderer.js";
import { WGP1_HEADER_BYTES } from "../renderer/gpu-command-decoder.js";
import type {
  BuiltInShaderId,
  CustomShaderPreset,
  RenderBackend,
  ShaderApplyResult,
} from "../renderer/types.js";
import { SabInputSlot } from "../transport/sab-ring-buffer.js";
import type { TransportBundle } from "../transport/transport.js";
import { resolveRendererCalibration } from "./gb-control.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export interface TelemetryFrameEvent {
  readonly stats: FrameStats;
  readonly rumble: RumbleState;
  readonly gpuMs: number;
  readonly rendererBackend: RendererBackendKind;
  readonly audioFillPct: number;
  readonly drcRatio: number;
  readonly rewindStats: RewindStats;
  readonly movieStats: MovieStats;
  readonly batteryDirty: boolean;
  readonly dirtyMediaSlots?: readonly number[];
  readonly x68kCowStats?: X68kCowOverlayStats;
  readonly cassetteStatus?: CassetteStatus;
  readonly mediaBacking?: "memory" | "file-reader-sync" | "opfs-sync-handle";
  readonly videoWidth?: number;
  readonly videoHeight?: number;
  readonly interlacedField?: InterlaceField;
  readonly frame1Pixels?: Uint8Array;
  readonly frame1Width?: number;
  readonly frame1Height?: number;
  readonly frame1TouchCapable?: boolean;
  readonly pc98CowStats?: Pc98CowStats | null;
  readonly pc98JitStats?: Pc98JitStats | null;
  readonly dosCowStats?: DosCowStats | null;
  readonly dosJitStats?: DosJitStats | null;
  readonly fmtownsCowStats?: FmTownsCowStats | null;
  readonly fmtownsJitStats?: FmTownsJitStats | null;
  readonly amigaCowStats?: AmigaCowStats | null;
}

export interface WorkerReadyEvent {
  readonly descriptor: SystemDescriptor;
  readonly isMock: boolean;
  readonly notice?: string;
  readonly transportMode: TransportMode;
  readonly rendererBackend: RendererBackendKind;
  readonly activeShaderName: string;
  readonly rewindStats: RewindStats;
  readonly movieStats: MovieStats;
  readonly msxProfile?: MsxProfileConfig;
  readonly msxExpansionAudio?: MsxExpansionAudioConfig;
  readonly snesConfig?: SnesRuntimeConfig;
  readonly ndsConfig?: NdsRuntimeConfig;
  readonly pspConfig?: PspRuntimeConfig;
  readonly gbaConfig?: GbaRuntimeConfig;
  readonly gbConfig?: GbRuntimeConfig;
  readonly psxConfig?: PsxRuntimeConfig;
  readonly pceConfig?: PceRuntimeConfig;
  readonly pc88Config?: Pc88RuntimeConfig;
  readonly pc98Config?: Pc98RuntimeConfig;
  readonly pc98CowStats?: Pc98CowStats | null;
  readonly pc98JitStats?: Pc98JitStats | null;
  readonly mdConfig?: MdRuntimeConfig;
  readonly smsConfig?: SmsRuntimeConfig;
  readonly x68kConfig?: X68kRuntimeConfig;
  readonly x68kCowStats?: X68kCowOverlayStats;
  readonly n64Config?: N64RuntimeConfig;
  readonly dcConfig?: DcRuntimeConfig;
  readonly saturnConfig?: SaturnRuntimeConfig;
  readonly sega32xConfig?: Sega32xRuntimeConfig;
  readonly neogeoConfig?: NeoGeoRuntimeConfig;
  readonly cpsConfig?: CpsRuntimeConfig;
  readonly wsConfig?: WsRuntimeConfig;
  readonly ngpConfig?: NgpRuntimeConfig;
  readonly vbConfig?: VbRuntimeConfig;
  readonly dosConfig?: DosRuntimeConfig;
  readonly dosCowStats?: DosCowStats | null;
  readonly dosJitStats?: DosJitStats | null;
  readonly fmtownsConfig?: FmTownsRuntimeConfig;
  readonly fmtownsCowStats?: FmTownsCowStats | null;
  readonly fmtownsJitStats?: FmTownsJitStats | null;
  readonly mcdConfig?: McdRuntimeConfig;
  readonly c64Config?: C64RuntimeConfig;
  readonly amigaConfig?: AmigaRuntimeConfig;
  readonly amigaCowStats?: AmigaCowStats | null;
  readonly colecoConfig?: ColecoRuntimeConfig;
  readonly atariConfig?: AtariRuntimeConfig;
  readonly atariActiveModel?: AtariActiveModel;
  readonly lynxConfig?: LynxRuntimeConfig;
  readonly lynxEffectiveOrientation?: LynxEffectiveOrientation;
  readonly handlesNativeGbColorCorrection?: boolean;
  readonly handlesNativeSmsColorCorrection?: boolean;
  readonly cassetteStatus?: CassetteStatus;
  readonly opl4WavebankLoaded?: boolean;
}

export interface MsxProfileUpdatedEvent {
  readonly profile: MsxMachineProfile;
  readonly region: MsxRegion;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
}

export interface Pc88ProfileUpdatedEvent {
  readonly profile: Pc88MachineProfile;
  readonly mode: Pc88BootMode;
  readonly scanlines200: boolean;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly rewindStats?: RewindStats;
}

export interface Pc98ProfileUpdatedEvent {
  readonly profile: Pc98MachineProfile;
  readonly soundBoard: Pc98SoundBoard;
  readonly scanlines24k: boolean;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly rewindStats?: RewindStats;
}

export interface X68kProfileUpdatedEvent {
  readonly profile: X68kMachineProfile;
  readonly ramMb: number;
  readonly displayName: string;
  readonly recommendedRewindStride: number;
}

export interface SnesRegionUpdatedEvent {
  readonly region: SnesRegion;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
}

export interface PsxRegionUpdatedEvent {
  readonly region: PsxRegion;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
}

export interface MdRegionUpdatedEvent {
  readonly region: MdRegion;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
}

export interface SmsProfileUpdatedEvent {
  readonly profile: SmsProfile;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
}

export interface N64ConfigUpdatedEvent {
  readonly config: N64RuntimeConfig;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
}

export interface N64RegionUpdatedEvent {
  readonly region: N64Region;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
}

export interface N64ControllerPakUpdatedEvent {
  readonly port: number;
  readonly pak: N64PakKind;
  readonly controllerPaks: N64ControllerPaks;
}

export interface DcConfigUpdatedEvent {
  readonly config: DcRuntimeConfig;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
}

export interface DcRegionUpdatedEvent {
  readonly region: DcRegion;
  readonly cable: DcCableKind;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
}

export interface DcMaplePortUpdatedEvent {
  readonly port: number;
  readonly slot: DcMapleSlotKind;
  readonly maplePorts: DcMaplePorts;
}

export interface DcDiscSwappedEvent {
  readonly name: string;
  readonly backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
  readonly byteLength: number;
}

export interface SaturnConfigUpdatedEvent {
  readonly config: SaturnRuntimeConfig;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
}

export interface SaturnRegionUpdatedEvent {
  readonly region: SaturnRegion;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
}

export interface SaturnCartSlotUpdatedEvent {
  readonly cartSlot: SaturnCartSlot;
  readonly recommendedRewindStride: number;
}

export interface SaturnDiscSwappedEvent {
  readonly name: string;
  readonly backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
  readonly byteLength: number;
}

export interface Sega32xConfigUpdatedEvent {
  readonly config: Sega32xRuntimeConfig;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
}

export interface Sega32xRegionUpdatedEvent {
  readonly region: Sega32xRegion;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
}

export interface NeoGeoConfigUpdatedEvent {
  readonly config: NeoGeoRuntimeConfig;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
}

export interface NeoGeoMachineModeUpdatedEvent {
  readonly machineMode: NeoGeoMachineMode;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
}

export interface CpsConfigUpdatedEvent {
  readonly config: CpsRuntimeConfig;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
}

export interface WsConfigUpdatedEvent {
  readonly config: WsRuntimeConfig;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
}

export interface NgpConfigUpdatedEvent {
  readonly config: NgpRuntimeConfig;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
}

export interface VbConfigUpdatedEvent {
  readonly config: VbRuntimeConfig;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
}

export interface DosConfigUpdatedEvent {
  readonly config: DosRuntimeConfig;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
  readonly rewindStats?: RewindStats;
}

export interface DosDiscSwappedEvent {
  readonly name: string;
  readonly backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
  readonly byteLength: number;
}

export interface FmTownsConfigUpdatedEvent {
  readonly config: FmTownsRuntimeConfig;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
  readonly rewindStats?: RewindStats;
}

export interface FmTownsDiscSwappedEvent {
  readonly name: string;
  readonly backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
  readonly byteLength: number;
}

export interface McdConfigUpdatedEvent {
  readonly config: McdRuntimeConfig;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
  readonly rewindStats?: RewindStats;
}

export interface McdRegionUpdatedEvent {
  readonly region: McdRegion;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly rewindStats?: RewindStats;
}

export interface McdDiscSwappedEvent {
  readonly name: string;
  readonly backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
  readonly byteLength: number;
}

export interface C64ConfigUpdatedEvent {
  readonly config: C64RuntimeConfig;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
  readonly rewindStats?: RewindStats;
}

export interface C64RegionUpdatedEvent {
  readonly region: C64Region;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly rewindStats?: RewindStats;
}

export interface AmigaConfigUpdatedEvent {
  readonly config: AmigaRuntimeConfig;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
  readonly rewindStats?: RewindStats;
}

export interface AmigaRegionUpdatedEvent {
  readonly region: AmigaRegion;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly rewindStats?: RewindStats;
}

export interface ColecoConfigUpdatedEvent {
  readonly config: ColecoRuntimeConfig;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
  readonly rewindStats?: RewindStats;
}

export interface ColecoRegionUpdatedEvent {
  readonly region: ColecoRegion;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly rewindStats?: RewindStats;
}

export interface AtariConfigUpdatedEvent {
  readonly config: AtariRuntimeConfig;
  readonly activeModel: AtariActiveModel;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
  readonly rewindStats?: RewindStats;
}

export interface AtariModelUpdatedEvent {
  readonly model: AtariModel;
  readonly activeModel: AtariActiveModel;
  readonly displayName: string;
  readonly rewindStats?: RewindStats;
}

export interface AtariRegionUpdatedEvent {
  readonly region: AtariRegion;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly rewindStats?: RewindStats;
}

export interface LynxConfigUpdatedEvent {
  readonly config: LynxRuntimeConfig;
  readonly effectiveOrientation?: LynxEffectiveOrientation;
  readonly displayName: string;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly recommendedRewindStride: number;
  readonly rewindStats?: RewindStats;
}

export interface PsxDiscSwappedEvent {
  readonly name: string;
  readonly backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
  readonly byteLength: number;
}

export interface FirmwareMountedEvent {
  readonly slotKey: string;
  readonly ok: boolean;
  readonly opl4WavebankLoaded?: boolean;
  readonly msxExpansionAudio?: MsxExpansionAudioConfig;
  readonly error?: string;
}

export interface WorkerClientCallbacks {
  onReady(ev: WorkerReadyEvent): void;
  onFrame(ev: TelemetryFrameEvent): void;
  onShaderResult(res: ShaderApplyResult): void;
  onOpfsLockError(resourceKey: string, reason: string): void;
  onNotice(message: string, severity: "info" | "warn" | "error"): void;
  onCassetteStatus?(status: CassetteStatus): void;
  onMsxProfileUpdated?(ev: MsxProfileUpdatedEvent): void;
  onMsxExpansionAudioUpdated?(config: MsxExpansionAudioConfig): void;
  onPc88ProfileUpdated?(ev: Pc88ProfileUpdatedEvent): void;
  onPc88DiskInfo?(info: Pc88DiskSlotInfo): void;
  onPc98ProfileUpdated?(ev: Pc98ProfileUpdatedEvent): void;
  onPc98DiskInfo?(info: Pc98DiskSlotInfo): void;
  onPc98CowStats?(stats: Pc98CowStats): void;
  onPc98JitStats?(stats: Pc98JitStats): void;
  onX68kProfileUpdated?(ev: X68kProfileUpdatedEvent): void;
  onX68kVideoOptionsUpdated?(options: X68kVideoOptions): void;
  onSnesRegionUpdated?(ev: SnesRegionUpdatedEvent): void;
  onSnesVideoOptionsUpdated?(options: SnesVideoOptions): void;
  onSnesMousePortUpdated?(port: SnesMousePort): void;
  onNds3dScaleUpdated?(scale: Nds3dScale): void;
  onPsp3dScaleUpdated?(scale: Psp3dScale): void;
  onGbaVideoOptionsUpdated?(options: GbaVideoOptions): void;
  onGbProfileUpdated?(profile: GbHardwareProfile): void;
  onGbDmgPaletteUpdated?(ev: {
    readonly preset: GbDmgPalettePreset;
    readonly colors: GbDmgPaletteColors;
  }): void;
  onGbColorCorrectionUpdated?(enabled: boolean): void;
  onPsxRegionUpdated?(ev: PsxRegionUpdatedEvent): void;
  onPsxVideoOptionsUpdated?(options: PsxVideoOptions): void;
  onPsxControllerModeUpdated?(mode: PsxControllerMode): void;
  onPsxDiscSwapped?(ev: PsxDiscSwappedEvent): void;
  onPceProfileUpdated?(ev: {
    readonly profile: PceHardwareProfile;
    readonly recommendedRewindStride: number;
  }): void;
  onPceVideoOptionsUpdated?(options: PceVideoOptions): void;
  onPcePadModeUpdated?(config: PcePadConfig): void;
  onMdRegionUpdated?(ev: MdRegionUpdatedEvent): void;
  onMdPadModeUpdated?(mode: MdPadMode): void;
  onMdVideoOptionsUpdated?(options: MdVideoOptions): void;
  onSmsProfileUpdated?(ev: SmsProfileUpdatedEvent): void;
  onSmsVideoOptionsUpdated?(options: SmsVideoOptions): void;
  onN64ConfigUpdated?(ev: N64ConfigUpdatedEvent): void;
  onN64RegionUpdated?(ev: N64RegionUpdatedEvent): void;
  onN64VideoOptionsUpdated?(options: N64VideoOptions): void;
  onN64ControllerPakUpdated?(ev: N64ControllerPakUpdatedEvent): void;
  onDcConfigUpdated?(ev: DcConfigUpdatedEvent): void;
  onDcRegionUpdated?(ev: DcRegionUpdatedEvent): void;
  onDcVideoOptionsUpdated?(options: DcVideoOptions): void;
  onDcMaplePortUpdated?(ev: DcMaplePortUpdatedEvent): void;
  onDcDiscSwapped?(ev: DcDiscSwappedEvent): void;
  onSaturnConfigUpdated?(ev: SaturnConfigUpdatedEvent): void;
  onSaturnRegionUpdated?(ev: SaturnRegionUpdatedEvent): void;
  onSaturnCartSlotUpdated?(ev: SaturnCartSlotUpdatedEvent): void;
  onSaturnPadModeUpdated?(padMode: SaturnPadMode): void;
  onSaturnVideoOptionsUpdated?(options: SaturnVideoOptions): void;
  onSaturnWasmJitUpdated?(enabled: boolean): void;
  onSaturnDiscSwapped?(ev: SaturnDiscSwappedEvent): void;
  onSega32xConfigUpdated?(ev: Sega32xConfigUpdatedEvent): void;
  onSega32xRegionUpdated?(ev: Sega32xRegionUpdatedEvent): void;
  onSega32xPadModeUpdated?(mode: Sega32xPadMode): void;
  onSega32xVideoOptionsUpdated?(options: Sega32xVideoOptions): void;
  onSega32xWasmJitUpdated?(enabled: boolean): void;
  onNeoGeoConfigUpdated?(ev: NeoGeoConfigUpdatedEvent): void;
  onNeoGeoMachineModeUpdated?(ev: NeoGeoMachineModeUpdatedEvent): void;
  onNeoGeoRegionUpdated?(region: NeoGeoRegion): void;
  onNeoGeoVideoOptionsUpdated?(ev: { readonly cropOverscan: boolean; readonly spriteLimit: boolean }): void;
  onNeoGeoBiosModeUpdated?(biosMode: NeoGeoBiosMode): void;
  onNeoGeoDipSwitchesUpdated?(dipSwitches: number): void;
  onCpsConfigUpdated?(ev: CpsConfigUpdatedEvent): void;
  onCpsBoardUpdated?(board: CpsBoardProfile): void;
  onCpsRotationUpdated?(ev: { readonly rotation: CpsRotation; readonly tateRotateControls: boolean }): void;
  onCpsPlayersUpdated?(players: CpsPlayers): void;
  onCpsRegionUpdated?(region: CpsRegion): void;
  onCpsQsoundEchoUpdated?(enabled: boolean): void;
  onCpsDipsUpdated?(ev: { readonly dipA: number; readonly dipB: number; readonly dipC: number }): void;
  onWsConfigUpdated?(ev: WsConfigUpdatedEvent): void;
  onWsModelUpdated?(model: WsModel): void;
  onWsOrientationUpdated?(ev: {
    readonly orientation: WsOrientation;
    readonly autoRotateControls: boolean;
  }): void;
  onWsVideoOptionsUpdated?(ev: {
    readonly lcdColorCorrection: boolean;
    readonly lcdPersistence: boolean;
  }): void;
  onWsMonoPaletteUpdated?(monoPalette: WsMonoPalette): void;
  onNgpConfigUpdated?(ev: NgpConfigUpdatedEvent): void;
  onNgpModelUpdated?(model: NgpModel): void;
  onNgpLanguageUpdated?(language: NgpLanguage): void;
  onNgpVideoOptionsUpdated?(ev: {
    readonly lcdColorCorrection: boolean;
    readonly monoPalette: NgpMonoPalette;
  }): void;
  onNgpBiosModeUpdated?(biosMode: NgpBiosMode): void;
  onVbConfigUpdated?(ev: VbConfigUpdatedEvent): void;
  onVbStereoModeUpdated?(stereoMode: VbStereoMode): void;
  onVbEyeSelectUpdated?(eyeSelect: VbEyeSelect): void;
  onVbAnaglyphGhostingUpdated?(anaglyphGhosting: number): void;
  onVbParallaxScaleUpdated?(parallaxScale: number): void;
  onDosConfigUpdated?(ev: DosConfigUpdatedEvent): void;
  onDosVideoOptionsUpdated?(cgaComposite: boolean): void;
  onDosWasmJitUpdated?(enabled: boolean): void;
  onDosCowStats?(stats: DosCowStats): void;
  onDosJitStats?(stats: DosJitStats): void;
  onDosDiscSwapped?(ev: DosDiscSwappedEvent): void;
  onFmTownsConfigUpdated?(ev: FmTownsConfigUpdatedEvent): void;
  onFmTownsVideoOptionsUpdated?(scanlineMode: FmTownsScanlineMode): void;
  onFmTownsWasmJitUpdated?(enabled: boolean): void;
  onFmTownsCowStats?(stats: FmTownsCowStats): void;
  onFmTownsJitStats?(stats: FmTownsJitStats): void;
  onFmTownsDiscSwapped?(ev: FmTownsDiscSwappedEvent): void;
  onMcdConfigUpdated?(ev: McdConfigUpdatedEvent): void;
  onMcdRegionUpdated?(ev: McdRegionUpdatedEvent): void;
  onMcdPadModeUpdated?(mode: McdPadMode): void;
  onMcdVideoOptionsUpdated?(options: McdVideoOptions): void;
  onMcdBramCartUpdated?(ev: {
    readonly enabled: boolean;
    readonly recommendedRewindStride: number;
    readonly rewindStats?: RewindStats;
  }): void;
  onMcdDiscSwapped?(ev: McdDiscSwappedEvent): void;
  onC64ConfigUpdated?(ev: C64ConfigUpdatedEvent): void;
  onC64RegionUpdated?(ev: C64RegionUpdatedEvent): void;
  onC64SidUpdated?(ev: { readonly sidModel: C64SidModel; readonly digiBoost: boolean }): void;
  onC64VideoOptionsUpdated?(showBorders: boolean): void;
  onC64JoySwapUpdated?(joySwap: boolean): void;
  onC64Mouse1351Updated?(enabled: boolean): void;
  onC64TrueDrive1541Updated?(enabled: boolean): void;
  onAmigaConfigUpdated?(ev: AmigaConfigUpdatedEvent): void;
  onAmigaRegionUpdated?(ev: AmigaRegionUpdatedEvent): void;
  onAmigaVideoOptionsUpdated?(deinterlace: AmigaDeinterlaceMode): void;
  onAmigaAudioOptionsUpdated?(ev: {
    readonly audioFilter: AmigaAudioFilterMode;
    readonly stereoSeparation: number;
  }): void;
  onAmigaFloppyTurboUpdated?(enabled: boolean): void;
  onAmigaCd32PadUpdated?(enabled: boolean): void;
  onAmigaCowStats?(stats: AmigaCowStats): void;
  onColecoConfigUpdated?(ev: ColecoConfigUpdatedEvent): void;
  onColecoRegionUpdated?(ev: ColecoRegionUpdatedEvent): void;
  onColecoSgmUpdated?(ev: { readonly enabled: boolean; readonly displayName: string }): void;
  onColecoVideoOptionsUpdated?(ev: {
    readonly spriteLimit: boolean;
    readonly overscanBorder: boolean;
  }): void;
  onColecoBiosModeUpdated?(biosMode: ColecoBiosMode): void;
  onColecoControllerUpdated?(controller: ColecoControllerMode): void;
  onAtariConfigUpdated?(ev: AtariConfigUpdatedEvent): void;
  onAtariModelUpdated?(ev: AtariModelUpdatedEvent): void;
  onAtariRegionUpdated?(ev: AtariRegionUpdatedEvent): void;
  onAtariVideoOptionsUpdated?(ev: {
    readonly phosphorBlend: boolean;
    readonly artifactColors: boolean;
  }): void;
  onAtariControllerUpdated?(controller: AtariControllerMode): void;
  onAtariPokeyUpdated?(pokey: AtariPokeyMode): void;
  onAtariHscEnabledUpdated?(enabled: boolean): void;
  onLynxConfigUpdated?(ev: LynxConfigUpdatedEvent): void;
  onLynxModelUpdated?(ev: { readonly model: LynxModel; readonly displayName: string }): void;
  onLynxOrientationUpdated?(ev: {
    readonly orientation: LynxOrientation;
    readonly autoRotateControls: boolean;
    readonly effectiveOrientation?: LynxEffectiveOrientation;
  }): void;
  onLynxVideoOptionsUpdated?(ev: {
    readonly lcdColorCorrection: boolean;
    readonly lcdGrid: boolean;
  }): void;
  onLynxBiosModeUpdated?(biosMode: LynxBiosMode): void;
  onRewindStatsUpdated?(stats: RewindStats): void;
  onPspUtilityDialog?(request: PspUtilityDialogRequest): void;
  onPspMpegStatus?(stats: PspMpegPrefetchStats): void;
  onFirmwareMounted?(ev: FirmwareMountedEvent): void;
  onFirmwareCleared?(ev: FirmwareMountedEvent): void;
}

const EMPTY_GPU_CMD_BYTES = new Uint8Array(0);

export interface MainThreadFramePayload {
  readonly frameIndex: number;
  readonly framePixels: Uint8Array;
  readonly frameWidth: number;
  readonly frameHeight: number;
  readonly frameInterlacedField?: InterlaceField;
  readonly frame1Pixels?: Uint8Array;
  readonly frame1Width?: number;
  readonly frame1Height?: number;
  readonly frame1TouchCapable?: boolean;
  readonly gpuCmdBytes?: Uint8Array;
  readonly nds3dScale?: Nds3dScale;
  readonly psp3dScale?: Psp3dScale;
  readonly psx3dScale?: Psx3dScale;
  readonly n643dScale?: N643dScale;
  readonly dc3dScale?: Dc3dScale;
  readonly saturn3dScale?: Saturn3dScale;
}

/**
 * Presents a transferred worker frame on the main-thread WebGPU/WebGL2 fallback backend.
 * Executes any active `WGP1` 3D command stream, or explicitly clears stale 3D state when a
 * 3D-capable frame emits 0 commands (e.g. 3D disabled across a screen transition).
 */
export function presentMainThreadFrame(
  renderer: RenderBackend,
  payload: MainThreadFramePayload,
): { readonly gpuMs: number; readonly backend: RendererBackendKind } {
  let extra3dMs = 0;
  const activeScale =
    payload.saturn3dScale ??
    payload.dc3dScale ??
    payload.n643dScale ??
    payload.psx3dScale ??
    payload.psp3dScale ??
    payload.nds3dScale ??
    1;
  if (renderer.executeGpuCommands) {
    if (payload.gpuCmdBytes && payload.gpuCmdBytes.byteLength > WGP1_HEADER_BYTES) {
      const m3d = renderer.executeGpuCommands(
        payload.gpuCmdBytes,
        activeScale,
        payload.frameIndex,
      );
      extra3dMs = m3d.gpuMs;
    } else if (
      payload.saturn3dScale !== undefined ||
      payload.dc3dScale !== undefined ||
      payload.n643dScale !== undefined ||
      payload.psx3dScale !== undefined ||
      payload.psp3dScale !== undefined ||
      payload.nds3dScale !== undefined ||
      payload.gpuCmdBytes !== undefined
    ) {
      renderer.executeGpuCommands(
        EMPTY_GPU_CMD_BYTES,
        activeScale,
        payload.frameIndex,
      );
    }
  }

  const topSurface = {
    displayId: 0,
    width: payload.frameWidth,
    height: payload.frameHeight,
    strideBytes: payload.frameWidth * 4,
    format: "rgba8888" as const,
    pixels: payload.framePixels,
    interlacedField: payload.frameInterlacedField ?? ("progressive" as const),
  };

  const metrics =
    payload.frame1Pixels &&
    payload.frame1Width &&
    payload.frame1Height &&
    payload.frame1TouchCapable !== false &&
    renderer.presentDual2D
      ? renderer.presentDual2D(
          topSurface,
          {
            displayId: 1,
            width: payload.frame1Width,
            height: payload.frame1Height,
            strideBytes: payload.frame1Width * 4,
            format: "rgba8888",
            pixels: payload.frame1Pixels,
            interlacedField: "progressive",
          },
          payload.frameIndex,
        )
      : renderer.present2D(topSurface, payload.frameIndex);

  return {
    gpuMs: metrics.gpuMs + extra3dMs,
    backend: metrics.backend,
  };
}

/**
 * Applies host calibration onto the main-thread fallback renderer while enforcing the native
 * GB/GBC color-correction guard so CGB LCD color correction is never applied twice.
 */
export function applyMainThreadCalibration(
  renderer: RenderBackend,
  systemSlug: SystemSlug,
  calibration: CalibrationConfig,
  handlesNativeGbColorCorrection: boolean,
  handlesNativeSmsColorCorrection = false,
): CalibrationConfig {
  const effective = resolveRendererCalibration(
    systemSlug,
    calibration,
    handlesNativeGbColorCorrection,
    handlesNativeSmsColorCorrection,
  );
  renderer.setCalibration(effective);
  return effective;
}

export class EmulatorWorkerClient {
  private readonly worker: Worker;
  private readonly callbacks: WorkerClientCallbacks;
  private transportMode: TransportMode = "transferable";
  private sabInput: SabInputSlot | null = null;
  private mainRenderer: RenderBackend | null = null;
  private lastRewindStats: RewindStats | null = null;
  private activeSystemSlug: SystemSlug = "nes";
  private handlesNativeGbColorCorrection = false;
  private handlesNativeSmsColorCorrection = false;
  private lastCalibration: CalibrationConfig | null = null;
  private usingOffscreen = false;
  private busy = false;
  private nextReqId = 1;

  private readonly pendingSave = new Map<
    number,
    { resolve: (bytes: Uint8Array) => void; reject: (err: Error) => void }
  >();
  private readonly pendingLoad = new Map<
    number,
    { resolve: () => void; reject: (err: Error) => void }
  >();
  private readonly pendingSearch = new Map<
    number,
    (res: { hits: RamSearchHit[]; candidateCount: number }) => void
  >();
  private readonly pendingMovieStop = new Map<
    number,
    { resolve: (res: { bytes: Uint8Array; frameCount: number }) => void; reject: (err: Error) => void }
  >();
  private readonly pendingBattery = new Map<number, (bytes: Uint8Array | null) => void>();
  private readonly pendingMediaSlot = new Map<number, (bytes: Uint8Array | null) => void>();
  private readonly pendingCowExport = new Map<
    number,
    (res: { readonly bytes: Uint8Array | null; readonly stats: X68kCowOverlayStats }) => void
  >();
  private readonly pendingCowImport = new Map<
    number,
    (res: { readonly ok: boolean; readonly stats: X68kCowOverlayStats; readonly error?: string }) => void
  >();
  private readonly pendingCowReset = new Map<number, (stats: X68kCowOverlayStats) => void>();

  constructor(callbacks: WorkerClientCallbacks, workerOverride?: Worker) {
    this.callbacks = callbacks;
    this.worker =
      workerOverride ??
      new Worker(new URL("./emulator-worker.ts", import.meta.url), {
        type: "module",
      });
    this.worker.onmessage = (ev: MessageEvent) => {
      this.handleWorkerMessage(ev.data as WorkerToMainMessage);
    };
    this.worker.onerror = (ev) => {
      this.busy = false;
      this.callbacks.onNotice(`Worker error: ${ev.message}`, "error");
    };
  }

  async init(params: {
    systemSlug: SystemSlug;
    canvas: HTMLCanvasElement;
    transport: TransportBundle;
    sampleRate: number;
  }): Promise<void> {
    this.activeSystemSlug = params.systemSlug;
    this.handlesNativeGbColorCorrection = false;
    this.handlesNativeSmsColorCorrection = false;
    this.transportMode = params.transport.mode;
    const width = Math.max(1, params.canvas.width || 640);
    const height = Math.max(1, params.canvas.height || 480);

    let offscreen: OffscreenCanvas | undefined;
    const transfer: Transferable[] = [];

    if (typeof params.canvas.transferControlToOffscreen === "function") {
      try {
        offscreen = params.canvas.transferControlToOffscreen();
        transfer.push(offscreen);
        this.usingOffscreen = true;
      } catch {
        this.usingOffscreen = false;
      }
    }

    if (!this.usingOffscreen) {
      this.mainRenderer = await createHostRenderer(params.canvas, "auto");
    }

    const msg: MainToWorkerMessage = {
      type: "init",
      systemSlug: params.systemSlug,
      transportMode: params.transport.mode,
      offscreenCanvas: offscreen,
      canvasWidth: width,
      canvasHeight: height,
      sampleRate: params.sampleRate,
    };

    if (params.transport.mode === "sab") {
      this.sabInput = new SabInputSlot(params.transport.inputSab);
      msg.inputSab = params.transport.inputSab;
      msg.audioSab = params.transport.audioSab;
    } else {
      this.sabInput = null;
      msg.audioPort = params.transport.workerAudioPort;
      transfer.push(params.transport.workerAudioPort);
    }

    this.worker.postMessage(msg, transfer);
  }

  get isBusy(): boolean {
    return this.busy;
  }

  loadSystem(systemSlug: SystemSlug): void {
    this.activeSystemSlug = systemSlug;
    this.handlesNativeGbColorCorrection = false;
    this.handlesNativeSmsColorCorrection = false;
    this.busy = false;
    this.post({ type: "load-system", systemSlug });
  }

  mountMediaFile(slotId: number, file: File, writable?: boolean): void {
    this.post({ type: "mount-media", slotId, name: file.name, file, writable });
  }

  mountMediaBytes(slotId: number, name: string, bytes: Uint8Array, writable?: boolean): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      {
        type: "mount-media",
        slotId,
        name,
        bytes: copy,
        writable,
      } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  mountPinnedMedia(slotId: number, name: string, pinnedKey: string, writable?: boolean): void {
    this.post({ type: "mount-media", slotId, name, pinnedKey, writable });
  }

  ejectMedia(slotId: number): void {
    this.post({ type: "eject-media", slotId });
  }

  mountFirmware(slotKey: string, bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "mount-firmware", slotKey, bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  clearFirmware(slotKey: string): void {
    this.post({ type: "clear-firmware", slotKey });
  }

  setMsxProfile(profile: MsxMachineProfile, region: MsxRegion): void {
    this.post({ type: "set-msx-profile", profile, region });
  }

  setMsxExpansionAudio(msxAudio: boolean, moonsound: boolean): void {
    this.post({ type: "set-msx-expansion-audio", msxAudio, moonsound });
  }

  setPc88Profile(profile: Pc88MachineProfile, mode: Pc88BootMode, scanlines200: boolean): void {
    this.post({ type: "set-pc88-profile", profile, mode, scanlines200 });
  }

  selectPc88Disk(slotId: number, diskIndex: number): void {
    this.post({ type: "pc88-select-disk", slotId, diskIndex });
  }

  setPc98Profile(
    profile: Pc98MachineProfile,
    soundBoard: Pc98SoundBoard,
    scanlines24k: boolean,
  ): void {
    this.post({ type: "set-pc98-profile", profile, soundBoard, scanlines24k });
  }

  selectPc98Disk(slotId: number, diskIndex: number): void {
    this.post({ type: "pc98-select-disk", slotId, diskIndex });
  }

  importPc98CowOverlay(slotId: number, bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "pc98-import-cow-overlay", slotId, bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  resetPc98CowOverlay(slotId: number, imageName?: string): void {
    this.post({ type: "pc98-reset-cow-overlay", slotId, imageName });
  }

  setPc98TelemetryActive(active: boolean): void {
    this.post({ type: "set-pc98-telemetry-active", active });
  }

  setX68kProfile(profile: X68kMachineProfile, ramMb?: number): void {
    this.post({ type: "set-x68k-profile", profile, ramMb });
  }

  setX68kRamMb(ramMb: number): void {
    this.post({ type: "set-x68k-ram-mb", ramMb });
  }

  setX68kVideoOptions(options: X68kVideoOptions): void {
    this.post({ type: "set-x68k-video-options", options });
  }

  importX68kCowOverlay(
    bytes: Uint8Array,
  ): Promise<{ readonly ok: boolean; readonly stats: X68kCowOverlayStats; readonly error?: string }> {
    const reqId = this.nextReqId++;
    const copy = new Uint8Array(bytes);
    return new Promise((resolve) => {
      this.pendingCowImport.set(reqId, resolve);
      this.worker.postMessage(
        { type: "x68k-import-cow-overlay", reqId, bytes: copy } satisfies MainToWorkerMessage,
        [copy.buffer],
      );
    });
  }

  exportX68kCowOverlay(
    reason: string,
  ): Promise<{ readonly bytes: Uint8Array | null; readonly stats: X68kCowOverlayStats }> {
    const reqId = this.nextReqId++;
    return new Promise((resolve) => {
      this.pendingCowExport.set(reqId, resolve);
      this.post({ type: "x68k-export-cow-overlay", reqId, reason });
    });
  }

  resetX68kCowOverlay(): Promise<X68kCowOverlayStats> {
    const reqId = this.nextReqId++;
    return new Promise((resolve) => {
      this.pendingCowReset.set(reqId, resolve);
      this.post({ type: "x68k-reset-cow-overlay", reqId });
    });
  }

  setSnesRegion(region: SnesRegion): void {
    this.post({ type: "set-snes-region", region });
  }

  setSnesVideoOptions(options: SnesVideoOptions): void {
    this.post({ type: "set-snes-video-options", options });
  }

  setSnesMousePort(port: SnesMousePort): void {
    this.post({ type: "set-snes-mouse-port", port });
  }

  setNds3dScale(scale: Nds3dScale): void {
    this.post({ type: "set-nds-3d-scale", scale });
  }

  setPsp3dScale(scale: Psp3dScale): void {
    this.post({ type: "set-psp-3d-scale", scale });
  }

  setGbaVideoOptions(options: GbaVideoOptions): void {
    this.post({ type: "set-gba-video-options", options });
  }

  setGbProfile(profile: GbHardwareProfile): void {
    this.post({ type: "set-gb-profile", profile });
  }

  setGbDmgPalette(preset: GbDmgPalettePreset, customColors?: GbDmgPaletteColors): void {
    this.post({ type: "set-gb-dmg-palette", preset, customColors });
  }

  setGbColorCorrection(enabled: boolean): void {
    this.post({ type: "set-gb-color-correction", enabled });
  }

  setPsxRegion(region: PsxRegion): void {
    this.post({ type: "set-psx-region", region });
  }

  setPsxVideoOptions(options: PsxVideoOptions): void {
    this.post({ type: "set-psx-video-options", options });
  }

  setPsxControllerMode(mode: PsxControllerMode): void {
    this.post({ type: "set-psx-controller-mode", mode });
  }

  swapPsxDiscFile(file: File): void {
    this.post({ type: "psx-swap-disc", name: file.name, file });
  }

  swapPsxDiscBytes(name: string, bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "psx-swap-disc", name, bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  swapPsxPinnedDisc(name: string, pinnedKey: string): void {
    this.post({ type: "psx-swap-disc", name, pinnedKey });
  }

  setPceProfile(profile: PceHardwareProfile): void {
    this.post({ type: "set-pce-profile", profile });
  }

  setPceVideoOptions(options: PceVideoOptions): void {
    this.post({ type: "set-pce-video-options", options });
  }

  setPcePadConfig(config: PcePadConfig): void {
    this.post({ type: "set-pce-pad-mode", config });
  }

  setMdRegion(region: MdRegion): void {
    this.post({ type: "set-md-region", region });
  }

  setMdPadMode(mode: MdPadMode): void {
    this.post({ type: "set-md-pad-mode", mode });
  }

  setMdVideoOptions(options: MdVideoOptions): void {
    this.post({ type: "set-md-video-options", options });
  }

  setSmsProfile(profile: SmsProfile): void {
    this.post({ type: "set-sms-profile", profile });
  }

  setSmsVideoOptions(options: SmsVideoOptions): void {
    this.post({ type: "set-sms-video-options", options });
  }

  setN64Config(config: N64RuntimeConfig): void {
    this.post({ type: "set-n64-config", config });
  }

  setN64Region(region: N64Region): void {
    this.post({ type: "set-n64-region", region });
  }

  setN64RspMode(mode: N64RspMode): void {
    this.post({ type: "set-n64-rsp-mode", mode });
  }

  setN64RdpMode(mode: N64RdpMode): void {
    this.post({ type: "set-n64-rdp-mode", mode });
  }

  setN64ExpansionPak(enabled: boolean): void {
    this.post({ type: "set-n64-expansion-pak", enabled });
  }

  setN64VideoOptions(options: N64VideoOptions): void {
    this.post({ type: "set-n64-video-options", options });
  }

  setN64ControllerPak(port: number, pak: N64PakKind): void {
    this.post({ type: "set-n64-controller-pak", port, pak });
  }

  setDcConfig(config: DcRuntimeConfig): void {
    this.post({ type: "set-dc-config", config });
  }

  setDcRegion(region: DcRegion): void {
    this.post({ type: "set-dc-region", region });
  }

  setDcCable(cable: DcCableKind): void {
    this.post({ type: "set-dc-cable", cable });
  }

  setDcVideoOptions(options: DcVideoOptions): void {
    this.post({ type: "set-dc-video-options", options });
  }

  setDcMaplePort(port: number, slot: DcMapleSlotKind): void {
    this.post({ type: "set-dc-maple-port", port, slot });
  }

  swapDcDiscFile(file: File): void {
    this.post({ type: "dc-swap-disc", name: file.name, file });
  }

  swapDcDiscBytes(name: string, bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "dc-swap-disc", name, bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  swapDcDiscPinned(name: string, pinnedKey: string): void {
    this.post({ type: "dc-swap-disc", name, pinnedKey });
  }

  mountDcGdiBundle(
    gdiName: string,
    gdiText: string,
    tracks: ReadonlyArray<{ readonly name: string; readonly file: File }>,
    swap = false,
  ): void {
    this.post({
      type: "mount-dc-gdi",
      gdiName,
      gdiText,
      tracks: tracks.map((t) => ({ name: t.name, file: t.file })),
      swap,
    });
  }

  setSaturnConfig(config: SaturnRuntimeConfig): void {
    this.post({ type: "set-saturn-config", config });
  }

  setSaturnRegion(region: SaturnRegion): void {
    this.post({ type: "set-saturn-region", region });
  }

  setSaturnCartSlot(cartSlot: SaturnCartSlot): void {
    this.post({ type: "set-saturn-cart-slot", cartSlot });
  }

  setSaturnPadMode(padMode: SaturnPadMode): void {
    this.post({ type: "set-saturn-pad-mode", padMode });
  }

  setSaturnVideoOptions(options: SaturnVideoOptions): void {
    this.post({ type: "set-saturn-video-options", options });
  }

  setSaturnUseWasmJit(enabled: boolean): void {
    this.post({ type: "set-saturn-wasm-jit", enabled });
  }

  swapSaturnDiscFile(file: File): void {
    this.post({ type: "saturn-swap-disc", name: file.name, file });
  }

  swapSaturnDiscBytes(name: string, bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "saturn-swap-disc", name, bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  swapSaturnDiscPinned(name: string, pinnedKey: string): void {
    this.post({ type: "saturn-swap-disc", name, pinnedKey });
  }

  mountSaturnCueBundle(
    cueName: string,
    cueText: string,
    tracks: ReadonlyArray<{ readonly name: string; readonly file: File }>,
    swap = false,
  ): void {
    this.post({
      type: "mount-saturn-cue",
      cueName,
      cueText,
      tracks: tracks.map((t) => ({ name: t.name, file: t.file })),
      swap,
    });
  }

  setSega32xConfig(config: Sega32xRuntimeConfig): void {
    this.post({ type: "set-32x-config", config });
  }

  setSega32xRegion(region: Sega32xRegion): void {
    this.post({ type: "set-32x-region", region });
  }

  setSega32xPadMode(mode: Sega32xPadMode): void {
    this.post({ type: "set-32x-pad-mode", mode });
  }

  setSega32xVideoOptions(options: Sega32xVideoOptions): void {
    this.post({ type: "set-32x-video-options", options });
  }

  setSega32xUseWasmJit(enabled: boolean): void {
    this.post({ type: "set-32x-wasm-jit", enabled });
  }

  setNeoGeoConfig(config: NeoGeoRuntimeConfig): void {
    this.post({ type: "set-neogeo-config", config });
  }

  setNeoGeoMachineMode(machineMode: NeoGeoMachineMode): void {
    this.post({ type: "set-neogeo-machine-mode", machineMode });
  }

  setNeoGeoRegion(region: NeoGeoRegion): void {
    this.post({ type: "set-neogeo-region", region });
  }

  setNeoGeoVideoOptions(cropOverscan: boolean, spriteLimit: boolean): void {
    this.post({ type: "set-neogeo-video-options", cropOverscan, spriteLimit });
  }

  setNeoGeoBiosMode(biosMode: NeoGeoBiosMode): void {
    this.post({ type: "set-neogeo-bios-mode", biosMode });
  }

  setNeoGeoDipSwitches(dipSwitches: number): void {
    this.post({ type: "set-neogeo-dip-switches", dipSwitches });
  }

  setCpsConfig(config: CpsRuntimeConfig): void {
    this.post({ type: "set-cps-config", config });
  }

  setCpsBoard(board: CpsBoardProfile): void {
    this.post({ type: "set-cps-board", board });
  }

  setCpsRotation(rotation: CpsRotation, tateRotateControls?: boolean): void {
    this.post({ type: "set-cps-rotation", rotation, tateRotateControls });
  }

  setCpsPlayers(players: CpsPlayers): void {
    this.post({ type: "set-cps-players", players });
  }

  setCpsRegion(region: CpsRegion): void {
    this.post({ type: "set-cps-region", region });
  }

  setCpsQsoundEcho(enabled: boolean): void {
    this.post({ type: "set-cps-qsound-echo", enabled });
  }

  setCpsDips(dipA: number, dipB: number, dipC: number): void {
    this.post({ type: "set-cps-dips", dipA, dipB, dipC });
  }

  setWsConfig(config: WsRuntimeConfig): void {
    this.post({ type: "set-ws-config", config });
  }

  setWsModel(model: WsModel): void {
    this.post({ type: "set-ws-model", model });
  }

  setWsOrientation(orientation: WsOrientation, autoRotateControls?: boolean): void {
    this.post({ type: "set-ws-orientation", orientation, autoRotateControls });
  }

  setWsVideoOptions(lcdColorCorrection: boolean, lcdPersistence: boolean): void {
    this.post({ type: "set-ws-video-options", lcdColorCorrection, lcdPersistence });
  }

  setWsMonoPalette(monoPalette: WsMonoPalette): void {
    this.post({ type: "set-ws-mono-palette", monoPalette });
  }

  setNgpConfig(config: NgpRuntimeConfig): void {
    this.post({ type: "set-ngp-config", config });
  }

  setNgpModel(model: NgpModel): void {
    this.post({ type: "set-ngp-model", model });
  }

  setNgpLanguage(language: NgpLanguage): void {
    this.post({ type: "set-ngp-language", language });
  }

  setNgpVideoOptions(lcdColorCorrection: boolean, monoPalette: NgpMonoPalette): void {
    this.post({ type: "set-ngp-video-options", lcdColorCorrection, monoPalette });
  }

  setNgpBiosMode(biosMode: NgpBiosMode): void {
    this.post({ type: "set-ngp-bios-mode", biosMode });
  }

  setVbConfig(config: VbRuntimeConfig): void {
    this.post({ type: "set-vb-config", config });
  }

  setVbStereoMode(stereoMode: VbStereoMode): void {
    this.post({ type: "set-vb-stereo-mode", stereoMode });
  }

  setVbEyeSelect(eyeSelect: VbEyeSelect): void {
    this.post({ type: "set-vb-eye-select", eyeSelect });
  }

  setVbAnaglyphGhosting(anaglyphGhosting: number): void {
    this.post({ type: "set-vb-anaglyph-ghosting", anaglyphGhosting });
  }

  setVbParallaxScale(parallaxScale: number): void {
    this.post({ type: "set-vb-parallax-scale", parallaxScale });
  }

  setDosConfig(config: DosRuntimeConfig): void {
    this.post({ type: "set-dos-config", config });
  }

  setDosProfile(profile: DosMachineProfile, ramMb?: number): void {
    this.post({ type: "set-dos-profile", profile, ramMb });
  }

  setDosVideoOptions(cgaComposite: boolean): void {
    this.post({ type: "set-dos-video-options", cgaComposite });
  }

  setDosUseWasmJit(enabled: boolean): void {
    this.post({ type: "set-dos-wasm-jit", enabled });
  }

  importDosCowOverlay(slotId: number, bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "dos-import-cow-overlay", slotId, bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  resetDosCowOverlay(slotId: number, imageName?: string): void {
    this.post({ type: "dos-reset-cow-overlay", slotId, imageName });
  }

  setDosTelemetryActive(active: boolean): void {
    this.post({ type: "set-dos-telemetry-active", active });
  }

  swapDosDiscFile(file: File): void {
    this.post({ type: "dos-swap-disc", name: file.name, file });
  }

  swapDosDiscBytes(name: string, bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "dos-swap-disc", name, bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  swapDosDiscPinned(name: string, pinnedKey: string): void {
    this.post({ type: "dos-swap-disc", name, pinnedKey });
  }

  mountDosCueBundle(
    cueName: string,
    cueText: string,
    tracks: ReadonlyArray<{ readonly name: string; readonly file: File }>,
    swap = false,
  ): void {
    this.post({
      type: "mount-dos-cue",
      cueName,
      cueText,
      tracks: tracks.map((t) => ({ name: t.name, file: t.file })),
      swap,
    });
  }

  setFmTownsConfig(config: FmTownsRuntimeConfig): void {
    this.post({ type: "set-fmtowns-config", config });
  }

  setFmTownsProfile(profile: FmTownsMachineProfile, ramMb?: number): void {
    this.post({ type: "set-fmtowns-profile", profile, ramMb });
  }

  setFmTownsVideoOptions(scanlineMode: FmTownsScanlineMode): void {
    this.post({ type: "set-fmtowns-video-options", scanlineMode });
  }

  setFmTownsUseWasmJit(enabled: boolean): void {
    this.post({ type: "set-fmtowns-wasm-jit", enabled });
  }

  importFmTownsCowOverlay(slotId: number, bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "fmtowns-import-cow-overlay", slotId, bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  resetFmTownsCowOverlay(slotId: number, imageName?: string): void {
    this.post({ type: "fmtowns-reset-cow-overlay", slotId, imageName });
  }

  setFmTownsTelemetryActive(active: boolean): void {
    this.post({ type: "set-fmtowns-telemetry-active", active });
  }

  swapFmTownsDiscFile(file: File): void {
    this.post({ type: "fmtowns-swap-disc", name: file.name, file });
  }

  swapFmTownsDiscBytes(name: string, bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "fmtowns-swap-disc", name, bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  swapFmTownsDiscPinned(name: string, pinnedKey: string): void {
    this.post({ type: "fmtowns-swap-disc", name, pinnedKey });
  }

  mountFmTownsCueBundle(
    cueName: string,
    cueText: string,
    tracks: ReadonlyArray<{ readonly name: string; readonly file: File }>,
    swap = false,
  ): void {
    this.post({
      type: "mount-fmtowns-cue",
      cueName,
      cueText,
      tracks: tracks.map((t) => ({ name: t.name, file: t.file })),
      swap,
    });
  }

  setMcdConfig(config: McdRuntimeConfig): void {
    this.post({ type: "set-mcd-config", config });
  }

  setMcdRegion(region: McdRegion): void {
    this.post({ type: "set-mcd-region", region });
  }

  setMcdPadMode(mode: McdPadMode): void {
    this.post({ type: "set-mcd-pad-mode", mode });
  }

  setMcdVideoOptions(options: McdVideoOptions): void {
    this.post({ type: "set-mcd-video-options", options });
  }

  setMcdBramCartEnabled(enabled: boolean): void {
    this.post({ type: "set-mcd-bram-cart-enabled", enabled });
  }

  swapMcdDiscFile(file: File): void {
    this.post({ type: "mcd-swap-disc", name: file.name, file });
  }

  swapMcdDiscBytes(name: string, bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "mcd-swap-disc", name, bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  swapMcdDiscPinned(name: string, pinnedKey: string): void {
    this.post({ type: "mcd-swap-disc", name, pinnedKey });
  }

  mountMcdCueBundle(
    cueName: string,
    cueText: string,
    tracks: ReadonlyArray<{ readonly name: string; readonly file: File }>,
    swap = false,
  ): void {
    this.post({
      type: "mount-mcd-cue",
      cueName,
      cueText,
      tracks: tracks.map((t) => ({ name: t.name, file: t.file })),
      swap,
    });
  }

  setC64Config(config: C64RuntimeConfig): void {
    this.post({ type: "set-c64-config", config });
  }

  setC64Region(region: C64Region): void {
    this.post({ type: "set-c64-region", region });
  }

  setC64Sid(sidModel: C64SidModel, digiBoost: boolean): void {
    this.post({ type: "set-c64-sid", sidModel, digiBoost });
  }

  setC64VideoOptions(showBorders: boolean): void {
    this.post({ type: "set-c64-video-options", showBorders });
  }

  setC64JoySwap(joySwap: boolean): void {
    this.post({ type: "set-c64-joy-swap", joySwap });
  }

  setC64Mouse1351(enabled: boolean): void {
    this.post({ type: "set-c64-mouse-1351", enabled });
  }

  setC64TrueDrive1541(enabled: boolean): void {
    this.post({ type: "set-c64-true-drive-1541", enabled });
  }

  setAmigaConfig(config: AmigaRuntimeConfig): void {
    this.post({ type: "set-amiga-config", config });
  }

  setAmigaModel(
    model: AmigaModel,
    chipRamKb?: AmigaChipRamKb,
    slowRamKb?: AmigaSlowRamKb,
    fastRamMb?: AmigaFastRamMb,
  ): void {
    this.post({ type: "set-amiga-model", model, chipRamKb, slowRamKb, fastRamMb });
  }

  setAmigaRegion(region: AmigaRegion): void {
    this.post({ type: "set-amiga-region", region });
  }

  setAmigaVideoOptions(deinterlace: AmigaDeinterlaceMode): void {
    this.post({ type: "set-amiga-video-options", deinterlace });
  }

  setAmigaAudioOptions(audioFilter: AmigaAudioFilterMode, stereoSeparation: number): void {
    this.post({ type: "set-amiga-audio-options", audioFilter, stereoSeparation });
  }

  setAmigaFloppyTurbo(enabled: boolean): void {
    this.post({ type: "set-amiga-floppy-turbo", enabled });
  }

  setAmigaCd32Pad(enabled: boolean): void {
    this.post({ type: "set-amiga-cd32-pad", enabled });
  }

  setAmigaTelemetryActive(active: boolean): void {
    this.post({ type: "set-amiga-telemetry-active", active });
  }

  importAmigaCowOverlay(slotId: number, bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "amiga-import-cow-overlay", slotId, bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  resetAmigaCowOverlay(slotId: number, imageName?: string): void {
    this.post({ type: "amiga-reset-cow-overlay", slotId, imageName });
  }

  setColecoConfig(config: ColecoRuntimeConfig): void {
    this.post({ type: "set-coleco-config", config });
  }

  setColecoRegion(region: ColecoRegion): void {
    this.post({ type: "set-coleco-region", region });
  }

  setColecoSgm(enabled: boolean): void {
    this.post({ type: "set-coleco-sgm", enabled });
  }

  setColecoVideoOptions(spriteLimit: boolean, overscanBorder: boolean): void {
    this.post({ type: "set-coleco-video-options", spriteLimit, overscanBorder });
  }

  setColecoBiosMode(biosMode: ColecoBiosMode): void {
    this.post({ type: "set-coleco-bios-mode", biosMode });
  }

  setColecoController(controller: ColecoControllerMode): void {
    this.post({ type: "set-coleco-controller", controller });
  }

  setAtariConfig(config: AtariRuntimeConfig): void {
    this.post({ type: "set-atari-config", config });
  }

  setAtariModel(model: AtariModel): void {
    this.post({ type: "set-atari-model", model });
  }

  setAtariRegion(region: AtariRegion): void {
    this.post({ type: "set-atari-region", region });
  }

  setAtariVideoOptions(phosphorBlend: boolean, artifactColors: boolean): void {
    this.post({ type: "set-atari-video-options", phosphorBlend, artifactColors });
  }

  setAtariController(controller: AtariControllerMode): void {
    this.post({ type: "set-atari-controller", controller });
  }

  setAtariPokey(pokey: AtariPokeyMode): void {
    this.post({ type: "set-atari-pokey", pokey });
  }

  setAtariHscEnabled(enabled: boolean): void {
    this.post({ type: "set-atari-hsc-enabled", enabled });
  }

  setLynxConfig(config: LynxRuntimeConfig): void {
    this.post({ type: "set-lynx-config", config });
  }

  setLynxModel(model: LynxModel): void {
    this.post({ type: "set-lynx-model", model });
  }

  setLynxOrientation(orientation: LynxOrientation, autoRotateControls?: boolean): void {
    this.post({ type: "set-lynx-orientation", orientation, autoRotateControls });
  }

  setLynxVideoOptions(lcdColorCorrection: boolean, lcdGrid: boolean): void {
    this.post({ type: "set-lynx-video-options", lcdColorCorrection, lcdGrid });
  }

  setLynxBiosMode(biosMode: LynxBiosMode): void {
    this.post({ type: "set-lynx-bios-mode", biosMode });
  }

  respondPspUtilityDialog(response: PspUtilityDialogResponse): void {
    this.post({ type: "psp-utility-response", response });
  }

  submitPspMpegAccessUnit(nalBytes: Uint8Array, timestampUs: number, isKeyFrame: boolean): void {
    const copy = new Uint8Array(nalBytes);
    this.worker.postMessage(
      {
        type: "psp-mpeg-submit",
        nalBytes: copy,
        timestampUs,
        isKeyFrame,
      } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  resetPspMpeg(): void {
    this.post({ type: "psp-mpeg-reset" });
  }

  cassetteControl(action: "rewind" | "fast-forward" | "seek", blockIndex?: number): void {
    this.post({ type: "cassette-control", action, blockIndex });
  }

  flushMediaSlot(slotId: number, reason: string): Promise<Uint8Array | null> {
    const reqId = this.nextReqId++;
    return new Promise((resolve) => {
      this.pendingMediaSlot.set(reqId, resolve);
      this.post({ type: "flush-media-slot", reqId, slotId, reason });
    });
  }

  reset(kind: ResetKind): void {
    this.post({ type: "reset", kind });
  }

  step(
    steps: number,
    skipVideoSteps: number,
    muteAudio: boolean,
    inputPacked: Uint8Array,
  ): boolean {
    if (this.busy) return false;
    this.busy = true;

    if (this.transportMode === "sab" && this.sabInput) {
      this.sabInput.write(inputPacked);
      this.post({
        type: "step",
        steps,
        skipVideoSteps,
        muteAudio,
      });
    } else {
      const copy = new Uint8Array(inputPacked);
      this.worker.postMessage(
        {
          type: "step",
          steps,
          skipVideoSteps,
          muteAudio,
          inputBytes: copy,
        } satisfies MainToWorkerMessage,
        [copy.buffer],
      );
    }
    return true;
  }

  rewindStep(steps: number): boolean {
    if (this.busy) return false;
    this.busy = true;
    this.post({ type: "rewind-step", steps });
    return true;
  }

  resize(width: number, height: number): void {
    if (this.usingOffscreen) {
      this.post({ type: "resize", width, height });
    } else {
      this.mainRenderer?.resize(width, height);
    }
  }

  setCalibration(calibration: CalibrationConfig): void {
    this.lastCalibration = { ...calibration };
    if (this.mainRenderer) {
      applyMainThreadCalibration(
        this.mainRenderer,
        this.activeSystemSlug,
        calibration,
        this.handlesNativeGbColorCorrection,
        this.handlesNativeSmsColorCorrection,
      );
    }
    this.post({ type: "set-calibration", calibration });
  }

  async setBuiltInShader(
    shaderId: BuiltInShaderId,
    params?: [number, number, number, number],
  ): Promise<void> {
    if (this.mainRenderer) {
      const res = await this.mainRenderer.setBuiltInShader(shaderId, params);
      this.callbacks.onShaderResult(res);
      return;
    }
    this.post({ type: "set-builtin-shader", shaderId, params });
  }

  async setCustomShader(preset: CustomShaderPreset): Promise<void> {
    if (this.mainRenderer) {
      const res = await this.mainRenderer.setCustomShader(preset);
      this.callbacks.onShaderResult(res);
      return;
    }
    this.post({ type: "set-custom-shader", preset });
  }

  setPalette(rgb192: Uint8Array | null): void {
    if (rgb192) {
      const copy = new Uint8Array(rgb192);
      this.worker.postMessage(
        { type: "set-palette", rgb192: copy } satisfies MainToWorkerMessage,
        [copy.buffer],
      );
    } else {
      this.post({ type: "set-palette", rgb192: null });
    }
  }

  setSampleRate(sampleRate: number): void {
    this.post({ type: "set-sample-rate", sampleRate });
  }

  setRewindConfig(enabled: boolean, maxMiB: number, stride?: number): void {
    this.post({ type: "set-rewind-config", enabled, maxMiB, stride });
  }

  syncCheats(cheats: CheatEntry[]): void {
    this.post({ type: "sync-cheats", cheats });
  }

  saveState(): Promise<Uint8Array> {
    const reqId = this.nextReqId++;
    return new Promise((resolve, reject) => {
      this.pendingSave.set(reqId, { resolve, reject });
      this.post({ type: "save-state", reqId });
    });
  }

  loadState(bytes: Uint8Array): Promise<void> {
    const reqId = this.nextReqId++;
    const copy = new Uint8Array(bytes);
    return new Promise((resolve, reject) => {
      this.pendingLoad.set(reqId, { resolve, reject });
      this.worker.postMessage(
        { type: "load-state", reqId, bytes: copy } satisfies MainToWorkerMessage,
        [copy.buffer],
      );
    });
  }

  ramSearch(
    op: RamSearchOp,
    targetValue: number,
    reset = false,
    regionId?: number,
  ): Promise<{ hits: RamSearchHit[]; candidateCount: number }> {
    const reqId = this.nextReqId++;
    return new Promise((resolve) => {
      this.pendingSearch.set(reqId, resolve);
      this.post({
        type: "ram-search",
        reqId,
        op,
        targetValue,
        reset,
        ...(regionId !== undefined ? { regionId } : {}),
      });
    });
  }

  ramWrite(addr: number, value: number): void {
    this.post({ type: "ram-write", addr, value });
  }

  startMovieRecord(includeInitialState = true): void {
    this.post({ type: "movie-record-start", includeInitialState });
  }

  stopMovieRecord(): Promise<{ bytes: Uint8Array; frameCount: number }> {
    const reqId = this.nextReqId++;
    return new Promise((resolve, reject) => {
      this.pendingMovieStop.set(reqId, { resolve, reject });
      this.post({ type: "movie-record-stop", reqId });
    });
  }

  startMoviePlay(bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "movie-play-start", bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  stopMoviePlay(): void {
    this.post({ type: "movie-play-stop" });
  }

  loadBattery(bytes: Uint8Array): void {
    const copy = new Uint8Array(bytes);
    this.worker.postMessage(
      { type: "load-battery", bytes: copy } satisfies MainToWorkerMessage,
      [copy.buffer],
    );
  }

  flushBattery(reason: string): Promise<Uint8Array | null> {
    const reqId = this.nextReqId++;
    return new Promise((resolve) => {
      this.pendingBattery.set(reqId, resolve);
      this.post({ type: "flush-battery", reqId, reason });
    });
  }

  dispose(): void {
    this.worker.terminate();
    this.mainRenderer?.dispose();
    this.mainRenderer = null;
  }

  private post(msg: MainToWorkerMessage): void {
    this.worker.postMessage(msg);
  }

  getLastRewindStats(): RewindStats | null {
    return this.lastRewindStats;
  }

  private syncRewindStats(stats: RewindStats | undefined): void {
    if (!stats) return;
    this.lastRewindStats = stats;
    this.callbacks.onRewindStatsUpdated?.(stats);
  }

  private handleWorkerMessage(msg: WorkerToMainMessage): void {
    switch (msg.type) {
      case "ready": {
        this.busy = false;
        this.syncRewindStats(msg.rewindStats);
        this.activeSystemSlug = msg.descriptor.slug;
        this.handlesNativeGbColorCorrection = Boolean(msg.handlesNativeGbColorCorrection);
        this.handlesNativeSmsColorCorrection = Boolean(msg.handlesNativeSmsColorCorrection);
        if (this.mainRenderer && this.lastCalibration) {
          applyMainThreadCalibration(
            this.mainRenderer,
            this.activeSystemSlug,
            this.lastCalibration,
            this.handlesNativeGbColorCorrection,
            this.handlesNativeSmsColorCorrection,
          );
        }
        const backend: RendererBackendKind =
          msg.rendererBackend === "main-thread"
            ? (this.mainRenderer?.kind ?? "webgl2")
            : msg.rendererBackend;
        this.callbacks.onReady({
          descriptor: msg.descriptor,
          isMock: msg.isMock,
          notice: msg.notice,
          transportMode: msg.transportMode,
          rendererBackend: backend,
          activeShaderName: this.mainRenderer?.activeShaderName ?? msg.activeShaderName,
          rewindStats: msg.rewindStats,
          movieStats: msg.movieStats,
          msxProfile: msg.msxProfile,
          msxExpansionAudio: msg.msxExpansionAudio,
          snesConfig: msg.snesConfig,
          ndsConfig: msg.ndsConfig,
          pspConfig: msg.pspConfig,
          gbaConfig: msg.gbaConfig,
          gbConfig: msg.gbConfig,
          psxConfig: msg.psxConfig,
          pceConfig: msg.pceConfig,
          pc88Config: msg.pc88Config,
          pc98Config: msg.pc98Config,
          pc98CowStats: msg.pc98CowStats,
          pc98JitStats: msg.pc98JitStats,
          mdConfig: msg.mdConfig,
          smsConfig: msg.smsConfig,
          x68kConfig: msg.x68kConfig,
          x68kCowStats: msg.x68kCowStats,
          n64Config: msg.n64Config,
          dcConfig: msg.dcConfig,
          saturnConfig: msg.saturnConfig,
          sega32xConfig: msg.sega32xConfig,
          neogeoConfig: msg.neogeoConfig,
          cpsConfig: msg.cpsConfig,
          wsConfig: msg.wsConfig,
          ngpConfig: msg.ngpConfig,
          vbConfig: msg.vbConfig,
          dosConfig: msg.dosConfig,
          dosCowStats: msg.dosCowStats,
          dosJitStats: msg.dosJitStats,
          fmtownsConfig: msg.fmtownsConfig,
          fmtownsCowStats: msg.fmtownsCowStats,
          fmtownsJitStats: msg.fmtownsJitStats,
          mcdConfig: msg.mcdConfig,
          c64Config: msg.c64Config,
          amigaConfig: msg.amigaConfig,
          amigaCowStats: msg.amigaCowStats,
          colecoConfig: msg.colecoConfig,
          atariConfig: msg.atariConfig,
          atariActiveModel: msg.atariActiveModel,
          lynxConfig: msg.lynxConfig,
          lynxEffectiveOrientation: msg.lynxEffectiveOrientation,
          handlesNativeGbColorCorrection: this.handlesNativeGbColorCorrection,
          handlesNativeSmsColorCorrection: this.handlesNativeSmsColorCorrection,
          cassetteStatus: msg.cassetteStatus,
          opl4WavebankLoaded: msg.opl4WavebankLoaded,
        });
        break;
      }

      case "frame-done": {
        this.busy = false;
        let gpuMs = msg.gpuMs;
        let backend: RendererBackendKind =
          msg.rendererBackend === "main-thread"
            ? (this.mainRenderer?.kind ?? "webgl2")
            : msg.rendererBackend;

        if (this.mainRenderer && msg.framePixels && msg.frameWidth && msg.frameHeight) {
          const presented = presentMainThreadFrame(this.mainRenderer, {
            frameIndex: msg.stats.frameIndex,
            framePixels: msg.framePixels,
            frameWidth: msg.frameWidth,
            frameHeight: msg.frameHeight,
            frameInterlacedField: msg.frameInterlacedField,
            frame1Pixels: msg.frame1Pixels,
            frame1Width: msg.frame1Width,
            frame1Height: msg.frame1Height,
            frame1TouchCapable: msg.frame1TouchCapable,
            gpuCmdBytes: msg.gpuCmdBytes,
            nds3dScale: msg.nds3dScale,
            psp3dScale: msg.psp3dScale,
            psx3dScale: msg.psx3dScale,
            n643dScale: msg.n643dScale,
            dc3dScale: msg.dc3dScale,
            saturn3dScale: msg.saturn3dScale,
          });
          gpuMs = presented.gpuMs;
          backend = presented.backend;
        }

        if (msg.pspUtilityDialog) {
          this.callbacks.onPspUtilityDialog?.(msg.pspUtilityDialog);
        }

        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onFrame({
          stats: msg.stats,
          rumble: msg.rumble ?? msg.stats.rumble ?? createZeroRumbleState(),
          gpuMs,
          rendererBackend: backend,
          audioFillPct: msg.audioFillPct,
          drcRatio: msg.drcRatio,
          rewindStats: msg.rewindStats,
          movieStats: msg.movieStats,
          batteryDirty: msg.batteryDirty,
          dirtyMediaSlots: msg.dirtyMediaSlots,
          x68kCowStats: msg.x68kCowStats,
          cassetteStatus: msg.cassetteStatus,
          mediaBacking: msg.mediaBacking,
          videoWidth: msg.videoWidth ?? msg.frameWidth,
          videoHeight: msg.videoHeight ?? msg.frameHeight,
          interlacedField: msg.frameInterlacedField,
          frame1Pixels: msg.frame1Pixels,
          frame1Width: msg.frame1Width,
          frame1Height: msg.frame1Height,
          frame1TouchCapable: msg.frame1TouchCapable,
          pc98CowStats: msg.pc98CowStats,
          pc98JitStats: msg.pc98JitStats,
          dosCowStats: msg.dosCowStats,
          dosJitStats: msg.dosJitStats,
          fmtownsCowStats: msg.fmtownsCowStats,
          fmtownsJitStats: msg.fmtownsJitStats,
          amigaCowStats: msg.amigaCowStats,
        });
        break;
      }

      case "step-skipped": {
        this.busy = false;
        this.syncRewindStats(msg.rewindStats);
        break;
      }

      case "shader-result": {
        this.callbacks.onShaderResult(msg.result);
        break;
      }

      case "save-state-result": {
        const entry = this.pendingSave.get(msg.reqId);
        if (entry) {
          this.pendingSave.delete(msg.reqId);
          if (msg.bytes) entry.resolve(msg.bytes);
          else entry.reject(new Error(msg.error ?? "SaveState failed"));
        }
        break;
      }

      case "load-state-result": {
        const entry = this.pendingLoad.get(msg.reqId);
        if (entry) {
          this.pendingLoad.delete(msg.reqId);
          if (msg.ok) entry.resolve();
          else entry.reject(new Error(msg.error ?? "LoadState failed"));
        }
        break;
      }

      case "ram-search-result": {
        const resolve = this.pendingSearch.get(msg.reqId);
        if (resolve) {
          this.pendingSearch.delete(msg.reqId);
          resolve({ hits: msg.hits, candidateCount: msg.candidateCount });
        }
        break;
      }

      case "movie-stop-result": {
        const entry = this.pendingMovieStop.get(msg.reqId);
        if (entry) {
          this.pendingMovieStop.delete(msg.reqId);
          if (msg.bytes) entry.resolve({ bytes: msg.bytes, frameCount: msg.frameCount });
          else entry.reject(new Error(msg.error ?? "Movie stop failed"));
        }
        break;
      }

      case "battery-data": {
        const resolve = this.pendingBattery.get(msg.reqId);
        if (resolve) {
          this.pendingBattery.delete(msg.reqId);
          resolve(msg.bytes);
        }
        break;
      }

      case "media-slot-data": {
        const resolve = this.pendingMediaSlot.get(msg.reqId);
        if (resolve) {
          this.pendingMediaSlot.delete(msg.reqId);
          resolve(msg.bytes);
        }
        break;
      }

      case "cassette-status": {
        this.callbacks.onCassetteStatus?.(msg.status);
        break;
      }

      case "msx-profile-updated": {
        this.callbacks.onMsxProfileUpdated?.({
          profile: msg.profile,
          region: msg.region,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
        });
        break;
      }

      case "msx-expansion-audio-updated": {
        this.callbacks.onMsxExpansionAudioUpdated?.({
          msxAudio: msg.msxAudio,
          moonsound: msg.moonsound,
        });
        break;
      }

      case "pc88-profile-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onPc88ProfileUpdated?.({
          profile: msg.profile,
          mode: msg.mode,
          scanlines200: msg.scanlines200,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "pc88-disk-info": {
        this.callbacks.onPc88DiskInfo?.(msg.info);
        break;
      }

      case "pc98-profile-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onPc98ProfileUpdated?.({
          profile: msg.profile,
          soundBoard: msg.soundBoard,
          scanlines24k: msg.scanlines24k,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "pc98-disk-info": {
        this.callbacks.onPc98DiskInfo?.(msg.info);
        break;
      }

      case "pc98-cow-stats": {
        this.callbacks.onPc98CowStats?.(msg.stats);
        break;
      }

      case "pc98-jit-stats": {
        this.callbacks.onPc98JitStats?.(msg.stats);
        break;
      }

      case "x68k-profile-updated": {
        this.callbacks.onX68kProfileUpdated?.({
          profile: msg.profile,
          ramMb: msg.ramMb,
          displayName: msg.displayName,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "x68k-video-options-updated": {
        this.callbacks.onX68kVideoOptionsUpdated?.(msg.options);
        break;
      }

      case "x68k-cow-overlay-data": {
        const resolve = this.pendingCowExport.get(msg.reqId);
        if (resolve) {
          this.pendingCowExport.delete(msg.reqId);
          resolve({ bytes: msg.bytes, stats: msg.stats });
        }
        break;
      }

      case "x68k-cow-overlay-imported": {
        const resolve = this.pendingCowImport.get(msg.reqId);
        if (resolve) {
          this.pendingCowImport.delete(msg.reqId);
          resolve({ ok: msg.ok, stats: msg.stats, error: msg.error });
        }
        break;
      }

      case "x68k-cow-overlay-reset": {
        const resolve = this.pendingCowReset.get(msg.reqId);
        if (resolve) {
          this.pendingCowReset.delete(msg.reqId);
          resolve(msg.stats);
        }
        break;
      }

      case "snes-region-updated": {
        this.callbacks.onSnesRegionUpdated?.({
          region: msg.region,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
        });
        break;
      }

      case "snes-video-options-updated": {
        this.callbacks.onSnesVideoOptionsUpdated?.(msg.options);
        break;
      }

      case "snes-mouse-port-updated": {
        this.callbacks.onSnesMousePortUpdated?.(msg.port);
        break;
      }

      case "nds-3d-scale-updated": {
        this.callbacks.onNds3dScaleUpdated?.(msg.scale);
        break;
      }

      case "psp-3d-scale-updated": {
        this.callbacks.onPsp3dScaleUpdated?.(msg.scale);
        break;
      }

      case "gba-video-options-updated": {
        this.callbacks.onGbaVideoOptionsUpdated?.(msg.options);
        break;
      }

      case "gb-profile-updated": {
        this.callbacks.onGbProfileUpdated?.(msg.profile);
        break;
      }

      case "gb-dmg-palette-updated": {
        this.callbacks.onGbDmgPaletteUpdated?.({
          preset: msg.preset,
          colors: msg.colors,
        });
        break;
      }

      case "gb-color-correction-updated": {
        this.callbacks.onGbColorCorrectionUpdated?.(msg.enabled);
        break;
      }

      case "psx-region-updated": {
        this.callbacks.onPsxRegionUpdated?.({
          region: msg.region,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
        });
        break;
      }

      case "psx-video-options-updated": {
        this.callbacks.onPsxVideoOptionsUpdated?.(msg.options);
        break;
      }

      case "psx-controller-mode-updated": {
        this.callbacks.onPsxControllerModeUpdated?.(msg.mode);
        break;
      }

      case "psx-disc-swapped": {
        this.callbacks.onPsxDiscSwapped?.({
          name: msg.name,
          backing: msg.backing,
          byteLength: msg.byteLength,
        });
        break;
      }

      case "pce-profile-updated": {
        this.callbacks.onPceProfileUpdated?.({
          profile: msg.profile,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "pce-video-options-updated": {
        this.callbacks.onPceVideoOptionsUpdated?.(msg.options);
        break;
      }

      case "pce-pad-mode-updated": {
        this.callbacks.onPcePadModeUpdated?.(msg.config);
        break;
      }

      case "md-region-updated": {
        this.callbacks.onMdRegionUpdated?.({
          region: msg.region,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
        });
        break;
      }

      case "md-pad-mode-updated": {
        this.callbacks.onMdPadModeUpdated?.(msg.mode);
        break;
      }

      case "md-video-options-updated": {
        this.callbacks.onMdVideoOptionsUpdated?.(msg.options);
        break;
      }

      case "sms-profile-updated": {
        this.callbacks.onSmsProfileUpdated?.({
          profile: msg.profile,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
        });
        break;
      }

      case "sms-video-options-updated": {
        this.callbacks.onSmsVideoOptionsUpdated?.(msg.options);
        break;
      }

      case "n64-config-updated": {
        this.callbacks.onN64ConfigUpdated?.({
          config: msg.config,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "n64-region-updated": {
        this.callbacks.onN64RegionUpdated?.({
          region: msg.region,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
        });
        break;
      }

      case "n64-video-options-updated": {
        this.callbacks.onN64VideoOptionsUpdated?.(msg.options);
        break;
      }

      case "n64-controller-pak-updated": {
        this.callbacks.onN64ControllerPakUpdated?.({
          port: msg.port,
          pak: msg.pak,
          controllerPaks: msg.controllerPaks,
        });
        break;
      }

      case "dc-config-updated": {
        this.callbacks.onDcConfigUpdated?.({
          config: msg.config,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "dc-region-updated": {
        this.callbacks.onDcRegionUpdated?.({
          region: msg.region,
          cable: msg.cable,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
        });
        break;
      }

      case "dc-video-options-updated": {
        this.callbacks.onDcVideoOptionsUpdated?.(msg.options);
        break;
      }

      case "dc-maple-port-updated": {
        this.callbacks.onDcMaplePortUpdated?.({
          port: msg.port,
          slot: msg.slot,
          maplePorts: msg.maplePorts,
        });
        break;
      }

      case "dc-disc-swapped": {
        this.callbacks.onDcDiscSwapped?.({
          name: msg.name,
          backing: msg.backing,
          byteLength: msg.byteLength,
        });
        break;
      }

      case "saturn-config-updated": {
        this.callbacks.onSaturnConfigUpdated?.({
          config: msg.config,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "saturn-region-updated": {
        this.callbacks.onSaturnRegionUpdated?.({
          region: msg.region,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
        });
        break;
      }

      case "saturn-cart-slot-updated": {
        this.callbacks.onSaturnCartSlotUpdated?.({
          cartSlot: msg.cartSlot,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "saturn-pad-mode-updated": {
        this.callbacks.onSaturnPadModeUpdated?.(msg.padMode);
        break;
      }

      case "saturn-video-options-updated": {
        this.callbacks.onSaturnVideoOptionsUpdated?.(msg.options);
        break;
      }

      case "saturn-wasm-jit-updated": {
        this.callbacks.onSaturnWasmJitUpdated?.(msg.enabled);
        break;
      }

      case "saturn-disc-swapped": {
        this.callbacks.onSaturnDiscSwapped?.({
          name: msg.name,
          backing: msg.backing,
          byteLength: msg.byteLength,
        });
        break;
      }

      case "32x-config-updated": {
        this.callbacks.onSega32xConfigUpdated?.({
          config: msg.config,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "32x-region-updated": {
        this.callbacks.onSega32xRegionUpdated?.({
          region: msg.region,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
        });
        break;
      }

      case "32x-pad-mode-updated": {
        this.callbacks.onSega32xPadModeUpdated?.(msg.mode);
        break;
      }

      case "32x-video-options-updated": {
        this.callbacks.onSega32xVideoOptionsUpdated?.(msg.options);
        break;
      }

      case "32x-wasm-jit-updated": {
        this.callbacks.onSega32xWasmJitUpdated?.(msg.enabled);
        break;
      }

      case "neogeo-config-updated": {
        this.callbacks.onNeoGeoConfigUpdated?.({
          config: msg.config,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "neogeo-machine-mode-updated": {
        this.callbacks.onNeoGeoMachineModeUpdated?.({
          machineMode: msg.machineMode,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
        });
        break;
      }

      case "neogeo-region-updated": {
        this.callbacks.onNeoGeoRegionUpdated?.(msg.region);
        break;
      }

      case "neogeo-video-options-updated": {
        this.callbacks.onNeoGeoVideoOptionsUpdated?.({
          cropOverscan: msg.cropOverscan,
          spriteLimit: msg.spriteLimit,
        });
        break;
      }

      case "neogeo-bios-mode-updated": {
        this.callbacks.onNeoGeoBiosModeUpdated?.(msg.biosMode);
        break;
      }

      case "neogeo-dip-switches-updated": {
        this.callbacks.onNeoGeoDipSwitchesUpdated?.(msg.dipSwitches);
        break;
      }

      case "cps-config-updated": {
        this.callbacks.onCpsConfigUpdated?.({
          config: msg.config,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "cps-board-updated": {
        this.callbacks.onCpsBoardUpdated?.(msg.board);
        break;
      }

      case "cps-rotation-updated": {
        this.callbacks.onCpsRotationUpdated?.({
          rotation: msg.rotation,
          tateRotateControls: msg.tateRotateControls,
        });
        break;
      }

      case "cps-players-updated": {
        this.callbacks.onCpsPlayersUpdated?.(msg.players);
        break;
      }

      case "cps-region-updated": {
        this.callbacks.onCpsRegionUpdated?.(msg.region);
        break;
      }

      case "cps-qsound-echo-updated": {
        this.callbacks.onCpsQsoundEchoUpdated?.(msg.enabled);
        break;
      }

      case "cps-dips-updated": {
        this.callbacks.onCpsDipsUpdated?.({
          dipA: msg.dipA,
          dipB: msg.dipB,
          dipC: msg.dipC,
        });
        break;
      }

      case "ws-config-updated": {
        this.callbacks.onWsConfigUpdated?.({
          config: msg.config,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "ws-model-updated": {
        this.callbacks.onWsModelUpdated?.(msg.model);
        break;
      }

      case "ws-orientation-updated": {
        this.callbacks.onWsOrientationUpdated?.({
          orientation: msg.orientation,
          autoRotateControls: msg.autoRotateControls,
        });
        break;
      }

      case "ws-video-options-updated": {
        this.callbacks.onWsVideoOptionsUpdated?.({
          lcdColorCorrection: msg.lcdColorCorrection,
          lcdPersistence: msg.lcdPersistence,
        });
        break;
      }

      case "ws-mono-palette-updated": {
        this.callbacks.onWsMonoPaletteUpdated?.(msg.monoPalette);
        break;
      }

      case "ngp-config-updated": {
        this.callbacks.onNgpConfigUpdated?.({
          config: msg.config,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "ngp-model-updated": {
        this.callbacks.onNgpModelUpdated?.(msg.model);
        break;
      }

      case "ngp-language-updated": {
        this.callbacks.onNgpLanguageUpdated?.(msg.language);
        break;
      }

      case "ngp-video-options-updated": {
        this.callbacks.onNgpVideoOptionsUpdated?.({
          lcdColorCorrection: msg.lcdColorCorrection,
          monoPalette: msg.monoPalette,
        });
        break;
      }

      case "ngp-bios-mode-updated": {
        this.callbacks.onNgpBiosModeUpdated?.(msg.biosMode);
        break;
      }

      case "vb-config-updated": {
        this.callbacks.onVbConfigUpdated?.({
          config: msg.config,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
        });
        break;
      }

      case "vb-stereo-mode-updated": {
        this.callbacks.onVbStereoModeUpdated?.(msg.stereoMode);
        break;
      }

      case "vb-eye-select-updated": {
        this.callbacks.onVbEyeSelectUpdated?.(msg.eyeSelect);
        break;
      }

      case "vb-anaglyph-ghosting-updated": {
        this.callbacks.onVbAnaglyphGhostingUpdated?.(msg.anaglyphGhosting);
        break;
      }

      case "vb-parallax-scale-updated": {
        this.callbacks.onVbParallaxScaleUpdated?.(msg.parallaxScale);
        break;
      }

      case "dos-config-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onDosConfigUpdated?.({
          config: msg.config,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "dos-video-options-updated": {
        this.callbacks.onDosVideoOptionsUpdated?.(msg.cgaComposite);
        break;
      }

      case "dos-wasm-jit-updated": {
        this.callbacks.onDosWasmJitUpdated?.(msg.enabled);
        break;
      }

      case "dos-cow-stats": {
        this.callbacks.onDosCowStats?.(msg.stats);
        break;
      }

      case "dos-jit-stats": {
        this.callbacks.onDosJitStats?.(msg.stats);
        break;
      }

      case "dos-disc-swapped": {
        this.callbacks.onDosDiscSwapped?.({
          name: msg.name,
          backing: msg.backing,
          byteLength: msg.byteLength,
        });
        break;
      }

      case "fmtowns-config-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onFmTownsConfigUpdated?.({
          config: msg.config,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "fmtowns-video-options-updated": {
        this.callbacks.onFmTownsVideoOptionsUpdated?.(msg.scanlineMode);
        break;
      }

      case "fmtowns-wasm-jit-updated": {
        this.callbacks.onFmTownsWasmJitUpdated?.(msg.enabled);
        break;
      }

      case "fmtowns-cow-stats": {
        this.callbacks.onFmTownsCowStats?.(msg.stats);
        break;
      }

      case "fmtowns-jit-stats": {
        this.callbacks.onFmTownsJitStats?.(msg.stats);
        break;
      }

      case "fmtowns-disc-swapped": {
        this.callbacks.onFmTownsDiscSwapped?.({
          name: msg.name,
          backing: msg.backing,
          byteLength: msg.byteLength,
        });
        break;
      }

      case "mcd-config-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onMcdConfigUpdated?.({
          config: msg.config,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "mcd-region-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onMcdRegionUpdated?.({
          region: msg.region,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "mcd-pad-mode-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onMcdPadModeUpdated?.(msg.mode);
        break;
      }

      case "mcd-video-options-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onMcdVideoOptionsUpdated?.(msg.options);
        break;
      }

      case "mcd-bram-cart-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onMcdBramCartUpdated?.({
          enabled: msg.enabled,
          recommendedRewindStride: msg.recommendedRewindStride,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "mcd-disc-swapped": {
        this.callbacks.onMcdDiscSwapped?.({
          name: msg.name,
          backing: msg.backing,
          byteLength: msg.byteLength,
        });
        break;
      }

      case "c64-config-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onC64ConfigUpdated?.({
          config: msg.config,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "c64-region-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onC64RegionUpdated?.({
          region: msg.region,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "c64-sid-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onC64SidUpdated?.({
          sidModel: msg.sidModel,
          digiBoost: msg.digiBoost,
        });
        break;
      }

      case "c64-video-options-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onC64VideoOptionsUpdated?.(msg.showBorders);
        break;
      }

      case "c64-joy-swap-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onC64JoySwapUpdated?.(msg.joySwap);
        break;
      }

      case "c64-mouse-1351-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onC64Mouse1351Updated?.(msg.enabled);
        break;
      }

      case "c64-true-drive-1541-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onC64TrueDrive1541Updated?.(msg.enabled);
        break;
      }

      case "amiga-config-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAmigaConfigUpdated?.({
          config: msg.config,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "amiga-region-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAmigaRegionUpdated?.({
          region: msg.region,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "amiga-video-options-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAmigaVideoOptionsUpdated?.(msg.deinterlace);
        break;
      }

      case "amiga-audio-options-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAmigaAudioOptionsUpdated?.({
          audioFilter: msg.audioFilter,
          stereoSeparation: msg.stereoSeparation,
        });
        break;
      }

      case "amiga-floppy-turbo-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAmigaFloppyTurboUpdated?.(msg.enabled);
        break;
      }

      case "amiga-cd32-pad-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAmigaCd32PadUpdated?.(msg.enabled);
        break;
      }

      case "amiga-cow-stats": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAmigaCowStats?.(msg.stats);
        break;
      }

      case "coleco-config-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onColecoConfigUpdated?.({
          config: msg.config,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "coleco-region-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onColecoRegionUpdated?.({
          region: msg.region,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "coleco-sgm-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onColecoSgmUpdated?.({
          enabled: msg.enabled,
          displayName: msg.displayName,
        });
        break;
      }

      case "coleco-video-options-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onColecoVideoOptionsUpdated?.({
          spriteLimit: msg.spriteLimit,
          overscanBorder: msg.overscanBorder,
        });
        break;
      }

      case "coleco-bios-mode-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onColecoBiosModeUpdated?.(msg.biosMode);
        break;
      }

      case "coleco-controller-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onColecoControllerUpdated?.(msg.controller);
        break;
      }

      case "atari-config-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAtariConfigUpdated?.({
          config: msg.config,
          activeModel: msg.activeModel,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "atari-model-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAtariModelUpdated?.({
          model: msg.model,
          activeModel: msg.activeModel,
          displayName: msg.displayName,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "atari-region-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAtariRegionUpdated?.({
          region: msg.region,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "atari-video-options-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAtariVideoOptionsUpdated?.({
          phosphorBlend: msg.phosphorBlend,
          artifactColors: msg.artifactColors,
        });
        break;
      }

      case "atari-controller-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAtariControllerUpdated?.(msg.controller);
        break;
      }

      case "atari-pokey-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAtariPokeyUpdated?.(msg.pokey);
        break;
      }

      case "atari-hsc-enabled-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onAtariHscEnabledUpdated?.(msg.enabled);
        break;
      }

      case "lynx-config-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onLynxConfigUpdated?.({
          config: msg.config,
          effectiveOrientation: msg.effectiveOrientation,
          displayName: msg.displayName,
          nativeFpsNum: msg.nativeFpsNum,
          nativeFpsDen: msg.nativeFpsDen,
          recommendedRewindStride: msg.recommendedRewindStride,
          rewindStats: msg.rewindStats,
        });
        break;
      }

      case "lynx-model-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onLynxModelUpdated?.({
          model: msg.model,
          displayName: msg.displayName,
        });
        break;
      }

      case "lynx-orientation-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onLynxOrientationUpdated?.({
          orientation: msg.orientation,
          autoRotateControls: msg.autoRotateControls,
          effectiveOrientation: msg.effectiveOrientation,
        });
        break;
      }

      case "lynx-video-options-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onLynxVideoOptionsUpdated?.({
          lcdColorCorrection: msg.lcdColorCorrection,
          lcdGrid: msg.lcdGrid,
        });
        break;
      }

      case "lynx-bios-mode-updated": {
        this.syncRewindStats(msg.rewindStats);
        this.callbacks.onLynxBiosModeUpdated?.(msg.biosMode);
        break;
      }

      case "psp-utility-dialog": {
        this.callbacks.onPspUtilityDialog?.(msg.request);
        break;
      }

      case "psp-utility-ack": {
        break;
      }

      case "psp-mpeg-status": {
        this.callbacks.onPspMpegStatus?.(msg.stats);
        break;
      }

      case "firmware-mounted": {
        this.callbacks.onFirmwareMounted?.({
          slotKey: msg.slotKey,
          ok: msg.ok,
          opl4WavebankLoaded: msg.opl4WavebankLoaded,
          msxExpansionAudio: msg.msxExpansionAudio,
          error: msg.error,
        });
        break;
      }

      case "firmware-cleared": {
        this.callbacks.onFirmwareCleared?.({
          slotKey: msg.slotKey,
          ok: msg.ok,
          opl4WavebankLoaded: msg.opl4WavebankLoaded,
          msxExpansionAudio: msg.msxExpansionAudio,
          error: msg.error,
        });
        break;
      }

      case "opfs-lock-error": {
        this.callbacks.onOpfsLockError(msg.resourceKey, msg.reason);
        break;
      }

      case "notice": {
        this.callbacks.onNotice(msg.message, msg.severity);
        break;
      }

      case "error": {
        this.busy = false;
        this.callbacks.onNotice(msg.message, "error");
        break;
      }
    }
  }
}
