// SPDX-License-Identifier: MIT
// Typed Main <-> Emulator Worker RPC message protocol.

import type {
  AmigaAudioFilterMode,
  AmigaChipRamKb,
  AmigaCowStats,
  AmigaDeinterlaceMode,
  AmigaFastRamMb,
  AmigaModel,
  AmigaRegion,
  AmigaRuntimeConfig,
  AmigaSlowRamKb,
  AtariActiveModel,
  AtariControllerMode,
  AtariModel,
  AtariPokeyMode,
  AtariRegion,
  AtariRuntimeConfig,
  C64Region,
  C64RuntimeConfig,
  C64SidModel,
  CassetteStatus,
  CheatEntry,
  ColecoBiosMode,
  ColecoControllerMode,
  ColecoRegion,
  ColecoRuntimeConfig,
  CpsBoardProfile,
  CpsPlayers,
  CpsRegion,
  CpsRotation,
  CpsRuntimeConfig,
  Dc3dScale,
  DcCableKind,
  DcMaplePorts,
  DcMapleSlotKind,
  DcRegion,
  DcRuntimeConfig,
  DcVideoOptions,
  DosCowStats,
  DosJitStats,
  DosMachineProfile,
  DosRuntimeConfig,
  FmTownsCowStats,
  FmTownsJitStats,
  FmTownsMachineProfile,
  FmTownsRuntimeConfig,
  FmTownsScanlineMode,
  FrameStats,
  GbDmgPaletteColors,
  GbDmgPalettePreset,
  GbHardwareProfile,
  GbRuntimeConfig,
  GbaRuntimeConfig,
  GbaVideoOptions,
  InterlaceField,
  LynxBiosMode,
  LynxEffectiveOrientation,
  LynxModel,
  LynxOrientation,
  LynxRuntimeConfig,
  McdPadMode,
  McdRegion,
  McdRuntimeConfig,
  McdVideoOptions,
  MdPadMode,
  MdRegion,
  MdRuntimeConfig,
  MdVideoOptions,
  MovieStats,
  MsxExpansionAudioConfig,
  MsxMachineProfile,
  MsxProfileConfig,
  MsxRegion,
  N643dScale,
  N64ControllerPaks,
  N64PakKind,
  N64RdpMode,
  N64Region,
  N64RspMode,
  N64RuntimeConfig,
  N64VideoOptions,
  Nds3dScale,
  NdsRuntimeConfig,
  NeoGeoBiosMode,
  NeoGeoMachineMode,
  NeoGeoRegion,
  NeoGeoRuntimeConfig,
  NgpBiosMode,
  NgpLanguage,
  NgpModel,
  NgpMonoPalette,
  NgpRuntimeConfig,
  Pc88BootMode,
  Pc88DiskSlotInfo,
  Pc88MachineProfile,
  Pc88RuntimeConfig,
  Pc98CowStats,
  Pc98DiskSlotInfo,
  Pc98JitStats,
  Pc98MachineProfile,
  Pc98RuntimeConfig,
  Pc98SoundBoard,
  PceHardwareProfile,
  PcePadConfig,
  PceRuntimeConfig,
  PceVideoOptions,
  Psp3dScale,
  PspMpegPrefetchStats,
  PspRuntimeConfig,
  PspUtilityDialogRequest,
  PspUtilityDialogResponse,
  Psx3dScale,
  PsxControllerMode,
  PsxRegion,
  PsxRuntimeConfig,
  PsxVideoOptions,
  RamSearchHit,
  RamSearchOp,
  RendererBackendKind,
  ResetKind,
  RewindStats,
  RumbleState,
  Saturn3dScale,
  SaturnCartSlot,
  SaturnPadMode,
  SaturnRegion,
  SaturnRuntimeConfig,
  SaturnVideoOptions,
  Sega32xPadMode,
  Sega32xRegion,
  Sega32xRuntimeConfig,
  Sega32xVideoOptions,
  SmsProfile,
  SmsRuntimeConfig,
  SmsVideoOptions,
  SnesMousePort,
  SnesRegion,
  SnesRuntimeConfig,
  SnesVideoOptions,
  SystemDescriptor,
  SystemSlug,
  TransportMode,
  VbEyeSelect,
  VbRuntimeConfig,
  VbStereoMode,
  WsModel,
  WsMonoPalette,
  WsOrientation,
  WsRuntimeConfig,
  X68kCowOverlayStats,
  X68kMachineProfile,
  X68kRuntimeConfig,
  X68kVideoOptions,
} from "../abi/types.js";
import type { CalibrationConfig } from "../renderer/calibration.js";
import type {
  BuiltInShaderId,
  CustomShaderPreset,
  ShaderApplyResult,
} from "../renderer/types.js";

export type MainToWorkerMessage =
  | {
      type: "init";
      systemSlug: SystemSlug;
      transportMode: TransportMode;
      inputSab?: SharedArrayBuffer;
      audioSab?: SharedArrayBuffer;
      audioPort?: MessagePort;
      offscreenCanvas?: OffscreenCanvas;
      canvasWidth: number;
      canvasHeight: number;
      sampleRate: number;
    }
  | { type: "load-system"; systemSlug: SystemSlug }
  | {
      type: "mount-media";
      slotId: number;
      name: string;
      file?: File;
      bytes?: Uint8Array;
      pinnedKey?: string;
      writable?: boolean;
    }
  | { type: "eject-media"; slotId: number }
  | { type: "mount-firmware"; slotKey: string; bytes: Uint8Array }
  | { type: "clear-firmware"; slotKey: string }
  | { type: "set-msx-profile"; profile: MsxMachineProfile; region: MsxRegion }
  | { type: "set-msx-expansion-audio"; msxAudio: boolean; moonsound: boolean }
  | {
      type: "set-pc88-profile";
      profile: Pc88MachineProfile;
      mode: Pc88BootMode;
      scanlines200: boolean;
    }
  | { type: "pc88-select-disk"; slotId: number; diskIndex: number }
  | {
      type: "set-pc98-profile";
      profile: Pc98MachineProfile;
      soundBoard: Pc98SoundBoard;
      scanlines24k: boolean;
    }
  | { type: "pc98-select-disk"; slotId: number; diskIndex: number }
  | { type: "pc98-import-cow-overlay"; slotId: number; bytes: Uint8Array }
  | { type: "pc98-reset-cow-overlay"; slotId: number; imageName?: string }
  | { type: "set-pc98-telemetry-active"; active: boolean }
  | { type: "set-x68k-profile"; profile: X68kMachineProfile; ramMb?: number }
  | { type: "set-x68k-ram-mb"; ramMb: number }
  | { type: "set-x68k-video-options"; options: X68kVideoOptions }
  | { type: "x68k-import-cow-overlay"; reqId: number; bytes: Uint8Array }
  | { type: "x68k-export-cow-overlay"; reqId: number; reason: string }
  | { type: "x68k-reset-cow-overlay"; reqId: number }
  | { type: "set-snes-region"; region: SnesRegion }
  | { type: "set-snes-video-options"; options: SnesVideoOptions }
  | { type: "set-snes-mouse-port"; port: SnesMousePort }
  | { type: "set-nds-3d-scale"; scale: Nds3dScale }
  | { type: "set-psp-3d-scale"; scale: Psp3dScale }
  | { type: "set-gba-video-options"; options: GbaVideoOptions }
  | { type: "set-gb-profile"; profile: GbHardwareProfile }
  | {
      type: "set-gb-dmg-palette";
      preset: GbDmgPalettePreset;
      customColors?: GbDmgPaletteColors;
    }
  | { type: "set-gb-color-correction"; enabled: boolean }
  | { type: "set-psx-region"; region: PsxRegion }
  | { type: "set-psx-video-options"; options: PsxVideoOptions }
  | { type: "set-psx-controller-mode"; mode: PsxControllerMode }
  | {
      type: "psx-swap-disc";
      name: string;
      file?: File;
      bytes?: Uint8Array;
      pinnedKey?: string;
    }
  | { type: "set-pce-profile"; profile: PceHardwareProfile }
  | { type: "set-pce-video-options"; options: PceVideoOptions }
  | { type: "set-pce-pad-mode"; config: PcePadConfig }
  | { type: "set-md-region"; region: MdRegion }
  | { type: "set-md-pad-mode"; mode: MdPadMode }
  | { type: "set-md-video-options"; options: MdVideoOptions }
  | { type: "set-sms-profile"; profile: SmsProfile }
  | { type: "set-sms-video-options"; options: SmsVideoOptions }
  | { type: "set-n64-config"; config: N64RuntimeConfig }
  | { type: "set-n64-region"; region: N64Region }
  | { type: "set-n64-rsp-mode"; mode: N64RspMode }
  | { type: "set-n64-rdp-mode"; mode: N64RdpMode }
  | { type: "set-n64-expansion-pak"; enabled: boolean }
  | { type: "set-n64-video-options"; options: N64VideoOptions }
  | { type: "set-n64-controller-pak"; port: number; pak: N64PakKind }
  | { type: "set-dc-config"; config: DcRuntimeConfig }
  | { type: "set-dc-region"; region: DcRegion }
  | { type: "set-dc-cable"; cable: DcCableKind }
  | { type: "set-dc-video-options"; options: DcVideoOptions }
  | { type: "set-dc-maple-port"; port: number; slot: DcMapleSlotKind }
  | {
      type: "dc-swap-disc";
      name: string;
      file?: File;
      bytes?: Uint8Array;
      pinnedKey?: string;
    }
  | {
      type: "mount-dc-gdi";
      gdiName: string;
      gdiText: string;
      tracks: ReadonlyArray<{
        readonly name: string;
        readonly file?: File;
        readonly bytes?: Uint8Array;
      }>;
      swap?: boolean;
    }
  | { type: "set-saturn-config"; config: SaturnRuntimeConfig }
  | { type: "set-saturn-region"; region: SaturnRegion }
  | { type: "set-saturn-cart-slot"; cartSlot: SaturnCartSlot }
  | { type: "set-saturn-pad-mode"; padMode: SaturnPadMode }
  | { type: "set-saturn-video-options"; options: SaturnVideoOptions }
  | { type: "set-saturn-wasm-jit"; enabled: boolean }
  | {
      type: "saturn-swap-disc";
      name: string;
      file?: File;
      bytes?: Uint8Array;
      pinnedKey?: string;
    }
  | {
      type: "mount-saturn-cue";
      cueName: string;
      cueText: string;
      tracks: ReadonlyArray<{
        readonly name: string;
        readonly file?: File;
        readonly bytes?: Uint8Array;
      }>;
      swap?: boolean;
    }
  | { type: "set-32x-config"; config: Sega32xRuntimeConfig }
  | { type: "set-32x-region"; region: Sega32xRegion }
  | { type: "set-32x-pad-mode"; mode: Sega32xPadMode }
  | { type: "set-32x-video-options"; options: Sega32xVideoOptions }
  | { type: "set-32x-wasm-jit"; enabled: boolean }
  | { type: "set-neogeo-config"; config: NeoGeoRuntimeConfig }
  | { type: "set-neogeo-machine-mode"; machineMode: NeoGeoMachineMode }
  | { type: "set-neogeo-region"; region: NeoGeoRegion }
  | { type: "set-neogeo-video-options"; cropOverscan: boolean; spriteLimit: boolean }
  | { type: "set-neogeo-bios-mode"; biosMode: NeoGeoBiosMode }
  | { type: "set-neogeo-dip-switches"; dipSwitches: number }
  | { type: "set-cps-config"; config: CpsRuntimeConfig }
  | { type: "set-cps-board"; board: CpsBoardProfile }
  | { type: "set-cps-rotation"; rotation: CpsRotation; tateRotateControls?: boolean }
  | { type: "set-cps-players"; players: CpsPlayers }
  | { type: "set-cps-region"; region: CpsRegion }
  | { type: "set-cps-qsound-echo"; enabled: boolean }
  | { type: "set-cps-dips"; dipA: number; dipB: number; dipC: number }
  | { type: "set-ws-config"; config: WsRuntimeConfig }
  | { type: "set-ws-model"; model: WsModel }
  | { type: "set-ws-orientation"; orientation: WsOrientation; autoRotateControls?: boolean }
  | { type: "set-ws-video-options"; lcdColorCorrection: boolean; lcdPersistence: boolean }
  | { type: "set-ws-mono-palette"; monoPalette: WsMonoPalette }
  | { type: "set-ngp-config"; config: NgpRuntimeConfig }
  | { type: "set-ngp-model"; model: NgpModel }
  | { type: "set-ngp-language"; language: NgpLanguage }
  | { type: "set-ngp-video-options"; lcdColorCorrection: boolean; monoPalette: NgpMonoPalette }
  | { type: "set-ngp-bios-mode"; biosMode: NgpBiosMode }
  | { type: "set-vb-config"; config: VbRuntimeConfig }
  | { type: "set-vb-stereo-mode"; stereoMode: VbStereoMode }
  | { type: "set-vb-eye-select"; eyeSelect: VbEyeSelect }
  | { type: "set-vb-anaglyph-ghosting"; anaglyphGhosting: number }
  | { type: "set-vb-parallax-scale"; parallaxScale: number }
  | { type: "set-dos-config"; config: DosRuntimeConfig }
  | { type: "set-dos-profile"; profile: DosMachineProfile; ramMb?: number }
  | { type: "set-dos-video-options"; cgaComposite: boolean }
  | { type: "set-dos-wasm-jit"; enabled: boolean }
  | { type: "dos-import-cow-overlay"; slotId: number; bytes: Uint8Array }
  | { type: "dos-reset-cow-overlay"; slotId: number; imageName?: string }
  | { type: "set-dos-telemetry-active"; active: boolean }
  | {
      type: "dos-swap-disc";
      name: string;
      file?: File;
      bytes?: Uint8Array;
      pinnedKey?: string;
    }
  | {
      type: "mount-dos-cue";
      cueName: string;
      cueText: string;
      tracks: ReadonlyArray<{
        readonly name: string;
        readonly file?: File;
        readonly bytes?: Uint8Array;
      }>;
      swap?: boolean;
    }
  | { type: "set-fmtowns-config"; config: FmTownsRuntimeConfig }
  | { type: "set-fmtowns-profile"; profile: FmTownsMachineProfile; ramMb?: number }
  | { type: "set-fmtowns-video-options"; scanlineMode: FmTownsScanlineMode }
  | { type: "set-fmtowns-wasm-jit"; enabled: boolean }
  | { type: "fmtowns-import-cow-overlay"; slotId: number; bytes: Uint8Array }
  | { type: "fmtowns-reset-cow-overlay"; slotId: number; imageName?: string }
  | { type: "set-fmtowns-telemetry-active"; active: boolean }
  | {
      type: "fmtowns-swap-disc";
      name: string;
      file?: File;
      bytes?: Uint8Array;
      pinnedKey?: string;
    }
  | {
      type: "mount-fmtowns-cue";
      cueName: string;
      cueText: string;
      tracks: ReadonlyArray<{
        readonly name: string;
        readonly file?: File;
        readonly bytes?: Uint8Array;
      }>;
      swap?: boolean;
    }
  | { type: "set-mcd-config"; config: McdRuntimeConfig }
  | { type: "set-mcd-region"; region: McdRegion }
  | { type: "set-mcd-pad-mode"; mode: McdPadMode }
  | { type: "set-mcd-video-options"; options: McdVideoOptions }
  | { type: "set-mcd-bram-cart-enabled"; enabled: boolean }
  | {
      type: "mcd-swap-disc";
      name: string;
      file?: File;
      bytes?: Uint8Array;
      pinnedKey?: string;
    }
  | {
      type: "mount-mcd-cue";
      cueName: string;
      cueText: string;
      tracks: ReadonlyArray<{
        readonly name: string;
        readonly file?: File;
        readonly bytes?: Uint8Array;
      }>;
      swap?: boolean;
    }
  | { type: "set-c64-config"; config: C64RuntimeConfig }
  | { type: "set-c64-region"; region: C64Region }
  | { type: "set-c64-sid"; sidModel: C64SidModel; digiBoost: boolean }
  | { type: "set-c64-video-options"; showBorders: boolean }
  | { type: "set-c64-joy-swap"; joySwap: boolean }
  | { type: "set-c64-mouse-1351"; enabled: boolean }
  | { type: "set-c64-true-drive-1541"; enabled: boolean }
  | { type: "set-amiga-config"; config: AmigaRuntimeConfig }
  | {
      type: "set-amiga-model";
      model: AmigaModel;
      chipRamKb?: AmigaChipRamKb;
      slowRamKb?: AmigaSlowRamKb;
      fastRamMb?: AmigaFastRamMb;
    }
  | { type: "set-amiga-region"; region: AmigaRegion }
  | { type: "set-amiga-video-options"; deinterlace: AmigaDeinterlaceMode }
  | {
      type: "set-amiga-audio-options";
      audioFilter: AmigaAudioFilterMode;
      stereoSeparation: number;
    }
  | { type: "set-amiga-floppy-turbo"; enabled: boolean }
  | { type: "set-amiga-cd32-pad"; enabled: boolean }
  | { type: "amiga-import-cow-overlay"; slotId: number; bytes: Uint8Array }
  | { type: "amiga-reset-cow-overlay"; slotId: number; imageName?: string }
  | { type: "set-amiga-telemetry-active"; active: boolean }
  | { type: "set-coleco-config"; config: ColecoRuntimeConfig }
  | { type: "set-coleco-region"; region: ColecoRegion }
  | { type: "set-coleco-sgm"; enabled: boolean }
  | { type: "set-coleco-video-options"; spriteLimit: boolean; overscanBorder: boolean }
  | { type: "set-coleco-bios-mode"; biosMode: ColecoBiosMode }
  | { type: "set-coleco-controller"; controller: ColecoControllerMode }
  | { type: "set-atari-config"; config: AtariRuntimeConfig }
  | { type: "set-atari-model"; model: AtariModel }
  | { type: "set-atari-region"; region: AtariRegion }
  | { type: "set-atari-video-options"; phosphorBlend: boolean; artifactColors: boolean }
  | { type: "set-atari-controller"; controller: AtariControllerMode }
  | { type: "set-atari-pokey"; pokey: AtariPokeyMode }
  | { type: "set-atari-hsc-enabled"; enabled: boolean }
  | { type: "set-lynx-config"; config: LynxRuntimeConfig }
  | { type: "set-lynx-model"; model: LynxModel }
  | { type: "set-lynx-orientation"; orientation: LynxOrientation; autoRotateControls?: boolean }
  | { type: "set-lynx-video-options"; lcdColorCorrection: boolean; lcdGrid: boolean }
  | { type: "set-lynx-bios-mode"; biosMode: LynxBiosMode }
  | { type: "psp-utility-response"; response: PspUtilityDialogResponse }
  | {
      type: "psp-mpeg-submit";
      nalBytes: Uint8Array;
      timestampUs: number;
      isKeyFrame: boolean;
    }
  | { type: "psp-mpeg-reset" }
  | {
      type: "cassette-control";
      action: "rewind" | "fast-forward" | "seek";
      blockIndex?: number;
    }
  | { type: "flush-media-slot"; reqId: number; slotId: number; reason: string }
  | { type: "reset"; kind: ResetKind }
  | {
      type: "step";
      steps: number;
      skipVideoSteps: number;
      muteAudio: boolean;
      inputBytes?: Uint8Array;
    }
  | { type: "rewind-step"; steps: number }
  | { type: "set-calibration"; calibration: CalibrationConfig }
  | {
      type: "set-builtin-shader";
      shaderId: BuiltInShaderId;
      params?: [number, number, number, number];
    }
  | { type: "set-custom-shader"; preset: CustomShaderPreset }
  | { type: "set-palette"; rgb192: Uint8Array | null }
  | { type: "resize"; width: number; height: number }
  | { type: "save-state"; reqId: number }
  | { type: "load-state"; reqId: number; bytes: Uint8Array }
  | { type: "set-rewind-config"; enabled: boolean; maxMiB: number; stride?: number }
  | { type: "sync-cheats"; cheats: CheatEntry[] }
  | {
      type: "ram-search";
      reqId: number;
      op: RamSearchOp;
      targetValue: number;
      reset?: boolean;
      regionId?: number;
    }
  | { type: "ram-write"; addr: number; value: number }
  | { type: "movie-record-start"; includeInitialState: boolean }
  | { type: "movie-record-stop"; reqId: number }
  | { type: "movie-play-start"; bytes: Uint8Array }
  | { type: "movie-play-stop" }
  | { type: "load-battery"; bytes: Uint8Array }
  | { type: "flush-battery"; reqId: number; reason: string }
  | { type: "set-sample-rate"; sampleRate: number };

export type WorkerToMainMessage =
  | {
      type: "ready";
      descriptor: SystemDescriptor;
      isMock: boolean;
      notice?: string;
      transportMode: TransportMode;
      rendererBackend: RendererBackendKind | "main-thread";
      activeShaderName: string;
      rewindStats: RewindStats;
      movieStats: MovieStats;
      msxProfile?: MsxProfileConfig;
      msxExpansionAudio?: MsxExpansionAudioConfig;
      snesConfig?: SnesRuntimeConfig;
      ndsConfig?: NdsRuntimeConfig;
      pspConfig?: PspRuntimeConfig;
      gbaConfig?: GbaRuntimeConfig;
      gbConfig?: GbRuntimeConfig;
      psxConfig?: PsxRuntimeConfig;
      pceConfig?: PceRuntimeConfig;
      pc88Config?: Pc88RuntimeConfig;
      pc98Config?: Pc98RuntimeConfig;
      pc98CowStats?: Pc98CowStats | null;
      pc98JitStats?: Pc98JitStats | null;
      mdConfig?: MdRuntimeConfig;
      smsConfig?: SmsRuntimeConfig;
      x68kConfig?: X68kRuntimeConfig;
      x68kCowStats?: X68kCowOverlayStats;
      n64Config?: N64RuntimeConfig;
      dcConfig?: DcRuntimeConfig;
      saturnConfig?: SaturnRuntimeConfig;
      sega32xConfig?: Sega32xRuntimeConfig;
      neogeoConfig?: NeoGeoRuntimeConfig;
      cpsConfig?: CpsRuntimeConfig;
      wsConfig?: WsRuntimeConfig;
      ngpConfig?: NgpRuntimeConfig;
      vbConfig?: VbRuntimeConfig;
      dosConfig?: DosRuntimeConfig;
      dosCowStats?: DosCowStats | null;
      dosJitStats?: DosJitStats | null;
      fmtownsConfig?: FmTownsRuntimeConfig;
      fmtownsCowStats?: FmTownsCowStats | null;
      fmtownsJitStats?: FmTownsJitStats | null;
      mcdConfig?: McdRuntimeConfig;
      c64Config?: C64RuntimeConfig;
      amigaConfig?: AmigaRuntimeConfig;
      amigaCowStats?: AmigaCowStats | null;
      colecoConfig?: ColecoRuntimeConfig;
      atariConfig?: AtariRuntimeConfig;
      atariActiveModel?: AtariActiveModel;
      lynxConfig?: LynxRuntimeConfig;
      lynxEffectiveOrientation?: LynxEffectiveOrientation;
      handlesNativeGbColorCorrection?: boolean;
      handlesNativeSmsColorCorrection?: boolean;
      cassetteStatus?: CassetteStatus;
      opl4WavebankLoaded?: boolean;
    }
  | {
      type: "frame-done";
      stats: FrameStats;
      rumble: RumbleState;
      gpuMs: number;
      rendererBackend: RendererBackendKind | "main-thread";
      audioFillPct: number;
      drcRatio: number;
      rewindStats: RewindStats;
      movieStats: MovieStats;
      batteryDirty: boolean;
      dirtyMediaSlots?: number[];
      x68kCowStats?: X68kCowOverlayStats;
      cassetteStatus?: CassetteStatus;
      mediaBacking?: "memory" | "file-reader-sync" | "opfs-sync-handle";
      videoWidth?: number;
      videoHeight?: number;
      framePixels?: Uint8Array;
      frameWidth?: number;
      frameHeight?: number;
      frameInterlacedField?: InterlaceField;
      frame1Pixels?: Uint8Array;
      frame1Width?: number;
      frame1Height?: number;
      frame1TouchCapable?: boolean;
      gpuCmdBytes?: Uint8Array;
      nds3dScale?: Nds3dScale;
      psp3dScale?: Psp3dScale;
      psx3dScale?: Psx3dScale;
      n643dScale?: N643dScale;
      dc3dScale?: Dc3dScale;
      saturn3dScale?: Saturn3dScale;
      pspUtilityDialog?: PspUtilityDialogRequest;
      pc98CowStats?: Pc98CowStats | null;
      pc98JitStats?: Pc98JitStats | null;
      dosCowStats?: DosCowStats | null;
      dosJitStats?: DosJitStats | null;
      fmtownsCowStats?: FmTownsCowStats | null;
      fmtownsJitStats?: FmTownsJitStats | null;
      amigaCowStats?: AmigaCowStats | null;
    }
  | { type: "step-skipped"; rewindStats?: RewindStats }
  | { type: "shader-result"; result: ShaderApplyResult }
  | { type: "save-state-result"; reqId: number; bytes?: Uint8Array; error?: string }
  | { type: "load-state-result"; reqId: number; ok: boolean; error?: string }
  | { type: "ram-search-result"; reqId: number; hits: RamSearchHit[]; candidateCount: number }
  | { type: "movie-stop-result"; reqId: number; bytes?: Uint8Array; frameCount: number; error?: string }
  | { type: "battery-data"; reqId: number; reason: string; bytes: Uint8Array | null }
  | {
      type: "media-slot-data";
      reqId: number;
      slotId: number;
      reason: string;
      bytes: Uint8Array | null;
    }
  | { type: "cassette-status"; status: CassetteStatus }
  | {
      type: "msx-profile-updated";
      profile: MsxMachineProfile;
      region: MsxRegion;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
    }
  | {
      type: "msx-expansion-audio-updated";
      msxAudio: boolean;
      moonsound: boolean;
    }
  | {
      type: "pc88-profile-updated";
      profile: Pc88MachineProfile;
      mode: Pc88BootMode;
      scanlines200: boolean;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "pc88-disk-info";
      info: Pc88DiskSlotInfo;
    }
  | {
      type: "pc98-profile-updated";
      profile: Pc98MachineProfile;
      soundBoard: Pc98SoundBoard;
      scanlines24k: boolean;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "pc98-disk-info";
      info: Pc98DiskSlotInfo;
    }
  | {
      type: "pc98-cow-stats";
      stats: Pc98CowStats;
    }
  | {
      type: "pc98-jit-stats";
      stats: Pc98JitStats;
    }
  | {
      type: "x68k-profile-updated";
      profile: X68kMachineProfile;
      ramMb: number;
      displayName: string;
      recommendedRewindStride: number;
    }
  | {
      type: "x68k-video-options-updated";
      options: X68kVideoOptions;
    }
  | {
      type: "x68k-cow-overlay-data";
      reqId: number;
      reason: string;
      bytes: Uint8Array | null;
      stats: X68kCowOverlayStats;
    }
  | {
      type: "x68k-cow-overlay-imported";
      reqId: number;
      ok: boolean;
      stats: X68kCowOverlayStats;
      error?: string;
    }
  | {
      type: "x68k-cow-overlay-reset";
      reqId: number;
      stats: X68kCowOverlayStats;
    }
  | {
      type: "snes-region-updated";
      region: SnesRegion;
      nativeFpsNum: number;
      nativeFpsDen: number;
    }
  | {
      type: "snes-video-options-updated";
      options: SnesVideoOptions;
    }
  | {
      type: "snes-mouse-port-updated";
      port: SnesMousePort;
    }
  | {
      type: "nds-3d-scale-updated";
      scale: Nds3dScale;
    }
  | {
      type: "psp-3d-scale-updated";
      scale: Psp3dScale;
    }
  | {
      type: "gba-video-options-updated";
      options: GbaVideoOptions;
    }
  | {
      type: "gb-profile-updated";
      profile: GbHardwareProfile;
    }
  | {
      type: "gb-dmg-palette-updated";
      preset: GbDmgPalettePreset;
      colors: GbDmgPaletteColors;
    }
  | {
      type: "gb-color-correction-updated";
      enabled: boolean;
    }
  | {
      type: "psx-region-updated";
      region: PsxRegion;
      nativeFpsNum: number;
      nativeFpsDen: number;
    }
  | {
      type: "psx-video-options-updated";
      options: PsxVideoOptions;
    }
  | {
      type: "psx-controller-mode-updated";
      mode: PsxControllerMode;
    }
  | {
      type: "psx-disc-swapped";
      name: string;
      backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
      byteLength: number;
    }
  | {
      type: "pce-profile-updated";
      profile: PceHardwareProfile;
      recommendedRewindStride: number;
    }
  | {
      type: "pce-video-options-updated";
      options: PceVideoOptions;
    }
  | {
      type: "pce-pad-mode-updated";
      config: PcePadConfig;
    }
  | {
      type: "md-region-updated";
      region: MdRegion;
      nativeFpsNum: number;
      nativeFpsDen: number;
    }
  | {
      type: "md-pad-mode-updated";
      mode: MdPadMode;
    }
  | {
      type: "md-video-options-updated";
      options: MdVideoOptions;
    }
  | {
      type: "sms-profile-updated";
      profile: SmsProfile;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
    }
  | {
      type: "sms-video-options-updated";
      options: SmsVideoOptions;
    }
  | {
      type: "n64-config-updated";
      config: N64RuntimeConfig;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
    }
  | {
      type: "n64-region-updated";
      region: N64Region;
      nativeFpsNum: number;
      nativeFpsDen: number;
    }
  | {
      type: "n64-video-options-updated";
      options: N64VideoOptions;
    }
  | {
      type: "n64-controller-pak-updated";
      port: number;
      pak: N64PakKind;
      controllerPaks: N64ControllerPaks;
    }
  | {
      type: "dc-config-updated";
      config: DcRuntimeConfig;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
    }
  | {
      type: "dc-region-updated";
      region: DcRegion;
      cable: DcCableKind;
      nativeFpsNum: number;
      nativeFpsDen: number;
    }
  | {
      type: "dc-video-options-updated";
      options: DcVideoOptions;
    }
  | {
      type: "dc-maple-port-updated";
      port: number;
      slot: DcMapleSlotKind;
      maplePorts: DcMaplePorts;
    }
  | {
      type: "dc-disc-swapped";
      name: string;
      backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
      byteLength: number;
    }
  | {
      type: "saturn-config-updated";
      config: SaturnRuntimeConfig;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
    }
  | {
      type: "saturn-region-updated";
      region: SaturnRegion;
      nativeFpsNum: number;
      nativeFpsDen: number;
    }
  | {
      type: "saturn-cart-slot-updated";
      cartSlot: SaturnCartSlot;
      recommendedRewindStride: number;
    }
  | {
      type: "saturn-pad-mode-updated";
      padMode: SaturnPadMode;
    }
  | {
      type: "saturn-video-options-updated";
      options: SaturnVideoOptions;
    }
  | {
      type: "saturn-wasm-jit-updated";
      enabled: boolean;
    }
  | {
      type: "saturn-disc-swapped";
      name: string;
      backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
      byteLength: number;
    }
  | {
      type: "32x-config-updated";
      config: Sega32xRuntimeConfig;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
    }
  | {
      type: "32x-region-updated";
      region: Sega32xRegion;
      nativeFpsNum: number;
      nativeFpsDen: number;
    }
  | {
      type: "32x-pad-mode-updated";
      mode: Sega32xPadMode;
    }
  | {
      type: "32x-video-options-updated";
      options: Sega32xVideoOptions;
    }
  | {
      type: "32x-wasm-jit-updated";
      enabled: boolean;
    }
  | {
      type: "neogeo-config-updated";
      config: NeoGeoRuntimeConfig;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
    }
  | {
      type: "neogeo-machine-mode-updated";
      machineMode: NeoGeoMachineMode;
      nativeFpsNum: number;
      nativeFpsDen: number;
    }
  | {
      type: "neogeo-region-updated";
      region: NeoGeoRegion;
    }
  | {
      type: "neogeo-video-options-updated";
      cropOverscan: boolean;
      spriteLimit: boolean;
    }
  | {
      type: "neogeo-bios-mode-updated";
      biosMode: NeoGeoBiosMode;
    }
  | {
      type: "neogeo-dip-switches-updated";
      dipSwitches: number;
    }
  | {
      type: "cps-config-updated";
      config: CpsRuntimeConfig;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
    }
  | {
      type: "cps-board-updated";
      board: CpsBoardProfile;
    }
  | {
      type: "cps-rotation-updated";
      rotation: CpsRotation;
      tateRotateControls: boolean;
    }
  | {
      type: "cps-players-updated";
      players: CpsPlayers;
    }
  | {
      type: "cps-region-updated";
      region: CpsRegion;
    }
  | {
      type: "cps-qsound-echo-updated";
      enabled: boolean;
    }
  | {
      type: "cps-dips-updated";
      dipA: number;
      dipB: number;
      dipC: number;
    }
  | {
      type: "ws-config-updated";
      config: WsRuntimeConfig;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
    }
  | {
      type: "ws-model-updated";
      model: WsModel;
    }
  | {
      type: "ws-orientation-updated";
      orientation: WsOrientation;
      autoRotateControls: boolean;
    }
  | {
      type: "ws-video-options-updated";
      lcdColorCorrection: boolean;
      lcdPersistence: boolean;
    }
  | {
      type: "ws-mono-palette-updated";
      monoPalette: WsMonoPalette;
    }
  | {
      type: "ngp-config-updated";
      config: NgpRuntimeConfig;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
    }
  | {
      type: "ngp-model-updated";
      model: NgpModel;
    }
  | {
      type: "ngp-language-updated";
      language: NgpLanguage;
    }
  | {
      type: "ngp-video-options-updated";
      lcdColorCorrection: boolean;
      monoPalette: NgpMonoPalette;
    }
  | {
      type: "ngp-bios-mode-updated";
      biosMode: NgpBiosMode;
    }
  | {
      type: "vb-config-updated";
      config: VbRuntimeConfig;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
    }
  | {
      type: "vb-stereo-mode-updated";
      stereoMode: VbStereoMode;
    }
  | {
      type: "vb-eye-select-updated";
      eyeSelect: VbEyeSelect;
    }
  | {
      type: "vb-anaglyph-ghosting-updated";
      anaglyphGhosting: number;
    }
  | {
      type: "vb-parallax-scale-updated";
      parallaxScale: number;
    }
  | {
      type: "dos-config-updated";
      config: DosRuntimeConfig;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "dos-video-options-updated";
      cgaComposite: boolean;
    }
  | {
      type: "dos-wasm-jit-updated";
      enabled: boolean;
    }
  | {
      type: "dos-cow-stats";
      stats: DosCowStats;
    }
  | {
      type: "dos-jit-stats";
      stats: DosJitStats;
    }
  | {
      type: "dos-disc-swapped";
      name: string;
      backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
      byteLength: number;
    }
  | {
      type: "fmtowns-config-updated";
      config: FmTownsRuntimeConfig;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "fmtowns-video-options-updated";
      scanlineMode: FmTownsScanlineMode;
    }
  | {
      type: "fmtowns-wasm-jit-updated";
      enabled: boolean;
    }
  | {
      type: "fmtowns-cow-stats";
      stats: FmTownsCowStats;
    }
  | {
      type: "fmtowns-jit-stats";
      stats: FmTownsJitStats;
    }
  | {
      type: "fmtowns-disc-swapped";
      name: string;
      backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
      byteLength: number;
    }
  | {
      type: "mcd-config-updated";
      config: McdRuntimeConfig;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "mcd-region-updated";
      region: McdRegion;
      nativeFpsNum: number;
      nativeFpsDen: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "mcd-pad-mode-updated";
      mode: McdPadMode;
      rewindStats?: RewindStats;
    }
  | {
      type: "mcd-video-options-updated";
      options: McdVideoOptions;
      rewindStats?: RewindStats;
    }
  | {
      type: "mcd-bram-cart-updated";
      enabled: boolean;
      recommendedRewindStride: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "mcd-disc-swapped";
      name: string;
      backing: "memory" | "file-reader-sync" | "opfs-sync-handle";
      byteLength: number;
    }
  | {
      type: "c64-config-updated";
      config: C64RuntimeConfig;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "c64-region-updated";
      region: C64Region;
      nativeFpsNum: number;
      nativeFpsDen: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "c64-sid-updated";
      sidModel: C64SidModel;
      digiBoost: boolean;
      rewindStats?: RewindStats;
    }
  | {
      type: "c64-video-options-updated";
      showBorders: boolean;
      rewindStats?: RewindStats;
    }
  | {
      type: "c64-joy-swap-updated";
      joySwap: boolean;
      rewindStats?: RewindStats;
    }
  | {
      type: "c64-mouse-1351-updated";
      enabled: boolean;
      rewindStats?: RewindStats;
    }
  | {
      type: "c64-true-drive-1541-updated";
      enabled: boolean;
      rewindStats?: RewindStats;
    }
  | {
      type: "amiga-config-updated";
      config: AmigaRuntimeConfig;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "amiga-region-updated";
      region: AmigaRegion;
      nativeFpsNum: number;
      nativeFpsDen: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "amiga-video-options-updated";
      deinterlace: AmigaDeinterlaceMode;
      rewindStats?: RewindStats;
    }
  | {
      type: "amiga-audio-options-updated";
      audioFilter: AmigaAudioFilterMode;
      stereoSeparation: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "amiga-floppy-turbo-updated";
      enabled: boolean;
      rewindStats?: RewindStats;
    }
  | {
      type: "amiga-cd32-pad-updated";
      enabled: boolean;
      rewindStats?: RewindStats;
    }
  | {
      type: "amiga-cow-stats";
      stats: AmigaCowStats;
      rewindStats?: RewindStats;
    }
  | {
      type: "coleco-config-updated";
      config: ColecoRuntimeConfig;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "coleco-region-updated";
      region: ColecoRegion;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "coleco-sgm-updated";
      enabled: boolean;
      displayName: string;
      rewindStats?: RewindStats;
    }
  | {
      type: "coleco-video-options-updated";
      spriteLimit: boolean;
      overscanBorder: boolean;
      rewindStats?: RewindStats;
    }
  | {
      type: "coleco-bios-mode-updated";
      biosMode: ColecoBiosMode;
      rewindStats?: RewindStats;
    }
  | {
      type: "coleco-controller-updated";
      controller: ColecoControllerMode;
      rewindStats?: RewindStats;
    }
  | {
      type: "atari-config-updated";
      config: AtariRuntimeConfig;
      activeModel: AtariActiveModel;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "atari-model-updated";
      model: AtariModel;
      activeModel: AtariActiveModel;
      displayName: string;
      rewindStats?: RewindStats;
    }
  | {
      type: "atari-region-updated";
      region: AtariRegion;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "atari-video-options-updated";
      phosphorBlend: boolean;
      artifactColors: boolean;
      rewindStats?: RewindStats;
    }
  | {
      type: "atari-controller-updated";
      controller: AtariControllerMode;
      rewindStats?: RewindStats;
    }
  | {
      type: "atari-pokey-updated";
      pokey: AtariPokeyMode;
      rewindStats?: RewindStats;
    }
  | {
      type: "atari-hsc-enabled-updated";
      enabled: boolean;
      rewindStats?: RewindStats;
    }
  | {
      type: "lynx-config-updated";
      config: LynxRuntimeConfig;
      effectiveOrientation?: LynxEffectiveOrientation;
      displayName: string;
      nativeFpsNum: number;
      nativeFpsDen: number;
      recommendedRewindStride: number;
      rewindStats?: RewindStats;
    }
  | {
      type: "lynx-model-updated";
      model: LynxModel;
      displayName: string;
      rewindStats?: RewindStats;
    }
  | {
      type: "lynx-orientation-updated";
      orientation: LynxOrientation;
      autoRotateControls: boolean;
      effectiveOrientation?: LynxEffectiveOrientation;
      rewindStats?: RewindStats;
    }
  | {
      type: "lynx-video-options-updated";
      lcdColorCorrection: boolean;
      lcdGrid: boolean;
      rewindStats?: RewindStats;
    }
  | {
      type: "lynx-bios-mode-updated";
      biosMode: LynxBiosMode;
      rewindStats?: RewindStats;
    }
  | {
      type: "psp-utility-dialog";
      request: PspUtilityDialogRequest;
    }
  | {
      type: "psp-utility-ack";
      requestId: number;
      status: PspUtilityDialogResponse["status"];
    }
  | {
      type: "psp-mpeg-status";
      queued: boolean;
      stats: PspMpegPrefetchStats;
    }
  | {
      type: "firmware-mounted";
      slotKey: string;
      ok: boolean;
      opl4WavebankLoaded?: boolean;
      msxExpansionAudio?: MsxExpansionAudioConfig;
      error?: string;
    }
  | {
      type: "firmware-cleared";
      slotKey: string;
      ok: boolean;
      opl4WavebankLoaded?: boolean;
      msxExpansionAudio?: MsxExpansionAudioConfig;
      error?: string;
    }
  | { type: "opfs-lock-error"; resourceKey: string; reason: string }
  | { type: "notice"; message: string; severity: "info" | "warn" | "error" }
  | { type: "error"; message: string };
