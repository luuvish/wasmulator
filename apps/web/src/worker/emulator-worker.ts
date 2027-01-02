// SPDX-License-Identifier: MIT
// Dedicated Emulator Web Worker:
// - Dynamically loads /wasm/wasmulator-<system>.wasm via Hybrid ABI (or built-in MockCore)
// - Runs WebGPU primary / WebGL2 fallback directly on OffscreenCanvas (or Transferable fallback)
// - Dual-mode transport: Mode A (SAB Input + SAB SPSC Audio + Atomics DRC) / Mode B (Transferable + MessagePort)
// - Sync BlockStorage bridge (<=64 MiB RAM, >64 MiB FileReaderSync, optional OPFS SyncAccessHandle)
// - Rewind XOR-delta buffer, WMOV movie record/replay, CheatEngine + RAM Search.

import { RamSearcher } from "../abi/cheats.js";
import { INPUT_FRAME_BYTES } from "../abi/input-frame.js";
import {
  decodeWmov,
  encodeWmov,
  RewindBuffer,
  type WmovMovie,
} from "../abi/rewind-and-containers.js";
import {
  AMIGA_MEDIA_SLOT,
  createZeroRumbleState,
  DOS_MEDIA_SLOT,
  FMTOWNS_MEDIA_SLOT,
  PC98_MEDIA_SLOT,
  X68K_MEDIA_SLOT,
  type CoreInstance,
  type Dc3dScale,
  type MovieStats,
  type N643dScale,
  type Nds3dScale,
  type Psp3dScale,
  type Psx3dScale,
  type Saturn3dScale,
  type SystemSlug,
  type TransportMode,
} from "../abi/types.js";
import { loadSystemCore } from "../abi/wasm-loader.js";
import { WebCodecsMpegPrefetcher } from "../media/webcodecs-mpeg.js";
import { createHostRenderer } from "../renderer/create-renderer.js";
import { WGP1_HEADER_BYTES } from "../renderer/gpu-command-decoder.js";
import type { RenderBackend } from "../renderer/types.js";
import {
  FileReaderSyncBlockDevice,
  MemoryBlockDevice,
  OpfsSyncHandleBlockDevice,
  selectMediaBackingStrategy,
  WorkerBlockStorageBridge,
  type BlockBackingKind,
} from "../storage/block-storage.js";
import { isOpfsLockError } from "../storage/opfs-lock.js";
import { inspectPspMediaHeader, OpfsStore } from "../storage/opfs-store.js";
import {
  AUDIO_RING_CAPACITY_FRAMES,
  AUDIO_TARGET_WATERMARK_FRAMES,
  SabAudioRingBuffer,
  SabInputSlot,
} from "../transport/sab-ring-buffer.js";
import { computeDrcRatioFromFill } from "../transport/transport.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";
import {
  dispatchDcControlMessage,
  getDcRuntimeConfig,
  mountDcGdiBundleAsync,
  recommendedDcRewindStride,
  swapDcDiscBytes,
  swapDcDiscDevice,
} from "./dc-control.js";
import { dispatchGbaControlMessage, getGbaRuntimeConfig } from "./gba-control.js";
import {
  dispatchGbControlMessage,
  getGbRuntimeConfig,
  resolveRendererCalibration,
} from "./gb-control.js";
import { dispatchMdControlMessage, getMdRuntimeConfig } from "./md-control.js";
import {
  dispatchN64ControlMessage,
  getN64RuntimeConfig,
  recommendedN64RewindStride,
} from "./n64-control.js";
import {
  dispatchNdsControlMessage,
  getNdsRuntimeConfig,
  mountLargeMediaDevice,
} from "./nds-control.js";
import {
  dispatchPc88ControlMessage,
  executeCoreRewindStep,
  getPc88RuntimeConfig,
  queryPc88DiskInfo,
} from "./pc88-control.js";
import {
  dispatchPc98ControlMessage,
  getPc98RuntimeConfig,
  isCowHddMediaSlot,
  isWcovHddMediaSlot,
  queryPc98CowStats,
  queryPc98DiskInfo,
  queryPc98JitStats,
  resolveActiveMediaBackingAfterEject,
  restorePc98CowOverlayFromOpfs,
  shouldOpenPinnedBlockDeviceWritable,
  shouldPollPc98FrameTelemetry,
} from "./pc98-control.js";
import {
  dispatchPspControlMessage,
  getPspRuntimeConfig,
  pollCorePspUtilityDialog,
} from "./psp-control.js";
import { dispatchPceControlMessage, getPceRuntimeConfig } from "./pce-control.js";
import {
  dispatchPsxControlMessage,
  getPsxRuntimeConfig,
  swapPsxDiscBytes,
  swapPsxDiscDevice,
} from "./psx-control.js";
import {
  dispatchSaturnControlMessage,
  getSaturnRuntimeConfig,
  mountSaturnCueBundleAsync,
  recommendedSaturnRewindStride,
  swapSaturnDiscBytes,
  swapSaturnDiscDevice,
} from "./saturn-control.js";
import {
  dispatchSega32xControlMessage,
  getSega32xRuntimeConfig,
  recommendedSega32xRewindStride,
} from "./sega32x-control.js";
import {
  dispatchNeoGeoControlMessage,
  getNeoGeoRuntimeConfig,
  recommendedNeoGeoRewindStride,
} from "./neogeo-control.js";
import {
  dispatchCpsControlMessage,
  getCpsRuntimeConfig,
  recommendedCpsRewindStride,
} from "./cps-control.js";
import {
  dispatchWsControlMessage,
  getWsRuntimeConfig,
  recommendedWsRewindStride,
} from "./ws-control.js";
import {
  dispatchNgpControlMessage,
  getNgpRuntimeConfig,
  recommendedNgpRewindStride,
} from "./ngp-control.js";
import {
  dispatchVbControlMessage,
  getVbRuntimeConfig,
  recommendedVbRewindStride,
} from "./vb-control.js";
import {
  dispatchDosControlMessage,
  getDosRuntimeConfig,
  mountDosCueBundleAsync,
  queryDosCowStats,
  queryDosJitStats,
  recommendedDosRewindStride,
  restoreDosCowOverlayFromOpfs,
  shouldPollDosFrameTelemetry,
  swapDosDiscBytes,
  swapDosDiscDevice,
} from "./dos-control.js";
import {
  dispatchFmTownsControlMessage,
  getFmTownsRuntimeConfig,
  mountFmTownsCueBundleAsync,
  queryFmTownsCowStats,
  queryFmTownsJitStats,
  recommendedFmTownsRewindStride,
  restoreFmTownsCowOverlayFromOpfs,
  shouldPollFmTownsFrameTelemetry,
  swapFmTownsDiscBytes,
  swapFmTownsDiscDevice,
} from "./fmtowns-control.js";
import {
  dispatchMcdControlMessage,
  getMcdRuntimeConfig,
  mountMcdCueBundleAsync,
  recommendedMcdRewindStride,
  swapMcdDiscBytes,
  swapMcdDiscDevice,
} from "./mcd-control.js";
import {
  dispatchC64ControlMessage,
  getC64RuntimeConfig,
  recommendedC64RewindStride,
} from "./c64-control.js";
import {
  dispatchAmigaControlMessage,
  getAmigaRuntimeConfig,
  queryAmigaCowStats,
  recommendedAmigaRewindStride,
  restoreAmigaCowOverlayFromOpfs,
  shouldPollAmigaFrameTelemetry,
} from "./amiga-control.js";
import {
  dispatchColecoControlMessage,
  getColecoRuntimeConfig,
  recommendedColecoRewindStride,
} from "./coleco-control.js";
import {
  buildAtariModelUpdateMessageAfterMediaChange,
  dispatchAtariControlMessage,
  getAtariActiveModel,
  getAtariRuntimeConfig,
  recommendedAtariRewindStride,
} from "./atari-control.js";
import {
  buildLynxOrientationUpdateMessageAfterMediaChange,
  dispatchLynxControlMessage,
  getLynxEffectiveOrientation,
  getLynxRuntimeConfig,
  recommendedLynxRewindStride,
} from "./lynx-control.js";
import { dispatchSmsControlMessage, getSmsRuntimeConfig } from "./sms-control.js";
import { dispatchSnesControlMessage, getSnesRuntimeConfig } from "./snes-control.js";
import {
  dispatchX68kControlMessage,
  getX68kCowStats,
  getX68kRuntimeConfig,
} from "./x68k-control.js";

const workerScope = self as unknown as WorkerGlobalScopeLike;
const EMPTY_GPU_CMD_BYTES = new Uint8Array(0);

let core: CoreInstance | null = null;
let renderer: RenderBackend | null = null;
let transportMode: TransportMode = "transferable";
let sabInput: SabInputSlot | null = null;
let sabAudio: SabAudioRingBuffer | null = null;
let audioPort: MessagePort | null = null;
let portAudioFillFrames = AUDIO_TARGET_WATERMARK_FRAMES;
let portAudioCapacity = AUDIO_RING_CAPACITY_FRAMES;
let sampleRate = 48000;
let drcRatio = 1.0;
let activeScale3d: Nds3dScale = 1;
let pspMpegPrefetcher: WebCodecsMpegPrefetcher | null = null;

const blockStorage = new WorkerBlockStorageBridge();
const opfsStore = new OpfsStore();
const ramSearcher = new RamSearcher();
let lastRamSearchRegionId: number | undefined;
const rewindBuffer = new RewindBuffer(64, 1);
const scratchInput = new Uint8Array(INPUT_FRAME_BYTES);

let activeMediaBacking: BlockBackingKind | undefined;
let pc98TelemetryActive = false;
let pc98TelemetryStepCounter = 0;
let dosTelemetryActive = false;
let dosTelemetryStepCounter = 0;
let fmtownsTelemetryActive = false;
let fmtownsTelemetryStepCounter = 0;
let amigaTelemetryActive = false;
let amigaTelemetryStepCounter = 0;
let movieMode: "idle" | "recording" | "playing" = "idle";
let recordedFrames: Uint8Array[] = [];
let recordedInitialState: Uint8Array = new Uint8Array(0);
let playbackMovie: WmovMovie | null = null;
let playbackCursor = 0;

function post(msg: WorkerToMainMessage, transfer?: Transferable[]): void {
  workerScope.postMessage(msg, transfer);
}

async function restorePc98HddCowOverlay(
  activeCore: CoreInstance,
  imageName: string,
  slotId: number,
): Promise<string> {
  if (activeCore.descriptor.slug !== "pc98" || slotId !== PC98_MEDIA_SLOT.HDD0) {
    return "";
  }
  try {
    const cowRes = await restorePc98CowOverlayFromOpfs(activeCore, opfsStore, imageName, slotId);
    if (cowRes.stats) {
      post({ type: "pc98-cow-stats", stats: cowRes.stats });
    }
    if (cowRes.warning) {
      post({ type: "notice", severity: "warn", message: cowRes.warning });
      return " · Fresh CoW overlay (ignored corrupt OPFS .wcov)";
    }
    if (cowRes.restored) {
      return ` · Restored CoW overlay (${(cowRes.overlayBytes / 1024).toFixed(1)} KiB)`;
    }
    return "";
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    try {
      activeCore.importCowOverlay?.(slotId, new Uint8Array(0));
    } catch {
      // Base HDD remains mounted cleanly even if overlay reset is unavailable
    }
    const stats = queryPc98CowStats(activeCore);
    if (stats) {
      post({ type: "pc98-cow-stats", stats });
    }
    post({
      type: "notice",
      severity: "warn",
      message: `Ignored PC-98 CoW overlay for '${imageName}' (${detail}); falling back to a fresh overlay.`,
    });
    return " · Fresh CoW overlay (ignored corrupt OPFS .wcov)";
  }
}

async function restoreDosHddCowOverlay(
  activeCore: CoreInstance,
  imageName: string,
  slotId: number,
): Promise<string> {
  if (activeCore.descriptor.slug !== "dos" || slotId !== DOS_MEDIA_SLOT.HDD_C) {
    return "";
  }
  try {
    const cowRes = await restoreDosCowOverlayFromOpfs(activeCore, opfsStore, imageName, slotId);
    if (cowRes.stats) {
      post({ type: "dos-cow-stats", stats: cowRes.stats });
    }
    if (cowRes.warning) {
      post({ type: "notice", severity: "warn", message: cowRes.warning });
      return " · Fresh CoW overlay (ignored corrupt OPFS .wcov)";
    }
    if (cowRes.restored) {
      return ` · Restored CoW overlay (${(cowRes.overlayBytes / 1024).toFixed(1)} KiB)`;
    }
    return "";
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    try {
      activeCore.importCowOverlay?.(slotId, new Uint8Array(0));
    } catch {
      // Base HDD remains mounted cleanly
    }
    const stats = queryDosCowStats(activeCore);
    if (stats) {
      post({ type: "dos-cow-stats", stats });
    }
    post({
      type: "notice",
      severity: "warn",
      message: `Ignored MS-DOS CoW overlay for '${imageName}' (${detail}); falling back to a fresh overlay.`,
    });
    return " · Fresh CoW overlay (ignored corrupt OPFS .wcov)";
  }
}

async function restoreFmTownsHddCowOverlay(
  activeCore: CoreInstance,
  imageName: string,
  slotId: number,
): Promise<string> {
  if (activeCore.descriptor.slug !== "fmtowns" || slotId !== FMTOWNS_MEDIA_SLOT.HDD0) {
    return "";
  }
  try {
    const cowRes = await restoreFmTownsCowOverlayFromOpfs(activeCore, opfsStore, imageName, slotId);
    if (cowRes.stats) {
      post({ type: "fmtowns-cow-stats", stats: cowRes.stats });
    }
    if (cowRes.warning) {
      post({ type: "notice", severity: "warn", message: cowRes.warning });
      return " · Fresh CoW overlay (ignored corrupt OPFS .wcov)";
    }
    if (cowRes.restored) {
      return ` · Restored CoW overlay (${(cowRes.overlayBytes / 1024).toFixed(1)} KiB)`;
    }
    return "";
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    try {
      activeCore.importCowOverlay?.(slotId, new Uint8Array(0));
    } catch {
      // Base HDD remains mounted cleanly
    }
    const stats = queryFmTownsCowStats(activeCore);
    if (stats) {
      post({ type: "fmtowns-cow-stats", stats });
    }
    post({
      type: "notice",
      severity: "warn",
      message: `Ignored FM Towns CoW overlay for '${imageName}' (${detail}); falling back to a fresh overlay.`,
    });
    return " · Fresh CoW overlay (ignored corrupt OPFS .wcov)";
  }
}

async function restoreAmigaHddCowOverlay(
  activeCore: CoreInstance,
  imageName: string,
  slotId: number,
): Promise<string> {
  if (activeCore.descriptor.slug !== "amiga" || slotId !== AMIGA_MEDIA_SLOT.HDF0) {
    return "";
  }
  try {
    const cowRes = await restoreAmigaCowOverlayFromOpfs(activeCore, opfsStore, imageName, slotId);
    if (cowRes.stats) {
      post({ type: "amiga-cow-stats", stats: cowRes.stats, rewindStats: getRewindStats() });
    }
    if (cowRes.warning) {
      post({ type: "notice", severity: "warn", message: cowRes.warning });
      return " · Fresh CoW overlay (ignored corrupt OPFS .wcov)";
    }
    if (cowRes.restored) {
      return ` · Restored CoW overlay (${(cowRes.overlayBytes / 1024).toFixed(1)} KiB)`;
    }
    return "";
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    try {
      activeCore.importCowOverlay?.(slotId, new Uint8Array(0));
    } catch {
      // Base HDD remains mounted cleanly
    }
    const stats = queryAmigaCowStats(activeCore);
    if (stats) {
      post({ type: "amiga-cow-stats", stats, rewindStats: getRewindStats() });
    }
    post({
      type: "notice",
      severity: "warn",
      message: `Ignored Amiga CoW overlay for '${imageName}' (${detail}); falling back to a fresh overlay.`,
    });
    return " · Fresh CoW overlay (ignored corrupt OPFS .wcov)";
  }
}

function getRewindStats() {
  if (core?.handlesNativeRewind && core.getRewindStats) {
    return core.getRewindStats();
  }
  return rewindBuffer.getStats();
}

function getMovieStats(): MovieStats {
  if (movieMode === "recording") {
    return {
      state: "recording",
      frameIndex: recordedFrames.length,
      totalFrames: recordedFrames.length,
    };
  }
  if (movieMode === "playing" && playbackMovie) {
    return {
      state: "playing",
      frameIndex: playbackCursor,
      totalFrames: playbackMovie.frames.length,
    };
  }
  return { state: "idle", frameIndex: 0, totalFrames: 0 };
}

async function initSystem(slug: SystemSlug): Promise<void> {
  core?.dispose();
  rewindBuffer.clear();
  ramSearcher.reset();
  lastRamSearchRegionId = undefined;
  pc98TelemetryStepCounter = 0;
  dosTelemetryStepCounter = 0;
  fmtownsTelemetryStepCounter = 0;
  amigaTelemetryStepCounter = 0;
  movieMode = "idle";
  recordedFrames = [];
  playbackMovie = null;
  playbackCursor = 0;

  const loaded = await loadSystemCore(slug, blockStorage);
  core = loaded.core;
  core.setAudioSampleRate(sampleRate);
  if (core.descriptor.slug === "nds") {
    core.setNds3dScale?.(activeScale3d);
  } else if (core.descriptor.slug === "psp") {
    core.setPsp3dScale?.(activeScale3d as Psp3dScale);
    if (!pspMpegPrefetcher) {
      pspMpegPrefetcher = new WebCodecsMpegPrefetcher();
      void pspMpegPrefetcher.init();
    } else {
      pspMpegPrefetcher.reset();
    }
  } else if (core.descriptor.slug === "psx") {
    const curOpts = core.getPsxVideoOptions?.();
    if (curOpts) {
      activeScale3d = curOpts.resolutionScale;
    }
    pspMpegPrefetcher?.reset();
  } else if (core.descriptor.slug === "n64") {
    const curCfg = getN64RuntimeConfig(core);
    if (curCfg) {
      activeScale3d = curCfg.videoOptions.internalScale;
    }
    pspMpegPrefetcher?.reset();
  } else if (core.descriptor.slug === "dc") {
    const curCfg = getDcRuntimeConfig(core);
    if (curCfg) {
      activeScale3d = curCfg.videoOptions.internalScale;
    }
    pspMpegPrefetcher?.reset();
  } else if (core.descriptor.slug === "saturn") {
    const curCfg = getSaturnRuntimeConfig(core);
    if (curCfg) {
      activeScale3d = curCfg.videoOptions.internalScale;
    }
    pspMpegPrefetcher?.reset();
  } else {
    pspMpegPrefetcher?.reset();
  }
  if (core.handlesNativeRewind) {
    rewindBuffer.clear();
  } else if (core.descriptor.slug === "n64") {
    const curCfg = getN64RuntimeConfig(core);
    rewindBuffer.setStride(
      curCfg
        ? recommendedN64RewindStride(curCfg.expansionPak)
        : core.descriptor.defaultRewindStride,
    );
  } else if (core.descriptor.slug === "dc") {
    rewindBuffer.setStride(recommendedDcRewindStride());
  } else if (core.descriptor.slug === "saturn") {
    const curCfg = getSaturnRuntimeConfig(core);
    rewindBuffer.setStride(recommendedSaturnRewindStride(curCfg?.cartSlot));
  } else if (core.descriptor.slug === "32x") {
    rewindBuffer.setStride(recommendedSega32xRewindStride());
  } else if (core.descriptor.slug === "neogeo") {
    rewindBuffer.setStride(recommendedNeoGeoRewindStride());
  } else if (core.descriptor.slug === "cps") {
    rewindBuffer.setStride(recommendedCpsRewindStride());
  } else if (core.descriptor.slug === "ws") {
    rewindBuffer.setStride(recommendedWsRewindStride());
  } else if (core.descriptor.slug === "ngp") {
    rewindBuffer.setStride(recommendedNgpRewindStride());
  } else if (core.descriptor.slug === "vb") {
    rewindBuffer.setStride(recommendedVbRewindStride());
  } else if (core.descriptor.slug === "dos") {
    const curCfg = getDosRuntimeConfig(core);
    rewindBuffer.setStride(
      curCfg
        ? recommendedDosRewindStride(curCfg.profile, curCfg.ramMb)
        : core.descriptor.defaultRewindStride,
    );
  } else if (core.descriptor.slug === "fmtowns") {
    const curCfg = getFmTownsRuntimeConfig(core);
    rewindBuffer.setStride(
      curCfg
        ? recommendedFmTownsRewindStride(curCfg.profile, curCfg.ramMb)
        : core.descriptor.defaultRewindStride,
    );
  } else if (core.descriptor.slug === "mcd") {
    const curCfg = getMcdRuntimeConfig(core);
    rewindBuffer.setStride(recommendedMcdRewindStride(curCfg?.bramCartEnabled ?? true));
  } else if (core.descriptor.slug === "c64") {
    rewindBuffer.setStride(recommendedC64RewindStride());
  } else if (core.descriptor.slug === "amiga") {
    const curCfg = getAmigaRuntimeConfig(core);
    rewindBuffer.setStride(
      curCfg
        ? recommendedAmigaRewindStride(
            curCfg.model,
            curCfg.chipRamKb,
            curCfg.slowRamKb,
            curCfg.fastRamMb,
          )
        : core.descriptor.defaultRewindStride,
    );
  } else if (core.descriptor.slug === "coleco") {
    rewindBuffer.setStride(recommendedColecoRewindStride());
  } else if (core.descriptor.slug === "atari") {
    rewindBuffer.setStride(recommendedAtariRewindStride());
  } else if (core.descriptor.slug === "lynx") {
    rewindBuffer.setStride(recommendedLynxRewindStride());
  } else {
    rewindBuffer.setStride(core.descriptor.defaultRewindStride);
  }

  post({
    type: "ready",
    descriptor: core.descriptor,
    isMock: loaded.isMock,
    notice: loaded.notice,
    transportMode,
    rendererBackend: renderer ? renderer.kind : "main-thread",
    activeShaderName: renderer ? renderer.activeShaderName : "Nearest Integer",
    rewindStats: getRewindStats(),
    movieStats: getMovieStats(),
    msxProfile: core.getMsxProfile?.(),
    msxExpansionAudio: core.getMsxExpansionAudio?.(),
    snesConfig: getSnesRuntimeConfig(core),
    ndsConfig: getNdsRuntimeConfig(core),
    pspConfig: getPspRuntimeConfig(core),
    gbaConfig: getGbaRuntimeConfig(core),
    gbConfig: getGbRuntimeConfig(core),
    psxConfig: getPsxRuntimeConfig(core),
    pceConfig: getPceRuntimeConfig(core),
    pc88Config: getPc88RuntimeConfig(core),
    pc98Config: getPc98RuntimeConfig(core),
    pc98CowStats: queryPc98CowStats(core),
    pc98JitStats: queryPc98JitStats(core),
    mdConfig: getMdRuntimeConfig(core),
    smsConfig: getSmsRuntimeConfig(core),
    x68kConfig: getX68kRuntimeConfig(core),
    x68kCowStats: getX68kCowStats(core),
    n64Config: getN64RuntimeConfig(core),
    dcConfig: getDcRuntimeConfig(core),
    saturnConfig: getSaturnRuntimeConfig(core),
    sega32xConfig: getSega32xRuntimeConfig(core),
    neogeoConfig: getNeoGeoRuntimeConfig(core),
    cpsConfig: getCpsRuntimeConfig(core),
    wsConfig: getWsRuntimeConfig(core),
    ngpConfig: getNgpRuntimeConfig(core),
    vbConfig: getVbRuntimeConfig(core),
    dosConfig: getDosRuntimeConfig(core),
    dosCowStats: queryDosCowStats(core),
    dosJitStats: queryDosJitStats(core),
    fmtownsConfig: getFmTownsRuntimeConfig(core),
    fmtownsCowStats: queryFmTownsCowStats(core),
    fmtownsJitStats: queryFmTownsJitStats(core),
    mcdConfig: getMcdRuntimeConfig(core),
    c64Config: getC64RuntimeConfig(core),
    amigaConfig: getAmigaRuntimeConfig(core),
    amigaCowStats: queryAmigaCowStats(core),
    colecoConfig: getColecoRuntimeConfig(core),
    atariConfig: getAtariRuntimeConfig(core),
    atariActiveModel: core.descriptor.slug === "atari" ? getAtariActiveModel(core) : undefined,
    lynxConfig: getLynxRuntimeConfig(core),
    lynxEffectiveOrientation:
      core.descriptor.slug === "lynx" ? getLynxEffectiveOrientation(core) : undefined,
    handlesNativeGbColorCorrection:
      core.descriptor.slug === "gb" ? Boolean(core.handlesNativeGbColorCorrection) : false,
    handlesNativeSmsColorCorrection:
      core.descriptor.slug === "sms" ? Boolean(core.handlesNativeSmsColorCorrection) : false,
    cassetteStatus: core.getCassetteStatus?.(),
    opl4WavebankLoaded: core.getOpl4WavebankLoaded?.(),
  });
}

function presentActiveCoreFrame(frameIndex: number): {
  gpuMs: number;
  videoWidth: number;
  videoHeight: number;
  framePixels?: Uint8Array;
  frameWidth?: number;
  frameHeight?: number;
  frameInterlacedField: "progressive" | "even" | "odd";
  frame1Pixels?: Uint8Array;
  frame1Width?: number;
  frame1Height?: number;
  frame1TouchCapable?: boolean;
  gpuCmdBytes?: Uint8Array;
  nds3dScale?: Nds3dScale;
  transfer: Transferable[];
} {
  const c = core!;
  const surface0 = c.getVideoSurface(0);
  const display1Desc =
    c.descriptor.displays.find((d) => d.id === 1) ?? c.descriptor.displays[1] ?? null;
  const rawSurface1 = display1Desc ? c.getVideoSurface(display1Desc.id) : null;
  const surface1 =
    rawSurface1 &&
    rawSurface1.width > 0 &&
    rawSurface1.height > 0 &&
    rawSurface1.pixels.byteLength >= rawSurface1.width * rawSurface1.height * 4
      ? rawSurface1
      : null;
  const isDual = surface1 !== null;
  const gpuCmds = c.descriptor.supportsGpu3d ? (c.getGpuCommandBuffer?.() ?? null) : null;
  const hasGpuCmds = gpuCmds !== null && gpuCmds.byteLength > WGP1_HEADER_BYTES;

  let gpuMs = 0;
  let framePixels: Uint8Array | undefined;
  let frameWidth: number | undefined;
  let frameHeight: number | undefined;
  let frame1Pixels: Uint8Array | undefined;
  let frame1Width: number | undefined;
  let frame1Height: number | undefined;
  const frame1TouchCapable = display1Desc ? Boolean(display1Desc.touchCapable) : undefined;
  let gpuCmdBytes: Uint8Array | undefined;
  const transfer: Transferable[] = [];

  const isAuxiliaryLcd = isDual && display1Desc !== null && !display1Desc.touchCapable;

  if (renderer) {
    if (renderer.executeGpuCommands) {
      if (hasGpuCmds) {
        const m3d = renderer.executeGpuCommands(gpuCmds, activeScale3d, frameIndex);
        gpuMs += m3d.gpuMs;
      } else if (c.descriptor.supportsGpu3d) {
        // Clear any stale 3D overlay when a 3D-capable core emits 0 GPU commands on this frame.
        renderer.executeGpuCommands(EMPTY_GPU_CMD_BYTES, activeScale3d, frameIndex);
      }
    }
    if (isDual && surface1 && !isAuxiliaryLcd && renderer.presentDual2D) {
      const metrics = renderer.presentDual2D(surface0, surface1, frameIndex);
      gpuMs += metrics.gpuMs;
    } else {
      const metrics = renderer.present2D(surface0, frameIndex);
      gpuMs += metrics.gpuMs;
    }
    // Non-touch auxiliary LCD (e.g. Dreamcast 48x32 VMU display_id = 1): transfer the compact
    // RGBA surface to the main thread so the toggleable UI bezel renders live alongside OffscreenCanvas.
    if (isAuxiliaryLcd && surface1) {
      frame1Pixels = new Uint8Array(surface1.pixels);
      frame1Width = surface1.width;
      frame1Height = surface1.height;
      transfer.push(frame1Pixels.buffer);
    }
  } else {
    // Main-thread renderer fallback: transfer copies of RGBA frame(s) and optional WGP1 stream
    framePixels = new Uint8Array(surface0.pixels);
    frameWidth = surface0.width;
    frameHeight = surface0.height;
    transfer.push(framePixels.buffer);
    if (isDual && surface1) {
      frame1Pixels = new Uint8Array(surface1.pixels);
      frame1Width = surface1.width;
      frame1Height = surface1.height;
      transfer.push(frame1Pixels.buffer);
    }
    if (hasGpuCmds) {
      gpuCmdBytes = new Uint8Array(gpuCmds);
      transfer.push(gpuCmdBytes.buffer);
    }
  }

  return {
    gpuMs,
    videoWidth: surface0.width,
    videoHeight: surface0.height,
    framePixels,
    frameWidth,
    frameHeight,
    frameInterlacedField: surface0.interlacedField,
    frame1Pixels,
    frame1Width,
    frame1Height,
    frame1TouchCapable,
    gpuCmdBytes,
    nds3dScale: c.descriptor.supportsGpu3d ? activeScale3d : undefined,
    transfer,
  };
}

function pushAudioToTransport(samples: Float32Array, muteAudio: boolean): number {
  const frameCount = samples.length >>> 1;
  if (transportMode === "sab" && sabAudio) {
    // Compute DRC on the pre-write trough BEFORE writing this frame's audio so DRC
    // regulates trough headroom to AUDIO_TARGET_WATERMARK_FRAMES (2048 frames = ~42.7 ms).
    drcRatio = sabAudio.computeDrcRatio(0.005);
    core?.setDrcRatio(drcRatio);
    if (!muteAudio && frameCount > 0) {
      sabAudio.writeStereoInterleaved(samples, frameCount);
    }
    return sabAudio.fillPercent();
  }

  if (audioPort) {
    drcRatio = computeDrcRatioFromFill(portAudioFillFrames, AUDIO_TARGET_WATERMARK_FRAMES, 0.005);
    core?.setDrcRatio(drcRatio);
    if (!muteAudio && frameCount > 0) {
      // Transfer a tight copy so WASM linear memory stays intact
      const copy = new Float32Array(samples);
      audioPort.postMessage({ type: "samples", samples: copy }, [copy.buffer]);
    }
    return (portAudioFillFrames / Math.max(1, portAudioCapacity)) * 100;
  }

  return 0;
}

async function handleMessage(msg: MainToWorkerMessage): Promise<void> {
  switch (msg.type) {
    case "init": {
      transportMode = msg.transportMode;
      sampleRate = msg.sampleRate || 48000;

      if (msg.transportMode === "sab" && msg.inputSab && msg.audioSab) {
        sabInput = new SabInputSlot(msg.inputSab);
        sabAudio = new SabAudioRingBuffer(msg.audioSab);
        audioPort = null;
      } else {
        sabInput = null;
        sabAudio = null;
        audioPort = msg.audioPort ?? null;
        if (audioPort) {
          audioPort.onmessage = (ev: MessageEvent) => {
            const data = ev.data as { type?: string; fillFrames?: number; capacityFrames?: number };
            if (data?.type === "fill") {
              portAudioFillFrames = data.fillFrames ?? AUDIO_TARGET_WATERMARK_FRAMES;
              portAudioCapacity = data.capacityFrames ?? AUDIO_RING_CAPACITY_FRAMES;
            }
          };
        }
      }

      if (msg.offscreenCanvas) {
        try {
          msg.offscreenCanvas.width = Math.max(1, msg.canvasWidth);
          msg.offscreenCanvas.height = Math.max(1, msg.canvasHeight);
          renderer = await createHostRenderer(msg.offscreenCanvas, "auto");
        } catch (err) {
          renderer = null;
          post({
            type: "notice",
            severity: "warn",
            message: `Worker OffscreenCanvas GPU init failed (${err instanceof Error ? err.message : String(err)}); using main-thread canvas fallback.`,
          });
        }
      }

      await initSystem(msg.systemSlug);
      break;
    }

    case "load-system": {
      await initSystem(msg.systemSlug);
      break;
    }

    case "mount-media": {
      if (!core) return;
      try {
        const slotDesc = core.descriptor.mediaSlots.find((s) => s.slotId === msg.slotId);
        const isWritable = msg.writable ?? slotDesc?.writable ?? false;

        if (msg.pinnedKey) {
          try {
            const syncHandle = await opfsStore.openPinnedSyncHandle(msg.pinnedKey);
            if (syncHandle) {
              const isCowHdd = isCowHddMediaSlot(core.descriptor.slug, msg.slotId);
              // Keep pinned X68000 / PC-98 / DOS / FM Towns / Amiga HDD base read-only so all writes stay inside the sparse WCOV overlay
              const dev = new OpfsSyncHandleBlockDevice(
                msg.name,
                syncHandle,
                shouldOpenPinnedBlockDeviceWritable(core.descriptor.slug, msg.slotId, isWritable),
              );
              const mounted = mountLargeMediaDevice(
                core,
                blockStorage,
                msg.slotId,
                msg.name,
                dev,
                isWritable,
              );
              activeMediaBacking = mounted.backing;
              if (!slotDesc?.hotSwappable) {
                rewindBuffer.clear();
              }
              const casStatus = core.getCassetteStatus?.();
              if (casStatus) {
                post({ type: "cassette-status", status: casStatus });
              }
              const diskInfo = queryPc88DiskInfo(core, msg.slotId);
              if (diskInfo) {
                post({ type: "pc88-disk-info", info: diskInfo });
              }
              const pc98Disk = queryPc98DiskInfo(core, msg.slotId);
              if (pc98Disk) {
                post({ type: "pc98-disk-info", info: pc98Disk });
              }
              const atariModelMsg = buildAtariModelUpdateMessageAfterMediaChange(
                core,
                msg.slotId,
                getRewindStats(),
              );
              if (atariModelMsg) {
                post(atariModelMsg);
              }
              const lynxOriMsg = buildLynxOrientationUpdateMessageAfterMediaChange(
                core,
                msg.slotId,
                getRewindStats(),
              );
              if (lynxOriMsg) {
                post(lynxOriMsg);
              }
              const cowNotice =
                (await restorePc98HddCowOverlay(core, msg.name, msg.slotId)) ||
                (await restoreDosHddCowOverlay(core, msg.name, msg.slotId)) ||
                (await restoreFmTownsHddCowOverlay(core, msg.name, msg.slotId)) ||
                (await restoreAmigaHddCowOverlay(core, msg.name, msg.slotId));
              post({
                type: "notice",
                severity: "info",
                message: `Mounted pinned OPFS image '${msg.name}' (${(dev.byteLength / (1024 * 1024)).toFixed(1)} MiB · ${isCowHdd ? "Pinned OPFS Base + CoW Overlay" : mounted.hostStreamed ? "OPFS SyncAccessHandle stream" : mounted.fullBytesLoaded ? "OPFS full image" : "header + block cache"}${cowNotice}).`,
              });
              break;
            }
            const fallbackBytes = await opfsStore.readBytes("pinned", msg.pinnedKey);
            if (fallbackBytes) {
              const dev = new MemoryBlockDevice(msg.name, fallbackBytes, isWritable);
              blockStorage.mount(msg.slotId, dev);
              activeMediaBacking = dev.kind;
              core.mountMedia(
                msg.slotId,
                msg.name,
                fallbackBytes,
                fallbackBytes.byteLength,
                isWritable,
              );
              if (!slotDesc?.hotSwappable) {
                rewindBuffer.clear();
              }
              const casStatus = core.getCassetteStatus?.();
              if (casStatus) {
                post({ type: "cassette-status", status: casStatus });
              }
              const diskInfo = queryPc88DiskInfo(core, msg.slotId);
              if (diskInfo) {
                post({ type: "pc88-disk-info", info: diskInfo });
              }
              const pc98Disk = queryPc98DiskInfo(core, msg.slotId);
              if (pc98Disk) {
                post({ type: "pc98-disk-info", info: pc98Disk });
              }
              const atariModelMsg = buildAtariModelUpdateMessageAfterMediaChange(
                core,
                msg.slotId,
                getRewindStats(),
              );
              if (atariModelMsg) {
                post(atariModelMsg);
              }
              const lynxOriMsg = buildLynxOrientationUpdateMessageAfterMediaChange(
                core,
                msg.slotId,
                getRewindStats(),
              );
              if (lynxOriMsg) {
                post(lynxOriMsg);
              }
              const cowNotice =
                (await restorePc98HddCowOverlay(core, msg.name, msg.slotId)) ||
                (await restoreDosHddCowOverlay(core, msg.name, msg.slotId)) ||
                (await restoreFmTownsHddCowOverlay(core, msg.name, msg.slotId)) ||
                (await restoreAmigaHddCowOverlay(core, msg.name, msg.slotId));
              post({
                type: "notice",
                severity: "info",
                message: `Mounted pinned OPFS image '${msg.name}' (${(fallbackBytes.byteLength / (1024 * 1024)).toFixed(1)} MiB · RAM copy${cowNotice}).`,
              });
              break;
            }
          } catch (err) {
            if (isOpfsLockError(err)) {
              post({
                type: "opfs-lock-error",
                resourceKey: `pinned/${msg.pinnedKey}`,
                reason: "OPFS SyncAccessHandle locked by another tab (NoModificationAllowedError).",
              });
              return;
            }
            throw err;
          }
        }

        if (msg.file) {
          const strategy = selectMediaBackingStrategy(msg.file.size);
          if (strategy === "memory") {
            const bytes = new Uint8Array(await msg.file.arrayBuffer());
            if (core.descriptor.slug === "psp") {
              const info = inspectPspMediaHeader(msg.name, bytes.subarray(0, Math.min(4096, bytes.byteLength)));
              if (info.encrypted && info.notice) {
                post({ type: "notice", severity: "warn", message: info.notice });
              }
            }
            const dev = new MemoryBlockDevice(msg.name, bytes, isWritable);
            blockStorage.mount(msg.slotId, dev);
            activeMediaBacking = dev.kind;
            core.mountMedia(msg.slotId, msg.name, bytes, bytes.byteLength, isWritable);
          } else {
            // > 64 MiB: instant zero-copy Worker FileReaderSync chunk streaming (0s copy into RAM/OPFS)
            const dev = new FileReaderSyncBlockDevice(msg.name, msg.file);
            if (core.descriptor.slug === "psp") {
              const hdr = new Uint8Array(Math.min(4096, dev.byteLength));
              dev.readSync(0, hdr);
              const info = inspectPspMediaHeader(msg.name, hdr);
              if (info.encrypted && info.notice) {
                post({ type: "notice", severity: "warn", message: info.notice });
              }
            }
            const mounted = mountLargeMediaDevice(
              core,
              blockStorage,
              msg.slotId,
              msg.name,
              dev,
              isWritable || isWcovHddMediaSlot(core.descriptor.slug, msg.slotId),
            );
            activeMediaBacking = mounted.backing;
          }
          if (!slotDesc?.hotSwappable) {
            rewindBuffer.clear();
          }
          const casStatus = core.getCassetteStatus?.();
          if (casStatus) {
            post({ type: "cassette-status", status: casStatus });
          }
          const diskInfo = queryPc88DiskInfo(core, msg.slotId);
          if (diskInfo) {
            post({ type: "pc88-disk-info", info: diskInfo });
          }
          const pc98Disk = queryPc98DiskInfo(core, msg.slotId);
          if (pc98Disk) {
            post({ type: "pc98-disk-info", info: pc98Disk });
          }
          const atariModelMsg = buildAtariModelUpdateMessageAfterMediaChange(
            core,
            msg.slotId,
            getRewindStats(),
          );
          if (atariModelMsg) {
            post(atariModelMsg);
          }
          const lynxOriMsg = buildLynxOrientationUpdateMessageAfterMediaChange(
            core,
            msg.slotId,
            getRewindStats(),
          );
          if (lynxOriMsg) {
            post(lynxOriMsg);
          }
          const cowNotice =
            (await restorePc98HddCowOverlay(core, msg.name, msg.slotId)) ||
            (await restoreDosHddCowOverlay(core, msg.name, msg.slotId)) ||
            (await restoreFmTownsHddCowOverlay(core, msg.name, msg.slotId)) ||
            (await restoreAmigaHddCowOverlay(core, msg.name, msg.slotId));
          const slotLabel = slotDesc?.label ?? `Slot ${msg.slotId}`;
          const isX68kHdd =
            core.descriptor.slug === "x68k" && msg.slotId === X68K_MEDIA_SLOT.HDD0;
          const isWcovHdd = isWcovHddMediaSlot(core.descriptor.slug, msg.slotId);
          post({
            type: "notice",
            severity: "info",
            message: `Mounted '${msg.name}' in ${slotLabel} (${activeMediaBacking === "memory" ? (isX68kHdd ? "CoW Overlay (RAM base ≤64 MiB)" : isWritable ? (isWcovHdd ? "CoW OPFS Overlay" : "Writable RAM/OPFS") : "RAM ≤64 MiB") : isX68kHdd || isWcovHdd ? "FileReaderSync >64 MiB + CoW OPFS Overlay" : "FileReaderSync stream >64 MiB"}${cowNotice}).`,
          });
        } else if (msg.bytes) {
          const dev = new MemoryBlockDevice(msg.name, msg.bytes, isWritable);
          blockStorage.mount(msg.slotId, dev);
          activeMediaBacking = dev.kind;
          core.mountMedia(msg.slotId, msg.name, msg.bytes, msg.bytes.byteLength, isWritable);
          if (!slotDesc?.hotSwappable) {
            rewindBuffer.clear();
          }
          const casStatus = core.getCassetteStatus?.();
          if (casStatus) {
            post({ type: "cassette-status", status: casStatus });
          }
          const diskInfo = queryPc88DiskInfo(core, msg.slotId);
          if (diskInfo) {
            post({ type: "pc88-disk-info", info: diskInfo });
          }
          const pc98Disk = queryPc98DiskInfo(core, msg.slotId);
          if (pc98Disk) {
            post({ type: "pc98-disk-info", info: pc98Disk });
          }
          const atariModelMsg = buildAtariModelUpdateMessageAfterMediaChange(
            core,
            msg.slotId,
            getRewindStats(),
          );
          if (atariModelMsg) {
            post(atariModelMsg);
          }
          const lynxOriMsg = buildLynxOrientationUpdateMessageAfterMediaChange(
            core,
            msg.slotId,
            getRewindStats(),
          );
          if (lynxOriMsg) {
            post(lynxOriMsg);
          }
          await restorePc98HddCowOverlay(core, msg.name, msg.slotId);
          await restoreDosHddCowOverlay(core, msg.name, msg.slotId);
          await restoreFmTownsHddCowOverlay(core, msg.name, msg.slotId);
          await restoreAmigaHddCowOverlay(core, msg.name, msg.slotId);
        }
      } catch (err) {
        post({
          type: "error",
          message: `Failed to mount '${msg.name}': ${err instanceof Error ? err.message : String(err)}`,
        });
      }
      break;
    }

    case "eject-media": {
      const slotDesc = core?.descriptor.mediaSlots.find((s) => s.slotId === msg.slotId);
      blockStorage.eject(msg.slotId);
      activeMediaBacking = resolveActiveMediaBackingAfterEject(
        core?.descriptor.slug,
        msg.slotId,
        blockStorage,
        activeMediaBacking,
      );
      core?.ejectMedia(msg.slotId);
      if (!slotDesc?.hotSwappable) {
        rewindBuffer.clear();
      }
      const casStatus = core?.getCassetteStatus?.();
      if (casStatus) {
        post({ type: "cassette-status", status: casStatus });
      }
      if (core) {
        const diskInfo = queryPc88DiskInfo(core, msg.slotId);
        if (diskInfo) {
          post({ type: "pc88-disk-info", info: diskInfo });
        }
        const pc98Disk = queryPc98DiskInfo(core, msg.slotId);
        if (pc98Disk) {
          post({ type: "pc98-disk-info", info: pc98Disk });
        }
        const cowStats = queryPc98CowStats(core);
        if (cowStats) {
          post({ type: "pc98-cow-stats", stats: cowStats });
        }
        const dosCow = queryDosCowStats(core);
        if (dosCow) {
          post({ type: "dos-cow-stats", stats: dosCow });
        }
        const fmtownsCow = queryFmTownsCowStats(core);
        if (fmtownsCow) {
          post({ type: "fmtowns-cow-stats", stats: fmtownsCow });
        }
        const amigaCow = queryAmigaCowStats(core);
        if (amigaCow) {
          post({ type: "amiga-cow-stats", stats: amigaCow });
        }
        const atariModelMsg = buildAtariModelUpdateMessageAfterMediaChange(
          core,
          msg.slotId,
          getRewindStats(),
        );
        if (atariModelMsg) {
          post(atariModelMsg);
        }
        const lynxOriMsg = buildLynxOrientationUpdateMessageAfterMediaChange(
          core,
          msg.slotId,
          getRewindStats(),
        );
        if (lynxOriMsg) {
          post(lynxOriMsg);
        }
      }
      break;
    }

    case "mount-firmware":
    case "clear-firmware":
    case "set-snes-region":
    case "set-snes-video-options":
    case "set-snes-mouse-port": {
      if (!core) return;
      const result = dispatchSnesControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.response) {
        post(result.response, result.transfer);
      }
      break;
    }

    case "set-nds-3d-scale": {
      activeScale3d = (Math.max(1, Math.min(4, msg.scale | 0)) as Nds3dScale);
      if (!core) return;
      const result = dispatchNdsControlMessage(core, msg);
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-psp-3d-scale": {
      activeScale3d = (Math.max(1, Math.min(4, msg.scale | 0)) as Psp3dScale);
      if (!core) return;
      const result = dispatchPspControlMessage(core, msg, pspMpegPrefetcher);
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-gba-video-options": {
      if (!core) return;
      const result = dispatchGbaControlMessage(core, msg);
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "psp-utility-response":
    case "psp-mpeg-submit":
    case "psp-mpeg-reset": {
      if (!core) return;
      const result = dispatchPspControlMessage(core, msg, pspMpegPrefetcher);
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-gb-profile":
    case "set-gb-dmg-palette":
    case "set-gb-color-correction": {
      if (!core) return;
      const result = dispatchGbControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-psx-region":
    case "set-psx-video-options":
    case "set-psx-controller-mode": {
      if (msg.type === "set-psx-video-options") {
        activeScale3d = (Math.max(1, Math.min(4, msg.options.resolutionScale | 0)) as Psx3dScale);
      }
      if (!core) return;
      const result = dispatchPsxControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "psx-swap-disc": {
      if (!core) return;
      try {
        if (msg.pinnedKey) {
          const syncHandle = await opfsStore.openPinnedSyncHandle(msg.pinnedKey);
          if (syncHandle) {
            const dev = new OpfsSyncHandleBlockDevice(msg.name, syncHandle, false);
            const swapped = swapPsxDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "psx-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
            break;
          }
        }
        if (msg.file) {
          const strategy = selectMediaBackingStrategy(msg.file.size);
          if (strategy === "memory") {
            const bytes = new Uint8Array(await msg.file.arrayBuffer());
            const swapped = swapPsxDiscBytes(core, blockStorage, msg.name, bytes);
            activeMediaBacking = swapped.backing;
            post({
              type: "psx-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          } else {
            const dev = new FileReaderSyncBlockDevice(msg.name, msg.file);
            const swapped = swapPsxDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "psx-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          }
        } else if (msg.bytes) {
          const swapped = swapPsxDiscBytes(core, blockStorage, msg.name, msg.bytes);
          activeMediaBacking = swapped.backing;
          post({
            type: "psx-disc-swapped",
            name: swapped.name,
            backing: swapped.backing,
            byteLength: swapped.byteLength,
          });
        }
      } catch (err) {
        if (isOpfsLockError(err)) {
          post({
            type: "opfs-lock-error",
            resourceKey: `pinned/${msg.pinnedKey ?? msg.name}`,
            reason: "OPFS SyncAccessHandle locked by another tab (NoModificationAllowedError).",
          });
          return;
        }
        post({
          type: "error",
          message: `Failed to hot-swap disc '${msg.name}': ${err instanceof Error ? err.message : String(err)}`,
        });
      }
      break;
    }

    case "set-pce-profile":
    case "set-pce-video-options":
    case "set-pce-pad-mode": {
      if (!core) return;
      const result = dispatchPceControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }
    case "set-msx-profile": {
      if (!core) return;
      core.setMsxProfile?.(msg.profile, msg.region);
      rewindBuffer.clear();
      post({
        type: "msx-profile-updated",
        profile: msg.profile,
        region: msg.region,
        displayName: core.descriptor.displayName,
        nativeFpsNum: core.descriptor.nativeFpsNum,
        nativeFpsDen: core.descriptor.nativeFpsDen,
      });
      break;
    }

    case "set-msx-expansion-audio": {
      if (!core) return;
      core.setMsxExpansionAudio?.(msg.msxAudio, msg.moonsound);
      const updated = core.getMsxExpansionAudio?.() ?? {
        msxAudio: msg.msxAudio,
        moonsound: msg.moonsound,
      };
      post({
        type: "msx-expansion-audio-updated",
        msxAudio: updated.msxAudio,
        moonsound: updated.moonsound,
      });
      break;
    }

    case "set-pc88-profile":
    case "pc88-select-disk": {
      if (!core) return;
      const result = dispatchPc88ControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.response) {
        if (result.response.type === "pc88-profile-updated") {
          post({ ...result.response, rewindStats: getRewindStats() });
        } else {
          post(result.response);
        }
      }
      break;
    }

    case "set-pc98-profile":
    case "pc98-select-disk":
    case "pc98-import-cow-overlay":
    case "pc98-reset-cow-overlay": {
      if (!core) return;
      const result = dispatchPc98ControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.response) {
        if (result.response.type === "pc98-profile-updated") {
          post({ ...result.response, rewindStats: getRewindStats() });
          const jitStats = queryPc98JitStats(core);
          if (jitStats) {
            post({ type: "pc98-jit-stats", stats: jitStats });
          }
        } else {
          post(result.response);
        }
      }
      break;
    }

    case "set-pc98-telemetry-active": {
      pc98TelemetryActive = Boolean(msg.active);
      if (pc98TelemetryActive && core?.descriptor.slug === "pc98") {
        const cowStats = queryPc98CowStats(core);
        if (cowStats) {
          post({ type: "pc98-cow-stats", stats: cowStats });
        }
        const dosCow = queryDosCowStats(core);
        if (dosCow) {
          post({ type: "dos-cow-stats", stats: dosCow });
        }
        const fmtownsCow = queryFmTownsCowStats(core);
        if (fmtownsCow) {
          post({ type: "fmtowns-cow-stats", stats: fmtownsCow });
        }
        const jitStats = queryPc98JitStats(core);
        if (jitStats) {
          post({ type: "pc98-jit-stats", stats: jitStats });
        }
      }
      break;
    }

    case "set-md-region":
    case "set-md-pad-mode":
    case "set-md-video-options": {
      if (!core) return;
      const result = dispatchMdControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-sms-profile":
    case "set-sms-video-options": {
      if (!core) return;
      const result = dispatchSmsControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-n64-config":
    case "set-n64-region":
    case "set-n64-rsp-mode":
    case "set-n64-rdp-mode":
    case "set-n64-expansion-pak":
    case "set-n64-video-options":
    case "set-n64-controller-pak": {
      if (msg.type === "set-n64-video-options") {
        activeScale3d = (Math.max(1, Math.min(4, msg.options.internalScale | 0)) as N643dScale);
      } else if (msg.type === "set-n64-config") {
        activeScale3d = (Math.max(
          1,
          Math.min(4, msg.config.videoOptions.internalScale | 0),
        ) as N643dScale);
      }
      if (!core) return;
      const result = dispatchN64ControlMessage(core, msg);
      if (result.scale3d !== undefined) {
        activeScale3d = result.scale3d;
      }
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-dc-config":
    case "set-dc-region":
    case "set-dc-cable":
    case "set-dc-video-options":
    case "set-dc-maple-port": {
      if (msg.type === "set-dc-video-options") {
        activeScale3d = (Math.max(1, Math.min(4, msg.options.internalScale | 0)) as Dc3dScale);
      } else if (msg.type === "set-dc-config") {
        activeScale3d = (Math.max(
          1,
          Math.min(4, msg.config.videoOptions.internalScale | 0),
        ) as Dc3dScale);
      }
      if (!core) return;
      const result = dispatchDcControlMessage(core, msg);
      if (result.scale3d !== undefined) {
        activeScale3d = result.scale3d;
      }
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "dc-swap-disc": {
      if (!core) return;
      try {
        if (msg.pinnedKey) {
          const syncHandle = await opfsStore.openPinnedSyncHandle(msg.pinnedKey);
          if (syncHandle) {
            const dev = new OpfsSyncHandleBlockDevice(msg.name, syncHandle, false);
            const swapped = swapDcDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "dc-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
            break;
          }
        }
        if (msg.file) {
          const strategy = selectMediaBackingStrategy(msg.file.size);
          if (strategy === "memory") {
            const bytes = new Uint8Array(await msg.file.arrayBuffer());
            const swapped = swapDcDiscBytes(core, blockStorage, msg.name, bytes);
            activeMediaBacking = swapped.backing;
            post({
              type: "dc-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          } else {
            const dev = new FileReaderSyncBlockDevice(msg.name, msg.file);
            const swapped = swapDcDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "dc-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          }
        } else if (msg.bytes) {
          const swapped = swapDcDiscBytes(core, blockStorage, msg.name, msg.bytes);
          activeMediaBacking = swapped.backing;
          post({
            type: "dc-disc-swapped",
            name: swapped.name,
            backing: swapped.backing,
            byteLength: swapped.byteLength,
          });
        }
      } catch (err) {
        if (isOpfsLockError(err)) {
          post({
            type: "opfs-lock-error",
            resourceKey: `pinned/${msg.pinnedKey ?? msg.name}`,
            reason: "OPFS SyncAccessHandle locked by another tab (NoModificationAllowedError).",
          });
        } else {
          post({
            type: "error",
            message: `GD-ROM disc swap failed: ${err instanceof Error ? err.message : String(err)}`,
          });
        }
      }
      break;
    }

    case "mount-dc-gdi": {
      if (!core) return;
      try {
        const result = await mountDcGdiBundleAsync(core, msg.gdiName, msg.gdiText, msg.tracks);
        if (!result.ok) {
          post({
            type: result.supported ? "error" : "notice",
            ...(result.supported ? {} : { severity: "warn" as const }),
            message:
              result.error ?? `Failed to mount multi-track .gdi '${msg.gdiName}'.`,
          } as WorkerToMainMessage);
          break;
        }
        activeMediaBacking = "memory";
        if (!msg.swap) {
          rewindBuffer.clear();
        }
        if (msg.swap) {
          post({
            type: "dc-disc-swapped",
            name: msg.gdiName,
            backing: "memory",
            byteLength: result.totalBytes,
          });
        } else {
          post({
            type: "notice",
            severity: "info",
            message: `Mounted multi-track GD-ROM '${msg.gdiName}' (${result.tracksMounted} track${result.tracksMounted === 1 ? "" : "s"} · ${(result.totalBytes / (1024 * 1024)).toFixed(1)} MiB).`,
          });
        }
      } catch (err) {
        post({
          type: "error",
          message: `Failed to mount multi-track .gdi '${msg.gdiName}': ${err instanceof Error ? err.message : String(err)}`,
        });
      }
      break;
    }

    case "set-saturn-config":
    case "set-saturn-region":
    case "set-saturn-cart-slot":
    case "set-saturn-pad-mode":
    case "set-saturn-video-options":
    case "set-saturn-wasm-jit": {
      if (msg.type === "set-saturn-video-options") {
        activeScale3d = (Math.max(1, Math.min(4, msg.options.internalScale | 0)) as Saturn3dScale);
      } else if (msg.type === "set-saturn-config") {
        activeScale3d = (Math.max(
          1,
          Math.min(4, msg.config.videoOptions.internalScale | 0),
        ) as Saturn3dScale);
      }
      if (!core) return;
      const result = dispatchSaturnControlMessage(core, msg);
      if (result.scale3d !== undefined) {
        activeScale3d = result.scale3d;
      }
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "saturn-swap-disc": {
      if (!core) return;
      try {
        if (msg.pinnedKey) {
          const syncHandle = await opfsStore.openPinnedSyncHandle(msg.pinnedKey);
          if (syncHandle) {
            const dev = new OpfsSyncHandleBlockDevice(msg.name, syncHandle, false);
            const swapped = swapSaturnDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "saturn-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
            break;
          }
        }
        if (msg.file) {
          const strategy = selectMediaBackingStrategy(msg.file.size);
          if (strategy === "memory") {
            const bytes = new Uint8Array(await msg.file.arrayBuffer());
            const swapped = swapSaturnDiscBytes(core, blockStorage, msg.name, bytes);
            activeMediaBacking = swapped.backing;
            post({
              type: "saturn-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          } else {
            const dev = new FileReaderSyncBlockDevice(msg.name, msg.file);
            const swapped = swapSaturnDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "saturn-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          }
        } else if (msg.bytes) {
          const swapped = swapSaturnDiscBytes(core, blockStorage, msg.name, msg.bytes);
          activeMediaBacking = swapped.backing;
          post({
            type: "saturn-disc-swapped",
            name: swapped.name,
            backing: swapped.backing,
            byteLength: swapped.byteLength,
          });
        }
      } catch (err) {
        if (isOpfsLockError(err)) {
          post({
            type: "opfs-lock-error",
            resourceKey: `pinned/${msg.pinnedKey ?? msg.name}`,
            reason: "OPFS SyncAccessHandle locked by another tab (NoModificationAllowedError).",
          });
        } else {
          post({
            type: "error",
            message: `Saturn CD-ROM disc swap failed: ${err instanceof Error ? err.message : String(err)}`,
          });
        }
      }
      break;
    }

    case "mount-saturn-cue": {
      if (!core) return;
      try {
        const result = await mountSaturnCueBundleAsync(core, msg.cueName, msg.cueText, msg.tracks);
        if (!result.ok) {
          post({
            type: result.supported ? "error" : "notice",
            ...(result.supported ? {} : { severity: "warn" as const }),
            message:
              result.error ?? `Failed to mount multi-track .cue '${msg.cueName}'.`,
          } as WorkerToMainMessage);
          break;
        }
        activeMediaBacking = "memory";
        if (!msg.swap) {
          rewindBuffer.clear();
        }
        if (msg.swap) {
          post({
            type: "saturn-disc-swapped",
            name: msg.cueName,
            backing: "memory",
            byteLength: result.totalBytes,
          });
        } else {
          post({
            type: "notice",
            severity: "info",
            message: `Mounted multi-track Saturn CD-ROM '${msg.cueName}' (${result.tracksMounted} track${result.tracksMounted === 1 ? "" : "s"} · ${(result.totalBytes / (1024 * 1024)).toFixed(1)} MiB).`,
          });
        }
      } catch (err) {
        post({
          type: "error",
          message: `Failed to mount multi-track .cue '${msg.cueName}': ${err instanceof Error ? err.message : String(err)}`,
        });
      }
      break;
    }

    case "set-32x-config":
    case "set-32x-region":
    case "set-32x-pad-mode":
    case "set-32x-video-options":
    case "set-32x-wasm-jit": {
      if (!core) return;
      const result = dispatchSega32xControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-neogeo-config":
    case "set-neogeo-machine-mode":
    case "set-neogeo-region":
    case "set-neogeo-video-options":
    case "set-neogeo-bios-mode":
    case "set-neogeo-dip-switches": {
      if (!core) return;
      const result = dispatchNeoGeoControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-cps-config":
    case "set-cps-board":
    case "set-cps-rotation":
    case "set-cps-players":
    case "set-cps-region":
    case "set-cps-qsound-echo":
    case "set-cps-dips": {
      if (!core) return;
      const result = dispatchCpsControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-ws-config":
    case "set-ws-model":
    case "set-ws-orientation":
    case "set-ws-video-options":
    case "set-ws-mono-palette": {
      if (!core) return;
      const result = dispatchWsControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-ngp-config":
    case "set-ngp-model":
    case "set-ngp-language":
    case "set-ngp-video-options":
    case "set-ngp-bios-mode": {
      if (!core) return;
      const result = dispatchNgpControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-vb-config":
    case "set-vb-stereo-mode":
    case "set-vb-eye-select":
    case "set-vb-anaglyph-ghosting":
    case "set-vb-parallax-scale": {
      if (!core) return;
      const result = dispatchVbControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        post(result.response);
      }
      break;
    }

    case "set-dos-config":
    case "set-dos-profile":
    case "set-dos-video-options":
    case "set-dos-wasm-jit":
    case "dos-import-cow-overlay":
    case "dos-reset-cow-overlay": {
      if (!core) return;
      const result = dispatchDosControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        if (result.response.type === "dos-config-updated") {
          post({ ...result.response, rewindStats: getRewindStats() });
        } else {
          post(result.response);
        }
        if (
          result.response.type === "dos-config-updated" ||
          result.response.type === "dos-wasm-jit-updated"
        ) {
          const jitStats = queryDosJitStats(core);
          if (jitStats) {
            post({ type: "dos-jit-stats", stats: jitStats });
          }
        }
      }
      break;
    }

    case "set-dos-telemetry-active": {
      dosTelemetryActive = Boolean(msg.active);
      if (dosTelemetryActive && core?.descriptor.slug === "dos") {
        const cowStats = queryDosCowStats(core);
        if (cowStats) {
          post({ type: "dos-cow-stats", stats: cowStats });
        }
        const jitStats = queryDosJitStats(core);
        if (jitStats) {
          post({ type: "dos-jit-stats", stats: jitStats });
        }
      }
      break;
    }

    case "dos-swap-disc": {
      if (!core) return;
      try {
        if (msg.pinnedKey) {
          const syncHandle = await opfsStore.openPinnedSyncHandle(msg.pinnedKey);
          if (syncHandle) {
            const dev = new OpfsSyncHandleBlockDevice(msg.name, syncHandle, false);
            const swapped = swapDosDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "dos-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
            break;
          }
        }
        if (msg.file) {
          const strategy = selectMediaBackingStrategy(msg.file.size);
          if (strategy === "memory") {
            const bytes = new Uint8Array(await msg.file.arrayBuffer());
            const swapped = swapDosDiscBytes(core, blockStorage, msg.name, bytes);
            activeMediaBacking = swapped.backing;
            post({
              type: "dos-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          } else {
            const dev = new FileReaderSyncBlockDevice(msg.name, msg.file);
            const swapped = swapDosDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "dos-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          }
        } else if (msg.bytes) {
          const swapped = swapDosDiscBytes(core, blockStorage, msg.name, msg.bytes);
          activeMediaBacking = swapped.backing;
          post({
            type: "dos-disc-swapped",
            name: swapped.name,
            backing: swapped.backing,
            byteLength: swapped.byteLength,
          });
        }
      } catch (err) {
        if (isOpfsLockError(err)) {
          post({
            type: "opfs-lock-error",
            resourceKey: `pinned/${msg.pinnedKey ?? msg.name}`,
            reason: "OPFS SyncAccessHandle locked by another tab (NoModificationAllowedError).",
          });
        } else {
          post({
            type: "error",
            message: `DOS CD-ROM disc swap failed: ${err instanceof Error ? err.message : String(err)}`,
          });
        }
      }
      break;
    }

    case "mount-dos-cue": {
      if (!core) return;
      try {
        const result = await mountDosCueBundleAsync(
          core,
          msg.cueName,
          msg.cueText,
          msg.tracks,
          Boolean(msg.swap),
        );
        if (!result.ok) {
          post({
            type: result.supported ? "error" : "notice",
            ...(result.supported ? {} : { severity: "warn" as const }),
            message: result.error ?? `Failed to mount DOS multi-track .cue '${msg.cueName}'.`,
          } as WorkerToMainMessage);
          break;
        }
        activeMediaBacking = "memory";
        if (!msg.swap) {
          rewindBuffer.clear();
        }
        if (msg.swap) {
          post({
            type: "dos-disc-swapped",
            name: msg.cueName,
            backing: "memory",
            byteLength: result.totalBytes,
          });
        } else {
          post({
            type: "notice",
            severity: "info",
            message: `Mounted DOS CD-ROM '${msg.cueName}' (${result.tracksMounted} track${result.tracksMounted === 1 ? "" : "s"} · ${(result.totalBytes / (1024 * 1024)).toFixed(1)} MiB).`,
          });
        }
      } catch (err) {
        post({
          type: "error",
          message: `Failed to mount DOS multi-track .cue '${msg.cueName}': ${err instanceof Error ? err.message : String(err)}`,
        });
      }
      break;
    }

    case "set-fmtowns-config":
    case "set-fmtowns-profile":
    case "set-fmtowns-video-options":
    case "set-fmtowns-wasm-jit":
    case "fmtowns-import-cow-overlay":
    case "fmtowns-reset-cow-overlay": {
      if (!core) return;
      const result = dispatchFmTownsControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        if (result.response.type === "fmtowns-config-updated") {
          post({ ...result.response, rewindStats: getRewindStats() });
        } else {
          post(result.response);
        }
        if (
          result.response.type === "fmtowns-config-updated" ||
          result.response.type === "fmtowns-wasm-jit-updated"
        ) {
          const jitStats = queryFmTownsJitStats(core);
          if (jitStats) {
            post({ type: "fmtowns-jit-stats", stats: jitStats });
          }
        }
      }
      break;
    }

    case "set-fmtowns-telemetry-active": {
      fmtownsTelemetryActive = Boolean(msg.active);
      if (fmtownsTelemetryActive && core?.descriptor.slug === "fmtowns") {
        const cowStats = queryFmTownsCowStats(core);
        if (cowStats) {
          post({ type: "fmtowns-cow-stats", stats: cowStats });
        }
        const jitStats = queryFmTownsJitStats(core);
        if (jitStats) {
          post({ type: "fmtowns-jit-stats", stats: jitStats });
        }
      }
      break;
    }

    case "fmtowns-swap-disc": {
      if (!core) return;
      try {
        if (msg.pinnedKey) {
          const syncHandle = await opfsStore.openPinnedSyncHandle(msg.pinnedKey);
          if (syncHandle) {
            const dev = new OpfsSyncHandleBlockDevice(msg.name, syncHandle, false);
            const swapped = swapFmTownsDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "fmtowns-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
            break;
          }
        }
        if (msg.file) {
          const strategy = selectMediaBackingStrategy(msg.file.size);
          if (strategy === "memory") {
            const bytes = new Uint8Array(await msg.file.arrayBuffer());
            const swapped = swapFmTownsDiscBytes(core, blockStorage, msg.name, bytes);
            activeMediaBacking = swapped.backing;
            post({
              type: "fmtowns-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          } else {
            const dev = new FileReaderSyncBlockDevice(msg.name, msg.file);
            const swapped = swapFmTownsDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "fmtowns-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          }
        } else if (msg.bytes) {
          const swapped = swapFmTownsDiscBytes(core, blockStorage, msg.name, msg.bytes);
          activeMediaBacking = swapped.backing;
          post({
            type: "fmtowns-disc-swapped",
            name: swapped.name,
            backing: swapped.backing,
            byteLength: swapped.byteLength,
          });
        }
      } catch (err) {
        if (isOpfsLockError(err)) {
          post({
            type: "opfs-lock-error",
            resourceKey: `pinned/${msg.pinnedKey ?? msg.name}`,
            reason: "OPFS SyncAccessHandle locked by another tab (NoModificationAllowedError).",
          });
        } else {
          post({
            type: "error",
            message: `FM Towns CD-ROM disc swap failed: ${err instanceof Error ? err.message : String(err)}`,
          });
        }
      }
      break;
    }

    case "mount-fmtowns-cue": {
      if (!core) return;
      try {
        const result = await mountFmTownsCueBundleAsync(
          core,
          msg.cueName,
          msg.cueText,
          msg.tracks,
          Boolean(msg.swap),
        );
        if (!result.ok) {
          post({
            type: result.supported ? "error" : "notice",
            ...(result.supported ? {} : { severity: "warn" as const }),
            message: result.error ?? `Failed to mount FM Towns multi-track .cue '${msg.cueName}'.`,
          } as WorkerToMainMessage);
          break;
        }
        activeMediaBacking = "memory";
        if (!msg.swap) {
          rewindBuffer.clear();
        }
        if (msg.swap) {
          post({
            type: "fmtowns-disc-swapped",
            name: msg.cueName,
            backing: "memory",
            byteLength: result.totalBytes,
          });
        } else {
          post({
            type: "notice",
            severity: "info",
            message: `Mounted FM Towns CD-ROM '${msg.cueName}' (${result.tracksMounted} track${result.tracksMounted === 1 ? "" : "s"} · ${(result.totalBytes / (1024 * 1024)).toFixed(1)} MiB).`,
          });
        }
      } catch (err) {
        post({
          type: "error",
          message: `Failed to mount FM Towns multi-track .cue '${msg.cueName}': ${err instanceof Error ? err.message : String(err)}`,
        });
      }
      break;
    }

    case "set-mcd-config":
    case "set-mcd-region":
    case "set-mcd-pad-mode":
    case "set-mcd-video-options":
    case "set-mcd-bram-cart-enabled": {
      if (!core) return;
      const result = dispatchMcdControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        if (
          result.response.type === "mcd-config-updated" ||
          result.response.type === "mcd-region-updated" ||
          result.response.type === "mcd-pad-mode-updated" ||
          result.response.type === "mcd-video-options-updated" ||
          result.response.type === "mcd-bram-cart-updated"
        ) {
          post({ ...result.response, rewindStats: getRewindStats() });
        } else {
          post(result.response);
        }
      }
      break;
    }

    case "mcd-swap-disc": {
      if (!core) return;
      try {
        if (msg.pinnedKey) {
          const syncHandle = await opfsStore.openPinnedSyncHandle(msg.pinnedKey);
          if (syncHandle) {
            const dev = new OpfsSyncHandleBlockDevice(msg.name, syncHandle, false);
            const swapped = swapMcdDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "mcd-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
            break;
          }
        }
        if (msg.file) {
          const strategy = selectMediaBackingStrategy(msg.file.size);
          if (strategy === "memory") {
            const bytes = new Uint8Array(await msg.file.arrayBuffer());
            const swapped = swapMcdDiscBytes(core, blockStorage, msg.name, bytes);
            activeMediaBacking = swapped.backing;
            post({
              type: "mcd-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          } else {
            const dev = new FileReaderSyncBlockDevice(msg.name, msg.file);
            const swapped = swapMcdDiscDevice(core, blockStorage, msg.name, dev);
            activeMediaBacking = swapped.backing;
            post({
              type: "mcd-disc-swapped",
              name: swapped.name,
              backing: swapped.backing,
              byteLength: swapped.byteLength,
            });
          }
        } else if (msg.bytes) {
          const swapped = swapMcdDiscBytes(core, blockStorage, msg.name, msg.bytes);
          activeMediaBacking = swapped.backing;
          post({
            type: "mcd-disc-swapped",
            name: swapped.name,
            backing: swapped.backing,
            byteLength: swapped.byteLength,
          });
        }
      } catch (err) {
        if (isOpfsLockError(err)) {
          post({
            type: "opfs-lock-error",
            resourceKey: `pinned/${msg.pinnedKey ?? msg.name}`,
            reason: "OPFS SyncAccessHandle locked by another tab (NoModificationAllowedError).",
          });
        } else {
          post({
            type: "error",
            message: `Mega-CD disc swap failed: ${err instanceof Error ? err.message : String(err)}`,
          });
        }
      }
      break;
    }

    case "mount-mcd-cue": {
      if (!core) return;
      try {
        const result = await mountMcdCueBundleAsync(
          core,
          msg.cueName,
          msg.cueText,
          msg.tracks,
          Boolean(msg.swap),
        );
        if (!result.ok) {
          post({
            type: result.supported ? "error" : "notice",
            ...(result.supported ? {} : { severity: "warn" as const }),
            message: result.error ?? `Failed to mount Mega-CD multi-track .cue '${msg.cueName}'.`,
          } as WorkerToMainMessage);
          break;
        }
        activeMediaBacking = "memory";
        if (!msg.swap) {
          rewindBuffer.clear();
        }
        if (msg.swap) {
          post({
            type: "mcd-disc-swapped",
            name: msg.cueName,
            backing: "memory",
            byteLength: result.totalBytes,
          });
        } else {
          post({
            type: "notice",
            severity: "info",
            message: `Mounted Mega-CD disc '${msg.cueName}' (${result.tracksMounted} track${result.tracksMounted === 1 ? "" : "s"} · ${(result.totalBytes / (1024 * 1024)).toFixed(1)} MiB).`,
          });
        }
      } catch (err) {
        post({
          type: "error",
          message: `Failed to mount Mega-CD multi-track .cue '${msg.cueName}': ${err instanceof Error ? err.message : String(err)}`,
        });
      }
      break;
    }

    case "set-c64-config":
    case "set-c64-region":
    case "set-c64-sid":
    case "set-c64-video-options":
    case "set-c64-joy-swap":
    case "set-c64-mouse-1351":
    case "set-c64-true-drive-1541": {
      if (!core) return;
      const result = dispatchC64ControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        if (
          result.response.type === "c64-config-updated" ||
          result.response.type === "c64-region-updated" ||
          result.response.type === "c64-sid-updated" ||
          result.response.type === "c64-video-options-updated" ||
          result.response.type === "c64-joy-swap-updated" ||
          result.response.type === "c64-mouse-1351-updated" ||
          result.response.type === "c64-true-drive-1541-updated"
        ) {
          post({ ...result.response, rewindStats: getRewindStats() });
        } else {
          post(result.response);
        }
      }
      break;
    }

    case "set-amiga-config":
    case "set-amiga-model":
    case "set-amiga-region":
    case "set-amiga-video-options":
    case "set-amiga-audio-options":
    case "set-amiga-floppy-turbo":
    case "set-amiga-cd32-pad":
    case "amiga-import-cow-overlay":
    case "amiga-reset-cow-overlay": {
      if (!core) return;
      const result = dispatchAmigaControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
        ramSearcher.reset();
        lastRamSearchRegionId = undefined;
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        if (
          result.response.type === "amiga-config-updated" ||
          result.response.type === "amiga-region-updated" ||
          result.response.type === "amiga-video-options-updated" ||
          result.response.type === "amiga-audio-options-updated" ||
          result.response.type === "amiga-floppy-turbo-updated" ||
          result.response.type === "amiga-cd32-pad-updated" ||
          result.response.type === "amiga-cow-stats"
        ) {
          post({ ...result.response, rewindStats: getRewindStats() });
        } else {
          post(result.response);
        }
      }
      break;
    }

    case "set-amiga-telemetry-active": {
      amigaTelemetryActive = Boolean(msg.active);
      if (amigaTelemetryActive && core?.descriptor.slug === "amiga") {
        const cowStats = queryAmigaCowStats(core);
        if (cowStats) {
          post({ type: "amiga-cow-stats", stats: cowStats, rewindStats: getRewindStats() });
        }
      }
      break;
    }

    case "set-coleco-config":
    case "set-coleco-region":
    case "set-coleco-sgm":
    case "set-coleco-video-options":
    case "set-coleco-bios-mode":
    case "set-coleco-controller": {
      if (!core) return;
      const result = dispatchColecoControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        if (
          result.response.type === "coleco-config-updated" ||
          result.response.type === "coleco-region-updated" ||
          result.response.type === "coleco-sgm-updated" ||
          result.response.type === "coleco-video-options-updated" ||
          result.response.type === "coleco-bios-mode-updated" ||
          result.response.type === "coleco-controller-updated"
        ) {
          post({ ...result.response, rewindStats: getRewindStats() });
        } else {
          post(result.response);
        }
      }
      break;
    }

    case "set-atari-config":
    case "set-atari-model":
    case "set-atari-region":
    case "set-atari-video-options":
    case "set-atari-controller":
    case "set-atari-pokey":
    case "set-atari-hsc-enabled": {
      if (!core) return;
      const result = dispatchAtariControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        if (
          result.response.type === "atari-config-updated" ||
          result.response.type === "atari-model-updated" ||
          result.response.type === "atari-region-updated" ||
          result.response.type === "atari-video-options-updated" ||
          result.response.type === "atari-controller-updated" ||
          result.response.type === "atari-pokey-updated" ||
          result.response.type === "atari-hsc-enabled-updated"
        ) {
          post({ ...result.response, rewindStats: getRewindStats() });
        } else {
          post(result.response);
        }
      }
      break;
    }

    case "set-lynx-config":
    case "set-lynx-model":
    case "set-lynx-orientation":
    case "set-lynx-video-options":
    case "set-lynx-bios-mode": {
      if (!core) return;
      const result = dispatchLynxControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        if (
          result.response.type === "lynx-config-updated" ||
          result.response.type === "lynx-model-updated" ||
          result.response.type === "lynx-orientation-updated" ||
          result.response.type === "lynx-video-options-updated" ||
          result.response.type === "lynx-bios-mode-updated"
        ) {
          post({ ...result.response, rewindStats: getRewindStats() });
        } else {
          post(result.response);
        }
      }
      break;
    }

    case "set-x68k-profile":
    case "set-x68k-ram-mb":
    case "set-x68k-video-options":
    case "x68k-import-cow-overlay":
    case "x68k-export-cow-overlay":
    case "x68k-reset-cow-overlay": {
      if (!core) return;
      const result = dispatchX68kControlMessage(core, msg);
      if (result.clearRewind) {
        rewindBuffer.clear();
      }
      if (result.recommendedRewindStride !== undefined) {
        if (core.handlesNativeRewind && core.setRewindConfig && core.getRewindStats) {
          const st = core.getRewindStats();
          if (st.stride !== result.recommendedRewindStride) {
            core.setRewindConfig(
              st.enabled,
              Math.max(1, Math.round(st.maxBytes / (1024 * 1024))),
              result.recommendedRewindStride,
            );
          }
        } else {
          rewindBuffer.setStride(result.recommendedRewindStride);
        }
      }
      if (result.response) {
        post(result.response, result.transfer);
      }
      break;
    }

    case "cassette-control": {
      if (!core || !core.cassetteControl) return;
      const status = core.cassetteControl(msg.action, msg.blockIndex);
      post({ type: "cassette-status", status });
      break;
    }

    case "flush-media-slot": {
      const dev = blockStorage.get(msg.slotId);
      const isCowHdd =
        (core?.descriptor.slug === "pc98" && msg.slotId === PC98_MEDIA_SLOT.HDD0) ||
        (core?.descriptor.slug === "dos" && msg.slotId === DOS_MEDIA_SLOT.HDD_C) ||
        (core?.descriptor.slug === "fmtowns" && msg.slotId === FMTOWNS_MEDIA_SLOT.HDD0) ||
        (core?.descriptor.slug === "amiga" && msg.slotId === AMIGA_MEDIA_SLOT.HDF0);
      let bytes: Uint8Array | null;
      if (isCowHdd) {
        // Never duplicate immutable base HDD image into OPFS; export sparse WCOV overlay only.
        bytes = core?.exportCowOverlay?.(msg.slotId) ?? null;
      } else {
        dev?.flushSync();
        bytes = core?.getMediaBytes?.(msg.slotId) ?? null;
        if (!bytes && dev && dev.byteLength > 0) {
          const buf = new Uint8Array(dev.byteLength);
          const read = dev.readSync(0, buf);
          bytes = read > 0 ? buf.subarray(0, read) : null;
        }
      }
      if (bytes && bytes.byteLength > 0) {
        const copy = new Uint8Array(bytes);
        post(
          {
            type: "media-slot-data",
            reqId: msg.reqId,
            slotId: msg.slotId,
            reason: msg.reason,
            bytes: copy,
          },
          [copy.buffer],
        );
      } else {
        post({
          type: "media-slot-data",
          reqId: msg.reqId,
          slotId: msg.slotId,
          reason: msg.reason,
          bytes: null,
        });
      }
      break;
    }

    case "reset": {
      core?.reset(msg.kind);
      rewindBuffer.clear();
      pc98TelemetryStepCounter = 0;
      dosTelemetryStepCounter = 0;
      fmtownsTelemetryStepCounter = 0;
      amigaTelemetryStepCounter = 0;
      sabAudio?.clear();
      if (audioPort) {
        audioPort.postMessage({ type: "clear" });
        portAudioFillFrames = 0;
      }
      break;
    }

    case "step": {
      if (!core) {
        post({ type: "step-skipped" });
        return;
      }
      if (transportMode === "sab" && sabInput) {
        sabInput.read(scratchInput);
      } else if (msg.inputBytes) {
        scratchInput.set(msg.inputBytes.subarray(0, INPUT_FRAME_BYTES));
      }

      const steps = Math.max(1, Math.min(8, msg.steps | 0));
      let lastStats = null;
      let audioFillPct = 0;

      for (let i = 0; i < steps; i++) {
        let frameInput: Uint8Array = scratchInput;
        if (movieMode === "playing" && playbackMovie) {
          const next = playbackMovie.frames[playbackCursor];
          if (next) {
            frameInput = next;
            playbackCursor++;
          } else {
            movieMode = "idle";
            post({
              type: "notice",
              severity: "info",
              message: "WMOV movie playback completed.",
            });
          }
        } else if (movieMode === "recording") {
          recordedFrames.push(new Uint8Array(scratchInput));
        }

        const skipVideo = i < msg.skipVideoSteps;
        lastStats = core.runFrame(frameInput, skipVideo);

        const audio = core.getAudioSamples();
        audioFillPct = pushAudioToTransport(audio, msg.muteAudio);

        // When backed by WasmHybridCore (`crates/core/wasm-abi`), Rust handles Dirty-Page XOR + lz4
        // rewind natively inside `run_frame()` with zero WASM->JS heap allocation.
        if (
          !core.handlesNativeRewind &&
          rewindBuffer.getStats().enabled &&
          core.descriptor.supportsSaveState
        ) {
          try {
            rewindBuffer.push(core.saveState());
          } catch {
            // Skip rewind capture if core doesn't support saveState yet
          }
        }
      }

      if (!lastStats) {
        post({ type: "step-skipped", rewindStats: getRewindStats() });
        return;
      }

      const presented = presentActiveCoreFrame(lastStats.frameIndex);

      // Query per-slot dirty media flags BEFORE consumeBatteryDirty() calls flush_persistent_storage()
      // so per-drive FDC dirty flags (e.g. pc88_media_slot_dirty) are not wiped before inspection.
      const dirtyMediaSlots = core.consumeDirtyMediaSlots?.() ?? [];
      const batteryDirty = core.consumeBatteryDirty();
      const pspUtilityDialog = pollCorePspUtilityDialog(core) ?? undefined;
      let pc98CowStats = undefined;
      let pc98JitStats = undefined;
      let dosCowStats = undefined;
      let dosJitStats = undefined;
      let fmtownsCowStats = undefined;
      let fmtownsJitStats = undefined;
      let amigaCowStats = undefined;
      if (core.descriptor.slug === "pc98") {
        pc98TelemetryStepCounter++;
        const { pollCow, pollJit } = shouldPollPc98FrameTelemetry(
          pc98TelemetryStepCounter,
          dirtyMediaSlots.includes(PC98_MEDIA_SLOT.HDD0),
          pc98TelemetryActive,
        );
        if (pollCow) {
          pc98CowStats = queryPc98CowStats(core);
        }
        if (pollJit) {
          pc98JitStats = queryPc98JitStats(core);
        }
      } else if (core.descriptor.slug === "dos") {
        dosTelemetryStepCounter++;
        const { pollCow, pollJit } = shouldPollDosFrameTelemetry(
          dosTelemetryStepCounter,
          dirtyMediaSlots.includes(DOS_MEDIA_SLOT.HDD_C),
          dosTelemetryActive,
        );
        if (pollCow) {
          dosCowStats = queryDosCowStats(core);
        }
        if (pollJit) {
          dosJitStats = queryDosJitStats(core);
        }
      } else if (core.descriptor.slug === "fmtowns") {
        fmtownsTelemetryStepCounter++;
        const { pollCow, pollJit } = shouldPollFmTownsFrameTelemetry(
          fmtownsTelemetryStepCounter,
          dirtyMediaSlots.includes(FMTOWNS_MEDIA_SLOT.HDD0),
          fmtownsTelemetryActive,
        );
        if (pollCow) {
          fmtownsCowStats = queryFmTownsCowStats(core);
        }
        if (pollJit) {
          fmtownsJitStats = queryFmTownsJitStats(core);
        }
      } else if (core.descriptor.slug === "amiga") {
        amigaTelemetryStepCounter++;
        const { pollCow } = shouldPollAmigaFrameTelemetry(
          amigaTelemetryStepCounter,
          dirtyMediaSlots.includes(AMIGA_MEDIA_SLOT.HDF0),
          amigaTelemetryActive,
        );
        if (pollCow) {
          amigaCowStats = queryAmigaCowStats(core);
        }
      }
      post(
        {
          type: "frame-done",
          stats: lastStats,
          rumble: lastStats.rumble,
          gpuMs: presented.gpuMs,
          rendererBackend: renderer ? renderer.kind : "main-thread",
          audioFillPct,
          drcRatio,
          rewindStats: getRewindStats(),
          movieStats: getMovieStats(),
          batteryDirty,
          dirtyMediaSlots: dirtyMediaSlots.length > 0 ? dirtyMediaSlots : undefined,
          x68kCowStats: getX68kCowStats(core),
          cassetteStatus: core.getCassetteStatus?.(),
          mediaBacking: activeMediaBacking,
          videoWidth: presented.videoWidth,
          videoHeight: presented.videoHeight,
          framePixels: presented.framePixels,
          frameWidth: presented.frameWidth,
          frameHeight: presented.frameHeight,
          frameInterlacedField: presented.frameInterlacedField,
          frame1Pixels: presented.frame1Pixels,
          frame1Width: presented.frame1Width,
          frame1Height: presented.frame1Height,
          frame1TouchCapable: presented.frame1TouchCapable,
          gpuCmdBytes: presented.gpuCmdBytes,
          nds3dScale: presented.nds3dScale,
          psp3dScale: core.descriptor.slug === "psp" ? (activeScale3d as Psp3dScale) : undefined,
          psx3dScale: core.descriptor.slug === "psx" ? (activeScale3d as Psx3dScale) : undefined,
          n643dScale: core.descriptor.slug === "n64" ? (activeScale3d as N643dScale) : undefined,
          dc3dScale: core.descriptor.slug === "dc" ? (activeScale3d as Dc3dScale) : undefined,
          saturn3dScale: core.descriptor.slug === "saturn" ? (activeScale3d as Saturn3dScale) : undefined,
          pspUtilityDialog,
          pc98CowStats,
          pc98JitStats,
          dosCowStats,
          dosJitStats,
          fmtownsCowStats,
          fmtownsJitStats,
          amigaCowStats,
        },
        presented.transfer.length > 0 ? presented.transfer : undefined,
      );
      break;
    }

    case "rewind-step": {
      if (!core) {
        post({ type: "step-skipped" });
        return;
      }
      const outcome = executeCoreRewindStep(core, rewindBuffer, msg.steps);
      if (!outcome.ok) {
        post({ type: "step-skipped", rewindStats: getRewindStats() });
        if (outcome.error) {
          post({
            type: "notice",
            severity: "warn",
            message: `Rewind restore failed: ${outcome.error}`,
          });
        }
        return;
      }

      // Always present and push the refreshed framebuffer immediately to the main thread
      // (both OffscreenCanvas GPU and main-thread Transferable fallback) so holding Rewind
      // updates the canvas smoothly on stride-1 2D and 3D cores alike.
      const landedFrame = outcome.landedFrame;
      const presented = presentActiveCoreFrame(landedFrame);

      const zeroRumble = createZeroRumbleState();
      post(
        {
          type: "frame-done",
          stats: {
            frameIndex: landedFrame,
            cyclesExecuted: 0,
            audioFramesProduced: 0,
            workerMs: 0.1,
            dirtyPagesCount: 0,
            rumble: zeroRumble,
          },
          rumble: zeroRumble,
          gpuMs: presented.gpuMs,
          rendererBackend: renderer ? renderer.kind : "main-thread",
          audioFillPct: 0,
          drcRatio: 1.0,
          rewindStats: getRewindStats(),
          movieStats: getMovieStats(),
          batteryDirty: false,
          videoWidth: presented.videoWidth,
          videoHeight: presented.videoHeight,
          framePixels: presented.framePixels,
          frameWidth: presented.frameWidth,
          frameHeight: presented.frameHeight,
          frameInterlacedField: presented.frameInterlacedField,
          frame1Pixels: presented.frame1Pixels,
          frame1Width: presented.frame1Width,
          frame1Height: presented.frame1Height,
          frame1TouchCapable: presented.frame1TouchCapable,
          gpuCmdBytes: presented.gpuCmdBytes,
          nds3dScale: presented.nds3dScale,
          psp3dScale: core.descriptor.slug === "psp" ? (activeScale3d as Psp3dScale) : undefined,
          psx3dScale: core.descriptor.slug === "psx" ? (activeScale3d as Psx3dScale) : undefined,
          n643dScale: core.descriptor.slug === "n64" ? (activeScale3d as N643dScale) : undefined,
          dc3dScale: core.descriptor.slug === "dc" ? (activeScale3d as Dc3dScale) : undefined,
          saturn3dScale: core.descriptor.slug === "saturn" ? (activeScale3d as Saturn3dScale) : undefined,
        },
        presented.transfer.length > 0 ? presented.transfer : undefined,
      );
      break;
    }

    case "set-calibration": {
      activeScale3d = msg.calibration.scale3d;
      core?.setNds3dScale?.(activeScale3d);
      core?.setPsp3dScale?.(activeScale3d as Psp3dScale);
      if (core?.descriptor.slug === "psx" && core.getPsxVideoOptions && core.setPsxVideoOptions) {
        const cur = core.getPsxVideoOptions();
        if (cur.resolutionScale !== activeScale3d) {
          core.setPsxVideoOptions({ ...cur, resolutionScale: activeScale3d as Psx3dScale });
        }
      } else if (core?.descriptor.slug === "n64" && core.getN64Config && core.setN64VideoOptions) {
        const cur = core.getN64Config().videoOptions;
        if (cur.internalScale !== activeScale3d) {
          core.setN64VideoOptions({ ...cur, internalScale: activeScale3d as N643dScale });
        }
      } else if (core?.descriptor.slug === "dc" && core.getDcConfig && core.setDcVideoOptions) {
        const cur = core.getDcConfig().videoOptions;
        if (cur.internalScale !== activeScale3d) {
          core.setDcVideoOptions({ ...cur, internalScale: activeScale3d as Dc3dScale });
        }
      } else if (
        core?.descriptor.slug === "saturn" &&
        core.getSaturnConfig &&
        core.setSaturnVideoOptions
      ) {
        const cur = core.getSaturnConfig().videoOptions;
        if (cur.internalScale !== activeScale3d) {
          core.setSaturnVideoOptions({ ...cur, internalScale: activeScale3d as Saturn3dScale });
        }
      }
      const effectiveCalibration = resolveRendererCalibration(
        core?.descriptor.slug ?? "nes",
        msg.calibration,
        Boolean(core?.handlesNativeGbColorCorrection),
        Boolean(core?.handlesNativeSmsColorCorrection),
      );
      renderer?.setCalibration(effectiveCalibration);
      break;
    }

    case "set-builtin-shader": {
      if (!renderer) {
        post({
          type: "shader-result",
          result: { ok: true, activeShaderName: msg.shaderId, fellBackToNearest: false },
        });
        return;
      }
      const result = await renderer.setBuiltInShader(msg.shaderId, msg.params);
      post({ type: "shader-result", result });
      break;
    }

    case "set-custom-shader": {
      if (!renderer) {
        post({
          type: "shader-result",
          result: {
            ok: false,
            activeShaderName: "Nearest Integer",
            fellBackToNearest: true,
            warning: "Worker renderer inactive; custom shader applied on main-thread backend.",
          },
        });
        return;
      }
      const result = await renderer.setCustomShader(msg.preset);
      post({ type: "shader-result", result });
      break;
    }

    case "set-palette": {
      core?.setPalette(msg.rgb192);
      break;
    }

    case "resize": {
      renderer?.resize(msg.width, msg.height);
      break;
    }

    case "save-state": {
      if (!core) {
        post({ type: "save-state-result", reqId: msg.reqId, error: "Core not initialized" });
        return;
      }
      try {
        const bytes = core.saveState();
        post({ type: "save-state-result", reqId: msg.reqId, bytes }, [bytes.buffer]);
      } catch (err) {
        post({
          type: "save-state-result",
          reqId: msg.reqId,
          error: err instanceof Error ? err.message : String(err),
        });
      }
      break;
    }

    case "load-state": {
      if (!core) {
        post({ type: "load-state-result", reqId: msg.reqId, ok: false, error: "Core not initialized" });
        return;
      }
      try {
        core.loadState(msg.bytes);
        rewindBuffer.clear();
        post({ type: "load-state-result", reqId: msg.reqId, ok: true });
      } catch (err) {
        post({
          type: "load-state-result",
          reqId: msg.reqId,
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
      break;
    }

    case "set-rewind-config": {
      if (core?.handlesNativeRewind && core.setRewindConfig) {
        rewindBuffer.clear();
        core.setRewindConfig(
          msg.enabled,
          msg.maxMiB,
          msg.stride ?? core.descriptor.defaultRewindStride,
        );
      } else {
        rewindBuffer.setEnabled(msg.enabled);
        rewindBuffer.setMaxMiB(msg.maxMiB);
        if (msg.stride !== undefined) {
          rewindBuffer.setStride(msg.stride);
        }
      }
      break;
    }

    case "sync-cheats": {
      core?.syncCheats(msg.cheats);
      break;
    }

    case "ram-search": {
      if (!core) {
        post({ type: "ram-search-result", reqId: msg.reqId, hits: [], candidateCount: 0 });
        return;
      }
      if (msg.reset || msg.regionId !== lastRamSearchRegionId) {
        ramSearcher.reset();
        lastRamSearchRegionId = msg.regionId;
      }
      const ramSize = core.getRamSize(msg.regionId);
      const ram = ramSize > 0 ? core.readRam(0, ramSize, msg.regionId) : new Uint8Array(0);
      const hits = ramSearcher.search(ram, msg.op, msg.targetValue, 64);
      post({
        type: "ram-search-result",
        reqId: msg.reqId,
        hits,
        candidateCount: ramSearcher.candidateCount,
      });
      break;
    }

    case "ram-write": {
      core?.writeRam(msg.addr, new Uint8Array([msg.value & 0xff]));
      break;
    }

    case "movie-record-start": {
      if (!core) return;
      recordedFrames = [];
      if (msg.includeInitialState && core.descriptor.supportsSaveState) {
        try {
          recordedInitialState = core.saveState();
        } catch {
          recordedInitialState = new Uint8Array(0);
        }
      } else {
        recordedInitialState = new Uint8Array(0);
        core.reset("hard");
      }
      movieMode = "recording";
      post({ type: "notice", severity: "info", message: "Started recording .wmov movie." });
      break;
    }

    case "movie-record-stop": {
      if (!core || movieMode !== "recording") {
        post({ type: "movie-stop-result", reqId: msg.reqId, frameCount: 0, error: "Not recording" });
        return;
      }
      movieMode = "idle";
      const bytes = encodeWmov({
        systemId: core.descriptor.id,
        flags: recordedInitialState.byteLength > 0 ? 1 : 0,
        mediaFingerprint: new Uint8Array(32),
        firmwareFingerprint: new Uint8Array(32),
        cheatHash: new Uint8Array(32),
        initialState: recordedInitialState,
        frames: recordedFrames,
      });
      const count = recordedFrames.length;
      recordedFrames = [];
      recordedInitialState = new Uint8Array(0);
      post({ type: "movie-stop-result", reqId: msg.reqId, bytes, frameCount: count }, [
        bytes.buffer,
      ]);
      break;
    }

    case "movie-play-start": {
      if (!core) return;
      try {
        const movie = decodeWmov(msg.bytes);
        if (movie.systemId !== core.descriptor.id) {
          throw new Error(`Movie system ID (${movie.systemId}) does not match active system (${core.descriptor.id}).`);
        }
        if (movie.initialState.byteLength > 0) {
          core.loadState(movie.initialState);
        } else {
          core.reset("hard");
        }
        playbackMovie = movie;
        playbackCursor = 0;
        movieMode = "playing";
        rewindBuffer.clear();
        post({
          type: "notice",
          severity: "info",
          message: `Playing .wmov movie (${movie.frames.length} frames).`,
        });
      } catch (err) {
        post({
          type: "error",
          message: `Could not play .wmov: ${err instanceof Error ? err.message : String(err)}`,
        });
      }
      break;
    }

    case "movie-play-stop": {
      movieMode = "idle";
      playbackMovie = null;
      playbackCursor = 0;
      break;
    }

    case "load-battery": {
      if (!core) return;
      dispatchSnesControlMessage(core, msg);
      break;
    }

    case "flush-battery": {
      blockStorage.flushAll();
      if (!core) {
        post({ type: "battery-data", reqId: msg.reqId, reason: msg.reason, bytes: null });
        return;
      }
      const result = dispatchSnesControlMessage(core, msg);
      if (result.response) {
        post(result.response, result.transfer);
      }
      break;
    }

    case "set-sample-rate": {
      sampleRate = msg.sampleRate;
      core?.setAudioSampleRate(sampleRate);
      break;
    }
  }
}

let messageQueue: Promise<void> = Promise.resolve();

workerScope.addEventListener("message", (ev: MessageEvent) => {
  const msg = ev.data as MainToWorkerMessage;
  messageQueue = messageQueue
    .then(() => handleMessage(msg))
    .catch((err) => {
      post({
        type: "error",
        message: `Worker unhandled error: ${err instanceof Error ? err.message : String(err)}`,
      });
    });
});
