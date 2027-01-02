// SPDX-License-Identifier: MIT
// Display calibration utilities: PAR (8:7 / 1:1 / 4:3), NES overscan crop,
// MSX & SNES dynamic hi-res (512px) / interlace (424i/448i) aspect preservation + Bob/Weave UV,
// clean-room mathematical NTSC YIQ 64-color palette, and user .pal file parser.

import {
  AMIGA_NTSC_FPS,
  AMIGA_PAL_FPS,
  ATARI_2600_DISPLAY_WIDTH,
  ATARI_2600_NTSC_HEIGHT,
  ATARI_2600_PAL_HEIGHT,
  ATARI_7800_DISPLAY_HEIGHT,
  ATARI_7800_HIGH_WIDTH,
  ATARI_7800_LOW_WIDTH,
  ATARI_NTSC_FPS,
  ATARI_PAL_FPS,
  C64_DISPLAY_ACTIVE_HEIGHT,
  C64_DISPLAY_ACTIVE_WIDTH,
  C64_DISPLAY_NTSC_BORDERS_HEIGHT,
  C64_DISPLAY_NTSC_BORDERS_WIDTH,
  C64_DISPLAY_PAL_BORDERS_HEIGHT,
  C64_DISPLAY_PAL_BORDERS_WIDTH,
  C64_NTSC_FPS,
  C64_PAL_FPS,
  COLECO_DISPLAY_HEIGHT,
  COLECO_DISPLAY_OVERSCAN_HEIGHT,
  COLECO_DISPLAY_OVERSCAN_WIDTH,
  COLECO_DISPLAY_WIDTH,
  COLECO_NTSC_FPS,
  COLECO_PAL_FPS,
  CPS_DISPLAY_HEIGHT,
  CPS_DISPLAY_WIDTH,
  CPS_FPS,
  CPS_TATE_DISPLAY_HEIGHT,
  CPS_TATE_DISPLAY_WIDTH,
  DC_NTSC_FPS,
  DC_PAL_FPS,
  DC_VGA_FPS,
  DOS_FPS_60,
  DOS_FPS_VGA_70,
  FMTOWNS_FPS_NTSC,
  GB_DMG_PALETTE_CLASSIC_OLIVE,
  GB_DMG_PALETTE_POCKET_GRAY,
  LYNX_DISPLAY_HEIGHT,
  LYNX_DISPLAY_WIDTH,
  LYNX_FPS,
  LYNX_TATE_DISPLAY_HEIGHT,
  LYNX_TATE_DISPLAY_WIDTH,
  MCD_NTSC_FPS,
  MCD_PAL_FPS,
  NEOGEO_AES_FPS,
  NEOGEO_DISPLAY_CROPPED_WIDTH,
  NEOGEO_DISPLAY_HEIGHT,
  NEOGEO_DISPLAY_WIDTH,
  NEOGEO_MVS_FPS,
  NGP_DISPLAY_HEIGHT,
  NGP_DISPLAY_WIDTH,
  NGP_FPS,
  SATURN_NTSC_FPS,
  SATURN_PAL_FPS,
  SEGA32X_NTSC_FPS,
  SEGA32X_PAL_FPS,
  VB_DISPLAY_HEIGHT,
  VB_DISPLAY_WIDTH,
  VB_FPS,
  VB_SBS_DISPLAY_HEIGHT,
  VB_SBS_DISPLAY_WIDTH,
  WS_DISPLAY_HEIGHT,
  WS_DISPLAY_WIDTH,
  WS_FPS,
  WS_TATE_DISPLAY_HEIGHT,
  WS_TATE_DISPLAY_WIDTH,
  X68K_FPS_15KHZ,
  X68K_FPS_31KHZ,
  type AmigaDeinterlaceMode,
  type AmigaModel,
  type AmigaRegion,
  type AtariActiveModel,
  type AtariControllerMode,
  type AtariModel,
  type AtariRegion,
  type C64Region,
  type C64SidModel,
  type ColecoControllerMode,
  type ColecoRegion,
  type CpsBoardProfile,
  type CpsRotation,
  type DcCableKind,
  type DcRegion,
  type DisplayDescriptor,
  type DosMachineProfile,
  type FmTownsMachineProfile,
  type FmTownsScanlineMode,
  type GbDmgPaletteColors,
  type GbDmgPalettePreset,
  type GbRgbTriple,
  type InterlaceField,
  type LynxEffectiveOrientation,
  type LynxModel,
  type LynxOrientation,
  type McdDeinterlaceMode,
  type McdRegion,
  type NdsDualScreenLayout,
  type NeoGeoMachineMode,
  type NeoGeoRegion,
  type NgpLanguage,
  type NgpModel,
  type NgpMonoPalette,
  type SaturnDeinterlaceMode,
  type SaturnRegion,
  type SecondaryDisplayMeta,
  type Sega32xRegion,
  type SnesDeinterlaceMode,
  type SystemSlug,
  type VbEyeSelect,
  type VbStereoMode,
  type VideoSurfaceView,
  type WsModel,
  type WsMonoPalette,
  type WsOrientation,
} from "../abi/types.js";

export type ParMode = "8:7" | "1:1" | "4:3" | "3:4" | "16:9";

export interface CalibrationConfig {
  systemSlug?: SystemSlug;
  parMode: ParMode;
  overscanCrop: boolean; // NES 8px top & bottom crop (256x240 -> 256x224)
  integerScale: boolean;
  lcdColorCorrection: boolean; // NDS/handheld gamma curve
  dualScreenLayout: NdsDualScreenLayout;
  hingeGapPx: number;
  scale3d: 1 | 2 | 3 | 4;
  pseudoHiresBlend?: boolean;
  deinterlace?: SnesDeinterlaceMode;
  widescreen16x9?: boolean; // Optional 16:9 widescreen DAR (N64 off by default)
  viAaDivot?: boolean; // N64 VI AA / Divot filter
  viGamma?: boolean; // N64 VI hardware gamma curve
  tateRotation?: CpsRotation; // Optional CPS vertical TATE display rotation (0° / 90° CW / 270° CCW)
}

export interface HingeGapRect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export interface DualScreenViewportLayout {
  readonly layout: NdsDualScreenLayout;
  readonly hingeGapPx: number;
  readonly top: ViewportRect;
  readonly bottom: ViewportRect;
  readonly hingeRect: HingeGapRect | null;
}

export interface TouchProjectionResult {
  readonly insideDisplay1: boolean;
  readonly x: number; // clamped 0..(display1Width - 1)
  readonly y: number; // clamped 0..(display1Height - 1)
  readonly displayId: 1;
}

/**
 * Classifies a system's secondary display (`display_id = 1`), supporting both touch-capable
 * screens (e.g. NDS `256x192` bottom screen) and non-touch auxiliary LCD panels (e.g. Dreamcast
 * VMU `48x32` LCD where `touchCapable === false`).
 */
export function describeSecondaryDisplay(
  displays: readonly DisplayDescriptor[],
): SecondaryDisplayMeta | null {
  const secondary = displays.find((d) => d.id === 1) ?? displays[1];
  if (!secondary) return null;
  const width = Math.max(1, secondary.maxWidth | 0);
  const height = Math.max(1, secondary.maxHeight | 0);
  const touchCapable = Boolean(secondary.touchCapable);
  const role = touchCapable ? "touch-screen" : "auxiliary-lcd";
  const label =
    secondary.label ??
    (touchCapable
      ? `Secondary Touch Screen (${width}×${height})`
      : `Auxiliary LCD (${width}×${height})`);
  return {
    displayId: secondary.id,
    label,
    width,
    height,
    touchCapable,
    role,
  };
}

export interface FramePresentationMeta {
  readonly width: number;
  readonly height: number;
  readonly logicalWidth: number;
  readonly logicalHeight: number;
  readonly isHiRes: boolean;
  readonly isInterlaced: boolean;
  readonly interlacedField: InterlaceField;
  readonly aspectRatio8x7: number;
  readonly aspectRatio1x1: number;
}

export interface ViewportRect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly uvMinX: number;
  readonly uvMinY: number;
  readonly uvMaxX: number;
  readonly uvMaxY: number;
}

export function createDefaultCalibration(): CalibrationConfig {
  return {
    parMode: "8:7",
    overscanCrop: true,
    integerScale: false,
    lcdColorCorrection: false,
    dualScreenLayout: "stacked",
    hingeGapPx: 0,
    scale3d: 1,
  };
}

export function createCalibrationForSystem(
  slug: SystemSlug,
  overrides?: Partial<CalibrationConfig>,
): CalibrationConfig {
  const base: CalibrationConfig = { ...createDefaultCalibration(), systemSlug: slug };
  switch (slug) {
    case "msx":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        ...overrides,
      };
    case "snes":
      return {
        ...base,
        parMode: "8:7",
        overscanCrop: false,
        pseudoHiresBlend: true,
        deinterlace: "weave",
        ...overrides,
      };
    case "nds":
      return {
        ...base,
        parMode: "1:1",
        overscanCrop: false,
        lcdColorCorrection: true,
        ...overrides,
      };
    case "psp":
      return {
        ...base,
        parMode: "1:1",
        overscanCrop: false,
        ...overrides,
      };
    case "gba":
      return {
        ...base,
        parMode: "1:1",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "gb":
      return {
        ...base,
        parMode: "1:1",
        overscanCrop: false,
        lcdColorCorrection: true,
        ...overrides,
      };
    case "psx":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        deinterlace: "weave",
        ...overrides,
      };
    case "pce":
    case "pc88":
    case "pc98":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "md":
    case "x68k":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        deinterlace: "weave",
        ...overrides,
      };
    case "sms":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "n64":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        widescreen16x9: false,
        viAaDivot: true,
        viGamma: true,
        scale3d: 1,
        ...overrides,
      };
    case "dc":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        widescreen16x9: false,
        scale3d: 1,
        ...overrides,
      };
    case "saturn":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        deinterlace: "weave",
        scale3d: 1,
        ...overrides,
      };
    case "32x":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "neogeo":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "cps":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        tateRotation: "normal",
        ...overrides,
      };
    case "ws":
      // WonderSwan Color reflective LCD color correction executes natively inside the 2D PPU via set_ws_config
      return {
        ...base,
        parMode: "1:1",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "ngp":
      // Neo Geo Pocket Color reflective LCD color correction executes natively inside K2GE via set_ngp_config
      return {
        ...base,
        parMode: "1:1",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "vb":
      return {
        ...base,
        parMode: "1:1",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "dos":
    case "fmtowns":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "mcd":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        deinterlace: "weave",
        ...overrides,
      };
    case "c64":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "amiga":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        deinterlace: "weave",
        ...overrides,
      };
    case "coleco":
    case "atari":
      return {
        ...base,
        parMode: "4:3",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "lynx":
      // Atari Lynx 12-bit LCD color correction & dot-grid execute natively inside Mikey via set_lynx_video_options
      return {
        ...base,
        parMode: "1:1",
        overscanCrop: false,
        lcdColorCorrection: false,
        ...overrides,
      };
    case "nes":
    default:
      return { ...base, ...overrides };
  }
}

/**
 * Computes logical display dimensions for 15 kHz retro console modes where 512px hi-res
 * horizontal dots and 424i/448i/478i/480i interlaced fields occupy the exact same CRT screen
 * geometry as 256px / 224p / 240p, while preserving native progressive dimensions on computer
 * systems (MS-DOS `320x400`/`320x480`, FM Towns `512x240`/`512x480`, PC-88/PC-98/X68000).
 */
export function resolveLogicalDisplaySize(
  sourceWidth: number,
  sourceHeight: number,
  options?: {
    readonly interlacedField?: InterlaceField;
    readonly systemSlug?: SystemSlug;
  },
): {
  readonly logicalWidth: number;
  readonly logicalHeight: number;
  readonly isHiRes: boolean;
  readonly isInterlacedHeight: boolean;
} {
  const sw = Math.max(1, sourceWidth | 0);
  const sh = Math.max(1, sourceHeight | 0);
  const slug = options?.systemSlug;
  const field = options?.interlacedField;
  const isProgressiveComputer =
    slug === "dos" ||
    slug === "fmtowns" ||
    slug === "pc88" ||
    slug === "pc98" ||
    slug === "x68k" ||
    slug === "c64" ||
    slug === "amiga";

  // 15 kHz retro console hi-res modes (MSX 512x212/512x424, SNES 512x224/512x448, PCE 512x242,
  // PSX 512x480) cap at 480 lines; progressive PC CRTC modes (FM Towns 512x240/512x480, DOS,
  // X68000 512x512, C64 320x200/384x242/384x272, Amiga 320x256..640x512) keep their native width.
  const isHiRes = !isProgressiveComputer && sw === 512 && sh <= 480;

  const matchesInterlaceGeometry =
    sh >= 400 && sh <= 480 && (sw === 256 || sw === 320 || sw === 512);
  let isInterlacedHeight = false;
  if (slug === "amiga") {
    // Amiga LoRes Interlaced (320x400i NTSC / 320x512i PAL) halves logical height ONLY when
    // emitting explicit interlaced fields; progressive modes (320x200/320x256/640x200/640x256)
    // and HiRes Interlaced (640x400i/640x512i where both axes are 2x) preserve native dimensions.
    isInterlacedHeight =
      sw <= 384 && sh >= 400 && sh <= 512 && (field === "even" || field === "odd");
  } else if (matchesInterlaceGeometry) {
    if (slug === "dos" || slug === "c64") {
      // MS-DOS VGA Mode X (320x400 / 320x480) and C64 VIC-II are progressive.
      isInterlacedHeight = false;
    } else if (isProgressiveComputer) {
      // FM Towns / PC-88 / PC-98 / X68000 only halve when explicitly emitting interlaced fields.
      isInterlacedHeight = field === "even" || field === "odd";
    } else if (slug !== undefined) {
      // Legacy 15 kHz consoles (MD/MCD 320x448i/320x480i, SNES 256/512x448i, MSX 256/512x424i, PSX).
      isInterlacedHeight = true;
    } else {
      // Without an explicit system slug, preserve backward compatibility when field is omitted
      // or interlaced ("even"/"odd"), and do NOT halve explicit progressive frames.
      isInterlacedHeight = field !== "progressive";
    }
  }

  return {
    logicalWidth: isHiRes ? 256 : sw,
    logicalHeight: isInterlacedHeight ? Math.round(sh / 2) : sh,
    isHiRes,
    isInterlacedHeight,
  };
}

/**
 * Extracts structured dynamic hi-res / interlace frame presentation metadata from a VideoSurfaceView.
 */
export function describeFramePresentation(
  surface: VideoSurfaceView,
  systemSlug?: SystemSlug,
): FramePresentationMeta {
  const width = Math.max(1, surface.width | 0);
  const height = Math.max(1, surface.height | 0);
  const { logicalWidth, logicalHeight, isHiRes, isInterlacedHeight } = resolveLogicalDisplaySize(
    width,
    height,
    { interlacedField: surface.interlacedField, systemSlug },
  );
  const isInterlaced = isInterlacedHeight || surface.interlacedField !== "progressive";
  return {
    width,
    height,
    logicalWidth,
    logicalHeight,
    isHiRes,
    isInterlaced,
    interlacedField: surface.interlacedField,
    aspectRatio8x7: (logicalWidth * (8 / 7)) / logicalHeight,
    aspectRatio1x1: logicalWidth / logicalHeight,
  };
}

export function computeDisplayViewport(
  canvasWidth: number,
  canvasHeight: number,
  sourceWidth: number,
  sourceHeight: number,
  config: CalibrationConfig,
  interlacedField: InterlaceField = "progressive",
): ViewportRect {
  const cw = Math.max(1, canvasWidth | 0);
  const ch = Math.max(1, canvasHeight | 0);
  const sw = Math.max(1, sourceWidth | 0);
  const sh = Math.max(1, sourceHeight | 0);

  // Overscan crop trims top/bottom overscan toward 224 visible scanlines
  // (NES/PCE 240p -> 8px top & bottom; PCE 242p -> 9px top & bottom -> 224 visible lines).
  const cropY =
    config.overscanCrop && sh > 224 && sh <= 242
      ? Math.floor((sh - 224) / 2)
      : 0;
  const visibleHeight = Math.max(1, sh - cropY * 2);
  let uvMinY = cropY / sh;
  let uvMaxY = (sh - cropY) / sh;

  // Apply half-scanline Bob vertical field offset when a core emits single-field interlaced frames
  if (
    config.deinterlace === "bob" &&
    sh < 400 &&
    (interlacedField === "even" || interlacedField === "odd")
  ) {
    const fieldShift = (interlacedField === "odd" ? 0.25 : -0.25) / sh;
    uvMinY = Math.max(0, Math.min(1, uvMinY + fieldShift));
    uvMaxY = Math.max(0, Math.min(1, uvMaxY + fieldShift));
  }

  const { logicalWidth, logicalHeight } = resolveLogicalDisplaySize(sw, visibleHeight, {
    interlacedField,
    systemSlug: config.systemSlug,
  });

  const effectivePar: ParMode = config.widescreen16x9 ? "16:9" : config.parMode;
  // Horizontal CRT/computer displays whose non-square pixel modes can emit logicalHeight > logicalWidth
  // (e.g. Amiga 320x400/512, DOS 320x400, Atari 2600 160x228/256, Atari 7800 160A/160B 160x240)
  // MUST retain horizontal 4:3 DAR rather than switching to 3:4 vertical TATE.
  const isHorizontalDisplay =
    config.systemSlug === "amiga" ||
    config.systemSlug === "dos" ||
    config.systemSlug === "atari" ||
    config.systemSlug === "coleco";
  const isVerticalTate =
    (!isHorizontalDisplay && logicalHeight > logicalWidth) ||
    config.tateRotation === "tate-cw" ||
    config.tateRotation === "tate-ccw";
  let targetAspect: number;
  switch (effectivePar) {
    case "8:7":
      targetAspect = (logicalWidth * (8 / 7)) / logicalHeight;
      break;
    case "1:1":
      targetAspect = logicalWidth / logicalHeight;
      break;
    case "16:9":
      targetAspect = 16 / 9;
      break;
    case "3:4":
      targetAspect = 3 / 4;
      break;
    case "4:3":
    default:
      targetAspect = isVerticalTate ? 3 / 4 : 4 / 3;
      break;
  }

  let width: number;
  let height: number;

  if (config.integerScale) {
    const scaleY = Math.max(1, Math.floor(ch / logicalHeight));
    const parScaleX =
      effectivePar === "8:7"
        ? 8 / 7
        : effectivePar === "3:4"
          ? (3 / 4) * (logicalHeight / logicalWidth)
          : effectivePar === "4:3"
            ? (isVerticalTate ? 3 / 4 : 4 / 3) * (logicalHeight / logicalWidth)
            : effectivePar === "16:9"
              ? (16 / 9) * (logicalHeight / logicalWidth)
              : 1;
    const rawW = Math.round(logicalWidth * scaleY * parScaleX);
    if (rawW <= cw) {
      width = rawW;
      height = logicalHeight * scaleY;
    } else {
      const fitScale = Math.max(1, Math.floor(cw / Math.max(1, Math.round(logicalWidth * parScaleX))));
      width = Math.min(cw, Math.round(logicalWidth * fitScale * parScaleX));
      height = Math.min(ch, logicalHeight * fitScale);
    }
  } else {
    const canvasAspect = cw / ch;
    if (canvasAspect > targetAspect) {
      height = ch;
      width = Math.round(ch * targetAspect);
    } else {
      width = cw;
      height = Math.round(cw / targetAspect);
    }
  }

  width = Math.max(1, Math.min(cw, width));
  height = Math.max(1, Math.min(ch, height));

  return {
    x: Math.floor((cw - width) / 2),
    y: Math.floor((ch - height) / 2),
    width,
    height,
    uvMinX: 0,
    uvMinY,
    uvMaxX: 1,
    uvMaxY,
  };
}

/**
 * Computes exact Display 0 (Primary) and Display 1 (Secondary Touch or Auxiliary LCD such as
 * Dreamcast VMU `48x32`) viewports plus optional physical hinge gap rect for dual-display
 * presentation (`stacked`, `side-by-side`, or `hybrid`).
 */
export function computeDualScreenLayout(
  canvasWidth: number,
  canvasHeight: number,
  config: Pick<CalibrationConfig, "dualScreenLayout" | "hingeGapPx" | "integerScale">,
  topWidth = 256,
  topHeight = 192,
  bottomWidth = 256,
  bottomHeight = 192,
): DualScreenViewportLayout {
  const cw = Math.max(2, canvasWidth | 0);
  const ch = Math.max(2, canvasHeight | 0);
  const tw = Math.max(1, topWidth | 0);
  const th = Math.max(1, topHeight | 0);
  const bw = Math.max(1, bottomWidth | 0);
  const bh = Math.max(1, bottomHeight | 0);
  const layout: NdsDualScreenLayout =
    config.dualScreenLayout === "side-by-side" || config.dualScreenLayout === "hybrid"
      ? config.dualScreenLayout
      : "stacked";
  const clampedGap = Math.max(0, Math.min(96, Math.round(config.hingeGapPx || 0)));

  if (layout === "side-by-side") {
    const gap = Math.min(clampedGap, Math.max(0, Math.floor(cw * 0.4)));
    const availW = Math.max(2, cw - gap);
    const totalLogicalW = tw + bw;
    const maxLogicalH = Math.max(th, bh);
    let scale = Math.min(availW / totalLogicalW, ch / maxLogicalH);
    if (config.integerScale && scale >= 1) {
      scale = Math.floor(scale);
    }
    const w0 = Math.max(1, Math.round(tw * scale));
    const h0 = Math.max(1, Math.round(th * scale));
    const w1 = Math.max(1, Math.round(bw * scale));
    const h1 = Math.max(1, Math.round(bh * scale));
    const totalW = w0 + gap + w1;
    const maxH = Math.max(h0, h1);
    const ox = Math.floor((cw - totalW) / 2);
    const oy = Math.floor((ch - maxH) / 2);

    return {
      layout,
      hingeGapPx: gap,
      top: { x: ox, y: oy + Math.floor((maxH - h0) / 2), width: w0, height: h0, uvMinX: 0, uvMinY: 0, uvMaxX: 1, uvMaxY: 1 },
      bottom: { x: ox + w0 + gap, y: oy + Math.floor((maxH - h1) / 2), width: w1, height: h1, uvMinX: 0, uvMinY: 0, uvMaxX: 1, uvMaxY: 1 },
      hingeRect: gap > 0 ? { x: ox + w0, y: oy, width: gap, height: maxH } : null,
    };
  }

  if (layout === "hybrid") {
    // Large primary Display 0 (2x relative size) on the left + Display 1 touch screen on the right
    const gap = Math.min(clampedGap, Math.max(0, Math.floor(cw * 0.4)));
    const availW = Math.max(3, cw - gap);
    const logicalTopW = tw * 2;
    const logicalTopH = th * 2;
    const totalLogicalW = logicalTopW + bw;
    let unitScale = Math.min(availW / totalLogicalW, ch / logicalTopH);
    if (config.integerScale && unitScale >= 1) {
      unitScale = Math.floor(unitScale);
    }
    const w0 = Math.max(1, Math.round(logicalTopW * unitScale));
    const h0 = Math.max(1, Math.round(logicalTopH * unitScale));
    const w1 = Math.max(1, Math.round(bw * unitScale));
    const h1 = Math.max(1, Math.round(bh * unitScale));
    const totalW = w0 + gap + w1;
    const ox = Math.floor((cw - totalW) / 2);
    const oy = Math.floor((ch - h0) / 2);
    const bottomY = oy + h0 - h1;

    return {
      layout,
      hingeGapPx: gap,
      top: { x: ox, y: oy, width: w0, height: h0, uvMinX: 0, uvMinY: 0, uvMaxX: 1, uvMaxY: 1 },
      bottom: { x: ox + w0 + gap, y: bottomY, width: w1, height: h1, uvMinX: 0, uvMinY: 0, uvMaxX: 1, uvMaxY: 1 },
      hingeRect: gap > 0 ? { x: ox + w0, y: bottomY, width: gap, height: h1 } : null,
    };
  }

  // Stacked (default): Display 0 on top, hinge gap in middle, Display 1 touch screen below
  const gap = Math.min(clampedGap, Math.max(0, Math.floor(ch * 0.4)));
  const availH = Math.max(2, ch - gap);
  const totalLogicalH = th + bh;
  const maxLogicalW = Math.max(tw, bw);
  let scale = Math.min(cw / maxLogicalW, availH / totalLogicalH);
  if (config.integerScale && scale >= 1) {
    scale = Math.floor(scale);
  }
  const w0 = Math.max(1, Math.round(tw * scale));
  const h0 = Math.max(1, Math.round(th * scale));
  const w1 = Math.max(1, Math.round(bw * scale));
  const h1 = Math.max(1, Math.round(bh * scale));
  const totalH = h0 + gap + h1;
  const maxW = Math.max(w0, w1);
  const ox = Math.floor((cw - maxW) / 2);
  const oy = Math.floor((ch - totalH) / 2);

  return {
    layout,
    hingeGapPx: gap,
    top: { x: ox + Math.floor((maxW - w0) / 2), y: oy, width: w0, height: h0, uvMinX: 0, uvMinY: 0, uvMaxX: 1, uvMaxY: 1 },
    bottom: { x: ox + Math.floor((maxW - w1) / 2), y: oy + h0 + gap, width: w1, height: h1, uvMinX: 0, uvMinY: 0, uvMaxX: 1, uvMaxY: 1 },
    hingeRect: gap > 0 ? { x: ox, y: oy + h0, width: maxW, height: gap } : null,
  };
}

/**
 * Projects browser pointer/touch client coordinates through the exact active dual-screen
 * layout (`stacked`, `side-by-side`, or `hybrid`) and hinge gap strictly onto a touch-capable
 * Display 1 (`0..(width-1), 0..(height-1)`). Non-touch auxiliary LCD panels (e.g. Dreamcast VMU
 * `48x32` where `secondaryDisplay.touchCapable === false`) always return `insideDisplay1: false`.
 */
export function mapClientPointToDualScreenTouch(
  clientX: number,
  clientY: number,
  canvasRect: { readonly left: number; readonly top: number; readonly width: number; readonly height: number },
  canvasPixelWidth: number,
  canvasPixelHeight: number,
  config: Pick<CalibrationConfig, "dualScreenLayout" | "hingeGapPx" | "integerScale">,
  clampIfDragActive = false,
  secondaryDisplay?: Pick<DisplayDescriptor, "maxWidth" | "maxHeight" | "touchCapable">,
  primaryDisplay?: Pick<DisplayDescriptor, "maxWidth" | "maxHeight">,
): TouchProjectionResult {
  if (secondaryDisplay && !secondaryDisplay.touchCapable) {
    return {
      insideDisplay1: false,
      x: 0,
      y: 0,
      displayId: 1,
    };
  }
  const topW = Math.max(1, primaryDisplay?.maxWidth ?? 256);
  const topH = Math.max(1, primaryDisplay?.maxHeight ?? 192);
  const botW = Math.max(1, secondaryDisplay?.maxWidth ?? 256);
  const botH = Math.max(1, secondaryDisplay?.maxHeight ?? 192);

  const rectW = Math.max(1, canvasRect.width);
  const rectH = Math.max(1, canvasRect.height);
  const px = ((clientX - canvasRect.left) / rectW) * Math.max(1, canvasPixelWidth);
  const py = ((clientY - canvasRect.top) / rectH) * Math.max(1, canvasPixelHeight);

  const dual = computeDualScreenLayout(
    canvasPixelWidth,
    canvasPixelHeight,
    config,
    topW,
    topH,
    botW,
    botH,
  );
  const b = dual.bottom;
  const inside =
    px >= b.x &&
    px < b.x + b.width &&
    py >= b.y &&
    py < b.y + b.height;

  const nx = (px - b.x) / Math.max(1, b.width);
  const ny = (py - b.y) / Math.max(1, b.height);
  const x = Math.max(0, Math.min(botW - 1, Math.floor(nx * botW)));
  const y = Math.max(0, Math.min(botH - 1, Math.floor(ny * botH)));

  return {
    insideDisplay1: inside || clampIfDragActive,
    x,
    y,
    displayId: 1,
  };
}

/**
 * Clean-room mathematical NTSC YIQ 64-entry RGB palette (192 bytes)
 * derived from composite luminance tiers and 12-phase chroma angles.
 */
export function generateNtscYiqPalette(): Uint8Array {
  const out = new Uint8Array(64 * 3);
  // Normalized luminance tiers for low/high square wave levels (columns 0x0 and 0xD)
  const lowLevels = [0.228, 0.312, 0.552, 0.88];
  const highLevels = [0.616, 0.84, 1.1, 1.1];
  const blackLevel = 0.312;
  const whiteLevel = 1.1;
  const levelSpan = whiteLevel - blackLevel;

  const clampByte = (v: number): number => {
    const n = Math.round(Math.max(0, Math.min(1, v)) * 255);
    return n;
  };

  for (let idx = 0; idx < 64; idx++) {
    const row = (idx >> 4) & 0x03;
    const col = idx & 0x0f;

    let y = 0;
    let i = 0;
    let q = 0;

    if (col === 0x0e || col === 0x0f || (col === 0x0d && row === 0)) {
      y = 0;
    } else if (col === 0x00) {
      y = (highLevels[row]! - blackLevel) / levelSpan;
    } else if (col === 0x0d) {
      y = (lowLevels[row]! - blackLevel) / levelSpan;
    } else {
      // Chroma phases 1..12 spaced evenly at 30 degrees around the NTSC color circle
      const lo = lowLevels[row]!;
      const hi = highLevels[row]!;
      y = ((lo + hi) * 0.5 - blackLevel) / levelSpan;
      const chromaAmp = ((hi - lo) * 0.5) / levelSpan;
      // Standard phase alignment so col 1 is azure/blue, col 6 is red, col 10 is green
      const angleRad = ((col - 1) * 30 - 15) * (Math.PI / 180);
      const sat = 0.92;
      i = Math.cos(angleRad) * chromaAmp * sat;
      q = Math.sin(angleRad) * chromaAmp * sat;
    }

    // Standard NTSC YIQ -> linear RGB conversion matrix
    const r = y + 0.956 * i + 0.621 * q;
    const g = y - 0.272 * i - 0.647 * q;
    const b = y - 1.106 * i + 1.703 * q;

    const base = idx * 3;
    out[base] = clampByte(r);
    out[base + 1] = clampByte(g);
    out[base + 2] = clampByte(b);
  }

  return out;
}

/**
 * Parses a standard user-supplied NES .pal file:
 * - 192 bytes (64 colors * 3 RGB bytes)
 * - 1536 bytes (8 emphasis variations * 192 bytes; uses base 192 bytes)
 */
export function parsePalFile(bytes: Uint8Array): Uint8Array {
  if (bytes.byteLength !== 192 && bytes.byteLength !== 1536) {
    throw new Error(
      `Invalid .pal palette size (${bytes.byteLength} bytes). Expected 192 bytes (64 RGB) or 1536 bytes (8x64 RGB).`,
    );
  }
  return new Uint8Array(bytes.subarray(0, 192));
}

/** Default parameters for the built-in MIT LCD Dot-Grid post shader when enabled for GB / GBC. */
export const GB_LCD_DOT_GRID_PARAMS: readonly [number, number, number, number] = [0.24, 0.12, 0, 0];

/** Default parameters for the built-in MIT Lightweight CRT post shader when scanlines are toggled on X68000 / X68030. */
export const X68K_CRT_SCANLINE_PARAMS: readonly [number, number, number, number] = [0.0, 0.32, 0.08, 0];

export interface X68kCrtcModeInfo {
  readonly width: number;
  readonly height: number;
  readonly scanRateKhz: 15 | 31;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly interlaced: boolean;
  readonly label: string;
}

/**
 * Classifies a dynamic Sharp X68000 / X68030 CRTC framebuffer mode (`256×256`, `512×512`,
 * `768×512`, `1024×512`, progressive or interlaced) into scan-rate & native timing metadata.
 */
export function describeX68kCrtcMode(
  width: number,
  height: number,
  interlacedField: InterlaceField = "progressive",
): X68kCrtcModeInfo {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const interlaced = interlacedField !== "progressive";
  const is15Khz = h <= 256 && w <= 384;
  const scanRateKhz: 15 | 31 = is15Khz ? 15 : 31;
  const fps = is15Khz ? X68K_FPS_15KHZ : X68K_FPS_31KHZ;
  const hzText = (fps.num / fps.den).toFixed(2);
  const fieldTag = interlaced ? " Interlaced" : "";
  return {
    width: w,
    height: h,
    scanRateKhz,
    nativeFpsNum: fps.num,
    nativeFpsDen: fps.den,
    interlaced,
    label: `${w}×${h}${fieldTag} (${scanRateKhz} kHz · ${hzText} Hz)`,
  };
}

function clampColorChannel(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(255, Math.round(v)));
}

export function cloneGbDmgPalette(colors: GbDmgPaletteColors): GbDmgPaletteColors {
  return [
    [clampColorChannel(colors[0][0]), clampColorChannel(colors[0][1]), clampColorChannel(colors[0][2])],
    [clampColorChannel(colors[1][0]), clampColorChannel(colors[1][1]), clampColorChannel(colors[1][2])],
    [clampColorChannel(colors[2][0]), clampColorChannel(colors[2][1]), clampColorChannel(colors[2][2])],
    [clampColorChannel(colors[3][0]), clampColorChannel(colors[3][1]), clampColorChannel(colors[3][2])],
  ];
}

/**
 * Resolves the active 4-shade DMG RGB palette (`Classic Olive`, `Pocket Gray`, or `Custom`).
 */
export function resolveGbDmgPalette(
  preset: GbDmgPalettePreset,
  customColors?: GbDmgPaletteColors,
): GbDmgPaletteColors {
  if (preset === "pocket-gray") {
    return cloneGbDmgPalette(GB_DMG_PALETTE_POCKET_GRAY);
  }
  if (preset === "custom" && customColors) {
    return cloneGbDmgPalette(customColors);
  }
  return cloneGbDmgPalette(GB_DMG_PALETTE_CLASSIC_OLIVE);
}

/**
 * Packs a 4-shade DMG RGB palette into 12 contiguous RGB bytes (`[r0,g0,b0, ..., r3,g3,b3]`).
 */
export function packGbDmgPaletteRgb12(colors: GbDmgPaletteColors): Uint8Array {
  const out = new Uint8Array(12);
  for (let i = 0; i < 4; i++) {
    const c = colors[i]!;
    out[i * 3] = clampColorChannel(c[0]);
    out[i * 3 + 1] = clampColorChannel(c[1]);
    out[i * 3 + 2] = clampColorChannel(c[2]);
  }
  return out;
}

export function gbRgbTripleToHex(rgb: GbRgbTriple): string {
  const r = clampColorChannel(rgb[0]).toString(16).padStart(2, "0");
  const g = clampColorChannel(rgb[1]).toString(16).padStart(2, "0");
  const b = clampColorChannel(rgb[2]).toString(16).padStart(2, "0");
  return `#${r}${g}${b}`;
}

export function parseHexToGbRgbTriple(
  hex: string,
  fallback: GbRgbTriple = [0xe0, 0xf8, 0xd0],
): GbRgbTriple {
  const match = /^#?([0-9a-fA-F]{6})$/.exec(hex.trim());
  if (!match) {
    return [clampColorChannel(fallback[0]), clampColorChannel(fallback[1]), clampColorChannel(fallback[2])];
  }
  const raw = match[1]!;
  return [
    Number.parseInt(raw.slice(0, 2), 16),
    Number.parseInt(raw.slice(2, 4), 16),
    Number.parseInt(raw.slice(4, 6), 16),
  ];
}

/**
 * Clean-room CGB reflective TFT LCD color-correction curve & cross-channel matrix
 * approximating authentic non-backlit CGB RGB555 color reproduction.
 */
export function applyCgbLcdColorCorrectionRgb(r: number, g: number, b: number): GbRgbTriple {
  const rn = Math.max(0, Math.min(1, r / 255));
  const gn = Math.max(0, Math.min(1, g / 255));
  const bn = Math.max(0, Math.min(1, b / 255));

  const lr = Math.pow(rn, 2.2);
  const lg = Math.pow(gn, 2.2);
  const lb = Math.pow(bn, 2.2);

  // Clean-room reflective TFT subpixel cross-talk matrix (sum of each row <= 1.0)
  const cr = lr * 0.855 + lg * 0.115 + lb * 0.03;
  const cg = lr * 0.04 + lg * 0.78 + lb * 0.18;
  const cb = lr * 0.025 + lg * 0.155 + lb * 0.82;

  return [
    clampColorChannel(Math.pow(Math.max(0, Math.min(1, cr)), 1 / 2.2) * 255),
    clampColorChannel(Math.pow(Math.max(0, Math.min(1, cg)), 1 / 2.2) * 255),
    clampColorChannel(Math.pow(Math.max(0, Math.min(1, cb)), 1 / 2.2) * 255),
  ];
}

export interface PceDotClockInfo {
  readonly horizontalMode: 256 | 341 | 512;
  readonly dotClockMhz: number;
  readonly label: string;
}

/**
 * Classifies a HuC6260 VCE horizontal output width into its corresponding PCE dot-clock mode:
 * - `256` px -> `5.37 MHz` (standard)
 * - `341` px -> `7.16 MHz` (mid-res)
 * - `512` px -> `10.74 MHz` (hi-res)
 */
export function describePceDotClockMode(width: number): PceDotClockInfo {
  const w = Math.max(1, width | 0);
  if (w >= 426) {
    return { horizontalMode: 512, dotClockMhz: 10.74, label: "512 px (10.74 MHz Hi-Res)" };
  }
  if (w >= 298) {
    return { horizontalMode: 341, dotClockMhz: 7.16, label: "341 px (7.16 MHz Mid-Res)" };
  }
  return { horizontalMode: 256, dotClockMhz: 5.37, label: "256 px (5.37 MHz Standard)" };
}

/**
 * Expands a HuC6260 VCE 9-bit GRB (`GGG_RRR_BBB`, 512 colors) entry to linear 8-bit RGB.
 */
export function pceVceGrb333ToRgb888(color9: number): GbRgbTriple {
  const g3 = (color9 >>> 6) & 0x07;
  const r3 = (color9 >>> 3) & 0x07;
  const b3 = color9 & 0x07;
  return [
    Math.round((r3 * 255) / 7),
    Math.round((g3 * 255) / 7),
    Math.round((b3 * 255) / 7),
  ];
}

/**
 * Clean-room HuC6260 VCE NTSC composite color-space transform modeling the VCE's internal
 * YUV/YIQ composite encoder chroma phase/saturation curve vs direct 9-bit RGB output.
 */
export function applyPceCompositeColorSpaceRgb(r: number, g: number, b: number): GbRgbTriple {
  const rn = Math.max(0, Math.min(1, r / 255));
  const gn = Math.max(0, Math.min(1, g / 255));
  const bn = Math.max(0, Math.min(1, b / 255));

  // Convert to YIQ, apply subtle VCE composite warmth/chroma phase rotation (+4.5 deg) & gain
  const y = 0.299 * rn + 0.587 * gn + 0.114 * bn;
  const i = 0.5959 * rn - 0.2746 * gn - 0.3213 * bn;
  const q = 0.2115 * rn - 0.5227 * gn + 0.3112 * bn;

  const phaseRad = (4.5 * Math.PI) / 180;
  const cosP = Math.cos(phaseRad);
  const sinP = Math.sin(phaseRad);
  const sat = 1.06;
  const ir = (i * cosP - q * sinP) * sat;
  const qr = (i * sinP + q * cosP) * sat;
  const yc = Math.pow(y, 1.05);

  const cr = yc + 0.956 * ir + 0.621 * qr;
  const cg = yc - 0.272 * ir - 0.647 * qr;
  const cb = yc - 1.106 * ir + 1.703 * qr;

  return [
    clampColorChannel(cr * 255),
    clampColorChannel(cg * 255),
    clampColorChannel(cb * 255),
  ];
}

/**
 * Clean-room Mega Drive YM7101 VDP 9-bit CRAM (`0000_BBB0_GGG0_RRR0` or packed 9-bit `BBB_GGG_RRR`)
 * to 8-bit RGB using the hardware 3-bit DAC nonlinearity curve.
 */
const MD_VDP_3BIT_DAC_LUT = [0, 52, 87, 116, 144, 172, 206, 255] as const;

export function mdCram9ToRgb888(cram9: number): GbRgbTriple {
  const b3 = (cram9 >>> 6) & 0x07;
  const g3 = (cram9 >>> 3) & 0x07;
  const r3 = cram9 & 0x07;
  return [
    MD_VDP_3BIT_DAC_LUT[r3]!,
    MD_VDP_3BIT_DAC_LUT[g3]!,
    MD_VDP_3BIT_DAC_LUT[b3]!,
  ];
}

/**
 * Clean-room Sega Master System 6-bit CRAM (`--BBGGRR`, 64 colors) to 8-bit RGB.
 */
export function smsCram6ToRgb888(cram6: number): GbRgbTriple {
  const r2 = cram6 & 0x03;
  const g2 = (cram6 >>> 2) & 0x03;
  const b2 = (cram6 >>> 4) & 0x03;
  return [r2 * 85, g2 * 85, b2 * 85];
}

/**
 * Clean-room Sega Game Gear 12-bit CRAM (`BBBB_GGGG_RRRR`, 4096 colors) to 8-bit RGB.
 */
export function ggCram12ToRgb888(cram12: number): GbRgbTriple {
  const r4 = cram12 & 0x0f;
  const g4 = (cram12 >>> 4) & 0x0f;
  const b4 = (cram12 >>> 8) & 0x0f;
  return [r4 * 17, g4 * 17, b4 * 17];
}

/**
 * Clean-room Game Gear backlit TFT LCD color-correction curve approximating the native
 * Game Gear LCD gamma response and subtle channel cross-talk.
 */
export function applyGgLcdColorCorrectionRgb(r: number, g: number, b: number): GbRgbTriple {
  const rn = Math.max(0, Math.min(1, r / 255));
  const gn = Math.max(0, Math.min(1, g / 255));
  const bn = Math.max(0, Math.min(1, b / 255));

  const lr = Math.pow(rn, 2.35);
  const lg = Math.pow(gn, 2.35);
  const lb = Math.pow(bn, 2.35);

  const cr = lr * 0.9 + lg * 0.07 + lb * 0.03;
  const cg = lr * 0.04 + lg * 0.87 + lb * 0.09;
  const cb = lr * 0.02 + lg * 0.1 + lb * 0.88;

  return [
    clampColorChannel(Math.pow(Math.max(0, Math.min(1, cr)), 1 / 2.2) * 255),
    clampColorChannel(Math.pow(Math.max(0, Math.min(1, cg)), 1 / 2.2) * 255),
    clampColorChannel(Math.pow(Math.max(0, Math.min(1, cb)), 1 / 2.2) * 255),
  ];
}

/**
 * Clean-room Nintendo 64 VI hardware gamma LUT approximation matching `N64_RDP_COMPOSITE_WGSL`.
 */
export function applyN64ViGammaRgb(r: number, g: number, b: number): GbRgbTriple {
  const lift = (c: number): number =>
    clampColorChannel(Math.pow(Math.max(0, Math.min(1, c / 255)), 0.8) * 255);
  return [lift(r), lift(g), lift(b)];
}

export interface N64ViModeInfo {
  readonly width: number;
  readonly height: number;
  readonly aspectLabel: "4:3" | "16:9";
  readonly aaDivot: boolean;
  readonly gamma: boolean;
  readonly label: string;
}

export function describeN64ViMode(
  width: number,
  height: number,
  options?: { readonly widescreen16x9?: boolean; readonly viAaDivot?: boolean; readonly viGamma?: boolean },
): N64ViModeInfo {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const aspectLabel = options?.widescreen16x9 ? "16:9" : "4:3";
  const aaDivot = options?.viAaDivot ?? true;
  const gamma = options?.viGamma ?? true;
  const flags: string[] = [aspectLabel];
  if (aaDivot) flags.push("VI AA/Divot");
  if (gamma) flags.push("VI Gamma");
  return {
    width: w,
    height: h,
    aspectLabel,
    aaDivot,
    gamma,
    label: `${w}×${h} (${flags.join(" · ")})`,
  };
}

export interface DcDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly cable: DcCableKind;
  readonly region: DcRegion;
  readonly aspectLabel: "4:3" | "16:9";
  readonly progressive: boolean;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/**
 * Resolves native Dreamcast frame rate from region & video cable selection:
 * - PAL (`region === "pal"`): `50.00 Hz` (`50/1`)
 * - VGA (`cable === "vga"`): `60.00 Hz` (`60/1`, 480p progressive)
 * - NTSC RGB/Composite: `59.94 Hz` (`60000/1001`)
 */
export function resolveDcNativeFps(
  region: DcRegion,
  cable: DcCableKind = "vga",
): { readonly num: number; readonly den: number } {
  if (cable === "vga") return DC_VGA_FPS;
  if (region === "pal") return DC_PAL_FPS;
  return DC_NTSC_FPS;
}

export function describeDcDisplayMode(
  width: number,
  height: number,
  options?: {
    readonly cable?: DcCableKind;
    readonly region?: DcRegion;
    readonly widescreen16x9?: boolean;
    readonly oitEnabled?: boolean;
  },
): DcDisplayModeInfo {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const cable: DcCableKind = options?.cable ?? "vga";
  const region: DcRegion = options?.region ?? "auto";
  const aspectLabel = options?.widescreen16x9 ? "16:9" : "4:3";
  const progressive = cable === "vga";
  const fps = resolveDcNativeFps(region, cable);
  const hzText = (fps.num / fps.den).toFixed(2);
  const modeTag =
    region === "pal"
      ? "PAL"
      : cable === "vga"
        ? "VGA 480p"
        : cable === "rgb"
          ? "NTSC RGB"
          : "NTSC Composite";
  const flags: string[] = [modeTag, `${hzText} Hz`, aspectLabel];
  if (options?.oitEnabled !== false) flags.push("OIT");
  return {
    width: w,
    height: h,
    cable,
    region,
    aspectLabel,
    progressive,
    nativeFpsNum: fps.num,
    nativeFpsDen: fps.den,
    label: `${w}×${h} (${flags.join(" · ")})`,
  };
}

export interface SaturnDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly region: SaturnRegion;
  readonly deinterlace: SaturnDeinterlaceMode;
  readonly interlaced: boolean;
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/** Resolves native Sega Saturn frame rate: PAL `50.00 Hz`, NTSC/Auto `59.94 Hz`. */
export function resolveSaturnNativeFps(
  region: SaturnRegion,
): { readonly num: number; readonly den: number } {
  return region === "pal" ? SATURN_PAL_FPS : SATURN_NTSC_FPS;
}

export function describeSaturnDisplayMode(
  width: number,
  height: number,
  options?: {
    readonly region?: SaturnRegion;
    readonly deinterlace?: SaturnDeinterlaceMode;
    readonly meshSmoothAlpha?: boolean;
  },
): SaturnDisplayModeInfo {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const region: SaturnRegion = options?.region ?? "auto";
  const deinterlace: SaturnDeinterlaceMode = options?.deinterlace ?? "weave";
  const interlaced = h >= 448;
  const fps = resolveSaturnNativeFps(region);
  const hzText = (fps.num / fps.den).toFixed(2);
  const flags: string[] = [
    region === "pal" ? "PAL" : "NTSC",
    `${hzText} Hz`,
    "4:3",
  ];
  if (interlaced) flags.push(deinterlace === "bob" ? "Bob" : "Weave");
  if (options?.meshSmoothAlpha) flags.push("Smooth Mesh");
  return {
    width: w,
    height: h,
    region,
    deinterlace,
    interlaced,
    nativeFpsNum: fps.num,
    nativeFpsDen: fps.den,
    label: `${w}×${h} (${flags.join(" · ")})`,
  };
}

/** Resolves native Sega 32X frame rate: PAL `49.7015 Hz`, NTSC/Auto `59.9227 Hz`. */
export function resolveSega32xNativeFps(
  region: Sega32xRegion,
): { readonly num: number; readonly den: number } {
  return region === "pal" ? SEGA32X_PAL_FPS : SEGA32X_NTSC_FPS;
}

export interface NeoGeoDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly machineMode: NeoGeoMachineMode;
  readonly region: NeoGeoRegion;
  readonly cropOverscan: boolean;
  readonly aspectLabel: "4:3";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/** Resolves native SNK Neo Geo refresh rate: MVS `59.1856 Hz`, AES `59.5995 Hz`. */
export function resolveNeoGeoNativeFps(
  machineMode: NeoGeoMachineMode,
): { readonly num: number; readonly den: number } {
  return machineMode === "mvs" ? NEOGEO_MVS_FPS : NEOGEO_AES_FPS;
}

export function describeNeoGeoDisplayMode(options?: {
  readonly machineMode?: NeoGeoMachineMode;
  readonly region?: NeoGeoRegion;
  readonly cropOverscan?: boolean;
  readonly spriteLimit?: boolean;
}): NeoGeoDisplayModeInfo {
  const machineMode: NeoGeoMachineMode = options?.machineMode === "mvs" ? "mvs" : "aes";
  const region: NeoGeoRegion =
    options?.region === "jp" || options?.region === "eu" ? options.region : "us";
  const cropOverscan = Boolean(options?.cropOverscan);
  const width = cropOverscan ? NEOGEO_DISPLAY_CROPPED_WIDTH : NEOGEO_DISPLAY_WIDTH;
  const height = NEOGEO_DISPLAY_HEIGHT;
  const fps = resolveNeoGeoNativeFps(machineMode);
  const hzText = (fps.num / fps.den).toFixed(4);
  const flags: string[] = [
    machineMode.toUpperCase(),
    region.toUpperCase(),
    `${hzText} Hz`,
    "4:3",
  ];
  if (cropOverscan) flags.push("304px Crop");
  if (options?.spriteLimit === false) flags.push("Unlimited Sprites");
  return {
    width,
    height,
    machineMode,
    region,
    cropOverscan,
    aspectLabel: "4:3",
    nativeFpsNum: fps.num,
    nativeFpsDen: fps.den,
    label: `${width}×${height} (${flags.join(" · ")})`,
  };
}

export interface CpsDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly board: CpsBoardProfile;
  readonly rotation: CpsRotation;
  readonly isTate: boolean;
  readonly aspectLabel: "4:3" | "3:4";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/** Resolves Capcom CPS-1 / CPS-2 active pixel dimensions (`384×224` normal, `224×384` TATE). */
export function resolveCpsDisplayDimensions(
  rotation: CpsRotation,
): { readonly width: number; readonly height: number; readonly aspectLabel: "4:3" | "3:4"; readonly isTate: boolean } {
  if (rotation === "tate-cw" || rotation === "tate-ccw") {
    return {
      width: CPS_TATE_DISPLAY_WIDTH,
      height: CPS_TATE_DISPLAY_HEIGHT,
      aspectLabel: "3:4",
      isTate: true,
    };
  }
  return {
    width: CPS_DISPLAY_WIDTH,
    height: CPS_DISPLAY_HEIGHT,
    aspectLabel: "4:3",
    isTate: false,
  };
}

export function describeCpsDisplayMode(options?: {
  readonly board?: CpsBoardProfile;
  readonly rotation?: CpsRotation;
  readonly tateRotateControls?: boolean;
}): CpsDisplayModeInfo {
  const board: CpsBoardProfile =
    options?.board === "cps1" ||
    options?.board === "cps1-qsound" ||
    options?.board === "cps2"
      ? options.board
      : "auto";
  const rotation: CpsRotation =
    options?.rotation === "tate-cw" || options?.rotation === "tate-ccw"
      ? options.rotation
      : "normal";
  const dims = resolveCpsDisplayDimensions(rotation);
  const hzText = (CPS_FPS.num / CPS_FPS.den).toFixed(4);
  const rotLabel =
    rotation === "tate-cw"
      ? "TATE 90° CW"
      : rotation === "tate-ccw"
        ? "TATE 270° CCW"
        : "Normal 0°";
  const flags: string[] = [
    board === "auto" ? "Auto" : board.toUpperCase(),
    rotLabel,
    `${hzText} Hz`,
    dims.aspectLabel,
  ];
  if (dims.isTate && options?.tateRotateControls !== false) {
    flags.push("Rotated Controls");
  }
  return {
    width: dims.width,
    height: dims.height,
    board,
    rotation,
    isTate: dims.isTate,
    aspectLabel: dims.aspectLabel,
    nativeFpsNum: CPS_FPS.num,
    nativeFpsDen: CPS_FPS.den,
    label: `${dims.width}×${dims.height} (${flags.join(" · ")})`,
  };
}

export interface WsDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly model: WsModel;
  readonly orientation: WsOrientation;
  readonly isVertical: boolean;
  readonly aspectLabel: "14:9" | "9:14";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/**
 * Resolves Bandai WonderSwan / Color active pixel dimensions (`224×144` landscape `14:9`
 * or `144×224` vertical TATE `9:14`, `1:1` PAR).
 */
export function resolveWsDisplayDimensions(
  orientation: WsOrientation,
  cartHeaderVertical = false,
): {
  readonly width: number;
  readonly height: number;
  readonly aspectLabel: "14:9" | "9:14";
  readonly isVertical: boolean;
} {
  const isVertical =
    orientation === "vertical" || (orientation === "auto" && Boolean(cartHeaderVertical));
  if (isVertical) {
    return {
      width: WS_TATE_DISPLAY_WIDTH,
      height: WS_TATE_DISPLAY_HEIGHT,
      aspectLabel: "9:14",
      isVertical: true,
    };
  }
  return {
    width: WS_DISPLAY_WIDTH,
    height: WS_DISPLAY_HEIGHT,
    aspectLabel: "14:9",
    isVertical: false,
  };
}

/**
 * Clean-room 8-shade WonderSwan Mono LCD RGB palette LUT (`0` lightest .. `7` darkest).
 */
export function resolveWsMonoPaletteRgb(
  palette: WsMonoPalette,
): readonly GbRgbTriple[] {
  if (palette === "grayscale") {
    return [
      [0xf4, 0xf6, 0xf4],
      [0xd2, 0xd6, 0xd2],
      [0xb0, 0xb4, 0xb0],
      [0x8e, 0x92, 0x8e],
      [0x6c, 0x70, 0x6c],
      [0x4a, 0x4e, 0x4a],
      [0x28, 0x2c, 0x28],
      [0x10, 0x12, 0x10],
    ];
  }
  if (palette === "amber") {
    return [
      [0xff, 0xe8, 0xb8],
      [0xe4, 0xc2, 0x84],
      [0xc6, 0x9c, 0x58],
      [0xa4, 0x78, 0x36],
      [0x80, 0x56, 0x20],
      [0x5a, 0x38, 0x12],
      [0x36, 0x1e, 0x08],
      [0x18, 0x0c, 0x04],
    ];
  }
  // Classic WonderSwan reflective FSTN green-olive tint
  return [
    [0xdc, 0xe4, 0xc8],
    [0xc0, 0xcc, 0xaa],
    [0xa2, 0xb0, 0x8c],
    [0x84, 0x94, 0x6e],
    [0x66, 0x76, 0x54],
    [0x48, 0x58, 0x3c],
    [0x2c, 0x3a, 0x24],
    [0x14, 0x1e, 0x10],
  ];
}

export function describeWsDisplayMode(options?: {
  readonly model?: WsModel;
  readonly orientation?: WsOrientation;
  readonly cartHeaderVertical?: boolean;
  readonly autoRotateControls?: boolean;
  readonly lcdColorCorrection?: boolean;
  readonly lcdPersistence?: boolean;
}): WsDisplayModeInfo {
  const model: WsModel =
    options?.model === "mono" ||
    options?.model === "color" ||
    options?.model === "swancrystal"
      ? options.model
      : "auto";
  const orientation: WsOrientation =
    options?.orientation === "horizontal" || options?.orientation === "vertical"
      ? options.orientation
      : "auto";
  const dims = resolveWsDisplayDimensions(orientation, options?.cartHeaderVertical ?? false);
  const hzText = (WS_FPS.num / WS_FPS.den).toFixed(4);
  const flags: string[] = [
    model === "auto" ? "Auto" : model === "swancrystal" ? "SwanCrystal" : model.toUpperCase(),
    dims.isVertical ? "Vertical TATE 90°" : "Horizontal",
    `${hzText} Hz`,
    dims.aspectLabel,
  ];
  if (dims.isVertical && options?.autoRotateControls !== false) {
    flags.push("Auto-Rotate Controls");
  }
  if (options?.lcdPersistence) flags.push("Persistence");
  return {
    width: dims.width,
    height: dims.height,
    model,
    orientation,
    isVertical: dims.isVertical,
    aspectLabel: dims.aspectLabel,
    nativeFpsNum: WS_FPS.num,
    nativeFpsDen: WS_FPS.den,
    label: `${dims.width}×${dims.height} (${flags.join(" · ")})`,
  };
}

export interface NgpDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly model: NgpModel;
  readonly language: NgpLanguage;
  readonly monoPalette: NgpMonoPalette;
  readonly aspectLabel: "20:19";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/**
 * Clean-room 8-shade Neo Geo Pocket K1GE monochrome palette LUT (`0` lightest .. `7` darkest).
 */
export function resolveNgpMonoPaletteRgb(
  palette: NgpMonoPalette,
): readonly GbRgbTriple[] {
  if (palette === "k1ge-green") {
    return [
      [0xe0, 0xf4, 0xd4],
      [0xbe, 0xd8, 0xb0],
      [0x9a, 0xba, 0x8a],
      [0x78, 0x9a, 0x68],
      [0x58, 0x78, 0x48],
      [0x3c, 0x58, 0x2e],
      [0x22, 0x38, 0x1a],
      [0x0e, 0x1a, 0x0a],
    ];
  }
  if (palette === "k1ge-amber") {
    return [
      [0xff, 0xe8, 0xb4],
      [0xe2, 0xc0, 0x80],
      [0xc2, 0x98, 0x52],
      [0xa0, 0x74, 0x30],
      [0x7c, 0x52, 0x1c],
      [0x58, 0x34, 0x10],
      [0x36, 0x1c, 0x08],
      [0x18, 0x0c, 0x04],
    ];
  }
  if (palette === "k1ge-red") {
    return [
      [0xff, 0xdc, 0xd8],
      [0xe2, 0xb0, 0xaa],
      [0xc2, 0x86, 0x80],
      [0xa0, 0x60, 0x5a],
      [0x7c, 0x40, 0x3c],
      [0x58, 0x28, 0x24],
      [0x36, 0x14, 0x12],
      [0x18, 0x08, 0x08],
    ];
  }
  // Grayscale K1GE default
  return [
    [0xf4, 0xf4, 0xf4],
    [0xd2, 0xd2, 0xd2],
    [0xb0, 0xb0, 0xb0],
    [0x8e, 0x8e, 0x8e],
    [0x6c, 0x6c, 0x6c],
    [0x4a, 0x4a, 0x4a],
    [0x28, 0x28, 0x28],
    [0x0e, 0x0e, 0x0e],
  ];
}

export function describeNgpDisplayMode(options?: {
  readonly model?: NgpModel;
  readonly language?: NgpLanguage;
  readonly monoPalette?: NgpMonoPalette;
  readonly lcdColorCorrection?: boolean;
}): NgpDisplayModeInfo {
  const model: NgpModel =
    options?.model === "mono" || options?.model === "color" ? options.model : "auto";
  const language: NgpLanguage = options?.language === "jp" ? "jp" : "en";
  const monoPalette: NgpMonoPalette =
    options?.monoPalette === "k1ge-green" ||
    options?.monoPalette === "k1ge-amber" ||
    options?.monoPalette === "k1ge-red"
      ? options.monoPalette
      : "grayscale";
  const hzText = (NGP_FPS.num / NGP_FPS.den).toFixed(4);
  const flags: string[] = [
    model === "auto" ? "Auto" : model === "mono" ? "K1GE Mono" : "K2GE Color",
    language.toUpperCase(),
    `${hzText} Hz`,
    "20:19",
  ];
  if (options?.lcdColorCorrection !== false) flags.push("LCD CC");
  return {
    width: NGP_DISPLAY_WIDTH,
    height: NGP_DISPLAY_HEIGHT,
    model,
    language,
    monoPalette,
    aspectLabel: "20:19",
    nativeFpsNum: NGP_FPS.num,
    nativeFpsDen: NGP_FPS.den,
    label: `${NGP_DISPLAY_WIDTH}×${NGP_DISPLAY_HEIGHT} (${flags.join(" · ")})`,
  };
}

export interface VbDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly stereoMode: VbStereoMode;
  readonly eyeSelect: VbEyeSelect;
  readonly isSbs3d: boolean;
  readonly aspectLabel: "12:7" | "24:7";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/**
 * Resolves Nintendo Virtual Boy active pixel dimensions:
 * - `384×224` (`12:7`, `1:1` PAR) in 2D & Anaglyph modes
 * - `768×224` (`24:7`, `1:1` PAR) in Side-by-Side 3D (`"sbs-3d"`).
 */
export function resolveVbDisplayDimensions(
  stereoMode: VbStereoMode,
): {
  readonly width: number;
  readonly height: number;
  readonly aspectLabel: "12:7" | "24:7";
  readonly isSbs3d: boolean;
} {
  if (stereoMode === "sbs-3d") {
    return {
      width: VB_SBS_DISPLAY_WIDTH,
      height: VB_SBS_DISPLAY_HEIGHT,
      aspectLabel: "24:7",
      isSbs3d: true,
    };
  }
  return {
    width: VB_DISPLAY_WIDTH,
    height: VB_DISPLAY_HEIGHT,
    aspectLabel: "12:7",
    isSbs3d: false,
  };
}

/**
 * Composites Virtual Boy dual-eye LED brightness intensities (`0..255` each) into a single
 * RGB triple according to the active stereoscopic mode (`anaglyph-red-cyan`, `anaglyph-red-blue`,
 * `2d-red`, `2d-grayscale`) and anti-ghosting percentage (`0..100`).
 */
export function compositeVbStereoPixel(
  leftIntensity: number,
  rightIntensity: number,
  stereoMode: VbStereoMode,
  eyeSelect: VbEyeSelect = "left",
  anaglyphGhosting = 0,
): GbRgbTriple {
  const l = clampColorChannel(leftIntensity);
  const r = clampColorChannel(rightIntensity);
  if (stereoMode === "2d-red") {
    const v = eyeSelect === "right" ? r : l;
    return [v, 0, 0];
  }
  if (stereoMode === "2d-grayscale") {
    const v = eyeSelect === "right" ? r : l;
    return [v, v, v];
  }
  const ghost = Math.max(0, Math.min(100, anaglyphGhosting)) / 100;
  const bleedL = clampColorChannel(l - r * ghost * 0.25);
  const bleedR = clampColorChannel(r - l * ghost * 0.25);
  if (stereoMode === "anaglyph-red-blue") {
    return [bleedL, 0, bleedR];
  }
  // Default: anaglyph-red-cyan (Left -> Red, Right -> Green+Blue)
  return [bleedL, bleedR, bleedR];
}

export function describeVbDisplayMode(options?: {
  readonly stereoMode?: VbStereoMode;
  readonly eyeSelect?: VbEyeSelect;
  readonly anaglyphGhosting?: number;
  readonly parallaxScale?: number;
}): VbDisplayModeInfo {
  const stereoMode: VbStereoMode =
    options?.stereoMode === "2d-red" ||
    options?.stereoMode === "2d-grayscale" ||
    options?.stereoMode === "sbs-3d" ||
    options?.stereoMode === "anaglyph-red-blue"
      ? options.stereoMode
      : "anaglyph-red-cyan";
  const eyeSelect: VbEyeSelect = options?.eyeSelect === "right" ? "right" : "left";
  const dims = resolveVbDisplayDimensions(stereoMode);
  const hzText = (VB_FPS.num / VB_FPS.den).toFixed(4);
  const modeLabel =
    stereoMode === "sbs-3d"
      ? "SBS 3D"
      : stereoMode === "2d-red"
        ? `2D Red (${eyeSelect === "right" ? "R" : "L"})`
        : stereoMode === "2d-grayscale"
          ? `2D Grayscale (${eyeSelect === "right" ? "R" : "L"})`
          : stereoMode === "anaglyph-red-blue"
            ? "Anaglyph R/B"
            : "Anaglyph R/C";
  const flags: string[] = [modeLabel, `${hzText} Hz`, dims.aspectLabel];
  if (typeof options?.parallaxScale === "number" && options.parallaxScale !== 100) {
    flags.push(`Parallax ${Math.round(options.parallaxScale)}%`);
  }
  return {
    width: dims.width,
    height: dims.height,
    stereoMode,
    eyeSelect,
    isSbs3d: dims.isSbs3d,
    aspectLabel: dims.aspectLabel,
    nativeFpsNum: VB_FPS.num,
    nativeFpsDen: VB_FPS.den,
    label: `${dims.width}×${dims.height} (${flags.join(" · ")})`,
  };
}

/** Default built-in MIT CRT scanline params for FM Towns 15 kHz & 31 kHz raster modes. */
export const FMTOWNS_SCANLINE_15KHZ_PARAMS: readonly [number, number, number, number] = [0.0, 0.36, 0.08, 0];
export const FMTOWNS_SCANLINE_31KHZ_PARAMS: readonly [number, number, number, number] = [0.0, 0.18, 0.04, 0];

export interface DosDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly profile: DosMachineProfile;
  readonly cgaComposite: boolean;
  readonly aspectLabel: "4:3";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

export function describeDosDisplayMode(
  width: number,
  height: number,
  options?: {
    readonly profile?: DosMachineProfile;
    readonly cgaComposite?: boolean;
  },
): DosDisplayModeInfo {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const profile: DosMachineProfile =
    options?.profile === "pcxt8086" || options?.profile === "pcat286"
      ? options.profile
      : "pc386dx";
  const cgaComposite = Boolean(options?.cgaComposite);
  const is480OrMore = h >= 480 || h === 240;
  const fps = is480OrMore ? DOS_FPS_60 : DOS_FPS_VGA_70;
  const hzText = (fps.num / fps.den).toFixed(2);
  const flags: string[] = [profile.toUpperCase(), `${hzText} Hz`, "4:3"];
  if (cgaComposite) flags.push("CGA NTSC Composite");
  return {
    width: w,
    height: h,
    profile,
    cgaComposite,
    aspectLabel: "4:3",
    nativeFpsNum: fps.num,
    nativeFpsDen: fps.den,
    label: `${w}×${h} (${flags.join(" · ")})`,
  };
}

export interface FmTownsDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly profile: FmTownsMachineProfile;
  readonly scanlineMode: FmTownsScanlineMode;
  readonly aspectLabel: "4:3";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

export function describeFmTownsDisplayMode(
  width: number,
  height: number,
  options?: {
    readonly profile?: FmTownsMachineProfile;
    readonly scanlineMode?: FmTownsScanlineMode;
  },
): FmTownsDisplayModeInfo {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const profile: FmTownsMachineProfile =
    options?.profile === "fmtowns16" || options?.profile === "fmtowns20"
      ? options.profile
      : "fmtowns33";
  const scanlineMode: FmTownsScanlineMode =
    options?.scanlineMode === "15khz" || options?.scanlineMode === "31khz"
      ? options.scanlineMode
      : "off";
  const hzText = (FMTOWNS_FPS_NTSC.num / FMTOWNS_FPS_NTSC.den).toFixed(2);
  const flags: string[] = [profile.toUpperCase(), `${hzText} Hz`, "4:3"];
  if (scanlineMode !== "off") flags.push(scanlineMode === "15khz" ? "15 kHz Scanlines" : "31 kHz Scanlines");
  return {
    width: w,
    height: h,
    profile,
    scanlineMode,
    aspectLabel: "4:3",
    nativeFpsNum: FMTOWNS_FPS_NTSC.num,
    nativeFpsDen: FMTOWNS_FPS_NTSC.den,
    label: `${w}×${h} (${flags.join(" · ")})`,
  };
}

export interface McdDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly region: McdRegion;
  readonly deinterlace: McdDeinterlaceMode;
  readonly compositeBlend: boolean;
  readonly interlaced: boolean;
  readonly aspectLabel: "4:3";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/** Resolves native Sega Mega-CD refresh rate: EU/PAL `49.7015 Hz`, JP/US/Auto NTSC `59.9227 Hz`. */
export function resolveMcdNativeFps(
  region: McdRegion,
): { readonly num: number; readonly den: number } {
  return region === "eu" ? MCD_PAL_FPS : MCD_NTSC_FPS;
}

export function describeMcdDisplayMode(
  width: number,
  height: number,
  options?: {
    readonly region?: McdRegion;
    readonly deinterlace?: McdDeinterlaceMode;
    readonly compositeBlend?: boolean;
  },
): McdDisplayModeInfo {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const region: McdRegion =
    options?.region === "jp" || options?.region === "us" || options?.region === "eu"
      ? options.region
      : "auto";
  const deinterlace: McdDeinterlaceMode = options?.deinterlace === "bob" ? "bob" : "weave";
  const compositeBlend = Boolean(options?.compositeBlend);
  const interlaced = h >= 448;
  const fps = resolveMcdNativeFps(region);
  const hzText = (fps.num / fps.den).toFixed(2);
  const flags: string[] = [
    region === "eu" ? "PAL (EU)" : region === "jp" ? "NTSC-J" : region === "us" ? "NTSC-U" : "Auto NTSC",
    `${hzText} Hz`,
    "4:3",
  ];
  if (interlaced) flags.push(deinterlace === "bob" ? "Bob" : "Weave");
  if (compositeBlend) flags.push("Composite Blend");
  return {
    width: w,
    height: h,
    region,
    deinterlace,
    compositeBlend,
    interlaced,
    aspectLabel: "4:3",
    nativeFpsNum: fps.num,
    nativeFpsDen: fps.den,
    label: `${w}×${h} (${flags.join(" · ")})`,
  };
}

// ---------------------------------------------------------------------------
// Phase 20: Commodore 64 & Commodore Amiga 500/1200 Display Calibration Helpers
// ---------------------------------------------------------------------------

export interface C64DisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly region: C64Region;
  readonly sidModel: C64SidModel;
  readonly showBorders: boolean;
  readonly aspectLabel: "4:3";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/** Resolves Commodore 64 VIC-II native refresh rate: PAL 6569 (`50.1245 Hz`) / NTSC 6567R8 (`59.8261 Hz`). */
export function resolveC64NativeFps(
  region: C64Region,
): { readonly num: number; readonly den: number } {
  return region === "ntsc" ? C64_NTSC_FPS : C64_PAL_FPS;
}

/** Resolves Commodore 64 active pixel geometry (`320x200` borderless, `384x272` PAL borders, `384x242` NTSC borders). */
export function resolveC64DisplayDimensions(
  region: C64Region,
  showBorders: boolean,
): { readonly width: number; readonly height: number } {
  if (!showBorders) {
    return {
      width: C64_DISPLAY_ACTIVE_WIDTH,
      height: C64_DISPLAY_ACTIVE_HEIGHT,
    };
  }
  return region === "ntsc"
    ? {
        width: C64_DISPLAY_NTSC_BORDERS_WIDTH,
        height: C64_DISPLAY_NTSC_BORDERS_HEIGHT,
      }
    : {
        width: C64_DISPLAY_PAL_BORDERS_WIDTH,
        height: C64_DISPLAY_PAL_BORDERS_HEIGHT,
      };
}

export function describeC64DisplayMode(options?: {
  readonly region?: C64Region;
  readonly sidModel?: C64SidModel;
  readonly showBorders?: boolean;
}): C64DisplayModeInfo {
  const region: C64Region = options?.region === "ntsc" ? "ntsc" : "pal";
  const sidModel: C64SidModel = options?.sidModel === "8580" ? "8580" : "6581";
  const showBorders = options?.showBorders ?? true;
  const dims = resolveC64DisplayDimensions(region, showBorders);
  const fps = resolveC64NativeFps(region);
  const hzText = (fps.num / fps.den).toFixed(2);
  const flags: string[] = [
    region === "ntsc" ? "NTSC 6567R8" : "PAL 6569",
    `SID ${sidModel}`,
    `${hzText} Hz`,
    "4:3",
  ];
  if (showBorders) flags.push("Borders");
  return {
    width: dims.width,
    height: dims.height,
    region,
    sidModel,
    showBorders,
    aspectLabel: "4:3",
    nativeFpsNum: fps.num,
    nativeFpsDen: fps.den,
    label: `${dims.width}×${dims.height} (${flags.join(" · ")})`,
  };
}

export interface AmigaDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly model: AmigaModel;
  readonly region: AmigaRegion;
  readonly deinterlace: AmigaDeinterlaceMode;
  readonly isHiRes: boolean;
  readonly interlaced: boolean;
  readonly aspectLabel: "4:3";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/** Resolves Commodore Amiga native refresh rate: PAL `50.00 Hz` / NTSC `59.94 Hz`. */
export function resolveAmigaNativeFps(
  region: AmigaRegion,
): { readonly num: number; readonly den: number } {
  return region === "ntsc" ? AMIGA_NTSC_FPS : AMIGA_PAL_FPS;
}

export function describeAmigaDisplayMode(
  width: number,
  height: number,
  options?: {
    readonly model?: AmigaModel;
    readonly region?: AmigaRegion;
    readonly deinterlace?: AmigaDeinterlaceMode;
  },
): AmigaDisplayModeInfo {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const model: AmigaModel = options?.model === "a1200" ? "a1200" : "a500";
  const region: AmigaRegion = options?.region === "ntsc" ? "ntsc" : "pal";
  const deinterlace: AmigaDeinterlaceMode = options?.deinterlace === "bob" ? "bob" : "weave";
  const isHiRes = w >= 640;
  const interlaced = h >= 400;
  const fps = resolveAmigaNativeFps(region);
  const hzText = (fps.num / fps.den).toFixed(2);
  const flags: string[] = [
    model === "a1200" ? "A1200 AGA" : "A500 OCS/ECS",
    region === "ntsc" ? "NTSC" : "PAL",
    `${hzText} Hz`,
    "4:3",
  ];
  if (isHiRes) flags.push("HiRes");
  if (interlaced) flags.push(deinterlace === "bob" ? "Bob" : "Weave");
  return {
    width: w,
    height: h,
    model,
    region,
    deinterlace,
    isHiRes,
    interlaced,
    aspectLabel: "4:3",
    nativeFpsNum: fps.num,
    nativeFpsDen: fps.den,
    label: `${w}×${h} (${flags.join(" · ")})`,
  };
}

// ---------------------------------------------------------------------------
// Phase 21: ColecoVision, Atari 2600/7800, and Atari Lynx Display Calibration
// ---------------------------------------------------------------------------

export interface ColecoDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly region: ColecoRegion;
  readonly sgm: boolean;
  readonly spriteLimit: boolean;
  readonly overscanBorder: boolean;
  readonly controller: ColecoControllerMode;
  readonly aspectLabel: "4:3";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/** Resolves ColecoVision TMS9918A native refresh rate: NTSC (`59.9227 Hz`) / PAL (`49.7015 Hz`). */
export function resolveColecoNativeFps(
  region: ColecoRegion,
): { readonly num: number; readonly den: number } {
  return region === "pal" ? COLECO_PAL_FPS : COLECO_NTSC_FPS;
}

/** Resolves ColecoVision active pixel dimensions (`256×192` active or `288×216` with overscan border). */
export function resolveColecoDisplayDimensions(
  overscanBorder: boolean,
): { readonly width: number; readonly height: number } {
  return overscanBorder
    ? {
        width: COLECO_DISPLAY_OVERSCAN_WIDTH,
        height: COLECO_DISPLAY_OVERSCAN_HEIGHT,
      }
    : {
        width: COLECO_DISPLAY_WIDTH,
        height: COLECO_DISPLAY_HEIGHT,
      };
}

export function describeColecoDisplayMode(options?: {
  readonly region?: ColecoRegion;
  readonly sgm?: boolean;
  readonly spriteLimit?: boolean;
  readonly overscanBorder?: boolean;
  readonly controller?: ColecoControllerMode;
}): ColecoDisplayModeInfo {
  const region: ColecoRegion = options?.region === "pal" ? "pal" : "ntsc";
  const sgm = Boolean(options?.sgm);
  const spriteLimit = options?.spriteLimit ?? true;
  const overscanBorder = Boolean(options?.overscanBorder);
  const controller: ColecoControllerMode =
    options?.controller === "super-action" || options?.controller === "roller"
      ? options.controller
      : "standard";
  const dims = resolveColecoDisplayDimensions(overscanBorder);
  const fps = resolveColecoNativeFps(region);
  const hzText = (fps.num / fps.den).toFixed(2);
  const flags: string[] = [
    region === "pal" ? "PAL" : "NTSC",
    `${hzText} Hz`,
    "4:3",
  ];
  if (sgm) flags.push("SGM 32K+AY");
  if (!spriteLimit) flags.push("No Sprite Limit");
  if (overscanBorder) flags.push("Overscan");
  return {
    width: dims.width,
    height: dims.height,
    region,
    sgm,
    spriteLimit,
    overscanBorder,
    controller,
    aspectLabel: "4:3",
    nativeFpsNum: fps.num,
    nativeFpsDen: fps.den,
    label: `${dims.width}×${dims.height} (${flags.join(" · ")})`,
  };
}

export interface AtariDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly model: AtariActiveModel;
  readonly region: AtariRegion;
  readonly phosphorBlend: boolean;
  readonly artifactColors: boolean;
  readonly controller: AtariControllerMode;
  readonly aspectLabel: "4:3";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/** Resolves Atari 2600/7800 native refresh rate: NTSC (`59.94 Hz`) / PAL (`50.00 Hz`). */
export function resolveAtariNativeFps(
  region: AtariRegion,
): { readonly num: number; readonly den: number } {
  return region === "pal" ? ATARI_PAL_FPS : ATARI_NTSC_FPS;
}

/**
 * Resolves Atari 2600/7800 active pixel dimensions:
 * - Atari 2600: `160×228` NTSC / `160×256` PAL
 * - Atari 7800: `160×240` (`160A/B`) or `320×240` (`320A–D`)
 */
export function resolveAtariDisplayDimensions(
  model: AtariModel | AtariActiveModel,
  region: AtariRegion,
  hiRes320 = false,
): { readonly width: number; readonly height: number } {
  if (model === "atari7800") {
    return {
      width: hiRes320 ? ATARI_7800_HIGH_WIDTH : ATARI_7800_LOW_WIDTH,
      height: ATARI_7800_DISPLAY_HEIGHT,
    };
  }
  return {
    width: ATARI_2600_DISPLAY_WIDTH,
    height: region === "pal" ? ATARI_2600_PAL_HEIGHT : ATARI_2600_NTSC_HEIGHT,
  };
}

export function describeAtariDisplayMode(options?: {
  readonly model?: AtariActiveModel;
  readonly region?: AtariRegion;
  readonly hiRes320?: boolean;
  readonly phosphorBlend?: boolean;
  readonly artifactColors?: boolean;
  readonly controller?: AtariControllerMode;
}): AtariDisplayModeInfo {
  const model: AtariActiveModel = options?.model === "atari7800" ? "atari7800" : "atari2600";
  const region: AtariRegion = options?.region === "pal" ? "pal" : "ntsc";
  const phosphorBlend = Boolean(options?.phosphorBlend);
  const artifactColors = Boolean(options?.artifactColors);
  const controller: AtariControllerMode =
    options?.controller === "paddle" || options?.controller === "proline"
      ? options.controller
      : "joystick";
  const dims = resolveAtariDisplayDimensions(model, region, Boolean(options?.hiRes320));
  const fps = resolveAtariNativeFps(region);
  const hzText = (fps.num / fps.den).toFixed(2);
  const flags: string[] = [
    model === "atari7800" ? "7800 MARIA" : "2600 TIA",
    region === "pal" ? "PAL" : "NTSC",
    `${hzText} Hz`,
    "4:3",
  ];
  if (phosphorBlend) flags.push("Phosphor");
  if (artifactColors && model === "atari7800") flags.push("NTSC Artifact");
  return {
    width: dims.width,
    height: dims.height,
    model,
    region,
    phosphorBlend,
    artifactColors,
    controller,
    aspectLabel: "4:3",
    nativeFpsNum: fps.num,
    nativeFpsDen: fps.den,
    label: `${dims.width}×${dims.height} (${flags.join(" · ")})`,
  };
}

export interface LynxDisplayModeInfo {
  readonly width: number;
  readonly height: number;
  readonly model: LynxModel;
  readonly orientation: LynxOrientation;
  readonly effectiveOrientation: LynxEffectiveOrientation;
  readonly isVertical: boolean;
  readonly aspectLabel: "80:51" | "51:80";
  readonly nativeFpsNum: number;
  readonly nativeFpsDen: number;
  readonly label: string;
}

/**
 * Resolves Atari Lynx active pixel dimensions (`160×102` landscape `80:51` or
 * `102×160` Left-90° / Right-90° TATE `51:80`, `1:1` PAR).
 */
export function resolveLynxDisplayDimensions(
  orientation: LynxOrientation,
  cartHeaderOrientation: LynxEffectiveOrientation = "normal",
): {
  readonly width: number;
  readonly height: number;
  readonly aspectLabel: "80:51" | "51:80";
  readonly effectiveOrientation: LynxEffectiveOrientation;
  readonly isVertical: boolean;
} {
  const effectiveOrientation: LynxEffectiveOrientation =
    orientation === "normal" || orientation === "left-90" || orientation === "right-90"
      ? orientation
      : cartHeaderOrientation;
  const isVertical = effectiveOrientation === "left-90" || effectiveOrientation === "right-90";
  if (isVertical) {
    return {
      width: LYNX_TATE_DISPLAY_WIDTH,
      height: LYNX_TATE_DISPLAY_HEIGHT,
      aspectLabel: "51:80",
      effectiveOrientation,
      isVertical: true,
    };
  }
  return {
    width: LYNX_DISPLAY_WIDTH,
    height: LYNX_DISPLAY_HEIGHT,
    aspectLabel: "80:51",
    effectiveOrientation: "normal",
    isVertical: false,
  };
}

export function describeLynxDisplayMode(options?: {
  readonly model?: LynxModel;
  readonly orientation?: LynxOrientation;
  readonly cartHeaderOrientation?: LynxEffectiveOrientation;
  readonly autoRotateControls?: boolean;
  readonly lcdColorCorrection?: boolean;
  readonly lcdGrid?: boolean;
}): LynxDisplayModeInfo {
  const model: LynxModel = options?.model === "lynx1" ? "lynx1" : "lynx2";
  const orientation: LynxOrientation =
    options?.orientation === "normal" ||
    options?.orientation === "left-90" ||
    options?.orientation === "right-90"
      ? options.orientation
      : "auto";
  const dims = resolveLynxDisplayDimensions(
    orientation,
    options?.cartHeaderOrientation ?? "normal",
  );
  const flags: string[] = [
    model === "lynx1" ? "Lynx I Mono" : "Lynx II Stereo",
    dims.effectiveOrientation === "left-90"
      ? "TATE Left-90°"
      : dims.effectiveOrientation === "right-90"
        ? "TATE Right-90°"
        : "Normal",
    dims.aspectLabel,
  ];
  if (dims.isVertical && options?.autoRotateControls !== false) {
    flags.push("Auto-Rotate D-Pad");
  }
  if (options?.lcdColorCorrection !== false) flags.push("LCD Color");
  if (options?.lcdGrid) flags.push("Dot-Grid");
  return {
    width: dims.width,
    height: dims.height,
    model,
    orientation,
    effectiveOrientation: dims.effectiveOrientation,
    isVertical: dims.isVertical,
    aspectLabel: dims.aspectLabel,
    nativeFpsNum: LYNX_FPS.num,
    nativeFpsDen: LYNX_FPS.den,
    label: `${dims.width}×${dims.height} (${flags.join(" · ")})`,
  };
}
