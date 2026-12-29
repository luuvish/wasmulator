// SPDX-License-Identifier: MIT
// Display calibration utilities: PAR (8:7 / 1:1 / 4:3), NES overscan crop,
// MSX & SNES dynamic hi-res (512px) / interlace (424i/448i) aspect preservation + Bob/Weave UV,
// clean-room mathematical NTSC YIQ 64-color palette, and user .pal file parser.

import type {
  InterlaceField,
  SnesDeinterlaceMode,
  SystemSlug,
  VideoSurfaceView,
} from "../abi/types.js";

export type ParMode = "8:7" | "1:1" | "4:3";

export interface CalibrationConfig {
  parMode: ParMode;
  overscanCrop: boolean; // NES 8px top & bottom crop (256x240 -> 256x224)
  integerScale: boolean;
  lcdColorCorrection: boolean; // NDS/handheld gamma curve
  dualScreenLayout: "stacked" | "side-by-side" | "hybrid";
  hingeGapPx: number;
  scale3d: 1 | 2 | 3 | 4;
  pseudoHiresBlend?: boolean;
  deinterlace?: SnesDeinterlaceMode;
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
  const base = createDefaultCalibration();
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
    case "nes":
    default:
      return { ...base, ...overrides };
  }
}

/**
 * Computes logical display dimensions for 15 kHz retro modes where 512px hi-res horizontal dots
 * and 424i/448i/478i interlaced fields occupy the exact same CRT screen geometry as 256px / 224p.
 */
export function resolveLogicalDisplaySize(
  sourceWidth: number,
  sourceHeight: number,
): { readonly logicalWidth: number; readonly logicalHeight: number; readonly isHiRes: boolean; readonly isInterlacedHeight: boolean } {
  const sw = Math.max(1, sourceWidth | 0);
  const sh = Math.max(1, sourceHeight | 0);
  const isHiRes = sw === 512;
  const isInterlacedHeight = sh >= 400 && (sw === 256 || sw === 512);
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
export function describeFramePresentation(surface: VideoSurfaceView): FramePresentationMeta {
  const width = Math.max(1, surface.width | 0);
  const height = Math.max(1, surface.height | 0);
  const { logicalWidth, logicalHeight, isHiRes, isInterlacedHeight } = resolveLogicalDisplaySize(
    width,
    height,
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

  // NES overscan crop removes 8px from top and 8px from bottom when source is 240px tall
  const cropY = config.overscanCrop && sh === 240 ? 8 : 0;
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

  const { logicalWidth, logicalHeight } = resolveLogicalDisplaySize(sw, visibleHeight);

  let targetAspect: number;
  switch (config.parMode) {
    case "8:7":
      targetAspect = (logicalWidth * (8 / 7)) / logicalHeight;
      break;
    case "1:1":
      targetAspect = logicalWidth / logicalHeight;
      break;
    case "4:3":
      targetAspect = 4 / 3;
      break;
  }

  let width: number;
  let height: number;

  if (config.integerScale) {
    const scaleY = Math.max(1, Math.floor(ch / logicalHeight));
    const parScaleX =
      config.parMode === "8:7"
        ? 8 / 7
        : config.parMode === "4:3"
          ? (4 / 3) * (logicalHeight / logicalWidth)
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
