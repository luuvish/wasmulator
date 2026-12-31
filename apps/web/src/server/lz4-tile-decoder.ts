// SPDX-License-Identifier: MIT
// Clean-room pure TypeScript LZ4 raw block decoder (matching lz4_flex::block::compress with NO
// size prefix), 32x32 dirty-tile RGBA framebuffer reconstructor, and adaptive Tier A / Tier B
// (WebCodecs VideoDecoder) ServerVideoPresenter with graceful Tier A fallback.

import {
  computeDisplayViewport,
  type CalibrationConfig,
} from "../renderer/calibration.js";
import {
  SERVER_DIRTY_TILE_HEADER_BYTES,
  ServerProtocolError,
  ServerVideoCodec,
  type ServerVideoPacket,
} from "./protocol.js";

/** Default H.264 codec string used for WebCodecs probing & Tier B Annex-B decode. */
export const SERVER_WEBCODECS_H264_CODEC = "avc1.42E01E";

/** Default AV1 codec string used for WebCodecs probing & Tier B OBU decode. */
export const SERVER_WEBCODECS_AV1_CODEC = "av01.0.04M.08";

/** Maximum safety cap for a single decompressed video frame buffer (64 MiB: > 4K RGBA). */
export const MAX_DECOMPRESSED_VIDEO_BYTES = 64 * 1024 * 1024;

export interface ServerWebCodecsEnv {
  readonly VideoDecoder?: WebCodecsVideoDecoderCtor;
  readonly EncodedVideoChunk?: WebCodecsEncodedVideoChunkCtor;
}

export interface ServerWebCodecsCapabilities {
  readonly h264: boolean;
  readonly av1: boolean;
}

export interface ServerCanvas2DLike {
  imageSmoothingEnabled?: boolean;
  putImageData(imageData: ImageData, dx: number, dy: number): void;
  drawImage?(image: unknown, dx: number, dy: number, dw: number, dh: number): void;
  createImageData?(width: number, height: number): ImageData;
  clearRect?(x: number, y: number, w: number, h: number): void;
}

export interface ServerCanvasStyleLike {
  width: string;
  height: string;
  objectFit?: string;
}

export interface ServerCanvasLike {
  width: number;
  height: number;
  style?: ServerCanvasStyleLike;
  getContext(contextId: "2d", options?: unknown): ServerCanvas2DLike | null;
}

export interface ServerCanvasDisplayRect {
  readonly widthPx: number;
  readonly heightPx: number;
  readonly sourceWidth: number;
  readonly sourceHeight: number;
}

/**
 * Computes the calibrated CSS display rect (`widthPx` × `heightPx`) for the Local Native Server
 * canvas using `computeDisplayViewport()` so non-square pixel arcade modes (CPS `384×224` 4:3,
 * CPS TATE `224×384` 3:4, Neo Geo `320×224` / `304×224` 4:3) and `integerScale` render at exact
 * calibrated display aspect ratios matching pure WASM mode.
 */
export function computeServerDisplayRect(
  viewportCssWidth: number,
  viewportCssHeight: number,
  sourceWidth: number,
  sourceHeight: number,
  calibration: CalibrationConfig,
  dpr = 1,
): ServerCanvasDisplayRect {
  const safeDpr = Number.isFinite(dpr) && dpr > 0 ? Math.min(4, dpr) : 1;
  const cssW = Math.max(1, Math.floor(viewportCssWidth));
  const cssH = Math.max(1, Math.floor(viewportCssHeight));
  const sw = Math.max(1, Math.floor(sourceWidth));
  const sh = Math.max(1, Math.floor(sourceHeight));
  const physW = Math.max(1, Math.floor(cssW * safeDpr));
  const physH = Math.max(1, Math.floor(cssH * safeDpr));
  const vp = computeDisplayViewport(physW, physH, sw, sh, calibration);
  const widthPx = Math.max(1, Math.min(cssW, Math.round(vp.width / safeDpr)));
  const heightPx = Math.max(1, Math.min(cssH, Math.round(vp.height / safeDpr)));
  return {
    widthPx,
    heightPx,
    sourceWidth: sw,
    sourceHeight: sh,
  };
}

export interface DirtyTileRecord {
  readonly tileX: number;
  readonly tileY: number;
  readonly tileW: number;
  readonly tileH: number;
  readonly rgba: Uint8Array;
}

export interface DisplaySurfaceSnapshot {
  readonly displayId: number;
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8ClampedArray;
  readonly lastFrameSeq: number;
  readonly lastCodec: ServerVideoCodec;
}

export interface ServerVideoPresenterStats {
  readonly tierAFrames: number;
  readonly tierBFrames: number;
  readonly tierBFallbacks: number;
  readonly tilesApplied: number;
  readonly activeCodec: ServerVideoCodec;
  readonly webCodecsDisabled: boolean;
}

export interface ServerVideoPresenterOptions {
  readonly primaryCanvas?: ServerCanvasLike | null;
  readonly secondaryCanvas?: ServerCanvasLike | null;
  readonly env?: ServerWebCodecsEnv;
  readonly onTierBFallback?: (codec: ServerVideoCodec, reason: string) => void;
}

// ---------------------------------------------------------------------------
// Clean-Room Pure-TS Raw LZ4 Block Decoder (matches lz4_flex::block::compress)
// ---------------------------------------------------------------------------

/**
 * Decompresses a raw LZ4 block (with NO leading uncompressed-size prefix, matching
 * `lz4_flex::block::compress`) into a newly allocated or caller-provided `Uint8Array`
 * of exact length `uncompressedLen`.
 *
 * Enforces strict bounds validation on input tokens, extended length chains, match
 * offsets (`1 <= offset <= op`), overlapping RLE copy semantics (`offset < matchLen`),
 * output bounds, and exact final output size.
 */
export function lz4DecompressBlock(
  compressed: Uint8Array,
  uncompressedLen: number,
  outBuffer?: Uint8Array,
): Uint8Array {
  if (
    !Number.isInteger(uncompressedLen) ||
    uncompressedLen < 0 ||
    uncompressedLen > MAX_DECOMPRESSED_VIDEO_BYTES
  ) {
    throw new ServerProtocolError(`Invalid LZ4 uncompressedLen: ${uncompressedLen}`);
  }

  const dst =
    outBuffer && outBuffer.byteLength >= uncompressedLen
      ? outBuffer.subarray(0, uncompressedLen)
      : new Uint8Array(uncompressedLen);

  const srcLen = compressed.byteLength;
  if (uncompressedLen === 0) {
    if (srcLen !== 0) {
      throw new ServerProtocolError(
        `LZ4 block has ${srcLen} bytes for uncompressedLen=0`,
      );
    }
    return dst;
  }
  if (srcLen === 0) {
    throw new ServerProtocolError(
      `LZ4 block is empty for uncompressedLen=${uncompressedLen}`,
    );
  }

  let ip = 0;
  let op = 0;

  while (ip < srcLen) {
    const token = compressed[ip++]!;

    // 1. Literal length
    let literalLen = token >>> 4;
    if (literalLen === 15) {
      let extra: number;
      do {
        if (ip >= srcLen) {
          throw new ServerProtocolError("Truncated LZ4 extended literal length");
        }
        extra = compressed[ip++]!;
        literalLen += extra;
        if (op + literalLen > uncompressedLen) {
          throw new ServerProtocolError("LZ4 literal length overflows uncompressedLen");
        }
      } while (extra === 255);
    }

    // 2. Copy literals
    if (ip + literalLen > srcLen) {
      throw new ServerProtocolError("Truncated LZ4 literal bytes");
    }
    if (op + literalLen > uncompressedLen) {
      throw new ServerProtocolError("LZ4 literal copy overflows output buffer");
    }
    if (literalLen > 0) {
      dst.set(compressed.subarray(ip, ip + literalLen), op);
      ip += literalLen;
      op += literalLen;
    }

    // End of LZ4 block: the final sequence contains literals only (no offset/match).
    if (ip === srcLen) {
      break;
    }

    // 3. Match offset (u16 LE)
    if (ip + 2 > srcLen) {
      throw new ServerProtocolError("Truncated LZ4 match offset");
    }
    const offset = compressed[ip]! | (compressed[ip + 1]! << 8);
    ip += 2;
    if (offset === 0 || offset > op) {
      throw new ServerProtocolError(
        `Invalid LZ4 match offset ${offset} at output position ${op}`,
      );
    }

    // 4. Match length
    let matchLen = (token & 0x0f) + 4;
    if ((token & 0x0f) === 15) {
      let extra: number;
      do {
        if (ip >= srcLen) {
          throw new ServerProtocolError("Truncated LZ4 extended match length");
        }
        extra = compressed[ip++]!;
        matchLen += extra;
        if (op + matchLen > uncompressedLen) {
          throw new ServerProtocolError("LZ4 match length overflows uncompressedLen");
        }
      } while (extra === 255);
    }

    if (op + matchLen > uncompressedLen) {
      throw new ServerProtocolError("LZ4 match copy overflows output buffer");
    }

    // 5. Copy match (handle overlapping RLE forward propagation when offset < matchLen)
    let matchPos = op - offset;
    if (offset >= matchLen) {
      dst.copyWithin(op, matchPos, matchPos + matchLen);
      op += matchLen;
    } else {
      for (let i = 0; i < matchLen; i++) {
        dst[op++] = dst[matchPos++]!;
      }
    }
  }

  if (op !== uncompressedLen) {
    throw new ServerProtocolError(
      `LZ4 decoded length mismatch: expected ${uncompressedLen}, decoded ${op}`,
    );
  }

  return dst;
}

// ---------------------------------------------------------------------------
// Dirty-Tile Stream Encoder / Reconstructor
// ---------------------------------------------------------------------------

/**
 * Encodes an array of dirty-tile RGBA rectangles into the canonical LocalServerProtocol v1 tile stream:
 * `tile_count` records of `u16 tile_x | u16 tile_y | u16 tile_w | u16 tile_h | [tile_w*tile_h*4 RGBA]`.
 */
export function encodeDirtyTileStream(tiles: readonly DirtyTileRecord[]): Uint8Array {
  let totalBytes = 0;
  for (const t of tiles) {
    const expectedRgba = t.tileW * t.tileH * 4;
    if (t.rgba.byteLength !== expectedRgba) {
      throw new ServerProtocolError(
        `Dirty tile RGBA length mismatch: expected ${expectedRgba}, got ${t.rgba.byteLength}`,
      );
    }
    totalBytes += SERVER_DIRTY_TILE_HEADER_BYTES + expectedRgba;
  }

  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer, out.byteOffset, totalBytes);
  let pos = 0;
  for (const t of tiles) {
    dv.setUint16(pos, t.tileX, true);
    dv.setUint16(pos + 2, t.tileY, true);
    dv.setUint16(pos + 4, t.tileW, true);
    dv.setUint16(pos + 6, t.tileH, true);
    pos += SERVER_DIRTY_TILE_HEADER_BYTES;
    out.set(t.rgba, pos);
    pos += t.rgba.byteLength;
  }
  return out;
}

/**
 * Applies `tileCount` dirty-tile RGBA records from `tileStream` directly onto a full-frame
 * RGBA `Uint8ClampedArray` framebuffer of dimensions `frameWidth x frameHeight`.
 * Returns the number of tiles applied.
 */
export function applyDirtyTilesToRgba(
  targetRgba: Uint8ClampedArray,
  frameWidth: number,
  frameHeight: number,
  tileStream: Uint8Array,
  tileCount: number,
): number {
  const expectedFbBytes = frameWidth * frameHeight * 4;
  if (targetRgba.byteLength < expectedFbBytes) {
    throw new ServerProtocolError(
      `Target RGBA framebuffer too small: need ${expectedFbBytes}, got ${targetRgba.byteLength}`,
    );
  }
  const dv = new DataView(tileStream.buffer, tileStream.byteOffset, tileStream.byteLength);
  let offset = 0;

  for (let i = 0; i < tileCount; i++) {
    if (offset + SERVER_DIRTY_TILE_HEADER_BYTES > tileStream.byteLength) {
      throw new ServerProtocolError(
        `Truncated dirty-tile header at tile ${i}/${tileCount}`,
      );
    }
    const tileX = dv.getUint16(offset, true);
    const tileY = dv.getUint16(offset + 2, true);
    const tileW = dv.getUint16(offset + 4, true);
    const tileH = dv.getUint16(offset + 6, true);
    offset += SERVER_DIRTY_TILE_HEADER_BYTES;

    if (tileW === 0 || tileH === 0) {
      throw new ServerProtocolError(
        `Dirty tile ${i} has zero dimension (${tileW}x${tileH})`,
      );
    }
    if (tileX + tileW > frameWidth || tileY + tileH > frameHeight) {
      throw new ServerProtocolError(
        `Dirty tile ${i} (${tileX},${tileY} ${tileW}x${tileH}) exceeds frame bounds ${frameWidth}x${frameHeight}`,
      );
    }

    const tileBytes = tileW * tileH * 4;
    if (offset + tileBytes > tileStream.byteLength) {
      throw new ServerProtocolError(
        `Truncated dirty-tile pixel data at tile ${i}/${tileCount}`,
      );
    }

    const rowBytes = tileW * 4;
    const strideBytes = frameWidth * 4;
    if (tileX === 0 && tileW === frameWidth) {
      targetRgba.set(
        tileStream.subarray(offset, offset + tileBytes),
        tileY * strideBytes,
      );
    } else {
      for (let row = 0; row < tileH; row++) {
        const srcOff = offset + row * rowBytes;
        const dstOff = (tileY + row) * strideBytes + tileX * 4;
        targetRgba.set(tileStream.subarray(srcOff, srcOff + rowBytes), dstOff);
      }
    }
    offset += tileBytes;
  }

  if (offset !== tileStream.byteLength) {
    throw new ServerProtocolError(
      `Dirty-tile stream has ${tileStream.byteLength - offset} unexpected trailing bytes`,
    );
  }

  return tileCount;
}

// ---------------------------------------------------------------------------
// WebCodecs Capability Probe & Adaptive ServerVideoPresenter
// ---------------------------------------------------------------------------

function resolveWebCodecsEnv(override?: ServerWebCodecsEnv): ServerWebCodecsEnv {
  if (override) return override;
  const g = globalThis as unknown as {
    VideoDecoder?: WebCodecsVideoDecoderCtor;
    EncodedVideoChunk?: WebCodecsEncodedVideoChunkCtor;
  };
  return {
    VideoDecoder: g.VideoDecoder,
    EncodedVideoChunk: g.EncodedVideoChunk,
  };
}

/**
 * Safely probes browser `WebCodecs` H.264 and AV1 decode capability without throwing in
 * unsupported browsers or headless Node test runners.
 */
export async function probeServerWebCodecsCapabilities(
  envOverride?: ServerWebCodecsEnv,
): Promise<ServerWebCodecsCapabilities> {
  const env = resolveWebCodecsEnv(envOverride);
  if (typeof env.VideoDecoder !== "function" || typeof env.EncodedVideoChunk !== "function") {
    return { h264: false, av1: false };
  }
  if (typeof env.VideoDecoder.isConfigSupported !== "function") {
    return { h264: true, av1: false };
  }

  const probe = async (codec: string): Promise<boolean> => {
    try {
      const res = await env.VideoDecoder!.isConfigSupported!({
        codec,
        codedWidth: 1280,
        codedHeight: 720,
        optimizeForLatency: true,
      });
      return Boolean(res?.supported);
    } catch {
      return false;
    }
  };

  const [h264, av1] = await Promise.all([
    probe(SERVER_WEBCODECS_H264_CODEC),
    probe(SERVER_WEBCODECS_AV1_CODEC),
  ]);
  return { h264, av1 };
}

interface DisplayBufferState {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  imageData: ImageData | null;
  lastFrameSeq: number;
  lastCodec: ServerVideoCodec;
}

interface TierBDecoderState {
  decoder: WebCodecsVideoDecoderLike;
  codec: ServerVideoCodec;
  width: number;
  height: number;
  waitingForKeyframe: boolean;
}

/**
 * Adaptive Local Native Server video presenter:
 * - Tier A (`RawRgba`, `RawDirtyTiles`, `Lz4DirtyTiles`): maintains per-`display_id` RGBA
 *   framebuffers and blits directly onto primary/secondary canvases with 100% pixel exactness.
 * - Tier B (`H264AnnexB`, `Av1Obu`): decodes via browser `WebCodecs` `VideoDecoder` directly
 *   onto canvas with automatic graceful fallback to Tier A if unavailable or on decoder error.
 */
export class ServerVideoPresenter {
  private readonly env: ServerWebCodecsEnv;
  private readonly onTierBFallback?: (codec: ServerVideoCodec, reason: string) => void;
  private primaryCanvas: ServerCanvasLike | null = null;
  private primaryCtx: ServerCanvas2DLike | null = null;
  private secondaryCanvas: ServerCanvasLike | null = null;
  private secondaryCtx: ServerCanvas2DLike | null = null;

  private readonly displays = new Map<number, DisplayBufferState>();
  private readonly decoders = new Map<number, TierBDecoderState>();
  private scratchLz4 = new Uint8Array(0);

  private tierAFrames = 0;
  private tierBFrames = 0;
  private tierBFallbacks = 0;
  private tilesApplied = 0;
  private activeCodec: ServerVideoCodec = ServerVideoCodec.RawRgba;
  private webCodecsDisabled = false;
  private disposed = false;
  private calibration: CalibrationConfig | null = null;
  private viewportCssWidth = 0;
  private viewportCssHeight = 0;
  private viewportDpr = 1;
  private lastPrimaryRect: ServerCanvasDisplayRect | null = null;

  constructor(options: ServerVideoPresenterOptions = {}) {
    this.env = resolveWebCodecsEnv(options.env);
    this.onTierBFallback = options.onTierBFallback;
    this.attachCanvases(options.primaryCanvas ?? null, options.secondaryCanvas ?? null);
  }

  attachCanvases(
    primaryCanvas: ServerCanvasLike | null,
    secondaryCanvas: ServerCanvasLike | null = null,
  ): void {
    this.primaryCanvas = primaryCanvas;
    this.primaryCtx = primaryCanvas ? primaryCanvas.getContext("2d", { alpha: false }) : null;
    this.secondaryCanvas = secondaryCanvas;
    this.secondaryCtx = secondaryCanvas ? secondaryCanvas.getContext("2d", { alpha: false }) : null;
    this.applyPrimaryCanvasCalibration();
  }

  /**
   * Configures the active `CalibrationConfig` (`parMode`, `integerScale`, `tateRotation`, etc.)
   * and CSS viewport dimensions, immediately updating the primary server canvas CSS rect.
   */
  setDisplayCalibration(
    calibration: CalibrationConfig,
    viewportCssWidth: number,
    viewportCssHeight: number,
    dpr = 1,
  ): ServerCanvasDisplayRect | null {
    this.calibration = { ...calibration };
    this.viewportCssWidth = Math.max(0, viewportCssWidth);
    this.viewportCssHeight = Math.max(0, viewportCssHeight);
    this.viewportDpr = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
    return this.applyPrimaryCanvasCalibration();
  }

  /** Returns the latest presented source dimensions `(width, height)` on the primary canvas. */
  getPrimarySourceSize(): { readonly width: number; readonly height: number } | null {
    const d0 = this.displays.get(0);
    const d1 = this.displays.get(1);
    if (d0 && d1 && !this.secondaryCanvas) {
      return {
        width: Math.max(d0.width, d1.width),
        height: d0.height + d1.height,
      };
    }
    if (d0) {
      return { width: d0.width, height: d0.height };
    }
    const dec0 = this.decoders.get(0);
    if (dec0) {
      return { width: dec0.width, height: dec0.height };
    }
    if (this.primaryCanvas && this.primaryCanvas.width > 0 && this.primaryCanvas.height > 0) {
      return { width: this.primaryCanvas.width, height: this.primaryCanvas.height };
    }
    return null;
  }

  getLastPrimaryDisplayRect(): ServerCanvasDisplayRect | null {
    return this.lastPrimaryRect;
  }

  applyPrimaryCanvasCalibration(
    fallbackWidth?: number,
    fallbackHeight?: number,
  ): ServerCanvasDisplayRect | null {
    if (!this.calibration || this.viewportCssWidth <= 0 || this.viewportCssHeight <= 0) {
      return null;
    }
    const src = this.getPrimarySourceSize();
    const sw = src?.width ?? fallbackWidth ?? 0;
    const sh = src?.height ?? fallbackHeight ?? 0;
    if (sw <= 0 || sh <= 0) return null;
    const rect = computeServerDisplayRect(
      this.viewportCssWidth,
      this.viewportCssHeight,
      sw,
      sh,
      this.calibration,
      this.viewportDpr,
    );
    this.lastPrimaryRect = rect;
    if (this.primaryCanvas?.style) {
      this.primaryCanvas.style.width = `${rect.widthPx}px`;
      this.primaryCanvas.style.height = `${rect.heightPx}px`;
      this.primaryCanvas.style.objectFit = "fill";
    }
    return rect;
  }

  /** Presents a decoded `ServerVideoPacket` for `packet.displayId`. Returns true if presented/queued. */
  presentPacket(packet: ServerVideoPacket): boolean {
    if (this.disposed) return false;
    if (packet.width === 0 || packet.height === 0) {
      throw new ServerProtocolError(
        `VideoPacket has zero dimensions (${packet.width}x${packet.height})`,
      );
    }

    if (packet.displayId === 0) {
      this.activeCodec = packet.codec;
    }
    switch (packet.codec) {
      case ServerVideoCodec.RawRgba:
      case ServerVideoCodec.RawDirtyTiles:
      case ServerVideoCodec.Lz4DirtyTiles:
        return this.presentTierA(packet);
      case ServerVideoCodec.H264AnnexB:
      case ServerVideoCodec.Av1Obu:
        return this.presentTierB(packet);
      default:
        throw new ServerProtocolError(`Unsupported VideoPacket codec: ${packet.codec as number}`);
    }
  }

  getDisplayFramebuffer(displayId = 0): DisplaySurfaceSnapshot | null {
    const state = this.displays.get(displayId);
    if (!state) return null;
    return {
      displayId,
      width: state.width,
      height: state.height,
      rgba: state.rgba,
      lastFrameSeq: state.lastFrameSeq,
      lastCodec: state.lastCodec,
    };
  }

  getStats(): ServerVideoPresenterStats {
    return {
      tierAFrames: this.tierAFrames,
      tierBFrames: this.tierBFrames,
      tierBFallbacks: this.tierBFallbacks,
      tilesApplied: this.tilesApplied,
      activeCodec: this.activeCodec,
      webCodecsDisabled: this.webCodecsDisabled,
    };
  }

  reset(): void {
    this.displays.clear();
    this.closeAllDecoders();
    this.webCodecsDisabled = false;
  }

  dispose(): void {
    this.disposed = true;
    this.displays.clear();
    this.closeAllDecoders();
    this.primaryCanvas = null;
    this.primaryCtx = null;
    this.secondaryCanvas = null;
    this.secondaryCtx = null;
  }

  private ensureDisplayState(displayId: number, width: number, height: number): DisplayBufferState {
    let state = this.displays.get(displayId);
    if (!state || state.width !== width || state.height !== height) {
      const rgba = new Uint8ClampedArray(width * height * 4);
      state = {
        width,
        height,
        rgba,
        imageData: this.createImageData(rgba, width, height, displayId),
        lastFrameSeq: 0,
        lastCodec: ServerVideoCodec.RawRgba,
      };
      this.displays.set(displayId, state);
    }
    return state;
  }

  private createImageData(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    displayId: number,
  ): ImageData | null {
    if (typeof ImageData !== "undefined") {
      try {
        return new ImageData(
          new Uint8ClampedArray(rgba.buffer as ArrayBuffer, rgba.byteOffset, rgba.byteLength),
          width,
          height,
        );
      } catch {
        // Fall through to ctx.createImageData
      }
    }
    const target = this.getCanvasAndCtx(displayId);
    if (target.ctx?.createImageData) {
      return target.ctx.createImageData(width, height);
    }
    return null;
  }

  private presentTierA(packet: ServerVideoPacket): boolean {
    const state = this.ensureDisplayState(packet.displayId, packet.width, packet.height);
    const expectedFbBytes = packet.width * packet.height * 4;

    if (packet.codec === ServerVideoCodec.RawRgba) {
      if (packet.payload.byteLength !== expectedFbBytes) {
        throw new ServerProtocolError(
          `RawRgba VideoPacket length mismatch: expected ${expectedFbBytes}, got ${packet.payload.byteLength}`,
        );
      }
      state.rgba.set(packet.payload);
    } else if (packet.codec === ServerVideoCodec.RawDirtyTiles) {
      const applied = applyDirtyTilesToRgba(
        state.rgba,
        packet.width,
        packet.height,
        packet.payload,
        packet.tileCount,
      );
      this.tilesApplied += applied;
    } else {
      // Lz4DirtyTiles
      if (this.scratchLz4.byteLength < packet.uncompressedLen) {
        this.scratchLz4 = new Uint8Array(packet.uncompressedLen);
      }
      const decompressed = lz4DecompressBlock(
        packet.payload,
        packet.uncompressedLen,
        this.scratchLz4,
      );
      const applied = applyDirtyTilesToRgba(
        state.rgba,
        packet.width,
        packet.height,
        decompressed,
        packet.tileCount,
      );
      this.tilesApplied += applied;
    }

    state.lastFrameSeq = packet.frameSeq;
    state.lastCodec = packet.codec;
    this.tierAFrames++;
    this.blitTierA(packet.displayId, state);
    return true;
  }

  private blitTierA(displayId: number, state: DisplayBufferState): void {
    const target = this.getCanvasAndCtx(displayId);
    if (!target.canvas || !target.ctx) return;

    // If display 1 has no dedicated secondary canvas, composite display 0 + display 1 stacked on primary canvas
    if (displayId === 1 && !this.secondaryCanvas && this.primaryCanvas && this.primaryCtx) {
      const d0 = this.displays.get(0);
      if (d0) {
        const compW = Math.max(d0.width, state.width);
        const compH = d0.height + state.height;
        if (this.primaryCanvas.width !== compW || this.primaryCanvas.height !== compH) {
          this.primaryCanvas.width = compW;
          this.primaryCanvas.height = compH;
        }
        this.primaryCtx.imageSmoothingEnabled = false;
        const img0 = this.syncImageData(d0, 0);
        const img1 = this.syncImageData(state, 1);
        if (img0) this.primaryCtx.putImageData(img0, Math.floor((compW - d0.width) / 2), 0);
        if (img1) {
          this.primaryCtx.putImageData(img1, Math.floor((compW - state.width) / 2), d0.height);
        }
        this.applyPrimaryCanvasCalibration(compW, compH);
      }
      return;
    }

    // If display 0 updates while a secondary display exists on the same primary canvas, keep stacked layout
    if (displayId === 0 && !this.secondaryCanvas && this.displays.has(1)) {
      const d1 = this.displays.get(1)!;
      const compW = Math.max(state.width, d1.width);
      const compH = state.height + d1.height;
      if (target.canvas.width !== compW || target.canvas.height !== compH) {
        target.canvas.width = compW;
        target.canvas.height = compH;
      }
      target.ctx.imageSmoothingEnabled = false;
      const img0 = this.syncImageData(state, 0);
      const img1 = this.syncImageData(d1, 1);
      if (img0) target.ctx.putImageData(img0, Math.floor((compW - state.width) / 2), 0);
      if (img1) target.ctx.putImageData(img1, Math.floor((compW - d1.width) / 2), state.height);
      this.applyPrimaryCanvasCalibration(compW, compH);
      return;
    }

    if (target.canvas.width !== state.width || target.canvas.height !== state.height) {
      target.canvas.width = state.width;
      target.canvas.height = state.height;
    }
    target.ctx.imageSmoothingEnabled = false;
    const img = this.syncImageData(state, displayId);
    if (img) {
      target.ctx.putImageData(img, 0, 0);
    }
    if (displayId === 0) {
      this.applyPrimaryCanvasCalibration(state.width, state.height);
    }
  }

  private syncImageData(state: DisplayBufferState, displayId: number): ImageData | null {
    if (!state.imageData) {
      state.imageData = this.createImageData(state.rgba, state.width, state.height, displayId);
    }
    if (!state.imageData) return null;
    if (state.imageData.data !== state.rgba) {
      state.imageData.data.set(state.rgba);
    }
    return state.imageData;
  }

  private presentTierB(packet: ServerVideoPacket): boolean {
    if (
      this.webCodecsDisabled ||
      typeof this.env.VideoDecoder !== "function" ||
      typeof this.env.EncodedVideoChunk !== "function"
    ) {
      this.triggerTierBFallback(
        packet.codec,
        "WebCodecs VideoDecoder unavailable in this browser; falling back to Tier A Raw/LZ4",
      );
      return false;
    }

    const decoderState = this.ensureTierBDecoder(packet.displayId, packet.codec, packet.width, packet.height);
    if (!decoderState) {
      return false;
    }

    if (decoderState.waitingForKeyframe) {
      if (!packet.keyframe) {
        return false;
      }
      decoderState.waitingForKeyframe = false;
    }

    try {
      const ChunkCtor = this.env.EncodedVideoChunk;
      const chunk = new ChunkCtor({
        type: packet.keyframe ? "key" : "delta",
        timestamp: packet.frameSeq * 16_667,
        data: packet.payload,
      });
      decoderState.decoder.decode(chunk);
      return true;
    } catch (err) {
      this.triggerTierBFallback(
        packet.codec,
        `WebCodecs decode failed: ${err instanceof Error ? err.message : String(err)}`,
      );
      return false;
    }
  }

  private ensureTierBDecoder(
    displayId: number,
    codec: ServerVideoCodec,
    width: number,
    height: number,
  ): TierBDecoderState | null {
    const existing = this.decoders.get(displayId);
    if (
      existing &&
      existing.codec === codec &&
      existing.width === width &&
      existing.height === height &&
      existing.decoder.state === "configured"
    ) {
      return existing;
    }

    if (existing) {
      try {
        if (existing.decoder.state !== "closed") {
          existing.decoder.close();
        }
      } catch {
        // Ignore close errors
      }
      this.decoders.delete(displayId);
    }

    const DecoderCtor = this.env.VideoDecoder;
    if (typeof DecoderCtor !== "function") {
      this.triggerTierBFallback(codec, "VideoDecoder constructor missing");
      return null;
    }

    try {
      const decoder = new DecoderCtor({
        output: (vf) => this.handleTierBOutputFrame(displayId, vf),
        error: (err) => {
          this.triggerTierBFallback(
            codec,
            `WebCodecs VideoDecoder error: ${err instanceof Error ? err.message : String(err)}`,
          );
        },
      });
      const codecStr =
        codec === ServerVideoCodec.Av1Obu
          ? SERVER_WEBCODECS_AV1_CODEC
          : SERVER_WEBCODECS_H264_CODEC;
      const config: WebCodecsVideoDecoderConfig = {
        codec: codecStr,
        codedWidth: width,
        codedHeight: height,
        optimizeForLatency: true,
        hardwareAcceleration: "no-preference",
        ...(codec === ServerVideoCodec.H264AnnexB ? { avc: { format: "annexb" as const } } : {}),
      };
      decoder.configure(config);
      const state: TierBDecoderState = {
        decoder,
        codec,
        width,
        height,
        waitingForKeyframe: true,
      };
      this.decoders.set(displayId, state);
      return state;
    } catch (err) {
      this.triggerTierBFallback(
        codec,
        `WebCodecs configure failed: ${err instanceof Error ? err.message : String(err)}`,
      );
      return null;
    }
  }

  private handleTierBOutputFrame(displayId: number, vf: WebCodecsVideoFrameLike): void {
    try {
      if (this.disposed) return;
      const target = this.getCanvasAndCtx(displayId);
      const w = Math.max(1, vf.displayWidth ?? vf.codedWidth);
      const h = Math.max(1, vf.displayHeight ?? vf.codedHeight);
      if (target.canvas && target.ctx?.drawImage) {
        if (target.canvas.width !== w || target.canvas.height !== h) {
          target.canvas.width = w;
          target.canvas.height = h;
        }
        target.ctx.drawImage(vf, 0, 0, w, h);
      }
      if (displayId === 0) {
        this.applyPrimaryCanvasCalibration(w, h);
      }
      this.tierBFrames++;
    } finally {
      try {
        vf.close();
      } catch {
        // Ignore close errors
      }
    }
  }

  private triggerTierBFallback(codec: ServerVideoCodec, reason: string): void {
    const alreadyDisabled = this.webCodecsDisabled;
    this.webCodecsDisabled = true;
    this.tierBFallbacks++;
    this.closeAllDecoders();
    if (!alreadyDisabled) {
      this.onTierBFallback?.(codec, reason);
    }
  }

  private closeAllDecoders(): void {
    for (const entry of this.decoders.values()) {
      try {
        if (entry.decoder.state !== "closed") {
          entry.decoder.close();
        }
      } catch {
        // Ignore
      }
    }
    this.decoders.clear();
  }

  private getCanvasAndCtx(displayId: number): {
    readonly canvas: ServerCanvasLike | null;
    readonly ctx: ServerCanvas2DLike | null;
  } {
    if (displayId === 1 && this.secondaryCanvas && this.secondaryCtx) {
      return { canvas: this.secondaryCanvas, ctx: this.secondaryCtx };
    }
    return { canvas: this.primaryCanvas, ctx: this.primaryCtx };
  }
}
