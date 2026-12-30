// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import test from "node:test";
import {
  applyDirtyTilesToRgba,
  BridgeVideoPresenter,
  encodeDirtyTileStream,
  lz4DecompressBlock,
  probeBridgeWebCodecsCapabilities,
  type BridgeCanvasLike,
  type DirtyTileRecord,
} from "../src/bridge/lz4-tile-decoder.js";
import { BridgeVideoCodec } from "../src/bridge/protocol.js";

/** Helper to encode an arbitrary literal-only raw LZ4 block (matches lz4_flex raw block spec). */
function buildLz4LiteralOnlyBlock(data: Uint8Array): Uint8Array {
  const out: number[] = [];
  const len = data.byteLength;
  if (len === 0) return new Uint8Array(0);
  if (len < 15) {
    out.push(len << 4);
  } else {
    out.push(15 << 4);
    let rem = len - 15;
    while (rem >= 255) {
      out.push(255);
      rem -= 255;
    }
    out.push(rem);
  }
  for (let i = 0; i < len; i++) out.push(data[i]!);
  return Uint8Array.from(out);
}

/**
 * Helper to encode a raw LZ4 sequence with optional extended literal/match lengths
 * plus a trailing literal sequence (for exercising exact LZ4 raw block edge cases).
 */
function buildLz4Sequence(
  literals: Uint8Array,
  matchOffset: number,
  matchLen: number,
  trailingLiterals: Uint8Array,
): Uint8Array {
  const out: number[] = [];
  const litToken = Math.min(15, literals.byteLength);
  const matchBase = matchLen - 4;
  assert.ok(matchBase >= 0);
  const matchToken = Math.min(15, matchBase);
  out.push((litToken << 4) | matchToken);

  if (litToken === 15) {
    let rem = literals.byteLength - 15;
    while (rem >= 255) {
      out.push(255);
      rem -= 255;
    }
    out.push(rem);
  }
  for (let i = 0; i < literals.byteLength; i++) out.push(literals[i]!);

  out.push(matchOffset & 0xff, (matchOffset >>> 8) & 0xff);

  if (matchToken === 15) {
    let rem = matchBase - 15;
    while (rem >= 255) {
      out.push(255);
      rem -= 255;
    }
    out.push(rem);
  }

  // Trailing literal-only sequence
  if (trailingLiterals.byteLength > 0) {
    const tail = buildLz4LiteralOnlyBlock(trailingLiterals);
    for (let i = 0; i < tail.byteLength; i++) out.push(tail[i]!);
  }
  return Uint8Array.from(out);
}

test("lz4DecompressBlock decodes empty, short/long literals, short/long matches, and overlapping RLE matches bit-exact", () => {
  // 1. Empty block
  assert.deepEqual(Array.from(lz4DecompressBlock(new Uint8Array(0), 0)), []);

  // 2. Short literals only (< 15 bytes)
  const shortLit = new Uint8Array([1, 2, 3, 4, 5, 6, 7]);
  assert.deepEqual(
    Array.from(lz4DecompressBlock(buildLz4LiteralOnlyBlock(shortLit), shortLit.byteLength)),
    Array.from(shortLit),
  );

  // 3. Long literals (>= 15 bytes and >= 270 bytes with multi-byte 255 extension chain)
  const longLit = new Uint8Array(600);
  for (let i = 0; i < longLit.byteLength; i++) longLit[i] = (i * 13 + 7) & 0xff;
  assert.deepEqual(
    Array.from(lz4DecompressBlock(buildLz4LiteralOnlyBlock(longLit), longLit.byteLength)),
    Array.from(longLit),
  );

  // 4. Short non-overlapping match
  const litA = new Uint8Array([0x10, 0x20, 0x30, 0x40, 0x50, 0x60]);
  const tailA = new Uint8Array([0xaa, 0xbb]);
  // Copy 4 bytes starting at offset 6 -> [0x10, 0x20, 0x30, 0x40]
  const blockA = buildLz4Sequence(litA, 6, 4, tailA);
  const outA = lz4DecompressBlock(blockA, litA.byteLength + 4 + tailA.byteLength);
  assert.deepEqual(
    Array.from(outA),
    [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x10, 0x20, 0x30, 0x40, 0xaa, 0xbb],
  );

  // 5. Overlapping RLE match with offset = 1 (byte fill) and extended match length (> 274 bytes)
  const rle1Block = buildLz4Sequence(new Uint8Array([0x7f]), 1, 320, new Uint8Array([0xee]));
  const rle1Out = lz4DecompressBlock(rle1Block, 1 + 320 + 1);
  assert.equal(rle1Out.byteLength, 322);
  for (let i = 0; i < 321; i++) assert.equal(rle1Out[i], 0x7f);
  assert.equal(rle1Out[321], 0xee);

  // 6. Overlapping RGBA pixel RLE match with offset = 4 (exact pattern emitted by lz4_flex on solid tiles!)
  const pixel = new Uint8Array([0x12, 0x34, 0x56, 0xff]);
  const rgbaRepeatCount = 32 * 32 - 1; // 1023 repeated pixels = 4092 bytes
  const rgbaTileRle = buildLz4Sequence(pixel, 4, rgbaRepeatCount * 4, new Uint8Array(0));
  const rgbaOut = lz4DecompressBlock(rgbaTileRle, 32 * 32 * 4);
  assert.equal(rgbaOut.byteLength, 4096);
  for (let px = 0; px < 1024; px++) {
    assert.equal(rgbaOut[px * 4 + 0], 0x12);
    assert.equal(rgbaOut[px * 4 + 1], 0x34);
    assert.equal(rgbaOut[px * 4 + 2], 0x56);
    assert.equal(rgbaOut[px * 4 + 3], 0xff);
  }
});

test("lz4DecompressBlock rejects malformed streams with strict bounds checks", () => {
  // Non-empty compressed input for uncompressedLen = 0
  assert.throws(() => lz4DecompressBlock(new Uint8Array([0x00]), 0), /uncompressedLen=0/);
  // Empty compressed input for uncompressedLen > 0
  assert.throws(() => lz4DecompressBlock(new Uint8Array(0), 10), /empty/);
  // Truncated extended literal length (token 0xf0 without extra byte)
  assert.throws(() => lz4DecompressBlock(new Uint8Array([0xf0]), 20), /Truncated LZ4 extended literal/);
  // Truncated literal bytes (token 0x50 expects 5 literal bytes, only 2 present)
  assert.throws(() => lz4DecompressBlock(new Uint8Array([0x50, 1, 2]), 5), /Truncated LZ4 literal/);
  // Literal overflow beyond uncompressedLen
  assert.throws(() => lz4DecompressBlock(new Uint8Array([0x40, 1, 2, 3, 4]), 3), /overflows/);
  // Match offset = 0 (invalid)
  assert.throws(() => lz4DecompressBlock(new Uint8Array([0x10, 0xaa, 0x00, 0x00]), 5), /Invalid LZ4 match offset/);
  // Match offset > op (underflow before buffer start)
  assert.throws(() => lz4DecompressBlock(new Uint8Array([0x10, 0xaa, 0x05, 0x00]), 5), /Invalid LZ4 match offset/);
  // Truncated match offset (only 1 byte instead of 2)
  assert.throws(() => lz4DecompressBlock(new Uint8Array([0x10, 0xaa, 0x01]), 5), /Truncated LZ4 match offset/);
  // Truncated extended match length
  assert.throws(() => lz4DecompressBlock(new Uint8Array([0x1f, 0xaa, 0x01, 0x00]), 30), /Truncated LZ4 extended match/);
  // Match copy overflows uncompressedLen
  assert.throws(() => lz4DecompressBlock(new Uint8Array([0x10, 0xaa, 0x01, 0x00]), 4), /overflows/);
  // Final output shorter than declared uncompressedLen
  assert.throws(() => lz4DecompressBlock(new Uint8Array([0x20, 0xaa, 0xbb]), 4), /length mismatch/);
});

test("32x32 dirty-tile framebuffer reconstruction (RawRgba + RawDirtyTiles + Lz4DirtyTiles) is 100% pixel-exact", () => {
  const width = 256;
  const height = 240; // 240 % 32 == 16 -> tests partial edge tile height!
  const refFb = new Uint8ClampedArray(width * height * 4);

  // Fill initial reference frame with a known gradient
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      refFb[idx + 0] = x & 0xff;
      refFb[idx + 1] = y & 0xff;
      refFb[idx + 2] = (x ^ y) & 0xff;
      refFb[idx + 3] = 0xff;
    }
  }

  let blitCount = 0;
  const fakeCanvas: BridgeCanvasLike = {
    width: 1,
    height: 1,
    getContext() {
      return {
        imageSmoothingEnabled: true,
        createImageData(w: number, h: number) {
          return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) } as ImageData;
        },
        putImageData() {
          blitCount++;
        },
      };
    },
  };

  const presenter = new BridgeVideoPresenter({ primaryCanvas: fakeCanvas });

  // Frame 1: full RawRgba
  presenter.presentPacket({
    frameSeq: 1,
    displayId: 0,
    codec: BridgeVideoCodec.RawRgba,
    width,
    height,
    tileSize: 32,
    tileCount: 0,
    uncompressedLen: refFb.byteLength,
    keyframe: true,
    payload: new Uint8Array(refFb.buffer.slice(0)),
  });
  assert.equal(blitCount, 1);
  assert.equal(fakeCanvas.width, width);
  assert.equal(fakeCanvas.height, height);

  // Frame 2: update two dirty tiles via RawDirtyTiles:
  // Tile A: interior 32x32 at (64, 32)
  // Tile B: bottom-right partial edge tile 32x16 at (224, 224)
  const tileA = new Uint8Array(32 * 32 * 4);
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 32; x++) {
      const dst = ((32 + y) * width + (64 + x)) * 4;
      const src = (y * 32 + x) * 4;
      const r = 200;
      const g = (x * 7) & 0xff;
      const b = (y * 5) & 0xff;
      tileA[src] = refFb[dst] = r;
      tileA[src + 1] = refFb[dst + 1] = g;
      tileA[src + 2] = refFb[dst + 2] = b;
      tileA[src + 3] = refFb[dst + 3] = 255;
    }
  }
  const tileB = new Uint8Array(32 * 16 * 4);
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 32; x++) {
      const dst = ((224 + y) * width + (224 + x)) * 4;
      const src = (y * 32 + x) * 4;
      tileB[src] = refFb[dst] = 0x33;
      tileB[src + 1] = refFb[dst + 1] = 0xcc;
      tileB[src + 2] = refFb[dst + 2] = 0x99;
      tileB[src + 3] = refFb[dst + 3] = 0xff;
    }
  }
  const rawTileStream = encodeDirtyTileStream([
    { tileX: 64, tileY: 32, tileW: 32, tileH: 32, rgba: tileA },
    { tileX: 224, tileY: 224, tileW: 32, tileH: 16, rgba: tileB },
  ]);

  presenter.presentPacket({
    frameSeq: 2,
    displayId: 0,
    codec: BridgeVideoCodec.RawDirtyTiles,
    width,
    height,
    tileSize: 32,
    tileCount: 2,
    uncompressedLen: rawTileStream.byteLength,
    keyframe: false,
    payload: rawTileStream,
  });

  const fb2 = presenter.getDisplayFramebuffer(0)!;
  assert.deepEqual(Array.from(fb2.rgba), Array.from(refFb));

  // Frame 3: update tile (0, 0, 32x32) via Lz4DirtyTiles using RLE-compressed solid cyan pixel
  const tileC = new Uint8Array(32 * 32 * 4);
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 32; x++) {
      const dst = (y * width + x) * 4;
      const src = (y * 32 + x) * 4;
      tileC[src] = refFb[dst] = 0x00;
      tileC[src + 1] = refFb[dst + 1] = 0xee;
      tileC[src + 2] = refFb[dst + 2] = 0xff;
      tileC[src + 3] = refFb[dst + 3] = 0xff;
    }
  }
  const tileCRecord: DirtyTileRecord = { tileX: 0, tileY: 0, tileW: 32, tileH: 32, rgba: tileC };
  const tileCUncompressed = encodeDirtyTileStream([tileCRecord]);
  // Compress tile header (8B) + first pixel (4B) as 12 literals, then match offset=4 for remaining 4092 bytes!
  const lz4TilePayload = buildLz4Sequence(
    tileCUncompressed.subarray(0, 12),
    4,
    32 * 32 * 4 - 4,
    new Uint8Array(0),
  );
  assert.ok(lz4TilePayload.byteLength < 64, "LZ4 solid tile should compress dramatically");

  presenter.presentPacket({
    frameSeq: 3,
    displayId: 0,
    codec: BridgeVideoCodec.Lz4DirtyTiles,
    width,
    height,
    tileSize: 32,
    tileCount: 1,
    uncompressedLen: tileCUncompressed.byteLength,
    keyframe: false,
    payload: lz4TilePayload,
  });

  const fb3 = presenter.getDisplayFramebuffer(0)!;
  assert.deepEqual(Array.from(fb3.rgba), Array.from(refFb));
  assert.equal(presenter.getStats().tierAFrames, 3);
  assert.equal(presenter.getStats().tilesApplied, 3);

  // Frame 4: secondary display (display_id = 1, e.g. NDS bottom screen / VMU 48x32 LCD) composites cleanly
  const vmuRgba = new Uint8Array(48 * 32 * 4);
  vmuRgba.fill(0x77);
  presenter.presentPacket({
    frameSeq: 4,
    displayId: 1,
    codec: BridgeVideoCodec.RawRgba,
    width: 48,
    height: 32,
    tileSize: 32,
    tileCount: 0,
    uncompressedLen: vmuRgba.byteLength,
    keyframe: true,
    payload: vmuRgba,
  });
  const fbSecondary = presenter.getDisplayFramebuffer(1)!;
  assert.equal(fbSecondary.width, 48);
  assert.equal(fbSecondary.height, 32);
  assert.equal(fbSecondary.rgba[0], 0x77);
  assert.equal(fakeCanvas.width, 256);
  assert.equal(fakeCanvas.height, 240 + 32);

  // Reject out-of-bounds dirty tile cleanly
  const oobTile = encodeDirtyTileStream([
    { tileX: 240, tileY: 0, tileW: 32, tileH: 32, rgba: new Uint8Array(32 * 32 * 4) },
  ]);
  assert.throws(
    () => applyDirtyTilesToRgba(new Uint8ClampedArray(width * height * 4), width, height, oobTile, 1),
    /exceeds frame bounds/,
  );

  presenter.dispose();
});

test("BridgeVideoPresenter decodes Tier B WebCodecs H.264/AV1 with keyframe gating and falls back gracefully when unavailable", async () => {
  // 1. Graceful fallback when WebCodecs is unavailable
  const capsAbsent = await probeBridgeWebCodecsCapabilities({});
  assert.deepEqual(capsAbsent, { h264: false, av1: false });

  let fallbackReasons: string[] = [];
  const noWebCodecsPresenter = new BridgeVideoPresenter({
    env: {},
    onTierBFallback: (_codec, reason) => fallbackReasons.push(reason),
  });
  const okAbsent = noWebCodecsPresenter.presentPacket({
    frameSeq: 1,
    displayId: 0,
    codec: BridgeVideoCodec.H264AnnexB,
    width: 1280,
    height: 720,
    tileSize: 0,
    tileCount: 0,
    uncompressedLen: 0,
    keyframe: true,
    payload: new Uint8Array([0, 0, 0, 1, 0x65]),
  });
  assert.equal(okAbsent, false);
  assert.equal(fallbackReasons.length, 1);
  assert.equal(noWebCodecsPresenter.getStats().tierBFallbacks, 1);

  // 2. Mock WebCodecs VideoDecoder verifying keyframe gating, drawImage, and VideoFrame.close()
  let drawnCount = 0;
  let closedFrames = 0;
  let configuredCodec = "";

  class MockEncodedVideoChunk {
    readonly type: "key" | "delta";
    readonly timestamp: number;
    readonly data: Uint8Array;
    constructor(init: { type: "key" | "delta"; timestamp: number; data: ArrayBufferView | ArrayBufferLike }) {
      this.type = init.type;
      this.timestamp = init.timestamp;
      this.data =
        init.data instanceof Uint8Array
          ? init.data
          : new Uint8Array(init.data as ArrayBuffer);
    }
  }

  class MockVideoDecoder {
    state: "unconfigured" | "configured" | "closed" = "unconfigured";
    decodeQueueSize = 0;
    private readonly outputCb: (frame: WebCodecsVideoFrameLike) => void;
    constructor(init: { output: (frame: WebCodecsVideoFrameLike) => void; error: (err: unknown) => void }) {
      this.outputCb = init.output;
    }
    static async isConfigSupported(cfg: { codec: string }): Promise<{ supported: boolean }> {
      return { supported: cfg.codec.startsWith("avc1.") };
    }
    configure(cfg: { codec: string }): void {
      configuredCodec = cfg.codec;
      this.state = "configured";
    }
    decode(chunk: unknown): void {
      const c = chunk as MockEncodedVideoChunk;
      this.outputCb({
        codedWidth: 1280,
        codedHeight: 720,
        displayWidth: 1280,
        displayHeight: 720,
        timestamp: c.timestamp,
        close() {
          closedFrames++;
        },
      });
    }
    async flush(): Promise<void> {}
    reset(): void {
      this.state = "unconfigured";
    }
    close(): void {
      this.state = "closed";
    }
  }

  const env = {
    VideoDecoder: MockVideoDecoder as unknown as WebCodecsVideoDecoderCtor,
    EncodedVideoChunk: MockEncodedVideoChunk as unknown as WebCodecsEncodedVideoChunkCtor,
  };
  const caps = await probeBridgeWebCodecsCapabilities(env);
  assert.deepEqual(caps, { h264: true, av1: false });

  const mockCanvas: BridgeCanvasLike = {
    width: 640,
    height: 480,
    getContext() {
      return {
        putImageData() {},
        drawImage() {
          drawnCount++;
        },
      };
    },
  };

  const presenter = new BridgeVideoPresenter({ primaryCanvas: mockCanvas, env });

  // Delta frame before first keyframe is ignored cleanly
  const deltaFirst = presenter.presentPacket({
    frameSeq: 1,
    displayId: 0,
    codec: BridgeVideoCodec.H264AnnexB,
    width: 1280,
    height: 720,
    tileSize: 0,
    tileCount: 0,
    uncompressedLen: 0,
    keyframe: false,
    payload: new Uint8Array([0, 0, 0, 1, 0x41]),
  });
  assert.equal(deltaFirst, false);
  assert.equal(drawnCount, 0);

  // Keyframe configures and decodes immediately
  const keyOk = presenter.presentPacket({
    frameSeq: 2,
    displayId: 0,
    codec: BridgeVideoCodec.H264AnnexB,
    width: 1280,
    height: 720,
    tileSize: 0,
    tileCount: 0,
    uncompressedLen: 0,
    keyframe: true,
    payload: new Uint8Array([0, 0, 0, 1, 0x65]),
  });
  assert.equal(keyOk, true);
  assert.ok(configuredCodec.startsWith("avc1."));
  assert.equal(drawnCount, 1);
  assert.equal(closedFrames, 1);
  assert.equal(mockCanvas.width, 1280);
  assert.equal(mockCanvas.height, 720);
  assert.equal(presenter.getStats().tierBFrames, 1);

  presenter.dispose();
});
