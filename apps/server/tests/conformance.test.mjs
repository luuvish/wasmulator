// SPDX-License-Identifier: MIT
// Reusable Dual-Host LocalServerProtocol v1 Conformance Test Suite (zero external dependencies).
// Always verifies `@wasmulator/server` (`napi-node`), and when `WASMULATOR_RUST_CLI_BIN` is set,
// runs the exact same wire-protocol, security, media, and emulation conformance assertions
// against `wasmulator serve` (`rust-cli`) and verifies cross-host parity.

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import {
  NativeServerHandle,
  availableSystems,
  protocolVersion,
  resolveNativeAddonPath,
  startServer,
} from "../index.mjs";
import { parseServerCliArgs } from "../bin/wasmulator-server.mjs";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const PKG_DIR = path.resolve(TESTS_DIR, "..");
const REPO_ROOT = path.resolve(PKG_DIR, "..", "..");
const NODE_SERVER_BIN = path.join(PKG_DIR, "bin", "wasmulator-server.mjs");

const WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

// ---------------------------------------------------------------------------
// LocalServerProtocol v1 Constants & Clean-Room Binary Wire Codec
// ---------------------------------------------------------------------------

const PROTOCOL_VERSION = 1;
const PROTOCOL_HEALTH_ID = "LocalServerProtocol/1";
const ENVELOPE_HEADER_LEN = 8;
const FLAG_KEYFRAME = 0x01;

const Channel = Object.freeze({
  Control: 0,
  Input: 1,
  Video: 2,
  Audio: 3,
  BlockIo: 4,
  Telemetry: 5,
});

const MsgType = Object.freeze({
  Hello: 0x01,
  AuthOk: 0x02,
  Error: 0x03,
  ControlReq: 0x04,
  ControlResp: 0x05,
  InputPacket: 0x10,
  VideoPacket: 0x20,
  AudioPacket: 0x30,
  AudioWatermark: 0x31,
  BlockReadReq: 0x40,
  BlockReadResp: 0x41,
  FrameMeta: 0x50,
});

const VideoCodec = Object.freeze({
  RawRgba: 0,
  RawDirtyTiles: 1,
  Lz4DirtyTiles: 2,
  H264AnnexB: 3,
  Av1Obu: 4,
});

const AudioSampleFormat = Object.freeze({
  F32Le: 0,
  I16Le: 1,
});

const BlockReadStatus = Object.freeze({
  Ok: 0,
  Eof: 1,
  IoError: 2,
});

const VALID_GPU_BACKENDS = new Set([
  "wgpu-metal",
  "wgpu-vulkan",
  "wgpu-dx12",
  "software-fallback",
]);
const VALID_JIT_BACKENDS = new Set(["cranelift", "ir-interpreter"]);

const EXPECTED_SYSTEMS_SUBSET = [
  "nes",
  "msx",
  "snes",
  "nds",
  "psp",
  "gba",
  "gb",
  "psx",
  "pce",
  "pc88",
  "md",
  "32x",
  "sms",
  "x68k",
  "pc98",
  "n64",
  "dc",
  "saturn",
  "neogeo",
  "cps",
  "ws",
  "ngp",
  "vb",
  "dos",
  "fmtowns",
  "mcd",
  "c64",
  "amiga",
  "coleco",
  "atari",
  "lynx",
];

function encodeEnvelope(msgType, flags, channel, payloadBuf) {
  const out = Buffer.allocUnsafe(ENVELOPE_HEADER_LEN + payloadBuf.length);
  out.writeUInt8(msgType, 0);
  out.writeUInt8(flags, 1);
  out.writeUInt16LE(channel, 2);
  out.writeUInt32LE(payloadBuf.length, 4);
  payloadBuf.copy(out, ENVELOPE_HEADER_LEN);
  return out;
}

function encodeJsonMsg(msgType, obj) {
  const body = Buffer.from(JSON.stringify(obj), "utf8");
  return encodeEnvelope(msgType, 0, Channel.Control, body);
}

function encodeInputPacket(inputSeq, clientTsUs, inputFrame128 = Buffer.alloc(128)) {
  assert.equal(inputFrame128.length, 128, "InputFrame must be exact 128 bytes");
  const body = Buffer.alloc(140);
  body.writeUInt32LE(inputSeq >>> 0, 0);
  body.writeBigUInt64LE(BigInt(clientTsUs), 4);
  inputFrame128.copy(body, 12);
  return encodeEnvelope(MsgType.InputPacket, 0, Channel.Input, body);
}

function encodeAudioWatermark(bufferedFrames, capacityFrames) {
  const body = Buffer.alloc(8);
  body.writeUInt32LE(bufferedFrames >>> 0, 0);
  body.writeUInt32LE(capacityFrames >>> 0, 4);
  return encodeEnvelope(MsgType.AudioWatermark, 0, Channel.Audio, body);
}

function encodeBlockReadResp(reqId, status, dataBuf) {
  const body = Buffer.allocUnsafe(9 + dataBuf.length);
  body.writeUInt32LE(reqId >>> 0, 0);
  body.writeUInt8(status & 0xff, 4);
  body.writeUInt32LE(dataBuf.length >>> 0, 5);
  dataBuf.copy(body, 9);
  return encodeEnvelope(MsgType.BlockReadResp, 0, Channel.BlockIo, body);
}

function decodeServerMessage(buf) {
  assert.ok(buf.length >= ENVELOPE_HEADER_LEN, `envelope truncated: ${buf.length}`);
  const msgType = buf.readUInt8(0);
  const flags = buf.readUInt8(1);
  const channel = buf.readUInt16LE(2);
  const payloadLen = buf.readUInt32LE(4);
  assert.equal(
    buf.length,
    ENVELOPE_HEADER_LEN + payloadLen,
    `envelope length mismatch: got ${buf.length}, expected ${ENVELOPE_HEADER_LEN + payloadLen}`,
  );
  const body = buf.subarray(ENVELOPE_HEADER_LEN);

  switch (msgType) {
    case MsgType.Hello:
    case MsgType.AuthOk:
    case MsgType.Error:
    case MsgType.ControlReq:
    case MsgType.ControlResp:
      assert.equal(channel, Channel.Control);
      return { msgType, flags, channel, payload: JSON.parse(body.toString("utf8")) };

    case MsgType.VideoPacket: {
      assert.equal(channel, Channel.Video);
      assert.ok(body.length >= 20, `VideoPacket header truncated: ${body.length}`);
      return {
        msgType,
        flags,
        channel,
        payload: {
          frameSeq: body.readUInt32LE(0),
          displayId: body.readUInt8(4),
          codec: body.readUInt8(5),
          width: body.readUInt16LE(6),
          height: body.readUInt16LE(8),
          tileSize: body.readUInt16LE(10),
          tileCount: body.readUInt32LE(12),
          uncompressedLen: body.readUInt32LE(16),
          isKeyframe: (flags & FLAG_KEYFRAME) !== 0,
          data: body.subarray(20),
        },
      };
    }

    case MsgType.AudioPacket: {
      assert.equal(channel, Channel.Audio);
      assert.ok(body.length >= 12, `AudioPacket header truncated: ${body.length}`);
      const frameSeq = body.readUInt32LE(0);
      const sampleRate = body.readUInt32LE(4);
      const channels = body.readUInt8(8);
      const sampleFormat = body.readUInt8(9);
      const sampleFrames = body.readUInt16LE(10);
      const pcmBytes = body.subarray(12);
      const sampleWidth = sampleFormat === AudioSampleFormat.F32Le ? 4 : 2;
      assert.equal(
        pcmBytes.length,
        sampleFrames * channels * sampleWidth,
        "AudioPacket PCM length mismatch",
      );
      return {
        msgType,
        flags,
        channel,
        payload: { frameSeq, sampleRate, channels, sampleFormat, sampleFrames, pcmBytes },
      };
    }

    case MsgType.BlockReadReq: {
      assert.equal(channel, Channel.BlockIo);
      assert.equal(body.length, 20, `BlockReadReq must be 20B, got ${body.length}`);
      return {
        msgType,
        flags,
        channel,
        payload: {
          reqId: body.readUInt32LE(0),
          slotId: body.readUInt8(4),
          offset: body.readBigUInt64LE(8),
          length: body.readUInt32LE(16),
        },
      };
    }

    case MsgType.FrameMeta: {
      assert.equal(channel, Channel.Telemetry);
      assert.equal(body.length, 48, `FrameMeta must be exact 48B, got ${body.length}`);
      const rumble = [
        [body.readUInt8(4), body.readUInt8(5)],
        [body.readUInt8(6), body.readUInt8(7)],
        [body.readUInt8(8), body.readUInt8(9)],
        [body.readUInt8(10), body.readUInt8(11)],
      ];
      return {
        msgType,
        flags,
        channel,
        payload: {
          frameSeq: body.readUInt32LE(0),
          rumble,
          coreMs: body.readFloatLE(12),
          gpuMs: body.readFloatLE(16),
          encodeMs: body.readFloatLE(20),
          jitMode: body.readUInt8(24),
          videoTier: body.readUInt8(25),
          gpuBackend: body.readUInt8(26),
          metaFlags: body.readUInt8(27),
          rewindUsedKiB: body.readUInt32LE(28),
          rewindCapKiB: body.readUInt32LE(32),
          rewindFrames: body.readUInt32LE(36),
          cyclesExecuted: body.readBigUInt64LE(40),
        },
      };
    }

    default:
      throw new Error(`Unexpected LocalServerProtocol msgType 0x${msgType.toString(16)}`);
  }
}

// ---------------------------------------------------------------------------
// Clean-Room Raw LZ4 Block Decoder + Tier A Dirty-Tile Framebuffer Decoder
// ---------------------------------------------------------------------------

function lz4DecompressRawBlock(src, uncompressedLen) {
  const dst = new Uint8Array(uncompressedLen);
  if (uncompressedLen === 0) {
    assert.equal(src.length, 0);
    return dst;
  }
  let ip = 0;
  let op = 0;
  while (ip < src.length) {
    const token = src[ip++];
    let litLen = token >>> 4;
    if (litLen === 15) {
      let extra;
      do {
        assert.ok(ip < src.length, "truncated LZ4 literal len");
        extra = src[ip++];
        litLen += extra;
      } while (extra === 255);
    }
    assert.ok(ip + litLen <= src.length, "truncated LZ4 literals");
    assert.ok(op + litLen <= uncompressedLen, "LZ4 literal overflow");
    dst.set(src.subarray(ip, ip + litLen), op);
    ip += litLen;
    op += litLen;

    if (ip === src.length) break;

    assert.ok(ip + 2 <= src.length, "truncated LZ4 match offset");
    const offset = src[ip] | (src[ip + 1] << 8);
    ip += 2;
    assert.ok(offset >= 1 && offset <= op, `invalid LZ4 offset ${offset} at op=${op}`);

    let matchLen = (token & 0x0f) + 4;
    if ((token & 0x0f) === 15) {
      let extra;
      do {
        assert.ok(ip < src.length, "truncated LZ4 match len");
        extra = src[ip++];
        matchLen += extra;
      } while (extra === 255);
    }
    assert.ok(op + matchLen <= uncompressedLen, "LZ4 match overflow");

    let matchPos = op - offset;
    for (let i = 0; i < matchLen; i++) {
      dst[op++] = dst[matchPos++];
    }
  }
  assert.equal(op, uncompressedLen, `LZ4 decoded ${op} != expected ${uncompressedLen}`);
  return dst;
}

class TierADecoder {
  constructor() {
    this.displays = new Map();
  }

  apply(videoPkt) {
    const { displayId, width, height, codec, tileCount, uncompressedLen, data } = videoPkt;
    const expectedBytes = width * height * 4;
    let state = this.displays.get(displayId);
    if (!state || state.width !== width || state.height !== height) {
      state = { width, height, rgba: new Uint8Array(expectedBytes) };
      this.displays.set(displayId, state);
    }

    if (codec === VideoCodec.RawRgba) {
      assert.equal(data.length, expectedBytes, "RawRgba payload byte length mismatch");
      state.rgba.set(data);
      return state;
    }

    assert.ok(
      codec === VideoCodec.RawDirtyTiles || codec === VideoCodec.Lz4DirtyTiles,
      `Expected Tier A lossless codec (0..2), got ${codec}`,
    );

    const tileStream =
      codec === VideoCodec.Lz4DirtyTiles
        ? lz4DecompressRawBlock(data, uncompressedLen)
        : data;
    assert.equal(tileStream.length, uncompressedLen);

    const dv = new DataView(
      tileStream.buffer,
      tileStream.byteOffset,
      tileStream.byteLength,
    );
    let cursor = 0;
    const stride = width * 4;
    for (let t = 0; t < tileCount; t++) {
      assert.ok(cursor + 8 <= tileStream.length, `truncated tile header ${t}`);
      const tx = dv.getUint16(cursor, true);
      const ty = dv.getUint16(cursor + 2, true);
      const tw = dv.getUint16(cursor + 4, true);
      const th = dv.getUint16(cursor + 6, true);
      cursor += 8;
      assert.ok(tw > 0 && th > 0);
      assert.ok(tx + tw <= width && ty + th <= height);
      const tileBytes = tw * th * 4;
      assert.ok(cursor + tileBytes <= tileStream.length, `truncated tile body ${t}`);
      const rowBytes = tw * 4;
      for (let row = 0; row < th; row++) {
        const srcOff = cursor + row * rowBytes;
        const dstOff = (ty + row) * stride + tx * 4;
        state.rgba.set(tileStream.subarray(srcOff, srcOff + rowBytes), dstOff);
      }
      cursor += tileBytes;
    }
    assert.equal(cursor, tileStream.length, "unexpected trailing tile stream bytes");
    return state;
  }
}

// ---------------------------------------------------------------------------
// Independent Pure-Node RFC 6455 WebSocket + Raw HTTP Helpers
// ---------------------------------------------------------------------------

function rawHttpExchange(port, rawRequest, timeoutMs = 5000) {
  return new Promise((resolve, reject) => {
    const socket = net.createConnection({ host: "127.0.0.1", port });
    const chunks = [];
    let settled = false;
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        socket.destroy();
        reject(new Error(`rawHttpExchange timed out after ${timeoutMs}ms`));
      }
    }, timeoutMs);

    socket.on("connect", () => {
      socket.write(rawRequest);
    });
    socket.on("data", (chunk) => chunks.push(chunk));
    socket.on("end", () => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        resolve(Buffer.concat(chunks).toString("utf8"));
      }
    });
    socket.on("error", (err) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(err);
      }
    });
  });
}

function httpGet(port, reqPath, headers = {}) {
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        host: "127.0.0.1",
        port,
        path: reqPath,
        method: "GET",
        headers,
      },
      (res) => {
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => {
          resolve({
            statusCode: res.statusCode,
            headers: res.headers,
            body: Buffer.concat(chunks),
          });
        });
      },
    );
    req.setTimeout(5000, () => {
      req.destroy(new Error(`HTTP GET ${reqPath} timed out`));
    });
    req.on("error", reject);
    req.end();
  });
}

class RawWebSocketClient {
  constructor(socket, initialRemainder) {
    this.socket = socket;
    this.rxBuf = initialRemainder;
    this.frames = [];
    this.waiters = [];
    this.closed = false;
    this.fragOpcode = null;
    this.fragChunks = [];

    this.socket.on("data", (chunk) => {
      this.rxBuf = Buffer.concat([this.rxBuf, chunk]);
      this.drainFrames();
    });
    this.socket.on("close", () => {
      this.closed = true;
      this.flushWaitersWithClose();
    });
    this.socket.on("error", (err) => {
      this.closed = true;
      while (this.waiters.length > 0) {
        const w = this.waiters.shift();
        clearTimeout(w.timer);
        w.reject(err);
      }
    });
    this.drainFrames();
  }

  static connect(port, origin, targetPath = "/ws", timeoutMs = 5000) {
    return new Promise((resolve, reject) => {
      const socket = net.createConnection({ host: "127.0.0.1", port });
      const wsKey = crypto.randomBytes(16).toString("base64");
      const expectedAccept = crypto
        .createHash("sha1")
        .update(wsKey + WS_MAGIC_GUID)
        .digest("base64");

      let headerBuf = Buffer.alloc(0);
      let upgraded = false;
      const timer = setTimeout(() => {
        if (!upgraded) {
          socket.destroy();
          reject(new Error(`WebSocket upgrade timed out after ${timeoutMs}ms`));
        }
      }, timeoutMs);

      const onData = (chunk) => {
        headerBuf = Buffer.concat([headerBuf, chunk]);
        const endIdx = headerBuf.indexOf("\r\n\r\n");
        if (endIdx === -1) return;

        upgraded = true;
        clearTimeout(timer);
        socket.off("data", onData);

        const headText = headerBuf.subarray(0, endIdx).toString("utf8");
        const remainder = headerBuf.subarray(endIdx + 4);
        const lines = headText.split("\r\n");
        const statusLine = lines[0] ?? "";
        if (!statusLine.startsWith("HTTP/1.1 101")) {
          socket.destroy();
          reject(new Error(`WebSocket upgrade rejected: ${statusLine}`));
          return;
        }
        const hdrs = new Map();
        for (let i = 1; i < lines.length; i++) {
          const idx = lines[i].indexOf(":");
          if (idx !== -1) {
            hdrs.set(lines[i].slice(0, idx).trim().toLowerCase(), lines[i].slice(idx + 1).trim());
          }
        }
        if (hdrs.get("sec-websocket-accept") !== expectedAccept) {
          socket.destroy();
          reject(
            new Error(
              `Invalid Sec-WebSocket-Accept: got '${hdrs.get("sec-websocket-accept")}', expected '${expectedAccept}'`,
            ),
          );
          return;
        }
        resolve(new RawWebSocketClient(socket, remainder));
      };

      socket.on("data", onData);
      socket.on("error", (err) => {
        if (!upgraded) {
          clearTimeout(timer);
          reject(err);
        }
      });
      socket.on("connect", () => {
        const req =
          `GET ${targetPath} HTTP/1.1\r\n` +
          `Host: 127.0.0.1:${port}\r\n` +
          `Origin: ${origin}\r\n` +
          `Upgrade: websocket\r\n` +
          `Connection: Upgrade\r\n` +
          `Sec-WebSocket-Key: ${wsKey}\r\n` +
          `Sec-WebSocket-Version: 13\r\n\r\n`;
        socket.write(req);
      });
    });
  }

  sendFrame(opcode, payloadBuf = Buffer.alloc(0)) {
    const maskKey = crypto.randomBytes(4);
    const len = payloadBuf.length;
    let hdrLen = 2 + 4;
    if (len >= 126 && len <= 65535) hdrLen += 2;
    else if (len > 65535) hdrLen += 8;

    const frame = Buffer.allocUnsafe(hdrLen + len);
    frame[0] = 0x80 | (opcode & 0x0f);
    let off = 2;
    if (len < 126) {
      frame[1] = 0x80 | len;
    } else if (len <= 65535) {
      frame[1] = 0x80 | 126;
      frame.writeUInt16BE(len, 2);
      off = 4;
    } else {
      frame[1] = 0x80 | 127;
      frame.writeBigUInt64BE(BigInt(len), 2);
      off = 10;
    }
    maskKey.copy(frame, off);
    off += 4;
    for (let i = 0; i < len; i++) {
      frame[off + i] = payloadBuf[i] ^ maskKey[i & 3];
    }
    this.socket.write(frame);
  }

  sendBinary(buf) {
    this.sendFrame(0x2, buf);
  }

  sendPing(payloadBuf) {
    this.sendFrame(0x9, payloadBuf);
  }

  close(code = 1000) {
    if (!this.closed) {
      const payload = Buffer.alloc(2);
      payload.writeUInt16BE(code, 0);
      try {
        this.sendFrame(0x8, payload);
      } catch {
        // Ignore already-closed write error.
      }
      this.socket.end();
      this.closed = true;
    }
  }

  drainFrames() {
    while (this.rxBuf.length >= 2) {
      const b0 = this.rxBuf[0];
      const b1 = this.rxBuf[1];
      const fin = (b0 & 0x80) !== 0;
      const opcode = b0 & 0x0f;
      const masked = (b1 & 0x80) !== 0;
      let payloadLen = b1 & 0x7f;
      let offset = 2;

      if (payloadLen === 126) {
        if (this.rxBuf.length < 4) return;
        payloadLen = this.rxBuf.readUInt16BE(2);
        offset = 4;
      } else if (payloadLen === 127) {
        if (this.rxBuf.length < 10) return;
        payloadLen = Number(this.rxBuf.readBigUInt64BE(2));
        offset = 10;
      }

      const maskLen = masked ? 4 : 0;
      if (this.rxBuf.length < offset + maskLen + payloadLen) return;

      let maskKey = null;
      if (masked) {
        maskKey = this.rxBuf.subarray(offset, offset + 4);
        offset += 4;
      }

      const payload = Buffer.from(this.rxBuf.subarray(offset, offset + payloadLen));
      if (maskKey) {
        for (let i = 0; i < payload.length; i++) {
          payload[i] ^= maskKey[i & 3];
        }
      }
      this.rxBuf = this.rxBuf.subarray(offset + payloadLen);

      if (opcode === 0x9) {
        this.sendFrame(0xa, payload);
        continue;
      }
      if (opcode === 0xa) {
        this.pushFrame({ type: "pong", payload });
        continue;
      }
      if (opcode === 0x8) {
        const code = payload.length >= 2 ? payload.readUInt16BE(0) : 1000;
        this.pushFrame({ type: "close", code, payload });
        continue;
      }
      if (opcode === 0x0) {
        this.fragChunks.push(payload);
        if (fin) {
          const full = Buffer.concat(this.fragChunks);
          const op = this.fragOpcode;
          this.fragOpcode = null;
          this.fragChunks = [];
          this.pushFrame({ type: op === 0x2 ? "binary" : "text", payload: full });
        }
        continue;
      }
      if (opcode === 0x1 || opcode === 0x2) {
        if (fin) {
          this.pushFrame({ type: opcode === 0x2 ? "binary" : "text", payload });
        } else {
          this.fragOpcode = opcode;
          this.fragChunks = [payload];
        }
      }
    }
  }

  pushFrame(frame) {
    if (this.waiters.length > 0) {
      const w = this.waiters.shift();
      clearTimeout(w.timer);
      w.resolve(frame);
    } else {
      this.frames.push(frame);
    }
  }

  flushWaitersWithClose() {
    while (this.waiters.length > 0) {
      const w = this.waiters.shift();
      clearTimeout(w.timer);
      w.resolve({ type: "eof" });
    }
  }

  nextFrame(timeoutMs = 5000) {
    if (this.frames.length > 0) {
      return Promise.resolve(this.frames.shift());
    }
    if (this.closed) {
      return Promise.resolve({ type: "eof" });
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        const idx = this.waiters.findIndex((w) => w.resolve === resolve);
        if (idx !== -1) this.waiters.splice(idx, 1);
        reject(new Error(`WebSocket nextFrame timed out after ${timeoutMs}ms`));
      }, timeoutMs);
      this.waiters.push({ resolve, reject, timer });
    });
  }

  async nextServerMsg(timeoutMs = 5000) {
    const frame = await this.nextFrame(timeoutMs);
    assert.equal(
      frame.type,
      "binary",
      `Expected binary WebSocket frame, got ${frame.type}`,
    );
    return decodeServerMessage(frame.payload);
  }
}

// ---------------------------------------------------------------------------
// Clean-Room Synthetic iNES Test ROM (16 KiB PRG + 8 KiB CHR)
// ---------------------------------------------------------------------------

function buildSyntheticNesRom() {
  const rom = Buffer.alloc(16 + 16384 + 8192);
  rom.write("NES\x1a", 0, "latin1");
  rom[4] = 1; // 1x 16 KiB PRG
  rom[5] = 1; // 1x 8 KiB CHR

  // 6502 reset program at $C000: sets PPU backdrop palette $12 (blue) and loops INC $00.
  const code = Uint8Array.from([
    0x78, // SEI
    0xd8, // CLD
    0xa9, 0x3f, // LDA #$3F
    0x8d, 0x06, 0x20, // STA $2006
    0xa9, 0x00, // LDA #$00
    0x8d, 0x06, 0x20, // STA $2006
    0xa9, 0x12, // LDA #$12 (blue backdrop)
    0x8d, 0x07, 0x20, // STA $2007
    0xa9, 0x0e, // LDA #$0E (enable BG rendering)
    0x8d, 0x01, 0x20, // STA $2001
    0xe6, 0x00, // INC $00
    0x4c, 0x16, 0xc0, // JMP $C016
  ]);
  Buffer.from(code).copy(rom, 16);

  // Vectors: NMI=$C016, RESET=$C000, IRQ=$C016
  const vecOff = 16 + 0x3ffa;
  rom.writeUInt16LE(0xc016, vecOff);
  rom.writeUInt16LE(0xc000, vecOff + 2);
  rom.writeUInt16LE(0xc016, vecOff + 4);
  return rom;
}

// ---------------------------------------------------------------------------
// Clean-Room 128 KiB Synthetic Neo Geo BYO BIOS (Valid M68000 Vectors + Idle Loop)
// ---------------------------------------------------------------------------

function buildSyntheticNeoGeoByoBios() {
  const bios = Buffer.alloc(128 * 1024, 0x4e);
  // Vector 0: Initial SSP in 68k WRAM ($0010_F300)
  bios.writeUInt32BE(0x0010f300, 0x0000);
  // Vector 1: Reset PC in BIOS ROM ($00C0_0400)
  bios.writeUInt32BE(0x00c00400, 0x0004);
  // Minimal deterministic 68k program at $0400: MOVE.W #$2700, SR; NOP; BRA.S -4
  bios.writeUInt16BE(0x46fc, 0x0400);
  bios.writeUInt16BE(0x2700, 0x0402);
  bios.writeUInt16BE(0x4e71, 0x0404);
  bios.writeUInt16BE(0x60fc, 0x0406);
  return bios;
}

// ---------------------------------------------------------------------------
// Clean-Room 64 KiB Synthetic NGP BYO BIOS (Valid TLCS-900/H Vectors + Idle Loop)
// ---------------------------------------------------------------------------

function buildSyntheticNgpByoBios() {
  const bios = Buffer.alloc(64 * 1024, 0xff);
  // $FF00F0: RETI (0x07)
  bios[0x00f0] = 0x07;
  // $FF0100: HALT; JR T, -3 (0x05, 0x68, 0xFD)
  bios[0x0100] = 0x05;
  bios[0x0101] = 0x68;
  bios[0x0102] = 0xfd;
  // $FFFF00: Reset vector -> $FF0100; remaining hardware vectors -> $FF00F0 (RETI)
  bios.writeUInt32LE(0x00ff0100, 0xff00);
  for (let i = 1; i < 40; i++) {
    bios.writeUInt32LE(0x00ff00f0, 0xff00 + i * 4);
  }
  return bios;
}

function buildSyntheticMcdIso(regionCode = "U               ") {
  const iso = Buffer.alloc(16 * 2048, 0);
  iso.write("SEGADISCSYSTEM  ", 0x00, "latin1");
  iso.write("WASMULATOR_M3U  ", 0x10, "latin1");
  iso.writeUInt32BE(0x00000800, 0x30); // IP LBA 1
  iso.writeUInt32BE(0x00000020, 0x34); // IP size
  iso.writeUInt32BE(0x00001000, 0x40); // SP LBA 2
  iso.writeUInt32BE(0x00000020, 0x44); // SP size
  iso.write("SEGA MEGA DRIVE ", 0x100, "latin1");
  iso.write(regionCode.padEnd(16, " ").slice(0, 16), 0x1f0, "latin1");
  // Minimal 68k idle loops at IP (LBA 1) and SP (LBA 2): NOP; BRA.S -4
  iso.writeUInt16BE(0x4e71, 0x0800);
  iso.writeUInt16BE(0x60fc, 0x0802);
  iso.writeUInt16BE(0x4e71, 0x1000);
  iso.writeUInt16BE(0x60fc, 0x1002);
  return iso;
}

function buildSyntheticA78HscSaveKeyRom() {
  const rom = Buffer.alloc(16 * 1024, 0xea);
  const code = [];
  const emitI2cByte = (byte) => {
    for (let bit = 7; bit >= 0; bit--) {
      const sda = ((byte >> bit) & 1) !== 0 ? 0x04 : 0x00;
      code.push(0xa9, sda, 0x8d, 0x80, 0x02);
      code.push(0xa9, sda | 0x08, 0x8d, 0x80, 0x02);
      code.push(0xa9, sda, 0x8d, 0x80, 0x02);
    }
    code.push(0xa9, 0x04, 0x8d, 0x80, 0x02);
    code.push(0xa9, 0x0c, 0x8d, 0x80, 0x02);
    code.push(0xa9, 0x04, 0x8d, 0x80, 0x02);
  };

  code.push(0x78, 0xd8, 0xa2, 0xff, 0x9a); // SEI; CLD; LDX #$FF; TXS
  code.push(0xa9, 0x07, 0x8d, 0x01, 0x00); // Unlock Atari 7800 MARIA/HSC
  for (const [idx, b] of [0x48, 0x53, 0x43, 0x21].entries()) {
    code.push(0xa9, b, 0x8d, idx, 0x10); // STA $1000..$1003 ("HSC!")
  }
  code.push(0xa9, 0x0c, 0x8d, 0x81, 0x02); // SWACNT = $0C (SDA/SCL outputs)
  code.push(0xa9, 0x0c, 0x8d, 0x80, 0x02); // Idle
  code.push(0xa9, 0x08, 0x8d, 0x80, 0x02); // START
  code.push(0xa9, 0x00, 0x8d, 0x80, 0x02); // SCL=0
  for (const byte of [0xa0, 0x00, 0x10, 0x5a, 0xa5]) {
    emitI2cByte(byte);
  }
  code.push(0xa9, 0x00, 0x8d, 0x80, 0x02);
  code.push(0xa9, 0x08, 0x8d, 0x80, 0x02);
  code.push(0xa9, 0x0c, 0x8d, 0x80, 0x02); // STOP
  const loopAddr = 0xc000 + code.length;
  code.push(0x4c, loopAddr & 0xff, (loopAddr >> 8) & 0xff);

  Buffer.from(code).copy(rom, 0);
  const vecOff = 16 * 1024 - 6;
  rom.writeUInt16LE(0xc000, vecOff);
  rom.writeUInt16LE(0xc000, vecOff + 2);
  rom.writeUInt16LE(0xc000, vecOff + 4);

  const a78 = Buffer.alloc(128 + rom.length, 0);
  a78[0] = 3;
  a78.write("ATARI7800", 1, "latin1");
  a78.write("WASMULATOR QA78 ", 17, "latin1");
  a78.writeUInt32BE(rom.length, 49);
  a78[57] = 0; // NTSC
  a78[58] = 0x01; // HSC enabled
  rom.copy(a78, 128);
  return a78;
}

function buildSyntheticLynxRight90Lnx() {
  const page0 = 256;
  const bank0 = Buffer.alloc(page0 * 256, 0xff);
  // Minimal 65SC02 idle loop at $0400: SEI; JMP $0401
  const code = Buffer.from([0x78, 0x4c, 0x01, 0x04]);
  bank0.write("WMLX", 0, "latin1");
  bank0.writeUInt16LE(0x0400, 4);
  bank0.writeUInt16LE(0x0400, 6);
  bank0.writeUInt16LE(code.length, 8);
  code.copy(bank0, 10);

  const header = Buffer.alloc(64, 0);
  header.write("LYNX", 0, "latin1");
  header.writeUInt16LE(page0, 4);
  header.writeUInt16LE(1, 8);
  header.write("WASMULATOR R90  ", 10, "latin1");
  header[58] = 2; // Right-90 TATE
  header[60] = 3; // 93C66
  return Buffer.concat([header, bank0]);
}

// ---------------------------------------------------------------------------
// Fixture & Subprocess Harness
// ---------------------------------------------------------------------------

function createServerFixture(prefix) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), `wasmulator-conf-${prefix}-`));
  const romsDir = path.join(root, "roms");
  const savesDir = path.join(root, "saves");
  const webDir = path.join(root, "web");
  const outsideDir = path.join(root, "outside");

  fs.mkdirSync(romsDir, { recursive: true });
  fs.mkdirSync(savesDir, { recursive: true });
  fs.mkdirSync(webDir, { recursive: true });
  fs.mkdirSync(outsideDir, { recursive: true });

  const nesRom = buildSyntheticNesRom();
  fs.writeFileSync(path.join(romsDir, "synthetic_conformance.nes"), nesRom);
  fs.writeFileSync(path.join(outsideDir, "secret.nes"), nesRom);
  fs.writeFileSync(path.join(root, "secret.txt"), "top-secret-outside-jail\n");
  fs.writeFileSync(
    path.join(webDir, "index.html"),
    "<!doctype html><title>wasmulator</title><h1>server-spa-ok</h1>\n",
  );
  fs.writeFileSync(path.join(webDir, "app.js"), "export const ok = true;\n");

  if (process.platform !== "win32") {
    fs.symlinkSync(
      path.join(outsideDir, "secret.nes"),
      path.join(romsDir, "escape_symlink.nes"),
    );
  }

  return {
    root,
    romsDir,
    savesDir,
    webDir,
    outsideDir,
    nesRom,
    cleanup() {
      fs.rmSync(root, { recursive: true, force: true });
    },
  };
}

function spawnServerSubprocess(cmd, args, timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, {
      stdio: ["ignore", "pipe", "pipe"],
      env: process.env,
    });
    let stdoutBuf = "";
    let stderrBuf = "";
    let resolved = false;

    const timer = setTimeout(() => {
      if (!resolved) {
        resolved = true;
        child.kill("SIGKILL");
        reject(
          new Error(
            `Server subprocess timed out waiting for ready JSON (${cmd} ${args.join(" ")}).\n` +
              `stdout: ${stdoutBuf}\nstderr: ${stderrBuf}`,
          ),
        );
      }
    }, timeoutMs);

    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk) => {
      stderrBuf += chunk;
    });
    child.stdout.on("data", (chunk) => {
      stdoutBuf += chunk;
      const lines = stdoutBuf.split(/\r?\n/);
      stdoutBuf = lines.pop() ?? "";
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("{")) continue;
        try {
          const parsed = JSON.parse(trimmed);
          if (parsed && parsed.event === "ready") {
            resolved = true;
            clearTimeout(timer);
            resolve({
              ready: parsed,
              child,
              getStderr: () => stderrBuf,
              async stop() {
                if (child.exitCode !== null || child.signalCode !== null) return;
                await new Promise((done) => {
                  const killTimer = setTimeout(() => {
                    child.kill("SIGKILL");
                  }, 3000);
                  child.once("exit", () => {
                    clearTimeout(killTimer);
                    done();
                  });
                  child.kill("SIGTERM");
                });
              },
            });
            return;
          }
        } catch {
          // Keep scanning lines.
        }
      }
    });

    child.once("error", (err) => {
      if (!resolved) {
        resolved = true;
        clearTimeout(timer);
        reject(err);
      }
    });
    child.once("exit", (code, sig) => {
      if (!resolved) {
        resolved = true;
        clearTimeout(timer);
        reject(
          new Error(
            `Server exited prematurely (code=${code}, signal=${sig}).\n` +
              `stdout: ${stdoutBuf}\nstderr: ${stderrBuf}`,
          ),
        );
      }
    });
  });
}

function resolveRustCliBinary() {
  const raw = process.env.WASMULATOR_RUST_CLI_BIN?.trim();
  if (!raw) return null;
  if (path.isAbsolute(raw)) return raw;
  const candidates = [];
  if (process.env.INIT_CWD) {
    candidates.push(path.resolve(process.env.INIT_CWD, raw));
  }
  candidates.push(path.resolve(process.cwd(), raw));
  candidates.push(path.resolve(REPO_ROOT, raw));
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return candidates[0];
}

// ---------------------------------------------------------------------------
// Reusable Full LocalServerProtocol v1 Conformance Runner (Host-Agnostic!)
// ---------------------------------------------------------------------------

async function runFullServerConformance({
  expectedHostKind,
  port,
  pairingToken,
  fixture,
  extraAllowedOrigin,
}) {
  const summary = {
    hostKind: expectedHostKind,
    protocolVersion: 0,
    gpuBackend: "",
    jitBackend: "",
    availableSystems: [],
    nesFrame1RgbaSha256: "",
    nesFrame4RgbaSha256: "",
    pspDimensions: null,
    neogeo320Dimensions: null,
    neogeo320RgbaSha256: "",
    neogeo304Dimensions: null,
    neogeo304RgbaSha256: "",
    neogeoBiosClearedRgbaSha256: "",
    cpsLandscapeDimensions: null,
    cpsLandscapeRgbaSha256: "",
    cpsTateCwDimensions: null,
    cpsTateCwRgbaSha256: "",
    wsHorizDimensions: null,
    wsHorizRgbaSha256: "",
    wsTateDimensions: null,
    wsTateRgbaSha256: "",
    ngpDimensions: null,
    ngpHleRgbaSha256: "",
    ngpBiosClearedRgbaSha256: "",
    vbAnaglyphDimensions: null,
    vbAnaglyphRgbaSha256: "",
    vbSbsDimensions: null,
    vbSbsRgbaSha256: "",
    dos386Dimensions: null,
    dos386RgbaSha256: "",
    dosXtCompDimensions: null,
    dosXtCompRgbaSha256: "",
    fmtowns33Dimensions: null,
    fmtowns33RgbaSha256: "",
    fmtowns16ScanDimensions: null,
    fmtowns16ScanRgbaSha256: "",
    mcdUsDimensions: null,
    mcdUsRgbaSha256: "",
    mcdEuPalDimensions: null,
    mcdEuPalRgbaSha256: "",
    mcdM3uDimensions: null,
    mcdM3uRgbaSha256: "",
  };

  // =========================================================================
  // 1. GET /health & --serve-web COOP/COEP + Traversal Rejection
  // =========================================================================
  const healthRes = await httpGet(port, "/health", { Host: `127.0.0.1:${port}` });
  assert.equal(healthRes.statusCode, 200);
  const healthJson = JSON.parse(healthRes.body.toString("utf8"));
  assert.equal(healthJson.protocol, PROTOCOL_HEALTH_ID);
  assert.equal(healthJson.status, "ready");
  if ("ok" in healthJson) {
    assert.equal(healthJson.ok, true);
  }
  if ("protocolVersion" in healthJson) {
    assert.equal(healthJson.protocolVersion, PROTOCOL_VERSION);
  }
  if ("hostKind" in healthJson) {
    assert.equal(healthJson.hostKind, expectedHostKind);
  }
  if ("gpuBackend" in healthJson) {
    assert.ok(
      VALID_GPU_BACKENDS.has(healthJson.gpuBackend),
      `bad gpuBackend: ${healthJson.gpuBackend}`,
    );
  }
  if ("jitBackend" in healthJson) {
    assert.ok(
      VALID_JIT_BACKENDS.has(healthJson.jitBackend),
      `bad jitBackend: ${healthJson.jitBackend}`,
    );
  }
  if ("serveWeb" in healthJson) {
    assert.equal(healthJson.serveWeb, true);
  }

  const spaRes = await httpGet(port, "/", { Host: `localhost:${port}` });
  assert.equal(spaRes.statusCode, 200);
  assert.equal(spaRes.headers["cross-origin-opener-policy"], "same-origin");
  assert.equal(spaRes.headers["cross-origin-embedder-policy"], "require-corp");
  assert.match(spaRes.body.toString("utf8"), /server-spa-ok/);

  const jsAssetRes = await httpGet(port, "/app.js", { Host: `localhost:${port}` });
  assert.equal(jsAssetRes.statusCode, 200);
  assert.equal(jsAssetRes.headers["cross-origin-opener-policy"], "same-origin");
  assert.equal(jsAssetRes.headers["cross-origin-embedder-policy"], "require-corp");
  assert.match(jsAssetRes.headers["content-type"] ?? "", /javascript/);

  // Raw TCP traversal checks (`..` and URL-encoded `%2e%2e`) without client path normalization.
  const travRaw = await rawHttpExchange(
    port,
    `GET /../secret.txt HTTP/1.1\r\nHost: localhost:${port}\r\nConnection: close\r\n\r\n`,
  );
  assert.match(travRaw, /^HTTP\/1\.1 (403|404)\b/, `Expected 403/404 on /../secret.txt, got: ${travRaw}`);
  assert.doesNotMatch(travRaw, /top-secret-outside-jail/);

  const travEncoded = await rawHttpExchange(
    port,
    `GET /%2e%2e/secret.txt HTTP/1.1\r\nHost: localhost:${port}\r\nConnection: close\r\n\r\n`,
  );
  assert.match(
    travEncoded,
    /^HTTP\/1\.1 (403|404)\b/,
    `Expected 403/404 on /%2e%2e/secret.txt, got: ${travEncoded}`,
  );
  assert.doesNotMatch(travEncoded, /top-secret-outside-jail/);

  // =========================================================================
  // 2. Security Gates: Host, Origin, Bad Token, Single-Use Token, Session Resume
  // =========================================================================
  const badHostResp = await rawHttpExchange(
    port,
    `GET /health HTTP/1.1\r\nHost: evil.example:${port}\r\nConnection: close\r\n\r\n`,
  );
  assert.match(badHostResp, /^HTTP\/1\.1 403\b/, `Bad Host must be 403, got: ${badHostResp}`);

  const missingOriginResp = await rawHttpExchange(
    port,
    `GET /ws HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n`,
  );
  assert.match(
    missingOriginResp,
    /^HTTP\/1\.1 403\b/,
    `Missing Origin must be 403, got: ${missingOriginResp}`,
  );

  const badOriginResp = await rawHttpExchange(
    port,
    `GET /ws HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nOrigin: https://evil.example\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n`,
  );
  assert.match(
    badOriginResp,
    /^HTTP\/1\.1 403\b/,
    `Disallowed Origin must be 403, got: ${badOriginResp}`,
  );

  const loopbackOrigin = `http://127.0.0.1:${port}`;

  // 2a. Wrong pairing token -> Error(AUTH_FAILED) + close
  {
    const wsBad = await RawWebSocketClient.connect(port, loopbackOrigin);
    wsBad.sendBinary(
      encodeJsonMsg(MsgType.Hello, {
        protocolVersion: PROTOCOL_VERSION,
        token: "wrong-pairing-token-0000",
        clientName: "conformance-bad-auth",
        supportsWebCodecsH264: false,
        supportsWebCodecsAv1: false,
      }),
    );
    const errMsg = await wsBad.nextServerMsg();
    assert.equal(errMsg.msgType, MsgType.Error);
    assert.equal(errMsg.payload.code, "AUTH_FAILED");
    const closeOrEof = await wsBad.nextFrame();
    assert.ok(
      closeOrEof.type === "close" || closeOrEof.type === "eof",
      `Expected close/eof after AUTH_FAILED, got ${closeOrEof.type}`,
    );
    wsBad.close();
  }

  // 2b. Valid one-time pairing token using custom --allow-origin -> AuthOk!
  const ws = await RawWebSocketClient.connect(port, extraAllowedOrigin);
  try {
    ws.sendBinary(
      encodeJsonMsg(MsgType.Hello, {
        protocolVersion: PROTOCOL_VERSION,
        token: pairingToken,
        clientName: "conformance-suite",
        supportsWebCodecsH264: true,
        supportsWebCodecsAv1: false,
      }),
    );
    const authMsg = await ws.nextServerMsg();
    assert.equal(authMsg.msgType, MsgType.AuthOk);
    const auth = authMsg.payload;
    assert.equal(auth.protocolVersion, PROTOCOL_VERSION);
    assert.equal(auth.hostKind, expectedHostKind);
    assert.ok(VALID_GPU_BACKENDS.has(auth.gpuBackend));
    assert.ok(VALID_JIT_BACKENDS.has(auth.jitBackend));
    assert.equal(auth.hasLocalLibrary, true);
    assert.equal(auth.rewindCapMb, 128);
    assert.ok(typeof auth.sessionToken === "string" && auth.sessionToken.length >= 16);
    assert.notEqual(auth.sessionToken, pairingToken);
    for (const sys of EXPECTED_SYSTEMS_SUBSET) {
      assert.ok(
        auth.availableSystems.includes(sys),
        `availableSystems missing '${sys}': ${JSON.stringify(auth.availableSystems)}`,
      );
    }

    summary.protocolVersion = auth.protocolVersion;
    summary.gpuBackend = auth.gpuBackend;
    summary.jitBackend = auth.jitBackend;
    summary.availableSystems = [...auth.availableSystems].sort();

    // 2c. Consumed one-time pairing token MUST fail reuse!
    {
      const wsReuse = await RawWebSocketClient.connect(port, loopbackOrigin);
      wsReuse.sendBinary(
        encodeJsonMsg(MsgType.Hello, {
          protocolVersion: PROTOCOL_VERSION,
          token: pairingToken,
          clientName: "conformance-replay",
          supportsWebCodecsH264: false,
          supportsWebCodecsAv1: false,
        }),
      );
      const reuseErr = await wsReuse.nextServerMsg();
      assert.equal(reuseErr.msgType, MsgType.Error);
      assert.equal(reuseErr.payload.code, "AUTH_FAILED");
      wsReuse.close();
    }

    // 2d. Ephemeral session token reconnect succeeds!
    {
      const wsResume = await RawWebSocketClient.connect(port, loopbackOrigin);
      wsResume.sendBinary(
        encodeJsonMsg(MsgType.Hello, {
          protocolVersion: PROTOCOL_VERSION,
          token: auth.sessionToken,
          clientName: "conformance-resume",
          supportsWebCodecsH264: false,
          supportsWebCodecsAv1: false,
        }),
      );
      const resumeOk = await wsResume.nextServerMsg();
      assert.equal(resumeOk.msgType, MsgType.AuthOk);
      assert.equal(resumeOk.payload.sessionToken, auth.sessionToken);
      assert.equal(resumeOk.payload.hostKind, expectedHostKind);
      wsResume.close();
    }

    let nextReqId = 1;
    async function callControl(op, params = {}) {
      const reqId = nextReqId++;
      ws.sendBinary(encodeJsonMsg(MsgType.ControlReq, { reqId, op, params }));
      const resp = await ws.nextServerMsg();
      assert.equal(resp.msgType, MsgType.ControlResp);
      assert.equal(resp.payload.reqId, reqId);
      return resp.payload;
    }

    // =======================================================================
    // 3. list_library & Jailed Path Traversal / Symlink Escape Rejection
    // =======================================================================
    const libResp = await callControl("list_library");
    assert.equal(libResp.ok, true);
    assert.equal(libResp.result.hasLocalLibrary, true);
    assert.equal(libResp.result.items.length, 1, "escaping symlink must be excluded");
    assert.equal(libResp.result.items[0].path, "synthetic_conformance.nes");
    assert.equal(libResp.result.items[0].inferredSystem, "nes");

    const escapeParent = await callControl("load_system", {
      system: "nes",
      path: "../outside/secret.nes",
    });
    assert.equal(escapeParent.ok, false, "parent traversal must be rejected");

    const escapeAbs = await callControl("load_system", {
      system: "nes",
      path: "/etc/passwd",
    });
    assert.equal(escapeAbs.ok, false, "absolute path must be rejected");

    if (process.platform !== "win32") {
      const escapeSym = await callControl("load_system", {
        system: "nes",
        path: "escape_symlink.nes",
      });
      assert.equal(escapeSym.ok, false, "escaping symlink must be rejected");
    }

    // =======================================================================
    // 4. NES Jailed 0-Copy Local ROM + 140B InputPacket + Tier A + Audio + 48B FrameMeta
    // =======================================================================
    const loadNes = await callControl("load_system", {
      system: "nes",
      path: "synthetic_conformance.nes",
    });
    assert.equal(loadNes.ok, true, `NES load_system failed: ${loadNes.error}`);
    assert.equal(loadNes.result.system, "nes");

    const tierA = new TierADecoder();
    for (let seq = 1; seq <= 4; seq++) {
      ws.sendBinary(encodeInputPacket(seq, seq * 16667));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();

      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.frameSeq, seq);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 256);
      assert.equal(vMsg.payload.height, 240);
      if (seq === 1) {
        assert.equal(vMsg.payload.codec, VideoCodec.RawRgba);
      } else {
        assert.ok(
          vMsg.payload.codec === VideoCodec.RawDirtyTiles ||
            vMsg.payload.codec === VideoCodec.Lz4DirtyTiles ||
            vMsg.payload.codec === VideoCodec.RawRgba,
        );
      }
      const fb = tierA.apply(vMsg.payload);
      assert.equal(fb.rgba.length, 256 * 240 * 4);
      // Verify synthetic NES backdrop palette ($12 = blue) rendered non-black opaque pixels.
      assert.equal(fb.rgba[3], 0xff);
      if (seq >= 2) {
        let nonBlackBlue = 0;
        for (let i = 0; i < fb.rgba.length; i += 4) {
          if (fb.rgba[i + 2] > fb.rgba[i] && fb.rgba[i + 3] === 0xff) {
            nonBlackBlue++;
          }
        }
        assert.ok(
          nonBlackBlue > 1000,
          `Expected NES backdrop blue pixels (>1000), got ${nonBlackBlue}`,
        );
      }
      if (seq === 1) {
        summary.nesFrame1RgbaSha256 = crypto.createHash("sha256").update(fb.rgba).digest("hex");
      }
      if (seq === 4) {
        summary.nesFrame4RgbaSha256 = crypto.createHash("sha256").update(fb.rgba).digest("hex");
      }

      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.frameSeq, seq);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.equal(aMsg.payload.sampleFormat, AudioSampleFormat.F32Le);
      assert.ok(aMsg.payload.sampleFrames > 0);

      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.equal(mMsg.payload.frameSeq, seq);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
      assert.ok(mMsg.payload.rewindCapKiB >= 64 * 1024);

      // Feed DRC audio watermark on frame 2 to exercise Channel 3 AudioWatermark handling.
      if (seq === 2) {
        ws.sendBinary(encodeAudioWatermark(1024, 4096));
      }
    }

    // =======================================================================
    // 5. SaveState, LoadState, RewindOp, and set_video_mode(force-lossless)
    // =======================================================================
    const saveResp = await callControl("save_state", { path: "slot1.wstate" });
    assert.equal(saveResp.ok, true, `save_state failed: ${saveResp.error}`);
    const wmltBuf = Buffer.from(saveResp.result.wmltBase64, "base64");
    assert.equal(wmltBuf.subarray(0, 4).toString("ascii"), "WMLT");
    assert.ok(
      fs.existsSync(path.join(fixture.savesDir, "slot1.wstate")),
      "slot1.wstate must be persisted in jailed savesDir",
    );

    const loadStateResp = await callControl("load_state", {
      wmltBase64: saveResp.result.wmltBase64,
    });
    assert.equal(loadStateResp.ok, true, `load_state failed: ${loadStateResp.error}`);
    assert.equal(loadStateResp.result.restored, true);
    assert.equal(loadStateResp.result.system, "nes");

    const rwStats = await callControl("rewind_op", { action: "stats" });
    assert.equal(rwStats.ok, true);
    assert.ok(rwStats.result.framesRewindable >= 1);

    const rwStepReqId = nextReqId++;
    ws.sendBinary(
      encodeJsonMsg(MsgType.ControlReq, {
        reqId: rwStepReqId,
        op: "rewind_op",
        params: { action: "step", frames: 1 },
      }),
    );
    const rwStepResp = await ws.nextServerMsg();
    assert.equal(rwStepResp.msgType, MsgType.ControlResp);
    assert.equal(rwStepResp.payload.reqId, rwStepReqId);
    assert.equal(rwStepResp.payload.ok, true, `rewind step failed: ${rwStepResp.payload.error}`);
    const rwVideo = await ws.nextServerMsg();
    assert.equal(rwVideo.msgType, MsgType.VideoPacket);
    tierA.apply(rwVideo.payload);

    const videoModeResp = await callControl("set_video_mode", { mode: "force-lossless" });
    assert.equal(videoModeResp.ok, true);
    assert.equal(videoModeResp.result.mode, "force-lossless");

    ws.sendBinary(encodeInputPacket(5, 5 * 16667));
    const losslessV = await ws.nextServerMsg();
    const losslessA = await ws.nextServerMsg();
    const losslessM = await ws.nextServerMsg();
    assert.equal(losslessV.msgType, MsgType.VideoPacket);
    assert.ok(losslessV.payload.codec <= VideoCodec.Lz4DirtyTiles);
    tierA.apply(losslessV.payload);
    assert.equal(losslessA.msgType, MsgType.AudioPacket);
    assert.equal(losslessM.msgType, MsgType.FrameMeta);

    // =======================================================================
    // 6. Dual Media: mount_drag_media (remote-chunks: BlockReadReq <-> BlockReadResp)
    // =======================================================================
    const dragReqId = nextReqId++;
    ws.sendBinary(
      encodeJsonMsg(MsgType.ControlReq, {
        reqId: dragReqId,
        op: "mount_drag_media",
        params: {
          system: "nes",
          slotId: 0,
          mode: "remote-chunks",
          sizeBytes: fixture.nesRom.length,
          fileName: "dragged.nes",
        },
      }),
    );
    let blockReqsServed = 0;
    while (true) {
      const msg = await ws.nextServerMsg();
      if (msg.msgType === MsgType.BlockReadReq) {
        blockReqsServed++;
        const start = Number(msg.payload.offset);
        const end = Math.min(start + msg.payload.length, fixture.nesRom.length);
        const slice =
          start < fixture.nesRom.length
            ? fixture.nesRom.subarray(start, end)
            : Buffer.alloc(0);
        ws.sendBinary(
          encodeBlockReadResp(msg.payload.reqId, BlockReadStatus.Ok, slice),
        );
      } else if (msg.msgType === MsgType.ControlResp) {
        assert.equal(msg.payload.reqId, dragReqId);
        assert.equal(msg.payload.ok, true, `remote-chunks failed: ${msg.payload.error}`);
        assert.equal(msg.payload.result.mode, "remote-chunks");
        break;
      } else {
        assert.fail(`Unexpected msgType 0x${msg.msgType.toString(16)} during mount_drag_media`);
      }
    }
    assert.ok(blockReqsServed >= 1, "Expected at least one BlockReadReq");

    ws.sendBinary(encodeInputPacket(6, 6 * 16667));
    const dragV = await ws.nextServerMsg();
    const dragA = await ws.nextServerMsg();
    const dragM = await ws.nextServerMsg();
    assert.equal(dragV.msgType, MsgType.VideoPacket);
    tierA.apply(dragV.payload);
    assert.equal(dragA.msgType, MsgType.AudioPacket);
    assert.equal(dragM.msgType, MsgType.FrameMeta);

    // =======================================================================
    // 7. PSP Live Emulation (Synthetic Smoke ELF) + NDS Dual-Display + RFC 6455 Ping/Pong
    // =======================================================================
    const loadPsp = await callControl("load_system", {
      system: "psp",
      syntheticSmoke: true,
    });
    assert.equal(loadPsp.ok, true, `PSP load_system failed: ${loadPsp.error}`);
    assert.equal(loadPsp.result.system, "psp");

    ws.sendBinary(encodeInputPacket(7, 7 * 16667));
    const pspV = await ws.nextServerMsg();
    const pspA = await ws.nextServerMsg();
    const pspM = await ws.nextServerMsg();
    assert.equal(pspV.msgType, MsgType.VideoPacket);
    assert.equal(pspV.payload.displayId, 0);
    assert.equal(pspV.payload.width, 480);
    assert.equal(pspV.payload.height, 272);
    tierA.apply(pspV.payload);
    summary.pspDimensions = `${pspV.payload.width}x${pspV.payload.height}`;
    assert.equal(pspA.msgType, MsgType.AudioPacket);
    assert.equal(pspA.payload.sampleRate, 48000);
    assert.equal(pspA.payload.channels, 2);
    assert.equal(pspM.msgType, MsgType.FrameMeta);
    assert.ok(pspM.payload.cyclesExecuted > 0n);

    // NDS dual-display check (`displayId = 0` and `displayId = 1`).
    const loadNds = await callControl("load_system", {
      system: "nds",
      syntheticSmoke: true,
    });
    assert.equal(loadNds.ok, true, `NDS load_system failed: ${loadNds.error}`);
    ws.sendBinary(encodeInputPacket(8, 8 * 16667));
    const seenDisplays = new Set();
    let sawNdsAudio = false;
    while (true) {
      const msg = await ws.nextServerMsg();
      if (msg.msgType === MsgType.VideoPacket) {
        seenDisplays.add(msg.payload.displayId);
        tierA.apply(msg.payload);
      } else if (msg.msgType === MsgType.AudioPacket) {
        sawNdsAudio = true;
      } else if (msg.msgType === MsgType.FrameMeta) {
        break;
      }
    }
    assert.ok(seenDisplays.has(0) && seenDisplays.has(1), "NDS must emit displays 0 and 1");
    assert.equal(sawNdsAudio, true);

    // =======================================================================
    // 8. SNK Neo Geo Live Emulation (320x224 -> 304x224 Crop + BYO BIOS Mount/Clear)
    // =======================================================================
    const loadNeogeo = await callControl("load_system", {
      system: "neogeo",
      syntheticSmoke: true,
      neogeoMachineMode: "aes",
      neogeoRegion: "us",
      neogeoCropOverscan: false,
    });
    assert.equal(loadNeogeo.ok, true, `Neo Geo load_system failed: ${loadNeogeo.error}`);
    assert.equal(loadNeogeo.result.system, "neogeo");

    // Step 2 frames in default AES 320x224 mode.
    let ng320Fb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(9 + i, (9 + i) * 16778));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 320);
      assert.equal(vMsg.payload.height, 224);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "Neo Geo initial frame must be keyframe");
      }
      ng320Fb = tierA.apply(vMsg.payload);
      assert.equal(ng320Fb.rgba.length, 320 * 224 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.ok(aMsg.payload.sampleFrames > 0);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.neogeo320Dimensions = `${ng320Fb.width}x${ng320Fb.height}`;
    summary.neogeo320RgbaSha256 = crypto.createHash("sha256").update(ng320Fb.rgba).digest("hex");

    // Dynamic horizontal overscan crop: 320x224 -> 304x224.
    const ngCropResp = await callControl("set_config", {
      neogeoCropOverscan: true,
      rewindStride: 1,
    });
    assert.equal(ngCropResp.ok, true, `Neo Geo set_config failed: ${ngCropResp.error}`);
    assert.equal(ngCropResp.result.neogeoConfig.cropOverscan, true);
    assert.equal(ngCropResp.result.neogeoConfig.outputWidth, 304);
    assert.equal(ngCropResp.result.neogeoConfig.outputHeight, 224);

    let ng304Fb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(11 + i, (11 + i) * 16778));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 304);
      assert.equal(vMsg.payload.height, 224);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "Neo Geo 304x224 resize must emit keyframe");
      }
      ng304Fb = tierA.apply(vMsg.payload);
      assert.equal(ng304Fb.rgba.length, 304 * 224 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.neogeo304Dimensions = `${ng304Fb.width}x${ng304Fb.height}`;
    summary.neogeo304RgbaSha256 = crypto.createHash("sha256").update(ng304Fb.rgba).digest("hex");

    // Verify rewind populated before BYO neogeo-bios mount.
    const ngRwPre = await callControl("rewind_op", { action: "stats" });
    assert.equal(ngRwPre.ok, true);
    assert.ok(ngRwPre.result.framesRewindable >= 1, "Neo Geo rewind should have frames before BIOS mount");

    // Invalid BIOS size must be rejected cleanly.
    const ngBadBios = await callControl("mount_firmware", {
      slotKey: "neogeo-bios",
      dataBase64: Buffer.alloc(1024).toString("base64"),
    });
    assert.equal(ngBadBios.ok, false, "invalid 1 KiB neogeo-bios must be rejected");

    // Mount valid 128 KiB synthetic BYO neogeo-bios -> clears rewind & resets video encoder.
    const byoBios = buildSyntheticNeoGeoByoBios();
    const ngMountBios = await callControl("mount_firmware", {
      slotKey: "neogeo-bios",
      dataBase64: byoBios.toString("base64"),
    });
    assert.equal(ngMountBios.ok, true, `Neo Geo mount_firmware failed: ${ngMountBios.error}`);
    assert.equal(ngMountBios.result.mounted, true);
    assert.equal(ngMountBios.result.byteLength, 128 * 1024);

    const ngRwPostMount = await callControl("rewind_op", { action: "stats" });
    assert.equal(ngRwPostMount.ok, true);
    assert.equal(
      ngRwPostMount.result.framesRewindable,
      0,
      "mount_firmware must clear rewind buffer after hard-reset",
    );

    ws.sendBinary(encodeInputPacket(13, 13 * 16778));
    const ngBiosV = await ws.nextServerMsg();
    const ngBiosA = await ws.nextServerMsg();
    const ngBiosM = await ws.nextServerMsg();
    assert.equal(ngBiosV.msgType, MsgType.VideoPacket);
    assert.equal(ngBiosV.payload.displayId, 0);
    assert.equal(ngBiosV.payload.width, 304);
    assert.equal(ngBiosV.payload.height, 224);
    assert.equal(ngBiosV.payload.isKeyframe, true, "mount_firmware must reset video encoder to keyframe");
    tierA.apply(ngBiosV.payload);
    assert.equal(ngBiosA.msgType, MsgType.AudioPacket);
    assert.equal(ngBiosM.msgType, MsgType.FrameMeta);
    assert.ok(ngBiosM.payload.cyclesExecuted > 0n);

    // Clear BYO neogeo-bios -> reverts to clean-room HLE BIOS, clears rewind & resets encoder.
    const ngClearBios = await callControl("mount_firmware", {
      slotKey: "neogeo-bios",
      clear: true,
    });
    assert.equal(ngClearBios.ok, true, `Neo Geo clear_firmware failed: ${ngClearBios.error}`);
    assert.equal(ngClearBios.result.mounted, false);
    assert.equal(ngClearBios.result.cleared, true);

    const ngRwPostClear = await callControl("rewind_op", { action: "stats" });
    assert.equal(ngRwPostClear.ok, true);
    assert.equal(ngRwPostClear.result.framesRewindable, 0);

    let ngPostClearFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(14 + i, (14 + i) * 16778));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 304);
      assert.equal(vMsg.payload.height, 224);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "clear_firmware must reset encoder to keyframe");
      }
      ngPostClearFb = tierA.apply(vMsg.payload);
      assert.equal(ngPostClearFb.rgba.length, 304 * 224 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.neogeoBiosClearedRgbaSha256 = crypto
      .createHash("sha256")
      .update(ngPostClearFb.rgba)
      .digest("hex");

    // =======================================================================
    // 9. Capcom CPS-1/CPS-2 Live Emulation (384x224 -> Dynamic TATE CW 224x384)
    // =======================================================================
    const loadCps = await callControl("load_system", {
      system: "cps",
      syntheticSmoke: true,
      cpsBoard: "cps1",
      cpsRotation: "normal",
      cpsRegion: "us",
    });
    assert.equal(loadCps.ok, true, `CPS load_system failed: ${loadCps.error}`);
    assert.equal(loadCps.result.system, "cps");

    let cpsLandFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(16 + i, (16 + i) * 16768));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 384);
      assert.equal(vMsg.payload.height, 224);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "CPS initial frame must be keyframe");
      }
      cpsLandFb = tierA.apply(vMsg.payload);
      assert.equal(cpsLandFb.rgba.length, 384 * 224 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.ok(aMsg.payload.sampleFrames > 0);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.cpsLandscapeDimensions = `${cpsLandFb.width}x${cpsLandFb.height}`;
    summary.cpsLandscapeRgbaSha256 = crypto
      .createHash("sha256")
      .update(cpsLandFb.rgba)
      .digest("hex");

    // Dynamic TATE CW rotation: 384x224 -> 224x384.
    const cpsTateResp = await callControl("set_config", {
      cpsRotation: "tate-cw",
    });
    assert.equal(cpsTateResp.ok, true, `CPS set_config failed: ${cpsTateResp.error}`);
    assert.equal(cpsTateResp.result.cpsConfig.rotation, "tate-cw");
    assert.equal(cpsTateResp.result.cpsConfig.outputWidth, 224);
    assert.equal(cpsTateResp.result.cpsConfig.outputHeight, 384);

    let cpsTateFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(18 + i, (18 + i) * 16768));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 224);
      assert.equal(vMsg.payload.height, 384);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "CPS TATE CW resize must emit keyframe");
      }
      cpsTateFb = tierA.apply(vMsg.payload);
      assert.equal(cpsTateFb.rgba.length, 224 * 384 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.cpsTateCwDimensions = `${cpsTateFb.width}x${cpsTateFb.height}`;
    summary.cpsTateCwRgbaSha256 = crypto
      .createHash("sha256")
      .update(cpsTateFb.rgba)
      .digest("hex");

    // =======================================================================
    // 10. Bandai WonderSwan / Color Live Emulation (224x144 <-> Dynamic TATE 144x224)
    // =======================================================================
    const loadWs = await callControl("load_system", {
      system: "ws",
      syntheticSmoke: true,
      wsModel: "color",
      wsOrientation: "horizontal",
      wsAutoRotateControls: true,
      wsLcdColorCorrection: true,
      wsLcdPersistence: false,
      wsMonoPalette: "classic",
    });
    assert.equal(loadWs.ok, true, `WS load_system failed: ${loadWs.error}`);
    assert.equal(loadWs.result.system, "ws");

    let wsHorizFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(20 + i, (20 + i) * 13250));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 224);
      assert.equal(vMsg.payload.height, 144);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "WS initial frame must be keyframe");
      }
      wsHorizFb = tierA.apply(vMsg.payload);
      assert.equal(wsHorizFb.rgba.length, 224 * 144 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.ok(aMsg.payload.sampleFrames > 0);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.wsHorizDimensions = `${wsHorizFb.width}x${wsHorizFb.height}`;
    summary.wsHorizRgbaSha256 = crypto
      .createHash("sha256")
      .update(wsHorizFb.rgba)
      .digest("hex");

    // Dynamic Vertical TATE 90 deg CCW rotation: 224x144 -> 144x224.
    const wsTateResp = await callControl("set_config", {
      wsOrientation: "vertical",
      wsAutoRotateControls: true,
      wsLcdColorCorrection: true,
      wsLcdPersistence: false,
      wsMonoPalette: "amber",
    });
    assert.equal(wsTateResp.ok, true, `WS set_config failed: ${wsTateResp.error}`);
    assert.equal(wsTateResp.result.wsConfig.orientation, "vertical");
    assert.equal(wsTateResp.result.wsConfig.effectiveVertical, true);
    assert.equal(wsTateResp.result.wsConfig.outputWidth, 144);
    assert.equal(wsTateResp.result.wsConfig.outputHeight, 224);

    let wsTateFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(22 + i, (22 + i) * 13250));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 144);
      assert.equal(vMsg.payload.height, 224);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "WS TATE resize must emit keyframe");
      }
      wsTateFb = tierA.apply(vMsg.payload);
      assert.equal(wsTateFb.rgba.length, 144 * 224 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.wsTateDimensions = `${wsTateFb.width}x${wsTateFb.height}`;
    summary.wsTateRgbaSha256 = crypto
      .createHash("sha256")
      .update(wsTateFb.rgba)
      .digest("hex");

    // =======================================================================
    // 11. SNK Neo Geo Pocket / Color Live Emulation (160x152 + BYO ngp-bios Mount/Clear)
    // =======================================================================
    const loadNgp = await callControl("load_system", {
      system: "ngp",
      syntheticSmoke: true,
      ngpModel: "color",
      ngpLanguage: "en",
      ngpLcdColorCorrection: true,
      ngpMonoPalette: "grayscale",
      ngpBiosMode: "hle",
    });
    assert.equal(loadNgp.ok, true, `NGP load_system failed: ${loadNgp.error}`);
    assert.equal(loadNgp.result.system, "ngp");

    let ngpHleFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(24 + i, (24 + i) * 16680));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 160);
      assert.equal(vMsg.payload.height, 152);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "NGP initial frame must be keyframe");
      }
      ngpHleFb = tierA.apply(vMsg.payload);
      assert.equal(ngpHleFb.rgba.length, 160 * 152 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.ok(aMsg.payload.sampleFrames > 0);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.ngpDimensions = `${ngpHleFb.width}x${ngpHleFb.height}`;
    summary.ngpHleRgbaSha256 = crypto
      .createHash("sha256")
      .update(ngpHleFb.rgba)
      .digest("hex");

    // Verify rewind populated before BYO ngp-bios mount, invalid size rejected, mount & clear reset.
    const ngpRwPre = await callControl("rewind_op", { action: "stats" });
    assert.equal(ngpRwPre.ok, true);
    assert.ok(
      ngpRwPre.result.framesRewindable >= 1,
      "NGP rewind should have frames before BIOS mount",
    );

    const ngpBadBios = await callControl("mount_firmware", {
      slotKey: "ngp-bios",
      dataBase64: Buffer.alloc(1024).toString("base64"),
    });
    assert.equal(ngpBadBios.ok, false, "invalid 1 KiB ngp-bios must be rejected");

    const ngpCfgAuto = await callControl("set_config", {
      ngpBiosMode: "auto",
      rewindStride: 1,
    });
    assert.equal(ngpCfgAuto.ok, true);

    const ngpByoBios = buildSyntheticNgpByoBios();
    const ngpMountBios = await callControl("mount_firmware", {
      slotKey: "ngp-bios",
      dataBase64: ngpByoBios.toString("base64"),
    });
    assert.equal(ngpMountBios.ok, true, `NGP mount_firmware failed: ${ngpMountBios.error}`);
    assert.equal(ngpMountBios.result.mounted, true);
    assert.equal(ngpMountBios.result.byteLength, 64 * 1024);

    const ngpRwPostMount = await callControl("rewind_op", { action: "stats" });
    assert.equal(ngpRwPostMount.ok, true);
    assert.equal(
      ngpRwPostMount.result.framesRewindable,
      0,
      "NGP mount_firmware must clear rewind buffer",
    );

    ws.sendBinary(encodeInputPacket(26, 26 * 16680));
    const ngpBiosV = await ws.nextServerMsg();
    const ngpBiosA = await ws.nextServerMsg();
    const ngpBiosM = await ws.nextServerMsg();
    assert.equal(ngpBiosV.msgType, MsgType.VideoPacket);
    assert.equal(ngpBiosV.payload.displayId, 0);
    assert.equal(ngpBiosV.payload.width, 160);
    assert.equal(ngpBiosV.payload.height, 152);
    assert.equal(
      ngpBiosV.payload.isKeyframe,
      true,
      "NGP mount_firmware must reset video encoder to keyframe",
    );
    tierA.apply(ngpBiosV.payload);
    assert.equal(ngpBiosA.msgType, MsgType.AudioPacket);
    assert.equal(ngpBiosM.msgType, MsgType.FrameMeta);
    assert.ok(ngpBiosM.payload.cyclesExecuted > 0n);

    const ngpClearBios = await callControl("mount_firmware", {
      slotKey: "ngp-bios",
      clear: true,
    });
    assert.equal(ngpClearBios.ok, true, `NGP clear_firmware failed: ${ngpClearBios.error}`);
    assert.equal(ngpClearBios.result.mounted, false);
    assert.equal(ngpClearBios.result.cleared, true);

    const ngpRwPostClear = await callControl("rewind_op", { action: "stats" });
    assert.equal(ngpRwPostClear.ok, true);
    assert.equal(ngpRwPostClear.result.framesRewindable, 0);

    let ngpPostClearFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(27 + i, (27 + i) * 16680));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 160);
      assert.equal(vMsg.payload.height, 152);
      if (i === 0) {
        assert.equal(
          vMsg.payload.isKeyframe,
          true,
          "NGP clear_firmware must reset encoder to keyframe",
        );
      }
      ngpPostClearFb = tierA.apply(vMsg.payload);
      assert.equal(ngpPostClearFb.rgba.length, 160 * 152 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.ngpBiosClearedRgbaSha256 = crypto
      .createHash("sha256")
      .update(ngpPostClearFb.rgba)
      .digest("hex");

    // =======================================================================
    // 12. Nintendo Virtual Boy Live Emulation (384x224 Anaglyph <-> 768x224 SBS 3D)
    // =======================================================================
    const loadVb = await callControl("load_system", {
      system: "vb",
      syntheticSmoke: true,
      vbStereoMode: "anaglyph-red-cyan",
      vbEyeSelect: "left",
      vbAnaglyphGhosting: 0,
      vbParallaxScale: 100,
    });
    assert.equal(loadVb.ok, true, `VB load_system failed: ${loadVb.error}`);
    assert.equal(loadVb.result.system, "vb");

    let vbAnaFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(29 + i, (29 + i) * 19892));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 384);
      assert.equal(vMsg.payload.height, 224);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "VB initial frame must be keyframe");
      }
      vbAnaFb = tierA.apply(vMsg.payload);
      assert.equal(vbAnaFb.rgba.length, 384 * 224 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.ok(aMsg.payload.sampleFrames > 0);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.vbAnaglyphDimensions = `${vbAnaFb.width}x${vbAnaFb.height}`;
    summary.vbAnaglyphRgbaSha256 = crypto
      .createHash("sha256")
      .update(vbAnaFb.rgba)
      .digest("hex");

    // Dynamic stereoscopic resize: 384x224 Anaglyph -> 768x224 Side-by-Side 3D.
    const vbSbsResp = await callControl("set_config", {
      vbStereoMode: "sbs-3d",
      vbEyeSelect: "left",
      vbAnaglyphGhosting: 15,
      vbParallaxScale: 125,
    });
    assert.equal(vbSbsResp.ok, true, `VB set_config failed: ${vbSbsResp.error}`);
    assert.equal(vbSbsResp.result.vbConfig.stereoMode, "sbs-3d");
    assert.equal(vbSbsResp.result.vbConfig.anaglyphGhosting, 15);
    assert.equal(vbSbsResp.result.vbConfig.parallaxScale, 125);
    assert.equal(vbSbsResp.result.vbConfig.outputWidth, 768);
    assert.equal(vbSbsResp.result.vbConfig.outputHeight, 224);

    let vbSbsFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(31 + i, (31 + i) * 19892));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      assert.equal(vMsg.payload.width, 768);
      assert.equal(vMsg.payload.height, 224);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "VB SBS 3D resize must emit keyframe");
      }
      vbSbsFb = tierA.apply(vMsg.payload);
      assert.equal(vbSbsFb.rgba.length, 768 * 224 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.vbSbsDimensions = `${vbSbsFb.width}x${vbSbsFb.height}`;
    summary.vbSbsRgbaSha256 = crypto
      .createHash("sha256")
      .update(vbSbsFb.rgba)
      .digest("hex");

    // =======================================================================
    // 13. IBM PC / MS-DOS Live Emulation (Pc386Dx -> PcXt8086 CGA Composite)
    // =======================================================================
    const loadDos = await callControl("load_system", {
      system: "dos",
      syntheticSmoke: true,
      dosProfile: "pc386dx",
      dosRamMb: 16,
      dosCgaComposite: false,
      useWasmJit: false,
    });
    assert.equal(loadDos.ok, true, `DOS load_system failed: ${loadDos.error}`);
    assert.equal(loadDos.result.system, "dos");

    let dos386Fb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(33 + i, (33 + i) * 14268));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "DOS initial frame must be keyframe");
      }
      dos386Fb = tierA.apply(vMsg.payload);
      assert.ok(dos386Fb.width >= 320 && dos386Fb.height >= 200);
      assert.equal(dos386Fb.rgba.length, dos386Fb.width * dos386Fb.height * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.ok(aMsg.payload.sampleFrames > 0);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.dos386Dimensions = `${dos386Fb.width}x${dos386Fb.height}`;
    summary.dos386RgbaSha256 = crypto
      .createHash("sha256")
      .update(dos386Fb.rgba)
      .digest("hex");

    const dosDbg = await callControl("debug_rpc", { method: "status" });
    assert.equal(dosDbg.ok, true, `DOS debug_rpc failed: ${dosDbg.error}`);
    assert.equal(dosDbg.result.cpuCount, 1);

    const dosXtResp = await callControl("set_config", {
      dosProfile: "pcxt8086",
      dosRamMb: 1,
      dosCgaComposite: true,
      useWasmJit: false,
    });
    assert.equal(dosXtResp.ok, true, `DOS set_config failed: ${dosXtResp.error}`);
    assert.equal(dosXtResp.result.dosConfig.profile, "pcxt8086");
    assert.equal(dosXtResp.result.dosConfig.ramMb, 1);
    assert.equal(dosXtResp.result.dosConfig.cgaComposite, true);
    assert.equal(dosXtResp.result.dosConfig.useWasmJit, false);

    let dosXtFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(35 + i, (35 + i) * 16683));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "DOS profile switch must emit keyframe");
      }
      dosXtFb = tierA.apply(vMsg.payload);
      assert.equal(dosXtFb.rgba.length, dosXtFb.width * dosXtFb.height * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.dosXtCompDimensions = `${dosXtFb.width}x${dosXtFb.height}`;
    summary.dosXtCompRgbaSha256 = crypto
      .createHash("sha256")
      .update(dosXtFb.rgba)
      .digest("hex");

    // =======================================================================
    // 14. Fujitsu FM Towns Live Emulation (FmTowns33 -> FmTowns16 15kHz)
    // =======================================================================
    const loadFmtowns = await callControl("load_system", {
      system: "fmtowns",
      syntheticSmoke: true,
      fmtownsProfile: "fmtowns33",
      fmtownsRamMb: 16,
      fmtownsScanlineMode: "off",
      useWasmJit: false,
    });
    assert.equal(loadFmtowns.ok, true, `FM Towns load_system failed: ${loadFmtowns.error}`);
    assert.equal(loadFmtowns.result.system, "fmtowns");

    let ft33Fb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(37 + i, (37 + i) * 16683));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "FM Towns initial frame must be keyframe");
      }
      ft33Fb = tierA.apply(vMsg.payload);
      assert.ok(ft33Fb.width >= 256 && ft33Fb.height >= 200);
      assert.equal(ft33Fb.rgba.length, ft33Fb.width * ft33Fb.height * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.ok(aMsg.payload.sampleFrames > 0);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.fmtowns33Dimensions = `${ft33Fb.width}x${ft33Fb.height}`;
    summary.fmtowns33RgbaSha256 = crypto
      .createHash("sha256")
      .update(ft33Fb.rgba)
      .digest("hex");

    const ftDbg = await callControl("debug_rpc", { method: "status" });
    assert.equal(ftDbg.ok, true, `FM Towns debug_rpc failed: ${ftDbg.error}`);
    assert.equal(ftDbg.result.cpuCount, 1);

    const ft16Resp = await callControl("set_config", {
      fmtownsProfile: "fmtowns16",
      fmtownsRamMb: 4,
      fmtownsScanlineMode: "15khz",
      useWasmJit: false,
    });
    assert.equal(ft16Resp.ok, true, `FM Towns set_config failed: ${ft16Resp.error}`);
    assert.equal(ft16Resp.result.fmtownsConfig.profile, "fmtowns16");
    assert.equal(ft16Resp.result.fmtownsConfig.ramMb, 4);
    assert.equal(ft16Resp.result.fmtownsConfig.scanlineMode, "15khz");
    assert.equal(ft16Resp.result.fmtownsConfig.useWasmJit, false);

    let ft16Fb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(39 + i, (39 + i) * 16683));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "FM Towns profile switch must emit keyframe");
      }
      ft16Fb = tierA.apply(vMsg.payload);
      assert.equal(ft16Fb.rgba.length, ft16Fb.width * ft16Fb.height * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.fmtowns16ScanDimensions = `${ft16Fb.width}x${ft16Fb.height}`;
    summary.fmtowns16ScanRgbaSha256 = crypto
      .createHash("sha256")
      .update(ft16Fb.rgba)
      .digest("hex");

    // =======================================================================
    // 15. Sega Mega-CD / Sega CD Live Emulation (US NTSC 6-btn -> EU PAL Bob)
    // =======================================================================
    const loadMcd = await callControl("load_system", {
      system: "mcd",
      syntheticSmoke: true,
      mcdRegion: "us",
      mcdPadMode: "6button",
      mcdDeinterlace: "weave",
      mcdCompositeBlend: false,
      mcdBramCartEnabled: true,
    });
    assert.equal(loadMcd.ok, true, `MCD load_system failed: ${loadMcd.error}`);
    assert.equal(loadMcd.result.system, "mcd");

    let mcdUsFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(41 + i, (41 + i) * 16688));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "MCD initial frame must be keyframe");
      }
      mcdUsFb = tierA.apply(vMsg.payload);
      assert.ok(mcdUsFb.width >= 256 && mcdUsFb.height >= 224);
      assert.equal(mcdUsFb.rgba.length, mcdUsFb.width * mcdUsFb.height * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.ok(aMsg.payload.sampleFrames > 0);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.mcdUsDimensions = `${mcdUsFb.width}x${mcdUsFb.height}`;
    summary.mcdUsRgbaSha256 = crypto
      .createHash("sha256")
      .update(mcdUsFb.rgba)
      .digest("hex");

    const mcdDbg = await callControl("debug_rpc", { method: "status" });
    assert.equal(mcdDbg.ok, true, `MCD debug_rpc failed: ${mcdDbg.error}`);
    assert.equal(mcdDbg.result.cpuCount, 3);

    const mcdEuResp = await callControl("set_config", {
      mcdRegion: "eu",
      mcdPadMode: "3button",
      mcdDeinterlace: "bob",
      mcdCompositeBlend: true,
      mcdBramCartEnabled: false,
    });
    assert.equal(mcdEuResp.ok, true, `MCD set_config failed: ${mcdEuResp.error}`);
    assert.equal(mcdEuResp.result.mcdConfig.region, "eu");
    assert.equal(mcdEuResp.result.mcdConfig.effectiveRegion, "eu");
    assert.equal(mcdEuResp.result.mcdConfig.padMode, "3button");
    assert.equal(mcdEuResp.result.mcdConfig.deinterlace, "bob");
    assert.equal(mcdEuResp.result.mcdConfig.compositeBlend, true);
    assert.equal(mcdEuResp.result.mcdConfig.bramCartEnabled, false);

    let mcdEuFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(43 + i, (43 + i) * 20120));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "MCD region switch must emit keyframe");
      }
      mcdEuFb = tierA.apply(vMsg.payload);
      assert.equal(mcdEuFb.rgba.length, mcdEuFb.width * mcdEuFb.height * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.mcdEuPalDimensions = `${mcdEuFb.width}x${mcdEuFb.height}`;
    summary.mcdEuPalRgbaSha256 = crypto
      .createHash("sha256")
      .update(mcdEuFb.rgba)
      .digest("hex");

    // 15b. Jailed Mega-CD `.m3u` multi-disc playlist boot + traversal/symlink escape rejection
    const mcdDisc1 = buildSyntheticMcdIso("U               ");
    const mcdDisc2 = buildSyntheticMcdIso("E               ");
    fs.writeFileSync(path.join(fixture.romsDir, "mcd_disc1.bin"), mcdDisc1);
    fs.writeFileSync(
      path.join(fixture.romsDir, "mcd_disc1.cue"),
      'FILE "mcd_disc1.bin" BINARY\n  TRACK 01 MODE1/2048\n    INDEX 01 00:00:00\n',
    );
    fs.writeFileSync(path.join(fixture.romsDir, "mcd_disc2.iso"), mcdDisc2);
    fs.writeFileSync(
      path.join(fixture.romsDir, "mcd_multidisc.m3u"),
      "# Mega-CD multi-disc playlist\nmcd_disc1.cue\nmcd_disc2.iso\n",
    );
    fs.writeFileSync(path.join(fixture.outsideDir, "outside_mcd.iso"), mcdDisc1);
    fs.writeFileSync(
      path.join(fixture.romsDir, "mcd_escape_dotdot.m3u"),
      "../outside/outside_mcd.iso\n",
    );
    if (process.platform !== "win32") {
      fs.symlinkSync(
        path.join(fixture.outsideDir, "outside_mcd.iso"),
        path.join(fixture.romsDir, "escape_mcd_link.iso"),
      );
      fs.writeFileSync(
        path.join(fixture.romsDir, "mcd_escape_symlink.m3u"),
        "escape_mcd_link.iso\n",
      );
    }

    const mcdM3uDotDot = await callControl("load_system", {
      system: "mcd",
      path: "mcd_escape_dotdot.m3u",
    });
    assert.equal(
      mcdM3uDotDot.ok,
      false,
      "../ path traversal inside jailed Mega-CD .m3u must be rejected",
    );
    if (process.platform !== "win32") {
      const mcdM3uSymlink = await callControl("load_system", {
        system: "mcd",
        path: "mcd_escape_symlink.m3u",
      });
      assert.equal(
        mcdM3uSymlink.ok,
        false,
        "symlink escape inside jailed Mega-CD .m3u must be rejected",
      );
    }

    const loadMcdM3u = await callControl("load_system", {
      system: "mcd",
      path: "mcd_multidisc.m3u",
    });
    assert.equal(
      loadMcdM3u.ok,
      true,
      `Jailed Mega-CD .m3u load_system failed: ${loadMcdM3u.error}`,
    );
    assert.equal(loadMcdM3u.result.system, "mcd");
    let mcdM3uFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(45 + i, (45 + i) * 16688));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "MCD .m3u boot must emit keyframe");
      }
      mcdM3uFb = tierA.apply(vMsg.payload);
      assert.ok(mcdM3uFb.width >= 256 && mcdM3uFb.height >= 224);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.mcdM3uDimensions = `${mcdM3uFb.width}x${mcdM3uFb.height}`;
    summary.mcdM3uRgbaSha256 = crypto
      .createHash("sha256")
      .update(mcdM3uFb.rgba)
      .digest("hex");

    // =======================================================================
    // 16. Commodore 64 Live Emulation (PAL 6581 Borders -> NTSC 8580 Cropped,
    //     BYO Firmware Mount/Clear, Writable Inline .d64 Drag Mount & Eject)
    // =======================================================================
    const loadC64 = await callControl("load_system", {
      system: "c64",
      syntheticSmoke: true,
      c64Region: "pal",
      c64SidModel: "6581",
      c64DigiBoost: false,
      c64ShowBorders: true,
      c64JoySwap: false,
      c64Mouse1351: false,
      c64TrueDrive1541: false,
    });
    assert.equal(loadC64.ok, true, `C64 load_system failed: ${loadC64.error}`);
    assert.equal(loadC64.result.system, "c64");

    let c64PalFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(47 + i, (47 + i) * 19950));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "C64 initial frame must be keyframe");
      }
      c64PalFb = tierA.apply(vMsg.payload);
      assert.equal(c64PalFb.width, 384);
      assert.equal(c64PalFb.height, 272);
      assert.equal(c64PalFb.rgba.length, 384 * 272 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.ok(aMsg.payload.sampleFrames > 0);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.c64PalBordersDimensions = `${c64PalFb.width}x${c64PalFb.height}`;
    summary.c64PalBordersRgbaSha256 = crypto
      .createHash("sha256")
      .update(c64PalFb.rgba)
      .digest("hex");

    const c64Dbg = await callControl("debug_rpc", { method: "status" });
    assert.equal(c64Dbg.ok, true, `C64 debug_rpc failed: ${c64Dbg.error}`);
    assert.equal(c64Dbg.result.cpuCount, 1);

    const c64NtscResp = await callControl("set_config", {
      c64Region: "ntsc",
      c64SidModel: "8580",
      c64DigiBoost: true,
      c64ShowBorders: false,
      c64JoySwap: true,
      c64Mouse1351: true,
      c64TrueDrive1541: true,
    });
    assert.equal(c64NtscResp.ok, true, `C64 set_config failed: ${c64NtscResp.error}`);
    assert.equal(c64NtscResp.result.c64Config.region, "ntsc");
    assert.equal(c64NtscResp.result.c64Config.sidModel, "8580");
    assert.equal(c64NtscResp.result.c64Config.digiBoost, true);
    assert.equal(c64NtscResp.result.c64Config.showBorders, false);
    assert.equal(c64NtscResp.result.c64Config.joySwap, true);
    assert.equal(c64NtscResp.result.c64Config.mouse1351, true);
    assert.equal(c64NtscResp.result.c64Config.trueDrive1541, true);

    const c64Dbg2 = await callControl("debug_rpc", { method: "status" });
    assert.equal(c64Dbg2.ok, true, `C64 true-drive debug_rpc failed: ${c64Dbg2.error}`);
    assert.equal(c64Dbg2.result.cpuCount, 2);

    let c64NtscFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(49 + i, (49 + i) * 16715));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "C64 region/border switch must emit keyframe");
      }
      c64NtscFb = tierA.apply(vMsg.payload);
      assert.equal(c64NtscFb.width, 320);
      assert.equal(c64NtscFb.height, 200);
      assert.equal(c64NtscFb.rgba.length, 320 * 200 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.c64NtscCroppedDimensions = `${c64NtscFb.width}x${c64NtscFb.height}`;
    summary.c64NtscCroppedRgbaSha256 = crypto
      .createHash("sha256")
      .update(c64NtscFb.rgba)
      .digest("hex");

    // Inline writable .d64 mount (slot 1 = DISK8) + eject + BYO firmware clear round-trip.
    const c64DragD64 = await callControl("mount_drag_media", {
      mode: "inline",
      slotId: 1,
      fileName: "work.d64",
      dataBase64: Buffer.alloc(174_848, 0).toString("base64"),
    });
    assert.equal(c64DragD64.ok, true, `C64 inline .d64 mount failed: ${c64DragD64.error}`);
    const c64EjectD64 = await callControl("eject_media", { slotId: 1 });
    assert.equal(c64EjectD64.ok, true, `C64 DISK8 eject failed: ${c64EjectD64.error}`);
    const c64FwClear = await callControl("mount_firmware", {
      slotId: "c64-kernal",
      clear: true,
    });
    assert.equal(c64FwClear.ok, true, `C64 firmware clear failed: ${c64FwClear.error}`);

    // =======================================================================
    // 17. Commodore Amiga 500/1200 Live Emulation (A500 PAL -> A1200 NTSC AGA,
    //     BYO Kickstart Clear, Writable Inline .adf Drag Mount & Eject)
    // =======================================================================
    const loadAmiga = await callControl("load_system", {
      system: "amiga",
      syntheticSmoke: true,
      amigaModel: "a500",
      amigaRegion: "pal",
      amigaChipRamKb: 512,
      amigaSlowRamKb: 512,
      amigaFastRamMb: 0,
      amigaDeinterlace: "weave",
      amigaAudioFilter: "auto",
      amigaStereoSep: 70,
      amigaFloppyTurbo: false,
      amigaCd32Pad: false,
    });
    assert.equal(loadAmiga.ok, true, `Amiga load_system failed: ${loadAmiga.error}`);
    assert.equal(loadAmiga.result.system, "amiga");

    let amigaA500Fb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(51 + i, (51 + i) * 20000));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(vMsg.payload.displayId, 0);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "Amiga initial frame must be keyframe");
      }
      amigaA500Fb = tierA.apply(vMsg.payload);
      assert.ok(amigaA500Fb.width >= 320 && amigaA500Fb.height >= 200);
      assert.equal(amigaA500Fb.rgba.length, amigaA500Fb.width * amigaA500Fb.height * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.ok(aMsg.payload.sampleFrames > 0);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.amigaA500PalDimensions = `${amigaA500Fb.width}x${amigaA500Fb.height}`;
    summary.amigaA500PalRgbaSha256 = crypto
      .createHash("sha256")
      .update(amigaA500Fb.rgba)
      .digest("hex");

    const amigaDbg = await callControl("debug_rpc", { method: "status" });
    assert.equal(amigaDbg.ok, true, `Amiga debug_rpc failed: ${amigaDbg.error}`);
    assert.equal(amigaDbg.result.cpuCount, 1);

    const amigaA1200Resp = await callControl("set_config", {
      amigaModel: "a1200",
      amigaRegion: "ntsc",
      amigaChipRamKb: 2048,
      amigaSlowRamKb: 0,
      amigaFastRamMb: 4,
      amigaDeinterlace: "bob",
      amigaAudioFilter: "off",
      amigaStereoSep: 90,
      amigaFloppyTurbo: true,
      amigaCd32Pad: true,
    });
    assert.equal(amigaA1200Resp.ok, true, `Amiga set_config failed: ${amigaA1200Resp.error}`);
    assert.equal(amigaA1200Resp.result.amigaConfig.model, "a1200");
    assert.equal(amigaA1200Resp.result.amigaConfig.region, "ntsc");
    assert.equal(amigaA1200Resp.result.amigaConfig.chipRamKb, 2048);
    assert.equal(amigaA1200Resp.result.amigaConfig.slowRamKb, 0);
    assert.equal(amigaA1200Resp.result.amigaConfig.fastRamMb, 4);
    assert.equal(amigaA1200Resp.result.amigaConfig.deinterlace, "bob");
    assert.equal(amigaA1200Resp.result.amigaConfig.audioFilter, "off");
    assert.equal(amigaA1200Resp.result.amigaConfig.stereoSeparation, 90);
    assert.equal(amigaA1200Resp.result.amigaConfig.floppyTurbo, true);
    assert.equal(amigaA1200Resp.result.amigaConfig.cd32Pad, true);

    let amigaA1200Fb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(53 + i, (53 + i) * 16683));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "Amiga model/region switch must emit keyframe");
      }
      amigaA1200Fb = tierA.apply(vMsg.payload);
      assert.ok(amigaA1200Fb.width >= 320 && amigaA1200Fb.height >= 200);
      assert.equal(amigaA1200Fb.rgba.length, amigaA1200Fb.width * amigaA1200Fb.height * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.amigaA1200NtscDimensions = `${amigaA1200Fb.width}x${amigaA1200Fb.height}`;
    summary.amigaA1200NtscRgbaSha256 = crypto
      .createHash("sha256")
      .update(amigaA1200Fb.rgba)
      .digest("hex");

    // Inline writable .adf mount (slot 0 = DF0) + eject + BYO Kickstart clear round-trip.
    const amigaDragAdf = await callControl("mount_drag_media", {
      mode: "inline",
      slotId: 0,
      fileName: "work.adf",
      dataBase64: Buffer.alloc(901_120, 0).toString("base64"),
    });
    assert.equal(amigaDragAdf.ok, true, `Amiga inline .adf mount failed: ${amigaDragAdf.error}`);
    const amigaEjectAdf = await callControl("eject_media", { slotId: 0 });
    assert.equal(amigaEjectAdf.ok, true, `Amiga DF0 eject failed: ${amigaEjectAdf.error}`);
    const amigaFwClear = await callControl("mount_firmware", {
      slotId: "amiga-kickstart",
      clear: true,
    });
    assert.equal(amigaFwClear.ok, true, `Amiga firmware clear failed: ${amigaFwClear.error}`);

    // =======================================================================
    // 18. ColecoVision Live Emulation (NTSC 256x192 -> PAL SGM 288x216 Overscan,
    //     BYO OS7 BIOS Clear)
    // =======================================================================
    const loadColeco = await callControl("load_system", {
      system: "coleco",
      syntheticSmoke: true,
      colecoRegion: "ntsc",
      colecoSgm: false,
      colecoSpriteLimit: true,
      colecoOverscanBorder: false,
      colecoBiosMode: "hle",
      colecoController: "standard",
    });
    assert.equal(loadColeco.ok, true, `Coleco load_system failed: ${loadColeco.error}`);
    assert.equal(loadColeco.result.system, "coleco");

    let colecoNtscFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(55 + i, (55 + i) * 16688));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "Coleco initial frame must be keyframe");
      }
      colecoNtscFb = tierA.apply(vMsg.payload);
      assert.equal(colecoNtscFb.width, 256);
      assert.equal(colecoNtscFb.height, 192);
      assert.equal(colecoNtscFb.rgba.length, 256 * 192 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(aMsg.payload.sampleRate, 48000);
      assert.equal(aMsg.payload.channels, 2);
      assert.ok(aMsg.payload.sampleFrames > 0);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.colecoNtscDimensions = `${colecoNtscFb.width}x${colecoNtscFb.height}`;
    summary.colecoNtscRgbaSha256 = crypto
      .createHash("sha256")
      .update(colecoNtscFb.rgba)
      .digest("hex");

    const colecoPalResp = await callControl("set_config", {
      colecoRegion: "pal",
      colecoSgm: true,
      colecoSpriteLimit: false,
      colecoOverscanBorder: true,
      colecoBiosMode: "auto",
      colecoController: "super-action",
    });
    assert.equal(colecoPalResp.ok, true, `Coleco set_config failed: ${colecoPalResp.error}`);
    assert.equal(colecoPalResp.result.colecoConfig.region, "pal");
    assert.equal(colecoPalResp.result.colecoConfig.sgm, true);
    assert.equal(colecoPalResp.result.colecoConfig.spriteLimit, false);
    assert.equal(colecoPalResp.result.colecoConfig.overscanBorder, true);
    assert.equal(colecoPalResp.result.colecoConfig.biosMode, "auto");
    assert.equal(colecoPalResp.result.colecoConfig.controller, "super-action");

    let colecoPalFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(57 + i, (57 + i) * 20120));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "Coleco overscan switch must emit keyframe");
      }
      colecoPalFb = tierA.apply(vMsg.payload);
      assert.equal(colecoPalFb.width, 288);
      assert.equal(colecoPalFb.height, 216);
      assert.equal(colecoPalFb.rgba.length, 288 * 216 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.colecoPalOverscanDimensions = `${colecoPalFb.width}x${colecoPalFb.height}`;
    summary.colecoPalOverscanRgbaSha256 = crypto
      .createHash("sha256")
      .update(colecoPalFb.rgba)
      .digest("hex");

    const colecoFwClear = await callControl("mount_firmware", {
      slotId: "coleco-bios",
      clear: true,
    });
    assert.equal(colecoFwClear.ok, true, `Coleco firmware clear failed: ${colecoFwClear.error}`);

    // =======================================================================
    // 19. Atari 2600/7800 Live Emulation (2600 NTSC -> 7800 PAL POKEY/HSC,
    //     BYO a7800-bios Clear)
    // =======================================================================
    const loadAtari = await callControl("load_system", {
      system: "atari",
      syntheticSmoke: true,
      atariModel: "atari2600",
      atariRegion: "ntsc",
      atariPhosphorBlend: false,
      atariArtifactColors: false,
      atariController: "joystick",
      atariPokey: "off",
      atariHsc: false,
    });
    assert.equal(loadAtari.ok, true, `Atari load_system failed: ${loadAtari.error}`);
    assert.equal(loadAtari.result.system, "atari");

    let atari2600Fb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(59 + i, (59 + i) * 16683));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "Atari 2600 initial frame must be keyframe");
      }
      atari2600Fb = tierA.apply(vMsg.payload);
      assert.equal(atari2600Fb.width, 160);
      assert.ok(atari2600Fb.height >= 192 && atari2600Fb.height <= 228);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.atari2600NtscDimensions = `${atari2600Fb.width}x${atari2600Fb.height}`;
    summary.atari2600NtscRgbaSha256 = crypto
      .createHash("sha256")
      .update(atari2600Fb.rgba)
      .digest("hex");

    const atari7800Resp = await callControl("set_config", {
      atariModel: "atari7800",
      atariRegion: "pal",
      atariPhosphorBlend: true,
      atariArtifactColors: true,
      atariController: "proline",
      atariPokey: "0450",
      atariHsc: true,
    });
    assert.equal(atari7800Resp.ok, true, `Atari set_config failed: ${atari7800Resp.error}`);
    assert.equal(atari7800Resp.result.atariConfig.model, "atari7800");
    assert.equal(atari7800Resp.result.atariConfig.activeModel, "atari7800");
    assert.equal(atari7800Resp.result.atariConfig.region, "pal");
    assert.equal(atari7800Resp.result.atariConfig.phosphorBlend, true);
    assert.equal(atari7800Resp.result.atariConfig.artifactColors, true);
    assert.equal(atari7800Resp.result.atariConfig.controller, "proline");
    assert.equal(atari7800Resp.result.atariConfig.pokey, "0450");
    assert.equal(atari7800Resp.result.atariConfig.hscEnabled, true);

    let atari7800Fb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(61 + i, (61 + i) * 20000));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "Atari 7800 switch must emit keyframe");
      }
      atari7800Fb = tierA.apply(vMsg.payload);
      assert.ok(atari7800Fb.width === 160 || atari7800Fb.width === 320);
      assert.equal(atari7800Fb.height, 240);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.atari7800PalDimensions = `${atari7800Fb.width}x${atari7800Fb.height}`;
    summary.atari7800PalRgbaSha256 = crypto
      .createHash("sha256")
      .update(atari7800Fb.rgba)
      .digest("hex");

    const atariFwClear = await callControl("mount_firmware", {
      slotId: "a7800-bios",
      clear: true,
    });
    assert.equal(atariFwClear.ok, true, `Atari firmware clear failed: ${atariFwClear.error}`);

    // =======================================================================
    // 20. Atari Lynx Live Emulation (Normal 160x102 -> Live Left-90 TATE 102x160
    //     without Rewind Wipe, BYO lynx-boot Clear)
    // =======================================================================
    const loadLynx = await callControl("load_system", {
      system: "lynx",
      syntheticSmoke: true,
      lynxModel: "lynx2",
      lynxOrientation: "normal",
      lynxAutoRotateControls: true,
      lynxLcdColorCorrection: true,
      lynxLcdGrid: false,
      lynxBiosMode: "hle",
    });
    assert.equal(loadLynx.ok, true, `Lynx load_system failed: ${loadLynx.error}`);
    assert.equal(loadLynx.result.system, "lynx");

    let lynxNormalFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(63 + i, (63 + i) * 16667));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "Lynx initial frame must be keyframe");
      }
      lynxNormalFb = tierA.apply(vMsg.payload);
      assert.equal(lynxNormalFb.width, 160);
      assert.equal(lynxNormalFb.height, 102);
      assert.equal(lynxNormalFb.rgba.length, 160 * 102 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.lynxNormalDimensions = `${lynxNormalFb.width}x${lynxNormalFb.height}`;
    summary.lynxNormalRgbaSha256 = crypto
      .createHash("sha256")
      .update(lynxNormalFb.rgba)
      .digest("hex");

    const lynxTateResp = await callControl("set_config", {
      lynxOrientation: "left-90",
      lynxAutoRotateControls: true,
      lynxLcdColorCorrection: false,
      lynxLcdGrid: true,
    });
    assert.equal(lynxTateResp.ok, true, `Lynx TATE set_config failed: ${lynxTateResp.error}`);
    assert.equal(lynxTateResp.result.lynxConfig.orientation, "left-90");
    assert.equal(lynxTateResp.result.lynxConfig.effectiveOrientation, "left-90");
    assert.equal(lynxTateResp.result.lynxConfig.isVertical, true);
    assert.equal(lynxTateResp.result.lynxConfig.lcdColorCorrection, false);
    assert.equal(lynxTateResp.result.lynxConfig.lcdGrid, true);
    assert.equal(lynxTateResp.result.lynxConfig.clearRewind, false);

    let lynxTateFb = null;
    for (let i = 0; i < 2; i++) {
      ws.sendBinary(encodeInputPacket(65 + i, (65 + i) * 16667));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      if (i === 0) {
        assert.equal(vMsg.payload.isKeyframe, true, "Lynx TATE switch must emit keyframe");
      }
      lynxTateFb = tierA.apply(vMsg.payload);
      assert.equal(lynxTateFb.width, 102);
      assert.equal(lynxTateFb.height, 160);
      assert.equal(lynxTateFb.rgba.length, 102 * 160 * 4);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      assert.ok(mMsg.payload.cyclesExecuted > 0n);
    }
    summary.lynxTateDimensions = `${lynxTateFb.width}x${lynxTateFb.height}`;
    summary.lynxTateRgbaSha256 = crypto
      .createHash("sha256")
      .update(lynxTateFb.rgba)
      .digest("hex");

    const lynxFwClear = await callControl("mount_firmware", {
      slotId: "lynx-boot",
      clear: true,
    });
    assert.equal(lynxFwClear.ok, true, `Lynx firmware clear failed: ${lynxFwClear.error}`);

    // =======================================================================
    // 21. Phase 21 QA Parity (P21HW-04, P21HW-06, P21HW-08, P21HW-09):
    //     - Header-aware `list_library` inference & collision guards
    //     - Atari 7800 simultaneous HSC NVRAM (Slot 1) + SaveKey EEPROM (Slot 2)
    //       + `atariActiveModel` response parity
    //     - Lynx Right-90 `"auto"` `lynxEffectiveOrientation` / `effectiveOrientation`
    // =======================================================================
    const p21A78 = buildSyntheticA78HscSaveKeyRom();
    const p21LynxR90 = buildSyntheticLynxRight90Lnx();
    const p21Coleco8k = Buffer.alloc(8192, 0);
    p21Coleco8k[0] = 0xaa;
    p21Coleco8k[1] = 0x55;
    const p21A2600Guard = Buffer.alloc(4096, 0xea);
    p21A2600Guard[0] = 0xaa;
    p21A2600Guard[1] = 0x55;
    const p21MdGuard = Buffer.alloc(16 * 1024, 0);
    p21MdGuard[0] = 0xaa;
    p21MdGuard[1] = 0x55;
    p21MdGuard.write("SEGA", 0x100, "latin1");
    const p21SmsGuard = Buffer.alloc(32 * 1024, 0);
    p21SmsGuard[0] = 0x55;
    p21SmsGuard[1] = 0xaa;
    p21SmsGuard.write("TMR SEGA", 0x7ff0, "latin1");

    fs.writeFileSync(path.join(fixture.romsDir, "p21_a78_dual.a78"), p21A78);
    fs.writeFileSync(path.join(fixture.romsDir, "p21_lynx_right90.lnx"), p21LynxR90);
    fs.writeFileSync(path.join(fixture.romsDir, "p21_coleco_8k.bin"), p21Coleco8k);
    fs.writeFileSync(path.join(fixture.romsDir, "p21_a2600_4k.bin"), p21A2600Guard);
    fs.writeFileSync(path.join(fixture.romsDir, "p21_md_guard.bin"), p21MdGuard);
    fs.writeFileSync(path.join(fixture.romsDir, "p21_sms_guard.bin"), p21SmsGuard);

    const p21Lib = await callControl("list_library");
    assert.equal(p21Lib.ok, true);
    const p21ByPath = new Map(p21Lib.result.items.map((e) => [e.path, e.inferredSystem]));
    assert.equal(p21ByPath.get("p21_coleco_8k.bin"), "coleco");
    assert.equal(p21ByPath.get("p21_a78_dual.a78"), "atari");
    assert.equal(p21ByPath.get("p21_lynx_right90.lnx"), "lynx");
    assert.notEqual(p21ByPath.get("p21_a2600_4k.bin"), "coleco");
    assert.notEqual(p21ByPath.get("p21_md_guard.bin"), "coleco");
    assert.notEqual(p21ByPath.get("p21_sms_guard.bin"), "coleco");

    const loadA78Dual = await callControl("load_system", {
      system: "atari",
      path: "p21_a78_dual.a78",
      atariModel: "auto",
      atariHsc: true,
      savePath: "conf_savekey.eep",
      hscSavePath: "conf_hsc.nv",
      auxSavePaths: ["conf_hsc.nv", "conf_savekey.eep"],
    });
    assert.equal(loadA78Dual.ok, true, `Atari dual-save load failed: ${loadA78Dual.error}`);
    assert.equal(loadA78Dual.result.atariActiveModel, "atari7800");
    const pingA78 = await callControl("ping");
    assert.equal(pingA78.result.atariActiveModel, "atari7800");

    for (let i = 0; i < 3; i++) {
      ws.sendBinary(encodeInputPacket(67 + i, (67 + i) * 16683));
      const vMsg = await ws.nextServerMsg();
      const aMsg = await ws.nextServerMsg();
      const mMsg = await ws.nextServerMsg();
      assert.equal(vMsg.msgType, MsgType.VideoPacket);
      assert.equal(aMsg.msgType, MsgType.AudioPacket);
      assert.equal(mMsg.msgType, MsgType.FrameMeta);
      tierA.apply(vMsg.payload);
    }

    // Switching to Lynx flushes BOTH Atari 7800 save slots to disk AND checks Lynx Right-90 parity.
    const loadLynxR90 = await callControl("load_system", {
      system: "lynx",
      path: "p21_lynx_right90.lnx",
      lynxOrientation: "auto",
      lynxBiosMode: "hle",
    });
    assert.equal(loadLynxR90.ok, true, `Lynx Right-90 load failed: ${loadLynxR90.error}`);
    assert.equal(loadLynxR90.result.lynxEffectiveOrientation, "right-90");
    assert.equal(loadLynxR90.result.effectiveOrientation, "right-90");

    const pingLynxR90 = await callControl("ping");
    assert.equal(pingLynxR90.result.lynxEffectiveOrientation, "right-90");
    assert.equal(pingLynxR90.result.effectiveOrientation, "right-90");

    const hscFile = fs.readFileSync(path.join(fixture.savesDir, "conf_hsc.nv"));
    assert.equal(hscFile.length, 4096, "Atari 7800 HSC NVRAM must flush exact 4 KiB");
    assert.equal(hscFile.subarray(0, 4).toString("latin1"), "HSC!");

    const savekeyFile = fs.readFileSync(path.join(fixture.savesDir, "conf_savekey.eep"));
    assert.equal(savekeyFile.length, 32 * 1024, "Atari 7800 SaveKey EEPROM must flush exact 32 KiB");
    assert.deepEqual(Array.from(savekeyFile.subarray(0x10, 0x12)), [0x5a, 0xa5]);

    ws.sendBinary(encodeInputPacket(70, 70 * 16667));
    const vR90 = await ws.nextServerMsg();
    const aR90 = await ws.nextServerMsg();
    const mR90 = await ws.nextServerMsg();
    assert.equal(vR90.msgType, MsgType.VideoPacket);
    assert.equal(vR90.payload.width, 102);
    assert.equal(vR90.payload.height, 160);
    assert.equal(aR90.msgType, MsgType.AudioPacket);
    assert.equal(mR90.msgType, MsgType.FrameMeta);

    // RFC 6455 Ping -> Pong liveness check.
    ws.sendPing(Buffer.from("wasmulator-ping"));
    const pong = await ws.nextFrame();
    assert.equal(pong.type, "pong");
    assert.equal(pong.payload.toString("utf8"), "wasmulator-ping");
  } finally {
    ws.close();
  }

  return summary;
}

// ---------------------------------------------------------------------------
// Test Suite Registration
// ---------------------------------------------------------------------------

describe("@wasmulator/server native API & CLI flag parser", () => {
  it("resolves native addon and exposes protocolVersion, availableSystems, and NativeServerHandle", () => {
    const addonPath = resolveNativeAddonPath();
    assert.ok(fs.existsSync(addonPath), `resolved addon must exist: ${addonPath}`);
    assert.equal(protocolVersion(), PROTOCOL_VERSION);

    const systems = availableSystems();
    assert.equal(systems.length, 31);
    for (const s of EXPECTED_SYSTEMS_SUBSET) {
      assert.ok(systems.includes(s), `missing system ${s}`);
    }

    const handle = startServer({ port: 0, rewindCapMb: 128 });
    try {
      assert.equal(handle.isRunning(), true);
      assert.ok(handle.port() > 0);
      assert.equal(handle.addr(), `127.0.0.1:${handle.port()}`);
      assert.equal(handle.wsUrl(), `ws://127.0.0.1:${handle.port()}/ws`);
      assert.equal(handle.webUrl(), null);
      const token = handle.pairingToken();
      assert.equal(token.length, 22);
      assert.equal(
        handle.pairingUrl(),
        `#server=127.0.0.1:${handle.port()}&token=${token}`,
      );
      assert.equal(
        handle.pairingUrl("https://wasmulator.github.io"),
        `https://wasmulator.github.io/#server=127.0.0.1:${handle.port()}&token=${token}`,
      );

      const status = JSON.parse(handle.statusJson());
      assert.equal(status.running, true);
      assert.equal(status.host_kind, "napi-node");
      assert.equal(status.port, handle.port());
    } finally {
      handle.stop();
    }
    assert.equal(handle.isRunning(), false);

    // Also confirm factory static entrypoint `NativeServerHandle.start(...)`.
    const factoryHandle = NativeServerHandle.start({ port: 0, preferCranelift: false });
    try {
      const st = JSON.parse(factoryHandle.statusJson());
      assert.equal(st.host_kind, "napi-node");
      assert.equal(st.jit_backend, "ir-interpreter");
    } finally {
      factoryHandle.stop();
    }
  });

  it("parses all CLI flags identically to wasmulator serve", () => {
    const parsed = parseServerCliArgs([
      "--port",
      "0",
      "--roms-dir",
      "/tmp/roms",
      "--saves-dir=/tmp/saves",
      "--firmware-dir",
      "/tmp/fw",
      "--serve-web",
      "/tmp/web",
      "--allow-origin",
      "https://a.example",
      "--allow-origin=https://b.example",
      "--allow-lan",
      "--rewind-mb",
      "128",
      "--no-native-jit",
      "--print-ready-json",
    ]);
    assert.equal(parsed.port, 0);
    assert.equal(parsed.romsDir, "/tmp/roms");
    assert.equal(parsed.savesDir, "/tmp/saves");
    assert.equal(parsed.firmwareDir, "/tmp/fw");
    assert.equal(parsed.serveWebDir, "/tmp/web");
    assert.deepEqual(parsed.allowOrigins, ["https://a.example", "https://b.example"]);
    assert.equal(parsed.allowLan, true);
    assert.equal(parsed.rewindCapMb, 128);
    assert.equal(parsed.preferCranelift, false);
    assert.equal(parsed.printReadyJson, true);

    // Bare --serve-web followed by another flag must not consume the next flag as a path.
    const bareServe = parseServerCliArgs(["--serve-web", "--port", "0"]);
    assert.ok(bareServe.serveWebDir && !bareServe.serveWebDir.startsWith("-"));
    assert.equal(bareServe.port, 0);
  });

  it("supports WASMULATOR_SERVER_NATIVE_PATH override, symlinked bin invocation, and --allow-lan warning", async () => {
    // 1. Missing WASMULATOR_SERVER_NATIVE_PATH fails with a clear diagnostic.
    const prevEnv = process.env.WASMULATOR_SERVER_NATIVE_PATH;
    try {
      process.env.WASMULATOR_SERVER_NATIVE_PATH = path.join(
        os.tmpdir(),
        "does-not-exist-wasmulator-server.node",
      );
      assert.throws(() => resolveNativeAddonPath(), /WASMULATOR_SERVER_NATIVE_PATH/);
    } finally {
      if (prevEnv === undefined) {
        delete process.env.WASMULATOR_SERVER_NATIVE_PATH;
      } else {
        process.env.WASMULATOR_SERVER_NATIVE_PATH = prevEnv;
      }
    }

    // 2. Verify raw LZ4 decoder handles overlapping RLE matches + Tier A dirty-tile blit.
    // Encode 4 literal bytes [0x11, 0x22, 0x33, 0x44] followed by match offset=4, len=12 (token 0x48).
    const lz4Sample = Uint8Array.from([0x48, 0x11, 0x22, 0x33, 0x44, 0x04, 0x00]);
    const lz4Out = lz4DecompressRawBlock(lz4Sample, 16);
    assert.deepEqual(
      Array.from(lz4Out),
      [
        0x11, 0x22, 0x33, 0x44,
        0x11, 0x22, 0x33, 0x44,
        0x11, 0x22, 0x33, 0x44,
        0x11, 0x22, 0x33, 0x44,
      ],
    );

    // 3. Symlinked bin invocation (simulates `npx @wasmulator/server`) + `--allow-lan` warning.
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "wasmulator-bin-sym-"));
    try {
      let binEntry = NODE_SERVER_BIN;
      if (process.platform !== "win32") {
        binEntry = path.join(tmpDir, "wasmulator-server");
        fs.symlinkSync(NODE_SERVER_BIN, binEntry);
      }
      const proc = await spawnServerSubprocess(process.execPath, [
        binEntry,
        "--port",
        "0",
        "--allow-lan",
        "--print-ready-json",
      ]);
      try {
        assert.equal(proc.ready.event, "ready");
        assert.equal(proc.ready.hostKind, "napi-node");
        assert.equal(proc.ready.allowLan, true);
        assert.equal(proc.ready.serveWeb, false);
        assert.equal(proc.ready.protocolVersion, PROTOCOL_VERSION);
        assert.equal(proc.ready.rewindCapMb, 256);
        assert.equal(proc.ready.webUrl, undefined);
        assert.match(proc.getStderr(), /SECURITY WARNING.*--allow-lan/i);
      } finally {
        await proc.stop();
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe("Dual-Host LocalServerProtocol v1 Conformance Suite", () => {
  let napiSummary = null;
  const rustCliBin = resolveRustCliBinary();

  it("passes full LocalServerProtocol v1 conformance against @wasmulator/server (napi-node)", async () => {
    const fixture = createServerFixture("napi");
    const extraOrigin = "https://custom.wasmulator.test";
    const proc = await spawnServerSubprocess(process.execPath, [
      NODE_SERVER_BIN,
      "--port",
      "0",
      "--print-ready-json",
      "--roms-dir",
      fixture.romsDir,
      "--saves-dir",
      fixture.savesDir,
      "--serve-web",
      fixture.webDir,
      "--allow-origin",
      extraOrigin,
      "--rewind-mb",
      "128",
    ]);

    try {
      assert.equal(proc.ready.event, "ready");
      assert.equal(proc.ready.hostKind, "napi-node");
      assert.ok(proc.ready.port > 0);
      assert.equal(proc.ready.addr, `127.0.0.1:${proc.ready.port}`);
      assert.equal(proc.ready.wsUrl, `ws://127.0.0.1:${proc.ready.port}/ws`);
      assert.equal(proc.ready.webUrl, `http://localhost:${proc.ready.port}`);
      assert.ok(proc.ready.token.length >= 16);
      assert.ok(
        proc.ready.pairingUrl.includes(
          `#server=127.0.0.1:${proc.ready.port}&token=${proc.ready.token}`,
        ),
        `unexpected pairingUrl: ${proc.ready.pairingUrl}`,
      );
      assert.ok(VALID_GPU_BACKENDS.has(proc.ready.gpuBackend));
      assert.ok(VALID_JIT_BACKENDS.has(proc.ready.jitBackend));
      assert.equal(proc.ready.rewindCapMb, 128);
      assert.equal(proc.ready.allowLan, false);
      assert.equal(proc.ready.serveWeb, true);
      assert.equal(proc.ready.protocolVersion, PROTOCOL_VERSION);

      napiSummary = await runFullServerConformance({
        expectedHostKind: "napi-node",
        port: proc.ready.port,
        pairingToken: proc.ready.token,
        fixture,
        extraAllowedOrigin: extraOrigin,
      });
    } finally {
      await proc.stop();
      fixture.cleanup();
    }
  });

  it(
    rustCliBin
      ? `passes identical LocalServerProtocol v1 conformance & parity against wasmulator serve (rust-cli: ${rustCliBin})`
      : "skips rust-cli parity when WASMULATOR_RUST_CLI_BIN is unset",
    { skip: !rustCliBin },
    async () => {
      assert.ok(
        fs.existsSync(rustCliBin),
        `WASMULATOR_RUST_CLI_BIN does not exist: ${rustCliBin}`,
      );
      const fixture = createServerFixture("rust-cli");
      const extraOrigin = "https://custom.wasmulator.test";
      const proc = await spawnServerSubprocess(rustCliBin, [
        "serve",
        "--port",
        "0",
        "--print-ready-json",
        "--roms-dir",
        fixture.romsDir,
        "--saves-dir",
        fixture.savesDir,
        "--serve-web",
        fixture.webDir,
        "--allow-origin",
        extraOrigin,
        "--rewind-mb",
        "128",
      ]);

      try {
        assert.equal(proc.ready.event, "ready");
        assert.equal(proc.ready.hostKind, "rust-cli");
        assert.ok(proc.ready.port > 0);
        assert.equal(proc.ready.addr, `127.0.0.1:${proc.ready.port}`);
        assert.equal(proc.ready.wsUrl, `ws://127.0.0.1:${proc.ready.port}/ws`);
        assert.equal(proc.ready.webUrl, `http://localhost:${proc.ready.port}`);
        assert.ok(proc.ready.token.length >= 16);
        assert.ok(
          proc.ready.pairingUrl.includes(
            `#server=127.0.0.1:${proc.ready.port}&token=${proc.ready.token}`,
          ),
          `unexpected pairingUrl: ${proc.ready.pairingUrl}`,
        );
        assert.ok(VALID_GPU_BACKENDS.has(proc.ready.gpuBackend));
        assert.ok(VALID_JIT_BACKENDS.has(proc.ready.jitBackend));
        assert.equal(proc.ready.rewindCapMb, 128);
        assert.equal(proc.ready.allowLan, false);
        assert.equal(proc.ready.serveWeb, true);
        assert.equal(proc.ready.protocolVersion, PROTOCOL_VERSION);

        const rustSummary = await runFullServerConformance({
          expectedHostKind: "rust-cli",
          port: proc.ready.port,
          pairingToken: proc.ready.token,
          fixture,
          extraAllowedOrigin: extraOrigin,
        });

        // Cross-Host 100% Wire & Pixel Parity Assertions (napi-node === rust-cli)!
        assert.ok(napiSummary, "napi-node conformance must have run first");
        assert.equal(rustSummary.protocolVersion, napiSummary.protocolVersion);
        assert.equal(rustSummary.gpuBackend, napiSummary.gpuBackend);
        assert.deepEqual(rustSummary.availableSystems, napiSummary.availableSystems);
        assert.equal(rustSummary.pspDimensions, napiSummary.pspDimensions);
        assert.equal(
          rustSummary.nesFrame1RgbaSha256,
          napiSummary.nesFrame1RgbaSha256,
          "NES frame 1 RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(
          rustSummary.nesFrame4RgbaSha256,
          napiSummary.nesFrame4RgbaSha256,
          "NES frame 4 RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.neogeo320Dimensions, "320x224");
        assert.equal(rustSummary.neogeo320Dimensions, napiSummary.neogeo320Dimensions);
        assert.equal(
          rustSummary.neogeo320RgbaSha256,
          napiSummary.neogeo320RgbaSha256,
          "Neo Geo 320x224 RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.neogeo304Dimensions, "304x224");
        assert.equal(rustSummary.neogeo304Dimensions, napiSummary.neogeo304Dimensions);
        assert.equal(
          rustSummary.neogeo304RgbaSha256,
          napiSummary.neogeo304RgbaSha256,
          "Neo Geo 304x224 overscan-cropped RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(
          rustSummary.neogeoBiosClearedRgbaSha256,
          napiSummary.neogeoBiosClearedRgbaSha256,
          "Neo Geo post-BIOS-clear 304x224 RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.cpsLandscapeDimensions, "384x224");
        assert.equal(rustSummary.cpsLandscapeDimensions, napiSummary.cpsLandscapeDimensions);
        assert.equal(
          rustSummary.cpsLandscapeRgbaSha256,
          napiSummary.cpsLandscapeRgbaSha256,
          "CPS 384x224 landscape RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.cpsTateCwDimensions, "224x384");
        assert.equal(rustSummary.cpsTateCwDimensions, napiSummary.cpsTateCwDimensions);
        assert.equal(
          rustSummary.cpsTateCwRgbaSha256,
          napiSummary.cpsTateCwRgbaSha256,
          "CPS 224x384 TATE CW RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.wsHorizDimensions, "224x144");
        assert.equal(rustSummary.wsHorizDimensions, napiSummary.wsHorizDimensions);
        assert.equal(
          rustSummary.wsHorizRgbaSha256,
          napiSummary.wsHorizRgbaSha256,
          "WS 224x144 horizontal RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.wsTateDimensions, "144x224");
        assert.equal(rustSummary.wsTateDimensions, napiSummary.wsTateDimensions);
        assert.equal(
          rustSummary.wsTateRgbaSha256,
          napiSummary.wsTateRgbaSha256,
          "WS 144x224 TATE RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.ngpDimensions, "160x152");
        assert.equal(rustSummary.ngpDimensions, napiSummary.ngpDimensions);
        assert.equal(
          rustSummary.ngpHleRgbaSha256,
          napiSummary.ngpHleRgbaSha256,
          "NGP 160x152 HLE RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(
          rustSummary.ngpBiosClearedRgbaSha256,
          napiSummary.ngpBiosClearedRgbaSha256,
          "NGP post-BIOS-clear 160x152 RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.vbAnaglyphDimensions, "384x224");
        assert.equal(rustSummary.vbAnaglyphDimensions, napiSummary.vbAnaglyphDimensions);
        assert.equal(
          rustSummary.vbAnaglyphRgbaSha256,
          napiSummary.vbAnaglyphRgbaSha256,
          "VB 384x224 anaglyph RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.vbSbsDimensions, "768x224");
        assert.equal(rustSummary.vbSbsDimensions, napiSummary.vbSbsDimensions);
        assert.equal(
          rustSummary.vbSbsRgbaSha256,
          napiSummary.vbSbsRgbaSha256,
          "VB 768x224 SBS 3D RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.ok(rustSummary.dos386Dimensions);
        assert.equal(rustSummary.dos386Dimensions, napiSummary.dos386Dimensions);
        assert.equal(
          rustSummary.dos386RgbaSha256,
          napiSummary.dos386RgbaSha256,
          "DOS 386DX RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.ok(rustSummary.dosXtCompDimensions);
        assert.equal(rustSummary.dosXtCompDimensions, napiSummary.dosXtCompDimensions);
        assert.equal(
          rustSummary.dosXtCompRgbaSha256,
          napiSummary.dosXtCompRgbaSha256,
          "DOS XT CGA composite RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.ok(rustSummary.fmtowns33Dimensions);
        assert.equal(rustSummary.fmtowns33Dimensions, napiSummary.fmtowns33Dimensions);
        assert.equal(
          rustSummary.fmtowns33RgbaSha256,
          napiSummary.fmtowns33RgbaSha256,
          "FM Towns 33 MHz RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.ok(rustSummary.fmtowns16ScanDimensions);
        assert.equal(rustSummary.fmtowns16ScanDimensions, napiSummary.fmtowns16ScanDimensions);
        assert.equal(
          rustSummary.fmtowns16ScanRgbaSha256,
          napiSummary.fmtowns16ScanRgbaSha256,
          "FM Towns 16 MHz 15kHz scanlines RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.ok(rustSummary.mcdUsDimensions);
        assert.equal(rustSummary.mcdUsDimensions, napiSummary.mcdUsDimensions);
        assert.equal(
          rustSummary.mcdUsRgbaSha256,
          napiSummary.mcdUsRgbaSha256,
          "Mega-CD US NTSC RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.ok(rustSummary.mcdEuPalDimensions);
        assert.equal(rustSummary.mcdEuPalDimensions, napiSummary.mcdEuPalDimensions);
        assert.equal(
          rustSummary.mcdEuPalRgbaSha256,
          napiSummary.mcdEuPalRgbaSha256,
          "Mega-CD EU PAL Bob RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.ok(rustSummary.mcdM3uDimensions);
        assert.equal(rustSummary.mcdM3uDimensions, napiSummary.mcdM3uDimensions);
        assert.equal(
          rustSummary.mcdM3uRgbaSha256,
          napiSummary.mcdM3uRgbaSha256,
          "Mega-CD jailed .m3u RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.c64PalBordersDimensions, "384x272");
        assert.equal(rustSummary.c64PalBordersDimensions, napiSummary.c64PalBordersDimensions);
        assert.equal(
          rustSummary.c64PalBordersRgbaSha256,
          napiSummary.c64PalBordersRgbaSha256,
          "C64 PAL 6581 384x272 borders RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.c64NtscCroppedDimensions, "320x200");
        assert.equal(rustSummary.c64NtscCroppedDimensions, napiSummary.c64NtscCroppedDimensions);
        assert.equal(
          rustSummary.c64NtscCroppedRgbaSha256,
          napiSummary.c64NtscCroppedRgbaSha256,
          "C64 NTSC 8580 320x200 cropped RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.ok(rustSummary.amigaA500PalDimensions);
        assert.equal(rustSummary.amigaA500PalDimensions, napiSummary.amigaA500PalDimensions);
        assert.equal(
          rustSummary.amigaA500PalRgbaSha256,
          napiSummary.amigaA500PalRgbaSha256,
          "Amiga A500 PAL RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.ok(rustSummary.amigaA1200NtscDimensions);
        assert.equal(rustSummary.amigaA1200NtscDimensions, napiSummary.amigaA1200NtscDimensions);
        assert.equal(
          rustSummary.amigaA1200NtscRgbaSha256,
          napiSummary.amigaA1200NtscRgbaSha256,
          "Amiga A1200 NTSC AGA RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.colecoNtscDimensions, "256x192");
        assert.equal(rustSummary.colecoNtscDimensions, napiSummary.colecoNtscDimensions);
        assert.equal(
          rustSummary.colecoNtscRgbaSha256,
          napiSummary.colecoNtscRgbaSha256,
          "ColecoVision NTSC 256x192 RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.colecoPalOverscanDimensions, "288x216");
        assert.equal(
          rustSummary.colecoPalOverscanDimensions,
          napiSummary.colecoPalOverscanDimensions,
        );
        assert.equal(
          rustSummary.colecoPalOverscanRgbaSha256,
          napiSummary.colecoPalOverscanRgbaSha256,
          "ColecoVision PAL SGM 288x216 overscan RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.ok(rustSummary.atari2600NtscDimensions);
        assert.equal(rustSummary.atari2600NtscDimensions, napiSummary.atari2600NtscDimensions);
        assert.equal(
          rustSummary.atari2600NtscRgbaSha256,
          napiSummary.atari2600NtscRgbaSha256,
          "Atari 2600 NTSC RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.ok(rustSummary.atari7800PalDimensions);
        assert.equal(rustSummary.atari7800PalDimensions, napiSummary.atari7800PalDimensions);
        assert.equal(
          rustSummary.atari7800PalRgbaSha256,
          napiSummary.atari7800PalRgbaSha256,
          "Atari 7800 PAL RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.lynxNormalDimensions, "160x102");
        assert.equal(rustSummary.lynxNormalDimensions, napiSummary.lynxNormalDimensions);
        assert.equal(
          rustSummary.lynxNormalRgbaSha256,
          napiSummary.lynxNormalRgbaSha256,
          "Atari Lynx Normal 160x102 RGBA must be bit-identical between napi-node and rust-cli",
        );
        assert.equal(rustSummary.lynxTateDimensions, "102x160");
        assert.equal(rustSummary.lynxTateDimensions, napiSummary.lynxTateDimensions);
        assert.equal(
          rustSummary.lynxTateRgbaSha256,
          napiSummary.lynxTateRgbaSha256,
          "Atari Lynx Left-90 TATE 102x160 RGBA must be bit-identical between napi-node and rust-cli",
        );
      } finally {
        await proc.stop();
        fixture.cleanup();
      }
    },
  );
});
