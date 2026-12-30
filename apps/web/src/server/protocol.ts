// SPDX-License-Identifier: MIT
// Canonical LocalServerProtocol v1 binary wire codec for apps/web.
// Bit-for-bit mirror of crates/host/server/src/protocol.rs with zero external dependencies.

import { INPUT_FRAME_BYTES } from "../abi/input-frame.js";
import type { RumbleState } from "../abi/types.js";

/** Canonical LocalServerProtocol wire version. */
export const SERVER_PROTOCOL_VERSION = 1;

/** Default loopback TCP port for the Local Native Server. */
export const DEFAULT_SERVER_PORT = 17890;

/** Fixed little-endian binary envelope header size on every WebSocket binary message. */
export const SERVER_ENVELOPE_HEADER_BYTES = 8;

/** Envelope flags bit 0: keyframe / IDR indicator for VideoPacket codecs H264AnnexB / Av1Obu. */
export const SERVER_FLAG_KEYFRAME = 0x01;

/** Channel IDs (u16 LE at envelope bytes 2..4). */
export const enum ServerChannel {
  Control = 0,
  Input = 1,
  Video = 2,
  Audio = 3,
  BlockIO = 4,
  Telemetry = 5,
}

/** Exact msg_type registry (u8 at envelope byte 0). */
export const enum ServerMsgType {
  // Channel 0: Control (UTF-8 JSON)
  Hello = 0x01,
  AuthOk = 0x02,
  Error = 0x03,
  ControlReq = 0x04,
  ControlResp = 0x05,
  // Channel 1: Input
  InputPacket = 0x10,
  // Channel 2: Video
  VideoPacket = 0x20,
  // Channel 3: Audio
  AudioPacket = 0x30,
  AudioWatermark = 0x31,
  // Channel 4: BlockIO
  BlockReadReq = 0x40,
  BlockReadResp = 0x41,
  // Channel 5: Telemetry
  FrameMeta = 0x50,
}

/** VideoPacket codec IDs (u8 at VideoPacket header byte 5). */
export const enum ServerVideoCodec {
  RawRgba = 0,
  RawDirtyTiles = 1,
  Lz4DirtyTiles = 2,
  H264AnnexB = 3,
  Av1Obu = 4,
}

/** AudioPacket sample format IDs (u8 at AudioPacket header byte 9). */
export const enum ServerAudioSampleFormat {
  F32Le = 0,
  I16Le = 1,
}

/** BlockReadResp status codes (u8 at BlockReadResp header byte 4). */
export const enum ServerBlockReadStatus {
  Ok = 0,
  Eof = 1,
  IoError = 2,
}

/** FrameMeta JIT mode codes (u8 at FrameMeta byte 24). */
export const enum ServerJitMode {
  Ir = 0,
  WasmJit = 1,
  Cranelift = 2,
}

/** FrameMeta GPU backend codes (u8 at FrameMeta byte 26). */
export const enum ServerGpuBackendCode {
  SwFallback = 0,
  Metal = 1,
  Vulkan = 2,
  Dx12 = 3,
}

/** FrameMeta flags bits (u8 at FrameMeta byte 27). */
export const SERVER_FRAME_META_FLAG_PERSISTENT_DIRTY = 1 << 0;
export const SERVER_FRAME_META_FLAG_REWIND_ACTIVE = 1 << 1;

/** Fixed binary payload / header byte sizes. */
export const SERVER_INPUT_PACKET_BYTES = 140; // 4B seq + 8B client_ts_us + 128B InputFrame
export const SERVER_VIDEO_HEADER_BYTES = 20;
export const SERVER_DIRTY_TILE_HEADER_BYTES = 8; // u16 x, u16 y, u16 w, u16 h
export const SERVER_AUDIO_HEADER_BYTES = 12;
export const SERVER_AUDIO_WATERMARK_BYTES = 8;
export const SERVER_BLOCK_READ_REQ_BYTES = 20;
export const SERVER_BLOCK_READ_RESP_HEADER_BYTES = 9;
export const SERVER_FRAME_META_BYTES = 48;

export type ServerHostKind = "rust-cli" | "napi-node";

export type ServerGpuBackendName =
  | "wgpu-metal"
  | "wgpu-vulkan"
  | "wgpu-dx12"
  | "software-fallback";

export type ServerJitBackendName = "cranelift" | "ir-interpreter";

export type ServerControlOp =
  | "list_library"
  | "load_system"
  | "reset"
  | "set_config"
  | "save_state"
  | "load_state"
  | "sync_cheats"
  | "rewind_op"
  | "debug_rpc"
  | "mount_firmware"
  | "set_video_mode"
  | "mount_drag_media"
  | "eject_media"
  | "ping";

export interface ServerEnvelopeHeader {
  readonly msgType: ServerMsgType;
  readonly flags: number;
  readonly channel: ServerChannel;
  readonly payloadLen: number;
}

export interface ServerHelloPayload {
  readonly protocolVersion: number;
  readonly token: string;
  readonly clientName: string;
  readonly supportsWebCodecsH264: boolean;
  readonly supportsWebCodecsAv1: boolean;
}

export interface ServerAuthOkPayload {
  readonly protocolVersion: number;
  readonly sessionToken: string;
  readonly hostKind: ServerHostKind;
  readonly gpuBackend: ServerGpuBackendName;
  readonly jitBackend: ServerJitBackendName;
  readonly availableSystems: readonly string[];
  readonly rewindCapMb: number;
  readonly hasLocalLibrary: boolean;
}

export interface ServerErrorPayload {
  readonly code: string;
  readonly message: string;
}

export interface ServerControlReqPayload {
  readonly reqId: number;
  readonly op: ServerControlOp;
  readonly params?: Record<string, unknown>;
}

export interface ServerControlRespPayload {
  readonly reqId: number;
  readonly ok: boolean;
  readonly result?: unknown;
  readonly error?: string | { readonly code?: string; readonly message: string } | null;
}

export interface ServerInputPacket {
  readonly inputSeq: number;
  readonly clientTsUs: bigint;
  readonly inputFrame: Uint8Array; // Exact 128 bytes
}

export interface ServerVideoPacket {
  readonly frameSeq: number;
  readonly displayId: number;
  readonly codec: ServerVideoCodec;
  readonly width: number;
  readonly height: number;
  readonly tileSize: number;
  readonly tileCount: number;
  readonly uncompressedLen: number;
  readonly keyframe: boolean;
  readonly payload: Uint8Array;
}

export interface ServerAudioPacket {
  readonly frameSeq: number;
  readonly sampleRate: number;
  readonly channels: number;
  readonly sampleFormat: ServerAudioSampleFormat;
  readonly sampleFrames: number;
  readonly pcmBytes: Uint8Array;
}

export interface ServerAudioWatermark {
  readonly bufferedFrames: number;
  readonly capacityFrames: number;
}

export interface ServerBlockReadReq {
  readonly reqId: number;
  readonly slotId: number;
  readonly offset: bigint;
  readonly length: number;
}

export interface ServerBlockReadResp {
  readonly reqId: number;
  readonly status: ServerBlockReadStatus;
  readonly data: Uint8Array;
}

export interface ServerFrameMeta {
  readonly frameSeq: number;
  readonly rumble: RumbleState;
  readonly coreMs: number;
  readonly gpuMs: number;
  readonly encodeMs: number;
  readonly jitMode: ServerJitMode;
  readonly videoTier: ServerVideoCodec;
  readonly gpuBackend: ServerGpuBackendCode;
  readonly flags: number;
  readonly persistentDirty: boolean;
  readonly rewindActive: boolean;
  readonly rewindUsedKiB: number;
  readonly rewindCapKiB: number;
  readonly rewindFrames: number;
  readonly cyclesExecuted: bigint;
}

export type DecodedServerMessage =
  | { readonly type: ServerMsgType.Hello; readonly flags: number; readonly payload: ServerHelloPayload }
  | { readonly type: ServerMsgType.AuthOk; readonly flags: number; readonly payload: ServerAuthOkPayload }
  | { readonly type: ServerMsgType.Error; readonly flags: number; readonly payload: ServerErrorPayload }
  | { readonly type: ServerMsgType.ControlReq; readonly flags: number; readonly payload: ServerControlReqPayload }
  | { readonly type: ServerMsgType.ControlResp; readonly flags: number; readonly payload: ServerControlRespPayload }
  | { readonly type: ServerMsgType.InputPacket; readonly flags: number; readonly payload: ServerInputPacket }
  | { readonly type: ServerMsgType.VideoPacket; readonly flags: number; readonly payload: ServerVideoPacket }
  | { readonly type: ServerMsgType.AudioPacket; readonly flags: number; readonly payload: ServerAudioPacket }
  | { readonly type: ServerMsgType.AudioWatermark; readonly flags: number; readonly payload: ServerAudioWatermark }
  | { readonly type: ServerMsgType.BlockReadReq; readonly flags: number; readonly payload: ServerBlockReadReq }
  | { readonly type: ServerMsgType.BlockReadResp; readonly flags: number; readonly payload: ServerBlockReadResp }
  | { readonly type: ServerMsgType.FrameMeta; readonly flags: number; readonly payload: ServerFrameMeta };

export class ServerProtocolError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ServerProtocolError";
  }
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8", { fatal: true });

/** Maps each ServerMsgType to its canonical channel ID. */
export function channelForMsgType(msgType: ServerMsgType): ServerChannel {
  switch (msgType) {
    case ServerMsgType.Hello:
    case ServerMsgType.AuthOk:
    case ServerMsgType.Error:
    case ServerMsgType.ControlReq:
    case ServerMsgType.ControlResp:
      return ServerChannel.Control;
    case ServerMsgType.InputPacket:
      return ServerChannel.Input;
    case ServerMsgType.VideoPacket:
      return ServerChannel.Video;
    case ServerMsgType.AudioPacket:
    case ServerMsgType.AudioWatermark:
      return ServerChannel.Audio;
    case ServerMsgType.BlockReadReq:
    case ServerMsgType.BlockReadResp:
      return ServerChannel.BlockIO;
    case ServerMsgType.FrameMeta:
      return ServerChannel.Telemetry;
    default:
      throw new ServerProtocolError(
        `Unknown LocalServerProtocol msg_type: 0x${(msgType as number).toString(16)}`,
      );
  }
}

/** Writes the 8-byte little-endian envelope header at `offset` in `out`. */
export function writeEnvelopeHeader(
  out: Uint8Array,
  msgType: ServerMsgType,
  flags: number,
  channel: ServerChannel,
  payloadLen: number,
  offset = 0,
): void {
  if (out.byteLength - offset < SERVER_ENVELOPE_HEADER_BYTES) {
    throw new ServerProtocolError(
      `Envelope buffer too small: need ${SERVER_ENVELOPE_HEADER_BYTES} bytes`,
    );
  }
  if (!Number.isInteger(payloadLen) || payloadLen < 0 || payloadLen > 0xffffffff) {
    throw new ServerProtocolError(`Invalid payload_len: ${payloadLen}`);
  }
  const dv = new DataView(out.buffer, out.byteOffset + offset, SERVER_ENVELOPE_HEADER_BYTES);
  dv.setUint8(0, msgType & 0xff);
  dv.setUint8(1, flags & 0xff);
  dv.setUint16(2, channel & 0xffff, true);
  dv.setUint32(4, payloadLen >>> 0, true);
}

/** Decodes and bounds-checks the 8-byte envelope header and returns the payload slice. */
export function decodeEnvelope(bytes: Uint8Array): {
  readonly header: ServerEnvelopeHeader;
  readonly payload: Uint8Array;
} {
  if (bytes.byteLength < SERVER_ENVELOPE_HEADER_BYTES) {
    throw new ServerProtocolError(
      `Truncated server envelope: got ${bytes.byteLength} bytes, need at least ${SERVER_ENVELOPE_HEADER_BYTES}`,
    );
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, SERVER_ENVELOPE_HEADER_BYTES);
  const msgType = dv.getUint8(0) as ServerMsgType;
  const flags = dv.getUint8(1);
  const channel = dv.getUint16(2, true) as ServerChannel;
  const payloadLen = dv.getUint32(4, true);

  const expectedTotal = SERVER_ENVELOPE_HEADER_BYTES + payloadLen;
  if (bytes.byteLength !== expectedTotal) {
    throw new ServerProtocolError(
      `Server envelope length mismatch: header payload_len=${payloadLen} (total ${expectedTotal}), got ${bytes.byteLength} bytes`,
    );
  }
  const expectedChannel = channelForMsgType(msgType);
  if (channel !== expectedChannel) {
    throw new ServerProtocolError(
      `Server channel mismatch for msg_type 0x${msgType.toString(16)}: expected channel ${expectedChannel}, got ${channel}`,
    );
  }
  return {
    header: { msgType, flags, channel, payloadLen },
    payload: bytes.subarray(SERVER_ENVELOPE_HEADER_BYTES, expectedTotal),
  };
}

function encodeJsonMessage(msgType: ServerMsgType, value: unknown, flags = 0): Uint8Array {
  const jsonBytes = textEncoder.encode(JSON.stringify(value));
  const out = new Uint8Array(SERVER_ENVELOPE_HEADER_BYTES + jsonBytes.byteLength);
  writeEnvelopeHeader(out, msgType, flags, ServerChannel.Control, jsonBytes.byteLength, 0);
  out.set(jsonBytes, SERVER_ENVELOPE_HEADER_BYTES);
  return out;
}

function decodeJsonPayload<T>(payload: Uint8Array, label: string): T {
  let text: string;
  try {
    text = textDecoder.decode(payload);
  } catch {
    throw new ServerProtocolError(`Invalid UTF-8 in ${label} JSON payload`);
  }
  try {
    const parsed: unknown = JSON.parse(text);
    if (!parsed || typeof parsed !== "object") {
      throw new ServerProtocolError(`${label} payload must be a JSON object`);
    }
    return parsed as T;
  } catch (err) {
    if (err instanceof ServerProtocolError) throw err;
    throw new ServerProtocolError(
      `Malformed JSON in ${label}: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
}

function assertU32(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > 0xffffffff) {
    throw new ServerProtocolError(`${name} must be a valid u32 (got ${value})`);
  }
  return value >>> 0;
}

function assertU16(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > 0xffff) {
    throw new ServerProtocolError(`${name} must be a valid u16 (got ${value})`);
  }
  return value & 0xffff;
}

function assertU8(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > 0xff) {
    throw new ServerProtocolError(`${name} must be a valid u8 (got ${value})`);
  }
  return value & 0xff;
}

function assertU64(value: bigint, name: string): bigint {
  if (typeof value !== "bigint" || value < 0n || value > 0xffffffffffffffffn) {
    throw new ServerProtocolError(`${name} must be a valid u64 bigint (got ${String(value)})`);
  }
  return value;
}

// ---------------------------------------------------------------------------
// Channel 0: Control JSON Encoders / Decoders
// ---------------------------------------------------------------------------

export function encodeHello(payload: ServerHelloPayload): Uint8Array {
  return encodeJsonMessage(ServerMsgType.Hello, {
    protocolVersion: payload.protocolVersion,
    token: payload.token,
    clientName: payload.clientName,
    supportsWebCodecsH264: Boolean(payload.supportsWebCodecsH264),
    supportsWebCodecsAv1: Boolean(payload.supportsWebCodecsAv1),
  });
}

export function encodeAuthOk(payload: ServerAuthOkPayload): Uint8Array {
  return encodeJsonMessage(ServerMsgType.AuthOk, {
    protocolVersion: payload.protocolVersion,
    sessionToken: payload.sessionToken,
    hostKind: payload.hostKind,
    gpuBackend: payload.gpuBackend,
    jitBackend: payload.jitBackend,
    availableSystems: [...payload.availableSystems],
    rewindCapMb: payload.rewindCapMb,
    hasLocalLibrary: Boolean(payload.hasLocalLibrary),
  });
}

export function encodeError(payload: ServerErrorPayload): Uint8Array {
  return encodeJsonMessage(ServerMsgType.Error, {
    code: payload.code,
    message: payload.message,
  });
}

export function encodeControlReq(payload: ServerControlReqPayload): Uint8Array {
  return encodeJsonMessage(ServerMsgType.ControlReq, {
    reqId: payload.reqId,
    op: payload.op,
    params: payload.params ?? {},
  });
}

export function encodeControlResp(payload: ServerControlRespPayload): Uint8Array {
  return encodeJsonMessage(ServerMsgType.ControlResp, {
    reqId: payload.reqId,
    ok: Boolean(payload.ok),
    ...(payload.result !== undefined ? { result: payload.result } : {}),
    ...(payload.error !== undefined ? { error: payload.error } : {}),
  });
}

// ---------------------------------------------------------------------------
// Channel 1: InputPacket (exact 140B payload)
// ---------------------------------------------------------------------------

export function encodeInputPacket(packet: ServerInputPacket): Uint8Array {
  if (packet.inputFrame.byteLength !== INPUT_FRAME_BYTES) {
    throw new ServerProtocolError(
      `InputPacket.inputFrame must be exactly ${INPUT_FRAME_BYTES} bytes (got ${packet.inputFrame.byteLength})`,
    );
  }
  const inputSeq = assertU32(packet.inputSeq, "inputSeq");
  const clientTsUs = assertU64(packet.clientTsUs, "clientTsUs");

  const out = new Uint8Array(SERVER_ENVELOPE_HEADER_BYTES + SERVER_INPUT_PACKET_BYTES);
  writeEnvelopeHeader(
    out,
    ServerMsgType.InputPacket,
    0,
    ServerChannel.Input,
    SERVER_INPUT_PACKET_BYTES,
    0,
  );
  const dv = new DataView(
    out.buffer,
    out.byteOffset + SERVER_ENVELOPE_HEADER_BYTES,
    SERVER_INPUT_PACKET_BYTES,
  );
  dv.setUint32(0, inputSeq, true);
  dv.setBigUint64(4, clientTsUs, true);
  out.set(packet.inputFrame, SERVER_ENVELOPE_HEADER_BYTES + 12);
  return out;
}

export function decodeInputPacketPayload(payload: Uint8Array): ServerInputPacket {
  if (payload.byteLength !== SERVER_INPUT_PACKET_BYTES) {
    throw new ServerProtocolError(
      `InputPacket payload must be exactly ${SERVER_INPUT_PACKET_BYTES} bytes (got ${payload.byteLength})`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, SERVER_INPUT_PACKET_BYTES);
  const inputSeq = dv.getUint32(0, true);
  const clientTsUs = dv.getBigUint64(4, true);
  const inputFrame = payload.slice(12, 12 + INPUT_FRAME_BYTES);
  return { inputSeq, clientTsUs, inputFrame };
}

// ---------------------------------------------------------------------------
// Channel 2: VideoPacket (20B header + payload)
// ---------------------------------------------------------------------------

export function encodeVideoPacket(packet: ServerVideoPacket): Uint8Array {
  const frameSeq = assertU32(packet.frameSeq, "frameSeq");
  const displayId = assertU8(packet.displayId, "displayId");
  const codec = assertU8(packet.codec, "codec");
  if (codec > ServerVideoCodec.Av1Obu) {
    throw new ServerProtocolError(`Invalid VideoPacket codec: ${codec}`);
  }
  const width = assertU16(packet.width, "width");
  const height = assertU16(packet.height, "height");
  const tileSize = assertU16(packet.tileSize, "tileSize");
  const tileCount = assertU32(packet.tileCount, "tileCount");
  const uncompressedLen = assertU32(packet.uncompressedLen, "uncompressedLen");

  const payloadLen = SERVER_VIDEO_HEADER_BYTES + packet.payload.byteLength;
  const out = new Uint8Array(SERVER_ENVELOPE_HEADER_BYTES + payloadLen);
  const flags = packet.keyframe ? SERVER_FLAG_KEYFRAME : 0;
  writeEnvelopeHeader(out, ServerMsgType.VideoPacket, flags, ServerChannel.Video, payloadLen, 0);

  const dv = new DataView(
    out.buffer,
    out.byteOffset + SERVER_ENVELOPE_HEADER_BYTES,
    SERVER_VIDEO_HEADER_BYTES,
  );
  dv.setUint32(0, frameSeq, true);
  dv.setUint8(4, displayId);
  dv.setUint8(5, codec);
  dv.setUint16(6, width, true);
  dv.setUint16(8, height, true);
  dv.setUint16(10, tileSize, true);
  dv.setUint32(12, tileCount, true);
  dv.setUint32(16, uncompressedLen, true);
  out.set(packet.payload, SERVER_ENVELOPE_HEADER_BYTES + SERVER_VIDEO_HEADER_BYTES);
  return out;
}

export function decodeVideoPacketPayload(
  payload: Uint8Array,
  envelopeFlags: number,
): ServerVideoPacket {
  if (payload.byteLength < SERVER_VIDEO_HEADER_BYTES) {
    throw new ServerProtocolError(
      `VideoPacket payload too small: got ${payload.byteLength} bytes, need at least ${SERVER_VIDEO_HEADER_BYTES}`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, SERVER_VIDEO_HEADER_BYTES);
  const frameSeq = dv.getUint32(0, true);
  const displayId = dv.getUint8(4);
  const codecRaw = dv.getUint8(5);
  if (codecRaw > ServerVideoCodec.Av1Obu) {
    throw new ServerProtocolError(`Unknown VideoPacket codec: ${codecRaw}`);
  }
  const width = dv.getUint16(6, true);
  const height = dv.getUint16(8, true);
  const tileSize = dv.getUint16(10, true);
  const tileCount = dv.getUint32(12, true);
  const uncompressedLen = dv.getUint32(16, true);

  return {
    frameSeq,
    displayId,
    codec: codecRaw as ServerVideoCodec,
    width,
    height,
    tileSize,
    tileCount,
    uncompressedLen,
    keyframe: (envelopeFlags & SERVER_FLAG_KEYFRAME) !== 0,
    payload: payload.subarray(SERVER_VIDEO_HEADER_BYTES),
  };
}

// ---------------------------------------------------------------------------
// Channel 3: AudioPacket (12B header + PCM) & AudioWatermark (8B)
// ---------------------------------------------------------------------------

export function audioSampleByteWidth(format: ServerAudioSampleFormat): number {
  switch (format) {
    case ServerAudioSampleFormat.F32Le:
      return 4;
    case ServerAudioSampleFormat.I16Le:
      return 2;
    default:
      throw new ServerProtocolError(`Unknown AudioPacket sample_format: ${format as number}`);
  }
}

export function encodeAudioPacket(packet: ServerAudioPacket): Uint8Array {
  const frameSeq = assertU32(packet.frameSeq, "frameSeq");
  const sampleRate = assertU32(packet.sampleRate, "sampleRate");
  const channels = assertU8(packet.channels, "channels");
  if (channels === 0) {
    throw new ServerProtocolError("AudioPacket channels must be >= 1");
  }
  const sampleFormat = assertU8(packet.sampleFormat, "sampleFormat") as ServerAudioSampleFormat;
  const sampleWidth = audioSampleByteWidth(sampleFormat);
  const sampleFrames = assertU16(packet.sampleFrames, "sampleFrames");

  const expectedPcmBytes = sampleFrames * channels * sampleWidth;
  if (packet.pcmBytes.byteLength !== expectedPcmBytes) {
    throw new ServerProtocolError(
      `AudioPacket PCM length mismatch: expected ${expectedPcmBytes} bytes (${sampleFrames} frames x ${channels} ch x ${sampleWidth} B), got ${packet.pcmBytes.byteLength}`,
    );
  }

  const payloadLen = SERVER_AUDIO_HEADER_BYTES + expectedPcmBytes;
  const out = new Uint8Array(SERVER_ENVELOPE_HEADER_BYTES + payloadLen);
  writeEnvelopeHeader(out, ServerMsgType.AudioPacket, 0, ServerChannel.Audio, payloadLen, 0);

  const dv = new DataView(
    out.buffer,
    out.byteOffset + SERVER_ENVELOPE_HEADER_BYTES,
    SERVER_AUDIO_HEADER_BYTES,
  );
  dv.setUint32(0, frameSeq, true);
  dv.setUint32(4, sampleRate, true);
  dv.setUint8(8, channels);
  dv.setUint8(9, sampleFormat);
  dv.setUint16(10, sampleFrames, true);
  out.set(packet.pcmBytes, SERVER_ENVELOPE_HEADER_BYTES + SERVER_AUDIO_HEADER_BYTES);
  return out;
}

export function decodeAudioPacketPayload(payload: Uint8Array): ServerAudioPacket {
  if (payload.byteLength < SERVER_AUDIO_HEADER_BYTES) {
    throw new ServerProtocolError(
      `AudioPacket payload too small: got ${payload.byteLength} bytes, need at least ${SERVER_AUDIO_HEADER_BYTES}`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, SERVER_AUDIO_HEADER_BYTES);
  const frameSeq = dv.getUint32(0, true);
  const sampleRate = dv.getUint32(4, true);
  const channels = dv.getUint8(8);
  const sampleFormat = dv.getUint8(9) as ServerAudioSampleFormat;
  const sampleFrames = dv.getUint16(10, true);

  if (channels === 0) {
    throw new ServerProtocolError("AudioPacket channels cannot be 0");
  }
  const sampleWidth = audioSampleByteWidth(sampleFormat);
  const expectedPcmBytes = sampleFrames * channels * sampleWidth;
  const pcmBytes = payload.subarray(SERVER_AUDIO_HEADER_BYTES);
  if (pcmBytes.byteLength !== expectedPcmBytes) {
    throw new ServerProtocolError(
      `AudioPacket PCM byte length mismatch: expected ${expectedPcmBytes}, got ${pcmBytes.byteLength}`,
    );
  }

  return {
    frameSeq,
    sampleRate,
    channels,
    sampleFormat,
    sampleFrames,
    pcmBytes,
  };
}

/**
 * Decodes an AudioPacket (`f32 LE` or `i16 LE`, mono or stereo) into interleaved stereo `Float32Array`
 * suitable for direct playback in AudioWorklet. Safe on arbitrary byte alignment.
 */
export function decodeAudioPacketToStereoFloat32(packet: ServerAudioPacket): Float32Array {
  const frames = packet.sampleFrames;
  const out = new Float32Array(frames * 2);
  if (frames === 0) return out;

  const dv = new DataView(
    packet.pcmBytes.buffer,
    packet.pcmBytes.byteOffset,
    packet.pcmBytes.byteLength,
  );
  const ch = packet.channels;

  if (packet.sampleFormat === ServerAudioSampleFormat.F32Le) {
    if (ch === 2) {
      for (let i = 0; i < frames * 2; i++) {
        out[i] = dv.getFloat32(i * 4, true);
      }
    } else if (ch === 1) {
      for (let f = 0; f < frames; f++) {
        const s = dv.getFloat32(f * 4, true);
        out[f * 2] = s;
        out[f * 2 + 1] = s;
      }
    } else {
      for (let f = 0; f < frames; f++) {
        const base = f * ch * 4;
        out[f * 2] = dv.getFloat32(base, true);
        out[f * 2 + 1] = dv.getFloat32(base + 4, true);
      }
    }
  } else {
    const inv = 1 / 32768;
    if (ch === 2) {
      for (let i = 0; i < frames * 2; i++) {
        out[i] = dv.getInt16(i * 2, true) * inv;
      }
    } else if (ch === 1) {
      for (let f = 0; f < frames; f++) {
        const s = dv.getInt16(f * 2, true) * inv;
        out[f * 2] = s;
        out[f * 2 + 1] = s;
      }
    } else {
      for (let f = 0; f < frames; f++) {
        const base = f * ch * 2;
        out[f * 2] = dv.getInt16(base, true) * inv;
        out[f * 2 + 1] = dv.getInt16(base + 2, true) * inv;
      }
    }
  }
  return out;
}

export function encodeAudioWatermark(watermark: ServerAudioWatermark): Uint8Array {
  const bufferedFrames = assertU32(watermark.bufferedFrames, "bufferedFrames");
  const capacityFrames = assertU32(watermark.capacityFrames, "capacityFrames");

  const out = new Uint8Array(SERVER_ENVELOPE_HEADER_BYTES + SERVER_AUDIO_WATERMARK_BYTES);
  writeEnvelopeHeader(
    out,
    ServerMsgType.AudioWatermark,
    0,
    ServerChannel.Audio,
    SERVER_AUDIO_WATERMARK_BYTES,
    0,
  );
  const dv = new DataView(
    out.buffer,
    out.byteOffset + SERVER_ENVELOPE_HEADER_BYTES,
    SERVER_AUDIO_WATERMARK_BYTES,
  );
  dv.setUint32(0, bufferedFrames, true);
  dv.setUint32(4, capacityFrames, true);
  return out;
}

export function decodeAudioWatermarkPayload(payload: Uint8Array): ServerAudioWatermark {
  if (payload.byteLength !== SERVER_AUDIO_WATERMARK_BYTES) {
    throw new ServerProtocolError(
      `AudioWatermark payload must be exactly ${SERVER_AUDIO_WATERMARK_BYTES} bytes (got ${payload.byteLength})`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, SERVER_AUDIO_WATERMARK_BYTES);
  return {
    bufferedFrames: dv.getUint32(0, true),
    capacityFrames: dv.getUint32(4, true),
  };
}

// ---------------------------------------------------------------------------
// Channel 4: BlockReadReq (20B) & BlockReadResp (9B + data)
// ---------------------------------------------------------------------------

export function encodeBlockReadReq(req: ServerBlockReadReq): Uint8Array {
  const reqId = assertU32(req.reqId, "reqId");
  const slotId = assertU8(req.slotId, "slotId");
  const offset = assertU64(req.offset, "offset");
  const length = assertU32(req.length, "length");

  const out = new Uint8Array(SERVER_ENVELOPE_HEADER_BYTES + SERVER_BLOCK_READ_REQ_BYTES);
  writeEnvelopeHeader(
    out,
    ServerMsgType.BlockReadReq,
    0,
    ServerChannel.BlockIO,
    SERVER_BLOCK_READ_REQ_BYTES,
    0,
  );
  const dv = new DataView(
    out.buffer,
    out.byteOffset + SERVER_ENVELOPE_HEADER_BYTES,
    SERVER_BLOCK_READ_REQ_BYTES,
  );
  dv.setUint32(0, reqId, true);
  dv.setUint8(4, slotId);
  dv.setUint8(5, 0);
  dv.setUint8(6, 0);
  dv.setUint8(7, 0);
  dv.setBigUint64(8, offset, true);
  dv.setUint32(16, length, true);
  return out;
}

export function decodeBlockReadReqPayload(payload: Uint8Array): ServerBlockReadReq {
  if (payload.byteLength !== SERVER_BLOCK_READ_REQ_BYTES) {
    throw new ServerProtocolError(
      `BlockReadReq payload must be exactly ${SERVER_BLOCK_READ_REQ_BYTES} bytes (got ${payload.byteLength})`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, SERVER_BLOCK_READ_REQ_BYTES);
  return {
    reqId: dv.getUint32(0, true),
    slotId: dv.getUint8(4),
    offset: dv.getBigUint64(8, true),
    length: dv.getUint32(16, true),
  };
}

export function encodeBlockReadResp(resp: ServerBlockReadResp): Uint8Array {
  const reqId = assertU32(resp.reqId, "reqId");
  const status = assertU8(resp.status, "status");
  if (status > ServerBlockReadStatus.IoError) {
    throw new ServerProtocolError(`Invalid BlockReadResp status: ${status}`);
  }
  const dataLen = assertU32(resp.data.byteLength, "dataLen");
  const payloadLen = SERVER_BLOCK_READ_RESP_HEADER_BYTES + dataLen;
  const out = new Uint8Array(SERVER_ENVELOPE_HEADER_BYTES + payloadLen);
  writeEnvelopeHeader(out, ServerMsgType.BlockReadResp, 0, ServerChannel.BlockIO, payloadLen, 0);

  const dv = new DataView(
    out.buffer,
    out.byteOffset + SERVER_ENVELOPE_HEADER_BYTES,
    SERVER_BLOCK_READ_RESP_HEADER_BYTES,
  );
  dv.setUint32(0, reqId, true);
  dv.setUint8(4, status);
  dv.setUint32(5, dataLen, true);
  out.set(resp.data, SERVER_ENVELOPE_HEADER_BYTES + SERVER_BLOCK_READ_RESP_HEADER_BYTES);
  return out;
}

export function decodeBlockReadRespPayload(payload: Uint8Array): ServerBlockReadResp {
  if (payload.byteLength < SERVER_BLOCK_READ_RESP_HEADER_BYTES) {
    throw new ServerProtocolError(
      `BlockReadResp payload too small: got ${payload.byteLength} bytes, need at least ${SERVER_BLOCK_READ_RESP_HEADER_BYTES}`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, SERVER_BLOCK_READ_RESP_HEADER_BYTES);
  const reqId = dv.getUint32(0, true);
  const statusRaw = dv.getUint8(4);
  if (statusRaw > ServerBlockReadStatus.IoError) {
    throw new ServerProtocolError(`Invalid BlockReadResp status: ${statusRaw}`);
  }
  const dataLen = dv.getUint32(5, true);
  const data = payload.subarray(SERVER_BLOCK_READ_RESP_HEADER_BYTES);
  if (data.byteLength !== dataLen) {
    throw new ServerProtocolError(
      `BlockReadResp data_len mismatch: header=${dataLen}, actual=${data.byteLength}`,
    );
  }
  return {
    reqId,
    status: statusRaw as ServerBlockReadStatus,
    data,
  };
}

// ---------------------------------------------------------------------------
// Channel 5: FrameMeta (exact 48B)
// ---------------------------------------------------------------------------

export function encodeFrameMeta(meta: ServerFrameMeta): Uint8Array {
  const frameSeq = assertU32(meta.frameSeq, "frameSeq");
  const jitMode = assertU8(meta.jitMode, "jitMode");
  if (jitMode > ServerJitMode.Cranelift) {
    throw new ServerProtocolError(`Invalid FrameMeta jit_mode: ${jitMode}`);
  }
  const videoTier = assertU8(meta.videoTier, "videoTier");
  if (videoTier > ServerVideoCodec.Av1Obu) {
    throw new ServerProtocolError(`Invalid FrameMeta video_tier: ${videoTier}`);
  }
  const gpuBackend = assertU8(meta.gpuBackend, "gpuBackend");
  if (gpuBackend > ServerGpuBackendCode.Dx12) {
    throw new ServerProtocolError(`Invalid FrameMeta gpu_backend: ${gpuBackend}`);
  }
  const flags =
    assertU8(meta.flags, "flags") |
    (meta.persistentDirty ? SERVER_FRAME_META_FLAG_PERSISTENT_DIRTY : 0) |
    (meta.rewindActive ? SERVER_FRAME_META_FLAG_REWIND_ACTIVE : 0);
  const rewindUsedKiB = assertU32(meta.rewindUsedKiB, "rewindUsedKiB");
  const rewindCapKiB = assertU32(meta.rewindCapKiB, "rewindCapKiB");
  const rewindFrames = assertU32(meta.rewindFrames, "rewindFrames");
  const cyclesExecuted = assertU64(meta.cyclesExecuted, "cyclesExecuted");

  const out = new Uint8Array(SERVER_ENVELOPE_HEADER_BYTES + SERVER_FRAME_META_BYTES);
  writeEnvelopeHeader(
    out,
    ServerMsgType.FrameMeta,
    0,
    ServerChannel.Telemetry,
    SERVER_FRAME_META_BYTES,
    0,
  );
  const dv = new DataView(
    out.buffer,
    out.byteOffset + SERVER_ENVELOPE_HEADER_BYTES,
    SERVER_FRAME_META_BYTES,
  );
  dv.setUint32(0, frameSeq, true);
  for (let p = 0; p < 4; p++) {
    const pair = meta.rumble[p];
    const lo = Math.max(0, Math.min(255, Math.round(pair?.[0] ?? 0)));
    const hi = Math.max(0, Math.min(255, Math.round(pair?.[1] ?? 0)));
    dv.setUint8(4 + p * 2, lo);
    dv.setUint8(4 + p * 2 + 1, hi);
  }
  dv.setFloat32(12, meta.coreMs, true);
  dv.setFloat32(16, meta.gpuMs, true);
  dv.setFloat32(20, meta.encodeMs, true);
  dv.setUint8(24, jitMode);
  dv.setUint8(25, videoTier);
  dv.setUint8(26, gpuBackend);
  dv.setUint8(27, flags & 0xff);
  dv.setUint32(28, rewindUsedKiB, true);
  dv.setUint32(32, rewindCapKiB, true);
  dv.setUint32(36, rewindFrames, true);
  dv.setBigUint64(40, cyclesExecuted, true);
  return out;
}

export function decodeFrameMetaPayload(payload: Uint8Array): ServerFrameMeta {
  if (payload.byteLength !== SERVER_FRAME_META_BYTES) {
    throw new ServerProtocolError(
      `FrameMeta payload must be exactly ${SERVER_FRAME_META_BYTES} bytes (got ${payload.byteLength})`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, SERVER_FRAME_META_BYTES);
  const frameSeq = dv.getUint32(0, true);
  const rumble: RumbleState = [
    [dv.getUint8(4), dv.getUint8(5)],
    [dv.getUint8(6), dv.getUint8(7)],
    [dv.getUint8(8), dv.getUint8(9)],
    [dv.getUint8(10), dv.getUint8(11)],
  ];
  const coreMs = dv.getFloat32(12, true);
  const gpuMs = dv.getFloat32(16, true);
  const encodeMs = dv.getFloat32(20, true);
  const jitModeRaw = dv.getUint8(24);
  if (jitModeRaw > ServerJitMode.Cranelift) {
    throw new ServerProtocolError(`Invalid FrameMeta jit_mode: ${jitModeRaw}`);
  }
  const videoTierRaw = dv.getUint8(25);
  if (videoTierRaw > ServerVideoCodec.Av1Obu) {
    throw new ServerProtocolError(`Invalid FrameMeta video_tier: ${videoTierRaw}`);
  }
  const gpuBackendRaw = dv.getUint8(26);
  if (gpuBackendRaw > ServerGpuBackendCode.Dx12) {
    throw new ServerProtocolError(`Invalid FrameMeta gpu_backend: ${gpuBackendRaw}`);
  }
  const flags = dv.getUint8(27);
  const rewindUsedKiB = dv.getUint32(28, true);
  const rewindCapKiB = dv.getUint32(32, true);
  const rewindFrames = dv.getUint32(36, true);
  const cyclesExecuted = dv.getBigUint64(40, true);

  return {
    frameSeq,
    rumble,
    coreMs,
    gpuMs,
    encodeMs,
    jitMode: jitModeRaw as ServerJitMode,
    videoTier: videoTierRaw as ServerVideoCodec,
    gpuBackend: gpuBackendRaw as ServerGpuBackendCode,
    flags,
    persistentDirty: (flags & SERVER_FRAME_META_FLAG_PERSISTENT_DIRTY) !== 0,
    rewindActive: (flags & SERVER_FRAME_META_FLAG_REWIND_ACTIVE) !== 0,
    rewindUsedKiB,
    rewindCapKiB,
    rewindFrames,
    cyclesExecuted,
  };
}

// ---------------------------------------------------------------------------
// Unified Top-Level Message Decoder
// ---------------------------------------------------------------------------

/** Decodes any LocalServerProtocol v1 binary WebSocket frame with strict bounds validation. */
export function decodeServerMessage(input: Uint8Array | ArrayBuffer): DecodedServerMessage {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const { header, payload } = decodeEnvelope(bytes);

  switch (header.msgType) {
    case ServerMsgType.Hello: {
      const parsed = decodeJsonPayload<ServerHelloPayload>(payload, "Hello");
      if (typeof parsed.protocolVersion !== "number" || typeof parsed.token !== "string") {
        throw new ServerProtocolError("Hello missing required protocolVersion or token");
      }
      return { type: ServerMsgType.Hello, flags: header.flags, payload: parsed };
    }
    case ServerMsgType.AuthOk: {
      const parsed = decodeJsonPayload<ServerAuthOkPayload>(payload, "AuthOk");
      if (typeof parsed.protocolVersion !== "number" || typeof parsed.sessionToken !== "string") {
        throw new ServerProtocolError("AuthOk missing required protocolVersion or sessionToken");
      }
      return { type: ServerMsgType.AuthOk, flags: header.flags, payload: parsed };
    }
    case ServerMsgType.Error: {
      const parsed = decodeJsonPayload<ServerErrorPayload>(payload, "Error");
      if (typeof parsed.code !== "string" || typeof parsed.message !== "string") {
        throw new ServerProtocolError("Error missing required code or message");
      }
      return { type: ServerMsgType.Error, flags: header.flags, payload: parsed };
    }
    case ServerMsgType.ControlReq: {
      const parsed = decodeJsonPayload<ServerControlReqPayload>(payload, "ControlReq");
      if (typeof parsed.reqId !== "number" || typeof parsed.op !== "string") {
        throw new ServerProtocolError("ControlReq missing required reqId or op");
      }
      return { type: ServerMsgType.ControlReq, flags: header.flags, payload: parsed };
    }
    case ServerMsgType.ControlResp: {
      const parsed = decodeJsonPayload<ServerControlRespPayload>(payload, "ControlResp");
      if (typeof parsed.reqId !== "number" || typeof parsed.ok !== "boolean") {
        throw new ServerProtocolError("ControlResp missing required reqId or ok");
      }
      return { type: ServerMsgType.ControlResp, flags: header.flags, payload: parsed };
    }
    case ServerMsgType.InputPacket:
      return {
        type: ServerMsgType.InputPacket,
        flags: header.flags,
        payload: decodeInputPacketPayload(payload),
      };
    case ServerMsgType.VideoPacket:
      return {
        type: ServerMsgType.VideoPacket,
        flags: header.flags,
        payload: decodeVideoPacketPayload(payload, header.flags),
      };
    case ServerMsgType.AudioPacket:
      return {
        type: ServerMsgType.AudioPacket,
        flags: header.flags,
        payload: decodeAudioPacketPayload(payload),
      };
    case ServerMsgType.AudioWatermark:
      return {
        type: ServerMsgType.AudioWatermark,
        flags: header.flags,
        payload: decodeAudioWatermarkPayload(payload),
      };
    case ServerMsgType.BlockReadReq:
      return {
        type: ServerMsgType.BlockReadReq,
        flags: header.flags,
        payload: decodeBlockReadReqPayload(payload),
      };
    case ServerMsgType.BlockReadResp:
      return {
        type: ServerMsgType.BlockReadResp,
        flags: header.flags,
        payload: decodeBlockReadRespPayload(payload),
      };
    case ServerMsgType.FrameMeta:
      return {
        type: ServerMsgType.FrameMeta,
        flags: header.flags,
        payload: decodeFrameMetaPayload(payload),
      };
    default:
      throw new ServerProtocolError(
        `Unsupported LocalServerProtocol msg_type: 0x${(header.msgType as number).toString(16)}`,
      );
  }
}

/** Human-readable GPU backend label for HUD / Server panel display. */
export function formatServerGpuBackend(
  backend: ServerGpuBackendName | ServerGpuBackendCode,
): string {
  if (typeof backend === "number") {
    switch (backend) {
      case ServerGpuBackendCode.Metal:
        return "Host wgpu (Metal)";
      case ServerGpuBackendCode.Vulkan:
        return "Host wgpu (Vulkan)";
      case ServerGpuBackendCode.Dx12:
        return "Host wgpu (DX12)";
      case ServerGpuBackendCode.SwFallback:
      default:
        return "Host wgpu (Software)";
    }
  }
  switch (backend) {
    case "wgpu-metal":
      return "Host wgpu (Metal)";
    case "wgpu-vulkan":
      return "Host wgpu (Vulkan)";
    case "wgpu-dx12":
      return "Host wgpu (DX12)";
    case "software-fallback":
    default:
      return "Host wgpu (Software)";
  }
}

/** Human-readable CPU JIT backend label for HUD / Server panel display. */
export function formatServerJitBackend(jit: ServerJitBackendName | ServerJitMode): string {
  if (typeof jit === "number") {
    switch (jit) {
      case ServerJitMode.Cranelift:
        return "Cranelift";
      case ServerJitMode.WasmJit:
        return "WASM-JIT";
      case ServerJitMode.Ir:
      default:
        return "IR";
    }
  }
  return jit === "cranelift" ? "Cranelift" : "IR";
}

/** Human-readable video transport mode label for HUD telemetry. */
export function formatServerVideoTier(codec: ServerVideoCodec): string {
  switch (codec) {
    case ServerVideoCodec.RawRgba:
    case ServerVideoCodec.RawDirtyTiles:
    case ServerVideoCodec.Lz4DirtyTiles:
      return "Local Server [Raw/LZ4]";
    case ServerVideoCodec.H264AnnexB:
    case ServerVideoCodec.Av1Obu:
      return "Local Server [WebCodecs]";
    default:
      return "Local Server";
  }
}

/** Pure-JS Base64 encoder for Control JSON binary attachments (zero external dependencies). */
export function encodeBase64(bytes: Uint8Array): string {
  if (bytes.byteLength === 0) return "";
  const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const chunks: string[] = [];
  let i = 0;
  for (; i + 2 < bytes.byteLength; i += 3) {
    const n = (bytes[i]! << 16) | (bytes[i + 1]! << 8) | bytes[i + 2]!;
    chunks.push(
      alphabet[(n >>> 18) & 63]!,
      alphabet[(n >>> 12) & 63]!,
      alphabet[(n >>> 6) & 63]!,
      alphabet[n & 63]!,
    );
  }
  const rem = bytes.byteLength - i;
  if (rem === 1) {
    const n = bytes[i]! << 16;
    chunks.push(alphabet[(n >>> 18) & 63]!, alphabet[(n >>> 12) & 63]!, "==");
  } else if (rem === 2) {
    const n = (bytes[i]! << 16) | (bytes[i + 1]! << 8);
    chunks.push(
      alphabet[(n >>> 18) & 63]!,
      alphabet[(n >>> 12) & 63]!,
      alphabet[(n >>> 6) & 63]!,
      "=",
    );
  }
  return chunks.join("");
}

/** Pure-JS Base64 / Base64URL decoder for Control JSON binary attachments. */
export function decodeBase64(input: string): Uint8Array {
  const cleaned = input.replace(/[\r\n\s]/g, "").replace(/-/g, "+").replace(/_/g, "/");
  if (cleaned.length === 0) return new Uint8Array(0);
  const padded = cleaned.length % 4 === 0 ? cleaned : cleaned + "=".repeat(4 - (cleaned.length % 4));
  const lookup = (code: number): number => {
    if (code >= 65 && code <= 90) return code - 65; // A-Z
    if (code >= 97 && code <= 122) return code - 71; // a-z
    if (code >= 48 && code <= 57) return code + 4; // 0-9
    if (code === 43) return 62; // +
    if (code === 47) return 63; // /
    return -1;
  };
  let padLen = 0;
  if (padded.endsWith("==")) padLen = 2;
  else if (padded.endsWith("=")) padLen = 1;

  const outLen = (padded.length / 4) * 3 - padLen;
  const out = new Uint8Array(outLen);
  let outPos = 0;
  for (let i = 0; i < padded.length; i += 4) {
    const c0 = lookup(padded.charCodeAt(i));
    const c1 = lookup(padded.charCodeAt(i + 1));
    const c2Char = padded.charCodeAt(i + 2);
    const c3Char = padded.charCodeAt(i + 3);
    const c2 = c2Char === 61 ? 0 : lookup(c2Char);
    const c3 = c3Char === 61 ? 0 : lookup(c3Char);
    if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0) {
      throw new ServerProtocolError("Invalid Base64 character in payload");
    }
    const n = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
    if (outPos < outLen) out[outPos++] = (n >>> 16) & 0xff;
    if (outPos < outLen) out[outPos++] = (n >>> 8) & 0xff;
    if (outPos < outLen) out[outPos++] = n & 0xff;
  }
  return out;
}
