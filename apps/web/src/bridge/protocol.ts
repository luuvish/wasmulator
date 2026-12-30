// SPDX-License-Identifier: MIT
// Canonical BridgeProtocol v1 binary wire codec for apps/web.
// Bit-for-bit mirror of crates/bridge-core/src/protocol.rs with zero external dependencies.

import { INPUT_FRAME_BYTES } from "../abi/input-frame.js";
import type { RumbleState } from "../abi/types.js";

/** Canonical BridgeProtocol wire version. */
export const BRIDGE_PROTOCOL_VERSION = 1;

/** Fixed little-endian binary envelope header size on every WebSocket binary message. */
export const BRIDGE_ENVELOPE_HEADER_BYTES = 8;

/** Envelope flags bit 0: keyframe / IDR indicator for VideoPacket codecs H264AnnexB / Av1Obu. */
export const BRIDGE_FLAG_KEYFRAME = 0x01;

/** Channel IDs (u16 LE at envelope bytes 2..4). */
export const enum BridgeChannel {
  Control = 0,
  Input = 1,
  Video = 2,
  Audio = 3,
  BlockIO = 4,
  Telemetry = 5,
}

/** Exact msg_type registry (u8 at envelope byte 0). */
export const enum BridgeMsgType {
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
export const enum BridgeVideoCodec {
  RawRgba = 0,
  RawDirtyTiles = 1,
  Lz4DirtyTiles = 2,
  H264AnnexB = 3,
  Av1Obu = 4,
}

/** AudioPacket sample format IDs (u8 at AudioPacket header byte 9). */
export const enum BridgeAudioSampleFormat {
  F32Le = 0,
  I16Le = 1,
}

/** BlockReadResp status codes (u8 at BlockReadResp header byte 4). */
export const enum BridgeBlockReadStatus {
  Ok = 0,
  Eof = 1,
  IoError = 2,
}

/** FrameMeta JIT mode codes (u8 at FrameMeta byte 24). */
export const enum BridgeJitMode {
  Ir = 0,
  WasmJit = 1,
  Cranelift = 2,
}

/** FrameMeta GPU backend codes (u8 at FrameMeta byte 26). */
export const enum BridgeGpuBackendCode {
  SwFallback = 0,
  Metal = 1,
  Vulkan = 2,
  Dx12 = 3,
}

/** FrameMeta flags bits (u8 at FrameMeta byte 27). */
export const BRIDGE_FRAME_META_FLAG_PERSISTENT_DIRTY = 1 << 0;
export const BRIDGE_FRAME_META_FLAG_REWIND_ACTIVE = 1 << 1;

/** Fixed binary payload / header byte sizes. */
export const BRIDGE_INPUT_PACKET_BYTES = 140; // 4B seq + 8B client_ts_us + 128B InputFrame
export const BRIDGE_VIDEO_HEADER_BYTES = 20;
export const BRIDGE_DIRTY_TILE_HEADER_BYTES = 8; // u16 x, u16 y, u16 w, u16 h
export const BRIDGE_AUDIO_HEADER_BYTES = 12;
export const BRIDGE_AUDIO_WATERMARK_BYTES = 8;
export const BRIDGE_BLOCK_READ_REQ_BYTES = 20;
export const BRIDGE_BLOCK_READ_RESP_HEADER_BYTES = 9;
export const BRIDGE_FRAME_META_BYTES = 48;

export type BridgeHostKind = "rust-cli" | "napi-node";

export type BridgeGpuBackendName =
  | "wgpu-metal"
  | "wgpu-vulkan"
  | "wgpu-dx12"
  | "software-fallback";

export type BridgeJitBackendName = "cranelift" | "ir-interpreter";

export type BridgeControlOp =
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

export interface BridgeEnvelopeHeader {
  readonly msgType: BridgeMsgType;
  readonly flags: number;
  readonly channel: BridgeChannel;
  readonly payloadLen: number;
}

export interface BridgeHelloPayload {
  readonly protocolVersion: number;
  readonly token: string;
  readonly clientName: string;
  readonly supportsWebCodecsH264: boolean;
  readonly supportsWebCodecsAv1: boolean;
}

export interface BridgeAuthOkPayload {
  readonly protocolVersion: number;
  readonly sessionToken: string;
  readonly hostKind: BridgeHostKind;
  readonly gpuBackend: BridgeGpuBackendName;
  readonly jitBackend: BridgeJitBackendName;
  readonly availableSystems: readonly string[];
  readonly rewindCapMb: number;
  readonly hasLocalLibrary: boolean;
}

export interface BridgeErrorPayload {
  readonly code: string;
  readonly message: string;
}

export interface BridgeControlReqPayload {
  readonly reqId: number;
  readonly op: BridgeControlOp;
  readonly params?: Record<string, unknown>;
}

export interface BridgeControlRespPayload {
  readonly reqId: number;
  readonly ok: boolean;
  readonly result?: unknown;
  readonly error?: string | { readonly code?: string; readonly message: string } | null;
}

export interface BridgeInputPacket {
  readonly inputSeq: number;
  readonly clientTsUs: bigint;
  readonly inputFrame: Uint8Array; // Exact 128 bytes
}

export interface BridgeVideoPacket {
  readonly frameSeq: number;
  readonly displayId: number;
  readonly codec: BridgeVideoCodec;
  readonly width: number;
  readonly height: number;
  readonly tileSize: number;
  readonly tileCount: number;
  readonly uncompressedLen: number;
  readonly keyframe: boolean;
  readonly payload: Uint8Array;
}

export interface BridgeAudioPacket {
  readonly frameSeq: number;
  readonly sampleRate: number;
  readonly channels: number;
  readonly sampleFormat: BridgeAudioSampleFormat;
  readonly sampleFrames: number;
  readonly pcmBytes: Uint8Array;
}

export interface BridgeAudioWatermark {
  readonly bufferedFrames: number;
  readonly capacityFrames: number;
}

export interface BridgeBlockReadReq {
  readonly reqId: number;
  readonly slotId: number;
  readonly offset: bigint;
  readonly length: number;
}

export interface BridgeBlockReadResp {
  readonly reqId: number;
  readonly status: BridgeBlockReadStatus;
  readonly data: Uint8Array;
}

export interface BridgeFrameMeta {
  readonly frameSeq: number;
  readonly rumble: RumbleState;
  readonly coreMs: number;
  readonly gpuMs: number;
  readonly encodeMs: number;
  readonly jitMode: BridgeJitMode;
  readonly videoTier: BridgeVideoCodec;
  readonly gpuBackend: BridgeGpuBackendCode;
  readonly flags: number;
  readonly persistentDirty: boolean;
  readonly rewindActive: boolean;
  readonly rewindUsedKiB: number;
  readonly rewindCapKiB: number;
  readonly rewindFrames: number;
  readonly cyclesExecuted: bigint;
}

export type DecodedBridgeMessage =
  | { readonly type: BridgeMsgType.Hello; readonly flags: number; readonly payload: BridgeHelloPayload }
  | { readonly type: BridgeMsgType.AuthOk; readonly flags: number; readonly payload: BridgeAuthOkPayload }
  | { readonly type: BridgeMsgType.Error; readonly flags: number; readonly payload: BridgeErrorPayload }
  | { readonly type: BridgeMsgType.ControlReq; readonly flags: number; readonly payload: BridgeControlReqPayload }
  | { readonly type: BridgeMsgType.ControlResp; readonly flags: number; readonly payload: BridgeControlRespPayload }
  | { readonly type: BridgeMsgType.InputPacket; readonly flags: number; readonly payload: BridgeInputPacket }
  | { readonly type: BridgeMsgType.VideoPacket; readonly flags: number; readonly payload: BridgeVideoPacket }
  | { readonly type: BridgeMsgType.AudioPacket; readonly flags: number; readonly payload: BridgeAudioPacket }
  | { readonly type: BridgeMsgType.AudioWatermark; readonly flags: number; readonly payload: BridgeAudioWatermark }
  | { readonly type: BridgeMsgType.BlockReadReq; readonly flags: number; readonly payload: BridgeBlockReadReq }
  | { readonly type: BridgeMsgType.BlockReadResp; readonly flags: number; readonly payload: BridgeBlockReadResp }
  | { readonly type: BridgeMsgType.FrameMeta; readonly flags: number; readonly payload: BridgeFrameMeta };

export class BridgeProtocolError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BridgeProtocolError";
  }
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8", { fatal: true });

/** Maps each BridgeMsgType to its canonical channel ID. */
export function channelForMsgType(msgType: BridgeMsgType): BridgeChannel {
  switch (msgType) {
    case BridgeMsgType.Hello:
    case BridgeMsgType.AuthOk:
    case BridgeMsgType.Error:
    case BridgeMsgType.ControlReq:
    case BridgeMsgType.ControlResp:
      return BridgeChannel.Control;
    case BridgeMsgType.InputPacket:
      return BridgeChannel.Input;
    case BridgeMsgType.VideoPacket:
      return BridgeChannel.Video;
    case BridgeMsgType.AudioPacket:
    case BridgeMsgType.AudioWatermark:
      return BridgeChannel.Audio;
    case BridgeMsgType.BlockReadReq:
    case BridgeMsgType.BlockReadResp:
      return BridgeChannel.BlockIO;
    case BridgeMsgType.FrameMeta:
      return BridgeChannel.Telemetry;
    default:
      throw new BridgeProtocolError(`Unknown BridgeProtocol msg_type: 0x${(msgType as number).toString(16)}`);
  }
}

/** Writes the 8-byte little-endian envelope header at `offset` in `out`. */
export function writeEnvelopeHeader(
  out: Uint8Array,
  msgType: BridgeMsgType,
  flags: number,
  channel: BridgeChannel,
  payloadLen: number,
  offset = 0,
): void {
  if (out.byteLength - offset < BRIDGE_ENVELOPE_HEADER_BYTES) {
    throw new BridgeProtocolError(
      `Envelope buffer too small: need ${BRIDGE_ENVELOPE_HEADER_BYTES} bytes`,
    );
  }
  if (!Number.isInteger(payloadLen) || payloadLen < 0 || payloadLen > 0xffffffff) {
    throw new BridgeProtocolError(`Invalid payload_len: ${payloadLen}`);
  }
  const dv = new DataView(out.buffer, out.byteOffset + offset, BRIDGE_ENVELOPE_HEADER_BYTES);
  dv.setUint8(0, msgType & 0xff);
  dv.setUint8(1, flags & 0xff);
  dv.setUint16(2, channel & 0xffff, true);
  dv.setUint32(4, payloadLen >>> 0, true);
}

/** Decodes and bounds-checks the 8-byte envelope header and returns the payload slice. */
export function decodeEnvelope(bytes: Uint8Array): {
  readonly header: BridgeEnvelopeHeader;
  readonly payload: Uint8Array;
} {
  if (bytes.byteLength < BRIDGE_ENVELOPE_HEADER_BYTES) {
    throw new BridgeProtocolError(
      `Truncated bridge envelope: got ${bytes.byteLength} bytes, need at least ${BRIDGE_ENVELOPE_HEADER_BYTES}`,
    );
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, BRIDGE_ENVELOPE_HEADER_BYTES);
  const msgType = dv.getUint8(0) as BridgeMsgType;
  const flags = dv.getUint8(1);
  const channel = dv.getUint16(2, true) as BridgeChannel;
  const payloadLen = dv.getUint32(4, true);

  const expectedTotal = BRIDGE_ENVELOPE_HEADER_BYTES + payloadLen;
  if (bytes.byteLength !== expectedTotal) {
    throw new BridgeProtocolError(
      `Bridge envelope length mismatch: header payload_len=${payloadLen} (total ${expectedTotal}), got ${bytes.byteLength} bytes`,
    );
  }
  const expectedChannel = channelForMsgType(msgType);
  if (channel !== expectedChannel) {
    throw new BridgeProtocolError(
      `Bridge channel mismatch for msg_type 0x${msgType.toString(16)}: expected channel ${expectedChannel}, got ${channel}`,
    );
  }
  return {
    header: { msgType, flags, channel, payloadLen },
    payload: bytes.subarray(BRIDGE_ENVELOPE_HEADER_BYTES, expectedTotal),
  };
}

function encodeJsonMessage(msgType: BridgeMsgType, value: unknown, flags = 0): Uint8Array {
  const jsonBytes = textEncoder.encode(JSON.stringify(value));
  const out = new Uint8Array(BRIDGE_ENVELOPE_HEADER_BYTES + jsonBytes.byteLength);
  writeEnvelopeHeader(out, msgType, flags, BridgeChannel.Control, jsonBytes.byteLength, 0);
  out.set(jsonBytes, BRIDGE_ENVELOPE_HEADER_BYTES);
  return out;
}

function decodeJsonPayload<T>(payload: Uint8Array, label: string): T {
  let text: string;
  try {
    text = textDecoder.decode(payload);
  } catch {
    throw new BridgeProtocolError(`Invalid UTF-8 in ${label} JSON payload`);
  }
  try {
    const parsed: unknown = JSON.parse(text);
    if (!parsed || typeof parsed !== "object") {
      throw new BridgeProtocolError(`${label} payload must be a JSON object`);
    }
    return parsed as T;
  } catch (err) {
    if (err instanceof BridgeProtocolError) throw err;
    throw new BridgeProtocolError(
      `Malformed JSON in ${label}: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
}

function assertU32(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > 0xffffffff) {
    throw new BridgeProtocolError(`${name} must be a valid u32 (got ${value})`);
  }
  return value >>> 0;
}

function assertU16(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > 0xffff) {
    throw new BridgeProtocolError(`${name} must be a valid u16 (got ${value})`);
  }
  return value & 0xffff;
}

function assertU8(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > 0xff) {
    throw new BridgeProtocolError(`${name} must be a valid u8 (got ${value})`);
  }
  return value & 0xff;
}

function assertU64(value: bigint, name: string): bigint {
  if (typeof value !== "bigint" || value < 0n || value > 0xffffffffffffffffn) {
    throw new BridgeProtocolError(`${name} must be a valid u64 bigint (got ${String(value)})`);
  }
  return value;
}

// ---------------------------------------------------------------------------
// Channel 0: Control JSON Encoders / Decoders
// ---------------------------------------------------------------------------

export function encodeHello(payload: BridgeHelloPayload): Uint8Array {
  return encodeJsonMessage(BridgeMsgType.Hello, {
    protocolVersion: payload.protocolVersion,
    token: payload.token,
    clientName: payload.clientName,
    supportsWebCodecsH264: Boolean(payload.supportsWebCodecsH264),
    supportsWebCodecsAv1: Boolean(payload.supportsWebCodecsAv1),
  });
}

export function encodeAuthOk(payload: BridgeAuthOkPayload): Uint8Array {
  return encodeJsonMessage(BridgeMsgType.AuthOk, {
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

export function encodeError(payload: BridgeErrorPayload): Uint8Array {
  return encodeJsonMessage(BridgeMsgType.Error, {
    code: payload.code,
    message: payload.message,
  });
}

export function encodeControlReq(payload: BridgeControlReqPayload): Uint8Array {
  return encodeJsonMessage(BridgeMsgType.ControlReq, {
    reqId: payload.reqId,
    op: payload.op,
    params: payload.params ?? {},
  });
}

export function encodeControlResp(payload: BridgeControlRespPayload): Uint8Array {
  return encodeJsonMessage(BridgeMsgType.ControlResp, {
    reqId: payload.reqId,
    ok: Boolean(payload.ok),
    ...(payload.result !== undefined ? { result: payload.result } : {}),
    ...(payload.error !== undefined ? { error: payload.error } : {}),
  });
}

// ---------------------------------------------------------------------------
// Channel 1: InputPacket (exact 140B payload)
// ---------------------------------------------------------------------------

export function encodeInputPacket(packet: BridgeInputPacket): Uint8Array {
  if (packet.inputFrame.byteLength !== INPUT_FRAME_BYTES) {
    throw new BridgeProtocolError(
      `InputPacket.inputFrame must be exactly ${INPUT_FRAME_BYTES} bytes (got ${packet.inputFrame.byteLength})`,
    );
  }
  const inputSeq = assertU32(packet.inputSeq, "inputSeq");
  const clientTsUs = assertU64(packet.clientTsUs, "clientTsUs");

  const out = new Uint8Array(BRIDGE_ENVELOPE_HEADER_BYTES + BRIDGE_INPUT_PACKET_BYTES);
  writeEnvelopeHeader(
    out,
    BridgeMsgType.InputPacket,
    0,
    BridgeChannel.Input,
    BRIDGE_INPUT_PACKET_BYTES,
    0,
  );
  const dv = new DataView(
    out.buffer,
    out.byteOffset + BRIDGE_ENVELOPE_HEADER_BYTES,
    BRIDGE_INPUT_PACKET_BYTES,
  );
  dv.setUint32(0, inputSeq, true);
  dv.setBigUint64(4, clientTsUs, true);
  out.set(packet.inputFrame, BRIDGE_ENVELOPE_HEADER_BYTES + 12);
  return out;
}

export function decodeInputPacketPayload(payload: Uint8Array): BridgeInputPacket {
  if (payload.byteLength !== BRIDGE_INPUT_PACKET_BYTES) {
    throw new BridgeProtocolError(
      `InputPacket payload must be exactly ${BRIDGE_INPUT_PACKET_BYTES} bytes (got ${payload.byteLength})`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, BRIDGE_INPUT_PACKET_BYTES);
  const inputSeq = dv.getUint32(0, true);
  const clientTsUs = dv.getBigUint64(4, true);
  const inputFrame = payload.slice(12, 12 + INPUT_FRAME_BYTES);
  return { inputSeq, clientTsUs, inputFrame };
}

// ---------------------------------------------------------------------------
// Channel 2: VideoPacket (20B header + payload)
// ---------------------------------------------------------------------------

export function encodeVideoPacket(packet: BridgeVideoPacket): Uint8Array {
  const frameSeq = assertU32(packet.frameSeq, "frameSeq");
  const displayId = assertU8(packet.displayId, "displayId");
  const codec = assertU8(packet.codec, "codec");
  if (codec > BridgeVideoCodec.Av1Obu) {
    throw new BridgeProtocolError(`Invalid VideoPacket codec: ${codec}`);
  }
  const width = assertU16(packet.width, "width");
  const height = assertU16(packet.height, "height");
  const tileSize = assertU16(packet.tileSize, "tileSize");
  const tileCount = assertU32(packet.tileCount, "tileCount");
  const uncompressedLen = assertU32(packet.uncompressedLen, "uncompressedLen");

  const payloadLen = BRIDGE_VIDEO_HEADER_BYTES + packet.payload.byteLength;
  const out = new Uint8Array(BRIDGE_ENVELOPE_HEADER_BYTES + payloadLen);
  const flags = packet.keyframe ? BRIDGE_FLAG_KEYFRAME : 0;
  writeEnvelopeHeader(out, BridgeMsgType.VideoPacket, flags, BridgeChannel.Video, payloadLen, 0);

  const dv = new DataView(
    out.buffer,
    out.byteOffset + BRIDGE_ENVELOPE_HEADER_BYTES,
    BRIDGE_VIDEO_HEADER_BYTES,
  );
  dv.setUint32(0, frameSeq, true);
  dv.setUint8(4, displayId);
  dv.setUint8(5, codec);
  dv.setUint16(6, width, true);
  dv.setUint16(8, height, true);
  dv.setUint16(10, tileSize, true);
  dv.setUint32(12, tileCount, true);
  dv.setUint32(16, uncompressedLen, true);
  out.set(packet.payload, BRIDGE_ENVELOPE_HEADER_BYTES + BRIDGE_VIDEO_HEADER_BYTES);
  return out;
}

export function decodeVideoPacketPayload(
  payload: Uint8Array,
  envelopeFlags: number,
): BridgeVideoPacket {
  if (payload.byteLength < BRIDGE_VIDEO_HEADER_BYTES) {
    throw new BridgeProtocolError(
      `VideoPacket payload too small: got ${payload.byteLength} bytes, need at least ${BRIDGE_VIDEO_HEADER_BYTES}`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, BRIDGE_VIDEO_HEADER_BYTES);
  const frameSeq = dv.getUint32(0, true);
  const displayId = dv.getUint8(4);
  const codecRaw = dv.getUint8(5);
  if (codecRaw > BridgeVideoCodec.Av1Obu) {
    throw new BridgeProtocolError(`Unknown VideoPacket codec: ${codecRaw}`);
  }
  const width = dv.getUint16(6, true);
  const height = dv.getUint16(8, true);
  const tileSize = dv.getUint16(10, true);
  const tileCount = dv.getUint32(12, true);
  const uncompressedLen = dv.getUint32(16, true);

  return {
    frameSeq,
    displayId,
    codec: codecRaw as BridgeVideoCodec,
    width,
    height,
    tileSize,
    tileCount,
    uncompressedLen,
    keyframe: (envelopeFlags & BRIDGE_FLAG_KEYFRAME) !== 0,
    payload: payload.subarray(BRIDGE_VIDEO_HEADER_BYTES),
  };
}

// ---------------------------------------------------------------------------
// Channel 3: AudioPacket (12B header + PCM) & AudioWatermark (8B)
// ---------------------------------------------------------------------------

export function audioSampleByteWidth(format: BridgeAudioSampleFormat): number {
  switch (format) {
    case BridgeAudioSampleFormat.F32Le:
      return 4;
    case BridgeAudioSampleFormat.I16Le:
      return 2;
    default:
      throw new BridgeProtocolError(`Unknown AudioPacket sample_format: ${format as number}`);
  }
}

export function encodeAudioPacket(packet: BridgeAudioPacket): Uint8Array {
  const frameSeq = assertU32(packet.frameSeq, "frameSeq");
  const sampleRate = assertU32(packet.sampleRate, "sampleRate");
  const channels = assertU8(packet.channels, "channels");
  if (channels === 0) {
    throw new BridgeProtocolError("AudioPacket channels must be >= 1");
  }
  const sampleFormat = assertU8(packet.sampleFormat, "sampleFormat") as BridgeAudioSampleFormat;
  const sampleWidth = audioSampleByteWidth(sampleFormat);
  const sampleFrames = assertU16(packet.sampleFrames, "sampleFrames");

  const expectedPcmBytes = sampleFrames * channels * sampleWidth;
  if (packet.pcmBytes.byteLength !== expectedPcmBytes) {
    throw new BridgeProtocolError(
      `AudioPacket PCM length mismatch: expected ${expectedPcmBytes} bytes (${sampleFrames} frames x ${channels} ch x ${sampleWidth} B), got ${packet.pcmBytes.byteLength}`,
    );
  }

  const payloadLen = BRIDGE_AUDIO_HEADER_BYTES + expectedPcmBytes;
  const out = new Uint8Array(BRIDGE_ENVELOPE_HEADER_BYTES + payloadLen);
  writeEnvelopeHeader(out, BridgeMsgType.AudioPacket, 0, BridgeChannel.Audio, payloadLen, 0);

  const dv = new DataView(
    out.buffer,
    out.byteOffset + BRIDGE_ENVELOPE_HEADER_BYTES,
    BRIDGE_AUDIO_HEADER_BYTES,
  );
  dv.setUint32(0, frameSeq, true);
  dv.setUint32(4, sampleRate, true);
  dv.setUint8(8, channels);
  dv.setUint8(9, sampleFormat);
  dv.setUint16(10, sampleFrames, true);
  out.set(packet.pcmBytes, BRIDGE_ENVELOPE_HEADER_BYTES + BRIDGE_AUDIO_HEADER_BYTES);
  return out;
}

export function decodeAudioPacketPayload(payload: Uint8Array): BridgeAudioPacket {
  if (payload.byteLength < BRIDGE_AUDIO_HEADER_BYTES) {
    throw new BridgeProtocolError(
      `AudioPacket payload too small: got ${payload.byteLength} bytes, need at least ${BRIDGE_AUDIO_HEADER_BYTES}`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, BRIDGE_AUDIO_HEADER_BYTES);
  const frameSeq = dv.getUint32(0, true);
  const sampleRate = dv.getUint32(4, true);
  const channels = dv.getUint8(8);
  const sampleFormat = dv.getUint8(9) as BridgeAudioSampleFormat;
  const sampleFrames = dv.getUint16(10, true);

  if (channels === 0) {
    throw new BridgeProtocolError("AudioPacket channels cannot be 0");
  }
  const sampleWidth = audioSampleByteWidth(sampleFormat);
  const expectedPcmBytes = sampleFrames * channels * sampleWidth;
  const pcmBytes = payload.subarray(BRIDGE_AUDIO_HEADER_BYTES);
  if (pcmBytes.byteLength !== expectedPcmBytes) {
    throw new BridgeProtocolError(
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
export function decodeAudioPacketToStereoFloat32(packet: BridgeAudioPacket): Float32Array {
  const frames = packet.sampleFrames;
  const out = new Float32Array(frames * 2);
  if (frames === 0) return out;

  const dv = new DataView(
    packet.pcmBytes.buffer,
    packet.pcmBytes.byteOffset,
    packet.pcmBytes.byteLength,
  );
  const ch = packet.channels;

  if (packet.sampleFormat === BridgeAudioSampleFormat.F32Le) {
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

export function encodeAudioWatermark(watermark: BridgeAudioWatermark): Uint8Array {
  const bufferedFrames = assertU32(watermark.bufferedFrames, "bufferedFrames");
  const capacityFrames = assertU32(watermark.capacityFrames, "capacityFrames");

  const out = new Uint8Array(BRIDGE_ENVELOPE_HEADER_BYTES + BRIDGE_AUDIO_WATERMARK_BYTES);
  writeEnvelopeHeader(
    out,
    BridgeMsgType.AudioWatermark,
    0,
    BridgeChannel.Audio,
    BRIDGE_AUDIO_WATERMARK_BYTES,
    0,
  );
  const dv = new DataView(
    out.buffer,
    out.byteOffset + BRIDGE_ENVELOPE_HEADER_BYTES,
    BRIDGE_AUDIO_WATERMARK_BYTES,
  );
  dv.setUint32(0, bufferedFrames, true);
  dv.setUint32(4, capacityFrames, true);
  return out;
}

export function decodeAudioWatermarkPayload(payload: Uint8Array): BridgeAudioWatermark {
  if (payload.byteLength !== BRIDGE_AUDIO_WATERMARK_BYTES) {
    throw new BridgeProtocolError(
      `AudioWatermark payload must be exactly ${BRIDGE_AUDIO_WATERMARK_BYTES} bytes (got ${payload.byteLength})`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, BRIDGE_AUDIO_WATERMARK_BYTES);
  return {
    bufferedFrames: dv.getUint32(0, true),
    capacityFrames: dv.getUint32(4, true),
  };
}

// ---------------------------------------------------------------------------
// Channel 4: BlockReadReq (20B) & BlockReadResp (9B + data)
// ---------------------------------------------------------------------------

export function encodeBlockReadReq(req: BridgeBlockReadReq): Uint8Array {
  const reqId = assertU32(req.reqId, "reqId");
  const slotId = assertU8(req.slotId, "slotId");
  const offset = assertU64(req.offset, "offset");
  const length = assertU32(req.length, "length");

  const out = new Uint8Array(BRIDGE_ENVELOPE_HEADER_BYTES + BRIDGE_BLOCK_READ_REQ_BYTES);
  writeEnvelopeHeader(
    out,
    BridgeMsgType.BlockReadReq,
    0,
    BridgeChannel.BlockIO,
    BRIDGE_BLOCK_READ_REQ_BYTES,
    0,
  );
  const dv = new DataView(
    out.buffer,
    out.byteOffset + BRIDGE_ENVELOPE_HEADER_BYTES,
    BRIDGE_BLOCK_READ_REQ_BYTES,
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

export function decodeBlockReadReqPayload(payload: Uint8Array): BridgeBlockReadReq {
  if (payload.byteLength !== BRIDGE_BLOCK_READ_REQ_BYTES) {
    throw new BridgeProtocolError(
      `BlockReadReq payload must be exactly ${BRIDGE_BLOCK_READ_REQ_BYTES} bytes (got ${payload.byteLength})`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, BRIDGE_BLOCK_READ_REQ_BYTES);
  return {
    reqId: dv.getUint32(0, true),
    slotId: dv.getUint8(4),
    offset: dv.getBigUint64(8, true),
    length: dv.getUint32(16, true),
  };
}

export function encodeBlockReadResp(resp: BridgeBlockReadResp): Uint8Array {
  const reqId = assertU32(resp.reqId, "reqId");
  const status = assertU8(resp.status, "status");
  if (status > BridgeBlockReadStatus.IoError) {
    throw new BridgeProtocolError(`Invalid BlockReadResp status: ${status}`);
  }
  const dataLen = assertU32(resp.data.byteLength, "dataLen");
  const payloadLen = BRIDGE_BLOCK_READ_RESP_HEADER_BYTES + dataLen;
  const out = new Uint8Array(BRIDGE_ENVELOPE_HEADER_BYTES + payloadLen);
  writeEnvelopeHeader(out, BridgeMsgType.BlockReadResp, 0, BridgeChannel.BlockIO, payloadLen, 0);

  const dv = new DataView(
    out.buffer,
    out.byteOffset + BRIDGE_ENVELOPE_HEADER_BYTES,
    BRIDGE_BLOCK_READ_RESP_HEADER_BYTES,
  );
  dv.setUint32(0, reqId, true);
  dv.setUint8(4, status);
  dv.setUint32(5, dataLen, true);
  out.set(resp.data, BRIDGE_ENVELOPE_HEADER_BYTES + BRIDGE_BLOCK_READ_RESP_HEADER_BYTES);
  return out;
}

export function decodeBlockReadRespPayload(payload: Uint8Array): BridgeBlockReadResp {
  if (payload.byteLength < BRIDGE_BLOCK_READ_RESP_HEADER_BYTES) {
    throw new BridgeProtocolError(
      `BlockReadResp payload too small: got ${payload.byteLength} bytes, need at least ${BRIDGE_BLOCK_READ_RESP_HEADER_BYTES}`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, BRIDGE_BLOCK_READ_RESP_HEADER_BYTES);
  const reqId = dv.getUint32(0, true);
  const statusRaw = dv.getUint8(4);
  if (statusRaw > BridgeBlockReadStatus.IoError) {
    throw new BridgeProtocolError(`Invalid BlockReadResp status: ${statusRaw}`);
  }
  const dataLen = dv.getUint32(5, true);
  const data = payload.subarray(BRIDGE_BLOCK_READ_RESP_HEADER_BYTES);
  if (data.byteLength !== dataLen) {
    throw new BridgeProtocolError(
      `BlockReadResp data_len mismatch: header=${dataLen}, actual=${data.byteLength}`,
    );
  }
  return {
    reqId,
    status: statusRaw as BridgeBlockReadStatus,
    data,
  };
}

// ---------------------------------------------------------------------------
// Channel 5: FrameMeta (exact 48B)
// ---------------------------------------------------------------------------

export function encodeFrameMeta(meta: BridgeFrameMeta): Uint8Array {
  const frameSeq = assertU32(meta.frameSeq, "frameSeq");
  const jitMode = assertU8(meta.jitMode, "jitMode");
  if (jitMode > BridgeJitMode.Cranelift) {
    throw new BridgeProtocolError(`Invalid FrameMeta jit_mode: ${jitMode}`);
  }
  const videoTier = assertU8(meta.videoTier, "videoTier");
  if (videoTier > BridgeVideoCodec.Av1Obu) {
    throw new BridgeProtocolError(`Invalid FrameMeta video_tier: ${videoTier}`);
  }
  const gpuBackend = assertU8(meta.gpuBackend, "gpuBackend");
  if (gpuBackend > BridgeGpuBackendCode.Dx12) {
    throw new BridgeProtocolError(`Invalid FrameMeta gpu_backend: ${gpuBackend}`);
  }
  const flags =
    assertU8(meta.flags, "flags") |
    (meta.persistentDirty ? BRIDGE_FRAME_META_FLAG_PERSISTENT_DIRTY : 0) |
    (meta.rewindActive ? BRIDGE_FRAME_META_FLAG_REWIND_ACTIVE : 0);
  const rewindUsedKiB = assertU32(meta.rewindUsedKiB, "rewindUsedKiB");
  const rewindCapKiB = assertU32(meta.rewindCapKiB, "rewindCapKiB");
  const rewindFrames = assertU32(meta.rewindFrames, "rewindFrames");
  const cyclesExecuted = assertU64(meta.cyclesExecuted, "cyclesExecuted");

  const out = new Uint8Array(BRIDGE_ENVELOPE_HEADER_BYTES + BRIDGE_FRAME_META_BYTES);
  writeEnvelopeHeader(
    out,
    BridgeMsgType.FrameMeta,
    0,
    BridgeChannel.Telemetry,
    BRIDGE_FRAME_META_BYTES,
    0,
  );
  const dv = new DataView(
    out.buffer,
    out.byteOffset + BRIDGE_ENVELOPE_HEADER_BYTES,
    BRIDGE_FRAME_META_BYTES,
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

export function decodeFrameMetaPayload(payload: Uint8Array): BridgeFrameMeta {
  if (payload.byteLength !== BRIDGE_FRAME_META_BYTES) {
    throw new BridgeProtocolError(
      `FrameMeta payload must be exactly ${BRIDGE_FRAME_META_BYTES} bytes (got ${payload.byteLength})`,
    );
  }
  const dv = new DataView(payload.buffer, payload.byteOffset, BRIDGE_FRAME_META_BYTES);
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
  if (jitModeRaw > BridgeJitMode.Cranelift) {
    throw new BridgeProtocolError(`Invalid FrameMeta jit_mode: ${jitModeRaw}`);
  }
  const videoTierRaw = dv.getUint8(25);
  if (videoTierRaw > BridgeVideoCodec.Av1Obu) {
    throw new BridgeProtocolError(`Invalid FrameMeta video_tier: ${videoTierRaw}`);
  }
  const gpuBackendRaw = dv.getUint8(26);
  if (gpuBackendRaw > BridgeGpuBackendCode.Dx12) {
    throw new BridgeProtocolError(`Invalid FrameMeta gpu_backend: ${gpuBackendRaw}`);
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
    jitMode: jitModeRaw as BridgeJitMode,
    videoTier: videoTierRaw as BridgeVideoCodec,
    gpuBackend: gpuBackendRaw as BridgeGpuBackendCode,
    flags,
    persistentDirty: (flags & BRIDGE_FRAME_META_FLAG_PERSISTENT_DIRTY) !== 0,
    rewindActive: (flags & BRIDGE_FRAME_META_FLAG_REWIND_ACTIVE) !== 0,
    rewindUsedKiB,
    rewindCapKiB,
    rewindFrames,
    cyclesExecuted,
  };
}

// ---------------------------------------------------------------------------
// Unified Top-Level Message Decoder
// ---------------------------------------------------------------------------

/** Decodes any BridgeProtocol v1 binary WebSocket frame with strict bounds validation. */
export function decodeBridgeMessage(input: Uint8Array | ArrayBuffer): DecodedBridgeMessage {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const { header, payload } = decodeEnvelope(bytes);

  switch (header.msgType) {
    case BridgeMsgType.Hello: {
      const parsed = decodeJsonPayload<BridgeHelloPayload>(payload, "Hello");
      if (typeof parsed.protocolVersion !== "number" || typeof parsed.token !== "string") {
        throw new BridgeProtocolError("Hello missing required protocolVersion or token");
      }
      return { type: BridgeMsgType.Hello, flags: header.flags, payload: parsed };
    }
    case BridgeMsgType.AuthOk: {
      const parsed = decodeJsonPayload<BridgeAuthOkPayload>(payload, "AuthOk");
      if (typeof parsed.protocolVersion !== "number" || typeof parsed.sessionToken !== "string") {
        throw new BridgeProtocolError("AuthOk missing required protocolVersion or sessionToken");
      }
      return { type: BridgeMsgType.AuthOk, flags: header.flags, payload: parsed };
    }
    case BridgeMsgType.Error: {
      const parsed = decodeJsonPayload<BridgeErrorPayload>(payload, "Error");
      if (typeof parsed.code !== "string" || typeof parsed.message !== "string") {
        throw new BridgeProtocolError("Error missing required code or message");
      }
      return { type: BridgeMsgType.Error, flags: header.flags, payload: parsed };
    }
    case BridgeMsgType.ControlReq: {
      const parsed = decodeJsonPayload<BridgeControlReqPayload>(payload, "ControlReq");
      if (typeof parsed.reqId !== "number" || typeof parsed.op !== "string") {
        throw new BridgeProtocolError("ControlReq missing required reqId or op");
      }
      return { type: BridgeMsgType.ControlReq, flags: header.flags, payload: parsed };
    }
    case BridgeMsgType.ControlResp: {
      const parsed = decodeJsonPayload<BridgeControlRespPayload>(payload, "ControlResp");
      if (typeof parsed.reqId !== "number" || typeof parsed.ok !== "boolean") {
        throw new BridgeProtocolError("ControlResp missing required reqId or ok");
      }
      return { type: BridgeMsgType.ControlResp, flags: header.flags, payload: parsed };
    }
    case BridgeMsgType.InputPacket:
      return {
        type: BridgeMsgType.InputPacket,
        flags: header.flags,
        payload: decodeInputPacketPayload(payload),
      };
    case BridgeMsgType.VideoPacket:
      return {
        type: BridgeMsgType.VideoPacket,
        flags: header.flags,
        payload: decodeVideoPacketPayload(payload, header.flags),
      };
    case BridgeMsgType.AudioPacket:
      return {
        type: BridgeMsgType.AudioPacket,
        flags: header.flags,
        payload: decodeAudioPacketPayload(payload),
      };
    case BridgeMsgType.AudioWatermark:
      return {
        type: BridgeMsgType.AudioWatermark,
        flags: header.flags,
        payload: decodeAudioWatermarkPayload(payload),
      };
    case BridgeMsgType.BlockReadReq:
      return {
        type: BridgeMsgType.BlockReadReq,
        flags: header.flags,
        payload: decodeBlockReadReqPayload(payload),
      };
    case BridgeMsgType.BlockReadResp:
      return {
        type: BridgeMsgType.BlockReadResp,
        flags: header.flags,
        payload: decodeBlockReadRespPayload(payload),
      };
    case BridgeMsgType.FrameMeta:
      return {
        type: BridgeMsgType.FrameMeta,
        flags: header.flags,
        payload: decodeFrameMetaPayload(payload),
      };
    default:
      throw new BridgeProtocolError(
        `Unsupported BridgeProtocol msg_type: 0x${(header.msgType as number).toString(16)}`,
      );
  }
}

/** Human-readable GPU backend label for HUD / Bridge panel display. */
export function formatBridgeGpuBackend(
  backend: BridgeGpuBackendName | BridgeGpuBackendCode,
): string {
  if (typeof backend === "number") {
    switch (backend) {
      case BridgeGpuBackendCode.Metal:
        return "Host wgpu (Metal)";
      case BridgeGpuBackendCode.Vulkan:
        return "Host wgpu (Vulkan)";
      case BridgeGpuBackendCode.Dx12:
        return "Host wgpu (DX12)";
      case BridgeGpuBackendCode.SwFallback:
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

/** Human-readable CPU JIT backend label for HUD / Bridge panel display. */
export function formatBridgeJitBackend(jit: BridgeJitBackendName | BridgeJitMode): string {
  if (typeof jit === "number") {
    switch (jit) {
      case BridgeJitMode.Cranelift:
        return "Cranelift";
      case BridgeJitMode.WasmJit:
        return "WASM-JIT";
      case BridgeJitMode.Ir:
      default:
        return "IR";
    }
  }
  return jit === "cranelift" ? "Cranelift" : "IR";
}

/** Human-readable video transport mode label for HUD telemetry. */
export function formatBridgeVideoTier(codec: BridgeVideoCodec): string {
  switch (codec) {
    case BridgeVideoCodec.RawRgba:
    case BridgeVideoCodec.RawDirtyTiles:
    case BridgeVideoCodec.Lz4DirtyTiles:
      return "Native Bridge [Raw/LZ4]";
    case BridgeVideoCodec.H264AnnexB:
    case BridgeVideoCodec.Av1Obu:
      return "Native Bridge [WebCodecs]";
    default:
      return "Native Bridge";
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
      throw new BridgeProtocolError("Invalid Base64 character in payload");
    }
    const n = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
    if (outPos < outLen) out[outPos++] = (n >>> 16) & 0xff;
    if (outPos < outLen) out[outPos++] = (n >>> 8) & 0xff;
    if (outPos < outLen) out[outPos++] = n & 0xff;
  }
  return out;
}
