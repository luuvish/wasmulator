// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  BUTTON_BITS,
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  packInputFrame,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import {
  DEFAULT_SERVER_PORT,
  SERVER_AUDIO_HEADER_BYTES,
  SERVER_AUDIO_WATERMARK_BYTES,
  SERVER_BLOCK_READ_REQ_BYTES,
  SERVER_BLOCK_READ_RESP_HEADER_BYTES,
  SERVER_ENVELOPE_HEADER_BYTES,
  SERVER_FLAG_KEYFRAME,
  SERVER_FRAME_META_BYTES,
  SERVER_FRAME_META_FLAG_PERSISTENT_DIRTY,
  SERVER_FRAME_META_FLAG_REWIND_ACTIVE,
  SERVER_INPUT_PACKET_BYTES,
  SERVER_PROTOCOL_VERSION,
  SERVER_VIDEO_HEADER_BYTES,
  ServerAudioSampleFormat,
  ServerBlockReadStatus,
  ServerChannel,
  ServerGpuBackendCode,
  ServerJitMode,
  ServerMsgType,
  ServerVideoCodec,
  decodeAudioPacketToStereoFloat32,
  decodeBase64,
  decodeEnvelope,
  decodeServerMessage,
  encodeAudioPacket,
  encodeAudioWatermark,
  encodeAuthOk,
  encodeBase64,
  encodeBlockReadReq,
  encodeBlockReadResp,
  encodeControlReq,
  encodeControlResp,
  encodeError,
  encodeFrameMeta,
  encodeHello,
  encodeInputPacket,
  encodeVideoPacket,
  formatServerGpuBackend,
  formatServerJitBackend,
  formatServerVideoTier,
  type DecodedServerMessage,
  type ServerControlOp,
} from "../src/server/protocol.js";

function expectMsg<T extends ServerMsgType>(
  msg: DecodedServerMessage,
  expected: T,
): Extract<DecodedServerMessage, { type: T }> {
  assert.equal(msg.type, expected);
  return msg as Extract<DecodedServerMessage, { type: T }>;
}

test("LocalServerProtocol v1 Control JSON packets (Ch 0: Hello, AuthOk, Error, ControlReq, ControlResp) round-trip with exact envelope offsets", () => {
  assert.equal(SERVER_PROTOCOL_VERSION, 1);
  assert.equal(DEFAULT_SERVER_PORT, 17890);
  assert.equal(SERVER_ENVELOPE_HEADER_BYTES, 8);

  // 0x01 Hello
  const helloRaw = encodeHello({
    protocolVersion: 1,
    token: "pair-tok-128bit",
    clientName: "wasmulator-web",
    supportsWebCodecsH264: true,
    supportsWebCodecsAv1: false,
  });
  const helloDv = new DataView(helloRaw.buffer, helloRaw.byteOffset, 8);
  assert.equal(helloDv.getUint8(0), 0x01);
  assert.equal(helloDv.getUint8(1), 0x00);
  assert.equal(helloDv.getUint16(2, true), ServerChannel.Control);
  assert.equal(helloDv.getUint32(4, true), helloRaw.byteLength - 8);
  const helloDec = expectMsg(decodeServerMessage(helloRaw), ServerMsgType.Hello);
  assert.deepEqual(helloDec.payload, {
    protocolVersion: 1,
    token: "pair-tok-128bit",
    clientName: "wasmulator-web",
    supportsWebCodecsH264: true,
    supportsWebCodecsAv1: false,
  });

  // 0x02 AuthOk
  const authRaw = encodeAuthOk({
    protocolVersion: 1,
    sessionToken: "sess-ephemeral-xyz",
    hostKind: "rust-cli",
    gpuBackend: "wgpu-metal",
    jitBackend: "cranelift",
    availableSystems: ["nes", "nds", "psp", "psx"],
    rewindCapMb: 256,
    hasLocalLibrary: true,
  });
  assert.equal(authRaw[0], 0x02);
  const authDec = expectMsg(decodeServerMessage(authRaw), ServerMsgType.AuthOk);
  assert.deepEqual(authDec.payload, {
    protocolVersion: 1,
    sessionToken: "sess-ephemeral-xyz",
    hostKind: "rust-cli",
    gpuBackend: "wgpu-metal",
    jitBackend: "cranelift",
    availableSystems: ["nes", "nds", "psp", "psx"],
    rewindCapMb: 256,
    hasLocalLibrary: true,
  });

  // 0x03 Error
  const errRaw = encodeError({ code: "AUTH_FAILED", message: "Invalid one-time token" });
  assert.equal(errRaw[0], 0x03);
  const errDec = expectMsg(decodeServerMessage(errRaw), ServerMsgType.Error);
  assert.deepEqual(errDec.payload, { code: "AUTH_FAILED", message: "Invalid one-time token" });

  // 0x04 ControlReq across all 14 canonical operations
  const ops: readonly ServerControlOp[] = [
    "list_library",
    "load_system",
    "reset",
    "set_config",
    "save_state",
    "load_state",
    "sync_cheats",
    "rewind_op",
    "debug_rpc",
    "mount_firmware",
    "set_video_mode",
    "mount_drag_media",
    "eject_media",
    "ping",
  ];
  for (let i = 0; i < ops.length; i++) {
    const reqRaw = encodeControlReq({ reqId: i + 1, op: ops[i]!, params: { idx: i } });
    assert.equal(reqRaw[0], 0x04);
    const reqDec = expectMsg(decodeServerMessage(reqRaw), ServerMsgType.ControlReq);
    assert.equal(reqDec.payload.reqId, i + 1);
    assert.equal(reqDec.payload.op, ops[i]);
    assert.deepEqual(reqDec.payload.params, { idx: i });
  }

  // 0x05 ControlResp (ok + error variants)
  const respOkRaw = encodeControlResp({ reqId: 7, ok: true, result: { pong: true } });
  const respOkDec = expectMsg(decodeServerMessage(respOkRaw), ServerMsgType.ControlResp);
  assert.equal(respOkDec.payload.reqId, 7);
  assert.equal(respOkDec.payload.ok, true);
  assert.deepEqual(respOkDec.payload.result, { pong: true });

  const respErrRaw = encodeControlResp({ reqId: 8, ok: false, error: "Path escapes jail" });
  const respErrDec = expectMsg(decodeServerMessage(respErrRaw), ServerMsgType.ControlResp);
  assert.equal(respErrDec.payload.ok, false);
  assert.equal(respErrDec.payload.error, "Path escapes jail");
});

test("LocalServerProtocol v1 InputPacket (Ch 1, 0x10) enforces exact 140B LE wire layout", () => {
  assert.equal(SERVER_INPUT_PACKET_BYTES, 140);
  const frame = createEmptyInputFrame();
  frame.padButtons[0] = BUTTON_BITS.A | BUTTON_BITS.START;
  frame.padButtons[3] = BUTTON_BITS.R3 | BUTTON_BITS.MODE;
  frame.padAxes[0][0] = -12345;
  frame.padAxes[2][5] = 32767;
  frame.pointerX = 120;
  frame.pointerY = 88;
  frame.keyboardMatrix[7] = 0x5c;

  const packed = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(frame, packed);

  const clientTsUs = 0x0001_2345_6789_abcdn;
  const raw = encodeInputPacket({
    inputSeq: 0x11223344,
    clientTsUs,
    inputFrame: packed,
  });

  assert.equal(raw.byteLength, 8 + 140);
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  assert.equal(dv.getUint8(0), 0x10);
  assert.equal(dv.getUint8(1), 0x00);
  assert.equal(dv.getUint16(2, true), ServerChannel.Input);
  assert.equal(dv.getUint32(4, true), 140);
  // Payload offsets
  assert.equal(dv.getUint32(8 + 0, true), 0x11223344);
  assert.equal(dv.getBigUint64(8 + 4, true), clientTsUs);

  const dec = expectMsg(decodeServerMessage(raw), ServerMsgType.InputPacket);
  assert.equal(dec.payload.inputSeq, 0x11223344);
  assert.equal(dec.payload.clientTsUs, clientTsUs);
  assert.equal(dec.payload.inputFrame.byteLength, 128);
  const unpacked = unpackInputFrame(dec.payload.inputFrame);
  assert.equal(unpacked.padButtons[0], BUTTON_BITS.A | BUTTON_BITS.START);
  assert.equal(unpacked.padButtons[3], BUTTON_BITS.R3 | BUTTON_BITS.MODE);
  assert.equal(unpacked.padAxes[0][0], -12345);
  assert.equal(unpacked.padAxes[2][5], 32767);
  assert.equal(unpacked.keyboardMatrix[7], 0x5c);

  assert.throws(
    () => encodeInputPacket({ inputSeq: 1, clientTsUs: 0n, inputFrame: new Uint8Array(64) }),
    /exactly 128 bytes/,
  );
});

test("LocalServerProtocol v1 VideoPacket (Ch 2, 0x20) encodes exact 20B header, codecs 0..4, and keyframe flag", () => {
  assert.equal(SERVER_VIDEO_HEADER_BYTES, 20);
  const payload = new Uint8Array([0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0xe0, 0x1e]);
  const raw = encodeVideoPacket({
    frameSeq: 4200,
    displayId: 1,
    codec: ServerVideoCodec.H264AnnexB,
    width: 1920,
    height: 1080,
    tileSize: 32,
    tileCount: 0,
    uncompressedLen: 1920 * 1080 * 4,
    keyframe: true,
    payload,
  });

  assert.equal(raw.byteLength, 8 + 20 + payload.byteLength);
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  assert.equal(dv.getUint8(0), 0x20);
  assert.equal(dv.getUint8(1), SERVER_FLAG_KEYFRAME);
  assert.equal(dv.getUint16(2, true), ServerChannel.Video);
  assert.equal(dv.getUint32(4, true), 20 + payload.byteLength);
  assert.equal(dv.getUint32(8 + 0, true), 4200);
  assert.equal(dv.getUint8(8 + 4), 1);
  assert.equal(dv.getUint8(8 + 5), ServerVideoCodec.H264AnnexB);
  assert.equal(dv.getUint16(8 + 6, true), 1920);
  assert.equal(dv.getUint16(8 + 8, true), 1080);
  assert.equal(dv.getUint16(8 + 10, true), 32);
  assert.equal(dv.getUint32(8 + 12, true), 0);
  assert.equal(dv.getUint32(8 + 16, true), 1920 * 1080 * 4);

  const dec = expectMsg(decodeServerMessage(raw), ServerMsgType.VideoPacket);
  assert.equal(dec.payload.frameSeq, 4200);
  assert.equal(dec.payload.displayId, 1);
  assert.equal(dec.payload.codec, ServerVideoCodec.H264AnnexB);
  assert.equal(dec.payload.width, 1920);
  assert.equal(dec.payload.height, 1080);
  assert.equal(dec.payload.tileSize, 32);
  assert.equal(dec.payload.keyframe, true);
  assert.deepEqual(Array.from(dec.payload.payload), Array.from(payload));
});

test("LocalServerProtocol v1 AudioPacket (Ch 3, 0x30) & AudioWatermark (0x31) match exact offsets and PCM conversion", () => {
  assert.equal(SERVER_AUDIO_HEADER_BYTES, 12);
  assert.equal(SERVER_AUDIO_WATERMARK_BYTES, 8);

  // f32 LE stereo AudioPacket
  const f32Pcm = new Uint8Array(4 * 2 * 4); // 4 stereo frames
  const f32Dv = new DataView(f32Pcm.buffer);
  const expectedSamples = [0.25, -0.5, 0.75, -1.0, 0.0, 0.125, -0.25, 0.5];
  expectedSamples.forEach((v, idx) => f32Dv.setFloat32(idx * 4, v, true));

  const f32Raw = encodeAudioPacket({
    frameSeq: 77,
    sampleRate: 48000,
    channels: 2,
    sampleFormat: ServerAudioSampleFormat.F32Le,
    sampleFrames: 4,
    pcmBytes: f32Pcm,
  });
  const dv = new DataView(f32Raw.buffer, f32Raw.byteOffset, f32Raw.byteLength);
  assert.equal(dv.getUint8(0), 0x30);
  assert.equal(dv.getUint16(2, true), ServerChannel.Audio);
  assert.equal(dv.getUint32(4, true), 12 + 32);
  assert.equal(dv.getUint32(8 + 0, true), 77);
  assert.equal(dv.getUint32(8 + 4, true), 48000);
  assert.equal(dv.getUint8(8 + 8), 2);
  assert.equal(dv.getUint8(8 + 9), ServerAudioSampleFormat.F32Le);
  assert.equal(dv.getUint16(8 + 10, true), 4);

  const f32Dec = expectMsg(decodeServerMessage(f32Raw), ServerMsgType.AudioPacket);
  const stereoF32 = decodeAudioPacketToStereoFloat32(f32Dec.payload);
  assert.equal(stereoF32.length, 8);
  for (let i = 0; i < expectedSamples.length; i++) {
    assert.ok(Math.abs(stereoF32[i]! - expectedSamples[i]!) < 1e-6);
  }

  // i16 LE mono AudioPacket -> expanded to stereo Float32
  const i16Pcm = new Uint8Array(2 * 1 * 2);
  const i16Dv = new DataView(i16Pcm.buffer);
  i16Dv.setInt16(0, 16384, true); // +0.5
  i16Dv.setInt16(2, -32768, true); // -1.0
  const i16Raw = encodeAudioPacket({
    frameSeq: 78,
    sampleRate: 48000,
    channels: 1,
    sampleFormat: ServerAudioSampleFormat.I16Le,
    sampleFrames: 2,
    pcmBytes: i16Pcm,
  });
  const i16Dec = expectMsg(decodeServerMessage(i16Raw), ServerMsgType.AudioPacket);
  const monoToStereo = decodeAudioPacketToStereoFloat32(i16Dec.payload);
  assert.deepEqual(Array.from(monoToStereo), [0.5, 0.5, -1.0, -1.0]);

  // 0x31 AudioWatermark (8B)
  const wmRaw = encodeAudioWatermark({ bufferedFrames: 2048, capacityFrames: 8192 });
  assert.equal(wmRaw.byteLength, 16);
  const wmDv = new DataView(wmRaw.buffer, wmRaw.byteOffset, 16);
  assert.equal(wmDv.getUint8(0), 0x31);
  assert.equal(wmDv.getUint16(2, true), ServerChannel.Audio);
  assert.equal(wmDv.getUint32(4, true), 8);
  assert.equal(wmDv.getUint32(8, true), 2048);
  assert.equal(wmDv.getUint32(12, true), 8192);
  const wmDec = expectMsg(decodeServerMessage(wmRaw), ServerMsgType.AudioWatermark);
  assert.deepEqual(wmDec.payload, { bufferedFrames: 2048, capacityFrames: 8192 });
});

test("LocalServerProtocol v1 BlockIO (Ch 4: 0x40 BlockReadReq 20B & 0x41 BlockReadResp 9B+data) & FrameMeta (Ch 5: 0x50 48B)", () => {
  assert.equal(SERVER_BLOCK_READ_REQ_BYTES, 20);
  assert.equal(SERVER_BLOCK_READ_RESP_HEADER_BYTES, 9);
  assert.equal(SERVER_FRAME_META_BYTES, 48);

  // 0x40 BlockReadReq (>4 GiB u64 offset)
  const offset = 0x0000_0001_2800_0000n; // 4.625 GiB
  const reqRaw = encodeBlockReadReq({ reqId: 901, slotId: 2, offset, length: 65536 });
  assert.equal(reqRaw.byteLength, 8 + 20);
  const reqDv = new DataView(reqRaw.buffer, reqRaw.byteOffset, reqRaw.byteLength);
  assert.equal(reqDv.getUint8(0), 0x40);
  assert.equal(reqDv.getUint16(2, true), ServerChannel.BlockIO);
  assert.equal(reqDv.getUint32(4, true), 20);
  assert.equal(reqDv.getUint32(8 + 0, true), 901);
  assert.equal(reqDv.getUint8(8 + 4), 2);
  assert.equal(reqDv.getUint8(8 + 5), 0);
  assert.equal(reqDv.getUint8(8 + 6), 0);
  assert.equal(reqDv.getUint8(8 + 7), 0);
  assert.equal(reqDv.getBigUint64(8 + 8, true), offset);
  assert.equal(reqDv.getUint32(8 + 16, true), 65536);

  const reqDec = expectMsg(decodeServerMessage(reqRaw), ServerMsgType.BlockReadReq);
  assert.deepEqual(reqDec.payload, { reqId: 901, slotId: 2, offset, length: 65536 });

  // 0x41 BlockReadResp
  const chunk = new Uint8Array([0xde, 0xad, 0xbe, 0xef, 0x42]);
  const respRaw = encodeBlockReadResp({
    reqId: 901,
    status: ServerBlockReadStatus.Ok,
    data: chunk,
  });
  assert.equal(respRaw.byteLength, 8 + 9 + 5);
  const respDv = new DataView(respRaw.buffer, respRaw.byteOffset, respRaw.byteLength);
  assert.equal(respDv.getUint8(0), 0x41);
  assert.equal(respDv.getUint16(2, true), ServerChannel.BlockIO);
  assert.equal(respDv.getUint32(4, true), 14);
  assert.equal(respDv.getUint32(8 + 0, true), 901);
  assert.equal(respDv.getUint8(8 + 4), ServerBlockReadStatus.Ok);
  assert.equal(respDv.getUint32(8 + 5, true), 5);
  const respDec = expectMsg(decodeServerMessage(respRaw), ServerMsgType.BlockReadResp);
  assert.equal(respDec.payload.reqId, 901);
  assert.equal(respDec.payload.status, ServerBlockReadStatus.Ok);
  assert.deepEqual(Array.from(respDec.payload.data), [0xde, 0xad, 0xbe, 0xef, 0x42]);

  // 0x50 FrameMeta (exact 48B)
  const metaRaw = encodeFrameMeta({
    frameSeq: 12345,
    rumble: [
      [10, 20],
      [30, 40],
      [50, 60],
      [255, 128],
    ],
    coreMs: 2.5,
    gpuMs: 1.25,
    encodeMs: 0.375,
    jitMode: ServerJitMode.Cranelift,
    videoTier: ServerVideoCodec.Lz4DirtyTiles,
    gpuBackend: ServerGpuBackendCode.Metal,
    flags: SERVER_FRAME_META_FLAG_PERSISTENT_DIRTY | SERVER_FRAME_META_FLAG_REWIND_ACTIVE,
    persistentDirty: true,
    rewindActive: true,
    rewindUsedKiB: 32768,
    rewindCapKiB: 262144,
    rewindFrames: 600,
    cyclesExecuted: 0x0000_0005_0000_1234n,
  });

  assert.equal(metaRaw.byteLength, 8 + 48);
  const mDv = new DataView(metaRaw.buffer, metaRaw.byteOffset, metaRaw.byteLength);
  assert.equal(mDv.getUint8(0), 0x50);
  assert.equal(mDv.getUint16(2, true), ServerChannel.Telemetry);
  assert.equal(mDv.getUint32(4, true), 48);
  assert.equal(mDv.getUint32(8 + 0, true), 12345);
  assert.equal(mDv.getUint8(8 + 4), 10);
  assert.equal(mDv.getUint8(8 + 5), 20);
  assert.equal(mDv.getUint8(8 + 10), 255);
  assert.equal(mDv.getUint8(8 + 11), 128);
  assert.equal(mDv.getFloat32(8 + 12, true), 2.5);
  assert.equal(mDv.getFloat32(8 + 16, true), 1.25);
  assert.equal(mDv.getFloat32(8 + 20, true), 0.375);
  assert.equal(mDv.getUint8(8 + 24), ServerJitMode.Cranelift);
  assert.equal(mDv.getUint8(8 + 25), ServerVideoCodec.Lz4DirtyTiles);
  assert.equal(mDv.getUint8(8 + 26), ServerGpuBackendCode.Metal);
  assert.equal(mDv.getUint8(8 + 27), 0x03);
  assert.equal(mDv.getUint32(8 + 28, true), 32768);
  assert.equal(mDv.getUint32(8 + 32, true), 262144);
  assert.equal(mDv.getUint32(8 + 36, true), 600);
  assert.equal(mDv.getBigUint64(8 + 40, true), 0x0000_0005_0000_1234n);

  const metaDec = expectMsg(decodeServerMessage(metaRaw), ServerMsgType.FrameMeta);
  assert.equal(metaDec.payload.frameSeq, 12345);
  assert.deepEqual(metaDec.payload.rumble, [
    [10, 20],
    [30, 40],
    [50, 60],
    [255, 128],
  ]);
  assert.equal(metaDec.payload.coreMs, 2.5);
  assert.equal(metaDec.payload.gpuMs, 1.25);
  assert.equal(metaDec.payload.encodeMs, 0.375);
  assert.equal(metaDec.payload.jitMode, ServerJitMode.Cranelift);
  assert.equal(metaDec.payload.videoTier, ServerVideoCodec.Lz4DirtyTiles);
  assert.equal(metaDec.payload.gpuBackend, ServerGpuBackendCode.Metal);
  assert.equal(metaDec.payload.persistentDirty, true);
  assert.equal(metaDec.payload.rewindActive, true);
  assert.equal(metaDec.payload.rewindUsedKiB, 32768);
  assert.equal(metaDec.payload.rewindCapKiB, 262144);
  assert.equal(metaDec.payload.rewindFrames, 600);
  assert.equal(metaDec.payload.cyclesExecuted, 0x0000_0005_0000_1234n);

  // Label formatters
  assert.equal(formatServerGpuBackend("wgpu-metal"), "Host wgpu (Metal)");
  assert.equal(formatServerGpuBackend(ServerGpuBackendCode.Vulkan), "Host wgpu (Vulkan)");
  assert.equal(formatServerGpuBackend(ServerGpuBackendCode.Dx12), "Host wgpu (DX12)");
  assert.equal(formatServerJitBackend("cranelift"), "Cranelift");
  assert.equal(formatServerJitBackend(ServerJitMode.Ir), "IR");
  assert.equal(formatServerVideoTier(ServerVideoCodec.Lz4DirtyTiles), "Local Server [Raw/LZ4]");
  assert.equal(formatServerVideoTier(ServerVideoCodec.H264AnnexB), "Local Server [WebCodecs]");
});

test("LocalServerProtocol v1 rejects truncated, mismatched, unknown, or malformed packets strictly", () => {
  // Truncated envelope (< 8B)
  assert.throws(() => decodeEnvelope(new Uint8Array(7)), /Truncated/);

  // Payload length mismatch (header says 10, only 4 provided)
  const badLen = new Uint8Array(12);
  badLen[0] = ServerMsgType.AudioWatermark;
  new DataView(badLen.buffer).setUint16(2, ServerChannel.Audio, true);
  new DataView(badLen.buffer).setUint32(4, 10, true);
  assert.throws(() => decodeServerMessage(badLen), /length mismatch/);

  // Wrong channel for msg_type
  const wrongChan = encodeAudioWatermark({ bufferedFrames: 1, capacityFrames: 2 });
  new DataView(wrongChan.buffer).setUint16(2, ServerChannel.Video, true);
  assert.throws(() => decodeServerMessage(wrongChan), /channel mismatch/);

  // Unknown msg_type
  const badType = new Uint8Array(8);
  badType[0] = 0xfe;
  assert.throws(() => decodeServerMessage(badType), /Unknown LocalServerProtocol msg_type/);

  // Invalid UTF-8 in Control JSON
  const badUtf8 = new Uint8Array(10);
  badUtf8[0] = ServerMsgType.Hello;
  new DataView(badUtf8.buffer).setUint16(2, ServerChannel.Control, true);
  new DataView(badUtf8.buffer).setUint32(4, 2, true);
  badUtf8[8] = 0xff;
  badUtf8[9] = 0xfe;
  assert.throws(() => decodeServerMessage(badUtf8), /Invalid UTF-8/);

  // BlockReadResp header data_len mismatch
  const badResp = encodeBlockReadResp({
    reqId: 1,
    status: ServerBlockReadStatus.Ok,
    data: new Uint8Array([1, 2, 3]),
  });
  new DataView(badResp.buffer).setUint32(8 + 5, 99, true);
  assert.throws(() => decodeServerMessage(badResp), /data_len mismatch/);

  // Base64 round-trip across 0, 1, 2, 3, and 257 byte lengths
  for (const len of [0, 1, 2, 3, 4, 17, 257]) {
    const src = new Uint8Array(len);
    for (let i = 0; i < len; i++) src[i] = (i * 37 + 11) & 0xff;
    const b64 = encodeBase64(src);
    const out = decodeBase64(b64);
    assert.deepEqual(Array.from(out), Array.from(src));
  }
});

test("apps/web/package.json maintains zero external runtime dependencies", () => {
  const pkg = JSON.parse(readFileSync(resolve(process.cwd(), "package.json"), "utf8")) as {
    dependencies?: Record<string, string>;
  };
  assert.deepEqual(pkg.dependencies ?? {}, {});
});
