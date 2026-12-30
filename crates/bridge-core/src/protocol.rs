// SPDX-License-Identifier: MIT
//! Canonical `BridgeProtocol v1` binary & JSON wire codec.
//!
//! Layout matches `docs/architecture/06-local-native-bridge.md` Section 3 and
//! `apps/web/src/bridge/protocol.ts` bit-for-bit:
//! - 8-byte little-endian envelope header (`msg_type`, `flags`, `channel`, `payload_len`)
//! - Channel 0: UTF-8 JSON control/handshake packets (`0x01..=0x05`)
//! - Channel 1: Exact 140-byte `InputPacket` (`0x10`, wrapping canonical 128B `InputFrame`)
//! - Channel 2: 20-byte header + Adaptive `VideoPacket` (`0x20`)
//! - Channel 3: 12-byte header + PCM `AudioPacket` (`0x30`) & 8-byte `AudioWatermark` (`0x31`)
//! - Channel 4: 20-byte `BlockReadReq` (`0x40`) & 9-byte header + data `BlockReadResp` (`0x41`)
//! - Channel 5: Exact 48-byte `FrameMeta` (`0x50`)

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InputFrame, INPUT_FRAME_BYTES};

use crate::error::BridgeError;
use crate::BRIDGE_PROTOCOL_VERSION;

/// Exact byte length of the little-endian wire envelope header.
pub const ENVELOPE_HEADER_LEN: usize = 8;

/// Envelope flag bit 0: video packet is a keyframe / IDR frame (for H.264 / AV1 codecs).
pub const ENVELOPE_FLAG_KEYFRAME: u8 = 1 << 0;

/// Exact payload length of `InputPacket` (`u32 + u64 + 128B InputFrame`).
pub const INPUT_PACKET_LEN: usize = 4 + 8 + INPUT_FRAME_BYTES;

/// Exact header length of `VideoPacket` before the codec payload.
pub const VIDEO_PACKET_HEADER_LEN: usize = 20;

/// Exact header length of a single dirty tile record (`u16 x, u16 y, u16 w, u16 h`).
pub const VIDEO_TILE_HEADER_LEN: usize = 8;

/// Default dirty-tile edge dimension in pixels for Tier A tile codecs (`32×32`).
pub const VIDEO_TILE_SIZE: u16 = 32;

/// Exact header length of `AudioPacket` before interleaved PCM bytes.
pub const AUDIO_PACKET_HEADER_LEN: usize = 12;

/// Exact payload length of `AudioWatermark`.
pub const AUDIO_WATERMARK_LEN: usize = 8;

/// Exact payload length of `BlockReadReq`.
pub const BLOCK_READ_REQ_LEN: usize = 20;

/// Exact header length of `BlockReadResp` before data bytes.
pub const BLOCK_READ_RESP_HEADER_LEN: usize = 9;

/// Exact payload length of `FrameMeta`.
pub const FRAME_META_LEN: usize = 48;

/// `FrameMeta::flags` bit 0: persistent SRAM / save backing has unflushed writes.
pub const FRAME_META_FLAG_PERSISTENT_DIRTY: u8 = 1 << 0;

/// `FrameMeta::flags` bit 1: rewind ring buffer is active.
pub const FRAME_META_FLAG_REWIND_ACTIVE: u8 = 1 << 1;

/// Multiplexed wire channel IDs (`u16 LE` at envelope offset `2..4`).
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Channel {
    Control = 0,
    Input = 1,
    Video = 2,
    Audio = 3,
    BlockIo = 4,
    Telemetry = 5,
}

impl Channel {
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Control),
            1 => Some(Self::Input),
            2 => Some(Self::Video),
            3 => Some(Self::Audio),
            4 => Some(Self::BlockIo),
            5 => Some(Self::Telemetry),
            _ => None,
        }
    }
}

/// Canonical `BridgeProtocol v1` message type discriminants (`u8` at envelope offset `0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MsgType {
    Hello = 0x01,
    AuthOk = 0x02,
    Error = 0x03,
    ControlReq = 0x04,
    ControlResp = 0x05,
    InputPacket = 0x10,
    VideoPacket = 0x20,
    AudioPacket = 0x30,
    AudioWatermark = 0x31,
    BlockReadReq = 0x40,
    BlockReadResp = 0x41,
    FrameMeta = 0x50,
}

impl MsgType {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0x01 => Some(Self::Hello),
            0x02 => Some(Self::AuthOk),
            0x03 => Some(Self::Error),
            0x04 => Some(Self::ControlReq),
            0x05 => Some(Self::ControlResp),
            0x10 => Some(Self::InputPacket),
            0x20 => Some(Self::VideoPacket),
            0x30 => Some(Self::AudioPacket),
            0x31 => Some(Self::AudioWatermark),
            0x40 => Some(Self::BlockReadReq),
            0x41 => Some(Self::BlockReadResp),
            0x50 => Some(Self::FrameMeta),
            _ => None,
        }
    }

    /// Canonical channel associated with each message type.
    #[inline]
    pub const fn channel(self) -> Channel {
        match self {
            Self::Hello | Self::AuthOk | Self::Error | Self::ControlReq | Self::ControlResp => {
                Channel::Control
            }
            Self::InputPacket => Channel::Input,
            Self::VideoPacket => Channel::Video,
            Self::AudioPacket | Self::AudioWatermark => Channel::Audio,
            Self::BlockReadReq | Self::BlockReadResp => Channel::BlockIo,
            Self::FrameMeta => Channel::Telemetry,
        }
    }
}

/// Decoded 8-byte little-endian envelope header.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EnvelopeHeader {
    pub msg_type: MsgType,
    pub flags: u8,
    pub channel: Channel,
    pub payload_len: u32,
}

impl EnvelopeHeader {
    pub fn to_bytes(self) -> [u8; ENVELOPE_HEADER_LEN] {
        let mut out = [0u8; ENVELOPE_HEADER_LEN];
        out[0] = self.msg_type as u8;
        out[1] = self.flags;
        out[2..4].copy_from_slice(&(self.channel as u16).to_le_bytes());
        out[4..8].copy_from_slice(&self.payload_len.to_le_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, BridgeError> {
        if raw.len() < ENVELOPE_HEADER_LEN {
            return Err(BridgeError::Protocol(format!(
                "envelope header truncated: {} < {ENVELOPE_HEADER_LEN}",
                raw.len()
            )));
        }
        let msg_type = MsgType::from_u8(raw[0])
            .ok_or_else(|| BridgeError::Protocol(format!("unknown msg_type 0x{:02X}", raw[0])))?;
        let flags = raw[1];
        let raw_ch = u16::from_le_bytes([raw[2], raw[3]]);
        let channel = Channel::from_u16(raw_ch)
            .ok_or_else(|| BridgeError::Protocol(format!("unknown channel {raw_ch}")))?;
        let payload_len = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        Ok(Self {
            msg_type,
            flags,
            channel,
            payload_len,
        })
    }
}

/// Encodes a single `BridgeProtocol v1` binary frame (`8B header + payload`).
pub fn encode_envelope(
    msg_type: MsgType,
    flags: u8,
    channel: Channel,
    payload: &[u8],
) -> Result<Vec<u8>, BridgeError> {
    let payload_len = u32::try_from(payload.len())
        .map_err(|_| BridgeError::Protocol(format!("payload too large: {} bytes", payload.len())))?;
    let header = EnvelopeHeader {
        msg_type,
        flags,
        channel,
        payload_len,
    };
    let mut out = Vec::with_capacity(ENVELOPE_HEADER_LEN + payload.len());
    out.extend_from_slice(&header.to_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Decodes a single `BridgeProtocol v1` binary frame, returning `(header, payload_slice)`.
pub fn decode_envelope(raw: &[u8]) -> Result<(EnvelopeHeader, &[u8]), BridgeError> {
    let header = EnvelopeHeader::from_bytes(raw)?;
    let expected_total = ENVELOPE_HEADER_LEN
        .checked_add(header.payload_len as usize)
        .ok_or_else(|| BridgeError::Protocol(String::from("envelope payload_len overflow")))?;
    if raw.len() != expected_total {
        return Err(BridgeError::Protocol(format!(
            "envelope length mismatch: got {} bytes, expected {expected_total} (payload_len={})",
            raw.len(),
            header.payload_len
        )));
    }
    Ok((header, &raw[ENVELOPE_HEADER_LEN..]))
}

/// Identifies which official bridge host binary is serving the connection.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HostKind {
    #[default]
    #[serde(rename = "rust-cli")]
    RustCli,
    #[serde(rename = "napi-node")]
    NapiNode,
}

impl HostKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RustCli => "rust-cli",
            Self::NapiNode => "napi-node",
        }
    }
}

/// Host GPU backend identifier shared between `AuthOk` JSON and `FrameMeta.gpu_backend`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuBackendKind {
    #[default]
    #[serde(rename = "software-fallback")]
    SoftwareFallback = 0,
    #[serde(rename = "wgpu-metal")]
    WgpuMetal = 1,
    #[serde(rename = "wgpu-vulkan")]
    WgpuVulkan = 2,
    #[serde(rename = "wgpu-dx12")]
    WgpuDx12 = 3,
}

impl GpuBackendKind {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::SoftwareFallback),
            1 => Some(Self::WgpuMetal),
            2 => Some(Self::WgpuVulkan),
            3 => Some(Self::WgpuDx12),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SoftwareFallback => "software-fallback",
            Self::WgpuMetal => "wgpu-metal",
            Self::WgpuVulkan => "wgpu-vulkan",
            Self::WgpuDx12 => "wgpu-dx12",
        }
    }
}

/// Host CPU execution backend reported in `AuthOk`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JitBackendKind {
    #[serde(rename = "cranelift")]
    Cranelift,
    #[default]
    #[serde(rename = "ir-interpreter")]
    IrInterpreter,
}

impl JitBackendKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cranelift => "cranelift",
            Self::IrInterpreter => "ir-interpreter",
        }
    }

    #[inline]
    pub const fn to_frame_meta_jit_mode(self) -> JitMode {
        match self {
            Self::Cranelift => JitMode::Cranelift,
            Self::IrInterpreter => JitMode::Ir,
        }
    }
}

/// Per-frame CPU JIT mode discriminant in `FrameMeta` (`offset 24`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum JitMode {
    #[default]
    Ir = 0,
    WasmJit = 1,
    Cranelift = 2,
}

impl JitMode {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Ir),
            1 => Some(Self::WasmJit),
            2 => Some(Self::Cranelift),
            _ => None,
        }
    }
}

/// Channel 0 (`0x01`): Initial client authentication handshake payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelloPayload {
    #[serde(rename = "protocolVersion")]
    pub protocol_version: u8,
    pub token: String,
    #[serde(rename = "clientName", default)]
    pub client_name: String,
    #[serde(rename = "supportsWebCodecsH264", default)]
    pub supports_web_codecs_h264: bool,
    #[serde(rename = "supportsWebCodecsAv1", default)]
    pub supports_web_codecs_av1: bool,
}

impl Default for HelloPayload {
    fn default() -> Self {
        Self {
            protocol_version: BRIDGE_PROTOCOL_VERSION,
            token: String::new(),
            client_name: String::from("wasmulator-web"),
            supports_web_codecs_h264: false,
            supports_web_codecs_av1: false,
        }
    }
}

/// Channel 0 (`0x02`): Bridge authentication acceptance & capability advertisement payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthOkPayload {
    #[serde(rename = "protocolVersion")]
    pub protocol_version: u8,
    #[serde(rename = "sessionToken")]
    pub session_token: String,
    #[serde(rename = "hostKind")]
    pub host_kind: HostKind,
    #[serde(rename = "gpuBackend")]
    pub gpu_backend: GpuBackendKind,
    #[serde(rename = "jitBackend")]
    pub jit_backend: JitBackendKind,
    #[serde(rename = "availableSystems")]
    pub available_systems: Vec<String>,
    #[serde(rename = "rewindCapMb")]
    pub rewind_cap_mb: u32,
    #[serde(rename = "hasLocalLibrary")]
    pub has_local_library: bool,
}

/// Channel 0 (`0x03`): Protocol or session error notification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorPayload {
    pub code: String,
    pub message: String,
}

/// Canonical `ControlReq::op` operations defined by `BridgeProtocol v1`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlOp {
    ListLibrary,
    LoadSystem,
    Reset,
    SetConfig,
    SaveState,
    LoadState,
    SyncCheats,
    RewindOp,
    DebugRpc,
    MountFirmware,
    SetVideoMode,
    MountDragMedia,
    EjectMedia,
    Ping,
}

impl ControlOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ListLibrary => "list_library",
            Self::LoadSystem => "load_system",
            Self::Reset => "reset",
            Self::SetConfig => "set_config",
            Self::SaveState => "save_state",
            Self::LoadState => "load_state",
            Self::SyncCheats => "sync_cheats",
            Self::RewindOp => "rewind_op",
            Self::DebugRpc => "debug_rpc",
            Self::MountFirmware => "mount_firmware",
            Self::SetVideoMode => "set_video_mode",
            Self::MountDragMedia => "mount_drag_media",
            Self::EjectMedia => "eject_media",
            Self::Ping => "ping",
        }
    }

    pub fn from_op_str(raw: &str) -> Option<Self> {
        match raw {
            "list_library" => Some(Self::ListLibrary),
            "load_system" => Some(Self::LoadSystem),
            "reset" => Some(Self::Reset),
            "set_config" => Some(Self::SetConfig),
            "save_state" => Some(Self::SaveState),
            "load_state" => Some(Self::LoadState),
            "sync_cheats" => Some(Self::SyncCheats),
            "rewind_op" => Some(Self::RewindOp),
            "debug_rpc" => Some(Self::DebugRpc),
            "mount_firmware" => Some(Self::MountFirmware),
            "set_video_mode" => Some(Self::SetVideoMode),
            "mount_drag_media" => Some(Self::MountDragMedia),
            "eject_media" => Some(Self::EjectMedia),
            "ping" => Some(Self::Ping),
            _ => None,
        }
    }
}

/// Channel 0 (`0x04`): Client → Bridge RPC control request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ControlReqPayload {
    #[serde(rename = "reqId")]
    pub req_id: u32,
    pub op: String,
    #[serde(default)]
    pub params: serde_json::Value,
}

impl ControlReqPayload {
    pub fn new(req_id: u32, op: ControlOp, params: serde_json::Value) -> Self {
        Self {
            req_id,
            op: op.as_str().to_string(),
            params,
        }
    }

    pub fn parsed_op(&self) -> Option<ControlOp> {
        ControlOp::from_op_str(&self.op)
    }
}

/// Channel 0 (`0x05`): Bridge → Client RPC control response.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ControlRespPayload {
    #[serde(rename = "reqId")]
    pub req_id: u32,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl ControlRespPayload {
    pub fn ok(req_id: u32, result: serde_json::Value) -> Self {
        Self {
            req_id,
            ok: true,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(req_id: u32, error: impl Into<String>) -> Self {
        Self {
            req_id,
            ok: false,
            result: None,
            error: Some(error.into()),
        }
    }
}

/// Channel 1 (`0x10`): Exact 140-byte input frame packet.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InputPacket {
    pub input_seq: u32,
    pub client_ts_us: u64,
    pub frame: InputFrame,
}

impl InputPacket {
    pub fn to_bytes(&self) -> [u8; INPUT_PACKET_LEN] {
        let mut out = [0u8; INPUT_PACKET_LEN];
        out[0..4].copy_from_slice(&self.input_seq.to_le_bytes());
        out[4..12].copy_from_slice(&self.client_ts_us.to_le_bytes());
        out[12..140].copy_from_slice(&self.frame.to_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, BridgeError> {
        if raw.len() != INPUT_PACKET_LEN {
            return Err(BridgeError::Protocol(format!(
                "InputPacket must be exactly {INPUT_PACKET_LEN} bytes, got {}",
                raw.len()
            )));
        }
        let input_seq = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let client_ts_us = u64::from_le_bytes([
            raw[4], raw[5], raw[6], raw[7], raw[8], raw[9], raw[10], raw[11],
        ]);
        let frame_arr: &[u8; INPUT_FRAME_BYTES] = raw[12..140]
            .try_into()
            .map_err(|_| BridgeError::Protocol(String::from("InputFrame slice error")))?;
        let frame = InputFrame::from_bytes(frame_arr);
        Ok(Self {
            input_seq,
            client_ts_us,
            frame,
        })
    }
}

/// Video transport codec discriminant (`VideoPacket` offset `5` and `FrameMeta.video_tier`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VideoCodec {
    #[default]
    RawRgba = 0,
    RawDirtyTiles = 1,
    Lz4DirtyTiles = 2,
    H264AnnexB = 3,
    Av1Obu = 4,
}

impl VideoCodec {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::RawRgba),
            1 => Some(Self::RawDirtyTiles),
            2 => Some(Self::Lz4DirtyTiles),
            3 => Some(Self::H264AnnexB),
            4 => Some(Self::Av1Obu),
            _ => None,
        }
    }
}

/// 20-byte header preceding every `VideoPacket` payload.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VideoPacketHeader {
    pub frame_seq: u32,
    pub display_id: u8,
    pub codec: VideoCodec,
    pub width: u16,
    pub height: u16,
    pub tile_size: u16,
    pub tile_count: u32,
    pub uncompressed_len: u32,
}

impl VideoPacketHeader {
    pub fn to_bytes(self) -> [u8; VIDEO_PACKET_HEADER_LEN] {
        let mut out = [0u8; VIDEO_PACKET_HEADER_LEN];
        out[0..4].copy_from_slice(&self.frame_seq.to_le_bytes());
        out[4] = self.display_id;
        out[5] = self.codec as u8;
        out[6..8].copy_from_slice(&self.width.to_le_bytes());
        out[8..10].copy_from_slice(&self.height.to_le_bytes());
        out[10..12].copy_from_slice(&self.tile_size.to_le_bytes());
        out[12..16].copy_from_slice(&self.tile_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.uncompressed_len.to_le_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, BridgeError> {
        if raw.len() < VIDEO_PACKET_HEADER_LEN {
            return Err(BridgeError::Protocol(format!(
                "VideoPacketHeader truncated: {} < {VIDEO_PACKET_HEADER_LEN}",
                raw.len()
            )));
        }
        let codec = VideoCodec::from_u8(raw[5])
            .ok_or_else(|| BridgeError::Protocol(format!("unknown VideoCodec {}", raw[5])))?;
        Ok(Self {
            frame_seq: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            display_id: raw[4],
            codec,
            width: u16::from_le_bytes([raw[6], raw[7]]),
            height: u16::from_le_bytes([raw[8], raw[9]]),
            tile_size: u16::from_le_bytes([raw[10], raw[11]]),
            tile_count: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            uncompressed_len: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
        })
    }
}

/// Channel 2 (`0x20`): Adaptive video frame packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoPacket {
    pub header: VideoPacketHeader,
    pub is_keyframe: bool,
    pub payload: Vec<u8>,
}

impl VideoPacket {
    pub fn encode_body(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(VIDEO_PACKET_HEADER_LEN + self.payload.len());
        out.extend_from_slice(&self.header.to_bytes());
        out.extend_from_slice(&self.payload);
        out
    }

    pub fn decode_body(raw: &[u8], envelope_flags: u8) -> Result<Self, BridgeError> {
        let header = VideoPacketHeader::from_bytes(raw)?;
        let payload = raw[VIDEO_PACKET_HEADER_LEN..].to_vec();
        Ok(Self {
            header,
            is_keyframe: (envelope_flags & ENVELOPE_FLAG_KEYFRAME) != 0,
            payload,
        })
    }
}

/// Single decoded dirty-tile record inside `RawDirtyTiles` or decompressed `Lz4DirtyTiles`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirtyTileRecord {
    pub tile_x: u16,
    pub tile_y: u16,
    pub tile_w: u16,
    pub tile_h: u16,
    pub rgba: Vec<u8>,
}

/// Encodes a slice of dirty-tile records into the canonical byte stream:
/// `u16 tile_x | u16 tile_y | u16 tile_w | u16 tile_h | [tile_w * tile_h * 4 RGBA]`.
pub fn encode_tile_records(tiles: &[DirtyTileRecord]) -> Result<Vec<u8>, BridgeError> {
    let mut total = 0usize;
    for tile in tiles {
        let expected = tile.tile_w as usize * tile.tile_h as usize * 4;
        if tile.rgba.len() != expected {
            return Err(BridgeError::Protocol(format!(
                "tile ({},{}) {}x{} has {} bytes, expected {expected}",
                tile.tile_x,
                tile.tile_y,
                tile.tile_w,
                tile.tile_h,
                tile.rgba.len()
            )));
        }
        total = total
            .checked_add(VIDEO_TILE_HEADER_LEN + expected)
            .ok_or_else(|| BridgeError::Protocol(String::from("tile stream size overflow")))?;
    }
    let mut out = Vec::with_capacity(total);
    for tile in tiles {
        out.extend_from_slice(&tile.tile_x.to_le_bytes());
        out.extend_from_slice(&tile.tile_y.to_le_bytes());
        out.extend_from_slice(&tile.tile_w.to_le_bytes());
        out.extend_from_slice(&tile.tile_h.to_le_bytes());
        out.extend_from_slice(&tile.rgba);
    }
    Ok(out)
}

/// Decodes `tile_count` dirty-tile records from an uncompressed tile stream.
pub fn decode_tile_records(
    raw: &[u8],
    tile_count: u32,
) -> Result<Vec<DirtyTileRecord>, BridgeError> {
    let mut tiles = Vec::with_capacity(tile_count.min(4096) as usize);
    let mut cursor = 0usize;
    for idx in 0..tile_count {
        if cursor + VIDEO_TILE_HEADER_LEN > raw.len() {
            return Err(BridgeError::Protocol(format!(
                "dirty tile #{idx} header truncated at offset {cursor}"
            )));
        }
        let tile_x = u16::from_le_bytes([raw[cursor], raw[cursor + 1]]);
        let tile_y = u16::from_le_bytes([raw[cursor + 2], raw[cursor + 3]]);
        let tile_w = u16::from_le_bytes([raw[cursor + 4], raw[cursor + 5]]);
        let tile_h = u16::from_le_bytes([raw[cursor + 6], raw[cursor + 7]]);
        cursor += VIDEO_TILE_HEADER_LEN;
        let pixel_bytes = (tile_w as usize)
            .checked_mul(tile_h as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| BridgeError::Protocol(String::from("tile pixel size overflow")))?;
        let end = cursor
            .checked_add(pixel_bytes)
            .ok_or_else(|| BridgeError::Protocol(String::from("tile end offset overflow")))?;
        if end > raw.len() {
            return Err(BridgeError::Protocol(format!(
                "dirty tile #{idx} payload truncated: needed {pixel_bytes} bytes at {cursor}, len={}",
                raw.len()
            )));
        }
        tiles.push(DirtyTileRecord {
            tile_x,
            tile_y,
            tile_w,
            tile_h,
            rgba: raw[cursor..end].to_vec(),
        });
        cursor = end;
    }
    if cursor != raw.len() {
        return Err(BridgeError::Protocol(format!(
            "trailing {} bytes after {tile_count} dirty tiles",
            raw.len() - cursor
        )));
    }
    Ok(tiles)
}

/// PCM sample encoding in `AudioPacket` (`offset 9`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioSampleFormat {
    #[default]
    F32Le = 0,
    I16Le = 1,
}

impl AudioSampleFormat {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::F32Le),
            1 => Some(Self::I16Le),
            _ => None,
        }
    }

    #[inline]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::F32Le => 4,
            Self::I16Le => 2,
        }
    }
}

/// Channel 3 (`0x30`): Uncompressed 48 kHz PCM audio packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioPacket {
    pub frame_seq: u32,
    pub sample_rate: u32,
    pub channels: u8,
    pub sample_format: AudioSampleFormat,
    pub sample_frames: u16,
    pub pcm_bytes: Vec<u8>,
}

impl AudioPacket {
    /// Builds a stereo `f32 LE` audio packet directly from interleaved stereo `f32` samples.
    pub fn from_stereo_f32(frame_seq: u32, sample_rate: u32, samples: &[f32]) -> Self {
        let frames = (samples.len() / 2).min(u16::MAX as usize);
        let sample_count = frames * 2;
        let mut pcm_bytes = Vec::with_capacity(sample_count * 4);
        for &s in &samples[..sample_count] {
            pcm_bytes.extend_from_slice(&s.to_le_bytes());
        }
        Self {
            frame_seq,
            sample_rate,
            channels: 2,
            sample_format: AudioSampleFormat::F32Le,
            sample_frames: frames as u16,
            pcm_bytes,
        }
    }

    /// Builds a stereo `i16 LE` lossless audio packet directly from interleaved stereo `f32` samples.
    pub fn from_stereo_f32_as_i16(frame_seq: u32, sample_rate: u32, samples: &[f32]) -> Self {
        let frames = (samples.len() / 2).min(u16::MAX as usize);
        let sample_count = frames * 2;
        let mut pcm_bytes = Vec::with_capacity(sample_count * 2);
        for &s in &samples[..sample_count] {
            let clamped = s.clamp(-1.0, 1.0);
            let q = (clamped * 32767.0).round() as i16;
            pcm_bytes.extend_from_slice(&q.to_le_bytes());
        }
        Self {
            frame_seq,
            sample_rate,
            channels: 2,
            sample_format: AudioSampleFormat::I16Le,
            sample_frames: frames as u16,
            pcm_bytes,
        }
    }

    pub fn encode_body(&self) -> Result<Vec<u8>, BridgeError> {
        let expected_len = self.sample_frames as usize
            * self.channels as usize
            * self.sample_format.bytes_per_sample();
        if self.pcm_bytes.len() != expected_len {
            return Err(BridgeError::Protocol(format!(
                "AudioPacket PCM byte mismatch: got {}, expected {expected_len}",
                self.pcm_bytes.len()
            )));
        }
        let mut out = Vec::with_capacity(AUDIO_PACKET_HEADER_LEN + self.pcm_bytes.len());
        out.extend_from_slice(&self.frame_seq.to_le_bytes());
        out.extend_from_slice(&self.sample_rate.to_le_bytes());
        out.push(self.channels);
        out.push(self.sample_format as u8);
        out.extend_from_slice(&self.sample_frames.to_le_bytes());
        out.extend_from_slice(&self.pcm_bytes);
        Ok(out)
    }

    pub fn decode_body(raw: &[u8]) -> Result<Self, BridgeError> {
        if raw.len() < AUDIO_PACKET_HEADER_LEN {
            return Err(BridgeError::Protocol(format!(
                "AudioPacket truncated: {} < {AUDIO_PACKET_HEADER_LEN}",
                raw.len()
            )));
        }
        let frame_seq = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let sample_rate = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let channels = raw[8];
        let sample_format = AudioSampleFormat::from_u8(raw[9]).ok_or_else(|| {
            BridgeError::Protocol(format!("unknown AudioSampleFormat {}", raw[9]))
        })?;
        let sample_frames = u16::from_le_bytes([raw[10], raw[11]]);
        let expected_len =
            sample_frames as usize * channels as usize * sample_format.bytes_per_sample();
        let pcm = &raw[AUDIO_PACKET_HEADER_LEN..];
        if pcm.len() != expected_len {
            return Err(BridgeError::Protocol(format!(
                "AudioPacket PCM length mismatch: got {}, expected {expected_len}",
                pcm.len()
            )));
        }
        Ok(Self {
            frame_seq,
            sample_rate,
            channels,
            sample_format,
            sample_frames,
            pcm_bytes: pcm.to_vec(),
        })
    }
}

/// Channel 3 (`0x31`): Browser audio ring-buffer fill-level report for DRC pacing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AudioWatermark {
    pub buffered_frames: u32,
    pub capacity_frames: u32,
}

impl AudioWatermark {
    pub fn to_bytes(self) -> [u8; AUDIO_WATERMARK_LEN] {
        let mut out = [0u8; AUDIO_WATERMARK_LEN];
        out[0..4].copy_from_slice(&self.buffered_frames.to_le_bytes());
        out[4..8].copy_from_slice(&self.capacity_frames.to_le_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, BridgeError> {
        if raw.len() != AUDIO_WATERMARK_LEN {
            return Err(BridgeError::Protocol(format!(
                "AudioWatermark must be {AUDIO_WATERMARK_LEN} bytes, got {}",
                raw.len()
            )));
        }
        Ok(Self {
            buffered_frames: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            capacity_frames: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        })
    }

    /// Computes normalized ring fill ratio in `[0.0, 1.0]` (defaults to `0.5` if capacity is 0).
    #[inline]
    pub fn fill_ratio(self) -> f32 {
        if self.capacity_frames == 0 {
            0.5
        } else {
            (self.buffered_frames as f32 / self.capacity_frames as f32).clamp(0.0, 1.0)
        }
    }
}

/// Channel 4 (`0x40`): Bridge → Browser random-access chunk request for large drag-and-drop media.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BlockReadReq {
    pub req_id: u32,
    pub slot_id: u8,
    pub offset: u64,
    pub length: u32,
}

impl BlockReadReq {
    pub fn to_bytes(self) -> [u8; BLOCK_READ_REQ_LEN] {
        let mut out = [0u8; BLOCK_READ_REQ_LEN];
        out[0..4].copy_from_slice(&self.req_id.to_le_bytes());
        out[4] = self.slot_id;
        // bytes 5..8 reserved zero padding
        out[8..16].copy_from_slice(&self.offset.to_le_bytes());
        out[16..20].copy_from_slice(&self.length.to_le_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, BridgeError> {
        if raw.len() != BLOCK_READ_REQ_LEN {
            return Err(BridgeError::Protocol(format!(
                "BlockReadReq must be {BLOCK_READ_REQ_LEN} bytes, got {}",
                raw.len()
            )));
        }
        Ok(Self {
            req_id: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            slot_id: raw[4],
            offset: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            length: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
        })
    }
}

/// Status code inside `BlockReadResp` (`offset 4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BlockReadStatus {
    Ok = 0,
    Eof = 1,
    IoError = 2,
}

impl BlockReadStatus {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Ok),
            1 => Some(Self::Eof),
            2 => Some(Self::IoError),
            _ => None,
        }
    }
}

/// Channel 4 (`0x41`): Browser → Bridge chunk read response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockReadResp {
    pub req_id: u32,
    pub status: BlockReadStatus,
    pub data: Vec<u8>,
}

impl BlockReadResp {
    pub fn encode_body(&self) -> Result<Vec<u8>, BridgeError> {
        let data_len = u32::try_from(self.data.len()).map_err(|_| {
            BridgeError::Protocol(format!("BlockReadResp too large: {}", self.data.len()))
        })?;
        let mut out = Vec::with_capacity(BLOCK_READ_RESP_HEADER_LEN + self.data.len());
        out.extend_from_slice(&self.req_id.to_le_bytes());
        out.push(self.status as u8);
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&self.data);
        Ok(out)
    }

    pub fn decode_body(raw: &[u8]) -> Result<Self, BridgeError> {
        if raw.len() < BLOCK_READ_RESP_HEADER_LEN {
            return Err(BridgeError::Protocol(format!(
                "BlockReadResp truncated: {} < {BLOCK_READ_RESP_HEADER_LEN}",
                raw.len()
            )));
        }
        let req_id = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let status = BlockReadStatus::from_u8(raw[4])
            .ok_or_else(|| BridgeError::Protocol(format!("unknown BlockReadStatus {}", raw[4])))?;
        let data_len = u32::from_le_bytes([raw[5], raw[6], raw[7], raw[8]]) as usize;
        let payload = &raw[BLOCK_READ_RESP_HEADER_LEN..];
        if payload.len() != data_len {
            return Err(BridgeError::Protocol(format!(
                "BlockReadResp data_len mismatch: header={data_len}, actual={}",
                payload.len()
            )));
        }
        Ok(Self {
            req_id,
            status,
            data: payload.to_vec(),
        })
    }
}

/// Channel 5 (`0x50`): Exact 48-byte per-frame telemetry & 4P rumble metadata packet.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FrameMeta {
    pub frame_seq: u32,
    pub rumble: [[u8; 2]; 4],
    pub core_ms: f32,
    pub gpu_ms: f32,
    pub encode_ms: f32,
    pub jit_mode: JitMode,
    pub video_tier: VideoCodec,
    pub gpu_backend: GpuBackendKind,
    pub flags: u8,
    pub rewind_used_kib: u32,
    pub rewind_cap_kib: u32,
    pub rewind_frames: u32,
    pub cycles_executed: u64,
}

impl FrameMeta {
    pub fn to_bytes(self) -> [u8; FRAME_META_LEN] {
        let mut out = [0u8; FRAME_META_LEN];
        out[0..4].copy_from_slice(&self.frame_seq.to_le_bytes());
        for (port, pair) in self.rumble.iter().enumerate() {
            out[4 + port * 2] = pair[0];
            out[5 + port * 2] = pair[1];
        }
        out[12..16].copy_from_slice(&self.core_ms.to_bits().to_le_bytes());
        out[16..20].copy_from_slice(&self.gpu_ms.to_bits().to_le_bytes());
        out[20..24].copy_from_slice(&self.encode_ms.to_bits().to_le_bytes());
        out[24] = self.jit_mode as u8;
        out[25] = self.video_tier as u8;
        out[26] = self.gpu_backend as u8;
        out[27] = self.flags;
        out[28..32].copy_from_slice(&self.rewind_used_kib.to_le_bytes());
        out[32..36].copy_from_slice(&self.rewind_cap_kib.to_le_bytes());
        out[36..40].copy_from_slice(&self.rewind_frames.to_le_bytes());
        out[40..48].copy_from_slice(&self.cycles_executed.to_le_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, BridgeError> {
        if raw.len() != FRAME_META_LEN {
            return Err(BridgeError::Protocol(format!(
                "FrameMeta must be exactly {FRAME_META_LEN} bytes, got {}",
                raw.len()
            )));
        }
        let mut rumble = [[0u8; 2]; 4];
        for (port, pair) in rumble.iter_mut().enumerate() {
            pair[0] = raw[4 + port * 2];
            pair[1] = raw[5 + port * 2];
        }
        let jit_mode = JitMode::from_u8(raw[24])
            .ok_or_else(|| BridgeError::Protocol(format!("unknown jit_mode {}", raw[24])))?;
        let video_tier = VideoCodec::from_u8(raw[25])
            .ok_or_else(|| BridgeError::Protocol(format!("unknown video_tier {}", raw[25])))?;
        let gpu_backend = GpuBackendKind::from_u8(raw[26])
            .ok_or_else(|| BridgeError::Protocol(format!("unknown gpu_backend {}", raw[26])))?;

        Ok(Self {
            frame_seq: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            rumble,
            core_ms: f32::from_bits(u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]])),
            gpu_ms: f32::from_bits(u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]])),
            encode_ms: f32::from_bits(u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]])),
            jit_mode,
            video_tier,
            gpu_backend,
            flags: raw[27],
            rewind_used_kib: u32::from_le_bytes([raw[28], raw[29], raw[30], raw[31]]),
            rewind_cap_kib: u32::from_le_bytes([raw[32], raw[33], raw[34], raw[35]]),
            rewind_frames: u32::from_le_bytes([raw[36], raw[37], raw[38], raw[39]]),
            cycles_executed: u64::from_le_bytes([
                raw[40], raw[41], raw[42], raw[43], raw[44], raw[45], raw[46], raw[47],
            ]),
        })
    }
}

/// High-level typed union of all `BridgeProtocol v1` messages.
#[derive(Clone, Debug, PartialEq)]
pub enum BridgeMessage {
    Hello(HelloPayload),
    AuthOk(AuthOkPayload),
    Error(ErrorPayload),
    ControlReq(ControlReqPayload),
    ControlResp(ControlRespPayload),
    InputPacket(InputPacket),
    VideoPacket(VideoPacket),
    AudioPacket(AudioPacket),
    AudioWatermark(AudioWatermark),
    BlockReadReq(BlockReadReq),
    BlockReadResp(BlockReadResp),
    FrameMeta(FrameMeta),
}

impl BridgeMessage {
    /// Serializes this message into a complete `BridgeProtocol v1` binary frame (`8B header + body`).
    pub fn encode(&self) -> Result<Vec<u8>, BridgeError> {
        match self {
            Self::Hello(p) => {
                let body = serde_json::to_vec(p)?;
                encode_envelope(MsgType::Hello, 0, Channel::Control, &body)
            }
            Self::AuthOk(p) => {
                let body = serde_json::to_vec(p)?;
                encode_envelope(MsgType::AuthOk, 0, Channel::Control, &body)
            }
            Self::Error(p) => {
                let body = serde_json::to_vec(p)?;
                encode_envelope(MsgType::Error, 0, Channel::Control, &body)
            }
            Self::ControlReq(p) => {
                let body = serde_json::to_vec(p)?;
                encode_envelope(MsgType::ControlReq, 0, Channel::Control, &body)
            }
            Self::ControlResp(p) => {
                let body = serde_json::to_vec(p)?;
                encode_envelope(MsgType::ControlResp, 0, Channel::Control, &body)
            }
            Self::InputPacket(p) => {
                let body = p.to_bytes();
                encode_envelope(MsgType::InputPacket, 0, Channel::Input, &body)
            }
            Self::VideoPacket(p) => {
                let flags = if p.is_keyframe {
                    ENVELOPE_FLAG_KEYFRAME
                } else {
                    0
                };
                let body = p.encode_body();
                encode_envelope(MsgType::VideoPacket, flags, Channel::Video, &body)
            }
            Self::AudioPacket(p) => {
                let body = p.encode_body()?;
                encode_envelope(MsgType::AudioPacket, 0, Channel::Audio, &body)
            }
            Self::AudioWatermark(p) => {
                let body = p.to_bytes();
                encode_envelope(MsgType::AudioWatermark, 0, Channel::Audio, &body)
            }
            Self::BlockReadReq(p) => {
                let body = p.to_bytes();
                encode_envelope(MsgType::BlockReadReq, 0, Channel::BlockIo, &body)
            }
            Self::BlockReadResp(p) => {
                let body = p.encode_body()?;
                encode_envelope(MsgType::BlockReadResp, 0, Channel::BlockIo, &body)
            }
            Self::FrameMeta(p) => {
                let body = p.to_bytes();
                encode_envelope(MsgType::FrameMeta, 0, Channel::Telemetry, &body)
            }
        }
    }

    /// Decodes a complete `BridgeProtocol v1` binary frame (`8B header + body`).
    pub fn decode(raw: &[u8]) -> Result<Self, BridgeError> {
        let (header, body) = decode_envelope(raw)?;
        if header.channel != header.msg_type.channel() {
            return Err(BridgeError::Protocol(format!(
                "channel mismatch for {:?}: got {:?}, expected {:?}",
                header.msg_type,
                header.channel,
                header.msg_type.channel()
            )));
        }
        match header.msg_type {
            MsgType::Hello => Ok(Self::Hello(serde_json::from_slice(body)?)),
            MsgType::AuthOk => Ok(Self::AuthOk(serde_json::from_slice(body)?)),
            MsgType::Error => Ok(Self::Error(serde_json::from_slice(body)?)),
            MsgType::ControlReq => Ok(Self::ControlReq(serde_json::from_slice(body)?)),
            MsgType::ControlResp => Ok(Self::ControlResp(serde_json::from_slice(body)?)),
            MsgType::InputPacket => Ok(Self::InputPacket(InputPacket::from_bytes(body)?)),
            MsgType::VideoPacket => Ok(Self::VideoPacket(VideoPacket::decode_body(
                body,
                header.flags,
            )?)),
            MsgType::AudioPacket => Ok(Self::AudioPacket(AudioPacket::decode_body(body)?)),
            MsgType::AudioWatermark => Ok(Self::AudioWatermark(AudioWatermark::from_bytes(body)?)),
            MsgType::BlockReadReq => Ok(Self::BlockReadReq(BlockReadReq::from_bytes(body)?)),
            MsgType::BlockReadResp => Ok(Self::BlockReadResp(BlockReadResp::decode_body(body)?)),
            MsgType::FrameMeta => Ok(Self::FrameMeta(FrameMeta::from_bytes(body)?)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::button_bits;

    #[test]
    fn envelope_and_all_packet_types_round_trip_exact_bytes() {
        // 1. Hello
        let hello = BridgeMessage::Hello(HelloPayload {
            protocol_version: 1,
            token: String::from("abc123token"),
            client_name: String::from("wasmulator-web"),
            supports_web_codecs_h264: true,
            supports_web_codecs_av1: false,
        });
        let raw = hello.encode().unwrap();
        assert_eq!(raw[0], 0x01);
        assert_eq!(u16::from_le_bytes([raw[2], raw[3]]), 0);
        let json_str = std::str::from_utf8(&raw[8..]).unwrap();
        assert!(json_str.contains("\"protocolVersion\":1"));
        assert!(json_str.contains("\"supportsWebCodecsH264\":true"));
        assert!(json_str.contains("\"supportsWebCodecsAv1\":false"));
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), hello);

        // 2. AuthOk
        let auth_ok = BridgeMessage::AuthOk(AuthOkPayload {
            protocol_version: 1,
            session_token: String::from("sess_xyz"),
            host_kind: HostKind::RustCli,
            gpu_backend: GpuBackendKind::WgpuMetal,
            jit_backend: JitBackendKind::Cranelift,
            available_systems: vec![String::from("nes"), String::from("psp")],
            rewind_cap_mb: 256,
            has_local_library: true,
        });
        let raw = auth_ok.encode().unwrap();
        assert_eq!(raw[0], 0x02);
        let json_str = std::str::from_utf8(&raw[8..]).unwrap();
        assert!(json_str.contains("\"sessionToken\":\"sess_xyz\""));
        assert!(json_str.contains("\"hostKind\":\"rust-cli\""));
        assert!(json_str.contains("\"gpuBackend\":\"wgpu-metal\""));
        assert!(json_str.contains("\"jitBackend\":\"cranelift\""));
        assert!(json_str.contains("\"rewindCapMb\":256"));
        assert!(json_str.contains("\"hasLocalLibrary\":true"));
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), auth_ok);

        // 3. Error
        let err = BridgeMessage::Error(ErrorPayload {
            code: String::from("AUTH_FAILED"),
            message: String::from("invalid token"),
        });
        let raw = err.encode().unwrap();
        assert_eq!(raw[0], 0x03);
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), err);

        // 4. ControlReq & ControlResp
        let req = BridgeMessage::ControlReq(ControlReqPayload::new(
            7,
            ControlOp::LoadSystem,
            serde_json::json!({"system": "nes"}),
        ));
        let raw = req.encode().unwrap();
        assert_eq!(raw[0], 0x04);
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), req);

        let resp = BridgeMessage::ControlResp(ControlRespPayload::ok(
            7,
            serde_json::json!({"loaded": true}),
        ));
        let raw = resp.encode().unwrap();
        assert_eq!(raw[0], 0x05);
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), resp);

        // 5. InputPacket (exact 140B payload -> 148B envelope)
        let mut frame = InputFrame::neutral();
        frame.set_button(0, button_bits::A | button_bits::START, true);
        frame.set_axis(0, 0, -12345);
        frame.pointer_x = 120;
        frame.pointer_y = 88;
        let inp = BridgeMessage::InputPacket(InputPacket {
            input_seq: 42,
            client_ts_us: 1_234_567_890,
            frame,
        });
        let raw = inp.encode().unwrap();
        assert_eq!(raw[0], 0x10);
        assert_eq!(u16::from_le_bytes([raw[2], raw[3]]), 1);
        assert_eq!(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]), 140);
        assert_eq!(raw.len(), 148);
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), inp);

        // 6. VideoPacket (20B header + tile records + keyframe flag)
        let tiles = vec![DirtyTileRecord {
            tile_x: 32,
            tile_y: 64,
            tile_w: 2,
            tile_h: 2,
            rgba: vec![0xAA; 16],
        }];
        let tile_bytes = encode_tile_records(&tiles).unwrap();
        assert_eq!(tile_bytes.len(), 8 + 16);
        assert_eq!(decode_tile_records(&tile_bytes, 1).unwrap(), tiles);

        let video = BridgeMessage::VideoPacket(VideoPacket {
            header: VideoPacketHeader {
                frame_seq: 99,
                display_id: 1,
                codec: VideoCodec::RawDirtyTiles,
                width: 256,
                height: 192,
                tile_size: 32,
                tile_count: 1,
                uncompressed_len: tile_bytes.len() as u32,
            },
            is_keyframe: true,
            payload: tile_bytes,
        });
        let raw = video.encode().unwrap();
        assert_eq!(raw[0], 0x20);
        assert_eq!(raw[1], ENVELOPE_FLAG_KEYFRAME);
        assert_eq!(u16::from_le_bytes([raw[2], raw[3]]), 2);
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), video);

        // 7. AudioPacket & AudioWatermark
        let audio = BridgeMessage::AudioPacket(AudioPacket::from_stereo_f32(
            99,
            48_000,
            &[0.25, -0.25, 0.5, -0.5],
        ));
        let raw = audio.encode().unwrap();
        assert_eq!(raw[0], 0x30);
        assert_eq!(u16::from_le_bytes([raw[2], raw[3]]), 3);
        assert_eq!(raw.len(), 8 + 12 + 16);
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), audio);

        let wm = BridgeMessage::AudioWatermark(AudioWatermark {
            buffered_frames: 1024,
            capacity_frames: 4096,
        });
        let raw = wm.encode().unwrap();
        assert_eq!(raw[0], 0x31);
        assert_eq!(raw.len(), 8 + 8);
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), wm);

        // 8. BlockReadReq & BlockReadResp
        let breq = BridgeMessage::BlockReadReq(BlockReadReq {
            req_id: 77,
            slot_id: 0,
            offset: 0x0000_0001_2345_6789,
            length: 65_536,
        });
        let raw = breq.encode().unwrap();
        assert_eq!(raw[0], 0x40);
        assert_eq!(u16::from_le_bytes([raw[2], raw[3]]), 4);
        assert_eq!(raw.len(), 8 + 20);
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), breq);

        let bresp = BridgeMessage::BlockReadResp(BlockReadResp {
            req_id: 77,
            status: BlockReadStatus::Ok,
            data: vec![1, 2, 3, 4, 5],
        });
        let raw = bresp.encode().unwrap();
        assert_eq!(raw[0], 0x41);
        assert_eq!(raw.len(), 8 + 9 + 5);
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), bresp);

        // 9. FrameMeta (exact 48B payload -> 56B envelope)
        let meta = BridgeMessage::FrameMeta(FrameMeta {
            frame_seq: 123,
            rumble: [[255, 128], [64, 32], [0, 0], [10, 20]],
            core_ms: 1.25,
            gpu_ms: 0.75,
            encode_ms: 0.15,
            jit_mode: JitMode::Cranelift,
            video_tier: VideoCodec::Lz4DirtyTiles,
            gpu_backend: GpuBackendKind::WgpuMetal,
            flags: FRAME_META_FLAG_PERSISTENT_DIRTY | FRAME_META_FLAG_REWIND_ACTIVE,
            rewind_used_kib: 4096,
            rewind_cap_kib: 262_144,
            rewind_frames: 600,
            cycles_executed: 0x1122_3344_5566_7788,
        });
        let raw = meta.encode().unwrap();
        assert_eq!(raw[0], 0x50);
        assert_eq!(u16::from_le_bytes([raw[2], raw[3]]), 5);
        assert_eq!(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]), 48);
        assert_eq!(raw.len(), 56);
        assert_eq!(BridgeMessage::decode(&raw).unwrap(), meta);
    }
}
