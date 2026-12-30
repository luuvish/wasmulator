// SPDX-License-Identifier: MIT
//! Shared Local Native Bridge engine for wasmulator.
//!
//! Provides the `BridgeProtocol v1` wire framing, loopback WebSocket/HTTP server,
//! one-time pairing authentication and Origin/Host validation, jailed dual media
//! access, unified host `wgpu` rendering, adaptive frame encoding, and 14-system
//! native execution session shared by both `wasmulator bridge` (`apps/cli`) and
//! `@wasmulator/bridge` (`crates/napi-bridge`).

#![forbid(unsafe_code)]

pub mod error;
pub mod media;
pub mod protocol;
pub mod renderer_wgpu;
pub mod security;
pub mod server;
pub mod session;
pub mod video_encoder;

/// Wire protocol major version spoken by the Local Native Bridge.
pub const BRIDGE_PROTOCOL_VERSION: u8 = 1;

/// Default loopback port for `wasmulator bridge` and `@wasmulator/bridge`.
pub const DEFAULT_BRIDGE_PORT: u16 = 17890;

/// Default native bridge Rewind ring buffer cap in MiB (`256 MiB`).
pub const DEFAULT_REWIND_CAP_MB: u32 = 256;

/// Minimum configurable native bridge Rewind ring buffer cap in MiB (`64 MiB`).
pub const MIN_REWIND_CAP_MB: u32 = 64;

/// Maximum configurable native bridge Rewind ring buffer cap in MiB (`512 MiB`).
pub const MAX_REWIND_CAP_MB: u32 = 512;

pub use error::BridgeError;
pub use media::{
    open_host_file_lru, open_remote_chunk_lru, BlockReadBroker, BridgeMediaManager,
    GrowableHostSaveStorage, HostFileBlockStorage, LibraryEntry, RemoteBlockTransport,
    RemoteChunkBlockStorage, DEFAULT_BRIDGE_LRU_BLOCKS, DRAG_INLINE_THRESHOLD_BYTES,
};
pub use protocol::{
    decode_envelope, decode_tile_records, encode_envelope, encode_tile_records, AudioPacket,
    AudioSampleFormat, AudioWatermark, AuthOkPayload, BlockReadReq, BlockReadResp, BlockReadStatus,
    BridgeMessage, Channel, ControlOp, ControlReqPayload, ControlRespPayload, DirtyTileRecord,
    EnvelopeHeader, ErrorPayload, FrameMeta, GpuBackendKind, HelloPayload, HostKind, InputPacket,
    JitBackendKind, JitMode, MsgType, VideoCodec, VideoPacket, VideoPacketHeader,
    AUDIO_PACKET_HEADER_LEN, AUDIO_WATERMARK_LEN, BLOCK_READ_REQ_LEN, BLOCK_READ_RESP_HEADER_LEN,
    ENVELOPE_FLAG_KEYFRAME, ENVELOPE_HEADER_LEN, FRAME_META_FLAG_PERSISTENT_DIRTY,
    FRAME_META_FLAG_REWIND_ACTIVE, FRAME_META_LEN, INPUT_PACKET_LEN, VIDEO_PACKET_HEADER_LEN,
    VIDEO_TILE_HEADER_LEN, VIDEO_TILE_SIZE,
};
pub use renderer_wgpu::{
    build_custom_wgsl_source, parse_custom_shader_json, BuiltInPostShader, CustomShaderPreset,
    Gpu3dMetrics, HostWgpuRenderer, Render2dResult, Render3dResult, ShaderApplyResult,
};
pub use security::{
    constant_time_eq, generate_token_128, validate_host_header, validate_origin_header, AuthGrant,
    JailedDir, JailedFileEntry, PairingAuth,
};
pub use server::{
    compute_ws_accept_key, ws_read_frame, ws_write_client_frame, ws_write_server_frame,
    BridgeServerConfig, BridgeServerHandle, BridgeServerStatus, WsFrame,
};
pub use session::{
    available_system_slugs, available_systems, build_synthetic_nes_rom, create_native_machine,
    BridgeSession, BridgeSessionConfig, LoadSystemParams, NativeMachine,
};
pub use video_encoder::{
    decode_tier_a_packet, probe_hardware_encoders, AdaptiveVideoEncoder, ClientVideoCapabilities,
    EncodedHardwareFrame, EncodedVideoResult, HardwareEncoderProbe, HardwareVideoEncoder,
    VideoModePreference, TIER_A_MAX_HEIGHT, TIER_A_MAX_WIDTH,
};
