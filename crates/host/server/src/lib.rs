// SPDX-License-Identifier: MIT
//! Local Native Server transport & session orchestration for wasmulator.
//!
//! Composes [`wasmulator_native_engine`] (31-system native execution + 0-copy OS file storage)
//! and [`wasmulator_renderer_wgpu`] (standalone pure-`wgpu` 2D/3D renderer) with clean-room
//! `LocalServerProtocol v1` wire framing, loopback WebSocket/HTTP serving (`--serve-web`),
//! defense-in-depth pairing/Origin/Host/jail security, and adaptive Raw/LZ4 + WebCodecs encoding.
//!
//! Shared identically by both official Local Native Server hosts:
//! - `apps/cli` (`wasmulator serve`)
//! - `crates/host/server-napi` (`@wasmulator/server`)

#![forbid(unsafe_code)]

pub mod error;
pub mod media;
pub mod protocol;
pub mod security;
pub mod server;
pub mod session;
pub mod video_encoder;

/// Wire protocol major version spoken by the Local Native Server.
pub const LOCAL_SERVER_PROTOCOL_VERSION: u8 = 1;

/// Default loopback TCP port for `wasmulator serve` and `@wasmulator/server`.
pub const DEFAULT_SERVER_PORT: u16 = 17890;

pub use error::ServerError;
pub use media::{
    open_remote_chunk_lru, BlockReadBroker, LibraryEntry, RemoteBlockTransport,
    RemoteChunkBlockStorage, ServerMediaManager, DEFAULT_REMOTE_BLOCK_TIMEOUT,
    DEFAULT_SERVER_LRU_BLOCKS, DRAG_INLINE_THRESHOLD_BYTES,
};
pub use protocol::{
    decode_envelope, decode_tile_records, encode_envelope, encode_tile_records, AudioPacket,
    AudioSampleFormat, AudioWatermark, AuthOkPayload, BlockReadReq, BlockReadResp, BlockReadStatus,
    Channel, ControlOp, ControlReqPayload, ControlRespPayload, DirtyTileRecord, EnvelopeHeader,
    ErrorPayload, FrameMeta, HelloPayload, HostKind, InputPacket, JitMode, MsgType, ServerMessage,
    VideoCodec, VideoPacket, VideoPacketHeader, AUDIO_PACKET_HEADER_LEN, AUDIO_WATERMARK_LEN,
    BLOCK_READ_REQ_LEN, BLOCK_READ_RESP_HEADER_LEN, ENVELOPE_FLAG_KEYFRAME, ENVELOPE_HEADER_LEN,
    FRAME_META_FLAG_PERSISTENT_DIRTY, FRAME_META_FLAG_REWIND_ACTIVE, FRAME_META_LEN,
    INPUT_PACKET_LEN, VIDEO_PACKET_HEADER_LEN, VIDEO_TILE_HEADER_LEN, VIDEO_TILE_SIZE,
};
pub use security::{
    constant_time_eq, generate_token_128, validate_host_header, validate_origin_header, AuthGrant,
    JailedDir, JailedFileEntry, PairingAuth,
};
pub use server::{
    compute_ws_accept_key, ws_read_frame, ws_write_client_frame, ws_write_server_frame,
    LocalServerConfig, LocalServerHandle, LocalServerStatus, WsFrame,
};
pub use session::{ServerSession, ServerSessionConfig};
pub use video_encoder::{
    decode_tier_a_packet, probe_hardware_encoders, AdaptiveVideoEncoder, ClientVideoCapabilities,
    EncodedHardwareFrame, EncodedVideoResult, HardwareEncoderProbe, HardwareVideoEncoder,
    VideoModePreference, TIER_A_MAX_HEIGHT, TIER_A_MAX_WIDTH,
};
pub use wasmulator_native_engine::{
    amiga_cow_stats_json, amiga_media_slot_dirty, apply_amiga_runtime_config,
    apply_atari_runtime_config, apply_c64_runtime_config, apply_coleco_runtime_config,
    apply_cps_runtime_config, apply_dc_runtime_config, apply_dos_runtime_config,
    apply_fmtowns_runtime_config, apply_lynx_runtime_config, apply_mcd_runtime_config,
    apply_n64_runtime_config, apply_neogeo_runtime_config, apply_ngp_runtime_config,
    apply_saturn_runtime_config, apply_sega32x_runtime_config, apply_vb_runtime_config,
    apply_ws_runtime_config, atari_media_slot_dirty, available_system_slugs, available_systems,
    build_synthetic_nes_rom, c64_media_slot_dirty, clear_amiga_firmware, clear_atari_firmware,
    clear_c64_firmware, clear_coleco_firmware, clear_dos_firmware, clear_fmtowns_firmware,
    clear_lynx_firmware, clear_mcd_firmware, clear_neogeo_firmware, clear_ngp_firmware,
    clear_ws_firmware, coleco_media_slot_dirty, create_native_machine,
    create_native_machine_with_jit, export_amiga_cow_overlay, export_amiga_media_bytes,
    export_atari_media_bytes, export_c64_media_bytes, export_coleco_media_bytes,
    export_lynx_media_bytes, import_amiga_cow_overlay, infer_system_from_extension,
    inspect_amiga_runtime_config, inspect_atari_runtime_config, inspect_c64_runtime_config,
    inspect_coleco_runtime_config, inspect_cps_runtime_config, inspect_dc_runtime_config,
    inspect_dos_runtime_config, inspect_fmtowns_runtime_config, inspect_lynx_runtime_config,
    inspect_mcd_runtime_config, inspect_n64_runtime_config, inspect_neogeo_runtime_config,
    inspect_ngp_runtime_config, inspect_saturn_runtime_config, inspect_sega32x_runtime_config,
    inspect_vb_runtime_config, inspect_ws_runtime_config, lynx_media_slot_dirty, mount_gdi_disc,
    native_jit_supported, open_host_file_lru, probe_phase21_system, resolve_jit_backend,
    resolve_media_slot_for_path,
    AmigaRuntimeConfigSnapshot, AmigaRuntimeConfigUpdate, AtariRuntimeConfigSnapshot,
    AtariRuntimeConfigUpdate, C64RuntimeConfigSnapshot, C64RuntimeConfigUpdate,
    ColecoRuntimeConfigSnapshot, ColecoRuntimeConfigUpdate, CpsRuntimeConfigSnapshot,
    CpsRuntimeConfigUpdate, DcRuntimeConfigSnapshot, DcRuntimeConfigUpdate,
    DosRuntimeConfigSnapshot, DosRuntimeConfigUpdate, FmTownsRuntimeConfigSnapshot,
    FmTownsRuntimeConfigUpdate, GrowableHostSaveStorage, HostFileBlockStorage, JitBackendKind,
    LoadSystemParams, LynxRuntimeConfigSnapshot, LynxRuntimeConfigUpdate, McdRuntimeConfigSnapshot,
    McdRuntimeConfigUpdate, N64RuntimeConfigSnapshot, N64RuntimeConfigUpdate, NativeEngineError,
    NativeMachine, NeoGeoRuntimeConfigSnapshot, NeoGeoRuntimeConfigUpdate,
    NgpRuntimeConfigSnapshot, NgpRuntimeConfigUpdate, SaturnRuntimeConfigSnapshot,
    SaturnRuntimeConfigUpdate, Sega32xRuntimeConfigSnapshot, Sega32xRuntimeConfigUpdate,
    VbRuntimeConfigSnapshot, VbRuntimeConfigUpdate, WsRuntimeConfigSnapshot, WsRuntimeConfigUpdate,
    DEFAULT_HOST_LRU_BLOCKS, DEFAULT_REWIND_CAP_MB, MAX_REWIND_CAP_MB, MIN_REWIND_CAP_MB,
};
pub use wasmulator_renderer_wgpu::{
    build_custom_wgsl_source, parse_custom_shader_json, BuiltInPostShader, CustomShaderPreset,
    Gpu3dMetrics, GpuBackendKind, HostWgpuRenderer, Render2dResult, Render3dResult, RendererError,
    ShaderApplyResult,
};
