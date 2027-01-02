// SPDX-License-Identifier: MIT
//! Stateful per-connection `LocalServerProtocol v1` execution session combining
//! [`wasmulator_native_engine`] (31-system native execution + Cranelift JIT),
//! [`wasmulator_renderer_wgpu`] (headless host `wgpu` 2D/3D renderer),
//! [`crate::video_encoder::AdaptiveVideoEncoder`], 48 kHz PCM audio, high-RAM Rewind
//! (`64..=512 MiB`), and Dual Media Source support.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use wasmulator_core_api::{
    BreakpointKind, CheatEntry, CheatKind, CheatTable, CheatWidth, FrameContext, GpuCommandBuffer,
    InputFrame, MemoryBlockStorage, OwnedFramebuffer, ResetKind, SystemId, VecAudioSink,
    CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_native_engine::{
    allocate_framebuffer_for_descriptor, apply_amiga_runtime_config, apply_atari_runtime_config,
    apply_c64_runtime_config, apply_coleco_runtime_config, apply_cps_runtime_config,
    apply_dc_runtime_config, apply_dos_runtime_config, apply_fmtowns_runtime_config,
    apply_lynx_runtime_config, apply_mcd_runtime_config, apply_n64_runtime_config,
    apply_neogeo_runtime_config, apply_ngp_runtime_config, apply_saturn_runtime_config,
    apply_sega32x_runtime_config, apply_vb_runtime_config, apply_ws_runtime_config,
    clear_amiga_firmware, clear_atari_firmware, clear_c64_firmware, clear_coleco_firmware,
    clear_dos_firmware, clear_fmtowns_firmware, clear_lynx_firmware, clear_mcd_firmware,
    clear_neogeo_firmware, clear_ngp_firmware, clear_ws_firmware, create_native_machine_with_jit,
    export_amiga_cow_overlay, export_dos_cow_overlay, export_fmtowns_cow_overlay,
    export_fmtowns_media_bytes, fmtowns_media_slot_dirty, import_amiga_cow_overlay,
    import_dos_cow_overlay, import_fmtowns_cow_overlay, inspect_amiga_runtime_config,
    inspect_atari_runtime_config, inspect_c64_runtime_config, inspect_coleco_runtime_config,
    inspect_cps_runtime_config, inspect_dc_runtime_config, inspect_dos_runtime_config,
    inspect_fmtowns_runtime_config, inspect_lynx_runtime_config, inspect_mcd_runtime_config,
    inspect_n64_runtime_config, inspect_neogeo_runtime_config, inspect_ngp_runtime_config,
    inspect_saturn_runtime_config, inspect_sega32x_runtime_config, inspect_vb_runtime_config,
    inspect_ws_runtime_config, load_staged_cue_manifest, machine_inspector, mount_cue_disc,
    mount_gdi_disc, mount_m3u_playlist, mount_synthetic_smoke, native_jit_supported,
    resolve_jit_backend, resolve_media_slot_for_path, stage_cue_track, AmigaRuntimeConfigUpdate,
    AtariRuntimeConfigUpdate, C64RuntimeConfigUpdate, ColecoRuntimeConfigUpdate,
    CpsRuntimeConfigUpdate, DcRuntimeConfigUpdate, DosRuntimeConfigUpdate,
    FmTownsRuntimeConfigUpdate, JitBackendKind, LoadSystemParams, LynxRuntimeConfigUpdate,
    M3uDiscSource, McdRuntimeConfigUpdate, N64RuntimeConfigUpdate, NativeMachine,
    NeoGeoRuntimeConfigUpdate, NgpRuntimeConfigUpdate, SaturnRuntimeConfigUpdate,
    Sega32xRuntimeConfigUpdate, VbRuntimeConfigUpdate, WsRuntimeConfigUpdate,
    DEFAULT_REWIND_CAP_MB, MAX_REWIND_CAP_MB, MIN_REWIND_CAP_MB,
};
use wasmulator_renderer_wgpu::{BuiltInPostShader, GpuBackendKind, HostWgpuRenderer};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, RewindBuffer, RewindConfig, SchemaPolicy,
};

use crate::error::ServerError;
use crate::media::{
    open_remote_chunk_lru, RemoteBlockTransport, ServerMediaManager, DEFAULT_SERVER_LRU_BLOCKS,
    DRAG_INLINE_THRESHOLD_BYTES,
};
use crate::protocol::{
    AudioPacket, AudioSampleFormat, AudioWatermark, ControlOp, ControlReqPayload,
    ControlRespPayload, FrameMeta, InputPacket, JitMode, ServerMessage, VideoCodec,
    FRAME_META_FLAG_PERSISTENT_DIRTY, FRAME_META_FLAG_REWIND_ACTIVE,
};
use crate::video_encoder::{AdaptiveVideoEncoder, ClientVideoCapabilities, VideoModePreference};
use crate::LOCAL_SERVER_PROTOCOL_VERSION;

const CURRENT_SAVESTATE_SCHEMA: u16 = 1;
const MAX_UPSCALED_2D_WIDTH: u16 = 2560;
const MAX_UPSCALED_2D_HEIGHT: u16 = 2048;

/// Last rendered host `wgpu` 3D (`WGP1`) framebuffer retained across idle/static frames so
/// static-frame 3D ROMs (e.g. N64 `HelloWorldRDP` at `2×–4×`) never thrash resolution back down
/// to native `1×` when subsequent frames emit zero `WGP1` commands.
struct Cached3dFrame {
    width: u16,
    height: u16,
    rgba: Vec<u8>,
    fb2d_sig: Option<(u16, u16, u64)>,
}

/// Fast deterministic FNV-1a 64-bit digest for 2D framebuffer static-frame detection.
fn hash_framebuffer_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in bytes.chunks_exact(8) {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h ^= word;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in bytes.chunks_exact(8).remainder() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Parses `controllerPaks` / `controllerPak` RPC payloads into `(port_0_to_3, kind_slug)` entries.
/// Accepts:
/// - Array of `1..=4` strings (`["rumble", "mempak", "none", "mempak"]`)
/// - Array of `{ port, kind | pak }` objects (`[{ "port": 0, "kind": "rumble" }]`)
/// - Single `{ port, kind | pak }` object (`{ "port": 0, "kind": "rumble" }`)
fn parse_controller_paks_param(
    val: &serde_json::Value,
    out: &mut Vec<(u8, String)>,
) -> Result<(), ServerError> {
    let parse_obj =
        |obj: &serde_json::Map<String, serde_json::Value>| -> Result<(u8, String), ServerError> {
            let port = obj.get("port").and_then(|v| v.as_u64()).ok_or_else(|| {
                ServerError::Config(String::from(
                    "controllerPaks object requires integer 'port' (0..=3)",
                ))
            })?;
            if port >= 4 {
                return Err(ServerError::Config(format!(
                    "invalid controllerPaks port '{port}' (expected 0..=3)"
                )));
            }
            let kind = obj
                .get("kind")
                .or_else(|| obj.get("pak"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    ServerError::Config(String::from(
                        "controllerPaks object requires string 'kind' or 'pak'",
                    ))
                })?;
            Ok((port as u8, kind.to_string()))
        };

    match val {
        serde_json::Value::Array(arr) => {
            if arr.len() > 4 {
                return Err(ServerError::Config(format!(
                    "controllerPaks array has {} entries (maximum 4 ports)",
                    arr.len()
                )));
            }
            for (idx, item) in arr.iter().enumerate() {
                match item {
                    serde_json::Value::String(s) => out.push((idx as u8, s.clone())),
                    serde_json::Value::Object(obj) => out.push(parse_obj(obj)?),
                    other => {
                        return Err(ServerError::Config(format!(
                            "invalid controllerPaks entry at index {idx}: {other}"
                        )));
                    }
                }
            }
            Ok(())
        }
        serde_json::Value::Object(obj) => {
            out.push(parse_obj(obj)?);
            Ok(())
        }
        other => Err(ServerError::Config(format!(
            "invalid controllerPaks value '{other}' (expected array or {{port, kind}} object)"
        ))),
    }
}

/// Parses `dcMaplePorts` / `dcMaplePort` RPC payloads into `(port_0_to_3, slot_slug)` entries.
/// Accepts:
/// - Array of `1..=4` strings (`["vmu-rumble", "vmu-only", "rumble-only", "none"]`)
/// - Array of `{ port, slot | kind }` objects (`[{ "port": 0, "slot": "vmu-only" }]`)
/// - Single `{ port, slot | kind }` object (`{ "port": 0, "slot": "vmu-only" }`)
fn parse_dc_maple_ports_param(
    val: &serde_json::Value,
    out: &mut Vec<(u8, String)>,
) -> Result<(), ServerError> {
    let parse_obj =
        |obj: &serde_json::Map<String, serde_json::Value>| -> Result<(u8, String), ServerError> {
            let port = obj.get("port").and_then(|v| v.as_u64()).ok_or_else(|| {
                ServerError::Config(String::from(
                    "dcMaplePorts object requires integer 'port' (0..=3)",
                ))
            })?;
            if port >= 4 {
                return Err(ServerError::Config(format!(
                    "invalid dcMaplePorts port '{port}' (expected 0..=3)"
                )));
            }
            let slot = obj
                .get("slot")
                .or_else(|| obj.get("kind"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    ServerError::Config(String::from(
                        "dcMaplePorts object requires string 'slot' or 'kind'",
                    ))
                })?;
            Ok((port as u8, slot.to_string()))
        };

    match val {
        serde_json::Value::Array(arr) => {
            if arr.len() > 4 {
                return Err(ServerError::Config(format!(
                    "dcMaplePorts array has {} entries (maximum 4 ports)",
                    arr.len()
                )));
            }
            for (idx, item) in arr.iter().enumerate() {
                match item {
                    serde_json::Value::String(s) => out.push((idx as u8, s.clone())),
                    serde_json::Value::Object(obj) => out.push(parse_obj(obj)?),
                    other => {
                        return Err(ServerError::Config(format!(
                            "invalid dcMaplePorts entry at index {idx}: {other}"
                        )));
                    }
                }
            }
            Ok(())
        }
        serde_json::Value::Object(obj) => {
            out.push(parse_obj(obj)?);
            Ok(())
        }
        other => Err(ServerError::Config(format!(
            "invalid dcMaplePorts value '{other}' (expected array or {{port, slot}} object)"
        ))),
    }
}

/// Configuration for a single [`ServerSession`] instance.
#[derive(Clone, Debug)]
pub struct ServerSessionConfig {
    pub rewind_cap_mb: u32,
    pub prefer_cranelift: bool,
    pub media_manager: ServerMediaManager,
}

impl Default for ServerSessionConfig {
    fn default() -> Self {
        Self {
            rewind_cap_mb: DEFAULT_REWIND_CAP_MB,
            prefer_cranelift: native_jit_supported(),
            media_manager: ServerMediaManager::default(),
        }
    }
}

/// Stateful per-connection emulation session combining native machine execution, host `wgpu`
/// rendering, adaptive video encoding, 48 kHz PCM audio streaming, high-RAM Rewind, and
/// Dual Media Source support.
pub struct ServerSession {
    machine: Option<Box<dyn NativeMachine>>,
    active_system: Option<SystemId>,
    framebuffer: OwnedFramebuffer,
    audio_sink: VecAudioSink,
    gpu_commands: GpuCommandBuffer,
    renderer: HostWgpuRenderer,
    encoder: AdaptiveVideoEncoder,
    rewind: RewindBuffer,
    rewind_cap_mb: u32,
    cheats: CheatTable,
    media_manager: ServerMediaManager,
    remote_transport: Option<Arc<dyn RemoteBlockTransport>>,
    jit_backend: JitBackendKind,
    audio_format: AudioSampleFormat,
    internal_3d_scale: u8,
    cached_3d_frame: Option<Cached3dFrame>,
    frame_seq: u32,
    last_input: InputFrame,
    last_video_codec: VideoCodec,
    dos_cow_save_path: Option<PathBuf>,
    fmtowns_cow_save_path: Option<PathBuf>,
    fmtowns_cmos_save_path: Option<PathBuf>,
    amiga_cow_save_path: Option<PathBuf>,
}

impl ServerSession {
    /// Creates a new server session with a headless host `wgpu` renderer and high-RAM Rewind ring.
    pub fn new(config: ServerSessionConfig) -> Self {
        let cap_mb = config
            .rewind_cap_mb
            .clamp(MIN_REWIND_CAP_MB, MAX_REWIND_CAP_MB);
        let jit_backend = resolve_jit_backend(config.prefer_cranelift);
        let rewind_cfg = RewindConfig {
            enabled: true,
            stride: 1,
            max_bytes: cap_mb as usize * 1024 * 1024,
            schema_version: CURRENT_SAVESTATE_SCHEMA,
        };
        Self {
            machine: None,
            active_system: None,
            framebuffer: OwnedFramebuffer::new_dual((1024, 512), (256, 192)),
            audio_sink: VecAudioSink::with_capacity_frames(4096),
            gpu_commands: GpuCommandBuffer::with_capacity(64 * 1024),
            renderer: HostWgpuRenderer::new(),
            encoder: AdaptiveVideoEncoder::new(),
            rewind: RewindBuffer::new(rewind_cfg),
            rewind_cap_mb: cap_mb,
            cheats: CheatTable::new(),
            media_manager: config.media_manager,
            remote_transport: None,
            jit_backend,
            audio_format: AudioSampleFormat::F32Le,
            internal_3d_scale: 1,
            cached_3d_frame: None,
            frame_seq: 0,
            last_input: InputFrame::neutral(),
            last_video_codec: VideoCodec::RawRgba,
            dos_cow_save_path: None,
            fmtowns_cow_save_path: None,
            fmtowns_cmos_save_path: None,
            amiga_cow_save_path: None,
        }
    }

    pub fn set_remote_transport(&mut self, transport: Arc<dyn RemoteBlockTransport>) {
        self.remote_transport = Some(transport);
    }

    pub fn set_client_video_capabilities(&mut self, caps: ClientVideoCapabilities) {
        self.encoder.set_client_capabilities(caps);
    }

    #[inline]
    pub fn gpu_backend(&self) -> GpuBackendKind {
        self.renderer.backend_kind()
    }

    #[inline]
    pub fn jit_backend(&self) -> JitBackendKind {
        self.jit_backend
    }

    #[inline]
    pub fn rewind_cap_mb(&self) -> u32 {
        self.rewind_cap_mb
    }

    #[inline]
    pub fn active_system(&self) -> Option<SystemId> {
        self.active_system
    }

    #[inline]
    pub fn frames_emitted(&self) -> u32 {
        self.frame_seq
    }

    #[inline]
    pub fn has_local_library(&self) -> bool {
        self.media_manager.has_local_library()
    }

    #[inline]
    fn upscaled_2d_dims(
        &self,
        display_id: u8,
        supports_gpu_3d: bool,
        width: u16,
        height: u16,
    ) -> (u16, u16) {
        if display_id == 0 && supports_gpu_3d && self.internal_3d_scale > 1 {
            let sw = width.saturating_mul(u16::from(self.internal_3d_scale));
            let sh = height.saturating_mul(u16::from(self.internal_3d_scale));
            if sw <= MAX_UPSCALED_2D_WIDTH && sh <= MAX_UPSCALED_2D_HEIGHT {
                return (sw, sh);
            }
        }
        (width, height)
    }

    /// Updates host audio ring-buffer fill ratio for Dynamic Rate Control (DRC).
    pub fn handle_audio_watermark(&mut self, wm: AudioWatermark) {
        self.audio_sink.set_fill_ratio(wm.fill_ratio());
    }

    /// Executes one frame for `input_pkt`, renders via host `wgpu`, encodes adaptively,
    /// and returns the ordered outbound wire messages (`VideoPacket`(s), `AudioPacket`, `FrameMeta`).
    pub fn step_input_packet(
        &mut self,
        input_pkt: InputPacket,
    ) -> Result<Vec<ServerMessage>, ServerError> {
        self.last_input = input_pkt.frame;
        let machine = self.machine.as_mut().ok_or_else(|| {
            ServerError::Session(String::from("no system loaded; send load_system first"))
        })?;

        self.framebuffer.begin_frame();
        self.audio_sink.clear();
        self.gpu_commands.clear();

        let core_start = Instant::now();
        let stats = {
            let mut ctx = FrameContext::new(
                &self.last_input,
                &mut self.framebuffer,
                &mut self.audio_sink,
            );
            if machine.descriptor().supports_gpu_3d {
                ctx = ctx.with_gpu_commands(&mut self.gpu_commands);
            }
            machine.run_frame(&mut ctx)?
        };
        let core_ms = core_start.elapsed().as_secs_f32() * 1000.0;

        self.frame_seq = self.frame_seq.wrapping_add(1);
        let frame_seq = self.frame_seq;

        // Record into high-RAM Rewind ring (non-fatal if disabled or unsupported).
        if machine.descriptor().supports_save_state && self.rewind.config().enabled {
            let _ = self.rewind.record_machine_frame(
                machine.as_mut(),
                stats.frame_number,
                self.last_input,
            );
        }

        let mut messages = Vec::with_capacity(4);
        let mut total_gpu_ms = 0.0f32;
        let mut total_encode_ms = 0.0f32;
        let mut primary_codec = self.last_video_codec;

        // Render and encode presented displays (display 0 primary, display 1 secondary e.g. NDS/DC VMU).
        // N64, Dreamcast, and Saturn always route non-empty `WGP1` frames through
        // `HostWgpuRenderer::execute_wgp1` even at `internalScale == 1` so N64 Compute LLE/HLE RDP,
        // DC PVR2 OIT + Modifier Volumes, and Saturn VDP1 (`SHADER_SATURN_VDP1`) Virtual RTT
        // pipelines stay live at 1×..4×.
        let always_wgp1_3d = matches!(
            self.active_system,
            Some(SystemId::N64 | SystemId::Dc | SystemId::Saturn)
        );
        let supports_gpu_3d = machine.descriptor().supports_gpu_3d;
        let use_wgp1_3d = supports_gpu_3d
            && !self.gpu_commands.is_empty()
            && (self.internal_3d_scale > 1 || always_wgp1_3d);
        let primary_fb2d_sig = self.framebuffer.meta(0).and_then(|meta| {
            if meta.presented && meta.width > 0 && meta.height > 0 {
                self.framebuffer
                    .presented_pixels(0)
                    .map(|px| (meta.width, meta.height, hash_framebuffer_bytes(px)))
            } else {
                None
            }
        });

        for display_id in 0..2u8 {
            if display_id == 0 && use_wgp1_3d {
                if let Ok(r3d) = self
                    .renderer
                    .execute_wgp1(self.gpu_commands.as_bytes(), self.internal_3d_scale)
                {
                    total_gpu_ms += r3d.metrics.gpu_ms;
                    let enc = self
                        .encoder
                        .encode_rgba(frame_seq, 0, r3d.width, r3d.height, &r3d.rgba)?;
                    total_encode_ms += enc.encode_ms;
                    primary_codec = enc.packet.header.codec;
                    self.cached_3d_frame = Some(Cached3dFrame {
                        width: r3d.width,
                        height: r3d.height,
                        rgba: r3d.rgba,
                        fb2d_sig: primary_fb2d_sig,
                    });
                    messages.push(ServerMessage::VideoPacket(enc.packet));
                    continue;
                }
                self.cached_3d_frame = None;
            } else if display_id == 0 && self.gpu_commands.is_empty() {
                if let Some(ref cached) = self.cached_3d_frame {
                    // Retain the last rendered scaled WGP1 3D framebuffer on static/idle frames
                    // (e.g. HelloWorldRDP at 2×–4×) instead of snapping resolution back down to 1×.
                    if primary_fb2d_sig.is_none() || primary_fb2d_sig == cached.fb2d_sig {
                        let enc = self.encoder.encode_rgba(
                            frame_seq,
                            0,
                            cached.width,
                            cached.height,
                            &cached.rgba,
                        )?;
                        total_encode_ms += enc.encode_ms;
                        primary_codec = enc.packet.header.codec;
                        messages.push(ServerMessage::VideoPacket(enc.packet));
                        continue;
                    }
                }
                // Genuine CPU-drawn 2D screen update: drop stale 3D cache and render 2D below.
                self.cached_3d_frame = None;
            }

            if let Some(meta) = self.framebuffer.meta(display_id) {
                if meta.presented && meta.width > 0 && meta.height > 0 {
                    if let Some(pixels) = self.framebuffer.presented_pixels(display_id) {
                        let (out_w, out_h) = self.upscaled_2d_dims(
                            display_id,
                            supports_gpu_3d,
                            meta.width,
                            meta.height,
                        );
                        let rendered = self.renderer.render_2d(
                            meta.width,
                            meta.height,
                            meta.format,
                            pixels,
                            out_w,
                            out_h,
                            frame_seq,
                        )?;
                        total_gpu_ms += rendered.gpu_ms;
                        let enc = self.encoder.encode_rgba(
                            frame_seq,
                            display_id,
                            rendered.width,
                            rendered.height,
                            &rendered.rgba,
                        )?;
                        total_encode_ms += enc.encode_ms;
                        if display_id == 0 {
                            primary_codec = enc.packet.header.codec;
                        }
                        messages.push(ServerMessage::VideoPacket(enc.packet));
                    }
                }
            }
        }
        self.last_video_codec = primary_codec;

        // Emit uncompressed 48 kHz stereo PCM AudioPacket.
        let audio_pkt = match self.audio_format {
            AudioSampleFormat::F32Le => AudioPacket::from_stereo_f32(
                frame_seq,
                CANONICAL_SAMPLE_RATE_HZ,
                self.audio_sink.samples(),
            ),
            AudioSampleFormat::I16Le => AudioPacket::from_stereo_f32_as_i16(
                frame_seq,
                CANONICAL_SAMPLE_RATE_HZ,
                self.audio_sink.samples(),
            ),
        };
        messages.push(ServerMessage::AudioPacket(audio_pkt));

        // Emit exact 48-byte FrameMeta telemetry & 4P rumble packet.
        let rw_stats = self.rewind.stats();
        let mut flags = 0u8;
        if stats.persistent_dirty {
            flags |= FRAME_META_FLAG_PERSISTENT_DIRTY;
        }
        if self.rewind.config().enabled {
            flags |= FRAME_META_FLAG_REWIND_ACTIVE;
        }
        let meta = FrameMeta {
            frame_seq,
            rumble: stats.rumble,
            core_ms,
            gpu_ms: total_gpu_ms,
            encode_ms: total_encode_ms,
            jit_mode: JitMode::from_backend(self.jit_backend),
            video_tier: primary_codec,
            gpu_backend: self.renderer.backend_kind(),
            flags,
            rewind_used_kib: (rw_stats.memory_usage_bytes / 1024) as u32,
            rewind_cap_kib: (rw_stats.max_bytes / 1024) as u32,
            rewind_frames: rw_stats.total_frames_rewindable as u32,
            cycles_executed: stats.cycles_executed,
        };
        messages.push(ServerMessage::FrameMeta(meta));

        Ok(messages)
    }

    /// Handles a Channel 0 `ControlReq` RPC and returns `(ControlResp, extra_outbound_messages)`.
    pub fn handle_control_req(
        &mut self,
        req: &ControlReqPayload,
    ) -> (ControlRespPayload, Vec<ServerMessage>) {
        let Some(op) = req.parsed_op() else {
            return (
                ControlRespPayload::err(req.req_id, format!("unsupported control op '{}'", req.op)),
                Vec::new(),
            );
        };

        let mut extra = Vec::new();
        let outcome = match op {
            ControlOp::Ping => {
                let mut out = serde_json::json!({
                    "pong": true,
                    "protocolVersion": LOCAL_SERVER_PROTOCOL_VERSION,
                    "activeSystem": self.active_system.map(SystemId::as_str),
                });
                self.attach_phase21_runtime_status(&mut out);
                Ok(out)
            }
            ControlOp::ListLibrary => self.op_list_library(),
            ControlOp::LoadSystem => self.op_load_system(&req.params),
            ControlOp::Reset => self.op_reset(&req.params),
            ControlOp::SetConfig => self.op_set_config(&req.params),
            ControlOp::SaveState => self.op_save_state(&req.params),
            ControlOp::LoadState => self.op_load_state(&req.params),
            ControlOp::SyncCheats => self.op_sync_cheats(&req.params),
            ControlOp::RewindOp => self.op_rewind(&req.params, &mut extra),
            ControlOp::DebugRpc => self.op_debug_rpc(&req.params),
            ControlOp::MountFirmware => self.op_mount_firmware(&req.params),
            ControlOp::SetVideoMode => self.op_set_video_mode(&req.params),
            ControlOp::MountDragMedia => self.op_mount_drag_media(&req.params),
            ControlOp::EjectMedia => self.op_eject_media(&req.params),
        };

        let resp = match outcome {
            Ok(result) => ControlRespPayload::ok(req.req_id, result),
            Err(err) => ControlRespPayload::err(req.req_id, err.to_string()),
        };
        (resp, extra)
    }

    /// Appends live Phase 21 runtime status fields (`atariActiveModel` for Atari 2600/7800 and
    /// `lynxEffectiveOrientation` + `effectiveOrientation` for Atari Lynx) so LocalServer
    /// responses match `WasmHybridCore` 1:1.
    fn attach_phase21_runtime_status(&self, out: &mut serde_json::Value) {
        let Some(machine) = self.machine.as_deref() else {
            return;
        };
        match self.active_system {
            Some(SystemId::Atari) => {
                if let Some(snap) = inspect_atari_runtime_config(machine) {
                    out["atariActiveModel"] = serde_json::json!(snap.active_model);
                }
            }
            Some(SystemId::Lynx) => {
                if let Some(snap) = inspect_lynx_runtime_config(machine) {
                    out["lynxEffectiveOrientation"] =
                        serde_json::json!(snap.effective_orientation);
                    out["effectiveOrientation"] = serde_json::json!(snap.effective_orientation);
                }
            }
            _ => {}
        }
    }

    fn attach_jailed_save_slot(
        &mut self,
        machine: &mut dyn NativeMachine,
        system: SystemId,
        save_rel: &str,
        save_slot: u8,
    ) -> Result<(), ServerError> {
        if system == SystemId::Dos && save_slot == 2 {
            let jail = self.media_manager.saves_dir.as_ref().ok_or_else(|| {
                ServerError::Security(String::from(
                    "--saves-dir is not configured on this server",
                ))
            })?;
            let target = jail.resolve_for_write(save_rel)?;
            if target.is_file() {
                let bytes = std::fs::read(&target)?;
                if !bytes.is_empty() {
                    if let Err(err) = import_dos_cow_overlay(machine, 2, &bytes) {
                        eprintln!(
                            "warning: ignoring corrupt/mismatched DOS WCOV overlay '{}': {err}; resetting to clean empty overlay",
                            target.display()
                        );
                        let _ = import_dos_cow_overlay(machine, 2, &[]);
                    }
                }
            }
            self.dos_cow_save_path = Some(target);
        } else if system == SystemId::FmTowns && save_slot == 3 {
            let jail = self.media_manager.saves_dir.as_ref().ok_or_else(|| {
                ServerError::Security(String::from(
                    "--saves-dir is not configured on this server",
                ))
            })?;
            let target = jail.resolve_for_write(save_rel)?;
            if target.is_file() {
                let bytes = std::fs::read(&target)?;
                if !bytes.is_empty() {
                    if let Err(err) = import_fmtowns_cow_overlay(machine, 3, &bytes) {
                        eprintln!(
                            "warning: ignoring corrupt/mismatched FM Towns WCOV overlay '{}': {err}; resetting to clean empty overlay",
                            target.display()
                        );
                        let _ = import_fmtowns_cow_overlay(machine, 3, &[]);
                    }
                }
            }
            self.fmtowns_cow_save_path = Some(target);
        } else if system == SystemId::FmTowns && save_slot == 4 {
            let jail = self.media_manager.saves_dir.as_ref().ok_or_else(|| {
                ServerError::Security(String::from(
                    "--saves-dir is not configured on this server",
                ))
            })?;
            let target = jail.resolve_for_write(save_rel)?;
            if target.is_file() {
                let bytes = std::fs::read(&target)?;
                if !bytes.is_empty() {
                    machine.mount_media(4, Box::new(MemoryBlockStorage::new_read_only(bytes)))?;
                }
            }
            self.fmtowns_cmos_save_path = Some(target);
        } else if system == SystemId::Amiga && save_slot == 4 {
            let jail = self.media_manager.saves_dir.as_ref().ok_or_else(|| {
                ServerError::Security(String::from(
                    "--saves-dir is not configured on this server",
                ))
            })?;
            let target = jail.resolve_for_write(save_rel)?;
            if target.is_file() {
                let bytes = std::fs::read(&target)?;
                if !bytes.is_empty() {
                    if let Err(err) = import_amiga_cow_overlay(machine, 4, &bytes) {
                        eprintln!(
                            "warning: ignoring corrupt/mismatched Amiga WCOV overlay '{}': {err}; resetting to clean empty overlay",
                            target.display()
                        );
                        let _ = import_amiga_cow_overlay(machine, 4, &[]);
                    }
                }
            }
            self.amiga_cow_save_path = Some(target);
        } else {
            let save_storage =
                self.media_manager
                    .open_jailed_save_for_slot(save_rel, system, save_slot)?;
            machine.mount_media(save_slot, save_storage)?;
        }
        Ok(())
    }

    /// Flushes persistent storage (SRAM, BRAM, sparse `WCOV` CoW HDD overlays, and FM Towns CMOS)
    /// when disconnecting, remounting primary media, or unloading a system.
    pub fn flush_persistent(&mut self) {
        if let Some(machine) = self.machine.as_mut() {
            if self.active_system == Some(SystemId::Dos) {
                if let Some(ref cow_path) = self.dos_cow_save_path {
                    if let Some(bytes) = export_dos_cow_overlay(machine.as_ref(), 2) {
                        if !bytes.is_empty() {
                            if let Some(parent) = cow_path.parent() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            let _ = std::fs::write(cow_path, &bytes);
                        }
                    }
                }
            } else if self.active_system == Some(SystemId::FmTowns) {
                if let Some(ref cow_path) = self.fmtowns_cow_save_path {
                    if let Some(bytes) = export_fmtowns_cow_overlay(machine.as_ref(), 3) {
                        if !bytes.is_empty() {
                            if let Some(parent) = cow_path.parent() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            let _ = std::fs::write(cow_path, &bytes);
                        }
                    }
                }
                if let Some(ref cmos_path) = self.fmtowns_cmos_save_path {
                    if fmtowns_media_slot_dirty(machine.as_ref(), 4) {
                        if let Some(bytes) = export_fmtowns_media_bytes(machine.as_mut(), 4) {
                            if !bytes.is_empty() {
                                if let Some(parent) = cmos_path.parent() {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                                let _ = std::fs::write(cmos_path, &bytes);
                            }
                        }
                    }
                }
            } else if self.active_system == Some(SystemId::Amiga) {
                if let Some(ref cow_path) = self.amiga_cow_save_path {
                    if let Some(bytes) = export_amiga_cow_overlay(machine.as_ref(), 4) {
                        if !bytes.is_empty() {
                            if let Some(parent) = cow_path.parent() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            let _ = std::fs::write(cow_path, &bytes);
                        }
                    }
                }
            }
            let _ = machine.flush_persistent_storage();
        }
    }

    fn op_list_library(&self) -> Result<serde_json::Value, ServerError> {
        let items = self.media_manager.list_library()?;
        Ok(serde_json::json!({
            "hasLocalLibrary": self.media_manager.has_local_library(),
            "items": items,
        }))
    }

    fn op_load_system(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, ServerError> {
        let load: LoadSystemParams = serde_json::from_value(params.clone())?;
        let system = SystemId::from_slug(&load.system)
            .ok_or_else(|| ServerError::Session(format!("unknown system '{}'", load.system)))?;

        self.flush_persistent();
        self.dos_cow_save_path = None;
        self.fmtowns_cow_save_path = None;
        self.fmtowns_cmos_save_path = None;
        self.amiga_cow_save_path = None;

        let use_native_jit = self.jit_backend == JitBackendKind::Cranelift;
        let mut machine = create_native_machine_with_jit(system, &load, use_native_jit)?;
        self.internal_3d_scale = if system == SystemId::Saturn {
            load.saturn_scale.or(load.internal_scale)
        } else {
            load.internal_scale
        }
        .unwrap_or(1)
        .clamp(1, 4);

        // Mount jailed local ROM, inline base64 ROM, or optional clean-room synthetic smoke ROM.
        let mut mounted_slot_id: Option<u32> = None;
        if let Some(rel_path) = load.path.as_deref().or(load.rel_path.as_deref()) {
            let slot = self.mount_jailed_rom_into(machine.as_mut(), system, rel_path)?;
            mounted_slot_id = Some(u32::from(slot));
        } else if let Some(ref b64) = load.rom_base64 {
            let bytes = BASE64_STD
                .decode(b64.trim())
                .map_err(|e| ServerError::Protocol(format!("invalid romBase64: {e}")))?;
            if bytes.len() as u64 > DRAG_INLINE_THRESHOLD_BYTES {
                return Err(ServerError::Session(String::from(
                    "inline ROM exceeds 64 MiB limit; use remote-chunks mode",
                )));
            }
            if looks_like_ascii_cue_sheet(&bytes) {
                return Err(ServerError::Session(String::from(RAW_CUE_DRAG_ERROR)));
            }
            let slot0_writable = machine
                .descriptor()
                .media_slots
                .iter()
                .find(|s| s.slot_id == 0)
                .is_some_and(|s| s.writable);
            let storage = if slot0_writable {
                MemoryBlockStorage::new_writable(bytes)
            } else {
                MemoryBlockStorage::new_read_only(bytes)
            };
            machine.mount_media(0, Box::new(storage))?;
            mounted_slot_id = Some(0);
        } else if load.synthetic_smoke {
            mount_synthetic_smoke(machine.as_mut(), system)?;
            if matches!(
                system,
                SystemId::Nes
                    | SystemId::Nds
                    | SystemId::Psp
                    | SystemId::Md
                    | SystemId::Sms
                    | SystemId::N64
            ) {
                mounted_slot_id = Some(0);
            }
        }

        // Attach jailed save slot(s) (SRAM / BRAM / EEPROM / Atari 7800 HSC NVRAM + SaveKey
        // EEPROM / sparse WCOV CoW overlay / FM Towns CMOS) if requested and `--saves-dir` is
        // configured. Supports `savePath`, `hscSavePath`, and `auxSavePaths` simultaneously.
        let save_bindings = collect_load_system_save_slots(system, &load)?;
        for (save_slot, save_rel) in &save_bindings {
            self.attach_jailed_save_slot(machine.as_mut(), system, save_rel, *save_slot)?;
        }

        let desc = machine.descriptor();
        self.framebuffer = allocate_framebuffer_for_descriptor(desc);
        self.rewind.set_config(RewindConfig {
            enabled: true,
            stride: desc.default_rewind_stride.clamp(1, 10),
            max_bytes: self.rewind_cap_mb as usize * 1024 * 1024,
            schema_version: CURRENT_SAVESTATE_SCHEMA,
        });
        self.rewind.clear();
        self.encoder.reset_all_displays();
        self.cached_3d_frame = None;
        self.cheats.clear();
        self.frame_seq = 0;

        let desc_json = serde_json::to_value(desc)?;
        self.machine = Some(machine);
        self.active_system = Some(system);

        let mut out = serde_json::json!({
            "system": system.as_str(),
            "descriptor": desc_json,
            "rewindCapMb": self.rewind_cap_mb,
            "gpuBackend": self.renderer.backend_kind().as_str(),
            "jitBackend": self.jit_backend.as_str(),
        });
        if let Some(slot_id) = mounted_slot_id {
            out["mountedSlotId"] = serde_json::json!(slot_id);
        }
        if !save_bindings.is_empty() {
            let slots: Vec<u8> = save_bindings.iter().map(|(s, _)| *s).collect();
            out["mountedSaveSlots"] = serde_json::json!(slots);
        }
        self.attach_phase21_runtime_status(&mut out);
        Ok(out)
    }

    fn mount_jailed_rom_into(
        &self,
        machine: &mut dyn NativeMachine,
        system: SystemId,
        rel_path: &str,
    ) -> Result<u8, ServerError> {
        let (canonical, storage) = self.media_manager.open_jailed_rom(rel_path)?;
        let slot_id = resolve_media_slot_for_path(system, &canonical);
        let ext = canonical
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if ext == "cue" {
            let cue_text = std::fs::read_to_string(&canonical)?;
            if mount_cue_disc(machine, system, &cue_text, |track_filename| {
                self.media_manager
                    .open_jailed_cue_track(&canonical, track_filename)
            })? {
                return Ok(slot_id);
            }
        }

        if ext == "gdi" {
            let gdi_text = std::fs::read_to_string(&canonical)?;
            if mount_gdi_disc(machine, system, &gdi_text, |track_filename| {
                self.media_manager
                    .open_jailed_cue_track(&canonical, track_filename)
            })? {
                return Ok(slot_id);
            }
        }

        if ext == "m3u" {
            let m3u_text = std::fs::read_to_string(&canonical)?;
            let mut security_err: Option<ServerError> = None;
            let mount_res = mount_m3u_playlist(machine, system, &m3u_text, |entry_rel| {
                let entry_canonical = match self
                    .media_manager
                    .resolve_jailed_playlist_entry(&canonical, entry_rel)
                {
                    Ok(p) => p,
                    Err(err @ ServerError::Security(_)) => {
                        let msg = err.to_string();
                        security_err = Some(err);
                        return Err(msg);
                    }
                    Err(err) => return Err(err.to_string()),
                };
                let entry_ext = entry_canonical
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if entry_ext == "cue" {
                    let cue_text = std::fs::read_to_string(&entry_canonical)
                        .map_err(|e| format!("failed to read '{entry_rel}': {e}"))?;
                    let media_mgr = &self.media_manager;
                    Ok(M3uDiscSource::CueSheet {
                        cue_text,
                        open_track: Box::new(move |track_filename| {
                            media_mgr
                                .open_jailed_cue_track(&entry_canonical, track_filename)
                                .map_err(|e| e.to_string())
                        }),
                    })
                } else {
                    let entry_storage = self
                        .media_manager
                        .open_jailed_canonical_rom(&entry_canonical)
                        .map_err(|e| e.to_string())?;
                    Ok(M3uDiscSource::SingleFile(entry_storage))
                }
            });
            match mount_res {
                Ok(true) => return Ok(slot_id),
                Ok(false) => {}
                Err(err) => {
                    if let Some(sec) = security_err {
                        return Err(sec);
                    }
                    return Err(ServerError::Engine(err));
                }
            }
        }

        machine.mount_media(slot_id, storage)?;
        Ok(slot_id)
    }

    fn op_reset(&mut self, params: &serde_json::Value) -> Result<serde_json::Value, ServerError> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| ServerError::Session(String::from("no system loaded")))?;
        let kind_str = params
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("hard");
        let kind = if kind_str.eq_ignore_ascii_case("soft") {
            ResetKind::Soft
        } else {
            ResetKind::Hard
        };
        machine.reset(kind);
        self.rewind.clear();
        self.encoder.reset_all_displays();
        self.cached_3d_frame = None;
        let mut out = serde_json::json!({ "reset": kind_str });
        self.attach_phase21_runtime_status(&mut out);
        Ok(out)
    }

    fn op_set_config(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, ServerError> {
        let mut invalidate_cached_3d = false;
        let mut shader_result = None;
        if let Some(custom_json) = params
            .get("customShaderJson")
            .or_else(|| params.get("custom_shader_json"))
            .and_then(|v| v.as_str())
        {
            shader_result = Some(self.renderer.set_custom_shader_json(custom_json));
            invalidate_cached_3d = true;
        } else if let Some(shader_slug) = params.get("shader").and_then(|v| v.as_str()) {
            let shader = BuiltInPostShader::from_slug(shader_slug)
                .ok_or_else(|| ServerError::Config(format!("unknown shader '{shader_slug}'")))?;
            let custom_params = params
                .get("shaderParams")
                .or_else(|| params.get("shader_params"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    let mut p = shader.default_params();
                    for (i, item) in arr.iter().take(4).enumerate() {
                        if let Some(n) = item.as_f64() {
                            p[i] = n as f32;
                        }
                    }
                    p
                });
            shader_result = Some(self.renderer.set_built_in_shader(shader, custom_params));
            invalidate_cached_3d = true;
        }

        if let Some(lcd_gamma) = params
            .get("lcdGamma")
            .or_else(|| params.get("lcd_gamma"))
            .and_then(|v| v.as_bool())
        {
            self.renderer.set_lcd_gamma(lcd_gamma);
            invalidate_cached_3d = true;
        }

        let n64_video_obj = params
            .get("n64VideoOptions")
            .or_else(|| params.get("n64_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let dc_video_obj = params
            .get("dcVideoOptions")
            .or_else(|| params.get("dc_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let saturn_video_obj = params
            .get("saturnVideoOptions")
            .or_else(|| params.get("saturn_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let sega32x_video_obj = params
            .get("sega32xVideoOptions")
            .or_else(|| params.get("sega32x_video_options"))
            .or_else(|| params.get("32xVideoOptions"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let neogeo_video_obj = params
            .get("neogeoVideoOptions")
            .or_else(|| params.get("neogeo_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let cps_video_obj = params
            .get("cpsVideoOptions")
            .or_else(|| params.get("cps_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let ws_video_obj = params
            .get("wsVideoOptions")
            .or_else(|| params.get("ws_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let ngp_video_obj = params
            .get("ngpVideoOptions")
            .or_else(|| params.get("ngp_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let vb_video_obj = params
            .get("vbVideoOptions")
            .or_else(|| params.get("vb_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let mcd_video_obj = params
            .get("mcdVideoOptions")
            .or_else(|| params.get("mcd_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let c64_video_obj = params
            .get("c64VideoOptions")
            .or_else(|| params.get("c64_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let amiga_video_obj = params
            .get("amigaVideoOptions")
            .or_else(|| params.get("amiga_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let coleco_video_obj = params
            .get("colecoVideoOptions")
            .or_else(|| params.get("coleco_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let atari_video_obj = params
            .get("atariVideoOptions")
            .or_else(|| params.get("atari_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let lynx_video_obj = params
            .get("lynxVideoOptions")
            .or_else(|| params.get("lynx_video_options"))
            .or_else(|| params.get("videoOptions"))
            .or_else(|| params.get("video_options"))
            .and_then(|v| v.as_object());

        let mut scale_updated: Option<u8> = None;
        if let Some(scale) = params
            .get("internalScale")
            .or_else(|| params.get("internal_scale"))
            .or_else(|| params.get("saturnScale"))
            .or_else(|| params.get("saturn_scale"))
            .or_else(|| {
                n64_video_obj.and_then(|obj| {
                    obj.get("internalScale")
                        .or_else(|| obj.get("internal_scale"))
                })
            })
            .or_else(|| {
                dc_video_obj.and_then(|obj| {
                    obj.get("internalScale")
                        .or_else(|| obj.get("internal_scale"))
                })
            })
            .or_else(|| {
                saturn_video_obj.and_then(|obj| {
                    obj.get("internalScale")
                        .or_else(|| obj.get("internal_scale"))
                })
            })
            .and_then(|v| v.as_u64())
        {
            let clamped = (scale as u8).clamp(1, 4);
            if clamped != self.internal_3d_scale {
                invalidate_cached_3d = true;
            }
            self.internal_3d_scale = clamped;
            scale_updated = Some(clamped);
        }

        // Parse N64 runtime config RPC fields (camelCase + snake_case aliases).
        let mut n64_update = N64RuntimeConfigUpdate {
            rsp_mode: params
                .get("n64RspMode")
                .or_else(|| params.get("rspMode"))
                .or_else(|| params.get("n64_rsp_mode"))
                .or_else(|| params.get("rsp_mode"))
                .and_then(|v| v.as_str())
                .map(str::to_string),
            rdp_mode: params
                .get("n64RdpMode")
                .or_else(|| params.get("rdpMode"))
                .or_else(|| params.get("n64_rdp_mode"))
                .or_else(|| params.get("rdp_mode"))
                .or_else(|| {
                    n64_video_obj.and_then(|obj| {
                        obj.get("rdpMode")
                            .or_else(|| obj.get("rdp_mode"))
                            .or_else(|| obj.get("n64RdpMode"))
                    })
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            expansion_pak: params
                .get("n64ExpansionPak")
                .or_else(|| params.get("expansionPak"))
                .or_else(|| params.get("n64_expansion_pak"))
                .or_else(|| params.get("expansion_pak"))
                .and_then(|v| v.as_bool()),
            region: params
                .get("n64Region")
                .or_else(|| params.get("n64_region"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::N64) {
                        params.get("region")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            internal_scale: scale_updated,
            vi_aa_divot: params
                .get("viAaDivot")
                .or_else(|| params.get("n64ViAaDivot"))
                .or_else(|| params.get("vi_aa_divot"))
                .or_else(|| params.get("n64_vi_aa_divot"))
                .or_else(|| {
                    n64_video_obj
                        .and_then(|obj| obj.get("viAaDivot").or_else(|| obj.get("vi_aa_divot")))
                })
                .and_then(|v| v.as_bool()),
            vi_gamma: params
                .get("viGamma")
                .or_else(|| params.get("n64ViGamma"))
                .or_else(|| params.get("vi_gamma"))
                .or_else(|| params.get("n64_vi_gamma"))
                .or_else(|| {
                    n64_video_obj.and_then(|obj| obj.get("viGamma").or_else(|| obj.get("vi_gamma")))
                })
                .and_then(|v| v.as_bool()),
            widescreen_16x9: params
                .get("widescreen16x9")
                .or_else(|| params.get("n64Widescreen16x9"))
                .or_else(|| params.get("widescreen_16x9"))
                .or_else(|| params.get("n64_widescreen"))
                .or_else(|| {
                    n64_video_obj.and_then(|obj| {
                        obj.get("widescreen16x9")
                            .or_else(|| obj.get("widescreen_16x9"))
                    })
                })
                .and_then(|v| v.as_bool()),
            controller_paks: Vec::new(),
        };

        if let Some(paks_val) = params
            .get("controllerPaks")
            .or_else(|| params.get("n64ControllerPaks"))
            .or_else(|| params.get("controller_paks"))
            .or_else(|| params.get("controllerPak"))
            .or_else(|| params.get("n64ControllerPak"))
            .or_else(|| params.get("controller_pak"))
        {
            parse_controller_paks_param(paks_val, &mut n64_update.controller_paks)?;
        }

        // Parse Sega Dreamcast runtime config RPC fields (all 8 locked web keys + snake_case aliases).
        let mut dc_update = DcRuntimeConfigUpdate {
            region: params
                .get("dcRegion")
                .or_else(|| params.get("dc_region"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Dc) {
                        params.get("region")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            cable: params
                .get("dcCable")
                .or_else(|| params.get("dc_cable"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Dc) {
                        params.get("cable")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            internal_scale: scale_updated,
            oit_enabled: params
                .get("dcOitEnabled")
                .or_else(|| params.get("dc_oit_enabled"))
                .or_else(|| params.get("oitEnabled"))
                .or_else(|| params.get("oit_enabled"))
                .or_else(|| {
                    dc_video_obj
                        .and_then(|obj| obj.get("oitEnabled").or_else(|| obj.get("oit_enabled")))
                })
                .and_then(|v| v.as_bool()),
            modifier_volumes: params
                .get("dcModifierVolumes")
                .or_else(|| params.get("dc_modifier_volumes"))
                .or_else(|| params.get("modifierVolumes"))
                .or_else(|| params.get("modifier_volumes"))
                .or_else(|| {
                    dc_video_obj.and_then(|obj| {
                        obj.get("modifierVolumes")
                            .or_else(|| obj.get("modifier_volumes"))
                    })
                })
                .and_then(|v| v.as_bool()),
            widescreen_16x9: params
                .get("dcWidescreen16x9")
                .or_else(|| params.get("dc_widescreen_16x9"))
                .or_else(|| params.get("dc_widescreen"))
                .or_else(|| params.get("widescreen16x9"))
                .or_else(|| params.get("widescreen_16x9"))
                .or_else(|| {
                    dc_video_obj.and_then(|obj| {
                        obj.get("widescreen16x9")
                            .or_else(|| obj.get("widescreen_16x9"))
                    })
                })
                .and_then(|v| v.as_bool()),
            show_vmu_lcd: params
                .get("dcShowVmuLcd")
                .or_else(|| params.get("dc_show_vmu_lcd"))
                .or_else(|| params.get("showVmuLcd"))
                .or_else(|| params.get("show_vmu_lcd"))
                .or_else(|| {
                    dc_video_obj
                        .and_then(|obj| obj.get("showVmuLcd").or_else(|| obj.get("show_vmu_lcd")))
                })
                .and_then(|v| v.as_bool()),
            maple_ports: Vec::new(),
        };

        if let Some(maple_val) = params
            .get("dcMaplePorts")
            .or_else(|| params.get("dc_maple_ports"))
            .or_else(|| params.get("dcMaplePort"))
            .or_else(|| params.get("dc_maple_port"))
            .or_else(|| params.get("maplePorts"))
            .or_else(|| params.get("maple_ports"))
        {
            parse_dc_maple_ports_param(maple_val, &mut dc_update.maple_ports)?;
        }

        // Parse Sega Saturn runtime config RPC fields (all keys from saturn-control.ts & shell-policy.ts + snake_case aliases).
        let saturn_deinterlace_bob = if let Some(b) = params
            .get("saturnDeinterlaceBob")
            .or_else(|| params.get("saturn_deinterlace_bob"))
            .or_else(|| params.get("deinterlaceBob"))
            .or_else(|| params.get("deinterlace_bob"))
            .or_else(|| {
                saturn_video_obj.and_then(|obj| {
                    obj.get("deinterlaceBob")
                        .or_else(|| obj.get("deinterlace_bob"))
                })
            })
            .and_then(|v| v.as_bool())
        {
            Some(b)
        } else if let Some(raw) = params
            .get("saturnDeinterlace")
            .or_else(|| params.get("saturn_deinterlace"))
            .or_else(|| {
                if self.active_system == Some(SystemId::Saturn) {
                    params.get("deinterlace")
                } else {
                    None
                }
            })
            .or_else(|| saturn_video_obj.and_then(|obj| obj.get("deinterlace")))
            .and_then(|v| v.as_str())
        {
            match raw.trim().to_ascii_lowercase().as_str() {
                "bob" => Some(true),
                "weave" => Some(false),
                _ => {
                    return Err(ServerError::Config(format!(
                        "unknown Saturn deinterlace mode '{raw}' (expected 'weave' or 'bob')"
                    )));
                }
            }
        } else {
            None
        };

        let saturn_update = SaturnRuntimeConfigUpdate {
            region: params
                .get("saturnRegion")
                .or_else(|| params.get("saturn_region"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Saturn) {
                        params.get("region")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            cart_slot: params
                .get("saturnCartSlot")
                .or_else(|| params.get("saturn_cart_slot"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Saturn) {
                        params.get("cartSlot").or_else(|| params.get("cart_slot"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            pad_mode: params
                .get("saturnPadMode")
                .or_else(|| params.get("saturn_pad_mode"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Saturn) {
                        params.get("padMode").or_else(|| params.get("pad_mode"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            internal_scale: scale_updated,
            mesh_smooth_alpha: params
                .get("saturnMeshSmoothAlpha")
                .or_else(|| params.get("saturn_mesh_smooth_alpha"))
                .or_else(|| params.get("saturnMeshSmooth"))
                .or_else(|| params.get("saturn_mesh_smooth"))
                .or_else(|| params.get("meshSmoothAlpha"))
                .or_else(|| params.get("mesh_smooth_alpha"))
                .or_else(|| {
                    saturn_video_obj.and_then(|obj| {
                        obj.get("meshSmoothAlpha")
                            .or_else(|| obj.get("mesh_smooth_alpha"))
                    })
                })
                .and_then(|v| v.as_bool()),
            deinterlace_bob: saturn_deinterlace_bob,
            use_wasm_jit: params
                .get("saturnWasmJit")
                .or_else(|| params.get("saturn_wasm_jit"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Saturn) {
                        params
                            .get("useWasmJit")
                            .or_else(|| params.get("use_wasm_jit"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
        };

        // Parse Sega 32X runtime config RPC fields (all keys from sega32x-control.ts & shell-policy.ts + snake_case aliases).
        let sega32x_update = Sega32xRuntimeConfigUpdate {
            region: params
                .get("sega32xRegion")
                .or_else(|| params.get("sega32x_region"))
                .or_else(|| params.get("32xRegion"))
                .or_else(|| params.get("32x_region"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Sega32x) {
                        params.get("region")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            pad_mode: params
                .get("sega32xPadMode")
                .or_else(|| params.get("sega32x_pad_mode"))
                .or_else(|| params.get("32xPadMode"))
                .or_else(|| params.get("32x_pad_mode"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Sega32x) {
                        params
                            .get("padMode")
                            .or_else(|| params.get("pad_mode"))
                            .or_else(|| params.get("mode"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            composite_blend: params
                .get("sega32xCompositeBlend")
                .or_else(|| params.get("sega32x_composite_blend"))
                .or_else(|| params.get("32xCompositeBlend"))
                .or_else(|| params.get("32x_composite_blend"))
                .or_else(|| params.get("compositeBlend"))
                .or_else(|| params.get("composite_blend"))
                .or_else(|| {
                    sega32x_video_obj.and_then(|obj| {
                        obj.get("compositeBlend")
                            .or_else(|| obj.get("composite_blend"))
                    })
                })
                .and_then(|v| v.as_bool()),
            use_wasm_jit: params
                .get("sega32xWasmJit")
                .or_else(|| params.get("sega32x_wasm_jit"))
                .or_else(|| params.get("32xWasmJit"))
                .or_else(|| params.get("32x_wasm_jit"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Sega32x) {
                        params
                            .get("useWasmJit")
                            .or_else(|| params.get("use_wasm_jit"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
        };

        // Parse SNK Neo Geo runtime config RPC fields (all 6 locked camelCase keys + snake_case aliases).
        let neogeo_update = NeoGeoRuntimeConfigUpdate {
            machine_mode: params
                .get("neogeoMachineMode")
                .or_else(|| params.get("neogeo_machine_mode"))
                .or_else(|| params.get("neogeoMode"))
                .or_else(|| params.get("neogeo_mode"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::NeoGeo) {
                        params
                            .get("machineMode")
                            .or_else(|| params.get("machine_mode"))
                            .or_else(|| params.get("profile"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            region: params
                .get("neogeoRegion")
                .or_else(|| params.get("neogeo_region"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::NeoGeo) {
                        params.get("region")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            crop_overscan: params
                .get("neogeoCropOverscan")
                .or_else(|| params.get("neogeo_crop_overscan"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::NeoGeo) {
                        params
                            .get("cropOverscan")
                            .or_else(|| params.get("crop_overscan"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    neogeo_video_obj.and_then(|obj| {
                        obj.get("cropOverscan").or_else(|| obj.get("crop_overscan"))
                    })
                })
                .and_then(|v| v.as_bool()),
            sprite_limit: params
                .get("neogeoSpriteLimit")
                .or_else(|| params.get("neogeo_sprite_limit"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::NeoGeo) {
                        params
                            .get("spriteLimit")
                            .or_else(|| params.get("sprite_limit"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    neogeo_video_obj
                        .and_then(|obj| obj.get("spriteLimit").or_else(|| obj.get("sprite_limit")))
                })
                .and_then(|v| v.as_bool()),
            bios_mode: params
                .get("neogeoBiosMode")
                .or_else(|| params.get("neogeo_bios_mode"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::NeoGeo) {
                        params.get("biosMode").or_else(|| params.get("bios_mode"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            dip_switches: params
                .get("neogeoDipSwitches")
                .or_else(|| params.get("neogeo_dip_switches"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::NeoGeo) {
                        params
                            .get("dipSwitches")
                            .or_else(|| params.get("dip_switches"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_u64())
                .map(|v| (v & 0xFF) as u8),
        };

        // Parse Capcom CPS-1 / CPS-2 runtime config RPC fields (all 9 locked camelCase keys + snake_case aliases).
        let cps_update = CpsRuntimeConfigUpdate {
            board: params
                .get("cpsBoard")
                .or_else(|| params.get("cps_board"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Cps) {
                        params.get("board").or_else(|| params.get("profile"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            rotation: params
                .get("cpsRotation")
                .or_else(|| params.get("cps_rotation"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Cps) {
                        params.get("rotation")
                    } else {
                        None
                    }
                })
                .or_else(|| cps_video_obj.and_then(|obj| obj.get("rotation")))
                .and_then(|v| v.as_str())
                .map(str::to_string),
            tate_rotate_controls: params
                .get("cpsTateRotateControls")
                .or_else(|| params.get("cps_tate_rotate_controls"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Cps) {
                        params
                            .get("tateRotateControls")
                            .or_else(|| params.get("tate_rotate_controls"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    cps_video_obj.and_then(|obj| {
                        obj.get("tateRotateControls")
                            .or_else(|| obj.get("tate_rotate_controls"))
                    })
                })
                .and_then(|v| v.as_bool()),
            players: params
                .get("cpsPlayers")
                .or_else(|| params.get("cps_players"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Cps) {
                        params.get("players")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_u64())
                .map(|v| v.min(u64::from(u8::MAX)) as u8),
            region: params
                .get("cpsRegion")
                .or_else(|| params.get("cps_region"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Cps) {
                        params.get("region")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            qsound_echo: params
                .get("cpsQsoundEcho")
                .or_else(|| params.get("cps_qsound_echo"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Cps) {
                        params
                            .get("qsoundEcho")
                            .or_else(|| params.get("qsound_echo"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    cps_video_obj
                        .and_then(|obj| obj.get("qsoundEcho").or_else(|| obj.get("qsound_echo")))
                })
                .and_then(|v| v.as_bool()),
            dip_a: params
                .get("cpsDipA")
                .or_else(|| params.get("cps_dip_a"))
                .and_then(|v| v.as_u64())
                .map(|v| (v & 0xFF) as u8),
            dip_b: params
                .get("cpsDipB")
                .or_else(|| params.get("cps_dip_b"))
                .and_then(|v| v.as_u64())
                .map(|v| (v & 0xFF) as u8),
            dip_c: params
                .get("cpsDipC")
                .or_else(|| params.get("cps_dip_c"))
                .and_then(|v| v.as_u64())
                .map(|v| (v & 0xFF) as u8),
        };

        // Parse Bandai WonderSwan / Color runtime config RPC fields (all 6 locked camelCase keys + snake_case aliases).
        let ws_update = WsRuntimeConfigUpdate {
            model: params
                .get("wsModel")
                .or_else(|| params.get("ws_model"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Ws) {
                        params.get("model").or_else(|| params.get("profile"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            orientation: params
                .get("wsOrientation")
                .or_else(|| params.get("ws_orientation"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Ws) {
                        params.get("orientation")
                    } else {
                        None
                    }
                })
                .or_else(|| ws_video_obj.and_then(|obj| obj.get("orientation")))
                .and_then(|v| v.as_str())
                .map(str::to_string),
            auto_rotate_controls: params
                .get("wsAutoRotateControls")
                .or_else(|| params.get("ws_auto_rotate_controls"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Ws) {
                        params
                            .get("autoRotateControls")
                            .or_else(|| params.get("auto_rotate_controls"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    ws_video_obj.and_then(|obj| {
                        obj.get("autoRotateControls")
                            .or_else(|| obj.get("auto_rotate_controls"))
                    })
                })
                .and_then(|v| v.as_bool()),
            lcd_color_correction: params
                .get("wsLcdColorCorrection")
                .or_else(|| params.get("ws_lcd_color_correction"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Ws) {
                        params
                            .get("lcdColorCorrection")
                            .or_else(|| params.get("lcd_color_correction"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    ws_video_obj.and_then(|obj| {
                        obj.get("lcdColorCorrection")
                            .or_else(|| obj.get("lcd_color_correction"))
                    })
                })
                .and_then(|v| v.as_bool()),
            lcd_persistence: params
                .get("wsLcdPersistence")
                .or_else(|| params.get("ws_lcd_persistence"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Ws) {
                        params
                            .get("lcdPersistence")
                            .or_else(|| params.get("lcd_persistence"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    ws_video_obj.and_then(|obj| {
                        obj.get("lcdPersistence")
                            .or_else(|| obj.get("lcd_persistence"))
                    })
                })
                .and_then(|v| v.as_bool()),
            mono_palette: params
                .get("wsMonoPalette")
                .or_else(|| params.get("ws_mono_palette"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Ws) {
                        params
                            .get("monoPalette")
                            .or_else(|| params.get("mono_palette"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    ws_video_obj
                        .and_then(|obj| obj.get("monoPalette").or_else(|| obj.get("mono_palette")))
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
        };

        // Parse SNK Neo Geo Pocket / Color runtime config RPC fields (all 5 locked camelCase keys + snake_case aliases).
        let ngp_update = NgpRuntimeConfigUpdate {
            model: params
                .get("ngpModel")
                .or_else(|| params.get("ngp_model"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Ngp) {
                        params.get("model").or_else(|| params.get("profile"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            language: params
                .get("ngpLanguage")
                .or_else(|| params.get("ngp_language"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Ngp) {
                        params.get("language")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            lcd_color_correction: params
                .get("ngpLcdColorCorrection")
                .or_else(|| params.get("ngp_lcd_color_correction"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Ngp) {
                        params
                            .get("lcdColorCorrection")
                            .or_else(|| params.get("lcd_color_correction"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    ngp_video_obj.and_then(|obj| {
                        obj.get("lcdColorCorrection")
                            .or_else(|| obj.get("lcd_color_correction"))
                    })
                })
                .and_then(|v| v.as_bool()),
            mono_palette: params
                .get("ngpMonoPalette")
                .or_else(|| params.get("ngp_mono_palette"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Ngp) {
                        params
                            .get("monoPalette")
                            .or_else(|| params.get("mono_palette"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    ngp_video_obj
                        .and_then(|obj| obj.get("monoPalette").or_else(|| obj.get("mono_palette")))
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            bios_mode: params
                .get("ngpBiosMode")
                .or_else(|| params.get("ngp_bios_mode"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Ngp) {
                        params.get("biosMode").or_else(|| params.get("bios_mode"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
        };

        // Parse Nintendo Virtual Boy runtime config RPC fields (all 4 locked camelCase keys + snake_case aliases).
        let vb_update = VbRuntimeConfigUpdate {
            stereo_mode: params
                .get("vbStereoMode")
                .or_else(|| params.get("vb_stereo_mode"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Vb) {
                        params
                            .get("stereoMode")
                            .or_else(|| params.get("stereo_mode"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    vb_video_obj
                        .and_then(|obj| obj.get("stereoMode").or_else(|| obj.get("stereo_mode")))
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            eye_select: params
                .get("vbEyeSelect")
                .or_else(|| params.get("vb_eye_select"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Vb) {
                        params.get("eyeSelect").or_else(|| params.get("eye_select"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    vb_video_obj
                        .and_then(|obj| obj.get("eyeSelect").or_else(|| obj.get("eye_select")))
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            anaglyph_ghosting: params
                .get("vbAnaglyphGhosting")
                .or_else(|| params.get("vb_anaglyph_ghosting"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Vb) {
                        params
                            .get("anaglyphGhosting")
                            .or_else(|| params.get("anaglyph_ghosting"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    vb_video_obj.and_then(|obj| {
                        obj.get("anaglyphGhosting")
                            .or_else(|| obj.get("anaglyph_ghosting"))
                    })
                })
                .and_then(|v| v.as_u64())
                .map(|v| v.min(u64::from(u8::MAX)) as u8),
            parallax_scale: params
                .get("vbParallaxScale")
                .or_else(|| params.get("vb_parallax_scale"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Vb) {
                        params
                            .get("parallaxScale")
                            .or_else(|| params.get("parallax_scale"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    vb_video_obj.and_then(|obj| {
                        obj.get("parallaxScale")
                            .or_else(|| obj.get("parallax_scale"))
                    })
                })
                .and_then(|v| v.as_u64())
                .map(|v| v.min(u64::from(u16::MAX)) as u16),
        };

        // Parse IBM PC / MS-DOS runtime config RPC fields (locked #12 keys:
        // `{ dosProfile, dosRamMb, dosCgaComposite, useWasmJit }` + snake_case aliases).
        let dos_update = DosRuntimeConfigUpdate {
            profile: params
                .get("dosProfile")
                .or_else(|| params.get("dos_profile"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Dos) {
                        params.get("profile")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            ram_mb: params
                .get("dosRamMb")
                .or_else(|| params.get("dos_ram_mb"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Dos) {
                        params.get("ramMb").or_else(|| params.get("ram_mb"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_u64())
                .map(|v| v.min(u64::from(u8::MAX)) as u8),
            cga_composite: params
                .get("dosCgaComposite")
                .or_else(|| params.get("dos_cga_composite"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Dos) {
                        params
                            .get("cgaComposite")
                            .or_else(|| params.get("cga_composite"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
            // Browser-only `useWasmJit` must never disable Cranelift native JIT on Local Native Server.
            use_wasm_jit: if self.jit_backend == JitBackendKind::Cranelift {
                None
            } else {
                params
                    .get("dosWasmJit")
                    .or_else(|| params.get("dos_wasm_jit"))
                    .or_else(|| {
                        if self.active_system == Some(SystemId::Dos) {
                            params
                                .get("useWasmJit")
                                .or_else(|| params.get("use_wasm_jit"))
                        } else {
                            None
                        }
                    })
                    .and_then(|v| v.as_bool())
            },
        };

        // Parse Fujitsu FM Towns runtime config RPC fields (locked #12 keys:
        // `{ fmtownsProfile, fmtownsRamMb, fmtownsScanlineMode, useWasmJit }` + aliases).
        let fmtowns_update = FmTownsRuntimeConfigUpdate {
            profile: params
                .get("fmtownsProfile")
                .or_else(|| params.get("fmtowns_profile"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::FmTowns) {
                        params.get("profile")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            ram_mb: params
                .get("fmtownsRamMb")
                .or_else(|| params.get("fmtowns_ram_mb"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::FmTowns) {
                        params.get("ramMb").or_else(|| params.get("ram_mb"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_u64())
                .map(|v| v.min(u64::from(u8::MAX)) as u8),
            scanline_mode: params
                .get("fmtownsScanlineMode")
                .or_else(|| params.get("fmtowns_scanline_mode"))
                .or_else(|| params.get("fmtownsScanlines"))
                .or_else(|| params.get("fmtowns_scanlines"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::FmTowns) {
                        params
                            .get("scanlineMode")
                            .or_else(|| params.get("scanline_mode"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            // Browser-only `useWasmJit` must never disable Cranelift native JIT on Local Native Server.
            use_wasm_jit: if self.jit_backend == JitBackendKind::Cranelift {
                None
            } else {
                params
                    .get("fmtownsWasmJit")
                    .or_else(|| params.get("fmtowns_wasm_jit"))
                    .or_else(|| {
                        if self.active_system == Some(SystemId::FmTowns) {
                            params
                                .get("useWasmJit")
                                .or_else(|| params.get("use_wasm_jit"))
                        } else {
                            None
                        }
                    })
                    .and_then(|v| v.as_bool())
            },
        };

        // Parse Sega Mega-CD runtime config RPC fields (locked #12 keys:
        // `{ mcdRegion, mcdPadMode, mcdDeinterlace, mcdCompositeBlend, mcdBramCartEnabled }` + aliases).
        let mcd_update = McdRuntimeConfigUpdate {
            region: params
                .get("mcdRegion")
                .or_else(|| params.get("mcd_region"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Mcd) {
                        params.get("region")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            pad_mode: params
                .get("mcdPadMode")
                .or_else(|| params.get("mcd_pad_mode"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Mcd) {
                        params.get("padMode").or_else(|| params.get("pad_mode"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            deinterlace: params
                .get("mcdDeinterlace")
                .or_else(|| params.get("mcd_deinterlace"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Mcd) {
                        params.get("deinterlace")
                    } else {
                        None
                    }
                })
                .or_else(|| mcd_video_obj.and_then(|obj| obj.get("deinterlace")))
                .and_then(|v| v.as_str())
                .map(str::to_string),
            deinterlace_bob: params
                .get("mcdDeinterlaceBob")
                .or_else(|| params.get("mcd_deinterlace_bob"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Mcd) {
                        params
                            .get("deinterlaceBob")
                            .or_else(|| params.get("deinterlace_bob"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    mcd_video_obj.and_then(|obj| {
                        obj.get("deinterlaceBob")
                            .or_else(|| obj.get("deinterlace_bob"))
                    })
                })
                .and_then(|v| v.as_bool()),
            composite_blend: params
                .get("mcdCompositeBlend")
                .or_else(|| params.get("mcd_composite_blend"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Mcd) {
                        params
                            .get("compositeBlend")
                            .or_else(|| params.get("composite_blend"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    mcd_video_obj.and_then(|obj| {
                        obj.get("compositeBlend")
                            .or_else(|| obj.get("composite_blend"))
                    })
                })
                .and_then(|v| v.as_bool()),
            bram_cart_enabled: params
                .get("mcdBramCartEnabled")
                .or_else(|| params.get("mcd_bram_cart_enabled"))
                .or_else(|| params.get("mcdBramCart"))
                .or_else(|| params.get("mcd_bram_cart"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Mcd) {
                        params
                            .get("bramCartEnabled")
                            .or_else(|| params.get("bram_cart_enabled"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
        };

        // Parse Commodore 64 runtime config RPC fields (locked #87 keys:
        // `{ c64Region, c64SidModel, c64DigiBoost, c64ShowBorders, c64JoySwap, c64Mouse1351, c64TrueDrive1541 }`).
        let c64_update = C64RuntimeConfigUpdate {
            region: params
                .get("c64Region")
                .or_else(|| params.get("c64_region"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::C64) {
                        params.get("region")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            sid_model: params
                .get("c64SidModel")
                .or_else(|| params.get("c64_sid_model"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::C64) {
                        params.get("sidModel").or_else(|| params.get("sid_model"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            digi_boost: params
                .get("c64DigiBoost")
                .or_else(|| params.get("c64_digi_boost"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::C64) {
                        params.get("digiBoost").or_else(|| params.get("digi_boost"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
            show_borders: params
                .get("c64ShowBorders")
                .or_else(|| params.get("c64_show_borders"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::C64) {
                        params
                            .get("showBorders")
                            .or_else(|| params.get("show_borders"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    c64_video_obj
                        .and_then(|obj| obj.get("showBorders").or_else(|| obj.get("show_borders")))
                })
                .and_then(|v| v.as_bool()),
            joy_swap: params
                .get("c64JoySwap")
                .or_else(|| params.get("c64_joy_swap"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::C64) {
                        params.get("joySwap").or_else(|| params.get("joy_swap"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
            mouse_1351: params
                .get("c64Mouse1351")
                .or_else(|| params.get("c64_mouse_1351"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::C64) {
                        params.get("mouse1351").or_else(|| params.get("mouse_1351"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
            true_drive_1541: params
                .get("c64TrueDrive1541")
                .or_else(|| params.get("c64_true_drive_1541"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::C64) {
                        params
                            .get("trueDrive1541")
                            .or_else(|| params.get("true_drive_1541"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
        };

        // Parse Commodore Amiga runtime config RPC fields (locked #87 keys:
        // `{ amigaModel, amigaRegion, amigaChipRamKb, amigaSlowRamKb, amigaFastRamMb,
        //    amigaDeinterlace, amigaAudioFilter, amigaStereoSep, amigaFloppyTurbo, amigaCd32Pad }`).
        let amiga_update = AmigaRuntimeConfigUpdate {
            model: params
                .get("amigaModel")
                .or_else(|| params.get("amiga_model"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Amiga) {
                        params.get("model").or_else(|| params.get("profile"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            region: params
                .get("amigaRegion")
                .or_else(|| params.get("amiga_region"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Amiga) {
                        params.get("region")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            chip_ram_kb: params
                .get("amigaChipRamKb")
                .or_else(|| params.get("amiga_chip_ram_kb"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Amiga) {
                        params
                            .get("chipRamKb")
                            .or_else(|| params.get("chip_ram_kb"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_u64())
                .map(|v| v.min(u64::from(u16::MAX)) as u16),
            slow_ram_kb: params
                .get("amigaSlowRamKb")
                .or_else(|| params.get("amiga_slow_ram_kb"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Amiga) {
                        params
                            .get("slowRamKb")
                            .or_else(|| params.get("slow_ram_kb"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_u64())
                .map(|v| v.min(u64::from(u16::MAX)) as u16),
            fast_ram_mb: params
                .get("amigaFastRamMb")
                .or_else(|| params.get("amiga_fast_ram_mb"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Amiga) {
                        params
                            .get("fastRamMb")
                            .or_else(|| params.get("fast_ram_mb"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_u64())
                .map(|v| v.min(u64::from(u8::MAX)) as u8),
            deinterlace: params
                .get("amigaDeinterlace")
                .or_else(|| params.get("amiga_deinterlace"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Amiga) {
                        params.get("deinterlace")
                    } else {
                        None
                    }
                })
                .or_else(|| amiga_video_obj.and_then(|obj| obj.get("deinterlace")))
                .and_then(|v| v.as_str())
                .map(str::to_string),
            deinterlace_bob: params
                .get("amigaDeinterlaceBob")
                .or_else(|| params.get("amiga_deinterlace_bob"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Amiga) {
                        params
                            .get("deinterlaceBob")
                            .or_else(|| params.get("deinterlace_bob"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    amiga_video_obj.and_then(|obj| {
                        obj.get("deinterlaceBob")
                            .or_else(|| obj.get("deinterlace_bob"))
                    })
                })
                .and_then(|v| v.as_bool()),
            audio_filter: params
                .get("amigaAudioFilter")
                .or_else(|| params.get("amiga_audio_filter"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Amiga) {
                        params
                            .get("audioFilter")
                            .or_else(|| params.get("audio_filter"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            stereo_separation: params
                .get("amigaStereoSep")
                .or_else(|| params.get("amiga_stereo_sep"))
                .or_else(|| params.get("amigaStereoSeparation"))
                .or_else(|| params.get("amiga_stereo_separation"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Amiga) {
                        params
                            .get("stereoSep")
                            .or_else(|| params.get("stereoSeparation"))
                            .or_else(|| params.get("stereo_sep"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_u64())
                .map(|v| v.min(100) as u8),
            floppy_turbo: params
                .get("amigaFloppyTurbo")
                .or_else(|| params.get("amiga_floppy_turbo"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Amiga) {
                        params
                            .get("floppyTurbo")
                            .or_else(|| params.get("floppy_turbo"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
            cd32_pad: params
                .get("amigaCd32Pad")
                .or_else(|| params.get("amiga_cd32_pad"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Amiga) {
                        params.get("cd32Pad").or_else(|| params.get("cd32_pad"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
        };

        // Parse ColecoVision runtime config RPC fields (locked #20 keys:
        // `{ colecoRegion, colecoSgm, colecoSpriteLimit, colecoOverscanBorder, colecoBiosMode, colecoController }`).
        let coleco_update = ColecoRuntimeConfigUpdate {
            region: params
                .get("colecoRegion")
                .or_else(|| params.get("coleco_region"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Coleco) {
                        params.get("region")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            sgm: params
                .get("colecoSgm")
                .or_else(|| params.get("coleco_sgm"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Coleco) {
                        params.get("sgm")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
            sprite_limit: params
                .get("colecoSpriteLimit")
                .or_else(|| params.get("coleco_sprite_limit"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Coleco) {
                        params
                            .get("spriteLimit")
                            .or_else(|| params.get("sprite_limit"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    coleco_video_obj
                        .and_then(|obj| obj.get("spriteLimit").or_else(|| obj.get("sprite_limit")))
                })
                .and_then(|v| v.as_bool()),
            overscan_border: params
                .get("colecoOverscanBorder")
                .or_else(|| params.get("coleco_overscan_border"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Coleco) {
                        params
                            .get("overscanBorder")
                            .or_else(|| params.get("overscan_border"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    coleco_video_obj.and_then(|obj| {
                        obj.get("overscanBorder")
                            .or_else(|| obj.get("overscan_border"))
                    })
                })
                .and_then(|v| v.as_bool()),
            bios_mode: params
                .get("colecoBiosMode")
                .or_else(|| params.get("coleco_bios_mode"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Coleco) {
                        params.get("biosMode").or_else(|| params.get("bios_mode"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            controller: params
                .get("colecoController")
                .or_else(|| params.get("coleco_controller"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Coleco) {
                        params.get("controller")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
        };

        // Parse Atari 2600/7800 runtime config RPC fields (locked #21 keys:
        // `{ atariModel, atariRegion, atariPhosphorBlend, atariArtifactColors, atariController, atariPokey, atariHsc }`).
        let atari_update = AtariRuntimeConfigUpdate {
            model: params
                .get("atariModel")
                .or_else(|| params.get("atari_model"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Atari) {
                        params.get("model").or_else(|| params.get("profile"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            region: params
                .get("atariRegion")
                .or_else(|| params.get("atari_region"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Atari) {
                        params.get("region")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            phosphor_blend: params
                .get("atariPhosphorBlend")
                .or_else(|| params.get("atari_phosphor_blend"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Atari) {
                        params
                            .get("phosphorBlend")
                            .or_else(|| params.get("phosphor_blend"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    atari_video_obj.and_then(|obj| {
                        obj.get("phosphorBlend")
                            .or_else(|| obj.get("phosphor_blend"))
                    })
                })
                .and_then(|v| v.as_bool()),
            artifact_colors: params
                .get("atariArtifactColors")
                .or_else(|| params.get("atari_artifact_colors"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Atari) {
                        params
                            .get("artifactColors")
                            .or_else(|| params.get("artifact_colors"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    atari_video_obj.and_then(|obj| {
                        obj.get("artifactColors")
                            .or_else(|| obj.get("artifact_colors"))
                    })
                })
                .and_then(|v| v.as_bool()),
            controller: params
                .get("atariController")
                .or_else(|| params.get("atari_controller"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Atari) {
                        params.get("controller")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            pokey: params
                .get("atariPokey")
                .or_else(|| params.get("atari_pokey"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Atari) {
                        params.get("pokey")
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            hsc_enabled: params
                .get("atariHsc")
                .or_else(|| params.get("atari_hsc"))
                .or_else(|| params.get("atariHscEnabled"))
                .or_else(|| params.get("atari_hsc_enabled"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Atari) {
                        params
                            .get("hscEnabled")
                            .or_else(|| params.get("hsc_enabled"))
                            .or_else(|| params.get("hsc"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_bool()),
        };

        // Parse Atari Lynx runtime config RPC fields (locked #19 keys:
        // `{ lynxModel, lynxOrientation, lynxAutoRotateControls, lynxLcdColorCorrection, lynxLcdGrid, lynxBiosMode }`).
        let lynx_update = LynxRuntimeConfigUpdate {
            model: params
                .get("lynxModel")
                .or_else(|| params.get("lynx_model"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Lynx) {
                        params.get("model").or_else(|| params.get("profile"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
            orientation: params
                .get("lynxOrientation")
                .or_else(|| params.get("lynx_orientation"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Lynx) {
                        params.get("orientation")
                    } else {
                        None
                    }
                })
                .or_else(|| lynx_video_obj.and_then(|obj| obj.get("orientation")))
                .and_then(|v| v.as_str())
                .map(str::to_string),
            auto_rotate_controls: params
                .get("lynxAutoRotateControls")
                .or_else(|| params.get("lynx_auto_rotate_controls"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Lynx) {
                        params
                            .get("autoRotateControls")
                            .or_else(|| params.get("auto_rotate_controls"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    lynx_video_obj.and_then(|obj| {
                        obj.get("autoRotateControls")
                            .or_else(|| obj.get("auto_rotate_controls"))
                    })
                })
                .and_then(|v| v.as_bool()),
            lcd_color_correction: params
                .get("lynxLcdColorCorrection")
                .or_else(|| params.get("lynx_lcd_color_correction"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Lynx) {
                        params
                            .get("lcdColorCorrection")
                            .or_else(|| params.get("lcd_color_correction"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    lynx_video_obj.and_then(|obj| {
                        obj.get("lcdColorCorrection")
                            .or_else(|| obj.get("lcd_color_correction"))
                    })
                })
                .and_then(|v| v.as_bool()),
            lcd_grid: params
                .get("lynxLcdGrid")
                .or_else(|| params.get("lynx_lcd_grid"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Lynx) {
                        params.get("lcdGrid").or_else(|| params.get("lcd_grid"))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    lynx_video_obj
                        .and_then(|obj| obj.get("lcdGrid").or_else(|| obj.get("lcd_grid")))
                })
                .and_then(|v| v.as_bool()),
            bios_mode: params
                .get("lynxBiosMode")
                .or_else(|| params.get("lynx_bios_mode"))
                .or_else(|| {
                    if self.active_system == Some(SystemId::Lynx) {
                        params.get("biosMode").or_else(|| params.get("bios_mode"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_str())
                .map(str::to_string),
        };

        if let Some(audio_fmt) = params
            .get("audioFormat")
            .or_else(|| params.get("audio_format"))
            .and_then(|v| v.as_str())
        {
            match audio_fmt.to_ascii_lowercase().as_str() {
                "f32" => self.audio_format = AudioSampleFormat::F32Le,
                "i16" => self.audio_format = AudioSampleFormat::I16Le,
                other => {
                    return Err(ServerError::Config(format!(
                        "unsupported audioFormat '{other}' (expected 'f32' or 'i16')"
                    )));
                }
            }
        }

        let mut rw_cfg = self.rewind.config();
        let mut rw_changed = false;
        let mut explicit_rw_stride = false;
        if let Some(enabled) = params
            .get("rewindEnabled")
            .or_else(|| params.get("rewind_enabled"))
            .and_then(|v| v.as_bool())
        {
            rw_cfg.enabled = enabled;
            rw_changed = true;
        }
        if let Some(cap_mb) = params
            .get("rewindCapMb")
            .or_else(|| params.get("rewind_cap_mb"))
            .and_then(|v| v.as_u64())
        {
            let clamped = (cap_mb as u32).clamp(MIN_REWIND_CAP_MB, MAX_REWIND_CAP_MB);
            self.rewind_cap_mb = clamped;
            rw_cfg.max_bytes = clamped as usize * 1024 * 1024;
            rw_changed = true;
        }
        if let Some(stride) = params
            .get("rewindStride")
            .or_else(|| params.get("rewind_stride"))
            .and_then(|v| v.as_u64())
        {
            rw_cfg.stride = (stride as u8).clamp(1, 10);
            rw_changed = true;
            explicit_rw_stride = true;
        }
        if rw_changed {
            self.rewind.set_config(rw_cfg);
        }

        let mut n64_snapshot = None;
        if self.active_system == Some(SystemId::N64) {
            if let Some(machine) = self.machine.as_mut() {
                if !n64_update.is_empty() {
                    let affects_video_or_mode = n64_update.rsp_mode.is_some()
                        || n64_update.rdp_mode.is_some()
                        || n64_update.expansion_pak.is_some()
                        || n64_update.region.is_some()
                        || n64_update.internal_scale.is_some()
                        || n64_update.vi_aa_divot.is_some()
                        || n64_update.vi_gamma.is_some()
                        || n64_update.widescreen_16x9.is_some();
                    if let Some(snap) = apply_n64_runtime_config(machine.as_mut(), &n64_update)? {
                        if affects_video_or_mode {
                            invalidate_cached_3d = true;
                        }
                        if snap.rdram_resized {
                            self.rewind.clear();
                            if !explicit_rw_stride {
                                let mut updated_rw = self.rewind.config();
                                updated_rw.stride =
                                    machine.descriptor().default_rewind_stride.clamp(1, 10);
                                self.rewind.set_config(updated_rw);
                            }
                            self.encoder.reset_all_displays();
                            invalidate_cached_3d = true;
                        }
                        n64_snapshot = Some(snap);
                    }
                } else {
                    n64_snapshot = inspect_n64_runtime_config(machine.as_ref());
                }
            }
        }

        let mut dc_snapshot = None;
        if self.active_system == Some(SystemId::Dc) {
            if let Some(machine) = self.machine.as_mut() {
                if !dc_update.is_empty() {
                    let affects_video_or_mode = dc_update.region.is_some()
                        || dc_update.cable.is_some()
                        || dc_update.internal_scale.is_some()
                        || dc_update.oit_enabled.is_some()
                        || dc_update.modifier_volumes.is_some()
                        || dc_update.widescreen_16x9.is_some()
                        || dc_update.show_vmu_lcd.is_some();
                    if let Some(snap) = apply_dc_runtime_config(machine.as_mut(), &dc_update)? {
                        if affects_video_or_mode {
                            invalidate_cached_3d = true;
                        }
                        if snap.timing_changed {
                            self.rewind.clear();
                            self.encoder.reset_all_displays();
                            invalidate_cached_3d = true;
                        }
                        dc_snapshot = Some(snap);
                    }
                } else {
                    dc_snapshot = inspect_dc_runtime_config(machine.as_ref());
                }
            }
        }

        let mut saturn_snapshot = None;
        if self.active_system == Some(SystemId::Saturn) {
            if let Some(machine) = self.machine.as_mut() {
                if !saturn_update.is_empty() {
                    let affects_video_or_mode = saturn_update.region.is_some()
                        || saturn_update.cart_slot.is_some()
                        || saturn_update.internal_scale.is_some()
                        || saturn_update.mesh_smooth_alpha.is_some()
                        || saturn_update.deinterlace_bob.is_some();
                    if let Some(snap) =
                        apply_saturn_runtime_config(machine.as_mut(), &saturn_update)?
                    {
                        if affects_video_or_mode {
                            invalidate_cached_3d = true;
                        }
                        if snap.clear_rewind {
                            self.rewind.clear();
                            if !explicit_rw_stride {
                                let mut updated_rw = self.rewind.config();
                                updated_rw.stride = snap.recommended_rewind_stride.clamp(1, 10);
                                self.rewind.set_config(updated_rw);
                            }
                            self.encoder.reset_all_displays();
                            invalidate_cached_3d = true;
                        }
                        saturn_snapshot = Some(snap);
                    }
                } else {
                    saturn_snapshot = inspect_saturn_runtime_config(machine.as_ref());
                }
            }
        }

        let mut sega32x_snapshot = None;
        if self.active_system == Some(SystemId::Sega32x) {
            if let Some(machine) = self.machine.as_mut() {
                if !sega32x_update.is_empty() {
                    if let Some(snap) =
                        apply_sega32x_runtime_config(machine.as_mut(), &sega32x_update)?
                    {
                        if snap.timing_changed {
                            self.rewind.clear();
                            self.encoder.reset_all_displays();
                        }
                        sega32x_snapshot = Some(snap);
                    }
                } else {
                    sega32x_snapshot = inspect_sega32x_runtime_config(machine.as_ref());
                }
            }
        }

        let mut neogeo_snapshot = None;
        if self.active_system == Some(SystemId::NeoGeo) {
            if let Some(machine) = self.machine.as_mut() {
                if !neogeo_update.is_empty() {
                    if let Some(snap) =
                        apply_neogeo_runtime_config(machine.as_mut(), &neogeo_update)?
                    {
                        if snap.clear_rewind {
                            self.rewind.clear();
                        }
                        if snap.clear_rewind || snap.dimensions_changed {
                            self.encoder.reset_all_displays();
                        }
                        neogeo_snapshot = Some(snap);
                    }
                } else {
                    neogeo_snapshot = inspect_neogeo_runtime_config(machine.as_ref());
                }
            }
        }

        let mut cps_snapshot = None;
        if self.active_system == Some(SystemId::Cps) {
            if let Some(machine) = self.machine.as_mut() {
                if !cps_update.is_empty() {
                    if let Some(snap) = apply_cps_runtime_config(machine.as_mut(), &cps_update)? {
                        if snap.clear_rewind {
                            self.rewind.clear();
                        }
                        if snap.clear_rewind || snap.dimensions_changed {
                            self.encoder.reset_all_displays();
                        }
                        cps_snapshot = Some(snap);
                    }
                } else {
                    cps_snapshot = inspect_cps_runtime_config(machine.as_ref());
                }
            }
        }

        let mut ws_snapshot = None;
        if self.active_system == Some(SystemId::Ws) {
            if let Some(machine) = self.machine.as_mut() {
                if !ws_update.is_empty() {
                    if let Some(snap) = apply_ws_runtime_config(machine.as_mut(), &ws_update)? {
                        if snap.clear_rewind {
                            self.rewind.clear();
                        }
                        if snap.clear_rewind || snap.dimensions_changed {
                            self.encoder.reset_all_displays();
                        }
                        ws_snapshot = Some(snap);
                    }
                } else {
                    ws_snapshot = inspect_ws_runtime_config(machine.as_ref());
                }
            }
        }

        let mut ngp_snapshot = None;
        if self.active_system == Some(SystemId::Ngp) {
            if let Some(machine) = self.machine.as_mut() {
                if !ngp_update.is_empty() {
                    if let Some(snap) = apply_ngp_runtime_config(machine.as_mut(), &ngp_update)? {
                        if snap.clear_rewind {
                            self.rewind.clear();
                            self.encoder.reset_all_displays();
                        }
                        ngp_snapshot = Some(snap);
                    }
                } else {
                    ngp_snapshot = inspect_ngp_runtime_config(machine.as_ref());
                }
            }
        }

        let mut vb_snapshot = None;
        if self.active_system == Some(SystemId::Vb) {
            if let Some(machine) = self.machine.as_mut() {
                if !vb_update.is_empty() {
                    if let Some(snap) = apply_vb_runtime_config(machine.as_mut(), &vb_update)? {
                        if snap.dimensions_changed {
                            self.encoder.reset_all_displays();
                        }
                        vb_snapshot = Some(snap);
                    }
                } else {
                    vb_snapshot = inspect_vb_runtime_config(machine.as_ref());
                }
            }
        }

        let mut dos_snapshot = None;
        if self.active_system == Some(SystemId::Dos) {
            if let Some(machine) = self.machine.as_mut() {
                if !dos_update.is_empty() {
                    if let Some(snap) = apply_dos_runtime_config(machine.as_mut(), &dos_update)? {
                        if snap.clear_rewind {
                            self.rewind.clear();
                            if !explicit_rw_stride {
                                let mut updated_rw = self.rewind.config();
                                updated_rw.stride = snap.recommended_rewind_stride.clamp(1, 10);
                                self.rewind.set_config(updated_rw);
                            }
                            self.encoder.reset_all_displays();
                        }
                        dos_snapshot = Some(snap);
                    }
                } else {
                    dos_snapshot = inspect_dos_runtime_config(machine.as_ref());
                }
            }
        }

        let mut fmtowns_snapshot = None;
        if self.active_system == Some(SystemId::FmTowns) {
            if let Some(machine) = self.machine.as_mut() {
                if !fmtowns_update.is_empty() {
                    if let Some(snap) =
                        apply_fmtowns_runtime_config(machine.as_mut(), &fmtowns_update)?
                    {
                        if snap.clear_rewind {
                            self.rewind.clear();
                            if !explicit_rw_stride {
                                let mut updated_rw = self.rewind.config();
                                updated_rw.stride = snap.recommended_rewind_stride.clamp(1, 10);
                                self.rewind.set_config(updated_rw);
                            }
                            self.encoder.reset_all_displays();
                        }
                        fmtowns_snapshot = Some(snap);
                    }
                } else {
                    fmtowns_snapshot = inspect_fmtowns_runtime_config(machine.as_ref());
                }
            }
        }

        let mut mcd_snapshot = None;
        if self.active_system == Some(SystemId::Mcd) {
            if let Some(machine) = self.machine.as_mut() {
                if !mcd_update.is_empty() {
                    if let Some(snap) = apply_mcd_runtime_config(machine.as_mut(), &mcd_update)? {
                        if snap.clear_rewind {
                            self.rewind.clear();
                            self.encoder.reset_all_displays();
                        }
                        mcd_snapshot = Some(snap);
                    }
                } else {
                    mcd_snapshot = inspect_mcd_runtime_config(machine.as_ref());
                }
            }
        }

        let mut c64_snapshot = None;
        if self.active_system == Some(SystemId::C64) {
            if let Some(machine) = self.machine.as_mut() {
                if !c64_update.is_empty() {
                    if let Some(snap) = apply_c64_runtime_config(machine.as_mut(), &c64_update)? {
                        if snap.clear_rewind {
                            self.rewind.clear();
                        }
                        if snap.clear_rewind || snap.dimensions_changed {
                            self.encoder.reset_all_displays();
                        }
                        c64_snapshot = Some(snap);
                    }
                } else {
                    c64_snapshot = inspect_c64_runtime_config(machine.as_ref());
                }
            }
        }

        let mut amiga_snapshot = None;
        if self.active_system == Some(SystemId::Amiga) {
            if let Some(machine) = self.machine.as_mut() {
                if !amiga_update.is_empty() {
                    if let Some(snap) = apply_amiga_runtime_config(machine.as_mut(), &amiga_update)?
                    {
                        if snap.clear_rewind {
                            self.rewind.clear();
                            if !explicit_rw_stride {
                                let mut updated_rw = self.rewind.config();
                                updated_rw.stride = snap.recommended_rewind_stride.clamp(1, 10);
                                self.rewind.set_config(updated_rw);
                            }
                            self.encoder.reset_all_displays();
                        }
                        amiga_snapshot = Some(snap);
                    }
                } else {
                    amiga_snapshot = inspect_amiga_runtime_config(machine.as_ref());
                }
            }
        }

        let mut coleco_snapshot = None;
        if self.active_system == Some(SystemId::Coleco) {
            if let Some(machine) = self.machine.as_mut() {
                if !coleco_update.is_empty() {
                    if let Some(snap) =
                        apply_coleco_runtime_config(machine.as_mut(), &coleco_update)?
                    {
                        if snap.clear_rewind {
                            self.rewind.clear();
                        }
                        if snap.clear_rewind || snap.dimensions_changed {
                            self.encoder.reset_all_displays();
                        }
                        coleco_snapshot = Some(snap);
                    }
                } else {
                    coleco_snapshot = inspect_coleco_runtime_config(machine.as_ref());
                }
            }
        }

        let mut atari_snapshot = None;
        if self.active_system == Some(SystemId::Atari) {
            if let Some(machine) = self.machine.as_mut() {
                if !atari_update.is_empty() {
                    if let Some(snap) = apply_atari_runtime_config(machine.as_mut(), &atari_update)?
                    {
                        if snap.clear_rewind {
                            self.rewind.clear();
                        }
                        if snap.clear_rewind || snap.dimensions_changed {
                            self.encoder.reset_all_displays();
                        }
                        atari_snapshot = Some(snap);
                    }
                } else {
                    atari_snapshot = inspect_atari_runtime_config(machine.as_ref());
                }
            }
        }

        let mut lynx_snapshot = None;
        if self.active_system == Some(SystemId::Lynx) {
            if let Some(machine) = self.machine.as_mut() {
                if !lynx_update.is_empty() {
                    if let Some(snap) = apply_lynx_runtime_config(machine.as_mut(), &lynx_update)? {
                        if snap.clear_rewind {
                            self.rewind.clear();
                        }
                        if snap.clear_rewind || snap.dimensions_changed {
                            self.encoder.reset_all_displays();
                        }
                        lynx_snapshot = Some(snap);
                    }
                } else {
                    lynx_snapshot = inspect_lynx_runtime_config(machine.as_ref());
                }
            }
        }

        if invalidate_cached_3d {
            self.cached_3d_frame = None;
        }

        let mut out = serde_json::json!({
            "activeShader": self.renderer.active_shader_name(),
            "shaderApply": shader_result,
            "internalScale": self.internal_3d_scale,
            "rewindCapMb": self.rewind_cap_mb,
            "rewindEnabled": self.rewind.config().enabled,
        });
        if let Some(snap) = n64_snapshot {
            out["n64Config"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = dc_snapshot {
            out["dcConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = saturn_snapshot {
            out["saturnConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = sega32x_snapshot {
            out["sega32xConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = neogeo_snapshot {
            out["neogeoConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = cps_snapshot {
            out["cpsConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = ws_snapshot {
            out["wsConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = ngp_snapshot {
            out["ngpConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = vb_snapshot {
            out["vbConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = dos_snapshot {
            out["dosConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = fmtowns_snapshot {
            out["fmtownsConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = mcd_snapshot {
            out["mcdConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = c64_snapshot {
            out["c64Config"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = amiga_snapshot {
            out["amigaConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = coleco_snapshot {
            out["colecoConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = atari_snapshot {
            out["atariActiveModel"] = serde_json::json!(snap.active_model);
            out["atariConfig"] = serde_json::to_value(snap)?;
        }
        if let Some(snap) = lynx_snapshot {
            out["lynxEffectiveOrientation"] = serde_json::json!(snap.effective_orientation);
            out["effectiveOrientation"] = serde_json::json!(snap.effective_orientation);
            out["lynxConfig"] = serde_json::to_value(snap)?;
        }
        Ok(out)
    }

    fn op_save_state(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, ServerError> {
        let machine = self
            .machine
            .as_ref()
            .ok_or_else(|| ServerError::Session(String::from("no system loaded")))?;
        let compress = params
            .get("compress")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let wmlt = save_machine_state(machine.as_ref(), CURRENT_SAVESTATE_SCHEMA, compress)?;

        let mut saved_path = None;
        if let Some(rel_path) = params.get("path").and_then(|v| v.as_str()) {
            let written = self.media_manager.write_jailed_savestate(rel_path, &wmlt)?;
            saved_path = Some(
                written
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(rel_path)
                    .to_string(),
            );
        }

        Ok(serde_json::json!({
            "system": machine.descriptor().id.as_str(),
            "byteLength": wmlt.len(),
            "wmltBase64": BASE64_STD.encode(&wmlt),
            "savedFile": saved_path,
        }))
    }

    fn op_load_state(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, ServerError> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| ServerError::Session(String::from("no system loaded")))?;

        let bytes = if let Some(b64) = params
            .get("wmltBase64")
            .or_else(|| params.get("wmlt_base64"))
            .or_else(|| params.get("dataBase64"))
            .or_else(|| params.get("data_base64"))
            .and_then(|v| v.as_str())
        {
            BASE64_STD
                .decode(b64.trim())
                .map_err(|e| ServerError::Protocol(format!("invalid savestate base64: {e}")))?
        } else if let Some(rel_path) = params.get("path").and_then(|v| v.as_str()) {
            self.media_manager.read_jailed_savestate(rel_path)?
        } else {
            return Err(ServerError::Session(String::from(
                "load_state requires 'wmltBase64', 'dataBase64', or jailed 'path'",
            )));
        };

        let verify_fp = params
            .get("verifyFingerprint")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let hdr = load_machine_state(
            machine.as_mut(),
            &bytes,
            CURRENT_SAVESTATE_SCHEMA,
            SchemaPolicy::StrictExact,
            verify_fp,
        )?;
        self.encoder.reset_all_displays();
        self.cached_3d_frame = None;

        Ok(serde_json::json!({
            "restored": true,
            "system": hdr.system_id.as_str(),
            "uncompressedLen": hdr.uncompressed_len,
        }))
    }

    fn op_sync_cheats(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, ServerError> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| ServerError::Session(String::from("no system loaded")))?;
        self.cheats.clear();

        if let Some(entries_val) = params.get("entries") {
            let entries: Vec<CheatEntry> = serde_json::from_value(entries_val.clone())?;
            for entry in entries {
                self.cheats.add(entry);
            }
        } else if let Some(web_cheats) = params.get("cheats").and_then(|v| v.as_array()) {
            for item in web_cheats {
                let addr = item.get("addr").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let value = item.get("value").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let compare = item
                    .get("compare")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as u32);
                let enabled = item
                    .get("enabled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let name = item
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("cheat")
                    .to_string();
                let raw_code = item
                    .get("code")
                    .or_else(|| item.get("rawCode"))
                    .or_else(|| item.get("raw_code"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("{addr:08X}:{value:08X}"));
                let kind_str = item
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("ram-write");
                let kind = if kind_str.eq_ignore_ascii_case("rom-compare-replace")
                    || kind_str.eq_ignore_ascii_case("rom_compare_replace")
                {
                    CheatKind::RomCompareReplace {
                        addr,
                        value: (value & 0xFF) as u8,
                        compare: compare.map(|c| (c & 0xFF) as u8),
                    }
                } else {
                    let region_id = item
                        .get("regionId")
                        .or_else(|| item.get("region_id"))
                        .or_else(|| item.get("bank"))
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as u8;
                    let width = match item
                        .get("size")
                        .or_else(|| item.get("width"))
                        .and_then(|v| v.as_u64())
                        .unwrap_or(1)
                    {
                        2 => CheatWidth::U16,
                        4 => CheatWidth::U32,
                        _ => CheatWidth::U8,
                    };
                    CheatKind::RamWrite {
                        region_id,
                        addr,
                        value,
                        width,
                        compare,
                    }
                };
                self.cheats.add(CheatEntry {
                    id: 0,
                    name,
                    raw_code,
                    enabled,
                    kind,
                });
            }
        } else if let Some(ram_writes) = params.get("ramWrites").and_then(|v| v.as_array()) {
            for item in ram_writes {
                let addr = item.get("addr").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let value = item.get("value").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let region_id = item.get("regionId").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                let width = match item.get("width").and_then(|v| v.as_u64()).unwrap_or(1) {
                    2 => CheatWidth::U16,
                    4 => CheatWidth::U32,
                    _ => CheatWidth::U8,
                };
                let enabled = item
                    .get("enabled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let name = item
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("cheat")
                    .to_string();
                self.cheats.add(CheatEntry {
                    id: 0,
                    name,
                    raw_code: format!("{addr:08X}:{value:08X}"),
                    enabled,
                    kind: CheatKind::RamWrite {
                        region_id,
                        addr,
                        value,
                        width,
                        compare: None,
                    },
                });
            }
        }

        machine.sync_cheats(&self.cheats);
        Ok(serde_json::json!({
            "activeCount": self.cheats.active_entries().count(),
            "totalCount": self.cheats.entries().len(),
            "revision": self.cheats.revision(),
        }))
    }

    fn op_rewind(
        &mut self,
        params: &serde_json::Value,
        extra: &mut Vec<ServerMessage>,
    ) -> Result<serde_json::Value, ServerError> {
        let action = params
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("stats");

        match action {
            "stats" => {
                let st = self.rewind.stats();
                Ok(serde_json::json!({
                    "keyframesStored": st.keyframes_stored,
                    "framesRewindable": st.total_frames_rewindable,
                    "memoryUsageBytes": st.memory_usage_bytes,
                    "maxBytes": st.max_bytes,
                    "stride": st.stride,
                    "evictions": st.evictions,
                }))
            }
            "clear" => {
                self.rewind.clear();
                Ok(serde_json::json!({ "cleared": true }))
            }
            "configure" | "config" => {
                let mut cfg = self.rewind.config();
                if let Some(enabled) = params.get("enabled").and_then(|v| v.as_bool()) {
                    cfg.enabled = enabled;
                }
                if let Some(cap_mb) = params
                    .get("capMb")
                    .or_else(|| params.get("rewindCapMb"))
                    .or_else(|| params.get("maxMb"))
                    .or_else(|| params.get("max_mb"))
                    .and_then(|v| v.as_u64())
                {
                    let clamped = (cap_mb as u32).clamp(MIN_REWIND_CAP_MB, MAX_REWIND_CAP_MB);
                    self.rewind_cap_mb = clamped;
                    cfg.max_bytes = clamped as usize * 1024 * 1024;
                }
                if let Some(stride) = params.get("stride").and_then(|v| v.as_u64()) {
                    cfg.stride = (stride as u8).clamp(1, 10);
                }
                self.rewind.set_config(cfg);
                Ok(serde_json::json!({
                    "enabled": cfg.enabled,
                    "capMb": self.rewind_cap_mb,
                    "stride": cfg.stride,
                }))
            }
            "step" | "rewind" => {
                let frames = params
                    .get("frames")
                    .or_else(|| params.get("steps"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1) as usize;
                let machine = self
                    .machine
                    .as_mut()
                    .ok_or_else(|| ServerError::Session(String::from("no system loaded")))?;
                let supports_gpu_3d = machine.descriptor().supports_gpu_3d;
                self.framebuffer.begin_frame();
                self.gpu_commands.clear();
                let reached_frame = self.rewind.rewind_frames_with_gpu(
                    frames,
                    machine.as_mut(),
                    &mut self.framebuffer,
                    supports_gpu_3d.then_some(&mut self.gpu_commands),
                )?;

                self.frame_seq = self.frame_seq.wrapping_add(1);
                let frame_seq = self.frame_seq;
                self.encoder.reset_all_displays();
                self.cached_3d_frame = None;

                let always_wgp1_3d = matches!(
                    self.active_system,
                    Some(SystemId::N64 | SystemId::Dc | SystemId::Saturn)
                );
                let use_wgp1_3d = supports_gpu_3d
                    && !self.gpu_commands.is_empty()
                    && (self.internal_3d_scale > 1 || always_wgp1_3d);
                let primary_fb2d_sig = self.framebuffer.meta(0).and_then(|meta| {
                    if meta.presented && meta.width > 0 && meta.height > 0 {
                        self.framebuffer
                            .presented_pixels(0)
                            .map(|px| (meta.width, meta.height, hash_framebuffer_bytes(px)))
                    } else {
                        None
                    }
                });

                for display_id in 0..2u8 {
                    if display_id == 0 && use_wgp1_3d {
                        if let Ok(r3d) = self
                            .renderer
                            .execute_wgp1(self.gpu_commands.as_bytes(), self.internal_3d_scale)
                        {
                            let enc = self
                                .encoder
                                .encode_rgba(frame_seq, 0, r3d.width, r3d.height, &r3d.rgba)?;
                            self.last_video_codec = enc.packet.header.codec;
                            self.cached_3d_frame = Some(Cached3dFrame {
                                width: r3d.width,
                                height: r3d.height,
                                rgba: r3d.rgba,
                                fb2d_sig: primary_fb2d_sig,
                            });
                            extra.push(ServerMessage::VideoPacket(enc.packet));
                            continue;
                        }
                        self.cached_3d_frame = None;
                    }

                    if let Some(meta) = self.framebuffer.meta(display_id) {
                        if meta.presented && meta.width > 0 && meta.height > 0 {
                            if let Some(pixels) = self.framebuffer.presented_pixels(display_id) {
                                let (out_w, out_h) = self.upscaled_2d_dims(
                                    display_id,
                                    supports_gpu_3d,
                                    meta.width,
                                    meta.height,
                                );
                                let rendered = self.renderer.render_2d(
                                    meta.width,
                                    meta.height,
                                    meta.format,
                                    pixels,
                                    out_w,
                                    out_h,
                                    frame_seq,
                                )?;
                                let enc = self.encoder.encode_rgba(
                                    frame_seq,
                                    display_id,
                                    rendered.width,
                                    rendered.height,
                                    &rendered.rgba,
                                )?;
                                if display_id == 0 {
                                    self.last_video_codec = enc.packet.header.codec;
                                }
                                extra.push(ServerMessage::VideoPacket(enc.packet));
                            }
                        }
                    }
                }

                let st = self.rewind.stats();
                Ok(serde_json::json!({
                    "reachedFrame": reached_frame,
                    "framesRewindable": st.total_frames_rewindable,
                    "memoryUsageBytes": st.memory_usage_bytes,
                }))
            }
            other => Err(ServerError::Session(format!(
                "unknown rewind_op action '{other}'"
            ))),
        }
    }

    fn op_debug_rpc(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, ServerError> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| ServerError::Session(String::from("no system loaded")))?;
        let inspector = machine_inspector(machine.as_mut()).ok_or_else(|| {
            ServerError::Session(String::from("active system does not expose DebugInspector"))
        })?;
        let method = params
            .get("method")
            .or_else(|| params.get("action"))
            .and_then(|v| v.as_str())
            .unwrap_or("status");

        match method {
            "status" => Ok(serde_json::json!({
                "cpuCount": inspector.cpu_count(),
                "regions": inspector.memory_regions(),
                "breakpoints": inspector.list_breakpoints(),
            })),
            "registers" => {
                let cpu_id = params.get("cpuId").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                Ok(serde_json::json!({
                    "cpuId": cpu_id,
                    "registers": inspector.read_registers(cpu_id),
                }))
            }
            "memory_regions" => Ok(serde_json::json!({
                "regions": inspector.memory_regions(),
            })),
            "read_memory" => {
                let region_id = params
                    .get("regionId")
                    .or_else(|| params.get("region_id"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as u8;
                let offset = params.get("offset").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let length = (params.get("length").and_then(|v| v.as_u64()).unwrap_or(256)
                    as usize)
                    .min(64 * 1024);
                let mut buf = vec![0u8; length];
                let read = inspector.read_memory(region_id, offset, &mut buf);
                buf.truncate(read);
                Ok(serde_json::json!({
                    "regionId": region_id,
                    "offset": offset,
                    "bytesBase64": BASE64_STD.encode(&buf),
                    "length": read,
                }))
            }
            "write_memory" => {
                const MAX_WRITE_BYTES: usize = 64 * 1024;
                let raw_region_id = params
                    .get("regionId")
                    .or_else(|| params.get("region_id"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let region_id = u8::try_from(raw_region_id).map_err(|_| {
                    ServerError::Session(format!("invalid write_memory regionId {raw_region_id}"))
                })?;
                let raw_offset = params.get("offset").and_then(|v| v.as_u64()).unwrap_or(0);
                let offset = u32::try_from(raw_offset).map_err(|_| {
                    ServerError::Session(format!("invalid write_memory offset {raw_offset}"))
                })?;

                let data: Vec<u8> = if let Some(b64) = params
                    .get("bytesBase64")
                    .or_else(|| params.get("bytes_base64"))
                    .or_else(|| params.get("dataBase64"))
                    .or_else(|| params.get("data_base64"))
                    .and_then(|v| v.as_str())
                {
                    BASE64_STD.decode(b64.trim()).map_err(|e| {
                        ServerError::Protocol(format!("invalid write_memory bytesBase64: {e}"))
                    })?
                } else if let Some(arr) = params.get("bytes").and_then(|v| v.as_array()) {
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        let byte_u64 = item.as_u64().ok_or_else(|| {
                            ServerError::Protocol(String::from(
                                "write_memory 'bytes' array must contain integers 0..=255",
                            ))
                        })?;
                        let byte = u8::try_from(byte_u64).map_err(|_| {
                            ServerError::Protocol(format!(
                                "write_memory byte value {byte_u64} out of 0..=255 range"
                            ))
                        })?;
                        out.push(byte);
                    }
                    out
                } else {
                    return Err(ServerError::Session(String::from(
                        "write_memory requires 'bytesBase64' or 'bytes'",
                    )));
                };

                if data.len() > MAX_WRITE_BYTES {
                    return Err(ServerError::Session(format!(
                        "write_memory payload ({} bytes) exceeds 64 KiB limit",
                        data.len()
                    )));
                }

                let regions = inspector.memory_regions();
                let region = regions.iter().find(|r| r.id == region_id).ok_or_else(|| {
                    ServerError::Session(format!("unknown memory region {region_id}"))
                })?;
                if !region.writable {
                    return Err(ServerError::Session(format!(
                        "memory region {region_id} ('{}') is read-only",
                        region.name
                    )));
                }
                if !data.is_empty() && u64::from(offset) >= u64::from(region.size) {
                    return Err(ServerError::Session(format!(
                        "write_memory offset 0x{offset:X} out of bounds for region {region_id} ('{}', size 0x{:X})",
                        region.name, region.size
                    )));
                }

                let written = inspector.write_memory(region_id, offset, &data);
                if !data.is_empty() && written == 0 {
                    return Err(ServerError::Session(format!(
                        "write_memory wrote 0 bytes at region {region_id} offset 0x{offset:X} (out of bounds or read-only)"
                    )));
                }
                Ok(serde_json::json!({
                    "regionId": region_id,
                    "offset": offset,
                    "written": written,
                    "length": written,
                }))
            }
            "disassemble" => {
                let cpu_id = params.get("cpuId").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                let addr = params.get("addr").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let count =
                    (params.get("count").and_then(|v| v.as_u64()).unwrap_or(16) as usize).min(256);
                Ok(serde_json::json!({
                    "lines": inspector.disassemble(cpu_id, addr, count),
                }))
            }
            "set_breakpoint" => {
                let cpu_id = params.get("cpuId").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                let addr = params.get("addr").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let kind = match params
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("execute")
                {
                    "read" => BreakpointKind::Read,
                    "write" => BreakpointKind::Write,
                    "read_write" => BreakpointKind::ReadWrite,
                    _ => BreakpointKind::Execute,
                };
                let id = inspector.set_breakpoint(cpu_id, addr, kind);
                Ok(serde_json::json!({ "id": id }))
            }
            "clear_breakpoint" => {
                let id = params.get("id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                inspector.clear_breakpoint(id);
                Ok(serde_json::json!({ "cleared": id }))
            }
            "video_state" => Ok(serde_json::to_value(inspector.inspect_video_state())?),
            other => Err(ServerError::Session(format!(
                "unknown debug_rpc method '{other}'"
            ))),
        }
    }

    fn op_mount_firmware(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, ServerError> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| ServerError::Session(String::from("no system loaded")))?;
        let slot_id = params
            .get("slotId")
            .or_else(|| params.get("slot_id"))
            .or_else(|| params.get("slotKey"))
            .or_else(|| params.get("slot_key"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ServerError::Session(String::from(
                    "mount_firmware requires 'slotId' or 'slotKey'",
                ))
            })?;

        if params
            .get("clear")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            let cleared = match self.active_system {
                Some(SystemId::NeoGeo) => clear_neogeo_firmware(machine.as_mut(), slot_id)?,
                Some(SystemId::Ws) => clear_ws_firmware(machine.as_mut(), slot_id)?,
                Some(SystemId::Ngp) => clear_ngp_firmware(machine.as_mut(), slot_id)?,
                Some(SystemId::Dos) => clear_dos_firmware(machine.as_mut(), slot_id)?,
                Some(SystemId::FmTowns) => clear_fmtowns_firmware(machine.as_mut(), slot_id)?,
                Some(SystemId::Mcd) => clear_mcd_firmware(machine.as_mut(), slot_id)?,
                Some(SystemId::C64) => clear_c64_firmware(machine.as_mut(), slot_id)?,
                Some(SystemId::Amiga) => clear_amiga_firmware(machine.as_mut(), slot_id)?,
                Some(SystemId::Coleco) => clear_coleco_firmware(machine.as_mut(), slot_id)?,
                Some(SystemId::Atari) => clear_atari_firmware(machine.as_mut(), slot_id)?,
                Some(SystemId::Lynx) => clear_lynx_firmware(machine.as_mut(), slot_id)?,
                _ => false,
            };
            if cleared {
                self.rewind.clear();
                self.encoder.reset_all_displays();
                self.cached_3d_frame = None;
                return Ok(serde_json::json!({
                    "mounted": false,
                    "cleared": true,
                    "slotId": slot_id,
                }));
            }
            return Err(ServerError::Session(format!(
                "clearing firmware slot '{slot_id}' is not supported on active system"
            )));
        }

        let bytes = if let Some(b64) = params
            .get("dataBase64")
            .or_else(|| params.get("data_base64"))
            .and_then(|v| v.as_str())
        {
            BASE64_STD
                .decode(b64.trim())
                .map_err(|e| ServerError::Protocol(format!("invalid firmware dataBase64: {e}")))?
        } else if let Some(rel_path) = params.get("path").and_then(|v| v.as_str()) {
            self.media_manager.read_jailed_firmware(rel_path)?
        } else {
            return Err(ServerError::Session(String::from(
                "mount_firmware requires 'dataBase64' or jailed 'path'",
            )));
        };

        let len = bytes.len();
        machine.mount_firmware(slot_id, bytes)?;
        self.rewind.clear();
        self.encoder.reset_all_displays();
        self.cached_3d_frame = None;
        Ok(serde_json::json!({
            "mounted": true,
            "slotId": slot_id,
            "byteLength": len,
        }))
    }

    fn op_set_video_mode(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, ServerError> {
        let raw_mode = params
            .get("mode")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ServerError::Config(String::from("set_video_mode requires 'mode'")))?;
        let pref = VideoModePreference::from_slug(raw_mode).ok_or_else(|| {
            ServerError::Config(format!(
                "invalid video mode '{raw_mode}' (expected auto, force-lossless, prefer-h264, prefer-av1)"
            ))
        })?;
        self.encoder.set_preference(pref);
        Ok(serde_json::json!({
            "mode": pref.as_str(),
            "probe": self.encoder.probe(),
        }))
    }

    fn op_mount_drag_media(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, ServerError> {
        let mode = params
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("inline");

        if matches!(mode, "inline" | "remote-chunks" | "remote_chunks") && is_cue_filename(params) {
            return Err(ServerError::Session(String::from(RAW_CUE_DRAG_ERROR)));
        }

        let decoded_inline_bytes = if mode == "inline" {
            let b64 = params
                .get("dataBase64")
                .or_else(|| params.get("data_base64"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    ServerError::Session(String::from(
                        "mount_drag_media inline mode requires 'dataBase64'",
                    ))
                })?;
            let bytes = BASE64_STD
                .decode(b64.trim())
                .map_err(|e| ServerError::Protocol(format!("invalid dataBase64: {e}")))?;
            if bytes.len() as u64 > DRAG_INLINE_THRESHOLD_BYTES {
                return Err(ServerError::Session(String::from(
                    "inline drag media exceeds 64 MiB limit; switch to remote-chunks mode",
                )));
            }
            if looks_like_ascii_cue_sheet(&bytes) {
                return Err(ServerError::Session(String::from(RAW_CUE_DRAG_ERROR)));
            }
            Some(bytes)
        } else {
            None
        };

        // Optional auto-create system if `system` is passed and no machine is active yet.
        let mut switched_system = false;
        if let Some(sys_slug) = params.get("system").and_then(|v| v.as_str()) {
            let sys = SystemId::from_slug(sys_slug)
                .ok_or_else(|| ServerError::Session(format!("unknown system '{sys_slug}'")))?;
            if self.active_system != Some(sys) || self.machine.is_none() {
                self.flush_persistent();
                self.dos_cow_save_path = None;
                self.fmtowns_cow_save_path = None;
                self.fmtowns_cmos_save_path = None;
                self.amiga_cow_save_path = None;
                let load = LoadSystemParams {
                    system: sys.as_str().to_string(),
                    ..Default::default()
                };
                let use_native_jit = self.jit_backend == JitBackendKind::Cranelift;
                let machine = create_native_machine_with_jit(sys, &load, use_native_jit)?;
                let desc = machine.descriptor();
                self.framebuffer = allocate_framebuffer_for_descriptor(desc);
                self.rewind.set_config(RewindConfig {
                    enabled: true,
                    stride: desc.default_rewind_stride.clamp(1, 10),
                    max_bytes: self.rewind_cap_mb as usize * 1024 * 1024,
                    schema_version: CURRENT_SAVESTATE_SCHEMA,
                });
                self.rewind.clear();
                self.encoder.reset_all_displays();
                self.cached_3d_frame = None;
                self.machine = Some(machine);
                self.active_system = Some(sys);
                switched_system = true;
            }
        }

        if self.machine.is_none() {
            return Err(ServerError::Session(String::from("no system loaded")));
        }
        let slot_id = params
            .get("slotId")
            .or_else(|| params.get("slot_id"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u8;
        let is_primary_slot = is_primary_drag_slot(self.active_system, slot_id);

        match mode {
            "cue-track" | "cue_track" => {
                let name = params
                    .get("fileName")
                    .or_else(|| params.get("file_name"))
                    .or_else(|| params.get("name"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        ServerError::Session(String::from(
                            "mount_drag_media cue-track mode requires 'fileName' or 'name'",
                        ))
                    })?;
                let b64 = params
                    .get("dataBase64")
                    .or_else(|| params.get("data_base64"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        ServerError::Session(String::from(
                            "mount_drag_media cue-track mode requires 'dataBase64'",
                        ))
                    })?;
                let bytes = BASE64_STD
                    .decode(b64.trim())
                    .map_err(|e| ServerError::Protocol(format!("invalid dataBase64: {e}")))?;
                if bytes.len() as u64 > DRAG_INLINE_THRESHOLD_BYTES {
                    return Err(ServerError::Session(String::from(
                        "staged .cue track exceeds 64 MiB inline limit",
                    )));
                }
                let size_bytes = bytes.len() as u64;
                if !stage_cue_track(
                    self.machine.as_mut().expect("machine loaded").as_mut(),
                    name,
                    bytes,
                ) {
                    return Err(ServerError::Session(String::from(
                        "active system does not support staged .cue tracks",
                    )));
                }
                Ok(serde_json::json!({
                    "staged": true,
                    "mode": "cue-track",
                    "name": name,
                    "sizeBytes": size_bytes,
                }))
            }
            "cue-manifest" | "cue_manifest" => {
                let cue_text = params
                    .get("cueText")
                    .or_else(|| params.get("cue_text"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        ServerError::Session(String::from(
                            "mount_drag_media cue-manifest mode requires 'cueText'",
                        ))
                    })?;
                if !switched_system {
                    self.flush_persistent();
                }
                if !load_staged_cue_manifest(
                    self.machine.as_mut().expect("machine loaded").as_mut(),
                    cue_text,
                )? {
                    return Err(ServerError::Session(String::from(
                        "active system does not support staged .cue manifests",
                    )));
                }
                if !switched_system {
                    self.rewind.clear();
                }
                self.encoder.reset_all_displays();
                self.cached_3d_frame = None;
                Ok(serde_json::json!({
                    "mounted": true,
                    "mode": "cue-manifest",
                }))
            }
            "cue-bundle" | "cue_bundle" => {
                let cue_text = params
                    .get("cueText")
                    .or_else(|| params.get("cue_text"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        ServerError::Session(String::from(
                            "mount_drag_media cue-bundle mode requires 'cueText'",
                        ))
                    })?;
                let tracks = params
                    .get("tracks")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        ServerError::Session(String::from(
                            "mount_drag_media cue-bundle mode requires 'tracks' array",
                        ))
                    })?;
                if !switched_system {
                    self.flush_persistent();
                }
                let machine = self.machine.as_mut().expect("machine loaded");
                let mut staged_count = 0usize;
                for item in tracks {
                    let name = item
                        .get("name")
                        .or_else(|| item.get("fileName"))
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            ServerError::Session(String::from(
                                "cue-bundle track requires 'name' or 'fileName'",
                            ))
                        })?;
                    let b64 = item
                        .get("dataBase64")
                        .or_else(|| item.get("data_base64"))
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            ServerError::Session(String::from(
                                "cue-bundle track requires 'dataBase64'",
                            ))
                        })?;
                    let bytes = BASE64_STD
                        .decode(b64.trim())
                        .map_err(|e| ServerError::Protocol(format!("invalid dataBase64: {e}")))?;
                    if !stage_cue_track(machine.as_mut(), name, bytes) {
                        return Err(ServerError::Session(String::from(
                            "active system does not support staged .cue bundles",
                        )));
                    }
                    staged_count += 1;
                }
                if !load_staged_cue_manifest(machine.as_mut(), cue_text)? {
                    return Err(ServerError::Session(String::from(
                        "active system does not support staged .cue bundles",
                    )));
                }
                if !switched_system {
                    self.rewind.clear();
                }
                self.encoder.reset_all_displays();
                self.cached_3d_frame = None;
                Ok(serde_json::json!({
                    "mounted": true,
                    "mode": "cue-bundle",
                    "tracksMounted": staged_count,
                }))
            }
            "inline" => {
                let bytes = decoded_inline_bytes.expect("inline bytes already decoded");
                let size_bytes = bytes.len() as u64;
                if !switched_system && is_primary_slot {
                    self.flush_persistent();
                    self.clear_slot_save_path(slot_id);
                }
                let machine = self.machine.as_mut().expect("machine verified loaded");
                let slot_writable = machine
                    .descriptor()
                    .media_slots
                    .iter()
                    .find(|s| s.slot_id == slot_id)
                    .is_some_and(|s| s.writable);
                let storage = if slot_writable {
                    MemoryBlockStorage::new_writable(bytes)
                } else {
                    MemoryBlockStorage::new_read_only(bytes)
                };
                machine.mount_media(slot_id, Box::new(storage))?;
                if !switched_system && is_primary_slot {
                    self.rewind.clear();
                }
                self.encoder.reset_all_displays();
                self.cached_3d_frame = None;
                let mut out = serde_json::json!({
                    "mounted": true,
                    "mode": "inline",
                    "slotId": slot_id,
                    "sizeBytes": size_bytes,
                });
                self.attach_phase21_runtime_status(&mut out);
                Ok(out)
            }
            "remote-chunks" | "remote_chunks" => {
                let size_bytes = params
                    .get("sizeBytes")
                    .or_else(|| params.get("size_bytes"))
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| {
                        ServerError::Session(String::from(
                            "mount_drag_media remote-chunks mode requires 'sizeBytes'",
                        ))
                    })?;
                let transport = self.remote_transport.clone().ok_or_else(|| {
                    ServerError::Session(String::from(
                        "remote chunk transport not attached to session",
                    ))
                })?;
                let lru = open_remote_chunk_lru(
                    slot_id,
                    size_bytes,
                    transport,
                    DEFAULT_SERVER_LRU_BLOCKS,
                );
                if !switched_system && is_primary_slot {
                    self.flush_persistent();
                    self.clear_slot_save_path(slot_id);
                }
                self.machine
                    .as_mut()
                    .expect("machine verified loaded")
                    .mount_media(slot_id, Box::new(lru))?;
                if !switched_system && is_primary_slot {
                    self.rewind.clear();
                }
                self.encoder.reset_all_displays();
                self.cached_3d_frame = None;
                let mut out = serde_json::json!({
                    "mounted": true,
                    "mode": "remote-chunks",
                    "slotId": slot_id,
                    "sizeBytes": size_bytes,
                });
                self.attach_phase21_runtime_status(&mut out);
                Ok(out)
            }
            other => Err(ServerError::Session(format!(
                "unknown mount_drag_media mode '{other}'"
            ))),
        }
    }

    fn clear_slot_save_path(&mut self, slot_id: u8) {
        match (self.active_system, slot_id) {
            (Some(SystemId::Dos), 2) => self.dos_cow_save_path = None,
            (Some(SystemId::FmTowns), 3) => self.fmtowns_cow_save_path = None,
            (Some(SystemId::FmTowns), 4) => self.fmtowns_cmos_save_path = None,
            (Some(SystemId::Amiga), 4) => self.amiga_cow_save_path = None,
            _ => {}
        }
    }

    fn op_eject_media(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, ServerError> {
        if self.machine.is_none() {
            return Err(ServerError::Session(String::from("no system loaded")));
        }
        let slot_id = params
            .get("slotId")
            .or_else(|| params.get("slot_id"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u8;
        self.flush_persistent();
        self.machine
            .as_mut()
            .expect("machine verified loaded")
            .eject_media(slot_id)?;
        self.clear_slot_save_path(slot_id);
        self.rewind.clear();
        self.encoder.reset_all_displays();
        self.cached_3d_frame = None;
        let mut out = serde_json::json!({
            "ejected": true,
            "slotId": slot_id,
        });
        self.attach_phase21_runtime_status(&mut out);
        Ok(out)
    }
}

impl Drop for ServerSession {
    fn drop(&mut self) {
        self.flush_persistent();
    }
}

fn parse_save_slot_spec(raw: &str) -> (Option<u8>, &str) {
    let trimmed = raw.trim();
    if let Some((lhs, rhs)) = trimmed.split_once('=') {
        let rhs_trim = rhs.trim();
        if !rhs_trim.is_empty() {
            if let Ok(slot_id) = lhs.trim().parse::<u8>() {
                return (Some(slot_id), rhs_trim);
            }
        }
    }
    (None, trimmed)
}

fn collect_load_system_save_slots(
    system: SystemId,
    load: &LoadSystemParams,
) -> Result<Vec<(u8, String)>, ServerError> {
    let mut bindings: Vec<(u8, String)> = Vec::new();
    let mut push_entry = |raw: &str, default_slot: Option<u8>| -> Result<(), ServerError> {
        let (explicit_slot, rel) = parse_save_slot_spec(raw);
        if rel.is_empty() {
            return Ok(());
        }
        let slot_id = explicit_slot
            .or(default_slot)
            .unwrap_or_else(|| resolve_media_slot_for_path(system, Path::new(rel)));
        if let Some((_, existing)) = bindings.iter().find(|(s, _)| *s == slot_id) {
            if existing == rel {
                return Ok(());
            }
            return Err(ServerError::Session(format!(
                "save slot {slot_id} specified multiple times ('{existing}' vs '{rel}')"
            )));
        }
        bindings.push((slot_id, rel.to_string()));
        Ok(())
    };

    if let Some(ref save_rel) = load.save_path {
        push_entry(save_rel, None)?;
    }
    if let Some(ref hsc_rel) = load.hsc_save_path {
        let hsc_default = if system == SystemId::Atari {
            Some(1)
        } else {
            None
        };
        push_entry(hsc_rel, hsc_default)?;
    }
    if let Some(ref aux_list) = load.aux_save_paths {
        for aux_rel in aux_list {
            push_entry(aux_rel, None)?;
        }
    }
    Ok(bindings)
}

fn is_primary_drag_slot(system: Option<SystemId>, slot_id: u8) -> bool {
    if slot_id == 0 {
        return true;
    }
    matches!(
        (system, slot_id),
        (Some(SystemId::Dos), 2 | 4)
            | (Some(SystemId::FmTowns), 3)
            | (Some(SystemId::C64), 1..=4)
            | (Some(SystemId::Amiga), 1..=4)
    )
}

const RAW_CUE_DRAG_ERROR: &str = "single-file .cue sheets cannot be mounted alone; .cue sheets require companion .bin/.iso track files (load the .cue from --roms-dir or drop a self-contained .iso/.chd/.bin image)";

fn is_cue_filename(params: &serde_json::Value) -> bool {
    params
        .get("fileName")
        .or_else(|| params.get("file_name"))
        .or_else(|| params.get("filename"))
        .or_else(|| params.get("name"))
        .and_then(|v| v.as_str())
        .and_then(|name| Path::new(name).extension().and_then(|e| e.to_str()))
        .is_some_and(|ext| ext.eq_ignore_ascii_case("cue"))
}

fn looks_like_ascii_cue_sheet(bytes: &[u8]) -> bool {
    const MAX_CUE_SHEET_BYTES: usize = 64 * 1024;
    if bytes.is_empty() || bytes.len() > MAX_CUE_SHEET_BYTES || bytes.contains(&0) {
        return false;
    }
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let mut saw_file = false;
    let mut saw_track = false;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some(first_word) = line.split_whitespace().next() else {
            continue;
        };
        if first_word.eq_ignore_ascii_case("FILE") {
            saw_file = true;
        } else if first_word.eq_ignore_ascii_case("TRACK") {
            saw_track = true;
        }
        if saw_file && saw_track {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_native_engine::{
        available_systems, build_synthetic_nes_rom, create_native_machine, inspect_native_jit_stats,
    };

    #[test]
    fn native_factory_instantiates_all_31_systems() {
        let systems = available_systems();
        assert_eq!(
            systems.len(),
            31,
            "all-systems default feature must compile all 31 systems"
        );
        for sys in systems {
            let params = LoadSystemParams {
                system: sys.as_str().to_string(),
                ..Default::default()
            };
            let machine = create_native_machine(sys, &params)
                .unwrap_or_else(|e| panic!("failed to instantiate {sys}: {e}"));
            assert_eq!(machine.descriptor().id, sys);
        }
    }

    #[test]
    fn session_runs_nes_nds_and_psp_with_savestate_and_rewind() {
        let mut session = ServerSession::new(ServerSessionConfig::default());

        // 1. NES synthetic boot + step + save_state + load_state + rewind_op
        let (resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "nes", "syntheticSmoke": true }),
        ));
        assert!(resp.ok, "NES load failed: {:?}", resp.error);

        let mut video_seen = 0u32;
        let mut audio_seen = 0u32;
        let mut meta_seen = 0u32;
        for i in 0..5u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: i,
                    client_ts_us: i as u64 * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            for m in msgs {
                match m {
                    ServerMessage::VideoPacket(v) => {
                        assert_eq!(v.header.display_id, 0);
                        assert_eq!(v.header.width, 256);
                        assert_eq!(v.header.height, 240);
                        video_seen += 1;
                    }
                    ServerMessage::AudioPacket(a) => {
                        assert_eq!(a.sample_rate, 48_000);
                        assert_eq!(a.channels, 2);
                        audio_seen += 1;
                    }
                    ServerMessage::FrameMeta(fm) => {
                        assert!(fm.rewind_cap_kib >= 64 * 1024);
                        meta_seen += 1;
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(video_seen, 5);
        assert_eq!(audio_seen, 5);
        assert_eq!(meta_seen, 5);

        // SaveState & LoadState round-trip
        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok);
        let wmlt_b64 = save_resp.result.unwrap()["wmltBase64"]
            .as_str()
            .unwrap()
            .to_string();
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(load_resp.ok, "load_state failed: {:?}", load_resp.error);

        // Rewind step back 2 frames
        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "rewind_op failed: {:?}", rw_resp.error);
        assert!(!extra.is_empty(), "rewind should emit restored video frame");

        // 2. NDS dual-screen boot (emits BOTH display_id=0 and display_id=1!)
        #[cfg(feature = "sys-nds")]
        {
            let (resp, _) = session.handle_control_req(&ControlReqPayload::new(
                5,
                ControlOp::LoadSystem,
                serde_json::json!({ "system": "nds", "syntheticSmoke": true }),
            ));
            assert!(resp.ok, "NDS load failed: {:?}", resp.error);
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: 1,
                    client_ts_us: 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let display_ids: Vec<u8> = msgs
                .iter()
                .filter_map(|m| match m {
                    ServerMessage::VideoPacket(v) => Some(v.header.display_id),
                    _ => None,
                })
                .collect();
            assert!(display_ids.contains(&0));
            assert!(display_ids.contains(&1));
        }

        // 3. PSP synthetic smoke ELF boot
        #[cfg(feature = "sys-psp")]
        {
            let (resp, _) = session.handle_control_req(&ControlReqPayload::new(
                6,
                ControlOp::LoadSystem,
                serde_json::json!({ "system": "psp", "syntheticSmoke": true }),
            ));
            assert!(resp.ok, "PSP load failed: {:?}", resp.error);
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: 1,
                    client_ts_us: 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            assert!(msgs
                .iter()
                .any(|m| matches!(m, ServerMessage::VideoPacket(_))));
            assert!(msgs
                .iter()
                .any(|m| matches!(m, ServerMessage::FrameMeta(_))));
        }
    }

    #[test]
    fn web_shaped_control_rpc_payloads_match_local_server_core() {
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator_web_rpc_{}_{}",
            std::process::id(),
            crate::security::generate_token_128().unwrap()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let rom_bytes = build_synthetic_nes_rom();
        std::fs::write(tmp.join("web_test.nes"), &rom_bytes).unwrap();

        let media = ServerMediaManager::from_paths(Some(&tmp), None, None).unwrap();
        let mut session = ServerSession::new(ServerSessionConfig {
            media_manager: media,
            ..Default::default()
        });

        // 1. LoadSystem with `relPath` only AND with both `path` + `relPath`.
        let (r1, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "nes", "relPath": "web_test.nes" }),
        ));
        assert!(r1.ok, "load_system with relPath failed: {:?}", r1.error);

        let (r1b, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "nes",
                "path": "web_test.nes",
                "relPath": "web_test.nes"
            }),
        ));
        assert!(
            r1b.ok,
            "load_system with path+relPath failed: {:?}",
            r1b.error
        );

        // Step 3 frames so SaveState + Rewind have live history.
        for i in 1..=3u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: i,
                    client_ts_us: i as u64 * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }

        // 2. LoadState with `dataBase64` (web shape).
        let (save_r, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_r.ok);
        let b64 = save_r.result.unwrap()["wmltBase64"]
            .as_str()
            .unwrap()
            .to_string();
        let (load_r, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::LoadState,
            serde_json::json!({ "dataBase64": b64 }),
        ));
        assert!(
            load_r.ok,
            "load_state with dataBase64 failed: {:?}",
            load_r.error
        );

        // 3. RewindOp with `action: "config"`, `maxMb`, and `step` with `steps`.
        let (rw_cfg, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::RewindOp,
            serde_json::json!({
                "action": "config",
                "enabled": true,
                "maxMb": 128,
                "stride": 1
            }),
        ));
        assert!(rw_cfg.ok, "rewind config failed: {:?}", rw_cfg.error);
        assert_eq!(rw_cfg.result.unwrap()["capMb"], 128);

        let (rw_step, extra) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "steps": 1 }),
        ));
        assert!(
            rw_step.ok,
            "rewind step with steps failed: {:?}",
            rw_step.error
        );
        assert!(!extra.is_empty());

        // 4. SyncCheats with web `cheats` array (both `ram-write` and `rom-compare-replace`).
        let (cheat_r, _) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::SyncCheats,
            serde_json::json!({
                "cheats": [
                    {
                        "name": "Lives",
                        "code": "075A:09",
                        "kind": "ram-write",
                        "enabled": true,
                        "addr": 0x075A,
                        "size": 1,
                        "value": 9,
                        "bank": 0
                    },
                    {
                        "name": "Patch",
                        "code": "SXIOPO",
                        "kind": "rom-compare-replace",
                        "enabled": true,
                        "addr": 0x8000,
                        "size": 1,
                        "value": 0xAD,
                        "compare": 0xA9
                    }
                ]
            }),
        ));
        assert!(
            cheat_r.ok,
            "sync_cheats with web cheats failed: {:?}",
            cheat_r.error
        );
        assert_eq!(cheat_r.result.unwrap()["activeCount"], 2);

        // 5. MountFirmware with `slotKey` + `dataBase64` on GBA.
        #[cfg(feature = "sys-gba")]
        {
            let (gba_load, _) = session.handle_control_req(&ControlReqPayload::new(
                8,
                ControlOp::LoadSystem,
                serde_json::json!({ "system": "gba" }),
            ));
            assert!(gba_load.ok);
            let dummy_bios = vec![0u8; 16_384];
            let (fw_r, _) = session.handle_control_req(&ControlReqPayload::new(
                9,
                ControlOp::MountFirmware,
                serde_json::json!({
                    "slotKey": "gba-bios",
                    "dataBase64": BASE64_STD.encode(&dummy_bios)
                }),
            ));
            assert!(
                fw_r.ok,
                "mount_firmware with slotKey failed: {:?}",
                fw_r.error
            );
            assert_eq!(fw_r.result.unwrap()["slotId"], "gba-bios");
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(feature = "sys-psp")]
    #[test]
    fn psp_session_wires_live_cranelift_native_jit_and_respects_disable_flag() {
        // 1. Default (`prefer_cranelift: true`): activates live Stage 2B Cranelift JIT on supported hosts.
        let mut jit_session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: true,
            ..Default::default()
        });
        let (resp, _) = jit_session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "psp", "syntheticSmoke": true }),
        ));
        assert!(resp.ok, "PSP load failed: {:?}", resp.error);

        let supported = native_jit_supported();
        let expected_jit_mode = if supported {
            JitMode::Cranelift
        } else {
            JitMode::Ir
        };
        assert_eq!(
            jit_session.jit_backend(),
            if supported {
                JitBackendKind::Cranelift
            } else {
                JitBackendKind::IrInterpreter
            }
        );

        let stats_before =
            inspect_native_jit_stats(jit_session.machine.as_deref().expect("PSP machine loaded"))
                .expect("PSP exposes native JIT stats");
        assert_eq!(stats_before.enabled, supported);
        if supported {
            assert!(stats_before.active);
        }

        // Step 32 frames so hot loops exceed DEFAULT_HOT_THRESHOLD=16 and execute native Cranelift code.
        let mut last_jit_mode = None;
        for seq in 1..=32u32 {
            let msgs = jit_session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: seq as u64 * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            for m in msgs {
                if let ServerMessage::FrameMeta(fm) = m {
                    last_jit_mode = Some(fm.jit_mode);
                }
            }
        }
        assert_eq!(last_jit_mode, Some(expected_jit_mode));

        if supported {
            let stats_after = inspect_native_jit_stats(
                jit_session.machine.as_deref().expect("PSP machine loaded"),
            )
            .expect("PSP exposes native JIT stats");
            assert!(
                stats_after.compilations >= 1,
                "expected ServerSession PSP Cranelift JIT to compile >= 1 hot block"
            );
            assert!(
                stats_after.jit_hits >= 10,
                "expected ServerSession PSP Cranelift JIT hits >= 10, got {}",
                stats_after.jit_hits
            );
        }

        // 2. Explicitly disabled (`prefer_cranelift: false`): forces Stage 1 IR interpreter.
        let mut ir_session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });
        assert_eq!(ir_session.jit_backend(), JitBackendKind::IrInterpreter);
        let (resp2, _) = ir_session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "psp", "syntheticSmoke": true }),
        ));
        assert!(resp2.ok, "PSP IR load failed: {:?}", resp2.error);
        let ir_stats =
            inspect_native_jit_stats(ir_session.machine.as_deref().expect("PSP machine loaded"))
                .expect("PSP exposes native JIT stats");
        assert!(!ir_stats.enabled);

        let msgs = ir_session
            .step_input_packet(InputPacket {
                input_seq: 1,
                client_ts_us: 16_667,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        let fm = msgs
            .iter()
            .find_map(|m| match m {
                ServerMessage::FrameMeta(fm) => Some(*fm),
                _ => None,
            })
            .expect("expected FrameMeta");
        assert_eq!(fm.jit_mode, JitMode::Ir);
    }

    #[cfg(feature = "sys-n64")]
    fn build_static_frame_n64_rdp_z64() -> Vec<u8> {
        const BOOT_PC: u32 = 0x8000_0400;
        const FB_PHYS: u32 = 0x0010_0000;
        const RDP_LIST_PHYS: u32 = 0x0015_0000;

        fn lui(rt: u32, imm: u16) -> u32 {
            (0x0F << 26) | ((rt & 31) << 16) | u32::from(imm)
        }
        fn ori(rt: u32, rs: u32, imm: u16) -> u32 {
            (0x0D << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | u32::from(imm)
        }
        fn addiu(rt: u32, rs: u32, imm: i16) -> u32 {
            (0x09 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | u32::from(imm as u16)
        }
        fn sw(rt: u32, off: i16, base: u32) -> u32 {
            (0x2B << 26) | ((base & 31) << 21) | ((rt & 31) << 16) | u32::from(off as u16)
        }
        fn beq(rs: u32, rt: u32, rel_words: i16) -> u32 {
            (0x04 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | u32::from(rel_words as u16)
        }
        fn li32(out: &mut Vec<u32>, rt: u32, val: u32) {
            out.push(lui(rt, (val >> 16) as u16));
            let lo = (val & 0xFFFF) as u16;
            if lo != 0 {
                out.push(ori(rt, rt, lo));
            }
        }

        let mut c = Vec::new();
        // Configure VI: 320x240 RGBA5551 at FB_PHYS
        c.push(lui(16, 0xA440));
        li32(&mut c, 8, 0x0000_0302);
        c.push(sw(8, 0x00, 16));
        li32(&mut c, 8, FB_PHYS);
        c.push(sw(8, 0x04, 16));
        c.push(addiu(8, 0, 320));
        c.push(sw(8, 0x08, 16));
        c.push(addiu(8, 0, 0x200));
        c.push(sw(8, 0x0C, 16));
        li32(&mut c, 8, (108 << 16) | 748);
        c.push(sw(8, 0x24, 16));
        li32(&mut c, 8, (37 << 16) | 517);
        c.push(sw(8, 0x28, 16));
        c.push(addiu(8, 0, 0x0200));
        c.push(sw(8, 0x30, 16));
        c.push(addiu(8, 0, 0x0400));
        c.push(sw(8, 0x34, 16));

        // Submit ONE RDP display list (SetColorImage, SetScissor, SetOtherModes(Fill),
        // SetFillColor, FillRectangle, SyncFull) then spin forever with no further RDP commands.
        li32(&mut c, 19, 0xA000_0000 | RDP_LIST_PHYS);
        c.push(lui(20, 0xA410));

        li32(&mut c, 8, 0xFF10_013F);
        c.push(sw(8, 0x00, 19));
        li32(&mut c, 8, FB_PHYS);
        c.push(sw(8, 0x04, 19));

        li32(&mut c, 8, 0xED00_0000);
        c.push(sw(8, 0x08, 19));
        li32(&mut c, 8, ((320 << 2) << 12) | (240 << 2));
        c.push(sw(8, 0x0C, 19));

        li32(&mut c, 8, 0xEF30_0000);
        c.push(sw(8, 0x10, 19));
        c.push(sw(0, 0x14, 19));

        li32(&mut c, 8, 0xF700_0000);
        c.push(sw(8, 0x18, 19));
        li32(&mut c, 8, 0x07C1_07C1);
        c.push(sw(8, 0x1C, 19));

        li32(&mut c, 8, 0xF600_0000 | ((319 << 2) << 12) | (239 << 2));
        c.push(sw(8, 0x20, 19));
        c.push(sw(0, 0x24, 19));

        li32(&mut c, 8, 0xE900_0000);
        c.push(sw(8, 0x28, 19));
        c.push(sw(0, 0x2C, 19));

        li32(&mut c, 8, RDP_LIST_PHYS);
        c.push(sw(8, 0x00, 20));
        li32(&mut c, 8, RDP_LIST_PHYS + 48);
        c.push(sw(8, 0x04, 20));

        // Static idle loop (`beq $zero, $zero, -1; nop`)
        c.push(beq(0, 0, -1));
        c.push(0);

        let mut rom = vec![0u8; 0x2000];
        rom[0..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
        rom[4..8].copy_from_slice(&0x0000_000Fu32.to_be_bytes());
        rom[8..12].copy_from_slice(&BOOT_PC.to_be_bytes());
        rom[12..16].copy_from_slice(&0x0000_1444u32.to_be_bytes());
        rom[0x20..0x34].copy_from_slice(b"STATIC RDP TEST     ");
        rom[0x3B..0x40].copy_from_slice(b"NWME\x00");
        for (i, w) in c.iter().enumerate() {
            let off = 0x1000 + i * 4;
            rom[off..off + 4].copy_from_slice(&w.to_be_bytes());
        }
        rom
    }

    #[cfg(feature = "sys-n64")]
    #[test]
    fn n64_session_executes_wgp1_at_1x_and_4x_forwards_config_savestate_and_rewind() {
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "n64", "syntheticSmoke": true }),
        ));
        assert!(load_resp.ok, "N64 load failed: {:?}", load_resp.error);
        assert_eq!(session.internal_3d_scale, 1);

        // 1. Live N64 frames at 1x MUST execute HostWgpuRenderer::execute_wgp1 (Bug 7).
        let mut dims_1x = None;
        for seq in 1..=3u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            for m in msgs {
                if let ServerMessage::VideoPacket(v) = m {
                    dims_1x = Some((v.header.width, v.header.height));
                }
            }
        }
        assert_eq!(dims_1x, Some((320, 240)));
        assert!(
            session.cached_3d_frame.is_some(),
            "N64 1x frame with WGP1 commands must execute execute_wgp1"
        );

        // 2. Forward ALL N64 runtime config RPCs via op_set_config (Bug 8), including internalScale 4x.
        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "internalScale": 4,
                "n64RspMode": "hle",
                "n64RdpMode": "hle",
                "n64Region": "pal",
                "viAaDivot": false,
                "viGamma": false,
                "widescreen16x9": true,
                "controllerPaks": ["rumble", "mempak", "none", "rumble"]
            }),
        ));
        assert!(cfg_resp.ok, "N64 set_config failed: {:?}", cfg_resp.error);
        let cfg_res = cfg_resp.result.unwrap();
        assert_eq!(cfg_res["internalScale"], 4);
        assert_eq!(cfg_res["n64Config"]["internalScale"], 4);
        assert_eq!(cfg_res["n64Config"]["rspMode"], "hle");
        assert_eq!(cfg_res["n64Config"]["rdpMode"], "hle");
        assert_eq!(cfg_res["n64Config"]["region"], "pal");
        assert_eq!(cfg_res["n64Config"]["viAaDivot"], false);
        assert_eq!(cfg_res["n64Config"]["viGamma"], false);
        assert_eq!(cfg_res["n64Config"]["widescreen16x9"], true);
        assert_eq!(
            cfg_res["n64Config"]["controllerPaks"],
            serde_json::json!(["rumble", "mempak", "none", "rumble"])
        );
        assert!(
            session.cached_3d_frame.is_none(),
            "mode/scale change must clear cached 3D frame"
        );

        // Live 4x frame streams 1280x960 via execute_wgp1 with updated N64Machine::video_options!
        let msgs_4x = session
            .step_input_packet(InputPacket {
                input_seq: 4,
                client_ts_us: 4 * 16_667,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        let v_4x = msgs_4x
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) => Some(v),
                _ => None,
            })
            .expect("expected 4x VideoPacket");
        assert_eq!((v_4x.header.width, v_4x.header.height), (1280, 960));

        // Alias keys (`rspMode`, `rdpMode`, single `{port, kind}` controllerPaks, `n64ExpansionPak`).
        let (cfg_resp2, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SetConfig,
            serde_json::json!({
                "rspMode": "lle",
                "rdpMode": "webgpu-lle",
                "n64Region": "ntsc",
                "n64ExpansionPak": false,
                "controllerPaks": { "port": 2, "kind": "rumble" },
                "rewindStride": 1
            }),
        ));
        assert!(
            cfg_resp2.ok,
            "N64 alias set_config failed: {:?}",
            cfg_resp2.error
        );
        let cfg_res2 = cfg_resp2.result.unwrap();
        assert_eq!(cfg_res2["n64Config"]["rspMode"], "lle");
        assert_eq!(cfg_res2["n64Config"]["rdpMode"], "webgpu-lle");
        assert_eq!(cfg_res2["n64Config"]["region"], "ntsc");
        assert_eq!(cfg_res2["n64Config"]["expansionPak"], false);
        assert_eq!(cfg_res2["n64Config"]["rdramResized"], true);
        assert_eq!(cfg_res2["n64Config"]["controllerPaks"][2], "rumble");

        // Invalid N64 config RPC rejected cleanly.
        let (bad_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::SetConfig,
            serde_json::json!({ "n64RspMode": "invalid-mode" }),
        ));
        assert!(!bad_resp.ok);

        // 3. Step a few frames at 1x, then verify SaveState + LoadState + Rewind on N64.
        let (scale1_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::SetConfig,
            serde_json::json!({ "internalScale": 1 }),
        ));
        assert!(scale1_resp.ok);

        for seq in 5..=9u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }

        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok, "N64 save_state failed: {:?}", save_resp.error);
        let save_res = save_resp.result.unwrap();
        assert_eq!(save_res["system"], "n64");
        let wmlt_b64 = save_res["wmltBase64"].as_str().unwrap().to_string();

        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(
            load_state_resp.ok,
            "N64 load_state failed: {:?}",
            load_state_resp.error
        );
        assert_eq!(load_state_resp.result.unwrap()["system"], "n64");

        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            8,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "N64 rewind failed: {:?}", rw_resp.error);
        assert!(
            !extra.is_empty(),
            "N64 rewind must emit restored video packet"
        );
    }

    #[cfg(feature = "sys-n64")]
    #[test]
    fn n64_session_eliminates_static_frame_resolution_thrashing_at_4x() {
        let rom = build_static_frame_n64_rdp_z64();
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "n64",
                "internalScale": 4,
                "romBase64": BASE64_STD.encode(&rom),
            }),
        ));
        assert!(
            load_resp.ok,
            "N64 static ROM load failed: {:?}",
            load_resp.error
        );

        // Frame 1 executes RDP commands -> 1280x960 via execute_wgp1.
        let msgs1 = session
            .step_input_packet(InputPacket {
                input_seq: 1,
                client_ts_us: 16_667,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        assert!(
            !session.gpu_commands.is_empty(),
            "frame 1 must emit WGP1 commands"
        );
        let v1 = msgs1
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) => Some(v),
                _ => None,
            })
            .expect("frame 1 VideoPacket");
        assert_eq!((v1.header.width, v1.header.height), (1280, 960));

        // Frames 2..=4 have zero RDP commands (`gpu_commands.is_empty()`), yet MUST retain
        // 1280x960 without snapping back to 320x240!
        for seq in 2..=4u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            assert!(
                session.gpu_commands.is_empty(),
                "static frame {seq} must have empty gpu_commands"
            );
            let vp = msgs
                .iter()
                .find_map(|m| match m {
                    ServerMessage::VideoPacket(v) => Some(v),
                    _ => None,
                })
                .expect("static frame VideoPacket");
            assert_eq!(
                (vp.header.width, vp.header.height),
                (1280, 960),
                "static frame {seq} must not snap down to 320x240"
            );
        }

        // Changing internalScale resets cached 3D frame and scales 2D consistently to 2x (640x480).
        let (scale2_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({ "internalScale": 2 }),
        ));
        assert!(scale2_resp.ok);
        assert!(session.cached_3d_frame.is_none());

        let msgs5 = session
            .step_input_packet(InputPacket {
                input_seq: 5,
                client_ts_us: 5 * 16_667,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        let v5 = msgs5
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) => Some(v),
                _ => None,
            })
            .expect("frame 5 VideoPacket");
        assert_eq!((v5.header.width, v5.header.height), (640, 480));

        // Reset clears cached 3D frame cleanly and re-runs initial RDP frame at 2x (640x480).
        let (reset_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::Reset,
            serde_json::json!({ "kind": "hard" }),
        ));
        assert!(reset_resp.ok);
        assert!(session.cached_3d_frame.is_none());
        let msgs6 = session
            .step_input_packet(InputPacket {
                input_seq: 6,
                client_ts_us: 6 * 16_667,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        let v6 = msgs6
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) => Some(v),
                _ => None,
            })
            .expect("post-reset VideoPacket");
        assert_eq!((v6.header.width, v6.header.height), (640, 480));
        assert!(session.cached_3d_frame.is_some());
    }

    #[cfg(feature = "sys-dc")]
    #[test]
    fn dc_session_runs_dual_display_forwards_all_8_config_keys_savestate_and_rewind() {
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "dc", "syntheticSmoke": true }),
        ));
        assert!(load_resp.ok, "DC load failed: {:?}", load_resp.error);
        assert_eq!(session.internal_3d_scale, 1);

        // 1. Live Dreamcast frames emit primary PVR2 (display_id=0, 640x480) + VMU LCD (display_id=1, 48x32)
        //    + 48 kHz stereo PCM audio + FrameMeta.
        let mut d0_dims = None;
        let mut d1_dims = None;
        for seq in 1..=3u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            for m in msgs {
                match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => {
                        d0_dims = Some((v.header.width, v.header.height));
                    }
                    ServerMessage::VideoPacket(v) if v.header.display_id == 1 => {
                        d1_dims = Some((v.header.width, v.header.height));
                    }
                    ServerMessage::AudioPacket(a) => {
                        assert_eq!(a.sample_rate, 48_000);
                        assert_eq!(a.channels, 2);
                    }
                    ServerMessage::FrameMeta(fm) => {
                        assert!(fm.cycles_executed > 0);
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(d0_dims, Some((640, 480)));
        assert_eq!(d1_dims, Some((48, 32)));

        // 2. Forward ALL 8 Dreamcast runtime config RPC keys via op_set_config.
        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "dcRegion": "pal",
                "dcCable": "rgb",
                "dcOitEnabled": false,
                "dcModifierVolumes": false,
                "dcWidescreen16x9": true,
                "dcShowVmuLcd": false,
                "dcMaplePorts": ["vmu-only", "rumble-only", "none", "vmu-rumble"],
                "internalScale": 2
            }),
        ));
        assert!(cfg_resp.ok, "DC set_config failed: {:?}", cfg_resp.error);
        let cfg_res = cfg_resp.result.unwrap();
        assert_eq!(cfg_res["internalScale"], 2);
        assert_eq!(cfg_res["dcConfig"]["region"], "pal");
        assert_eq!(cfg_res["dcConfig"]["cable"], "rgb");
        assert_eq!(cfg_res["dcConfig"]["oitEnabled"], false);
        assert_eq!(cfg_res["dcConfig"]["modifierVolumes"], false);
        assert_eq!(cfg_res["dcConfig"]["widescreen16x9"], true);
        assert_eq!(cfg_res["dcConfig"]["showVmuLcd"], false);
        assert_eq!(cfg_res["dcConfig"]["internalScale"], 2);
        assert_eq!(cfg_res["dcConfig"]["timingChanged"], true);
        assert_eq!(
            cfg_res["dcConfig"]["maplePorts"],
            serde_json::json!(["vmu-only", "rumble-only", "none", "vmu-rumble"])
        );
        assert!(session.cached_3d_frame.is_none());

        // Scaled 2x frame streams 1280x960 cleanly.
        let msgs_2x = session
            .step_input_packet(InputPacket {
                input_seq: 4,
                client_ts_us: 4 * 16_667,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        let v_2x = msgs_2x
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                _ => None,
            })
            .expect("expected 2x DC VideoPacket");
        assert_eq!((v_2x.header.width, v_2x.header.height), (1280, 960));

        // Single `{port, slot}` object update + invalid cable rejection.
        let (cfg_resp2, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SetConfig,
            serde_json::json!({
                "dcRegion": "ntsc-u",
                "dcCable": "vga",
                "dcShowVmuLcd": true,
                "dcMaplePorts": { "port": 2, "slot": "vmu-only" },
                "internalScale": 1,
                "rewindStride": 1
            }),
        ));
        assert!(
            cfg_resp2.ok,
            "DC single-port set_config failed: {:?}",
            cfg_resp2.error
        );
        assert_eq!(
            cfg_resp2.result.unwrap()["dcConfig"]["maplePorts"][2],
            "vmu-only"
        );

        let (bad_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::SetConfig,
            serde_json::json!({ "dcCable": "invalid-cable" }),
        ));
        assert!(!bad_resp.ok);

        // 3. SaveState + LoadState + Rewind round-trip on Dreamcast.
        for seq in 5..=8u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }
        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok, "DC save_state failed: {:?}", save_resp.error);
        let save_res = save_resp.result.unwrap();
        assert_eq!(save_res["system"], "dc");
        let wmlt_b64 = save_res["wmltBase64"].as_str().unwrap().to_string();

        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(
            load_state_resp.ok,
            "DC load_state failed: {:?}",
            load_state_resp.error
        );
        assert_eq!(load_state_resp.result.unwrap()["system"], "dc");

        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "DC rewind failed: {:?}", rw_resp.error);
        assert!(
            !extra.is_empty(),
            "DC rewind must emit restored video packet"
        );
    }

    #[cfg(feature = "sys-dc")]
    #[test]
    fn dc_session_load_preserves_dc_region_and_rewind_at_4x_retains_2560x1920() {
        // Verify JSON serialization keeps `"region"` primary while accepting `"dcRegion"` alias.
        let parsed_params: LoadSystemParams = serde_json::from_value(serde_json::json!({
            "system": "dc",
            "syntheticSmoke": true,
            "dcRegion": "pal",
            "internalScale": 4
        }))
        .expect("LoadSystemParams should accept dcRegion alias");
        assert_eq!(parsed_params.region.as_deref(), Some("pal"));
        let serialized_params = serde_json::to_value(&parsed_params).unwrap();
        assert_eq!(serialized_params["region"], "pal");
        assert!(serialized_params.get("dcRegion").is_none());

        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "dc",
                "syntheticSmoke": true,
                "dcRegion": "pal",
                "internalScale": 4
            }),
        ));
        assert!(load_resp.ok, "DC load failed: {:?}", load_resp.error);
        assert_eq!(session.internal_3d_scale, 4);

        let snap =
            inspect_dc_runtime_config(session.machine.as_deref().expect("DC machine loaded"))
                .expect("DC runtime config");
        assert_eq!(snap.region, "pal");
        assert_eq!(snap.internal_scale, 4);

        // Step 6 frames at 4x (2560x1920 primary PVR2 + 48x32 VMU LCD).
        for seq in 1..=6u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 20_000,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let d0 = msgs
                .iter()
                .find_map(|m| match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => {
                        Some((v.header.width, v.header.height))
                    }
                    _ => None,
                })
                .expect("expected 4x DC primary VideoPacket");
            assert_eq!(d0, (2560, 1920));
        }

        // Rewind 2 frames at 4x: must re-render rewound WGP1 at 2560x1920 (never snap to 640x480)
        // while keeping display_id=1 VMU LCD at native 48x32.
        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "DC 4x rewind failed: {:?}", rw_resp.error);
        assert!(
            !session.gpu_commands.is_empty(),
            "rewound DC 3D frame must populate WGP1 commands via rewind_frames_with_gpu"
        );
        let d0_rw = extra
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) if v.header.display_id == 0 => {
                    Some((v.header.width, v.header.height))
                }
                _ => None,
            })
            .expect("expected rewound DC primary VideoPacket");
        let d1_rw = extra
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) if v.header.display_id == 1 => {
                    Some((v.header.width, v.header.height))
                }
                _ => None,
            })
            .expect("expected rewound DC VMU LCD VideoPacket");
        assert_eq!(d0_rw, (2560, 1920), "DC Rewind@4x must preserve 2560x1920");
        assert_eq!(
            d1_rw,
            (48, 32),
            "DC VMU LCD display_id=1 must stay native 48x32"
        );
        assert!(
            session.cached_3d_frame.is_some(),
            "rewound 3D frame should refresh cached_3d_frame"
        );
    }

    #[cfg(feature = "sys-n64")]
    #[test]
    fn n64_session_rewind_at_4x_upscales_cleanly_when_rewound_frame_has_no_wgp1() {
        let rom = build_static_frame_n64_rdp_z64();
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "n64",
                "internalScale": 4,
                "romBase64": BASE64_STD.encode(&rom),
            }),
        ));
        assert!(
            load_resp.ok,
            "N64 static ROM load failed: {:?}",
            load_resp.error
        );

        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({ "rewindStride": 1 }),
        ));
        assert!(cfg_resp.ok);

        // Frame 1 emits WGP1; frames 2..=5 emit zero WGP1 commands.
        for seq in 1..=5u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }

        // Rewind 2 frames to frame 3 (which emits no WGP1 snapshot): must still upscale cleanly
        // to 4x (1280x960) instead of snapping down to native 320x240.
        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "N64 4x rewind failed: {:?}", rw_resp.error);
        assert!(
            session.gpu_commands.is_empty(),
            "static frame 3 should have no WGP1 commands"
        );
        let d0_rw = extra
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) if v.header.display_id == 0 => {
                    Some((v.header.width, v.header.height))
                }
                _ => None,
            })
            .expect("expected rewound N64 VideoPacket");
        assert_eq!(
            d0_rw,
            (1280, 960),
            "Rewind@4x without WGP1 snapshot must cleanly upscale to base*4"
        );
    }

    #[cfg(feature = "sys-saturn")]
    #[test]
    fn saturn_session_executes_wgp1_at_1x_and_4x_forwards_config_savestate_and_rewind() {
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        // 1. Load Saturn with saturnRegion alias + syntheticSmoke at 1x.
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "saturn",
                "syntheticSmoke": true,
                "saturnRegion": "ntsc-u"
            }),
        ));
        assert!(load_resp.ok, "Saturn load failed: {:?}", load_resp.error);
        assert_eq!(session.internal_3d_scale, 1);

        // Live 1x Saturn frames MUST execute HostWgpuRenderer::execute_wgp1 (SHADER_SATURN_VDP1 = 6).
        let mut dims_1x = None;
        for seq in 1..=3u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            for m in msgs {
                match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => {
                        dims_1x = Some((v.header.width, v.header.height));
                    }
                    ServerMessage::AudioPacket(a) => {
                        assert_eq!(a.sample_rate, 48_000);
                        assert_eq!(a.channels, 2);
                    }
                    ServerMessage::FrameMeta(fm) => {
                        assert!(fm.cycles_executed > 0);
                    }
                    _ => {}
                }
            }
        }
        let (base_w, base_h) = dims_1x.expect("Saturn 1x VideoPacket");
        assert!(base_w >= 320 && base_h >= 224);
        assert!(
            session.cached_3d_frame.is_some(),
            "Saturn 1x frame with WGP1 SHADER_SATURN_VDP1 must execute execute_wgp1"
        );

        // 2. Forward ALL Saturn SetConfig keys matching saturn-control.ts & shell-policy.ts (incl. 4x scale).
        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "saturnRegion": "pal",
                "saturnCartSlot": "ram-4m",
                "saturnPadMode": "3d-pad",
                "saturnMeshSmoothAlpha": true,
                "saturnDeinterlace": "bob",
                "useWasmJit": false,
                "internalScale": 4,
                "rewindStride": 1
            }),
        ));
        assert!(
            cfg_resp.ok,
            "Saturn set_config failed: {:?}",
            cfg_resp.error
        );
        let cfg_res = cfg_resp.result.unwrap();
        assert_eq!(cfg_res["internalScale"], 4);
        assert_eq!(cfg_res["saturnConfig"]["region"], "pal");
        assert_eq!(cfg_res["saturnConfig"]["cartSlot"], "ram-4m");
        assert_eq!(cfg_res["saturnConfig"]["padMode"], "3d-pad");
        assert_eq!(cfg_res["saturnConfig"]["internalScale"], 4);
        assert_eq!(cfg_res["saturnConfig"]["meshSmoothAlpha"], true);
        assert_eq!(cfg_res["saturnConfig"]["deinterlace"], "bob");
        assert_eq!(cfg_res["saturnConfig"]["deinterlaceBob"], true);
        assert_eq!(cfg_res["saturnConfig"]["useWasmJit"], false);
        assert_eq!(cfg_res["saturnConfig"]["clearRewind"], true);
        assert!(session.cached_3d_frame.is_none());

        // Step 5 frames at 4x -> must stream (base_w * 4, base_h * 4)!
        let mut dims_4x = None;
        for seq in 4..=8u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 20_000,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let vp = msgs
                .iter()
                .find_map(|m| match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                    _ => None,
                })
                .expect("Saturn 4x VideoPacket");
            dims_4x = Some((vp.header.width, vp.header.height));
            assert_eq!(
                (vp.header.width, vp.header.height),
                (base_w * 4, base_h * 4),
                "Saturn 4x frame must stream scaled 4x dimensions"
            );
        }
        assert_eq!(dims_4x, Some((base_w * 4, base_h * 4)));

        // Reject invalid Saturn config key atomically without mutating state.
        let (bad_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SetConfig,
            serde_json::json!({ "saturnCartSlot": "invalid-cart" }),
        ));
        assert!(!bad_resp.ok);

        // 3. Rewind 2 frames at 4x: MUST retain 4x scaled dimensions (never snap back to 1x)!
        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "Saturn 4x rewind failed: {:?}", rw_resp.error);
        let d0_rw = extra
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) if v.header.display_id == 0 => {
                    Some((v.header.width, v.header.height))
                }
                _ => None,
            })
            .expect("expected rewound Saturn VideoPacket");
        assert_eq!(
            d0_rw,
            (base_w * 4, base_h * 4),
            "Saturn Rewind@4x must retain 4x resolution"
        );

        // 4. SaveState + LoadState round-trip.
        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(
            save_resp.ok,
            "Saturn save_state failed: {:?}",
            save_resp.error
        );
        let save_res = save_resp.result.unwrap();
        assert_eq!(save_res["system"], "saturn");
        let wmlt_b64 = save_res["wmltBase64"].as_str().unwrap().to_string();

        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(
            load_state_resp.ok,
            "Saturn load_state failed: {:?}",
            load_state_resp.error
        );
        assert_eq!(load_state_resp.result.unwrap()["system"], "saturn");
    }

    #[cfg(feature = "sys-32x")]
    #[test]
    fn sega32x_session_runs_forwards_config_savestate_and_rewind() {
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        // 1. Load Sega 32X with sega32xRegion alias + syntheticSmoke.
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "32x",
                "syntheticSmoke": true,
                "sega32xRegion": "ntsc-u"
            }),
        ));
        assert!(load_resp.ok, "32X load failed: {:?}", load_resp.error);

        // Step 4 live 2D frames and verify VideoPacket (320x224), 48 kHz AudioPacket, and FrameMeta.
        for seq in 1..=4u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let mut saw_video = false;
            let mut saw_audio = false;
            let mut saw_meta = false;
            for m in msgs {
                match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => {
                        assert_eq!((v.header.width, v.header.height), (320, 224));
                        saw_video = true;
                    }
                    ServerMessage::AudioPacket(a) => {
                        assert_eq!(a.sample_rate, 48_000);
                        assert_eq!(a.channels, 2);
                        saw_audio = true;
                    }
                    ServerMessage::FrameMeta(fm) => {
                        assert!(fm.cycles_executed > 0);
                        saw_meta = true;
                    }
                    _ => {}
                }
            }
            assert!(saw_video && saw_audio && saw_meta);
        }

        // 2. Forward ALL Sega 32X SetConfig keys from sega32x-control.ts & shell-policy.ts.
        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "sega32xRegion": "pal",
                "sega32xPadMode": "3button",
                "sega32xCompositeBlend": true,
                "useWasmJit": false,
                "rewindStride": 1
            }),
        ));
        assert!(cfg_resp.ok, "32X set_config failed: {:?}", cfg_resp.error);
        let cfg_res = cfg_resp.result.unwrap();
        assert_eq!(cfg_res["sega32xConfig"]["region"], "pal");
        assert_eq!(cfg_res["sega32xConfig"]["padMode"], "3button");
        assert_eq!(cfg_res["sega32xConfig"]["compositeBlend"], true);
        assert_eq!(cfg_res["sega32xConfig"]["useWasmJit"], false);
        assert_eq!(cfg_res["sega32xConfig"]["timingChanged"], true);

        // Reject invalid 32X config atomically.
        let (bad_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SetConfig,
            serde_json::json!({ "sega32xPadMode": "invalid-pad" }),
        ));
        assert!(!bad_resp.ok);

        // 3. Step frames after region switch (rewind cleared), then SaveState + LoadState + Rewind.
        for seq in 5..=9u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 20_000,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }

        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok, "32X save_state failed: {:?}", save_resp.error);
        let save_res = save_resp.result.unwrap();
        assert_eq!(save_res["system"], "32x");
        let wmlt_b64 = save_res["wmltBase64"].as_str().unwrap().to_string();

        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(
            load_state_resp.ok,
            "32X load_state failed: {:?}",
            load_state_resp.error
        );
        assert_eq!(load_state_resp.result.unwrap()["system"], "32x");

        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "32X rewind failed: {:?}", rw_resp.error);
        assert!(
            !extra.is_empty(),
            "32X rewind must emit restored video packet"
        );
    }

    #[cfg(feature = "sys-saturn")]
    #[test]
    fn mount_drag_media_rejects_raw_single_file_ascii_cue_sheet() {
        let mut session = ServerSession::new(ServerSessionConfig::default());
        let raw_cue = b"FILE \"game.bin\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n";
        let cue_b64 = BASE64_STD.encode(raw_cue);

        // 1. Inline ASCII .cue WITHOUT fileName must be rejected by content sniffing (never executed as SH-2 FlatBin).
        let (resp_sniff, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "system": "saturn",
                "mode": "inline",
                "slotId": 0,
                "dataBase64": cue_b64,
            }),
        ));
        assert!(!resp_sniff.ok, "raw ASCII .cue must be rejected");
        let err_sniff = resp_sniff.error.as_deref().unwrap_or("");
        assert!(
            err_sniff.contains(".cue") && err_sniff.contains(".bin") && err_sniff.contains(".iso"),
            "error should explain companion .bin/.iso tracks are required: {err_sniff}"
        );

        // 2. Inline .cue WITH fileName must also be rejected cleanly.
        let (resp_name, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "system": "saturn",
                "mode": "inline",
                "slotId": 0,
                "fileName": "game.cue",
                "dataBase64": cue_b64,
            }),
        ));
        assert!(!resp_name.ok, "named .cue drag upload must be rejected");

        // 3. Remote-chunks .cue WITH fileName must also be rejected cleanly.
        let (resp_remote, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "system": "saturn",
                "mode": "remote-chunks",
                "slotId": 0,
                "fileName": "GAME.CUE",
                "sizeBytes": raw_cue.len(),
            }),
        ));
        assert!(
            !resp_remote.ok,
            "remote-chunks .cue upload must be rejected"
        );

        // 4. LoadSystem with inline romBase64 ASCII .cue must also be rejected cleanly.
        let (resp_load_b64, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "saturn",
                "romBase64": cue_b64,
            }),
        ));
        assert!(!resp_load_b64.ok, "romBase64 ASCII .cue must be rejected");

        // 5. Valid binary media still mounts cleanly via inline MountDragMedia.
        let nes_rom = build_synthetic_nes_rom();
        let (resp_ok, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "system": "nes",
                "mode": "inline",
                "slotId": 0,
                "fileName": "smoke.nes",
                "dataBase64": BASE64_STD.encode(&nes_rom),
            }),
        ));
        assert!(
            resp_ok.ok,
            "valid binary drag media failed: {:?}",
            resp_ok.error
        );
    }

    #[cfg(feature = "sys-neogeo")]
    #[test]
    fn neogeo_session_runs_dynamic_overscan_crop_bios_upload_config_savestate_and_rewind() {
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        // 1. Load Neo Geo with AES US defaults (320×224) + syntheticSmoke.
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "neogeo",
                "syntheticSmoke": true,
                "neogeoMachineMode": "aes",
                "neogeoRegion": "us"
            }),
        ));
        assert!(load_resp.ok, "Neo Geo load failed: {:?}", load_resp.error);

        for seq in 1..=3u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_778,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let mut saw_video = false;
            let mut saw_audio = false;
            for m in msgs {
                match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => {
                        assert_eq!((v.header.width, v.header.height), (320, 224));
                        saw_video = true;
                    }
                    ServerMessage::AudioPacket(a) => {
                        assert_eq!(a.sample_rate, 48_000);
                        assert_eq!(a.channels, 2);
                        saw_audio = true;
                    }
                    _ => {}
                }
            }
            assert!(saw_video && saw_audio);
        }

        // 2. Forward ALL 6 locked camelCase Neo Geo config keys -> MVS JP 304×224 overscan crop!
        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "neogeoMachineMode": "mvs",
                "neogeoRegion": "jp",
                "neogeoCropOverscan": true,
                "neogeoSpriteLimit": false,
                "neogeoBiosMode": "hle",
                "neogeoDipSwitches": 42,
                "rewindStride": 1
            }),
        ));
        assert!(
            cfg_resp.ok,
            "Neo Geo set_config failed: {:?}",
            cfg_resp.error
        );
        let cfg_res = cfg_resp.result.unwrap();
        assert_eq!(cfg_res["neogeoConfig"]["machineMode"], "mvs");
        assert_eq!(cfg_res["neogeoConfig"]["region"], "jp");
        assert_eq!(cfg_res["neogeoConfig"]["cropOverscan"], true);
        assert_eq!(cfg_res["neogeoConfig"]["spriteLimit"], false);
        assert_eq!(cfg_res["neogeoConfig"]["biosMode"], "hle");
        assert_eq!(cfg_res["neogeoConfig"]["dipSwitches"], 42);
        assert_eq!(cfg_res["neogeoConfig"]["outputWidth"], 304);
        assert_eq!(cfg_res["neogeoConfig"]["outputHeight"], 224);

        // Next stepped frames MUST stream 304×224 cleanly!
        for seq in 4..=8u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_896,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let vp = msgs
                .iter()
                .find_map(|m| match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                    _ => None,
                })
                .expect("expected 304x224 Neo Geo VideoPacket");
            assert_eq!((vp.header.width, vp.header.height), (304, 224));
        }

        // 3. Reject invalid Neo Geo config key atomically.
        let (bad_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SetConfig,
            serde_json::json!({ "neogeoBiosMode": "bogus" }),
        ));
        assert!(!bad_resp.ok);

        // 4. Mount optional BYO neogeo-bios (128 KiB) via MountFirmware, verifying rewind & encoder reset,
        //    then clear back to HLE and verify rewind & encoder reset again.
        let (rw_before_mount, _) = session.handle_control_req(&ControlReqPayload::new(
            40,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert!(rw_before_mount.ok);
        assert!(
            rw_before_mount.result.unwrap()["framesRewindable"]
                .as_u64()
                .unwrap_or(0)
                >= 1,
            "expected rewind history populated before mount_firmware"
        );

        let mut dummy_bios = vec![0x4Eu8; 128 * 1024];
        dummy_bios[0..4].copy_from_slice(&0x0010_F300u32.to_be_bytes());
        dummy_bios[4..8].copy_from_slice(&0x00C0_0400u32.to_be_bytes());
        dummy_bios[0x0400..0x0408]
            .copy_from_slice(&[0x46, 0xFC, 0x27, 0x00, 0x4E, 0x71, 0x60, 0xFC]);
        let (fw_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotKey": "neogeo-bios",
                "dataBase64": BASE64_STD.encode(&dummy_bios)
            }),
        ));
        assert!(
            fw_resp.ok,
            "Neo Geo mount_firmware failed: {:?}",
            fw_resp.error
        );
        let (rw_after_mount, _) = session.handle_control_req(&ControlReqPayload::new(
            41,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert!(rw_after_mount.ok);
        assert_eq!(
            rw_after_mount.result.unwrap()["framesRewindable"],
            0,
            "normal mount_firmware must clear rewind buffer after hard-reset"
        );
        let post_mount_msgs = session
            .step_input_packet(InputPacket {
                input_seq: 42,
                client_ts_us: 42 * 16_896,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        let post_mount_vp = post_mount_msgs
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                _ => None,
            })
            .expect("expected VideoPacket after mount_firmware");
        assert!(
            post_mount_vp.is_keyframe,
            "normal mount_firmware must reset video encoder so next frame is a keyframe"
        );
        assert_eq!(
            (post_mount_vp.header.width, post_mount_vp.header.height),
            (304, 224)
        );
        let post_mount_fm = post_mount_msgs
            .iter()
            .find_map(|m| match m {
                ServerMessage::FrameMeta(fm) => Some(fm),
                _ => None,
            })
            .expect("expected FrameMeta after mount_firmware");
        assert!(post_mount_fm.cycles_executed > 0);

        let (fw_clear, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotKey": "neogeo-bios",
                "clear": true
            }),
        ));
        assert!(
            fw_clear.ok,
            "Neo Geo clear_firmware failed: {:?}",
            fw_clear.error
        );
        let (rw_after_clear, _) = session.handle_control_req(&ControlReqPayload::new(
            51,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert!(rw_after_clear.ok);
        assert_eq!(
            rw_after_clear.result.unwrap()["framesRewindable"],
            0,
            "clear mount_firmware must clear rewind buffer"
        );

        // 5. Dual-CPU DebugRPC (68000 + Z80), SaveState, LoadState, and Rewind round-trip.
        let (dbg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::DebugRpc,
            serde_json::json!({ "method": "status" }),
        ));
        assert!(dbg_resp.ok);
        assert_eq!(dbg_resp.result.unwrap()["cpuCount"], 2);

        for seq in 9..=13u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_896,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }
        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok);
        let save_res = save_resp.result.unwrap();
        assert_eq!(save_res["system"], "neogeo");
        let wmlt_b64 = save_res["wmltBase64"].as_str().unwrap().to_string();

        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            8,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(load_state_resp.ok);
        assert_eq!(load_state_resp.result.unwrap()["system"], "neogeo");

        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            9,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "Neo Geo rewind failed: {:?}", rw_resp.error);
        assert!(!extra.is_empty());
    }

    #[cfg(feature = "sys-cps")]
    #[test]
    fn cps_session_runs_dynamic_tate_rotation_all_9_config_keys_savestate_and_rewind() {
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        // 1. Load CPS-1 landscape (384×224) + syntheticSmoke.
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "cps",
                "syntheticSmoke": true,
                "cpsBoard": "cps1",
                "cpsRotation": "normal",
                "cpsRegion": "us"
            }),
        ));
        assert!(load_resp.ok, "CPS load failed: {:?}", load_resp.error);

        for seq in 1..=3u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_768,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let vp = msgs
                .iter()
                .find_map(|m| match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                    _ => None,
                })
                .expect("expected 384x224 CPS VideoPacket");
            assert_eq!((vp.header.width, vp.header.height), (384, 224));
        }

        // 2. Forward ALL 9 locked camelCase CPS config keys -> CPS-2 TATE CW (224×384)!
        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "cpsBoard": "cps2",
                "cpsRotation": "tate-cw",
                "cpsTateRotateControls": true,
                "cpsPlayers": 4,
                "cpsRegion": "jp",
                "cpsQsoundEcho": false,
                "cpsDipA": 0xAA,
                "cpsDipB": 0xBB,
                "cpsDipC": 0xCC,
                "rewindStride": 1
            }),
        ));
        assert!(cfg_resp.ok, "CPS set_config failed: {:?}", cfg_resp.error);
        let cfg_res = cfg_resp.result.unwrap();
        assert_eq!(cfg_res["cpsConfig"]["board"], "cps2");
        assert_eq!(cfg_res["cpsConfig"]["effectiveBoard"], "cps2");
        assert_eq!(cfg_res["cpsConfig"]["rotation"], "tate-cw");
        assert_eq!(cfg_res["cpsConfig"]["tateRotateControls"], true);
        assert_eq!(cfg_res["cpsConfig"]["players"], 4);
        assert_eq!(cfg_res["cpsConfig"]["region"], "jp");
        assert_eq!(cfg_res["cpsConfig"]["qsoundEcho"], false);
        assert_eq!(cfg_res["cpsConfig"]["dipA"], 0xAA);
        assert_eq!(cfg_res["cpsConfig"]["dipB"], 0xBB);
        assert_eq!(cfg_res["cpsConfig"]["dipC"], 0xCC);
        assert_eq!(cfg_res["cpsConfig"]["outputWidth"], 224);
        assert_eq!(cfg_res["cpsConfig"]["outputHeight"], 384);

        // Next stepped frames MUST dynamically stream 224×384 TATE dimensions!
        for seq in 4..=8u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_768,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let vp = msgs
                .iter()
                .find_map(|m| match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                    _ => None,
                })
                .expect("expected 224x384 CPS TATE VideoPacket");
            assert_eq!((vp.header.width, vp.header.height), (224, 384));
        }

        // Rotate dynamically to tate-ccw (224×384) and back to normal (384×224).
        let (ccw_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SetConfig,
            serde_json::json!({ "cpsRotation": "tate-ccw" }),
        ));
        assert!(ccw_resp.ok);
        let msgs_ccw = session
            .step_input_packet(InputPacket {
                input_seq: 9,
                client_ts_us: 9 * 16_768,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        let vp_ccw = msgs_ccw
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                _ => None,
            })
            .expect("expected 224x384 CCW VideoPacket");
        assert_eq!((vp_ccw.header.width, vp_ccw.header.height), (224, 384));

        // Reject invalid CPS player count atomically.
        let (bad_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::SetConfig,
            serde_json::json!({ "cpsPlayers": 3 }),
        ));
        assert!(!bad_resp.ok);

        // Dual-CPU DebugRPC (68000 + Z80), SaveState, LoadState, and Rewind round-trip.
        let (dbg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::DebugRpc,
            serde_json::json!({ "method": "status" }),
        ));
        assert!(dbg_resp.ok);
        assert_eq!(dbg_resp.result.unwrap()["cpuCount"], 2);

        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok);
        let save_res = save_resp.result.unwrap();
        assert_eq!(save_res["system"], "cps");
        let wmlt_b64 = save_res["wmltBase64"].as_str().unwrap().to_string();

        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(load_state_resp.ok);
        assert_eq!(load_state_resp.result.unwrap()["system"], "cps");

        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            8,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "CPS rewind failed: {:?}", rw_resp.error);
        assert!(!extra.is_empty());
    }

    #[cfg(feature = "sys-ws")]
    #[test]
    fn ws_session_runs_dynamic_tate_boot_firmware_all_6_config_keys_savestate_and_rewind() {
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        // 1. Load WonderSwan Color horizontal (224×144) + syntheticSmoke.
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "ws",
                "syntheticSmoke": true,
                "wsModel": "color",
                "wsOrientation": "horizontal"
            }),
        ));
        assert!(load_resp.ok, "WS load failed: {:?}", load_resp.error);

        for seq in 1..=3u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 13_250,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let vp = msgs
                .iter()
                .find_map(|m| match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                    _ => None,
                })
                .expect("expected 224x144 WS VideoPacket");
            assert_eq!((vp.header.width, vp.header.height), (224, 144));
        }

        // 2. Forward ALL 6 locked camelCase WS config keys -> Vertical TATE 144×224!
        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "wsModel": "swancrystal",
                "wsOrientation": "vertical",
                "wsAutoRotateControls": true,
                "wsLcdColorCorrection": false,
                "wsLcdPersistence": true,
                "wsMonoPalette": "amber",
                "rewindStride": 1
            }),
        ));
        assert!(cfg_resp.ok, "WS set_config failed: {:?}", cfg_resp.error);
        let cfg_res = cfg_resp.result.unwrap();
        assert_eq!(cfg_res["wsConfig"]["model"], "swancrystal");
        assert_eq!(cfg_res["wsConfig"]["effectiveModel"], "swancrystal");
        assert_eq!(cfg_res["wsConfig"]["orientation"], "vertical");
        assert_eq!(cfg_res["wsConfig"]["effectiveVertical"], true);
        assert_eq!(cfg_res["wsConfig"]["autoRotateControls"], true);
        assert_eq!(cfg_res["wsConfig"]["lcdColorCorrection"], false);
        assert_eq!(cfg_res["wsConfig"]["lcdPersistence"], true);
        assert_eq!(cfg_res["wsConfig"]["monoPalette"], "amber");
        assert_eq!(cfg_res["wsConfig"]["outputWidth"], 144);
        assert_eq!(cfg_res["wsConfig"]["outputHeight"], 224);

        for seq in 4..=7u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 13_250,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let vp = msgs
                .iter()
                .find_map(|m| match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                    _ => None,
                })
                .expect("expected 144x224 WS TATE VideoPacket");
            assert_eq!((vp.header.width, vp.header.height), (144, 224));
            if seq == 4 {
                assert!(vp.is_keyframe, "WS TATE resize must emit keyframe");
            }
        }

        // 3. Reject invalid WS palette atomically.
        let (bad_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SetConfig,
            serde_json::json!({ "wsMonoPalette": "neon" }),
        ));
        assert!(!bad_resp.ok);

        // 4. Mount optional BYO ws-boot (8 KiB Color) & clear back to Direct Boot (clearing rewind & encoder).
        let mut dummy_boot = vec![0x90u8; 8192];
        dummy_boot[8192 - 16] = 0xEB;
        dummy_boot[8192 - 15] = 0xFE;
        let (fw_mount, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotKey": "ws-boot",
                "dataBase64": BASE64_STD.encode(&dummy_boot)
            }),
        ));
        assert!(
            fw_mount.ok,
            "WS mount_firmware failed: {:?}",
            fw_mount.error
        );
        let (rw_after_mount, _) = session.handle_control_req(&ControlReqPayload::new(
            41,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert_eq!(rw_after_mount.result.unwrap()["framesRewindable"], 0);

        let (fw_clear, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::MountFirmware,
            serde_json::json!({ "slotKey": "ws-boot", "clear": true }),
        ));
        assert!(
            fw_clear.ok,
            "WS clear_firmware failed: {:?}",
            fw_clear.error
        );
        assert_eq!(fw_clear.result.unwrap()["cleared"], true);

        // 5. DebugRPC, SaveState, LoadState, and Rewind round-trip.
        let (dbg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::DebugRpc,
            serde_json::json!({ "method": "status" }),
        ));
        assert!(dbg_resp.ok);
        assert_eq!(dbg_resp.result.unwrap()["cpuCount"], 1);

        for seq in 8..=11u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 13_250,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }
        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok);
        let save_res = save_resp.result.unwrap();
        assert_eq!(save_res["system"], "ws");
        let wmlt_b64 = save_res["wmltBase64"].as_str().unwrap().to_string();

        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            8,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(load_state_resp.ok);
        assert_eq!(load_state_resp.result.unwrap()["system"], "ws");

        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            9,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "WS rewind failed: {:?}", rw_resp.error);
        assert!(!extra.is_empty());
    }

    #[cfg(feature = "sys-ngp")]
    #[test]
    fn ngp_session_runs_byo_bios_mount_clear_all_5_config_keys_dual_cpu_savestate_and_rewind() {
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "ngp",
                "syntheticSmoke": true,
                "ngpModel": "color",
                "ngpLanguage": "en",
                "ngpBiosMode": "hle"
            }),
        ));
        assert!(load_resp.ok, "NGP load failed: {:?}", load_resp.error);

        for seq in 1..=3u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_680,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let vp = msgs
                .iter()
                .find_map(|m| match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                    _ => None,
                })
                .expect("expected 160x152 NGP VideoPacket");
            assert_eq!((vp.header.width, vp.header.height), (160, 152));
        }

        // Forward ALL 5 locked camelCase NGP config keys.
        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "ngpModel": "mono",
                "ngpLanguage": "jp",
                "ngpLcdColorCorrection": false,
                "ngpMonoPalette": "k1ge-green",
                "ngpBiosMode": "auto",
                "rewindStride": 1
            }),
        ));
        assert!(cfg_resp.ok, "NGP set_config failed: {:?}", cfg_resp.error);
        let cfg_res = cfg_resp.result.unwrap();
        assert_eq!(cfg_res["ngpConfig"]["model"], "mono");
        assert_eq!(cfg_res["ngpConfig"]["effectiveModel"], "mono");
        assert_eq!(cfg_res["ngpConfig"]["language"], "jp");
        assert_eq!(cfg_res["ngpConfig"]["lcdColorCorrection"], false);
        assert_eq!(cfg_res["ngpConfig"]["monoPalette"], "k1ge-green");
        assert_eq!(cfg_res["ngpConfig"]["biosMode"], "auto");
        assert_eq!(cfg_res["ngpConfig"]["outputWidth"], 160);
        assert_eq!(cfg_res["ngpConfig"]["outputHeight"], 152);

        let (bad_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SetConfig,
            serde_json::json!({ "ngpBiosMode": "bogus" }),
        ));
        assert!(!bad_resp.ok);

        // Step frames to populate rewind, then mount 64 KiB BYO ngp-bios -> verify rewind & encoder reset.
        for seq in 4..=6u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_680,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }
        let mut byo_bios = vec![0xFFu8; 64 * 1024];
        byo_bios[0x00F0] = 0x07; // RETI
        byo_bios[0x0100..0x0103].copy_from_slice(&[0x05, 0x68, 0xFD]); // HALT; JR T, -3
        byo_bios[0xFF00..0xFF04].copy_from_slice(&0x00FF_0100u32.to_le_bytes());
        for vec_idx in 1..40usize {
            let off = 0xFF00 + vec_idx * 4;
            byo_bios[off..off + 4].copy_from_slice(&0x00FF_00F0u32.to_le_bytes());
        }
        let (fw_mount, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotKey": "ngp-bios",
                "dataBase64": BASE64_STD.encode(&byo_bios)
            }),
        ));
        assert!(
            fw_mount.ok,
            "NGP mount_firmware failed: {:?}",
            fw_mount.error
        );
        let (rw_after_mount, _) = session.handle_control_req(&ControlReqPayload::new(
            41,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert_eq!(rw_after_mount.result.unwrap()["framesRewindable"], 0);

        let post_mount = session
            .step_input_packet(InputPacket {
                input_seq: 7,
                client_ts_us: 7 * 16_680,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        let vp_mount = post_mount
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                _ => None,
            })
            .expect("expected VideoPacket after ngp-bios mount");
        assert!(vp_mount.is_keyframe);

        let (fw_clear, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::MountFirmware,
            serde_json::json!({ "slotKey": "ngp-bios", "clear": true }),
        ));
        assert!(
            fw_clear.ok,
            "NGP clear_firmware failed: {:?}",
            fw_clear.error
        );
        assert_eq!(fw_clear.result.unwrap()["cleared"], true);
        let (rw_after_clear, _) = session.handle_control_req(&ControlReqPayload::new(
            51,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert_eq!(rw_after_clear.result.unwrap()["framesRewindable"], 0);

        // Dual-CPU DebugRPC (TLCS-900/H + Z80A), SaveState, LoadState, and Rewind.
        let (dbg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::DebugRpc,
            serde_json::json!({ "method": "status" }),
        ));
        assert!(dbg_resp.ok);
        assert_eq!(dbg_resp.result.unwrap()["cpuCount"], 2);

        for seq in 8..=11u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_680,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }
        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok);
        let save_res = save_resp.result.unwrap();
        assert_eq!(save_res["system"], "ngp");
        let wmlt_b64 = save_res["wmltBase64"].as_str().unwrap().to_string();

        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            8,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(load_state_resp.ok);
        assert_eq!(load_state_resp.result.unwrap()["system"], "ngp");

        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            9,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "NGP rewind failed: {:?}", rw_resp.error);
        assert!(!extra.is_empty());
    }

    #[cfg(feature = "sys-vb")]
    #[test]
    fn vb_session_runs_dynamic_sbs_768x224_all_4_config_keys_savestate_and_rewind() {
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "vb",
                "syntheticSmoke": true,
                "vbStereoMode": "anaglyph-red-cyan",
                "vbEyeSelect": "left"
            }),
        ));
        assert!(load_resp.ok, "VB load failed: {:?}", load_resp.error);

        for seq in 1..=3u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 19_892,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let vp = msgs
                .iter()
                .find_map(|m| match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                    _ => None,
                })
                .expect("expected 384x224 VB VideoPacket");
            assert_eq!((vp.header.width, vp.header.height), (384, 224));
        }

        // Forward ALL 4 locked camelCase VB config keys -> 768×224 Side-by-Side 3D!
        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "vbStereoMode": "sbs-3d",
                "vbEyeSelect": "right",
                "vbAnaglyphGhosting": 15,
                "vbParallaxScale": 125,
                "rewindStride": 1
            }),
        ));
        assert!(cfg_resp.ok, "VB set_config failed: {:?}", cfg_resp.error);
        let cfg_res = cfg_resp.result.unwrap();
        assert_eq!(cfg_res["vbConfig"]["stereoMode"], "sbs-3d");
        assert_eq!(cfg_res["vbConfig"]["eyeSelect"], "right");
        assert_eq!(cfg_res["vbConfig"]["anaglyphGhosting"], 15);
        assert_eq!(cfg_res["vbConfig"]["parallaxScale"], 125);
        assert_eq!(cfg_res["vbConfig"]["outputWidth"], 768);
        assert_eq!(cfg_res["vbConfig"]["outputHeight"], 224);
        assert_eq!(cfg_res["vbConfig"]["dimensionsChanged"], true);

        for seq in 4..=7u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 19_892,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            let vp = msgs
                .iter()
                .find_map(|m| match m {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => Some(v),
                    _ => None,
                })
                .expect("expected 768x224 VB SBS 3D VideoPacket");
            assert_eq!((vp.header.width, vp.header.height), (768, 224));
            if seq == 4 {
                assert!(vp.is_keyframe, "VB SBS 3D resize must emit keyframe");
            }
        }

        let (bad_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SetConfig,
            serde_json::json!({ "vbStereoMode": "vr-hmd" }),
        ));
        assert!(!bad_resp.ok);

        let (dbg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::DebugRpc,
            serde_json::json!({ "method": "status" }),
        ));
        assert!(dbg_resp.ok);
        assert_eq!(dbg_resp.result.unwrap()["cpuCount"], 1);

        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok);
        let save_res = save_resp.result.unwrap();
        assert_eq!(save_res["system"], "vb");
        let wmlt_b64 = save_res["wmltBase64"].as_str().unwrap().to_string();

        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(load_state_resp.ok);
        assert_eq!(load_state_resp.result.unwrap()["system"], "vb");

        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "VB rewind failed: {:?}", rw_resp.error);
        assert!(!extra.is_empty());
    }

    #[cfg(all(feature = "sys-ws", feature = "sys-nes"))]
    #[test]
    fn mount_drag_media_flushes_persistent_saves_and_clears_rewind_on_slot0_and_system_switch() {
        let saves_dir = std::env::temp_dir().join(format!(
            "wasmulator_session_drag_flush_rewind_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&saves_dir);
        std::fs::create_dir_all(&saves_dir).unwrap();

        let media_manager = ServerMediaManager::from_paths(None, Some(&saves_dir), None).unwrap();
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            media_manager,
            ..Default::default()
        });

        // Build a minimal valid 64 KiB WonderSwan ROM (infinite jump at reset vector + 10-byte footer).
        let mut minimal_ws_rom = vec![0x90u8; 64 * 1024];
        let len = minimal_ws_rom.len();
        minimal_ws_rom[len - 16..len - 14].copy_from_slice(&[0xEB, 0xFE]);
        minimal_ws_rom[len - 10..len]
            .copy_from_slice(&[0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00]);
        let minimal_ws_b64 = BASE64_STD.encode(&minimal_ws_rom);

        // 1. Load WS synthetic smoke ROM (writes 0x5753 to Cart SRAM on boot) with jailed savePath.
        let same_sys_save = saves_dir.join("ws_same_sys.sav");
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "ws",
                "syntheticSmoke": true,
                "savePath": "ws_same_sys.sav",
            }),
        ));
        assert!(load_resp.ok, "WS load failed: {:?}", load_resp.error);
        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({ "rewindStride": 1 }),
        ));
        assert!(cfg_resp.ok);

        for seq in 1..=3u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 13_250,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }
        assert!(
            !same_sys_save.exists(),
            "deferred save file should remain unflushed until flush_persistent()"
        );
        let (rw_pre, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert!(
            rw_pre.result.unwrap()["framesRewindable"].as_u64().unwrap() >= 2,
            "rewind ring must have recorded frames prior to drag mount"
        );

        // Same-system Slot 0 drag mount MUST flush old cartridge SRAM and clear stale rewind keyframes.
        let (drag_same, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "system": "ws",
                "mode": "inline",
                "slotId": 0,
                "fileName": "replacement.wsc",
                "dataBase64": minimal_ws_b64,
            }),
        ));
        assert!(
            drag_same.ok,
            "same-system Slot 0 drag mount failed: {:?}",
            drag_same.error
        );
        assert!(
            same_sys_save.is_file(),
            "same-system Slot 0 drag mount must flush previous cartridge persistent save"
        );
        let flushed_same = std::fs::read(&same_sys_save).unwrap();
        assert!(flushed_same.len() >= 2);
        assert_eq!(&flushed_same[0..2], &0x5753u16.to_le_bytes());
        let (rw_after_slot0, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert_eq!(
            rw_after_slot0.result.unwrap()["framesRewindable"],
            0,
            "same-system Slot 0 drag mount must clear rewind buffer"
        );

        // Non-slot-0 drag mount (Slot 1 SRAM) on same system must NOT wipe rewind history.
        for seq in 4..=6u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 13_250,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }
        let (drag_slot1, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "system": "ws",
                "mode": "inline",
                "slotId": 1,
                "fileName": "save_import.sav",
                "dataBase64": BASE64_STD.encode(vec![0u8; 8192]),
            }),
        ));
        assert!(
            drag_slot1.ok,
            "Slot 1 drag mount failed: {:?}",
            drag_slot1.error
        );
        let (rw_after_slot1, _) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert!(
            rw_after_slot1.result.unwrap()["framesRewindable"]
                .as_u64()
                .unwrap()
                >= 2,
            "non-slot-0 drag mount should preserve rewind history"
        );

        // 2. Reload WS with a fresh save file, dirty SRAM, then switch system via MountDragMedia (WS -> NES).
        let switch_sys_save = saves_dir.join("ws_switch_sys.sav");
        let (load_resp2, _) = session.handle_control_req(&ControlReqPayload::new(
            8,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "ws",
                "syntheticSmoke": true,
                "savePath": "ws_switch_sys.sav",
            }),
        ));
        assert!(load_resp2.ok, "WS reload failed: {:?}", load_resp2.error);
        let (cfg_resp2, _) = session.handle_control_req(&ControlReqPayload::new(
            9,
            ControlOp::SetConfig,
            serde_json::json!({ "rewindStride": 1 }),
        ));
        assert!(cfg_resp2.ok);

        for seq in 7..=9u32 {
            let _ = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 13_250,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }
        assert!(!switch_sys_save.exists());

        let nes_rom = build_synthetic_nes_rom();
        let (drag_switch, _) = session.handle_control_req(&ControlReqPayload::new(
            10,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "system": "nes",
                "mode": "inline",
                "slotId": 0,
                "fileName": "smoke.nes",
                "dataBase64": BASE64_STD.encode(&nes_rom),
            }),
        ));
        assert!(
            drag_switch.ok,
            "system-switch drag mount failed: {:?}",
            drag_switch.error
        );
        assert_eq!(session.active_system(), Some(SystemId::Nes));
        assert!(
            switch_sys_save.is_file(),
            "system-switch drag mount must flush old machine persistent save before dropping it"
        );
        let flushed_switch = std::fs::read(&switch_sys_save).unwrap();
        assert!(flushed_switch.len() >= 2);
        assert_eq!(&flushed_switch[0..2], &0x5753u16.to_le_bytes());

        let (rw_after_switch, _) = session.handle_control_req(&ControlReqPayload::new(
            11,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert_eq!(rw_after_switch.result.unwrap()["framesRewindable"], 0);

        let _ = std::fs::remove_dir_all(&saves_dir);
    }

    #[cfg(feature = "sys-dos")]
    #[test]
    fn dos_session_set_config_debug_savestate_rewind_and_cue_bundle() {
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "dos",
                "syntheticSmoke": true,
                "dosProfile": "pc386dx",
                "dosRamMb": 16,
                "dosCgaComposite": false,
                "useWasmJit": false,
            }),
        ));
        assert!(load_resp.ok, "DOS load failed: {:?}", load_resp.error);

        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "dosProfile": "pcat286",
                "dosRamMb": 4,
                "dosCgaComposite": true,
                "useWasmJit": false,
                "rewindStride": 1,
            }),
        ));
        assert!(cfg_resp.ok, "DOS set_config failed: {:?}", cfg_resp.error);
        let dos_cfg = &cfg_resp.result.unwrap()["dosConfig"];
        assert_eq!(dos_cfg["profile"], "pcat286");
        assert_eq!(dos_cfg["ramMb"], 4);
        assert_eq!(dos_cfg["cgaComposite"], true);
        assert_eq!(dos_cfg["useWasmJit"], false);

        for seq in 1..=4u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 14_268,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            assert!(msgs
                .iter()
                .any(|m| matches!(m, ServerMessage::VideoPacket(_))));
        }

        // Invalid profile must fail atomically
        let (bad_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SetConfig,
            serde_json::json!({ "dosProfile": "alpha21064" }),
        ));
        assert!(!bad_resp.ok);

        // DebugRpc works on DosMachine via machine_inspector
        let (dbg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::DebugRpc,
            serde_json::json!({ "method": "status" }),
        ));
        assert!(dbg_resp.ok, "DOS debug_rpc failed: {:?}", dbg_resp.error);
        assert_eq!(dbg_resp.result.unwrap()["cpuCount"], 1);

        // SaveState + LoadState + Rewind
        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok);
        let wmlt_b64 = save_resp.result.unwrap()["wmltBase64"]
            .as_str()
            .unwrap()
            .to_string();
        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(load_state_resp.ok);
        assert_eq!(load_state_resp.result.unwrap()["system"], "dos");

        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "DOS rewind failed: {:?}", rw_resp.error);
        assert!(!extra.is_empty());

        // Single-file raw .cue drag still rejected cleanly
        let (cue_err, _) = session.handle_control_req(&ControlReqPayload::new(
            8,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "mode": "inline",
                "fileName": "cd.cue",
                "dataBase64": BASE64_STD.encode(b"FILE \"cd.bin\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n"),
            }),
        ));
        assert!(!cue_err.ok);
    }

    #[cfg(feature = "sys-fmtowns")]
    #[test]
    fn fmtowns_session_set_config_debug_savestate_rewind_and_firmware_clear() {
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "fmtowns",
                "syntheticSmoke": true,
                "fmtownsProfile": "fmtowns33",
                "fmtownsRamMb": 16,
                "fmtownsScanlineMode": "off",
                "useWasmJit": false,
            }),
        ));
        assert!(load_resp.ok, "FM Towns load failed: {:?}", load_resp.error);

        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "fmtownsProfile": "fmtowns20",
                "fmtownsRamMb": 8,
                "fmtownsScanlineMode": "15khz",
                "useWasmJit": false,
                "rewindStride": 1,
            }),
        ));
        assert!(
            cfg_resp.ok,
            "FM Towns set_config failed: {:?}",
            cfg_resp.error
        );
        let ft_cfg = &cfg_resp.result.unwrap()["fmtownsConfig"];
        assert_eq!(ft_cfg["profile"], "fmtowns20");
        assert_eq!(ft_cfg["ramMb"], 8);
        assert_eq!(ft_cfg["scanlineMode"], "15khz");
        assert_eq!(ft_cfg["useWasmJit"], false);

        for seq in 1..=4u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_683,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            assert!(msgs
                .iter()
                .any(|m| matches!(m, ServerMessage::VideoPacket(_))));
        }

        let (dbg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::DebugRpc,
            serde_json::json!({ "method": "status" }),
        ));
        assert!(
            dbg_resp.ok,
            "FM Towns debug_rpc failed: {:?}",
            dbg_resp.error
        );
        assert_eq!(dbg_resp.result.unwrap()["cpuCount"], 1);

        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok);
        let wmlt_b64 = save_resp.result.unwrap()["wmltBase64"]
            .as_str()
            .unwrap()
            .to_string();
        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(load_state_resp.ok);
        assert_eq!(load_state_resp.result.unwrap()["system"], "fmtowns");

        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "FM Towns rewind failed: {:?}", rw_resp.error);
        assert!(!extra.is_empty());

        // Clear optional BYO firmware slot cleanly
        let (clr_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::MountFirmware,
            serde_json::json!({ "slotId": "fmtowns-sys", "clear": true }),
        ));
        assert!(
            clr_resp.ok,
            "FM Towns clear firmware failed: {:?}",
            clr_resp.error
        );
    }

    #[cfg(feature = "sys-mcd")]
    #[test]
    fn mcd_session_set_config_triple_cpu_debug_savestate_rewind_and_bram_flush() {
        let saves_dir = std::env::temp_dir().join(format!(
            "wasmulator_session_mcd_bram_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&saves_dir);
        std::fs::create_dir_all(&saves_dir).unwrap();

        let media_manager = ServerMediaManager::from_paths(None, Some(&saves_dir), None).unwrap();
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            media_manager,
            ..Default::default()
        });

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "mcd",
                "syntheticSmoke": true,
                "mcdRegion": "us",
                "mcdPadMode": "6button",
                "mcdDeinterlace": "weave",
                "mcdCompositeBlend": false,
                "mcdBramCartEnabled": true,
                "savePath": "mcd-bram-int.brm",
            }),
        ));
        assert!(load_resp.ok, "MCD load failed: {:?}", load_resp.error);

        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "mcdRegion": "eu",
                "mcdPadMode": "3button",
                "mcdDeinterlace": "bob",
                "mcdCompositeBlend": true,
                "mcdBramCartEnabled": false,
                "rewindStride": 1,
            }),
        ));
        assert!(cfg_resp.ok, "MCD set_config failed: {:?}", cfg_resp.error);
        let mcd_cfg = &cfg_resp.result.unwrap()["mcdConfig"];
        assert_eq!(mcd_cfg["region"], "eu");
        assert_eq!(mcd_cfg["effectiveRegion"], "eu");
        assert_eq!(mcd_cfg["padMode"], "3button");
        assert_eq!(mcd_cfg["deinterlace"], "bob");
        assert_eq!(mcd_cfg["compositeBlend"], true);
        assert_eq!(mcd_cfg["bramCartEnabled"], false);

        for seq in 1..=4u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 20_120,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            assert!(msgs
                .iter()
                .any(|m| matches!(m, ServerMessage::VideoPacket(_))));
        }

        let (dbg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::DebugRpc,
            serde_json::json!({ "method": "status" }),
        ));
        assert!(dbg_resp.ok);
        assert_eq!(dbg_resp.result.unwrap()["cpuCount"], 3);

        let (save_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::SaveState,
            serde_json::json!({}),
        ));
        assert!(save_resp.ok);
        let wmlt_b64 = save_resp.result.unwrap()["wmltBase64"]
            .as_str()
            .unwrap()
            .to_string();
        let (load_state_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::LoadState,
            serde_json::json!({ "wmltBase64": wmlt_b64 }),
        ));
        assert!(load_state_resp.ok);
        assert_eq!(load_state_resp.result.unwrap()["system"], "mcd");

        let (rw_resp, extra) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "step", "frames": 2 }),
        ));
        assert!(rw_resp.ok, "MCD rewind failed: {:?}", rw_resp.error);
        assert!(!extra.is_empty());

        session.flush_persistent();
        let _ = std::fs::remove_dir_all(&saves_dir);
    }

    #[cfg(all(feature = "sys-dos", feature = "sys-fmtowns"))]
    #[test]
    fn mount_drag_media_inline_opens_writable_fdd_slots_without_write_protect() {
        use wasmulator_native_engine::fdd_is_write_protected;

        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });

        // 1. FM Towns FDD0 (slot 1): 1.23 MiB 2HD image (`77*2*8*1024`) must mount writable.
        let (ft_load, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "fmtowns", "syntheticSmoke": true }),
        ));
        assert!(ft_load.ok, "FM Towns load failed: {:?}", ft_load.error);

        let mut ft_fdd = vec![0u8; 77 * 2 * 8 * 1024];
        ft_fdd[0..4].copy_from_slice(b"IPL4");
        ft_fdd[0x0B..0x0D].copy_from_slice(&1024u16.to_le_bytes());
        ft_fdd[0x0D] = 1;
        ft_fdd[0x0E..0x10].copy_from_slice(&1u16.to_le_bytes());
        ft_fdd[0x10] = 2;
        ft_fdd[0x11..0x13].copy_from_slice(&192u16.to_le_bytes());
        ft_fdd[0x13..0x15].copy_from_slice(&1232u16.to_le_bytes());
        ft_fdd[0x15] = 0xFE;
        ft_fdd[0x16..0x18].copy_from_slice(&2u16.to_le_bytes());
        ft_fdd[0x18..0x1A].copy_from_slice(&8u16.to_le_bytes());
        ft_fdd[0x1A..0x1C].copy_from_slice(&2u16.to_le_bytes());
        ft_fdd[510] = 0x55;
        ft_fdd[511] = 0xAA;

        let (ft_mount, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "mode": "inline",
                "slotId": 1,
                "fileName": "fmtowns_boot.fdi",
                "dataBase64": BASE64_STD.encode(&ft_fdd),
            }),
        ));
        assert!(
            ft_mount.ok,
            "FM Towns inline FDD0 mount failed: {:?}",
            ft_mount.error
        );
        assert_eq!(
            fdd_is_write_protected(session.machine.as_ref().unwrap().as_ref(), 0),
            Some(false),
            "FM Towns FDD0 mounted via inline drag must be writable (not write-protected)"
        );

        // 2. DOS FDD_A (slot 0): 1.44 MiB 3.5" image (`80*2*18*512`) must mount writable.
        let (dos_load, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "dos", "syntheticSmoke": true }),
        ));
        assert!(dos_load.ok, "DOS load failed: {:?}", dos_load.error);

        let mut dos_fdd = vec![0u8; 80 * 2 * 18 * 512];
        dos_fdd[0x0B..0x0D].copy_from_slice(&512u16.to_le_bytes());
        dos_fdd[0x0D] = 1;
        dos_fdd[0x0E..0x10].copy_from_slice(&1u16.to_le_bytes());
        dos_fdd[0x10] = 2;
        dos_fdd[0x11..0x13].copy_from_slice(&224u16.to_le_bytes());
        dos_fdd[0x13..0x15].copy_from_slice(&2880u16.to_le_bytes());
        dos_fdd[0x15] = 0xF0;
        dos_fdd[0x16..0x18].copy_from_slice(&9u16.to_le_bytes());
        dos_fdd[0x18..0x1A].copy_from_slice(&18u16.to_le_bytes());
        dos_fdd[0x1A..0x1C].copy_from_slice(&2u16.to_le_bytes());
        dos_fdd[510] = 0x55;
        dos_fdd[511] = 0xAA;

        let (dos_mount, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "mode": "inline",
                "slotId": 0,
                "fileName": "dos_boot.ima",
                "dataBase64": BASE64_STD.encode(&dos_fdd),
            }),
        ));
        assert!(
            dos_mount.ok,
            "DOS inline FDD_A mount failed: {:?}",
            dos_mount.error
        );
        assert_eq!(
            fdd_is_write_protected(session.machine.as_ref().unwrap().as_ref(), 0),
            Some(false),
            "DOS FDD_A mounted via inline drag must be writable (not write-protected)"
        );
    }

    #[cfg(feature = "sys-mcd")]
    #[test]
    fn eject_media_flushes_persistent_clears_rewind_and_resets_video_encoder() {
        let saves_dir = std::env::temp_dir().join(format!(
            "wasmulator_session_eject_discipline_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&saves_dir);
        std::fs::create_dir_all(&saves_dir).unwrap();

        let media_manager = ServerMediaManager::from_paths(None, Some(&saves_dir), None).unwrap();
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            media_manager,
            ..Default::default()
        });

        let bram_path = saves_dir.join("eject-bram.brm");
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "mcd",
                "syntheticSmoke": true,
                "savePath": "eject-bram.brm",
            }),
        ));
        assert!(load_resp.ok, "MCD load failed: {:?}", load_resp.error);

        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({ "rewindStride": 1 }),
        ));
        assert!(cfg_resp.ok);

        for seq in 1..=6u32 {
            session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_688,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
        }
        assert!(
            !bram_path.exists(),
            "deferred Mega-CD BRAM file should remain unflushed until eject_media flushes persistent storage"
        );
        let (rw_before, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert!(
            rw_before.result.unwrap()["framesRewindable"]
                .as_u64()
                .unwrap()
                > 0,
            "rewind buffer must hold snapshots before eject_media"
        );

        let (eject_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::EjectMedia,
            serde_json::json!({ "slotId": 0 }),
        ));
        assert!(eject_resp.ok, "eject_media failed: {:?}", eject_resp.error);
        assert!(
            bram_path.is_file(),
            "op_eject_media must flush persistent storage before ejecting media"
        );
        assert_eq!(std::fs::read(&bram_path).unwrap().len(), 8192);

        let (rw_after, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::RewindOp,
            serde_json::json!({ "action": "stats" }),
        ));
        assert_eq!(
            rw_after.result.unwrap()["framesRewindable"],
            0,
            "op_eject_media must clear rewind buffer so zero stale frames remain"
        );

        let msgs_after = session
            .step_input_packet(InputPacket {
                input_seq: 7,
                client_ts_us: 7 * 16_688,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        let first_video = msgs_after
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) => Some(v),
                _ => None,
            })
            .expect("expected video frame after eject_media");
        assert!(
            first_video.is_keyframe,
            "op_eject_media must reset video encoder so next frame emits a keyframe"
        );

        let _ = std::fs::remove_dir_all(&saves_dir);
    }

    #[cfg(feature = "sys-mcd")]
    #[test]
    fn jailed_mcd_m3u_playlist_mounts_multi_disc_and_rejects_escapes() {
        let root =
            std::env::temp_dir().join(format!("wasmulator_session_mcd_m3u_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let roms_dir = root.join("roms");
        let outside_dir = root.join("outside");
        std::fs::create_dir_all(&roms_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();

        let build_min_mcd_iso = |region: &[u8; 16]| -> Vec<u8> {
            let mut iso = vec![0u8; 16 * 2048];
            iso[0x00..0x10].copy_from_slice(b"SEGADISCSYSTEM  ");
            iso[0x10..0x20].copy_from_slice(b"WASMULATOR_M3U  ");
            iso[0x30..0x34].copy_from_slice(&0x0000_0800u32.to_be_bytes());
            iso[0x34..0x38].copy_from_slice(&0x0000_0020u32.to_be_bytes());
            iso[0x40..0x44].copy_from_slice(&0x0000_1000u32.to_be_bytes());
            iso[0x44..0x48].copy_from_slice(&0x0000_0020u32.to_be_bytes());
            iso[0x100..0x110].copy_from_slice(b"SEGA MEGA DRIVE ");
            iso[0x1F0..0x200].copy_from_slice(region);
            // Minimal 68k idle loops at LBA 1 (IP) and LBA 2 (SP): NOP; BRA.S -4
            iso[0x0800..0x0804].copy_from_slice(&[0x4E, 0x71, 0x60, 0xFC]);
            iso[0x1000..0x1004].copy_from_slice(&[0x4E, 0x71, 0x60, 0xFC]);
            iso
        };

        let disc1 = build_min_mcd_iso(b"U               ");
        let disc2 = build_min_mcd_iso(b"E               ");
        std::fs::write(roms_dir.join("disc1.bin"), &disc1).unwrap();
        std::fs::write(
            roms_dir.join("disc1.cue"),
            "FILE \"disc1.bin\" BINARY\n  TRACK 01 MODE1/2048\n    INDEX 01 00:00:00\n",
        )
        .unwrap();
        std::fs::write(roms_dir.join("disc2.iso"), &disc2).unwrap();
        std::fs::write(
            roms_dir.join("game.m3u"),
            "# Mega-CD 2-disc playlist\ndisc1.cue\ndisc2.iso\n",
        )
        .unwrap();
        std::fs::write(outside_dir.join("secret.iso"), &disc1).unwrap();
        std::fs::write(
            roms_dir.join("escape_dotdot.m3u"),
            "../outside/secret.iso\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                outside_dir.join("secret.iso"),
                roms_dir.join("escape_link.iso"),
            )
            .unwrap();
            std::fs::write(roms_dir.join("escape_symlink.m3u"), "escape_link.iso\n").unwrap();
        }

        let media_manager = ServerMediaManager::from_paths(Some(&roms_dir), None, None).unwrap();
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            media_manager,
            ..Default::default()
        });

        let (ok_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "mcd", "path": "game.m3u" }),
        ));
        assert!(
            ok_resp.ok,
            "jailed MCD .m3u boot failed: {:?}",
            ok_resp.error
        );
        let msgs = session
            .step_input_packet(InputPacket {
                input_seq: 1,
                client_ts_us: 16_688,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        assert!(msgs
            .iter()
            .any(|m| matches!(m, ServerMessage::VideoPacket(_))));

        // Parent traversal (`../`) inside .m3u MUST be rejected!
        let (bad_dotdot, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "mcd", "path": "escape_dotdot.m3u" }),
        ));
        assert!(!bad_dotdot.ok, "../ escape in .m3u must be rejected");
        assert!(
            bad_dotdot
                .error
                .as_deref()
                .unwrap_or("")
                .to_ascii_lowercase()
                .contains("security"),
            "expected security error for ../ in .m3u, got {:?}",
            bad_dotdot.error
        );

        // Symlink escape inside .m3u MUST be rejected!
        #[cfg(unix)]
        {
            let (bad_sym, _) = session.handle_control_req(&ControlReqPayload::new(
                3,
                ControlOp::LoadSystem,
                serde_json::json!({ "system": "mcd", "path": "escape_symlink.m3u" }),
            ));
            assert!(!bad_sym.ok, "symlink escape in .m3u must be rejected");
            assert!(
                bad_sym
                    .error
                    .as_deref()
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains("security"),
                "expected security error for symlink escape in .m3u, got {:?}",
                bad_sym.error
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(all(feature = "sys-dos", feature = "sys-fmtowns"))]
    #[test]
    fn load_system_recovers_gracefully_from_corrupt_wcov_overlay() {
        let root = std::env::temp_dir().join(format!(
            "wasmulator_session_corrupt_wcov_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let roms_dir = root.join("roms");
        let saves_dir = root.join("saves");
        std::fs::create_dir_all(&roms_dir).unwrap();
        std::fs::create_dir_all(&saves_dir).unwrap();

        // Build minimal valid DOS HDD (`.vhd` raw 512*64) & FM Towns SCSI HDD (`.hd0` 4096 + 256K).
        let mut dos_hdd = vec![0u8; 64 * 512];
        dos_hdd[510] = 0x55;
        dos_hdd[511] = 0xAA;
        std::fs::write(roms_dir.join("drivec.vhd"), &dos_hdd).unwrap();

        let mut ft_hdd = vec![0u8; 4096 + 256 * 1024];
        ft_hdd[8..12].copy_from_slice(&4096u32.to_le_bytes());
        ft_hdd[12..16].copy_from_slice(&(256 * 1024u32).to_le_bytes());
        ft_hdd[16..20].copy_from_slice(&512u32.to_le_bytes());
        ft_hdd[20..24].copy_from_slice(&32u32.to_le_bytes());
        ft_hdd[24..28].copy_from_slice(&4u32.to_le_bytes());
        ft_hdd[28..32].copy_from_slice(&4u32.to_le_bytes());
        ft_hdd[4096 + 510] = 0x55;
        ft_hdd[4096 + 511] = 0xAA;
        std::fs::write(roms_dir.join("towns.hd0"), &ft_hdd).unwrap();

        // Seed deliberately corrupt `.wcov` files in `--saves-dir`.
        std::fs::write(
            saves_dir.join("dos_corrupt.wcov"),
            b"NOT_A_VALID_WCOV_HEADER_12345",
        )
        .unwrap();
        std::fs::write(
            saves_dir.join("ft_corrupt.wcov"),
            b"WCOV\xFF\xFF\xFF\xFFbad-crc-and-truncated",
        )
        .unwrap();

        let media_manager =
            ServerMediaManager::from_paths(Some(&roms_dir), Some(&saves_dir), None).unwrap();
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            media_manager,
            ..Default::default()
        });

        // 1. DOS must recover cleanly from corrupt `.wcov` without aborting `load_system`.
        let (dos_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "dos",
                "path": "drivec.vhd",
                "savePath": "dos_corrupt.wcov",
            }),
        ));
        assert!(
            dos_resp.ok,
            "DOS load_system must recover from corrupt .wcov: {:?}",
            dos_resp.error
        );
        let dos_stats = wasmulator_native_engine::dos_cow_stats_json(
            session.machine.as_ref().unwrap().as_ref(),
        )
        .unwrap();
        assert!(dos_stats.contains("\"mounted\":true"));
        assert!(dos_stats.contains("\"dirtyBlocks\":0"));

        // 2. FM Towns must recover cleanly from corrupt `.wcov` without aborting `load_system`.
        let (ft_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "fmtowns",
                "path": "towns.hd0",
                "savePath": "ft_corrupt.wcov",
            }),
        ));
        assert!(
            ft_resp.ok,
            "FM Towns load_system must recover from corrupt .wcov: {:?}",
            ft_resp.error
        );
        let ft_stats = wasmulator_native_engine::fmtowns_cow_stats_json(
            session.machine.as_ref().unwrap().as_ref(),
        )
        .unwrap();
        assert!(ft_stats.contains("\"mounted\":true"));
        assert!(ft_stats.contains("\"dirtyBlocks\":0"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(all(feature = "sys-dos", feature = "sys-fmtowns"))]
    #[test]
    fn set_config_browser_use_wasm_jit_does_not_disable_cranelift_native_jit() {
        let expected_native_jit = cfg!(feature = "native-jit") && native_jit_supported();

        // 1. Default server with Cranelift enabled (`prefer_cranelift: true`):
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: true,
            ..Default::default()
        });

        let (dos_load, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "dos",
                "syntheticSmoke": true,
                "useWasmJit": true,
            }),
        ));
        assert!(dos_load.ok, "DOS load failed: {:?}", dos_load.error);

        let (dos_cfg_on, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "dosProfile": "pc386dx",
                "useWasmJit": true,
            }),
        ));
        assert!(dos_cfg_on.ok);
        let dos_snap_on = &dos_cfg_on.result.unwrap()["dosConfig"];
        assert_eq!(dos_snap_on["nativeJitEnabled"], expected_native_jit);
        assert_eq!(dos_snap_on["useWasmJit"], false);

        let (dos_cfg_off, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::SetConfig,
            serde_json::json!({ "useWasmJit": false }),
        ));
        assert!(dos_cfg_off.ok);
        assert_eq!(
            dos_cfg_off.result.unwrap()["dosConfig"]["nativeJitEnabled"],
            expected_native_jit
        );

        let (ft_load, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "fmtowns",
                "syntheticSmoke": true,
                "useWasmJit": true,
            }),
        ));
        assert!(ft_load.ok, "FM Towns load failed: {:?}", ft_load.error);

        let (ft_cfg_on, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::SetConfig,
            serde_json::json!({
                "fmtownsScanlineMode": "15khz",
                "useWasmJit": true,
            }),
        ));
        assert!(ft_cfg_on.ok);
        let ft_snap_on = &ft_cfg_on.result.unwrap()["fmtownsConfig"];
        assert_eq!(ft_snap_on["nativeJitEnabled"], expected_native_jit);
        assert_eq!(ft_snap_on["useWasmJit"], false);

        // 2. Server started with `--no-native-jit` (`prefer_cranelift: false`):
        let mut no_jit = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            ..Default::default()
        });
        let (dos_no_jit, _) = no_jit.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "dos", "syntheticSmoke": true }),
        ));
        assert!(dos_no_jit.ok);
        let (dos_no_jit_cfg, _) = no_jit.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({ "dosCgaComposite": true }),
        ));
        assert!(dos_no_jit_cfg.ok);
        assert_eq!(
            dos_no_jit_cfg.result.unwrap()["dosConfig"]["nativeJitEnabled"],
            false
        );
    }

    #[cfg(feature = "sys-c64")]
    #[test]
    fn session_runs_c64_with_set_config_writable_drag_media_firmware_clear_and_eject() {
        let mut session = ServerSession::new(ServerSessionConfig::default());

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "c64",
                "syntheticSmoke": true,
                "c64Region": "pal",
                "c64SidModel": "6581",
                "c64ShowBorders": true,
            }),
        ));
        assert!(load_resp.ok, "C64 load failed: {:?}", load_resp.error);

        // Step frames so Rewind captures history, then toggle live/resetting set_config keys.
        for seq in 1..=4u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 19_950,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            assert!(msgs
                .iter()
                .any(|m| matches!(m, ServerMessage::VideoPacket(_))));
        }

        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "c64Region": "ntsc",
                "c64SidModel": "8580",
                "c64DigiBoost": true,
                "c64ShowBorders": false,
                "c64JoySwap": true,
                "c64Mouse1351": true,
                "c64TrueDrive1541": true,
            }),
        ));
        assert!(cfg_resp.ok, "C64 set_config failed: {:?}", cfg_resp.error);
        let c64_cfg = &cfg_resp.result.unwrap()["c64Config"];
        assert_eq!(c64_cfg["region"], "ntsc");
        assert_eq!(c64_cfg["sidModel"], "8580");
        assert_eq!(c64_cfg["digiBoost"], true);
        assert_eq!(c64_cfg["showBorders"], false);
        assert_eq!(c64_cfg["joySwap"], true);
        assert_eq!(c64_cfg["mouse1351"], true);
        assert_eq!(c64_cfg["trueDrive1541"], true);
        assert_eq!(c64_cfg["dimensionsChanged"], true);
        assert_eq!(c64_cfg["clearRewind"], true);

        // Mount inline writable .d64 onto slot 1 (DISK8) and verify writable (not write-protected) + eject.
        let d64_blank = vec![0u8; 174_848];
        let (drag_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "mode": "inline",
                "slotId": 1,
                "fileName": "work.d64",
                "dataBase64": BASE64_STD.encode(&d64_blank),
            }),
        ));
        assert!(drag_resp.ok, "C64 drag .d64 failed: {:?}", drag_resp.error);
        assert_eq!(
            wasmulator_native_engine::fdd_is_write_protected(
                session.machine.as_ref().unwrap().as_ref(),
                0
            ),
            Some(false),
            "C64 inline .d64 on writable slot 1 must open writable"
        );

        let (eject_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::EjectMedia,
            serde_json::json!({ "slotId": 1 }),
        ));
        assert!(eject_resp.ok);

        // Mount & clear optional BYO C64 Kernal ROM
        let fake_kernal = vec![0xEAu8; 8 * 1024];
        let (fw_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotId": "c64-kernal",
                "dataBase64": BASE64_STD.encode(&fake_kernal),
            }),
        ));
        assert!(fw_resp.ok, "C64 mount_firmware failed: {:?}", fw_resp.error);

        let (clear_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotId": "c64-kernal",
                "clear": true,
            }),
        ));
        assert!(
            clear_resp.ok,
            "C64 clear_firmware failed: {:?}",
            clear_resp.error
        );
    }

    #[cfg(feature = "sys-amiga")]
    #[test]
    fn session_runs_amiga_with_set_config_corrupt_wcov_recovery_writable_adf_and_firmware_clear() {
        let root = std::env::temp_dir().join(format!(
            "wasmulator_session_amiga_cow_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let roms_dir = root.join("roms");
        let saves_dir = root.join("saves");
        std::fs::create_dir_all(&roms_dir).unwrap();
        std::fs::create_dir_all(&saves_dir).unwrap();

        // Seed minimal Amiga `.hdf` (256 sectors = 128 KiB) + deliberately corrupt `.wcov` overlay.
        let mut hdf = vec![0u8; 256 * 512];
        hdf[0..4].copy_from_slice(b"RDSK");
        std::fs::write(roms_dir.join("wb.hdf"), &hdf).unwrap();
        std::fs::write(
            saves_dir.join("amiga_corrupt.wcov"),
            b"WCOV\xFF\xFFcorrupt-amiga-overlay",
        )
        .unwrap();

        let media_manager =
            ServerMediaManager::from_paths(Some(&roms_dir), Some(&saves_dir), None).unwrap();
        let mut session = ServerSession::new(ServerSessionConfig {
            prefer_cranelift: false,
            media_manager,
            ..Default::default()
        });

        // 1. Load Amiga with jailed `.hdf` + corrupt `.wcov`: must recover cleanly without failing!
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "amiga",
                "path": "wb.hdf",
                "savePath": "amiga_corrupt.wcov",
                "amigaModel": "a500",
                "amigaRegion": "pal",
            }),
        ));
        assert!(
            load_resp.ok,
            "Amiga load_system must recover gracefully from corrupt .wcov: {:?}",
            load_resp.error
        );
        let cow_stats = wasmulator_native_engine::amiga_cow_stats_json(
            session.machine.as_ref().unwrap().as_ref(),
        )
        .unwrap();
        assert!(cow_stats.contains("\"mounted\":true"));
        assert!(cow_stats.contains("\"dirty_blocks\":0"));

        // 2. Apply all 10 locked Amiga set_config keys (switching a500 -> a1200 + NTSC + Bob + CD32).
        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "amigaModel": "a1200",
                "amigaRegion": "ntsc",
                "amigaChipRamKb": 2048,
                "amigaSlowRamKb": 0,
                "amigaFastRamMb": 4,
                "amigaDeinterlace": "bob",
                "amigaAudioFilter": "off",
                "amigaStereoSep": 90,
                "amigaFloppyTurbo": true,
                "amigaCd32Pad": true,
            }),
        ));
        assert!(cfg_resp.ok, "Amiga set_config failed: {:?}", cfg_resp.error);
        let amiga_cfg = &cfg_resp.result.unwrap()["amigaConfig"];
        assert_eq!(amiga_cfg["model"], "a1200");
        assert_eq!(amiga_cfg["region"], "ntsc");
        assert_eq!(amiga_cfg["chipRamKb"], 2048);
        assert_eq!(amiga_cfg["slowRamKb"], 0);
        assert_eq!(amiga_cfg["fastRamMb"], 4);
        assert_eq!(amiga_cfg["deinterlace"], "bob");
        assert_eq!(amiga_cfg["audioFilter"], "off");
        assert_eq!(amiga_cfg["stereoSeparation"], 90);
        assert_eq!(amiga_cfg["floppyTurbo"], true);
        assert_eq!(amiga_cfg["cd32Pad"], true);
        assert_eq!(amiga_cfg["clearRewind"], true);

        // 3. Inline writable `.adf` on DF0 (slot 0) must open writable (`write_protected == false`).
        let adf_blank = vec![0u8; 901_120];
        let (drag_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "mode": "inline",
                "slotId": 0,
                "fileName": "work.adf",
                "dataBase64": BASE64_STD.encode(&adf_blank),
            }),
        ));
        assert!(
            drag_resp.ok,
            "Amiga drag .adf failed: {:?}",
            drag_resp.error
        );
        assert_eq!(
            wasmulator_native_engine::fdd_is_write_protected(
                session.machine.as_ref().unwrap().as_ref(),
                0
            ),
            Some(false),
            "Amiga inline .adf on writable DF0 must open writable"
        );

        let (eject_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::EjectMedia,
            serde_json::json!({ "slotId": 0 }),
        ));
        assert!(eject_resp.ok);

        // 4. Mount & clear optional BYO Kickstart ROM (`amiga-kickstart`).
        let mut fake_ks = vec![0u8; 512 * 1024];
        fake_ks[0..4].copy_from_slice(&0x0000_8000u32.to_be_bytes());
        fake_ks[4..8].copy_from_slice(&0x00F8_0010u32.to_be_bytes());
        fake_ks[0x10..0x12].copy_from_slice(&0x4E71u16.to_be_bytes());
        fake_ks[0x12..0x14].copy_from_slice(&0x60FEu16.to_be_bytes());
        let (fw_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotId": "amiga-kickstart",
                "dataBase64": BASE64_STD.encode(&fake_ks),
            }),
        ));
        assert!(
            fw_resp.ok,
            "Amiga mount_firmware failed: {:?}",
            fw_resp.error
        );

        let (clear_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotId": "amiga-kickstart",
                "clear": true,
            }),
        ));
        assert!(
            clear_resp.ok,
            "Amiga clear_firmware failed: {:?}",
            clear_resp.error
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "sys-coleco")]
    #[test]
    fn session_runs_coleco_with_set_config_overscan_sgm_and_firmware_clear() {
        let mut session = ServerSession::new(ServerSessionConfig::default());

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "coleco",
                "syntheticSmoke": true,
                "colecoRegion": "ntsc",
                "colecoSgm": false,
                "colecoSpriteLimit": true,
                "colecoOverscanBorder": false,
                "colecoBiosMode": "hle",
                "colecoController": "standard",
            }),
        ));
        assert!(load_resp.ok, "Coleco load failed: {:?}", load_resp.error);

        for seq in 1..=3u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_688,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            assert!(msgs
                .iter()
                .any(|m| matches!(m, ServerMessage::VideoPacket(_))));
        }

        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "colecoRegion": "pal",
                "colecoSgm": true,
                "colecoSpriteLimit": false,
                "colecoOverscanBorder": true,
                "colecoBiosMode": "auto",
                "colecoController": "super-action",
            }),
        ));
        assert!(
            cfg_resp.ok,
            "Coleco set_config failed: {:?}",
            cfg_resp.error
        );
        let c = &cfg_resp.result.unwrap()["colecoConfig"];
        assert_eq!(c["region"], "pal");
        assert_eq!(c["sgm"], true);
        assert_eq!(c["spriteLimit"], false);
        assert_eq!(c["overscanBorder"], true);
        assert_eq!(c["biosMode"], "auto");
        assert_eq!(c["controller"], "super-action");
        assert_eq!(c["dimensionsChanged"], true);
        assert_eq!(c["clearRewind"], true);

        let fake_bios = vec![0x00u8; 8 * 1024];
        let (fw_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotId": "coleco-bios",
                "dataBase64": BASE64_STD.encode(&fake_bios),
            }),
        ));
        assert!(
            fw_resp.ok,
            "Coleco mount_firmware failed: {:?}",
            fw_resp.error
        );

        let (clear_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotId": "coleco-bios",
                "clear": true,
            }),
        ));
        assert!(
            clear_resp.ok,
            "Coleco clear_firmware failed: {:?}",
            clear_resp.error
        );
    }

    #[cfg(feature = "sys-atari")]
    #[test]
    fn session_runs_atari_2600_7800_with_set_config_and_firmware_clear() {
        let mut session = ServerSession::new(ServerSessionConfig::default());

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "atari",
                "syntheticSmoke": true,
                "atariModel": "atari2600",
                "atariRegion": "ntsc",
                "atariPhosphorBlend": false,
                "atariArtifactColors": false,
                "atariController": "joystick",
                "atariPokey": "off",
                "atariHsc": false,
            }),
        ));
        assert!(load_resp.ok, "Atari load failed: {:?}", load_resp.error);

        for seq in 1..=3u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_683,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            assert!(msgs
                .iter()
                .any(|m| matches!(m, ServerMessage::VideoPacket(_))));
        }

        let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "atariModel": "atari7800",
                "atariRegion": "pal",
                "atariPhosphorBlend": true,
                "atariArtifactColors": true,
                "atariController": "proline",
                "atariPokey": "0450",
                "atariHsc": true,
            }),
        ));
        assert!(cfg_resp.ok, "Atari set_config failed: {:?}", cfg_resp.error);
        let a = &cfg_resp.result.unwrap()["atariConfig"];
        assert_eq!(a["model"], "atari7800");
        assert_eq!(a["activeModel"], "atari7800");
        assert_eq!(a["region"], "pal");
        assert_eq!(a["phosphorBlend"], true);
        assert_eq!(a["artifactColors"], true);
        assert_eq!(a["controller"], "proline");
        assert_eq!(a["pokey"], "0450");
        assert_eq!(a["hscEnabled"], true);
        assert_eq!(a["dimensionsChanged"], true);
        assert_eq!(a["clearRewind"], true);

        let fake_bios = vec![0xEAu8; 4 * 1024];
        let (fw_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotId": "a7800-bios",
                "dataBase64": BASE64_STD.encode(&fake_bios),
            }),
        ));
        assert!(
            fw_resp.ok,
            "Atari mount_firmware failed: {:?}",
            fw_resp.error
        );

        let (clear_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotId": "a7800-bios",
                "clear": true,
            }),
        ));
        assert!(
            clear_resp.ok,
            "Atari clear_firmware failed: {:?}",
            clear_resp.error
        );
    }

    #[cfg(feature = "sys-lynx")]
    #[test]
    fn session_runs_lynx_with_live_tate_rotation_no_rewind_wipe_and_firmware_clear() {
        let mut session = ServerSession::new(ServerSessionConfig::default());

        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "lynx",
                "syntheticSmoke": true,
                "lynxModel": "lynx2",
                "lynxOrientation": "normal",
                "lynxAutoRotateControls": true,
                "lynxLcdColorCorrection": true,
                "lynxLcdGrid": false,
                "lynxBiosMode": "hle",
            }),
        ));
        assert!(load_resp.ok, "Lynx load failed: {:?}", load_resp.error);

        for seq in 1..=4u32 {
            let msgs = session
                .step_input_packet(InputPacket {
                    input_seq: seq,
                    client_ts_us: u64::from(seq) * 16_667,
                    frame: InputFrame::neutral(),
                })
                .unwrap();
            assert!(msgs
                .iter()
                .any(|m| matches!(m, ServerMessage::VideoPacket(_))));
        }

        // Live TATE rotation (left-90) updates dimensions without clearing rewind!
        let (tate_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::SetConfig,
            serde_json::json!({
                "lynxOrientation": "left-90",
                "lynxAutoRotateControls": true,
                "lynxLcdColorCorrection": false,
                "lynxLcdGrid": true,
            }),
        ));
        assert!(
            tate_resp.ok,
            "Lynx TATE set_config failed: {:?}",
            tate_resp.error
        );
        let l = &tate_resp.result.unwrap()["lynxConfig"];
        assert_eq!(l["orientation"], "left-90");
        assert_eq!(l["effectiveOrientation"], "left-90");
        assert_eq!(l["isVertical"], true);
        assert_eq!(l["lcdColorCorrection"], false);
        assert_eq!(l["lcdGrid"], true);
        assert_eq!(l["dimensionsChanged"], true);
        assert_eq!(l["clearRewind"], false);

        // Next frame after TATE rotation must emit a keyframe at 102x160!
        let msgs = session
            .step_input_packet(InputPacket {
                input_seq: 5,
                client_ts_us: 5 * 16_667,
                frame: InputFrame::neutral(),
            })
            .unwrap();
        let vp = msgs
            .iter()
            .find_map(|m| match m {
                ServerMessage::VideoPacket(v) => Some(v),
                _ => None,
            })
            .expect("expected VideoPacket");
        assert_eq!((vp.header.width, vp.header.height), (102, 160));
        assert!(vp.is_keyframe);

        // Mount & clear optional BYO Lynx Boot ROM (`lynx-boot`, 512 B)
        let fake_boot = vec![0xEAu8; 512];
        let (fw_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotId": "lynx-boot",
                "dataBase64": BASE64_STD.encode(&fake_boot),
            }),
        ));
        assert!(
            fw_resp.ok,
            "Lynx mount_firmware failed: {:?}",
            fw_resp.error
        );

        let (clear_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::MountFirmware,
            serde_json::json!({
                "slotId": "lynx-boot",
                "clear": true,
            }),
        ));
        assert!(
            clear_resp.ok,
            "Lynx clear_firmware failed: {:?}",
            clear_resp.error
        );
    }

    #[cfg(all(feature = "sys-c64", feature = "sys-amiga"))]
    #[test]
    fn load_system_returns_mounted_slot_id_for_c64_and_amiga_library_media() {
        use crate::security::generate_token_128;

        let dir = std::env::temp_dir().join(format!(
            "wasmulator_session_mounted_slot_{}_{}",
            std::process::id(),
            generate_token_128().unwrap()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // Minimal valid C64 .d64 (35 tracks = 174,848 bytes), .prg ($0801 + RTS), EasyFlash .crt (hwType=32)
        std::fs::write(dir.join("work.d64"), vec![0u8; 174_848]).unwrap();
        std::fs::write(dir.join("prog.prg"), [0x01u8, 0x08, 0x60]).unwrap();
        // EasyFlash .crt WITHOUT "easyflash" in filename -> header hwType=32 routes to slot 4!
        let mut ef_crt = vec![0u8; 64 + 16 + 8192];
        ef_crt[0..16].copy_from_slice(b"C64 CARTRIDGE   ");
        ef_crt[16..20].copy_from_slice(&64u32.to_be_bytes());
        ef_crt[20..22].copy_from_slice(&0x0100u16.to_be_bytes());
        ef_crt[22..24].copy_from_slice(&32u16.to_be_bytes()); // EasyFlash
        ef_crt[24] = 1; // EXROM
        ef_crt[25] = 0; // GAME
        ef_crt[64..68].copy_from_slice(b"CHIP");
        ef_crt[68..72].copy_from_slice(&(16u32 + 8192).to_be_bytes());
        ef_crt[76..78].copy_from_slice(&0x8000u16.to_be_bytes());
        ef_crt[78..80].copy_from_slice(&8192u16.to_be_bytes());
        std::fs::write(dir.join("cart_ef.crt"), &ef_crt).unwrap();

        // Minimal valid Amiga .adf (901,120 bytes) and .hdf (64 KiB RDSK)
        std::fs::write(dir.join("boot.adf"), vec![0u8; 901_120]).unwrap();
        let mut hdf = vec![0u8; 64 * 1024];
        hdf[0..4].copy_from_slice(b"RDSK");
        std::fs::write(dir.join("wb.hdf"), &hdf).unwrap();

        let media_manager = ServerMediaManager::from_paths(Some(&dir), None, None).unwrap();
        let mut session = ServerSession::new(ServerSessionConfig {
            media_manager,
            ..Default::default()
        });

        // Bare system load with no media omits mountedSlotId
        let (bare, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "c64" }),
        ));
        assert!(bare.ok);
        assert!(bare.result.unwrap().get("mountedSlotId").is_none());

        for (req_id, sys, path, expected_slot) in [
            (2, "c64", "work.d64", 1u64),
            (3, "c64", "prog.prg", 3u64),
            (4, "c64", "cart_ef.crt", 4u64),
            (5, "amiga", "boot.adf", 0u64),
            (6, "amiga", "wb.hdf", 4u64),
        ] {
            let (resp, _) = session.handle_control_req(&ControlReqPayload::new(
                req_id,
                ControlOp::LoadSystem,
                serde_json::json!({ "system": sys, "path": path }),
            ));
            assert!(resp.ok, "load_system {sys} {path} failed: {:?}", resp.error);
            let res = resp.result.unwrap();
            assert_eq!(
                res.get("mountedSlotId").and_then(|v| v.as_u64()),
                Some(expected_slot),
                "unexpected mountedSlotId for {sys}/{path}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(feature = "sys-amiga", feature = "sys-dos", feature = "sys-fmtowns"))]
    #[test]
    fn eject_media_clears_hdd_cow_save_paths_preventing_cross_hdd_overwrite() {
        use crate::security::generate_token_128;

        let dir = std::env::temp_dir().join(format!(
            "wasmulator_session_eject_cow_{}_{}",
            std::process::id(),
            generate_token_128().unwrap()
        ));
        let roms = dir.join("roms");
        let saves = dir.join("saves");
        std::fs::create_dir_all(&roms).unwrap();
        std::fs::create_dir_all(&saves).unwrap();

        let mut hdf1 = vec![0u8; 64 * 1024];
        hdf1[0..4].copy_from_slice(b"RDSK");
        std::fs::write(roms.join("wb1.hdf"), &hdf1).unwrap();
        let dos_hdd = vec![0u8; 64 * 1024];
        std::fs::write(roms.join("dos_c.vhd"), &dos_hdd).unwrap();
        let ft_hdd = vec![0u8; 64 * 1024];
        std::fs::write(roms.join("towns.hd0"), &ft_hdd).unwrap();

        let media_manager =
            ServerMediaManager::from_paths(Some(&roms), Some(&saves), None).unwrap();
        let mut session = ServerSession::new(ServerSessionConfig {
            media_manager,
            ..Default::default()
        });

        // 1. Amiga HDF0 (slot 4) eject clears `amiga_cow_save_path`
        let (load_amiga, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "amiga",
                "path": "wb1.hdf",
                "savePath": "wb1.wcov",
            }),
        ));
        assert!(load_amiga.ok, "Amiga load failed: {:?}", load_amiga.error);
        assert!(session.amiga_cow_save_path.is_some());

        // Eject slot 4 -> must clear amiga_cow_save_path
        let (eject_amiga, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::EjectMedia,
            serde_json::json!({ "slotId": 4 }),
        ));
        assert!(eject_amiga.ok);
        assert!(
            session.amiga_cow_save_path.is_none(),
            "eject_media(4) on Amiga must clear amiga_cow_save_path"
        );

        // Pre-seed sentinel content in wb1.wcov, drag-mount a second HDF, flush -> wb1.wcov untouched!
        let wb1_wcov = saves.join("wb1.wcov");
        std::fs::write(&wb1_wcov, b"WB1_SENTINEL").unwrap();
        let mut hdf2 = vec![0u8; 64 * 1024];
        hdf2[0..4].copy_from_slice(b"RDSK");
        let (drag_amiga, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::MountDragMedia,
            serde_json::json!({
                "mode": "inline",
                "slotId": 4,
                "dataBase64": BASE64_STD.encode(&hdf2),
            }),
        ));
        assert!(drag_amiga.ok, "Amiga drag failed: {:?}", drag_amiga.error);
        session.flush_persistent();
        assert_eq!(std::fs::read(&wb1_wcov).unwrap(), b"WB1_SENTINEL");

        // 2. DOS HDD_C (slot 2) eject clears `dos_cow_save_path`
        let (load_dos, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "dos",
                "path": "dos_c.vhd",
                "savePath": "dos_c.wcov",
            }),
        ));
        assert!(load_dos.ok, "DOS load failed: {:?}", load_dos.error);
        assert!(session.dos_cow_save_path.is_some());
        let (eject_dos, _) = session.handle_control_req(&ControlReqPayload::new(
            5,
            ControlOp::EjectMedia,
            serde_json::json!({ "slotId": 2 }),
        ));
        assert!(eject_dos.ok);
        assert!(
            session.dos_cow_save_path.is_none(),
            "eject_media(2) on DOS must clear dos_cow_save_path"
        );

        // 3. FM Towns HDD0 (slot 3) eject clears `fmtowns_cow_save_path`
        let (load_ft, _) = session.handle_control_req(&ControlReqPayload::new(
            6,
            ControlOp::LoadSystem,
            serde_json::json!({
                "system": "fmtowns",
                "path": "towns.hd0",
                "savePath": "towns.wcov",
            }),
        ));
        assert!(load_ft.ok, "FM Towns load failed: {:?}", load_ft.error);
        assert!(session.fmtowns_cow_save_path.is_some());
        let (eject_ft, _) = session.handle_control_req(&ControlReqPayload::new(
            7,
            ControlOp::EjectMedia,
            serde_json::json!({ "slotId": 3 }),
        ));
        assert!(eject_ft.ok);
        assert!(
            session.fmtowns_cow_save_path.is_none(),
            "eject_media(3) on FM Towns must clear fmtowns_cow_save_path"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "sys-c64")]
    #[test]
    fn debug_rpc_write_memory_writes_reads_and_validates_bounds_and_errors() {
        let mut session = ServerSession::new(ServerSessionConfig::default());
        let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "c64" }),
        ));
        assert!(load_resp.ok);

        // 1. Write via bytesBase64 into C64 RAM (region 0, offset 0x0400) and read back
        let payload = [0xDEu8, 0xAD, 0xBE, 0xEF];
        let (w_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            2,
            ControlOp::DebugRpc,
            serde_json::json!({
                "method": "write_memory",
                "regionId": 0,
                "offset": 0x0400,
                "bytesBase64": BASE64_STD.encode(payload),
            }),
        ));
        assert!(w_resp.ok, "write_memory failed: {:?}", w_resp.error);
        let wr = w_resp.result.unwrap();
        assert_eq!(wr["regionId"], 0);
        assert_eq!(wr["offset"], 0x0400);
        assert_eq!(wr["written"], 4);
        assert_eq!(wr["length"], 4);

        let (r_resp, _) = session.handle_control_req(&ControlReqPayload::new(
            3,
            ControlOp::DebugRpc,
            serde_json::json!({
                "method": "read_memory",
                "regionId": 0,
                "offset": 0x0400,
                "length": 4,
            }),
        ));
        assert!(r_resp.ok);
        let read_bytes = BASE64_STD
            .decode(r_resp.result.unwrap()["bytesBase64"].as_str().unwrap())
            .unwrap();
        assert_eq!(read_bytes, payload);

        // 2. Write via `bytes` array fallback
        let (w_arr, _) = session.handle_control_req(&ControlReqPayload::new(
            4,
            ControlOp::DebugRpc,
            serde_json::json!({
                "method": "write_memory",
                "regionId": 0,
                "offset": 0x0410,
                "bytes": [0x12, 0x34, 0x56],
            }),
        ));
        assert!(w_arr.ok, "write_memory array failed: {:?}", w_arr.error);
        assert_eq!(w_arr.result.unwrap()["written"], 3);

        // 3. Error cases: read-only region (CHARGEN = 7), unknown region (99), OOB offset,
        //    missing payload, invalid base64, and oversized (>64 KiB) payload
        for (req_id, params) in [
            (
                5,
                serde_json::json!({
                    "method": "write_memory",
                    "regionId": 7,
                    "offset": 0,
                    "bytesBase64": BASE64_STD.encode([0xAA]),
                }),
            ),
            (
                6,
                serde_json::json!({
                    "method": "write_memory",
                    "regionId": 99,
                    "offset": 0,
                    "bytesBase64": BASE64_STD.encode([0xAA]),
                }),
            ),
            (
                7,
                serde_json::json!({
                    "method": "write_memory",
                    "regionId": 0,
                    "offset": 0x2_0000,
                    "bytesBase64": BASE64_STD.encode([0xAA]),
                }),
            ),
            (
                8,
                serde_json::json!({
                    "method": "write_memory",
                    "regionId": 0,
                    "offset": 0,
                }),
            ),
            (
                9,
                serde_json::json!({
                    "method": "write_memory",
                    "regionId": 0,
                    "offset": 0,
                    "bytesBase64": "!!!not-base64!!!",
                }),
            ),
            (
                10,
                serde_json::json!({
                    "method": "write_memory",
                    "regionId": 0,
                    "offset": 0,
                    "bytesBase64": BASE64_STD.encode(vec![0u8; 64 * 1024 + 1]),
                }),
            ),
        ] {
            let (err_resp, _) = session.handle_control_req(&ControlReqPayload::new(
                req_id,
                ControlOp::DebugRpc,
                params,
            ));
            assert!(
                !err_resp.ok,
                "expected error for write_memory test case #{req_id}, got {:?}",
                err_resp.result
            );
        }
    }

    /// Clean-room Atari 7800 `.a78` ROM (`128 B` header + `16 KiB` 6502C ROM at `$C000..=$FFFF`)
    /// that unlocks 7800 mode, writes `[0x48, 0x53, 0x43, 0x21]` to HSC NVRAM `$1000..=$1003`,
    /// and bit-bangs an I2C 24LC256 SaveKey write of `[0x5A, 0xA5]` at EEPROM address `0x0010`.
    #[cfg(feature = "sys-atari")]
    fn build_clean_room_a78_hsc_and_savekey_rom() -> Vec<u8> {
        let mut rom = vec![0xEAu8; 16 * 1024];
        let mut code: Vec<u8> = Vec::new();
        let emit_i2c_byte = |out: &mut Vec<u8>, byte: u8| {
            for bit_idx in (0..8).rev() {
                let sda = if ((byte >> bit_idx) & 1) != 0 {
                    0x04u8
                } else {
                    0x00u8
                };
                // Drive SDA with SCL=0, pulse SCL=1, drop SCL=0.
                out.extend_from_slice(&[0xA9, sda, 0x8D, 0x80, 0x02]);
                out.extend_from_slice(&[0xA9, sda | 0x08, 0x8D, 0x80, 0x02]);
                out.extend_from_slice(&[0xA9, sda, 0x8D, 0x80, 0x02]);
            }
            // 9th ACK clock (release SDA high: 0x04 -> 0x0C -> 0x04).
            out.extend_from_slice(&[0xA9, 0x04, 0x8D, 0x80, 0x02]);
            out.extend_from_slice(&[0xA9, 0x0C, 0x8D, 0x80, 0x02]);
            out.extend_from_slice(&[0xA9, 0x04, 0x8D, 0x80, 0x02]);
        };

        // SEI; CLD; LDX #$FF; TXS
        code.extend_from_slice(&[0x78, 0xD8, 0xA2, 0xFF, 0x9A]);
        // Unlock Atari 7800 MARIA/HSC bus (`INPTCTRL` $0001 = $07)
        code.extend_from_slice(&[0xA9, 0x07, 0x8D, 0x01, 0x00]);
        // Write HSC NVRAM $1000..=$1003 = "HSC!"
        for (i, b) in [0x48u8, 0x53, 0x43, 0x21].into_iter().enumerate() {
            code.extend_from_slice(&[0xA9, b, 0x8D, i as u8, 0x10]);
        }
        // Configure RIOT Port A bits 2 & 3 (SaveKey SDA/SCL) as outputs (`SWACNT` $0281 = $0C)
        code.extend_from_slice(&[0xA9, 0x0C, 0x8D, 0x81, 0x02]);
        // Idle (SDA=1, SCL=1) -> START (SDA=0, SCL=1) -> SCL=0
        code.extend_from_slice(&[0xA9, 0x0C, 0x8D, 0x80, 0x02]);
        code.extend_from_slice(&[0xA9, 0x08, 0x8D, 0x80, 0x02]);
        code.extend_from_slice(&[0xA9, 0x00, 0x8D, 0x80, 0x02]);
        // 24LC256 write: dev=0xA0, addr_hi=0x00, addr_lo=0x10, data=[0x5A, 0xA5]
        for byte in [0xA0u8, 0x00, 0x10, 0x5A, 0xA5] {
            emit_i2c_byte(&mut code, byte);
        }
        // STOP: SDA=0,SCL=0 -> SDA=0,SCL=1 -> SDA=1,SCL=1
        code.extend_from_slice(&[0xA9, 0x00, 0x8D, 0x80, 0x02]);
        code.extend_from_slice(&[0xA9, 0x08, 0x8D, 0x80, 0x02]);
        code.extend_from_slice(&[0xA9, 0x0C, 0x8D, 0x80, 0x02]);
        // Halt loop: JMP self
        let loop_addr = 0xC000u16 + code.len() as u16;
        code.push(0x4C);
        code.extend_from_slice(&loop_addr.to_le_bytes());

        rom[..code.len()].copy_from_slice(&code);
        // 6502 vectors at $FFFA..=$FFFF -> all $C000
        let vec_off = 16 * 1024 - 6;
        rom[vec_off..vec_off + 2].copy_from_slice(&0xC000u16.to_le_bytes());
        rom[vec_off + 2..vec_off + 4].copy_from_slice(&0xC000u16.to_le_bytes());
        rom[vec_off + 4..vec_off + 6].copy_from_slice(&0xC000u16.to_le_bytes());

        let mut a78 = vec![0u8; 128 + rom.len()];
        a78[0] = 3; // version
        a78[1..10].copy_from_slice(b"ATARI7800");
        a78[17..33].copy_from_slice(b"WASMULATOR QA78 ");
        a78[49..53].copy_from_slice(&(rom.len() as u32).to_be_bytes());
        a78[57] = 0; // NTSC
        a78[58] = 0x01; // HSC enabled bit
        a78[128..].copy_from_slice(&rom);
        a78
    }

    /// Clean-room Atari Lynx `.lnx` ROM with header rotation (`rotation_byte`: 0=normal, 1=left-90,
    /// 2=right-90) and `93C66` (512 B, 16-bit) EEPROM that writes `0xC0DE` to word address `0xFA`
    /// (byte offset `500..502`, proving growth beyond 128 B without truncation).
    #[cfg(feature = "sys-lynx")]
    fn build_clean_room_lynx_93c66_lnx(rotation_byte: u8) -> Vec<u8> {
        let mut code: Vec<u8> = Vec::new();
        let emit_raise_cs = |out: &mut Vec<u8>| {
            // SYSCTL1 ($FD87): strobe high then low resets cartridge counter to 0 (CS=0),
            // then 128 reads of RCART0 ($FCB2) sets bit 7 (CS=1).
            out.extend_from_slice(&[0xA9, 0x03, 0x8D, 0x87, 0xFD]);
            out.extend_from_slice(&[0xA9, 0x02, 0x8D, 0x87, 0xFD]);
            out.extend_from_slice(&[0xA2, 0x80]); // LDX #128
            out.extend_from_slice(&[0xAD, 0xB2, 0xFC]); // LDA $FCB2
            out.push(0xCA); // DEX
            out.extend_from_slice(&[0xD0, 0xFA]); // BNE -6
        };
        let emit_bit = |out: &mut Vec<u8>, di: bool| {
            out.extend_from_slice(&[0xA9, 0x1A, 0x8D, 0x8A, 0xFD]); // IODIR: AUDIN output
            out.extend_from_slice(&[0xA9, if di { 0x18 } else { 0x08 }, 0x8D, 0x8B, 0xFD]);
            // 4 reads of RCART0 pulse A1 (EEPROM CLK) high then low.
            for _ in 0..4 {
                out.extend_from_slice(&[0xAD, 0xB2, 0xFC]);
            }
        };

        // SEI
        code.push(0x78);
        // 1. 93C66 16-bit EWEN: start=1, op=00, 8-bit addr=11000000 (11 bits)
        emit_raise_cs(&mut code);
        for bit in [
            true, false, false, true, true, false, false, false, false, false, false,
        ] {
            emit_bit(&mut code, bit);
        }
        // 2. 93C66 16-bit WRITE word 0xC0DE to word address 0xFA (byte offset 500..502)
        emit_raise_cs(&mut code);
        let cmd_and_addr: u16 = (0b101 << 8) | 0x00FA;
        for shift in (0..11).rev() {
            emit_bit(&mut code, ((cmd_and_addr >> shift) & 1) != 0);
        }
        let word: u16 = 0xC0DE;
        for shift in (0..16).rev() {
            emit_bit(&mut code, ((word >> shift) & 1) != 0);
        }
        // Drop CS (strobe high/low) to commit write
        code.extend_from_slice(&[0xA9, 0x03, 0x8D, 0x87, 0xFD]);
        code.extend_from_slice(&[0xA9, 0x02, 0x8D, 0x87, 0xFD]);
        // Idle spin loop
        let loop_pc = 0x0400u16 + code.len() as u16;
        code.push(0x4C);
        code.extend_from_slice(&loop_pc.to_le_bytes());

        let page0: usize = 256;
        let mut bank0 = vec![0xFFu8; page0 * 256];
        bank0[0..4].copy_from_slice(b"WMLX");
        bank0[4..6].copy_from_slice(&0x0400u16.to_le_bytes());
        bank0[6..8].copy_from_slice(&0x0400u16.to_le_bytes());
        bank0[8..10].copy_from_slice(&(code.len() as u16).to_le_bytes());
        bank0[10..10 + code.len()].copy_from_slice(&code);

        let mut header = [0u8; 64];
        header[0..4].copy_from_slice(b"LYNX");
        header[4..6].copy_from_slice(&(page0 as u16).to_le_bytes());
        header[8..10].copy_from_slice(&1u16.to_le_bytes());
        header[10..26].copy_from_slice(b"WASMULATOR QA93 ");
        header[58] = rotation_byte; // 2 = Right-90
        header[60] = 3; // E93C66 (512 B, 16-bit)

        let mut out = Vec::with_capacity(64 + bank0.len());
        out.extend_from_slice(&header);
        out.extend_from_slice(&bank0);
        out
    }

    #[cfg(all(feature = "sys-atari", feature = "sys-lynx"))]
    #[test]
    fn p21hw_08_04_09_03_atari_dual_hsc_savekey_lynx_right90_and_save_before_cart_persist() {
        use crate::security::generate_token_128;

        let base = std::env::temp_dir().join(format!(
            "wasmulator_p21hw_session_{}_{}",
            std::process::id(),
            generate_token_128().unwrap()
        ));
        let roms_dir = base.join("roms");
        let saves_dir = base.join("saves");
        std::fs::create_dir_all(&roms_dir).unwrap();
        std::fs::create_dir_all(&saves_dir).unwrap();

        let a78_bytes = build_clean_room_a78_hsc_and_savekey_rom();
        std::fs::write(roms_dir.join("prosystem.a78"), &a78_bytes).unwrap();
        let lnx_right90 = build_clean_room_lynx_93c66_lnx(2);
        std::fs::write(roms_dir.join("tate_right.lnx"), &lnx_right90).unwrap();

        // Pre-seed a shorter 128 B Lynx `.eep` file so P21HW-03 growth to 512 B is proven.
        let lynx_eep_path = saves_dir.join("lynx_93c66.eep");
        let mut short_eep = vec![0xFFu8; 128];
        short_eep[0..2].copy_from_slice(&[0x12, 0x34]);
        std::fs::write(&lynx_eep_path, &short_eep).unwrap();

        // 1. Atari 7800 (model: "auto") + simultaneous HSC NVRAM (Slot 1) + SaveKey EEPROM (Slot 2)
        //    via `hscSavePath`, `savePath`, and deduplicated `auxSavePaths`.
        {
            let media_mgr =
                ServerMediaManager::from_paths(Some(&roms_dir), Some(&saves_dir), None).unwrap();
            let mut session = ServerSession::new(ServerSessionConfig {
                media_manager: media_mgr,
                ..ServerSessionConfig::default()
            });

            let (load_resp, _) = session.handle_control_req(&ControlReqPayload::new(
                1,
                ControlOp::LoadSystem,
                serde_json::json!({
                    "system": "atari",
                    "path": "prosystem.a78",
                    "atariModel": "auto",
                    "atariHsc": true,
                    "savePath": "prosystem.eep",
                    "hscSavePath": "atari-hsc.nv",
                    "auxSavePaths": ["atari-hsc.nv", "prosystem.eep"],
                }),
            ));
            assert!(load_resp.ok, "Atari dual-save load failed: {:?}", load_resp.error);
            let lr = load_resp.result.unwrap();
            assert_eq!(
                lr["atariActiveModel"], "atari7800",
                "P21HW-04: load_system must report atariActiveModel=atari7800 for .a78 in auto mode"
            );
            assert_eq!(lr["mountedSaveSlots"], serde_json::json!([2, 1]));

            let (ping_resp, _) = session.handle_control_req(&ControlReqPayload::new(
                2,
                ControlOp::Ping,
                serde_json::json!({}),
            ));
            assert_eq!(ping_resp.result.unwrap()["atariActiveModel"], "atari7800");

            // Step frames so the clean-room 6502C ROM writes BOTH HSC NVRAM and SaveKey I2C EEPROM.
            for seq in 1..=3u32 {
                session
                    .step_input_packet(InputPacket {
                        input_seq: seq,
                        client_ts_us: u64::from(seq) * 16_683,
                        frame: InputFrame::neutral(),
                    })
                    .unwrap();
            }

            // Dropping ServerSession must flush both Slot 1 and Slot 2 cleanly via Drop!
        }

        let hsc_disk = std::fs::read(saves_dir.join("atari-hsc.nv")).unwrap();
        assert_eq!(hsc_disk.len(), 4096, "HSC NVRAM must persist exact 4 KiB");
        assert_eq!(&hsc_disk[0..4], b"HSC!", "HSC NVRAM bytes must flush to disk");

        let savekey_disk = std::fs::read(saves_dir.join("prosystem.eep")).unwrap();
        assert_eq!(
            savekey_disk.len(),
            32 * 1024,
            "SaveKey EEPROM must persist exact 32 KiB"
        );
        assert_eq!(
            &savekey_disk[0x0010..0x0012],
            &[0x5A, 0xA5],
            "SaveKey I2C EEPROM bytes must flush to disk simultaneously with HSC NVRAM"
        );

        // Reload in a fresh session via `auxSavePaths` only and verify both slots load back intact.
        {
            let media_mgr =
                ServerMediaManager::from_paths(Some(&roms_dir), Some(&saves_dir), None).unwrap();
            let mut session = ServerSession::new(ServerSessionConfig {
                media_manager: media_mgr,
                ..ServerSessionConfig::default()
            });
            let (reload_resp, _) = session.handle_control_req(&ControlReqPayload::new(
                10,
                ControlOp::LoadSystem,
                serde_json::json!({
                    "system": "atari",
                    "syntheticSmoke": true,
                    "atariModel": "atari7800",
                    "atariHsc": true,
                    "auxSavePaths": ["atari-hsc.nv", "prosystem.eep"],
                }),
            ));
            assert!(reload_resp.ok, "Atari auxSavePaths reload failed: {:?}", reload_resp.error);
            let machine = session.machine.as_deref().unwrap();
            let hsc_loaded = wasmulator_native_engine::export_atari_media_bytes(machine, 1).unwrap();
            let sk_loaded = wasmulator_native_engine::export_atari_media_bytes(machine, 2).unwrap();
            assert_eq!(&hsc_loaded[0..4], b"HSC!");
            assert_eq!(&sk_loaded[0x0010..0x0012], &[0x5A, 0xA5]);

            // Conflicting distinct paths targeting the same save slot must be rejected cleanly.
            let (conflict_resp, _) = session.handle_control_req(&ControlReqPayload::new(
                11,
                ControlOp::LoadSystem,
                serde_json::json!({
                    "system": "atari",
                    "syntheticSmoke": true,
                    "hscSavePath": "atari-hsc.nv",
                    "auxSavePaths": ["other-hsc.nv"],
                }),
            ));
            assert!(!conflict_resp.ok, "conflicting Slot 1 save paths must fail");

            // Inline drag mount of `.a78` in auto mode must return atariActiveModel == "atari7800".
            let (load_auto, _) = session.handle_control_req(&ControlReqPayload::new(
                12,
                ControlOp::LoadSystem,
                serde_json::json!({
                    "system": "atari",
                    "atariModel": "auto",
                }),
            ));
            assert!(load_auto.ok);
            let (drag_a78, _) = session.handle_control_req(&ControlReqPayload::new(
                13,
                ControlOp::MountDragMedia,
                serde_json::json!({
                    "mode": "inline",
                    "slotId": 0,
                    "fileName": "prosystem.a78",
                    "dataBase64": BASE64_STD.encode(&a78_bytes),
                }),
            ));
            assert!(drag_a78.ok);
            assert_eq!(drag_a78.result.unwrap()["atariActiveModel"], "atari7800");
        }

        // 2. Atari Lynx Right-90 `"auto"` orientation parity (`P21HW-09`) + save-before-cart
        //    93C66 non-truncating growth from 128 B -> 512 B (`P21HW-01`/`P21HW-03`).
        {
            let media_mgr =
                ServerMediaManager::from_paths(Some(&roms_dir), Some(&saves_dir), None).unwrap();
            let mut session = ServerSession::new(ServerSessionConfig {
                media_manager: media_mgr,
                ..ServerSessionConfig::default()
            });

            // Mount Slot 1 EEPROM save BEFORE mounting Slot 0 cart!
            let (load_lynx, _) = session.handle_control_req(&ControlReqPayload::new(
                20,
                ControlOp::LoadSystem,
                serde_json::json!({
                    "system": "lynx",
                    "lynxOrientation": "auto",
                    "lynxBiosMode": "hle",
                    "savePath": "lynx_93c66.eep",
                }),
            ));
            assert!(load_lynx.ok, "Lynx pre-save load failed: {:?}", load_lynx.error);

            // Now mount the Right-90 93C66 `.lnx` cart into Slot 0 via inline drag media.
            let (mount_cart, _) = session.handle_control_req(&ControlReqPayload::new(
                21,
                ControlOp::MountDragMedia,
                serde_json::json!({
                    "mode": "inline",
                    "slotId": 0,
                    "fileName": "tate_right.lnx",
                    "dataBase64": BASE64_STD.encode(&lnx_right90),
                }),
            ));
            assert!(mount_cart.ok, "Lynx cart mount failed: {:?}", mount_cart.error);
            let mr = mount_cart.result.unwrap();
            assert_eq!(mr["lynxEffectiveOrientation"], "right-90");
            assert_eq!(mr["effectiveOrientation"], "right-90");

            let (ping_lynx, _) = session.handle_control_req(&ControlReqPayload::new(
                22,
                ControlOp::Ping,
                serde_json::json!({}),
            ));
            let pr = ping_lynx.result.unwrap();
            assert_eq!(pr["lynxEffectiveOrientation"], "right-90");
            assert_eq!(pr["effectiveOrientation"], "right-90");

            // Step frames so the clean-room 65SC02 ROM writes 0xC0DE to 93C66 word 0xFA (offset 500..502).
            for seq in 1..=3u32 {
                session
                    .step_input_packet(InputPacket {
                        input_seq: seq,
                        client_ts_us: u64::from(seq) * 16_667,
                        frame: InputFrame::neutral(),
                    })
                    .unwrap();
            }

            // SetConfig live toggle exposes top-level lynxEffectiveOrientation & effectiveOrientation.
            let (cfg_resp, _) = session.handle_control_req(&ControlReqPayload::new(
                23,
                ControlOp::SetConfig,
                serde_json::json!({ "lynxOrientation": "left-90" }),
            ));
            assert!(cfg_resp.ok);
            let cr = cfg_resp.result.unwrap();
            assert_eq!(cr["lynxEffectiveOrientation"], "left-90");
            assert_eq!(cr["effectiveOrientation"], "left-90");

            // Drop flushes the 512 B 93C66 EEPROM onto the pre-existing 128 B file without truncation!
        }

        let grown_eep = std::fs::read(&lynx_eep_path).unwrap();
        assert_eq!(
            grown_eep.len(),
            512,
            "P21HW-03: 93C66 EEPROM must grow from 128 B to 512 B without truncation"
        );
        assert_eq!(&grown_eep[0..2], &[0x12, 0x34], "pre-existing bytes preserved");
        assert_eq!(
            &grown_eep[500..502],
            &0xC0DEu16.to_le_bytes(),
            "93C66 write at word 0xFA (offset 500..502) must persist intact"
        );

        // Also verify load_system directly from --roms-dir reports right-90 on Right-90 `.lnx`.
        {
            let media_mgr =
                ServerMediaManager::from_paths(Some(&roms_dir), Some(&saves_dir), None).unwrap();
            let mut session = ServerSession::new(ServerSessionConfig {
                media_manager: media_mgr,
                ..ServerSessionConfig::default()
            });
            let (load_lib, _) = session.handle_control_req(&ControlReqPayload::new(
                30,
                ControlOp::LoadSystem,
                serde_json::json!({
                    "system": "lynx",
                    "path": "tate_right.lnx",
                    "lynxOrientation": "auto",
                    "lynxBiosMode": "hle",
                    "savePath": "lynx_93c66.eep",
                }),
            ));
            assert!(load_lib.ok);
            let res = load_lib.result.unwrap();
            assert_eq!(res["lynxEffectiveOrientation"], "right-90");
            assert_eq!(res["effectiveOrientation"], "right-90");
            let eep_reloaded =
                wasmulator_native_engine::export_lynx_media_bytes(session.machine.as_deref().unwrap(), 1)
                    .unwrap();
            assert_eq!(eep_reloaded.len(), 512);
            assert_eq!(&eep_reloaded[500..502], &0xC0DEu16.to_le_bytes());
        }

        let _ = std::fs::remove_dir_all(&base);
    }
}
