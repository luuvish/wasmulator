// SPDX-License-Identifier: MIT
//! 14-system native machine factory, high-RAM Rewind (64..=512 MiB), and full
//! `BridgeProtocol v1` execution session engine.

use std::any::Any;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, BreakpointKind, CheatEntry, CheatKind, CheatTable, CheatWidth, FrameContext,
    GpuCommandBuffer, InputFrame, Machine, MemoryBlockStorage, OwnedFramebuffer,
    ResetKind, SystemId, VecAudioSink, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, RewindBuffer, RewindConfig, SchemaPolicy,
};

#[cfg(feature = "sys-gb")]
use wasmulator_gb::{GbConfig, GbHardwareProfile, GbMachine};
#[cfg(feature = "sys-gba")]
use wasmulator_gba::{GbaConfig, GbaMachine};
#[cfg(feature = "sys-md")]
use wasmulator_md::{MdConfig, MdMachine};
#[cfg(feature = "sys-msx")]
use wasmulator_msx::{MsxConfig, MsxMachine, MsxProfile, MsxRegion};
#[cfg(feature = "sys-nds")]
use wasmulator_nds::{NdsConfig, NdsMachine};
#[cfg(feature = "sys-nes")]
use wasmulator_nes::{NesConfig, NesMachine, NesRegion};
#[cfg(feature = "sys-pc88")]
use wasmulator_pc88::{Pc88BootMode, Pc88Config, Pc88Machine, Pc88Profile};
#[cfg(feature = "sys-pc98")]
use wasmulator_pc98::{Pc98Config, Pc98Machine, Pc98Profile, Pc98SoundBoard};
#[cfg(feature = "sys-pce")]
use wasmulator_pce::{PceConfig, PceHardwareProfile, PceMachine};
#[cfg(feature = "sys-psp")]
use wasmulator_psp::{PspConfig, PspMachine};
#[cfg(feature = "sys-psx")]
use wasmulator_psx::{PsxConfig, PsxMachine};
#[cfg(feature = "sys-sms")]
use wasmulator_sms::{SmsConfig, SmsMachine, SmsProfile};
#[cfg(feature = "sys-snes")]
use wasmulator_snes::{SnesConfig, SnesMachine, SnesRegion};
#[cfg(feature = "sys-x68k")]
use wasmulator_x68k::{X68kConfig, X68kMachine, X68kProfile};

use crate::error::BridgeError;
use crate::media::{
    open_remote_chunk_lru, resolve_media_slot_for_path, BridgeMediaManager, RemoteBlockTransport,
    DEFAULT_BRIDGE_LRU_BLOCKS, DRAG_INLINE_THRESHOLD_BYTES,
};
use crate::protocol::{
    AudioPacket, AudioSampleFormat, AudioWatermark, BridgeMessage, ControlOp, ControlReqPayload,
    ControlRespPayload, FrameMeta, GpuBackendKind, InputPacket, JitBackendKind, VideoCodec,
    FRAME_META_FLAG_PERSISTENT_DIRTY, FRAME_META_FLAG_REWIND_ACTIVE,
};
use crate::renderer_wgpu::{BuiltInPostShader, HostWgpuRenderer};
use crate::video_encoder::{AdaptiveVideoEncoder, ClientVideoCapabilities, VideoModePreference};
use crate::{BRIDGE_PROTOCOL_VERSION, DEFAULT_REWIND_CAP_MB, MAX_REWIND_CAP_MB, MIN_REWIND_CAP_MB};

const CURRENT_SAVESTATE_SCHEMA: u16 = 1;

/// Supertrait enabling safe downcasting to concrete system engines when needed (e.g. `.cue` mounting).
pub trait NativeMachine: Machine + Any + Send {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

impl<T: Machine + Any + Send> NativeMachine for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Returns all system engines compiled into this `wasmulator-bridge-core` build.
#[must_use]
#[allow(clippy::vec_init_then_push)]
pub fn available_systems() -> Vec<SystemId> {
    let mut out = Vec::with_capacity(14);
    #[cfg(feature = "sys-nes")]
    out.push(SystemId::Nes);
    #[cfg(feature = "sys-msx")]
    out.push(SystemId::Msx);
    #[cfg(feature = "sys-snes")]
    out.push(SystemId::Snes);
    #[cfg(feature = "sys-nds")]
    out.push(SystemId::Nds);
    #[cfg(feature = "sys-psp")]
    out.push(SystemId::Psp);
    #[cfg(feature = "sys-gba")]
    out.push(SystemId::Gba);
    #[cfg(feature = "sys-gb")]
    out.push(SystemId::Gb);
    #[cfg(feature = "sys-psx")]
    out.push(SystemId::Psx);
    #[cfg(feature = "sys-pce")]
    out.push(SystemId::Pce);
    #[cfg(feature = "sys-pc88")]
    out.push(SystemId::Pc88);
    #[cfg(feature = "sys-md")]
    out.push(SystemId::Md);
    #[cfg(feature = "sys-sms")]
    out.push(SystemId::Sms);
    #[cfg(feature = "sys-x68k")]
    out.push(SystemId::X68k);
    #[cfg(feature = "sys-pc98")]
    out.push(SystemId::Pc98);
    out
}

/// Returns canonical lowercase system slugs for `AuthOk.availableSystems`.
#[must_use]
pub fn available_system_slugs() -> Vec<String> {
    available_systems()
        .into_iter()
        .map(|s| s.as_str().to_string())
        .collect()
}

/// Parameters accepted by `ControlOp::LoadSystem` and [`create_native_machine`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LoadSystemParams {
    pub system: String,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(rename = "relPath", alias = "rel_path", default)]
    pub rel_path: Option<String>,
    #[serde(rename = "romBase64", alias = "rom_base64", default)]
    pub rom_base64: Option<String>,
    #[serde(rename = "syntheticSmoke", alias = "synthetic_smoke", default)]
    pub synthetic_smoke: bool,
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub region: Option<String>,
    #[serde(rename = "internalScale", alias = "internal_scale", default)]
    pub internal_scale: Option<u8>,
    #[serde(rename = "lcdColorCorrection", alias = "lcd_color_correction", default)]
    pub lcd_color_correction: Option<bool>,
    #[serde(default)]
    pub scanlines: Option<bool>,
    #[serde(rename = "savePath", alias = "save_path", default)]
    pub save_path: Option<String>,
}

/// Instantiates any enabled native system engine behind `Box<dyn NativeMachine>`.
///
/// Uses Stage 2B Cranelift native JIT on supported systems (e.g. PSP) whenever the host
/// architecture supports it. Call [`create_native_machine_with_jit`] to explicitly control
/// whether Cranelift native JIT is preferred.
pub fn create_native_machine(
    system: SystemId,
    params: &LoadSystemParams,
) -> Result<Box<dyn NativeMachine>, BridgeError> {
    create_native_machine_with_jit(
        system,
        params,
        wasmulator_runtime_native_jit::is_native_jit_supported(),
    )
}

/// Instantiates any enabled native system engine behind `Box<dyn NativeMachine>`, choosing
/// Stage 2B Cranelift native JIT on supported targets (e.g. PSP) when `prefer_cranelift` is
/// `true` and the host CPU architecture supports native JIT execution.
pub fn create_native_machine_with_jit(
    system: SystemId,
    params: &LoadSystemParams,
    prefer_cranelift: bool,
) -> Result<Box<dyn NativeMachine>, BridgeError> {
    let scale = params.internal_scale.unwrap_or(1).clamp(1, 4);
    let lcd_cc = params.lcd_color_correction.unwrap_or(false);

    match system {
        SystemId::Nes => {
            #[cfg(feature = "sys-nes")]
            {
                let region = match params.region.as_deref() {
                    Some(r) if r.eq_ignore_ascii_case("pal") => NesRegion::Pal,
                    _ => NesRegion::Ntsc,
                };
                Ok(Box::new(NesMachine::with_config(NesConfig {
                    region,
                    overscan_crop: false,
                })))
            }
            #[cfg(not(feature = "sys-nes"))]
            Err(BridgeError::Session(String::from("sys-nes feature disabled")))
        }
        SystemId::Msx => {
            #[cfg(feature = "sys-msx")]
            {
                let profile = params
                    .profile
                    .as_deref()
                    .and_then(MsxProfile::from_slug)
                    .unwrap_or(MsxProfile::Msx2Plus);
                let region = params
                    .region
                    .as_deref()
                    .and_then(MsxRegion::from_slug)
                    .unwrap_or(MsxRegion::Ntsc);
                Ok(Box::new(MsxMachine::with_config(
                    MsxConfig::for_profile(profile).with_region(region),
                )))
            }
            #[cfg(not(feature = "sys-msx"))]
            Err(BridgeError::Session(String::from("sys-msx feature disabled")))
        }
        SystemId::Snes => {
            #[cfg(feature = "sys-snes")]
            {
                let mut cfg = SnesConfig::default();
                if let Some(region) = params.region.as_deref().and_then(SnesRegion::from_slug) {
                    cfg = cfg.with_region(region);
                }
                Ok(Box::new(SnesMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-snes"))]
            Err(BridgeError::Session(String::from(
                "sys-snes feature disabled",
            )))
        }
        SystemId::Nds => {
            #[cfg(feature = "sys-nds")]
            {
                let cfg = NdsConfig::default()
                    .with_internal_3d_scale(scale)
                    .with_lcd_color_correction(lcd_cc);
                Ok(Box::new(NdsMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-nds"))]
            Err(BridgeError::Session(String::from("sys-nds feature disabled")))
        }
        SystemId::Psp => {
            #[cfg(feature = "sys-psp")]
            {
                let cfg = PspConfig::default()
                    .with_internal_3d_scale(scale)
                    .with_software_3d_enabled(true)
                    .with_use_wasm_jit(false)
                    .with_headless_utility_auto_confirm(true);
                let mut machine = if prefer_cranelift
                    && wasmulator_runtime_native_jit::is_native_jit_supported()
                {
                    PspMachine::with_config_native_jit(cfg)
                } else {
                    PspMachine::with_config(cfg)
                };
                machine.set_psp_3d_scale(scale);
                machine.set_software_3d_enabled(true);
                machine.set_headless_utility_auto_confirm(true);
                machine.set_lcd_color_correction(lcd_cc);
                Ok(Box::new(machine))
            }
            #[cfg(not(feature = "sys-psp"))]
            Err(BridgeError::Session(String::from("sys-psp feature disabled")))
        }
        SystemId::Gba => {
            #[cfg(feature = "sys-gba")]
            {
                let cfg = GbaConfig::default().with_lcd_color_correction(lcd_cc);
                Ok(Box::new(GbaMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-gba"))]
            Err(BridgeError::Session(String::from("sys-gba feature disabled")))
        }
        SystemId::Gb => {
            #[cfg(feature = "sys-gb")]
            {
                let profile = params
                    .profile
                    .as_deref()
                    .and_then(GbHardwareProfile::from_slug)
                    .unwrap_or(GbHardwareProfile::Auto);
                let mut cfg = GbConfig {
                    profile,
                    ..GbConfig::default()
                };
                if let Some(cc) = params.lcd_color_correction {
                    cfg.color_correction = cc;
                }
                Ok(Box::new(GbMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-gb"))]
            Err(BridgeError::Session(String::from("sys-gb feature disabled")))
        }
        SystemId::Psx => {
            #[cfg(feature = "sys-psx")]
            {
                let mut cfg = PsxConfig::default().with_software_3d_enabled(true);
                cfg.video.resolution_scale = scale;
                Ok(Box::new(PsxMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-psx"))]
            Err(BridgeError::Session(String::from("sys-psx feature disabled")))
        }
        SystemId::Pce => {
            #[cfg(feature = "sys-pce")]
            {
                let profile = params
                    .profile
                    .as_deref()
                    .and_then(PceHardwareProfile::from_slug)
                    .unwrap_or(PceHardwareProfile::Auto);
                let cfg = PceConfig {
                    profile,
                    ..PceConfig::default()
                };
                Ok(Box::new(PceMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-pce"))]
            Err(BridgeError::Session(String::from("sys-pce feature disabled")))
        }
        SystemId::Pc88 => {
            #[cfg(feature = "sys-pc88")]
            {
                let profile = params
                    .profile
                    .as_deref()
                    .and_then(Pc88Profile::from_slug)
                    .unwrap_or(Pc88Profile::Mk2Sr);
                let mode = params
                    .region
                    .as_deref()
                    .and_then(Pc88BootMode::from_slug)
                    .unwrap_or(Pc88BootMode::V2);
                let cfg = Pc88Config::for_profile(profile)
                    .with_mode(mode)
                    .with_scanlines_200(params.scanlines.unwrap_or(false));
                Ok(Box::new(Pc88Machine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-pc88"))]
            Err(BridgeError::Session(String::from(
                "sys-pc88 feature disabled",
            )))
        }
        SystemId::Md => {
            #[cfg(feature = "sys-md")]
            {
                Ok(Box::new(MdMachine::with_config(MdConfig::default())))
            }
            #[cfg(not(feature = "sys-md"))]
            Err(BridgeError::Session(String::from("sys-md feature disabled")))
        }
        SystemId::Sms => {
            #[cfg(feature = "sys-sms")]
            {
                let profile = params
                    .profile
                    .as_deref()
                    .and_then(SmsProfile::from_slug)
                    .unwrap_or(SmsProfile::Auto);
                let cfg = SmsConfig {
                    profile,
                    ..SmsConfig::default()
                };
                Ok(Box::new(SmsMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-sms"))]
            Err(BridgeError::Session(String::from("sys-sms feature disabled")))
        }
        SystemId::X68k => {
            #[cfg(feature = "sys-x68k")]
            {
                let profile = params
                    .profile
                    .as_deref()
                    .and_then(X68kProfile::from_slug)
                    .unwrap_or(X68kProfile::X68000Xvi);
                Ok(Box::new(X68kMachine::with_config(X68kConfig::for_profile(
                    profile,
                ))))
            }
            #[cfg(not(feature = "sys-x68k"))]
            Err(BridgeError::Session(String::from(
                "sys-x68k feature disabled",
            )))
        }
        SystemId::Pc98 => {
            #[cfg(feature = "sys-pc98")]
            {
                let profile = params
                    .profile
                    .as_deref()
                    .and_then(Pc98Profile::from_slug)
                    .unwrap_or(Pc98Profile::Pc9821);
                let cfg = Pc98Config {
                    profile,
                    sound_board: Pc98SoundBoard::Auto,
                    scanlines_24k: params.scanlines.unwrap_or(false),
                };
                Ok(Box::new(Pc98Machine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-pc98"))]
            Err(BridgeError::Session(String::from(
                "sys-pc98 feature disabled",
            )))
        }
    }
}

/// Builds a clean-room minimal iNES NROM test ROM (`16 KiB PRG + 8 KiB CHR`) that configures
/// the NES PPU backdrop palette and spins deterministically so live bridge tests can boot NES
/// with zero copyrighted assets.
#[must_use]
pub fn build_synthetic_nes_rom() -> Vec<u8> {
    let mut rom = vec![0u8; 16 + 16_384 + 8_192];
    // iNES header: 1x 16 KiB PRG, 1x 8 KiB CHR, Mapper 0 (NROM), horizontal mirroring
    rom[0..4].copy_from_slice(b"NES\x1A");
    rom[4] = 1;
    rom[5] = 1;

    // 6502 reset program at $C000 (PRG offset 0):
    // SEI; CLD; LDA #$3F; STA $2006; LDA #$00; STA $2006; LDA #$12; STA $2007;
    // LDA #$0E; STA $2001; loop: INC $00; JMP loop
    let code: &[u8] = &[
        0x78, // SEI
        0xD8, // CLD
        0xA9, 0x3F, // LDA #$3F
        0x8D, 0x06, 0x20, // STA $2006
        0xA9, 0x00, // LDA #$00
        0x8D, 0x06, 0x20, // STA $2006
        0xA9, 0x12, // LDA #$12 (blue backdrop)
        0x8D, 0x07, 0x20, // STA $2007
        0xA9, 0x0E, // LDA #$0E (enable BG rendering)
        0x8D, 0x01, 0x20, // STA $2001
        0xE6, 0x00, // INC $00
        0x4C, 0x16, 0xC0, // JMP $C016
    ];
    let prg_base = 16usize;
    rom[prg_base..prg_base + code.len()].copy_from_slice(code);

    // Vectors at end of 16 KiB PRG ($FFFA..$FFFF -> offset 16 + 0x3FFA)
    let vec_off = prg_base + 0x3FFA;
    // NMI -> $C016, RESET -> $C000, IRQ -> $C016
    rom[vec_off..vec_off + 2].copy_from_slice(&0xC016u16.to_le_bytes());
    rom[vec_off + 2..vec_off + 4].copy_from_slice(&0xC000u16.to_le_bytes());
    rom[vec_off + 4..vec_off + 6].copy_from_slice(&0xC016u16.to_le_bytes());
    rom
}

/// Builds a clean-room minimal 64 KiB NDS homebrew ROM with valid CRC16 header and infinite
/// ARM9/ARM7 `B .` + backdrop palette writes for dual-display (`display_id = 0` & `1`) testing.
#[cfg(feature = "sys-nds")]
#[must_use]
pub fn build_synthetic_nds_rom() -> Vec<u8> {
    let arm9_base = 0x0200_0000u32;
    let arm7_base = 0x0238_0000u32;
    let arm9_off: usize = 0x8000;
    let arm7_off: usize = 0xA000;
    let total_len: usize = 0x10000;

    // ARM9: tiny infinite branch loop (0xEAFF_FFFE = `B .`)
    let arm9_code: [u32; 4] = [0xE3A0_0000, 0xE280_0001, 0xEAFF_FFFD, 0xEAFF_FFFE];
    let arm7_code: [u32; 2] = [0xE3A0_0000, 0xEAFF_FFFE];

    let mut rom = vec![0u8; total_len];
    rom[0x000..0x00C].copy_from_slice(b"WMLT_BRDG_ND");
    rom[0x00C..0x010].copy_from_slice(b"WMLT");
    rom[0x010..0x012].copy_from_slice(b"00");
    rom[0x014] = 1;

    rom[0x020..0x024].copy_from_slice(&(arm9_off as u32).to_le_bytes());
    rom[0x024..0x028].copy_from_slice(&arm9_base.to_le_bytes());
    rom[0x028..0x02C].copy_from_slice(&arm9_base.to_le_bytes());
    rom[0x02C..0x030].copy_from_slice(&((arm9_code.len() * 4) as u32).to_le_bytes());

    rom[0x030..0x034].copy_from_slice(&(arm7_off as u32).to_le_bytes());
    rom[0x034..0x038].copy_from_slice(&arm7_base.to_le_bytes());
    rom[0x038..0x03C].copy_from_slice(&arm7_base.to_le_bytes());
    rom[0x03C..0x040].copy_from_slice(&((arm7_code.len() * 4) as u32).to_le_bytes());

    rom[0x080..0x084].copy_from_slice(&(total_len as u32).to_le_bytes());
    rom[0x084..0x088].copy_from_slice(&(wasmulator_nds::NDS_HEADER_BYTES as u32).to_le_bytes());

    let crc = wasmulator_nds::crc16_nds(0xFFFF, &rom[0x000..0x15E]);
    rom[0x15E..0x160].copy_from_slice(&crc.to_le_bytes());

    for (i, word) in arm9_code.iter().enumerate() {
        let off = arm9_off + i * 4;
        rom[off..off + 4].copy_from_slice(&word.to_le_bytes());
    }
    for (i, word) in arm7_code.iter().enumerate() {
        let off = arm7_off + i * 4;
        rom[off..off + 4].copy_from_slice(&word.to_le_bytes());
    }
    rom
}

/// Configuration for a single [`BridgeSession`] instance.
#[derive(Clone, Debug)]
pub struct BridgeSessionConfig {
    pub rewind_cap_mb: u32,
    pub prefer_cranelift: bool,
    pub media_manager: BridgeMediaManager,
}

impl Default for BridgeSessionConfig {
    fn default() -> Self {
        Self {
            rewind_cap_mb: DEFAULT_REWIND_CAP_MB,
            prefer_cranelift: wasmulator_runtime_native_jit::is_native_jit_supported(),
            media_manager: BridgeMediaManager::default(),
        }
    }
}

/// Stateful per-connection emulation session combining native machine execution, host `wgpu`
/// rendering, adaptive video encoding, 48 kHz PCM audio streaming, high-RAM Rewind, and
/// Dual Media Source support.
pub struct BridgeSession {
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
    media_manager: BridgeMediaManager,
    remote_transport: Option<Arc<dyn RemoteBlockTransport>>,
    jit_backend: JitBackendKind,
    audio_format: AudioSampleFormat,
    internal_3d_scale: u8,
    frame_seq: u32,
    last_input: InputFrame,
    last_video_codec: VideoCodec,
}

impl BridgeSession {
    /// Creates a new bridge session with a headless host `wgpu` renderer and high-RAM Rewind ring.
    pub fn new(config: BridgeSessionConfig) -> Self {
        let cap_mb = config
            .rewind_cap_mb
            .clamp(MIN_REWIND_CAP_MB, MAX_REWIND_CAP_MB);
        let jit_backend = if config.prefer_cranelift
            && wasmulator_runtime_native_jit::is_native_jit_supported()
        {
            JitBackendKind::Cranelift
        } else {
            JitBackendKind::IrInterpreter
        };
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
            frame_seq: 0,
            last_input: InputFrame::neutral(),
            last_video_codec: VideoCodec::RawRgba,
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

    /// Updates host audio ring-buffer fill ratio for Dynamic Rate Control (DRC).
    pub fn handle_audio_watermark(&mut self, wm: AudioWatermark) {
        self.audio_sink.set_fill_ratio(wm.fill_ratio());
    }

    /// Executes one frame for `input_pkt`, renders via host `wgpu`, encodes adaptively,
    /// and returns the ordered outbound wire messages (`VideoPacket`(s), `AudioPacket`, `FrameMeta`).
    pub fn step_input_packet(
        &mut self,
        input_pkt: InputPacket,
    ) -> Result<Vec<BridgeMessage>, BridgeError> {
        self.last_input = input_pkt.frame;
        let machine = self.machine.as_mut().ok_or_else(|| {
            BridgeError::Session(String::from("no system loaded; send load_system first"))
        })?;

        self.framebuffer.begin_frame();
        self.audio_sink.clear();
        self.gpu_commands.clear();

        let core_start = Instant::now();
        let stats = {
            let mut ctx = FrameContext::new(&self.last_input, &mut self.framebuffer, &mut self.audio_sink);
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
            let _ = self
                .rewind
                .record_machine_frame(machine.as_mut(), stats.frame_number, self.last_input);
        }

        let mut messages = Vec::with_capacity(4);
        let mut total_gpu_ms = 0.0f32;
        let mut total_encode_ms = 0.0f32;
        let mut primary_codec = self.last_video_codec;

        // Render and encode presented displays (display 0 primary, display 1 secondary e.g. NDS).
        let use_wgp1_3d = machine.descriptor().supports_gpu_3d
            && !self.gpu_commands.is_empty()
            && self.internal_3d_scale > 1;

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
                    messages.push(BridgeMessage::VideoPacket(enc.packet));
                    continue;
                }
            }

            if let Some(meta) = self.framebuffer.meta(display_id) {
                if meta.presented && meta.width > 0 && meta.height > 0 {
                    if let Some(pixels) = self.framebuffer.presented_pixels(display_id) {
                        let rendered = self.renderer.render_2d(
                            meta.width,
                            meta.height,
                            meta.format,
                            pixels,
                            meta.width,
                            meta.height,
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
                        messages.push(BridgeMessage::VideoPacket(enc.packet));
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
        messages.push(BridgeMessage::AudioPacket(audio_pkt));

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
            jit_mode: self.jit_backend.to_frame_meta_jit_mode(),
            video_tier: primary_codec,
            gpu_backend: self.renderer.backend_kind(),
            flags,
            rewind_used_kib: (rw_stats.memory_usage_bytes / 1024) as u32,
            rewind_cap_kib: (rw_stats.max_bytes / 1024) as u32,
            rewind_frames: rw_stats.total_frames_rewindable as u32,
            cycles_executed: stats.cycles_executed,
        };
        messages.push(BridgeMessage::FrameMeta(meta));

        Ok(messages)
    }

    /// Handles a Channel 0 `ControlReq` RPC and returns `(ControlResp, extra_outbound_messages)`.
    pub fn handle_control_req(
        &mut self,
        req: &ControlReqPayload,
    ) -> (ControlRespPayload, Vec<BridgeMessage>) {
        let Some(op) = req.parsed_op() else {
            return (
                ControlRespPayload::err(req.req_id, format!("unsupported control op '{}'", req.op)),
                Vec::new(),
            );
        };

        let mut extra = Vec::new();
        let outcome = match op {
            ControlOp::Ping => Ok(serde_json::json!({
                "pong": true,
                "protocolVersion": BRIDGE_PROTOCOL_VERSION,
                "activeSystem": self.active_system.map(SystemId::as_str),
            })),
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

    /// Flushes persistent storage when disconnecting or unloading a system.
    pub fn flush_persistent(&mut self) {
        if let Some(machine) = self.machine.as_mut() {
            let _ = machine.flush_persistent_storage();
        }
    }

    fn op_list_library(&self) -> Result<serde_json::Value, BridgeError> {
        let items = self.media_manager.list_library()?;
        Ok(serde_json::json!({
            "hasLocalLibrary": self.media_manager.has_local_library(),
            "items": items,
        }))
    }

    fn op_load_system(&mut self, params: &serde_json::Value) -> Result<serde_json::Value, BridgeError> {
        let load: LoadSystemParams = serde_json::from_value(params.clone())?;
        let system = SystemId::from_slug(&load.system).ok_or_else(|| {
            BridgeError::Session(format!("unknown system '{}'", load.system))
        })?;

        self.flush_persistent();

        let use_native_jit = self.jit_backend == JitBackendKind::Cranelift;
        let mut machine = create_native_machine_with_jit(system, &load, use_native_jit)?;
        self.internal_3d_scale = load.internal_scale.unwrap_or(1).clamp(1, 4);

        // Mount jailed local ROM, inline base64 ROM, or optional clean-room synthetic smoke ROM.
        if let Some(rel_path) = load.path.as_deref().or(load.rel_path.as_deref()) {
            self.mount_jailed_rom_into(machine.as_mut(), system, rel_path)?;
        } else if let Some(ref b64) = load.rom_base64 {
            let bytes = BASE64_STD
                .decode(b64.trim())
                .map_err(|e| BridgeError::Protocol(format!("invalid romBase64: {e}")))?;
            if bytes.len() as u64 > DRAG_INLINE_THRESHOLD_BYTES {
                return Err(BridgeError::Session(String::from(
                    "inline ROM exceeds 64 MiB limit; use remote-chunks mode",
                )));
            }
            machine.mount_media(0, Box::new(MemoryBlockStorage::new_read_only(bytes)))?;
        } else if load.synthetic_smoke {
            self.mount_synthetic_smoke(machine.as_mut(), system)?;
        }

        // Attach jailed save slot if requested and `--saves-dir` is configured.
        if let Some(ref save_rel) = load.save_path {
            let save_slot = resolve_media_slot_for_path(system, Path::new(save_rel));
            let save_storage = self.media_manager.open_jailed_save(save_rel)?;
            machine.mount_media(save_slot, save_storage)?;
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
        self.cheats.clear();
        self.frame_seq = 0;

        let desc_json = serde_json::to_value(desc)?;
        self.machine = Some(machine);
        self.active_system = Some(system);

        Ok(serde_json::json!({
            "system": system.as_str(),
            "descriptor": desc_json,
            "rewindCapMb": self.rewind_cap_mb,
            "gpuBackend": self.renderer.backend_kind().as_str(),
            "jitBackend": self.jit_backend.as_str(),
        }))
    }

    fn mount_jailed_rom_into(
        &self,
        machine: &mut dyn NativeMachine,
        system: SystemId,
        rel_path: &str,
    ) -> Result<(), BridgeError> {
        let (canonical, storage) = self.media_manager.open_jailed_rom(rel_path)?;
        let ext = canonical
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        #[cfg(feature = "sys-psx")]
        if system == SystemId::Psx && ext == "cue" {
            let cue_text = std::fs::read_to_string(&canonical)?;
            let sheet = wasmulator_cdrom_drive::parse_cue(&cue_text).map_err(|e| {
                BridgeError::Session(format!("invalid PSX .cue '{rel_path}': {e}"))
            })?;
            let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(sheet.files.len());
            for cf in &sheet.files {
                files.push(
                    self.media_manager
                        .open_jailed_cue_track(&canonical, &cf.filename)?,
                );
            }
            if let Some(psx) = machine.as_any_mut().downcast_mut::<PsxMachine>() {
                psx.mount_cue_disc(&cue_text, files)?;
                return Ok(());
            }
        }

        #[cfg(feature = "sys-pce")]
        if system == SystemId::Pce && ext == "cue" {
            let cue_text = std::fs::read_to_string(&canonical)?;
            let sheet = wasmulator_cdrom_drive::parse_cue(&cue_text).map_err(|e| {
                BridgeError::Session(format!("invalid PCE .cue '{rel_path}': {e}"))
            })?;
            let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(sheet.files.len());
            for cf in &sheet.files {
                files.push(
                    self.media_manager
                        .open_jailed_cue_track(&canonical, &cf.filename)?,
                );
            }
            if let Some(pce) = machine.as_any_mut().downcast_mut::<PceMachine>() {
                pce.mount_cue_disc(&cue_text, files)?;
                return Ok(());
            }
        }

        let _ = ext;
        let slot_id = resolve_media_slot_for_path(system, &canonical);
        machine.mount_media(slot_id, storage)?;
        Ok(())
    }

    fn mount_synthetic_smoke(
        &self,
        machine: &mut dyn NativeMachine,
        system: SystemId,
    ) -> Result<(), BridgeError> {
        match system {
            SystemId::Nes => {
                let rom = build_synthetic_nes_rom();
                machine.mount_media(0, Box::new(MemoryBlockStorage::new_read_only(rom)))?;
            }
            #[cfg(feature = "sys-nds")]
            SystemId::Nds => {
                let rom = build_synthetic_nds_rom();
                machine.mount_media(0, Box::new(MemoryBlockStorage::new_read_only(rom)))?;
            }
            #[cfg(feature = "sys-psp")]
            SystemId::Psp => {
                let elf = wasmulator_psp::build_synthetic_smoke_elf();
                machine.mount_media(0, Box::new(MemoryBlockStorage::new_read_only(elf)))?;
            }
            #[cfg(feature = "sys-md")]
            SystemId::Md => {
                let rom = wasmulator_md::build_synthetic_smoke_rom();
                machine.mount_media(0, Box::new(MemoryBlockStorage::new_read_only(rom)))?;
            }
            #[cfg(feature = "sys-sms")]
            SystemId::Sms => {
                let rom = wasmulator_sms::build_synthetic_sms_smoke_rom();
                machine.mount_media(0, Box::new(MemoryBlockStorage::new_read_only(rom)))?;
            }
            _ => {}
        }
        Ok(())
    }

    fn op_reset(&mut self, params: &serde_json::Value) -> Result<serde_json::Value, BridgeError> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| BridgeError::Session(String::from("no system loaded")))?;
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
        Ok(serde_json::json!({ "reset": kind_str }))
    }

    fn op_set_config(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, BridgeError> {
        let mut shader_result = None;
        if let Some(custom_json) = params
            .get("customShaderJson")
            .or_else(|| params.get("custom_shader_json"))
            .and_then(|v| v.as_str())
        {
            shader_result = Some(self.renderer.set_custom_shader_json(custom_json));
        } else if let Some(shader_slug) = params.get("shader").and_then(|v| v.as_str()) {
            let shader = BuiltInPostShader::from_slug(shader_slug).ok_or_else(|| {
                BridgeError::Config(format!("unknown shader '{shader_slug}'"))
            })?;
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
        }

        if let Some(lcd_gamma) = params
            .get("lcdGamma")
            .or_else(|| params.get("lcd_gamma"))
            .and_then(|v| v.as_bool())
        {
            self.renderer.set_lcd_gamma(lcd_gamma);
        }

        if let Some(scale) = params
            .get("internalScale")
            .or_else(|| params.get("internal_scale"))
            .and_then(|v| v.as_u64())
        {
            self.internal_3d_scale = (scale as u8).clamp(1, 4);
        }

        if let Some(audio_fmt) = params
            .get("audioFormat")
            .or_else(|| params.get("audio_format"))
            .and_then(|v| v.as_str())
        {
            match audio_fmt.to_ascii_lowercase().as_str() {
                "f32" => self.audio_format = AudioSampleFormat::F32Le,
                "i16" => self.audio_format = AudioSampleFormat::I16Le,
                other => {
                    return Err(BridgeError::Config(format!(
                        "unsupported audioFormat '{other}' (expected 'f32' or 'i16')"
                    )));
                }
            }
        }

        let mut rw_cfg = self.rewind.config();
        let mut rw_changed = false;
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
        }
        if rw_changed {
            self.rewind.set_config(rw_cfg);
        }

        Ok(serde_json::json!({
            "activeShader": self.renderer.active_shader_name(),
            "shaderApply": shader_result,
            "internalScale": self.internal_3d_scale,
            "rewindCapMb": self.rewind_cap_mb,
            "rewindEnabled": self.rewind.config().enabled,
        }))
    }

    fn op_save_state(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, BridgeError> {
        let machine = self
            .machine
            .as_ref()
            .ok_or_else(|| BridgeError::Session(String::from("no system loaded")))?;
        let compress = params
            .get("compress")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let wmlt = save_machine_state(machine.as_ref(), CURRENT_SAVESTATE_SCHEMA, compress)?;

        let mut saved_path = None;
        if let Some(rel_path) = params.get("path").and_then(|v| v.as_str()) {
            let written = self.media_manager.write_jailed_savestate(rel_path, &wmlt)?;
            saved_path = Some(written.file_name().and_then(|s| s.to_str()).unwrap_or(rel_path).to_string());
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
    ) -> Result<serde_json::Value, BridgeError> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| BridgeError::Session(String::from("no system loaded")))?;
        let bytes = if let Some(b64) = params
            .get("wmltBase64")
            .or_else(|| params.get("wmlt_base64"))
            .or_else(|| params.get("dataBase64"))
            .or_else(|| params.get("data_base64"))
            .and_then(|v| v.as_str())
        {
            BASE64_STD
                .decode(b64.trim())
                .map_err(|e| BridgeError::Protocol(format!("invalid savestate base64: {e}")))?
        } else if let Some(rel_path) = params.get("path").and_then(|v| v.as_str()) {
            self.media_manager.read_jailed_savestate(rel_path)?
        } else {
            return Err(BridgeError::Session(String::from(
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

        Ok(serde_json::json!({
            "restored": true,
            "system": hdr.system_id.as_str(),
            "uncompressedLen": hdr.uncompressed_len,
        }))
    }

    fn op_sync_cheats(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, BridgeError> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| BridgeError::Session(String::from("no system loaded")))?;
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
                let enabled = item.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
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
                let enabled = item.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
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
        extra: &mut Vec<BridgeMessage>,
    ) -> Result<serde_json::Value, BridgeError> {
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
                    .ok_or_else(|| BridgeError::Session(String::from("no system loaded")))?;
                self.framebuffer.begin_frame();
                let reached_frame =
                    self.rewind
                        .rewind_frames(frames, machine.as_mut(), &mut self.framebuffer)?;

                self.frame_seq = self.frame_seq.wrapping_add(1);
                let frame_seq = self.frame_seq;
                self.encoder.reset_all_displays();
                for display_id in 0..2u8 {
                    if let Some(meta) = self.framebuffer.meta(display_id) {
                        if meta.presented && meta.width > 0 && meta.height > 0 {
                            if let Some(pixels) = self.framebuffer.presented_pixels(display_id) {
                                let rendered = self.renderer.render_2d(
                                    meta.width,
                                    meta.height,
                                    meta.format,
                                    pixels,
                                    meta.width,
                                    meta.height,
                                    frame_seq,
                                )?;
                                let enc = self.encoder.encode_rgba(
                                    frame_seq,
                                    display_id,
                                    rendered.width,
                                    rendered.height,
                                    &rendered.rgba,
                                )?;
                                extra.push(BridgeMessage::VideoPacket(enc.packet));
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
            other => Err(BridgeError::Session(format!(
                "unknown rewind_op action '{other}'"
            ))),
        }
    }

    fn op_debug_rpc(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, BridgeError> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| BridgeError::Session(String::from("no system loaded")))?;
        let inspector = machine.inspector().ok_or_else(|| {
            BridgeError::Session(String::from("active system does not expose DebugInspector"))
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
                let region_id = params.get("regionId").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                let offset = params.get("offset").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let length = (params.get("length").and_then(|v| v.as_u64()).unwrap_or(256) as usize)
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
            "disassemble" => {
                let cpu_id = params.get("cpuId").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                let addr = params.get("addr").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let count = (params.get("count").and_then(|v| v.as_u64()).unwrap_or(16) as usize)
                    .min(256);
                Ok(serde_json::json!({
                    "lines": inspector.disassemble(cpu_id, addr, count),
                }))
            }
            "set_breakpoint" => {
                let cpu_id = params.get("cpuId").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                let addr = params.get("addr").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let kind = match params.get("kind").and_then(|v| v.as_str()).unwrap_or("execute") {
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
            other => Err(BridgeError::Session(format!(
                "unknown debug_rpc method '{other}'"
            ))),
        }
    }

    fn op_mount_firmware(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, BridgeError> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| BridgeError::Session(String::from("no system loaded")))?;
        let slot_id = params
            .get("slotId")
            .or_else(|| params.get("slot_id"))
            .or_else(|| params.get("slotKey"))
            .or_else(|| params.get("slot_key"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                BridgeError::Session(String::from(
                    "mount_firmware requires 'slotId' or 'slotKey'",
                ))
            })?;

        let bytes = if let Some(b64) = params
            .get("dataBase64")
            .or_else(|| params.get("data_base64"))
            .and_then(|v| v.as_str())
        {
            BASE64_STD
                .decode(b64.trim())
                .map_err(|e| BridgeError::Protocol(format!("invalid firmware dataBase64: {e}")))?
        } else if let Some(rel_path) = params.get("path").and_then(|v| v.as_str()) {
            self.media_manager.read_jailed_firmware(rel_path)?
        } else {
            return Err(BridgeError::Session(String::from(
                "mount_firmware requires 'dataBase64' or jailed 'path'",
            )));
        };

        let len = bytes.len();
        machine.mount_firmware(slot_id, bytes)?;
        Ok(serde_json::json!({
            "mounted": true,
            "slotId": slot_id,
            "byteLength": len,
        }))
    }

    fn op_set_video_mode(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, BridgeError> {
        let raw_mode = params
            .get("mode")
            .and_then(|v| v.as_str())
            .ok_or_else(|| BridgeError::Config(String::from("set_video_mode requires 'mode'")))?;
        let pref = VideoModePreference::from_slug(raw_mode).ok_or_else(|| {
            BridgeError::Config(format!(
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
    ) -> Result<serde_json::Value, BridgeError> {
        // Optional auto-create system if `system` is passed and no machine is active yet.
        if let Some(sys_slug) = params.get("system").and_then(|v| v.as_str()) {
            let sys = SystemId::from_slug(sys_slug).ok_or_else(|| {
                BridgeError::Session(format!("unknown system '{sys_slug}'"))
            })?;
            if self.active_system != Some(sys) || self.machine.is_none() {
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
                self.machine = Some(machine);
                self.active_system = Some(sys);
            }
        }

        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| BridgeError::Session(String::from("no system loaded")))?;
        let slot_id = params
            .get("slotId")
            .or_else(|| params.get("slot_id"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u8;
        let mode = params
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("inline");

        match mode {
            "inline" => {
                let b64 = params
                    .get("dataBase64")
                    .or_else(|| params.get("data_base64"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        BridgeError::Session(String::from(
                            "mount_drag_media inline mode requires 'dataBase64'",
                        ))
                    })?;
                let bytes = BASE64_STD
                    .decode(b64.trim())
                    .map_err(|e| BridgeError::Protocol(format!("invalid dataBase64: {e}")))?;
                if bytes.len() as u64 > DRAG_INLINE_THRESHOLD_BYTES {
                    return Err(BridgeError::Session(String::from(
                        "inline drag media exceeds 64 MiB limit; switch to remote-chunks mode",
                    )));
                }
                let size_bytes = bytes.len() as u64;
                machine.mount_media(slot_id, Box::new(MemoryBlockStorage::new_read_only(bytes)))?;
                self.encoder.reset_all_displays();
                Ok(serde_json::json!({
                    "mounted": true,
                    "mode": "inline",
                    "slotId": slot_id,
                    "sizeBytes": size_bytes,
                }))
            }
            "remote-chunks" | "remote_chunks" => {
                let size_bytes = params
                    .get("sizeBytes")
                    .or_else(|| params.get("size_bytes"))
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| {
                        BridgeError::Session(String::from(
                            "mount_drag_media remote-chunks mode requires 'sizeBytes'",
                        ))
                    })?;
                let transport = self.remote_transport.clone().ok_or_else(|| {
                    BridgeError::Session(String::from(
                        "remote chunk transport not attached to session",
                    ))
                })?;
                let lru = open_remote_chunk_lru(
                    slot_id,
                    size_bytes,
                    transport,
                    DEFAULT_BRIDGE_LRU_BLOCKS,
                );
                machine.mount_media(slot_id, Box::new(lru))?;
                self.encoder.reset_all_displays();
                Ok(serde_json::json!({
                    "mounted": true,
                    "mode": "remote-chunks",
                    "slotId": slot_id,
                    "sizeBytes": size_bytes,
                }))
            }
            other => Err(BridgeError::Session(format!(
                "unknown mount_drag_media mode '{other}'"
            ))),
        }
    }

    fn op_eject_media(
        &mut self,
        params: &serde_json::Value,
    ) -> Result<serde_json::Value, BridgeError> {
        let machine = self
            .machine
            .as_mut()
            .ok_or_else(|| BridgeError::Session(String::from("no system loaded")))?;
        let slot_id = params
            .get("slotId")
            .or_else(|| params.get("slot_id"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u8;
        machine.eject_media(slot_id)?;
        Ok(serde_json::json!({
            "ejected": true,
            "slotId": slot_id,
        }))
    }
}

fn allocate_framebuffer_for_descriptor(
    desc: &wasmulator_core_api::SystemDescriptor,
) -> OwnedFramebuffer {
    let d0 = desc
        .displays
        .first()
        .map(|d| (d.max_width.max(1), d.max_height.max(1)))
        .unwrap_or((320, 240));
    if let Some(d1) = desc.displays.get(1) {
        OwnedFramebuffer::new_dual(d0, (d1.max_width.max(1), d1.max_height.max(1)))
    } else {
        OwnedFramebuffer::new_single(d0.0, d0.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_factory_instantiates_all_14_systems() {
        let systems = available_systems();
        assert_eq!(systems.len(), 14, "all-systems default feature must compile all 14 systems");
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
        let mut session = BridgeSession::new(BridgeSessionConfig::default());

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
                    BridgeMessage::VideoPacket(v) => {
                        assert_eq!(v.header.display_id, 0);
                        assert_eq!(v.header.width, 256);
                        assert_eq!(v.header.height, 240);
                        video_seen += 1;
                    }
                    BridgeMessage::AudioPacket(a) => {
                        assert_eq!(a.sample_rate, 48_000);
                        assert_eq!(a.channels, 2);
                        audio_seen += 1;
                    }
                    BridgeMessage::FrameMeta(fm) => {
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
                    BridgeMessage::VideoPacket(v) => Some(v.header.display_id),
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
                .any(|m| matches!(m, BridgeMessage::VideoPacket(_))));
            assert!(msgs
                .iter()
                .any(|m| matches!(m, BridgeMessage::FrameMeta(_))));
        }
    }

    #[test]
    fn web_shaped_control_rpc_payloads_match_local_bridge_core() {
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator_web_rpc_{}_{}",
            std::process::id(),
            crate::security::generate_token_128().unwrap()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let rom_bytes = build_synthetic_nes_rom();
        std::fs::write(tmp.join("web_test.nes"), &rom_bytes).unwrap();

        let media = BridgeMediaManager::from_paths(Some(&tmp), None, None).unwrap();
        let mut session = BridgeSession::new(BridgeSessionConfig {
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
        assert!(r1b.ok, "load_system with path+relPath failed: {:?}", r1b.error);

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
        assert!(load_r.ok, "load_state with dataBase64 failed: {:?}", load_r.error);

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
        assert!(rw_step.ok, "rewind step with steps failed: {:?}", rw_step.error);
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
        assert!(cheat_r.ok, "sync_cheats with web cheats failed: {:?}", cheat_r.error);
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
            assert!(fw_r.ok, "mount_firmware with slotKey failed: {:?}", fw_r.error);
            assert_eq!(fw_r.result.unwrap()["slotId"], "gba-bios");
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(feature = "sys-psp")]
    #[test]
    fn psp_session_wires_live_cranelift_native_jit_and_respects_disable_flag() {
        use crate::protocol::JitMode;

        // 1. Default (`prefer_cranelift: true`): activates live Stage 2B Cranelift JIT on supported hosts.
        let mut jit_session = BridgeSession::new(BridgeSessionConfig {
            prefer_cranelift: true,
            ..Default::default()
        });
        let (resp, _) = jit_session.handle_control_req(&ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "psp", "syntheticSmoke": true }),
        ));
        assert!(resp.ok, "PSP load failed: {:?}", resp.error);

        let supported = wasmulator_runtime_native_jit::is_native_jit_supported();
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

        {
            let psp = jit_session
                .machine
                .as_ref()
                .expect("PSP machine loaded")
                .as_any()
                .downcast_ref::<PspMachine>()
                .expect("downcast to PspMachine");
            assert_eq!(psp.native_jit_enabled(), supported);
            if supported {
                assert!(psp.native_jit().is_native_active());
            }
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
                if let BridgeMessage::FrameMeta(fm) = m {
                    last_jit_mode = Some(fm.jit_mode);
                }
            }
        }
        assert_eq!(last_jit_mode, Some(expected_jit_mode));

        if supported {
            let psp = jit_session
                .machine
                .as_ref()
                .unwrap()
                .as_any()
                .downcast_ref::<PspMachine>()
                .unwrap();
            assert!(
                psp.native_jit().compilations() >= 1,
                "expected BridgeSession PSP Cranelift JIT to compile >= 1 hot block"
            );
            assert!(
                psp.native_jit().jit_hits() >= 10,
                "expected BridgeSession PSP Cranelift JIT hits >= 10, got {}",
                psp.native_jit().jit_hits()
            );
        }

        // 2. Explicitly disabled (`prefer_cranelift: false`): forces Stage 1 IR interpreter.
        let mut ir_session = BridgeSession::new(BridgeSessionConfig {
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
        {
            let psp = ir_session
                .machine
                .as_ref()
                .unwrap()
                .as_any()
                .downcast_ref::<PspMachine>()
                .unwrap();
            assert!(!psp.native_jit_enabled());
        }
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
                BridgeMessage::FrameMeta(fm) => Some(*fm),
                _ => None,
            })
            .expect("expected FrameMeta");
        assert_eq!(fm.jit_mode, JitMode::Ir);
    }
}
