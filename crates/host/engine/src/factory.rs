// SPDX-License-Identifier: MIT
//! Shared 31-system native machine factory, Stage 2B Cranelift native JIT wiring,
//! `.cue`/`.gdi` multi-track mounting, and clean-room synthetic smoke ROM builders.

use std::any::Any;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, DebugInspector, Machine, MemoryBlockStorage, OwnedFramebuffer, SystemDescriptor,
    SystemId,
};

#[cfg(feature = "sys-32x")]
use wasmulator_32x::{
    parse_32x_region, region_slug as sega32x_region_slug, Sega32xConfig, Sega32xMachine,
    Sega32xPadMode, Sega32xRegion, Sega32xVideoOptions,
};
#[cfg(feature = "sys-amiga")]
use wasmulator_amiga::{
    AmigaAudioFilterMode, AmigaConfig, AmigaDeinterlaceMode, AmigaMachine, AmigaModel, AmigaRegion,
};
#[cfg(feature = "sys-atari")]
use wasmulator_atari::{
    AtariConfig, AtariController, AtariMachine, AtariModel, AtariPokeyMode, AtariRegion,
};
#[cfg(feature = "sys-c64")]
use wasmulator_c64::{
    sid_model_from_slug, sid_model_slug, C64Config, C64Machine, C64Region, SidModel,
};
#[cfg(feature = "sys-coleco")]
use wasmulator_coleco::{
    ColecoBiosMode, ColecoConfig, ColecoControllerMode, ColecoMachine, ColecoRegion,
};
#[cfg(feature = "sys-cps")]
use wasmulator_cps::{CpsBoardProfile, CpsConfig, CpsMachine, CpsRegion, CpsRotation};
#[cfg(feature = "sys-dc")]
use wasmulator_dc::{DcCableKind, DcConfig, DcMachine, DcMapleSlotKind, DcRegion, DcVideoOptions};
#[cfg(feature = "sys-dos")]
use wasmulator_dos::{DosConfig, DosMachine, DosProfile};
#[cfg(feature = "sys-fmtowns")]
use wasmulator_fmtowns::{FmTownsConfig, FmTownsMachine, FmTownsProfile, FmTownsScanlineMode};
#[cfg(feature = "sys-gb")]
use wasmulator_gb::{GbConfig, GbHardwareProfile, GbMachine};
#[cfg(feature = "sys-gba")]
use wasmulator_gba::{GbaConfig, GbaMachine};
#[cfg(feature = "sys-lynx")]
use wasmulator_lynx::{LynxBiosMode, LynxConfig, LynxMachine, LynxModel, LynxOrientation};
#[cfg(feature = "sys-mcd")]
use wasmulator_mcd::{
    parse_mcd_pad_mode, McdConfig, McdDeinterlaceMode, McdMachine, McdRegion, McdVideoOptions,
};
#[cfg(feature = "sys-md")]
use wasmulator_md::{MdConfig, MdMachine};
#[cfg(feature = "sys-msx")]
use wasmulator_msx::{MsxConfig, MsxMachine, MsxProfile, MsxRegion};
#[cfg(feature = "sys-n64")]
use wasmulator_n64::{
    parse_rsp_mode, N64Config, N64Machine, N64PakKind, N64RdpMode, N64Region, N64VideoOptions,
    RspMode,
};
#[cfg(feature = "sys-nds")]
use wasmulator_nds::{NdsConfig, NdsMachine};
#[cfg(feature = "sys-neogeo")]
use wasmulator_neogeo::{
    NeoGeoBiosMode, NeoGeoConfig, NeoGeoMachine, NeoGeoMachineMode, NeoGeoRegion,
};
#[cfg(feature = "sys-nes")]
use wasmulator_nes::{NesConfig, NesMachine, NesRegion};
#[cfg(feature = "sys-ngp")]
use wasmulator_ngp::{
    NgpBiosMode, NgpConfig, NgpEffectiveModel, NgpLanguage, NgpMachine, NgpModel, NgpMonoPalette,
};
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
#[cfg(feature = "sys-saturn")]
use wasmulator_saturn::{
    SaturnCartSlot, SaturnConfig, SaturnMachine, SaturnPadMode, SaturnRegion, SaturnVideoOptions,
};
#[cfg(feature = "sys-sms")]
use wasmulator_sms::{SmsConfig, SmsMachine, SmsProfile};
#[cfg(feature = "sys-snes")]
use wasmulator_snes::{SnesConfig, SnesMachine, SnesRegion};
#[cfg(feature = "sys-vb")]
use wasmulator_vb::{VbConfig, VbEyeSelect, VbMachine, VbStereoMode};
#[cfg(feature = "sys-ws")]
use wasmulator_ws::{WsConfig, WsMachine, WsModel, WsMonoPalette, WsOrientation};
#[cfg(feature = "sys-x68k")]
use wasmulator_x68k::{X68kConfig, X68kMachine, X68kProfile};

use crate::error::NativeEngineError;

/// Host CPU execution backend reported in server handshakes and CLI diagnostics.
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
}

/// Returns `true` when the host CPU architecture supports Stage 2B Cranelift native JIT.
#[must_use]
pub const fn native_jit_supported() -> bool {
    wasmulator_jit_native::is_native_jit_supported()
}

/// Resolves the active [`JitBackendKind`] for a `prefer_cranelift` preference.
#[must_use]
pub const fn resolve_jit_backend(prefer_cranelift: bool) -> JitBackendKind {
    if prefer_cranelift && native_jit_supported() {
        JitBackendKind::Cranelift
    } else {
        JitBackendKind::IrInterpreter
    }
}

/// Runtime telemetry snapshot for a machine's Stage 2B Cranelift native JIT (when applicable).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NativeJitRuntimeStats {
    pub enabled: bool,
    pub active: bool,
    pub compilations: u64,
    pub jit_hits: u64,
}

/// Supertrait enabling safe downcasting to concrete system engines when needed
/// (e.g. `.cue` multi-track mounting or native JIT telemetry inspection).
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

/// Runtime configuration patch applied to a live `SystemId::N64` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct N64RuntimeConfigUpdate {
    pub rsp_mode: Option<String>,
    pub rdp_mode: Option<String>,
    pub expansion_pak: Option<bool>,
    pub region: Option<String>,
    pub internal_scale: Option<u8>,
    pub vi_aa_divot: Option<bool>,
    pub vi_gamma: Option<bool>,
    pub widescreen_16x9: Option<bool>,
    /// Ordered `(port_0_to_3, pak_slug)` updates for Joybus controller paks.
    pub controller_paks: Vec<(u8, String)>,
}

impl N64RuntimeConfigUpdate {
    /// Returns `true` when no N64 runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rsp_mode.is_none()
            && self.rdp_mode.is_none()
            && self.expansion_pak.is_none()
            && self.region.is_none()
            && self.internal_scale.is_none()
            && self.vi_aa_divot.is_none()
            && self.vi_gamma.is_none()
            && self.widescreen_16x9.is_none()
            && self.controller_paks.is_empty()
    }
}

/// Snapshot of live `SystemId::N64` runtime configuration returned by
/// [`apply_n64_runtime_config`] and [`inspect_n64_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct N64RuntimeConfigSnapshot {
    pub rsp_mode: String,
    pub rdp_mode: String,
    pub expansion_pak: bool,
    pub region: String,
    pub internal_scale: u8,
    pub vi_aa_divot: bool,
    pub vi_gamma: bool,
    pub widescreen_16x9: bool,
    pub controller_paks: [String; 4],
    pub rdram_resized: bool,
}

#[cfg(feature = "sys-n64")]
fn snapshot_n64_machine(n64: &N64Machine, rdram_resized: bool) -> N64RuntimeConfigSnapshot {
    let cfg = n64.config();
    let video = n64.video_options();
    N64RuntimeConfigSnapshot {
        rsp_mode: match cfg.rsp_mode {
            RspMode::Lle => String::from("lle"),
            RspMode::Hle => String::from("hle"),
        },
        rdp_mode: String::from(video.rdp_mode.as_str()),
        expansion_pak: cfg.expansion_pak,
        region: String::from(cfg.region.as_str()),
        internal_scale: video.internal_scale,
        vi_aa_divot: video.vi_aa_divot,
        vi_gamma: video.vi_gamma,
        widescreen_16x9: video.widescreen_16x9,
        controller_paks: cfg.controller_paks.map(|p| String::from(p.as_str())),
        rdram_resized,
    }
}

/// Inspects the active N64 runtime configuration of a concrete [`NativeMachine`].
/// Returns `None` when `machine` is not an [`N64Machine`] (or `sys-n64` is disabled).
#[must_use]
pub fn inspect_n64_runtime_config(machine: &dyn NativeMachine) -> Option<N64RuntimeConfigSnapshot> {
    #[cfg(feature = "sys-n64")]
    if let Some(n64) = machine.as_any().downcast_ref::<N64Machine>() {
        return Some(snapshot_n64_machine(n64, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies an [`N64RuntimeConfigUpdate`] to a live [`N64Machine`].
///
/// Returns `Ok(None)` when `machine` is not an [`N64Machine`] (or `sys-n64` is disabled),
/// `Ok(Some(snapshot))` after applying all validated fields, or `Err(NativeEngineError::Config)`
/// without mutating the machine if any parameter is invalid.
pub fn apply_n64_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &N64RuntimeConfigUpdate,
) -> Result<Option<N64RuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-n64")]
    if let Some(n64) = machine.as_any_mut().downcast_mut::<N64Machine>() {
        let parsed_rsp = match update.rsp_mode.as_deref() {
            None => None,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "lle" => Some(RspMode::Lle),
                "hle" => Some(RspMode::Hle),
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown N64 RSP mode '{raw}' (expected 'lle' or 'hle')"
                    )));
                }
            },
        };

        let parsed_rdp = match update.rdp_mode.as_deref() {
            None => None,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "webgpu-lle" | "lle" | "compute" => Some(N64RdpMode::WebGpuLle),
                "hle" => Some(N64RdpMode::Hle),
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown N64 RDP mode '{raw}' (expected 'webgpu-lle' or 'hle')"
                    )));
                }
            },
        };

        let parsed_region = match update.region.as_deref() {
            None => None,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "auto" => Some(N64Region::Auto),
                "ntsc" | "ntsc-u" | "ntsc-j" | "us" | "jp" | "60hz" => Some(N64Region::Ntsc),
                "pal" | "eu" | "europe" | "50hz" => Some(N64Region::Pal),
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown N64 region '{raw}' (expected 'auto', 'ntsc', or 'pal')"
                    )));
                }
            },
        };

        let mut parsed_paks: Vec<(u8, N64PakKind)> =
            Vec::with_capacity(update.controller_paks.len());
        for (port, raw_pak) in &update.controller_paks {
            if *port >= 4 {
                return Err(NativeEngineError::Config(format!(
                    "invalid N64 controller port '{port}' (expected 0..=3)"
                )));
            }
            let kind = match raw_pak.trim().to_ascii_lowercase().as_str() {
                "none" | "empty" => N64PakKind::None,
                "mempak" | "cpak" | "controller-pak" => N64PakKind::Mempak,
                "rumble" | "rumble-pak" => N64PakKind::Rumble,
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown N64 controller pak '{raw_pak}' (expected 'none', 'mempak', or 'rumble')"
                    )));
                }
            };
            parsed_paks.push((*port, kind));
        }

        if let Some(region) = parsed_region {
            n64.set_region(region);
        }
        if let Some(rsp) = parsed_rsp {
            n64.set_rsp_mode(rsp);
        }

        let mut rdram_resized = false;
        if let Some(enabled) = update.expansion_pak {
            if n64.config().expansion_pak != enabled {
                rdram_resized = true;
            }
            n64.set_expansion_pak(enabled);
        }

        let mut video = n64.video_options();
        let mut video_changed = false;
        if let Some(rdp) = parsed_rdp {
            video.rdp_mode = rdp;
            video_changed = true;
        }
        if let Some(scale) = update.internal_scale {
            video.internal_scale = scale.clamp(1, 4);
            video_changed = true;
        }
        if let Some(aa) = update.vi_aa_divot {
            video.vi_aa_divot = aa;
            video_changed = true;
        }
        if let Some(gamma) = update.vi_gamma {
            video.vi_gamma = gamma;
            video_changed = true;
        }
        if let Some(wide) = update.widescreen_16x9 {
            video.widescreen_16x9 = wide;
            video_changed = true;
        }
        if video_changed {
            n64.set_video_options(video);
        }

        for (port, kind) in parsed_paks {
            n64.set_controller_pak(port, kind);
        }

        return Ok(Some(snapshot_n64_machine(n64, rdram_resized)));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Runtime configuration patch applied to a live `SystemId::Dc` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DcRuntimeConfigUpdate {
    pub region: Option<String>,
    pub cable: Option<String>,
    pub internal_scale: Option<u8>,
    pub oit_enabled: Option<bool>,
    pub modifier_volumes: Option<bool>,
    pub widescreen_16x9: Option<bool>,
    pub show_vmu_lcd: Option<bool>,
    /// Ordered `(port_0_to_3, slot_slug)` updates for Maple Bus sub-slot accessories.
    pub maple_ports: Vec<(u8, String)>,
}

impl DcRuntimeConfigUpdate {
    /// Returns `true` when no Dreamcast runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.region.is_none()
            && self.cable.is_none()
            && self.internal_scale.is_none()
            && self.oit_enabled.is_none()
            && self.modifier_volumes.is_none()
            && self.widescreen_16x9.is_none()
            && self.show_vmu_lcd.is_none()
            && self.maple_ports.is_empty()
    }
}

/// Snapshot of live `SystemId::Dc` runtime configuration returned by
/// [`apply_dc_runtime_config`] and [`inspect_dc_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DcRuntimeConfigSnapshot {
    pub region: String,
    pub cable: String,
    pub internal_scale: u8,
    pub oit_enabled: bool,
    pub modifier_volumes: bool,
    pub widescreen_16x9: bool,
    pub show_vmu_lcd: bool,
    pub maple_ports: [String; 4],
    pub timing_changed: bool,
}

#[cfg(feature = "sys-dc")]
fn snapshot_dc_machine(dc: &DcMachine, timing_changed: bool) -> DcRuntimeConfigSnapshot {
    let cfg = dc.config();
    let video = dc.video_options();
    DcRuntimeConfigSnapshot {
        region: String::from(cfg.region.as_str()),
        cable: String::from(cfg.cable.as_str()),
        internal_scale: video.internal_scale,
        oit_enabled: video.oit_enabled,
        modifier_volumes: video.modifier_volumes,
        widescreen_16x9: video.widescreen_16x9,
        show_vmu_lcd: video.show_vmu_lcd,
        maple_ports: cfg.maple_ports.map(|p| String::from(p.as_str())),
        timing_changed,
    }
}

/// Inspects the active Dreamcast runtime configuration of a concrete [`NativeMachine`].
/// Returns `None` when `machine` is not a [`DcMachine`] (or `sys-dc` is disabled).
#[must_use]
pub fn inspect_dc_runtime_config(machine: &dyn NativeMachine) -> Option<DcRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-dc")]
    if let Some(dc) = machine.as_any().downcast_ref::<DcMachine>() {
        return Some(snapshot_dc_machine(dc, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies a [`DcRuntimeConfigUpdate`] to a live [`DcMachine`].
///
/// Returns `Ok(None)` when `machine` is not a [`DcMachine`] (or `sys-dc` is disabled),
/// `Ok(Some(snapshot))` after applying all validated fields, or `Err(NativeEngineError::Config)`
/// without mutating the machine if any parameter is invalid.
pub fn apply_dc_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &DcRuntimeConfigUpdate,
) -> Result<Option<DcRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-dc")]
    if let Some(dc) = machine.as_any_mut().downcast_mut::<DcMachine>() {
        let parsed_region = match update.region.as_deref() {
            None => None,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "auto" => Some(DcRegion::Auto),
                "ntsc-u" | "ntsc" | "us" | "usa" => Some(DcRegion::NtscU),
                "ntsc-j" | "jp" | "japan" => Some(DcRegion::NtscJ),
                "pal" | "eu" | "europe" => Some(DcRegion::Pal),
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown Dreamcast region '{raw}' (expected 'auto', 'ntsc-u', 'ntsc-j', or 'pal')"
                    )));
                }
            },
        };

        let parsed_cable = match update.cable.as_deref() {
            None => None,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "vga" => Some(DcCableKind::Vga),
                "rgb" | "scart" => Some(DcCableKind::Rgb),
                "composite" | "cvbs" | "ntsc" | "pal" => Some(DcCableKind::Composite),
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown Dreamcast cable '{raw}' (expected 'vga', 'rgb', or 'composite')"
                    )));
                }
            },
        };

        let mut parsed_ports: Vec<(u8, DcMapleSlotKind)> =
            Vec::with_capacity(update.maple_ports.len());
        for (port, raw_slot) in &update.maple_ports {
            if *port >= 4 {
                return Err(NativeEngineError::Config(format!(
                    "invalid Dreamcast Maple port '{port}' (expected 0..=3)"
                )));
            }
            let kind = match raw_slot.trim().to_ascii_lowercase().as_str() {
                "vmu-rumble" | "vmu+rumble" | "vmu_rumble" | "both" => DcMapleSlotKind::VmuRumble,
                "vmu-only" | "vmu" | "vmu_only" => DcMapleSlotKind::VmuOnly,
                "rumble-only" | "rumble" | "rumble_only" | "purupuru" | "jumppack" => {
                    DcMapleSlotKind::RumbleOnly
                }
                "none" | "empty" => DcMapleSlotKind::None,
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown Dreamcast Maple slot '{raw_slot}' (expected 'vmu-rumble', 'vmu-only', 'rumble-only', or 'none')"
                    )));
                }
            };
            parsed_ports.push((*port, kind));
        }

        let prev_region = dc.config().region;
        let prev_cable = dc.config().cable;

        if let Some(region) = parsed_region {
            dc.set_region(region);
        }
        if let Some(cable) = parsed_cable {
            dc.set_cable(cable);
        }

        let mut video = dc.video_options();
        let mut video_changed = false;
        if let Some(scale) = update.internal_scale {
            video.internal_scale = scale.clamp(1, 4);
            video_changed = true;
        }
        if let Some(oit) = update.oit_enabled {
            video.oit_enabled = oit;
            video_changed = true;
        }
        if let Some(mv) = update.modifier_volumes {
            video.modifier_volumes = mv;
            video_changed = true;
        }
        if let Some(wide) = update.widescreen_16x9 {
            video.widescreen_16x9 = wide;
            video_changed = true;
        }
        if let Some(vmu_lcd) = update.show_vmu_lcd {
            video.show_vmu_lcd = vmu_lcd;
            video_changed = true;
        }
        if video_changed {
            dc.set_video_options(video);
        }

        for (port, kind) in parsed_ports {
            dc.set_maple_port(port, kind);
        }

        let timing_changed = dc.config().region != prev_region || dc.config().cable != prev_cable;
        return Ok(Some(snapshot_dc_machine(dc, timing_changed)));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Runtime configuration patch applied to a live `SystemId::Saturn` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SaturnRuntimeConfigUpdate {
    pub region: Option<String>,
    pub cart_slot: Option<String>,
    pub pad_mode: Option<String>,
    pub internal_scale: Option<u8>,
    pub mesh_smooth_alpha: Option<bool>,
    pub deinterlace_bob: Option<bool>,
    pub use_wasm_jit: Option<bool>,
}

impl SaturnRuntimeConfigUpdate {
    /// Returns `true` when no Saturn runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.region.is_none()
            && self.cart_slot.is_none()
            && self.pad_mode.is_none()
            && self.internal_scale.is_none()
            && self.mesh_smooth_alpha.is_none()
            && self.deinterlace_bob.is_none()
            && self.use_wasm_jit.is_none()
    }
}

/// Snapshot of live `SystemId::Saturn` runtime configuration returned by
/// [`apply_saturn_runtime_config`] and [`inspect_saturn_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SaturnRuntimeConfigSnapshot {
    pub region: String,
    pub cart_slot: String,
    pub pad_mode: String,
    pub internal_scale: u8,
    pub mesh_smooth_alpha: bool,
    pub deinterlace: String,
    pub deinterlace_bob: bool,
    pub use_wasm_jit: bool,
    pub recommended_rewind_stride: u8,
    pub clear_rewind: bool,
}

#[cfg(feature = "sys-saturn")]
fn snapshot_saturn_machine(
    saturn: &SaturnMachine,
    clear_rewind: bool,
) -> SaturnRuntimeConfigSnapshot {
    let cfg = saturn.config();
    let video = saturn.video_options();
    SaturnRuntimeConfigSnapshot {
        region: String::from(cfg.region.as_str()),
        cart_slot: String::from(cfg.cart_slot.as_str()),
        pad_mode: String::from(cfg.pad_mode.as_str()),
        internal_scale: video.internal_scale,
        mesh_smooth_alpha: video.mesh_smooth_alpha,
        deinterlace: String::from(if video.deinterlace_bob {
            "bob"
        } else {
            "weave"
        }),
        deinterlace_bob: video.deinterlace_bob,
        use_wasm_jit: cfg.use_wasm_jit,
        recommended_rewind_stride: cfg.cart_slot.recommended_rewind_stride(),
        clear_rewind,
    }
}

/// Inspects the active Sega Saturn runtime configuration of a concrete [`NativeMachine`].
/// Returns `None` when `machine` is not a [`SaturnMachine`] (or `sys-saturn` is disabled).
#[must_use]
pub fn inspect_saturn_runtime_config(
    machine: &dyn NativeMachine,
) -> Option<SaturnRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-saturn")]
    if let Some(saturn) = machine.as_any().downcast_ref::<SaturnMachine>() {
        return Some(snapshot_saturn_machine(saturn, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies a [`SaturnRuntimeConfigUpdate`] to a live [`SaturnMachine`].
///
/// Returns `Ok(None)` when `machine` is not a [`SaturnMachine`] (or `sys-saturn` is disabled),
/// `Ok(Some(snapshot))` after applying all validated fields, or `Err(NativeEngineError::Config)`
/// without mutating the machine if any parameter is invalid.
pub fn apply_saturn_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &SaturnRuntimeConfigUpdate,
) -> Result<Option<SaturnRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-saturn")]
    if let Some(saturn) = machine.as_any_mut().downcast_mut::<SaturnMachine>() {
        let parsed_region = match update.region.as_deref() {
            None => None,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "auto" => Some(SaturnRegion::Auto),
                "ntsc-j" | "ntsc_j" | "jp" | "jpn" | "japan" => Some(SaturnRegion::NtscJ),
                "ntsc-u" | "ntsc_u" | "ntsc" | "us" | "usa" => Some(SaturnRegion::NtscU),
                "pal" | "eu" | "eur" | "europe" => Some(SaturnRegion::Pal),
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown Saturn region '{raw}' (expected 'auto', 'ntsc-j', 'ntsc-u', or 'pal')"
                    )));
                }
            },
        };

        let parsed_cart = match update.cart_slot.as_deref() {
            None => None,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "auto" => Some(SaturnCartSlot::Auto),
                "none" | "empty" => Some(SaturnCartSlot::None),
                "ram-1m" | "ram1m" | "1m" | "1mb" => Some(SaturnCartSlot::Ram1M),
                "ram-4m" | "ram4m" | "4m" | "4mb" => Some(SaturnCartSlot::Ram4M),
                "bup-512k" | "bup512k" | "512k" => Some(SaturnCartSlot::Bup512K),
                "bup-4m" | "bup4m" => Some(SaturnCartSlot::Bup4M),
                "rom" => Some(SaturnCartSlot::Rom),
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown Saturn cartridge slot '{raw}' (expected 'auto', 'none', 'ram-1m', 'ram-4m', 'bup-512k', 'bup-4m', or 'rom')"
                    )));
                }
            },
        };

        let parsed_pad = match update.pad_mode.as_deref() {
            None => None,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "standard-6btn" | "standard" | "6btn" | "6button" | "6-button" | "digital" => {
                    Some(SaturnPadMode::Standard6Btn)
                }
                "3d-pad" | "3dpad" | "3d" | "analog" => Some(SaturnPadMode::Pad3D),
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown Saturn pad mode '{raw}' (expected 'standard-6btn' or '3d-pad')"
                    )));
                }
            },
        };

        let prev_region = saturn.config().region;
        let prev_cart = saturn.config().cart_slot;

        if let Some(region) = parsed_region {
            saturn.set_region(region);
        }
        if let Some(cart) = parsed_cart {
            saturn.set_cart_slot(cart);
        }
        if let Some(pad) = parsed_pad {
            saturn.set_pad_mode(pad);
        }
        if let Some(use_wasm_jit) = update.use_wasm_jit {
            saturn.set_use_wasm_jit(use_wasm_jit);
        }

        let mut video = saturn.video_options();
        let mut video_changed = false;
        if let Some(scale) = update.internal_scale {
            video.internal_scale = scale.clamp(1, 4);
            video_changed = true;
        }
        if let Some(mesh) = update.mesh_smooth_alpha {
            video.mesh_smooth_alpha = mesh;
            video_changed = true;
        }
        if let Some(bob) = update.deinterlace_bob {
            video.deinterlace_bob = bob;
            video_changed = true;
        }
        if video_changed {
            saturn.set_video_options(video);
        }

        let clear_rewind =
            saturn.config().region != prev_region || saturn.config().cart_slot != prev_cart;
        return Ok(Some(snapshot_saturn_machine(saturn, clear_rewind)));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Runtime configuration patch applied to a live `SystemId::Sega32x` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sega32xRuntimeConfigUpdate {
    pub region: Option<String>,
    pub pad_mode: Option<String>,
    pub composite_blend: Option<bool>,
    pub use_wasm_jit: Option<bool>,
}

impl Sega32xRuntimeConfigUpdate {
    /// Returns `true` when no Sega 32X runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.region.is_none()
            && self.pad_mode.is_none()
            && self.composite_blend.is_none()
            && self.use_wasm_jit.is_none()
    }
}

/// Snapshot of live `SystemId::Sega32x` runtime configuration returned by
/// [`apply_sega32x_runtime_config`] and [`inspect_sega32x_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Sega32xRuntimeConfigSnapshot {
    pub region: String,
    pub pad_mode: String,
    pub composite_blend: bool,
    pub use_wasm_jit: bool,
    pub timing_changed: bool,
}

#[cfg(feature = "sys-32x")]
fn snapshot_sega32x_machine(
    m32x: &Sega32xMachine,
    timing_changed: bool,
) -> Sega32xRuntimeConfigSnapshot {
    let cfg = m32x.config();
    Sega32xRuntimeConfigSnapshot {
        region: String::from(sega32x_region_slug(cfg.region)),
        pad_mode: String::from(if cfg.pad_mode.is_six_button() {
            "6button"
        } else {
            "3button"
        }),
        composite_blend: cfg.video_options.composite_blend,
        use_wasm_jit: cfg.use_wasm_jit,
        timing_changed,
    }
}

/// Inspects the active Sega 32X runtime configuration of a concrete [`NativeMachine`].
/// Returns `None` when `machine` is not a [`Sega32xMachine`] (or `sys-32x` is disabled).
#[must_use]
pub fn inspect_sega32x_runtime_config(
    machine: &dyn NativeMachine,
) -> Option<Sega32xRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-32x")]
    if let Some(m32x) = machine.as_any().downcast_ref::<Sega32xMachine>() {
        return Some(snapshot_sega32x_machine(m32x, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies a [`Sega32xRuntimeConfigUpdate`] to a live [`Sega32xMachine`].
///
/// Returns `Ok(None)` when `machine` is not a [`Sega32xMachine`] (or `sys-32x` is disabled),
/// `Ok(Some(snapshot))` after applying all validated fields, or `Err(NativeEngineError::Config)`
/// without mutating the machine if any parameter is invalid.
pub fn apply_sega32x_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &Sega32xRuntimeConfigUpdate,
) -> Result<Option<Sega32xRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-32x")]
    if let Some(m32x) = machine.as_any_mut().downcast_mut::<Sega32xMachine>() {
        let parsed_region = match update.region.as_deref() {
            None => None,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "auto" | "0" => Some(Sega32xRegion::Auto),
                "ntsc-u" | "ntsc_u" | "ntsc" | "usa" | "us" | "u" | "1" => {
                    Some(Sega32xRegion::NtscU)
                }
                "ntsc-j" | "ntsc_j" | "jpn" | "jp" | "japan" | "j" | "2" => {
                    Some(Sega32xRegion::NtscJ)
                }
                "pal" | "eur" | "eu" | "europe" | "e" | "3" => Some(Sega32xRegion::Pal),
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown Sega 32X region '{raw}' (expected 'auto', 'ntsc-u', 'ntsc-j', or 'pal')"
                    )));
                }
            },
        };

        let parsed_six_button = match update.pad_mode.as_deref() {
            None => None,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "6button" | "6-button" | "6btn" | "6" => Some(true),
                "3button" | "3-button" | "3btn" | "3" => Some(false),
                _ => {
                    return Err(NativeEngineError::Config(format!(
                        "unknown Sega 32X pad mode '{raw}' (expected '3button' or '6button')"
                    )));
                }
            },
        };

        let mut timing_changed = false;
        if let Some(region) = parsed_region {
            timing_changed = m32x.set_region(region);
        }
        if let Some(six_button) = parsed_six_button {
            m32x.set_pad_mode(six_button);
        }
        if let Some(composite_blend) = update.composite_blend {
            m32x.set_video_options(Sega32xVideoOptions { composite_blend });
        }
        if let Some(use_wasm_jit) = update.use_wasm_jit {
            m32x.set_use_wasm_jit(use_wasm_jit);
        }

        return Ok(Some(snapshot_sega32x_machine(m32x, timing_changed)));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Runtime configuration patch applied to a live `SystemId::NeoGeo` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NeoGeoRuntimeConfigUpdate {
    pub machine_mode: Option<String>,
    pub region: Option<String>,
    pub crop_overscan: Option<bool>,
    pub sprite_limit: Option<bool>,
    pub bios_mode: Option<String>,
    pub dip_switches: Option<u8>,
}

impl NeoGeoRuntimeConfigUpdate {
    /// Returns `true` when no Neo Geo runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.machine_mode.is_none()
            && self.region.is_none()
            && self.crop_overscan.is_none()
            && self.sprite_limit.is_none()
            && self.bios_mode.is_none()
            && self.dip_switches.is_none()
    }
}

/// Snapshot of live `SystemId::NeoGeo` runtime configuration returned by
/// [`apply_neogeo_runtime_config`] and [`inspect_neogeo_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NeoGeoRuntimeConfigSnapshot {
    pub machine_mode: String,
    pub region: String,
    pub crop_overscan: bool,
    pub sprite_limit: bool,
    pub bios_mode: String,
    pub dip_switches: u8,
    pub output_width: u16,
    pub output_height: u16,
    pub clear_rewind: bool,
    pub dimensions_changed: bool,
}

#[cfg(feature = "sys-neogeo")]
fn snapshot_neogeo_machine(
    neogeo: &NeoGeoMachine,
    clear_rewind: bool,
    dimensions_changed: bool,
) -> NeoGeoRuntimeConfigSnapshot {
    let cfg = neogeo.config();
    NeoGeoRuntimeConfigSnapshot {
        machine_mode: String::from(cfg.machine_mode.as_str()),
        region: String::from(cfg.region.as_str()),
        crop_overscan: cfg.crop_overscan,
        sprite_limit: cfg.sprite_limit,
        bios_mode: String::from(cfg.bios_mode.as_str()),
        dip_switches: cfg.dip_switches,
        output_width: cfg.output_width(),
        output_height: wasmulator_neogeo::NEOGEO_DISPLAY_HEIGHT,
        clear_rewind,
        dimensions_changed,
    }
}

#[cfg(feature = "sys-neogeo")]
fn parse_neogeo_machine_mode_strict(raw: &str) -> Result<NeoGeoMachineMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "aes" | "home" | "console" | "0" => Ok(NeoGeoMachineMode::Aes),
        "mvs" | "arcade" | "cabinet" | "1" => Ok(NeoGeoMachineMode::Mvs),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Neo Geo machine mode '{raw}' (expected 'aes' or 'mvs')"
        ))),
    }
}

#[cfg(feature = "sys-neogeo")]
fn parse_neogeo_region_strict(raw: &str) -> Result<NeoGeoRegion, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "us" | "usa" | "ntsc-u" | "ntsc_u" | "ntsc" | "1" => Ok(NeoGeoRegion::Us),
        "jp" | "jpn" | "japan" | "ntsc-j" | "ntsc_j" | "0" => Ok(NeoGeoRegion::Jp),
        "eu" | "eur" | "europe" | "pal" | "2" => Ok(NeoGeoRegion::Eu),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Neo Geo region '{raw}' (expected 'us', 'jp', or 'eu')"
        ))),
    }
}

#[cfg(feature = "sys-neogeo")]
fn parse_neogeo_bios_mode_strict(raw: &str) -> Result<NeoGeoBiosMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" | "0" => Ok(NeoGeoBiosMode::Auto),
        "hle" | "1" => Ok(NeoGeoBiosMode::Hle),
        "bios" | "byo" | "2" => Ok(NeoGeoBiosMode::Bios),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Neo Geo BIOS mode '{raw}' (expected 'auto', 'hle', or 'bios')"
        ))),
    }
}

/// Inspects the active SNK Neo Geo runtime configuration of a concrete [`NativeMachine`].
/// Returns `None` when `machine` is not a [`NeoGeoMachine`] (or `sys-neogeo` is disabled).
#[must_use]
pub fn inspect_neogeo_runtime_config(
    machine: &dyn NativeMachine,
) -> Option<NeoGeoRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-neogeo")]
    if let Some(neogeo) = machine.as_any().downcast_ref::<NeoGeoMachine>() {
        return Some(snapshot_neogeo_machine(neogeo, false, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies a [`NeoGeoRuntimeConfigUpdate`] to a live [`NeoGeoMachine`].
///
/// Returns `Ok(None)` when `machine` is not a [`NeoGeoMachine`] (or `sys-neogeo` is disabled),
/// `Ok(Some(snapshot))` after applying all validated fields, or `Err(NativeEngineError::Config)`
/// without mutating the machine if any parameter is invalid.
pub fn apply_neogeo_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &NeoGeoRuntimeConfigUpdate,
) -> Result<Option<NeoGeoRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-neogeo")]
    if let Some(neogeo) = machine.as_any_mut().downcast_mut::<NeoGeoMachine>() {
        let parsed_mode = match update.machine_mode.as_deref() {
            None => None,
            Some(raw) => Some(parse_neogeo_machine_mode_strict(raw)?),
        };
        let parsed_region = match update.region.as_deref() {
            None => None,
            Some(raw) => Some(parse_neogeo_region_strict(raw)?),
        };
        let parsed_bios = match update.bios_mode.as_deref() {
            None => None,
            Some(raw) => Some(parse_neogeo_bios_mode_strict(raw)?),
        };

        let prev = neogeo.config();
        let next = NeoGeoConfig {
            machine_mode: parsed_mode.unwrap_or(prev.machine_mode),
            region: parsed_region.unwrap_or(prev.region),
            crop_overscan: update.crop_overscan.unwrap_or(prev.crop_overscan),
            sprite_limit: update.sprite_limit.unwrap_or(prev.sprite_limit),
            bios_mode: parsed_bios.unwrap_or(prev.bios_mode),
            dip_switches: update.dip_switches.unwrap_or(prev.dip_switches),
        };
        let dimensions_changed = prev.crop_overscan != next.crop_overscan;
        let clear_rewind = neogeo.set_config(next);
        return Ok(Some(snapshot_neogeo_machine(
            neogeo,
            clear_rewind,
            dimensions_changed,
        )));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Clears optional local BYO `"neogeo-bios"` on a live [`NeoGeoMachine`], reverting cleanly to
/// Clean-Room HLE BIOS. Returns `Ok(true)` if cleared, `Ok(false)` if not a Neo Geo machine.
pub fn clear_neogeo_firmware(
    machine: &mut dyn NativeMachine,
    slot_id: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-neogeo")]
    if let Some(neogeo) = machine.as_any_mut().downcast_mut::<NeoGeoMachine>() {
        neogeo.clear_firmware(slot_id)?;
        return Ok(true);
    }
    let _ = (machine, slot_id);
    Ok(false)
}

/// Runtime configuration patch applied to a live `SystemId::Cps` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpsRuntimeConfigUpdate {
    pub board: Option<String>,
    pub rotation: Option<String>,
    pub tate_rotate_controls: Option<bool>,
    pub players: Option<u8>,
    pub region: Option<String>,
    pub qsound_echo: Option<bool>,
    pub dip_a: Option<u8>,
    pub dip_b: Option<u8>,
    pub dip_c: Option<u8>,
}

impl CpsRuntimeConfigUpdate {
    /// Returns `true` when no CPS runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.board.is_none()
            && self.rotation.is_none()
            && self.tate_rotate_controls.is_none()
            && self.players.is_none()
            && self.region.is_none()
            && self.qsound_echo.is_none()
            && self.dip_a.is_none()
            && self.dip_b.is_none()
            && self.dip_c.is_none()
    }
}

/// Snapshot of live `SystemId::Cps` runtime configuration returned by
/// [`apply_cps_runtime_config`] and [`inspect_cps_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CpsRuntimeConfigSnapshot {
    pub board: String,
    pub effective_board: String,
    pub rotation: String,
    pub tate_rotate_controls: bool,
    pub players: u8,
    pub region: String,
    pub qsound_echo: bool,
    pub dip_a: u8,
    pub dip_b: u8,
    pub dip_c: u8,
    pub output_width: u16,
    pub output_height: u16,
    pub clear_rewind: bool,
    pub dimensions_changed: bool,
}

#[cfg(feature = "sys-cps")]
fn snapshot_cps_machine(
    cps: &CpsMachine,
    clear_rewind: bool,
    dimensions_changed: bool,
) -> CpsRuntimeConfigSnapshot {
    let cfg = cps.config();
    let (output_width, output_height) = cfg.rotation.output_dimensions();
    CpsRuntimeConfigSnapshot {
        board: String::from(cfg.board.as_str()),
        effective_board: String::from(cps.effective_board().as_str()),
        rotation: String::from(cfg.rotation.as_str()),
        tate_rotate_controls: cfg.tate_rotate_controls,
        players: cfg.players,
        region: String::from(cfg.region.as_str()),
        qsound_echo: cfg.qsound_echo,
        dip_a: cfg.dip_a,
        dip_b: cfg.dip_b,
        dip_c: cfg.dip_c,
        output_width,
        output_height,
        clear_rewind,
        dimensions_changed,
    }
}

#[cfg(feature = "sys-cps")]
fn parse_cps_board_strict(raw: &str) -> Result<CpsBoardProfile, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(CpsBoardProfile::Auto),
        "cps1" | "cps-1" => Ok(CpsBoardProfile::Cps1),
        "cps1-qsound" | "cps1_qsound" | "cps1qsound" | "qsound" => Ok(CpsBoardProfile::Cps1Qsound),
        "cps2" | "cps-2" => Ok(CpsBoardProfile::Cps2),
        _ => Err(NativeEngineError::Config(format!(
            "unknown CPS board profile '{raw}' (expected 'auto', 'cps1', 'cps1-qsound', or 'cps2')"
        ))),
    }
}

#[cfg(feature = "sys-cps")]
fn parse_cps_rotation_strict(raw: &str) -> Result<CpsRotation, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "normal" | "0" | "landscape" => Ok(CpsRotation::Normal),
        "tate-cw" | "tate_cw" | "cw" | "90" => Ok(CpsRotation::TateCw),
        "tate-ccw" | "tate_ccw" | "ccw" | "270" => Ok(CpsRotation::TateCcw),
        _ => Err(NativeEngineError::Config(format!(
            "unknown CPS rotation '{raw}' (expected 'normal', 'tate-cw', or 'tate-ccw')"
        ))),
    }
}

#[cfg(feature = "sys-cps")]
fn parse_cps_region_strict(raw: &str) -> Result<CpsRegion, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "us" | "usa" | "ntsc-u" | "ntsc_u" | "ntsc" => Ok(CpsRegion::Us),
        "jp" | "jpn" | "japan" | "ntsc-j" | "ntsc_j" => Ok(CpsRegion::Jp),
        "eu" | "eur" | "europe" | "pal" => Ok(CpsRegion::Eu),
        _ => Err(NativeEngineError::Config(format!(
            "unknown CPS region '{raw}' (expected 'us', 'jp', or 'eu')"
        ))),
    }
}

/// Inspects the active Capcom CPS-1 / CPS-2 runtime configuration of a concrete [`NativeMachine`].
/// Returns `None` when `machine` is not a [`CpsMachine`] (or `sys-cps` is disabled).
#[must_use]
pub fn inspect_cps_runtime_config(machine: &dyn NativeMachine) -> Option<CpsRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-cps")]
    if let Some(cps) = machine.as_any().downcast_ref::<CpsMachine>() {
        return Some(snapshot_cps_machine(cps, false, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies a [`CpsRuntimeConfigUpdate`] to a live [`CpsMachine`].
///
/// Returns `Ok(None)` when `machine` is not a [`CpsMachine`] (or `sys-cps` is disabled),
/// `Ok(Some(snapshot))` after applying all validated fields, or `Err(NativeEngineError::Config)`
/// without mutating the machine if any parameter is invalid.
pub fn apply_cps_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &CpsRuntimeConfigUpdate,
) -> Result<Option<CpsRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-cps")]
    if let Some(cps) = machine.as_any_mut().downcast_mut::<CpsMachine>() {
        let parsed_board = match update.board.as_deref() {
            None => None,
            Some(raw) => Some(parse_cps_board_strict(raw)?),
        };
        let parsed_rotation = match update.rotation.as_deref() {
            None => None,
            Some(raw) => Some(parse_cps_rotation_strict(raw)?),
        };
        let parsed_region = match update.region.as_deref() {
            None => None,
            Some(raw) => Some(parse_cps_region_strict(raw)?),
        };
        let parsed_players = match update.players {
            None => None,
            Some(2) => Some(2),
            Some(4) => Some(4),
            Some(other) => {
                return Err(NativeEngineError::Config(format!(
                    "invalid CPS player count '{other}' (expected 2 or 4)"
                )));
            }
        };

        let prev = cps.config();
        let next = CpsConfig {
            board: parsed_board.unwrap_or(prev.board),
            rotation: parsed_rotation.unwrap_or(prev.rotation),
            tate_rotate_controls: update
                .tate_rotate_controls
                .unwrap_or(prev.tate_rotate_controls),
            players: parsed_players.unwrap_or(prev.players),
            region: parsed_region.unwrap_or(prev.region),
            qsound_echo: update.qsound_echo.unwrap_or(prev.qsound_echo),
            dip_a: update.dip_a.unwrap_or(prev.dip_a),
            dip_b: update.dip_b.unwrap_or(prev.dip_b),
            dip_c: update.dip_c.unwrap_or(prev.dip_c),
        };
        let dimensions_changed = prev.rotation.output_dimensions()
            != next.rotation.output_dimensions()
            || prev.rotation != next.rotation;
        let clear_rewind = cps.set_config(next);
        return Ok(Some(snapshot_cps_machine(
            cps,
            clear_rewind,
            dimensions_changed,
        )));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Runtime configuration patch applied to a live `SystemId::Ws` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WsRuntimeConfigUpdate {
    pub model: Option<String>,
    pub orientation: Option<String>,
    pub auto_rotate_controls: Option<bool>,
    pub lcd_color_correction: Option<bool>,
    pub lcd_persistence: Option<bool>,
    pub mono_palette: Option<String>,
}

impl WsRuntimeConfigUpdate {
    /// Returns `true` when no WonderSwan runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.orientation.is_none()
            && self.auto_rotate_controls.is_none()
            && self.lcd_color_correction.is_none()
            && self.lcd_persistence.is_none()
            && self.mono_palette.is_none()
    }
}

/// Snapshot of live `SystemId::Ws` runtime configuration returned by
/// [`apply_ws_runtime_config`] and [`inspect_ws_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WsRuntimeConfigSnapshot {
    pub model: String,
    pub effective_model: String,
    pub orientation: String,
    pub effective_vertical: bool,
    pub auto_rotate_controls: bool,
    pub lcd_color_correction: bool,
    pub lcd_persistence: bool,
    pub mono_palette: String,
    pub output_width: u16,
    pub output_height: u16,
    pub clear_rewind: bool,
    pub dimensions_changed: bool,
}

#[cfg(feature = "sys-ws")]
fn snapshot_ws_machine(
    ws: &WsMachine,
    clear_rewind: bool,
    dimensions_changed: bool,
) -> WsRuntimeConfigSnapshot {
    let cfg = ws.config();
    let effective_vertical = ws.effective_vertical();
    let (output_width, output_height) = if effective_vertical {
        (
            wasmulator_ws::WS_TATE_DISPLAY_WIDTH,
            wasmulator_ws::WS_TATE_DISPLAY_HEIGHT,
        )
    } else {
        (
            wasmulator_ws::WS_DISPLAY_WIDTH,
            wasmulator_ws::WS_DISPLAY_HEIGHT,
        )
    };
    WsRuntimeConfigSnapshot {
        model: String::from(cfg.model.as_str()),
        effective_model: String::from(ws.effective_model().as_str()),
        orientation: String::from(cfg.orientation.as_str()),
        effective_vertical,
        auto_rotate_controls: cfg.auto_rotate_controls,
        lcd_color_correction: cfg.lcd_color_correction,
        lcd_persistence: cfg.lcd_persistence,
        mono_palette: String::from(cfg.mono_palette.as_str()),
        output_width,
        output_height,
        clear_rewind,
        dimensions_changed,
    }
}

#[cfg(feature = "sys-ws")]
fn parse_ws_model_strict(raw: &str) -> Result<WsModel, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(WsModel::Auto),
        "mono" | "ws" => Ok(WsModel::Mono),
        "color" | "wsc" => Ok(WsModel::Color),
        "swancrystal" | "swan-crystal" | "crystal" | "sc" => Ok(WsModel::SwanCrystal),
        _ => Err(NativeEngineError::Config(format!(
            "unknown WonderSwan model '{raw}' (expected 'auto', 'mono', 'color', or 'swancrystal')"
        ))),
    }
}

#[cfg(feature = "sys-ws")]
fn parse_ws_orientation_strict(raw: &str) -> Result<WsOrientation, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(WsOrientation::Auto),
        "horizontal" | "horiz" | "landscape" => Ok(WsOrientation::Horizontal),
        "vertical" | "vert" | "tate" | "portrait" => Ok(WsOrientation::Vertical),
        _ => Err(NativeEngineError::Config(format!(
            "unknown WonderSwan orientation '{raw}' (expected 'auto', 'horizontal', or 'vertical')"
        ))),
    }
}

#[cfg(feature = "sys-ws")]
fn parse_ws_mono_palette_strict(raw: &str) -> Result<WsMonoPalette, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "classic" | "green" => Ok(WsMonoPalette::Classic),
        "grayscale" | "greyscale" | "gray" | "grey" => Ok(WsMonoPalette::Grayscale),
        "amber" => Ok(WsMonoPalette::Amber),
        _ => Err(NativeEngineError::Config(format!(
            "unknown WonderSwan mono palette '{raw}' (expected 'classic', 'grayscale', or 'amber')"
        ))),
    }
}

/// Inspects the active Bandai WonderSwan / Color runtime configuration of a concrete [`NativeMachine`].
/// Returns `None` when `machine` is not a [`WsMachine`] (or `sys-ws` is disabled).
#[must_use]
pub fn inspect_ws_runtime_config(machine: &dyn NativeMachine) -> Option<WsRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-ws")]
    if let Some(ws) = machine.as_any().downcast_ref::<WsMachine>() {
        return Some(snapshot_ws_machine(ws, false, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies a [`WsRuntimeConfigUpdate`] to a live [`WsMachine`].
///
/// Returns `Ok(None)` when `machine` is not a [`WsMachine`] (or `sys-ws` is disabled),
/// `Ok(Some(snapshot))` after applying all validated fields, or `Err(NativeEngineError::Config)`
/// without mutating the machine if any parameter is invalid.
pub fn apply_ws_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &WsRuntimeConfigUpdate,
) -> Result<Option<WsRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-ws")]
    if let Some(ws) = machine.as_any_mut().downcast_mut::<WsMachine>() {
        let parsed_model = match update.model.as_deref() {
            None => None,
            Some(raw) => Some(parse_ws_model_strict(raw)?),
        };
        let parsed_orientation = match update.orientation.as_deref() {
            None => None,
            Some(raw) => Some(parse_ws_orientation_strict(raw)?),
        };
        let parsed_mono_palette = match update.mono_palette.as_deref() {
            None => None,
            Some(raw) => Some(parse_ws_mono_palette_strict(raw)?),
        };

        let prev = ws.config();
        let prev_vert = ws.effective_vertical();
        let next = WsConfig {
            model: parsed_model.unwrap_or(prev.model),
            orientation: parsed_orientation.unwrap_or(prev.orientation),
            auto_rotate_controls: update
                .auto_rotate_controls
                .unwrap_or(prev.auto_rotate_controls),
            lcd_color_correction: update
                .lcd_color_correction
                .unwrap_or(prev.lcd_color_correction),
            lcd_persistence: update.lcd_persistence.unwrap_or(prev.lcd_persistence),
            mono_palette: parsed_mono_palette.unwrap_or(prev.mono_palette),
        };
        let clear_rewind = ws.set_config(next);
        let dimensions_changed = ws.effective_vertical() != prev_vert;
        return Ok(Some(snapshot_ws_machine(
            ws,
            clear_rewind,
            dimensions_changed,
        )));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Clears optional local BYO `"ws-boot"` on a live [`WsMachine`], reverting cleanly to
/// Clean-Room Direct Boot. Returns `Ok(true)` if cleared, `Ok(false)` if not a WonderSwan machine.
pub fn clear_ws_firmware(
    machine: &mut dyn NativeMachine,
    slot_id: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-ws")]
    if let Some(ws) = machine.as_any_mut().downcast_mut::<WsMachine>() {
        ws.clear_firmware(slot_id)?;
        return Ok(true);
    }
    let _ = (machine, slot_id);
    Ok(false)
}

/// Runtime configuration patch applied to a live `SystemId::Ngp` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NgpRuntimeConfigUpdate {
    pub model: Option<String>,
    pub language: Option<String>,
    pub lcd_color_correction: Option<bool>,
    pub mono_palette: Option<String>,
    pub bios_mode: Option<String>,
}

impl NgpRuntimeConfigUpdate {
    /// Returns `true` when no Neo Geo Pocket runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.language.is_none()
            && self.lcd_color_correction.is_none()
            && self.mono_palette.is_none()
            && self.bios_mode.is_none()
    }
}

/// Snapshot of live `SystemId::Ngp` runtime configuration returned by
/// [`apply_ngp_runtime_config`] and [`inspect_ngp_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NgpRuntimeConfigSnapshot {
    pub model: String,
    pub effective_model: String,
    pub language: String,
    pub lcd_color_correction: bool,
    pub mono_palette: String,
    pub bios_mode: String,
    pub hle_active: bool,
    pub output_width: u16,
    pub output_height: u16,
    pub clear_rewind: bool,
}

#[cfg(feature = "sys-ngp")]
fn snapshot_ngp_machine(ngp: &NgpMachine, clear_rewind: bool) -> NgpRuntimeConfigSnapshot {
    let cfg = ngp.config();
    let effective_model = match ngp.effective_model() {
        NgpEffectiveModel::Mono => "mono",
        NgpEffectiveModel::Color => "color",
    };
    NgpRuntimeConfigSnapshot {
        model: String::from(cfg.model.as_str()),
        effective_model: String::from(effective_model),
        language: String::from(cfg.language.as_str()),
        lcd_color_correction: cfg.lcd_color_correction,
        mono_palette: String::from(cfg.mono_palette.as_str()),
        bios_mode: String::from(cfg.bios_mode.as_str()),
        hle_active: ngp.hle_active(),
        output_width: wasmulator_ngp::NGP_DISPLAY_WIDTH,
        output_height: wasmulator_ngp::NGP_DISPLAY_HEIGHT,
        clear_rewind,
    }
}

#[cfg(feature = "sys-ngp")]
fn parse_ngp_model_strict(raw: &str) -> Result<NgpModel, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" | "0" => Ok(NgpModel::Auto),
        "mono" | "k1ge" | "1" => Ok(NgpModel::Mono),
        "color" | "ngpc" | "k2ge" | "2" => Ok(NgpModel::Color),
        _ => Err(NativeEngineError::Config(format!(
            "unknown NGP model '{raw}' (expected 'auto', 'mono', or 'color')"
        ))),
    }
}

#[cfg(feature = "sys-ngp")]
fn parse_ngp_language_strict(raw: &str) -> Result<NgpLanguage, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "en" | "eng" | "english" | "1" => Ok(NgpLanguage::En),
        "jp" | "jpn" | "japan" | "japanese" | "0" => Ok(NgpLanguage::Jp),
        _ => Err(NativeEngineError::Config(format!(
            "unknown NGP language '{raw}' (expected 'en' or 'jp')"
        ))),
    }
}

#[cfg(feature = "sys-ngp")]
fn parse_ngp_mono_palette_strict(raw: &str) -> Result<NgpMonoPalette, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "grayscale" | "greyscale" | "gray" | "grey" | "0" => Ok(NgpMonoPalette::Grayscale),
        "k1ge-green" | "green" | "1" => Ok(NgpMonoPalette::K1geGreen),
        "k1ge-amber" | "amber" | "2" => Ok(NgpMonoPalette::K1geAmber),
        "k1ge-red" | "red" | "3" => Ok(NgpMonoPalette::K1geRed),
        _ => Err(NativeEngineError::Config(format!(
            "unknown NGP mono palette '{raw}' (expected 'grayscale', 'k1ge-green', 'k1ge-amber', or 'k1ge-red')"
        ))),
    }
}

#[cfg(feature = "sys-ngp")]
fn parse_ngp_bios_mode_strict(raw: &str) -> Result<NgpBiosMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" | "0" => Ok(NgpBiosMode::Auto),
        "hle" | "1" => Ok(NgpBiosMode::Hle),
        "bios" | "byo" | "2" => Ok(NgpBiosMode::Bios),
        _ => Err(NativeEngineError::Config(format!(
            "unknown NGP BIOS mode '{raw}' (expected 'auto', 'hle', or 'bios')"
        ))),
    }
}

/// Inspects the active SNK Neo Geo Pocket / Color runtime configuration of a concrete [`NativeMachine`].
/// Returns `None` when `machine` is not an [`NgpMachine`] (or `sys-ngp` is disabled).
#[must_use]
pub fn inspect_ngp_runtime_config(machine: &dyn NativeMachine) -> Option<NgpRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-ngp")]
    if let Some(ngp) = machine.as_any().downcast_ref::<NgpMachine>() {
        return Some(snapshot_ngp_machine(ngp, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies an [`NgpRuntimeConfigUpdate`] to a live [`NgpMachine`].
///
/// Returns `Ok(None)` when `machine` is not an [`NgpMachine`] (or `sys-ngp` is disabled),
/// `Ok(Some(snapshot))` after applying all validated fields, or `Err(NativeEngineError::Config)`
/// without mutating the machine if any parameter is invalid.
pub fn apply_ngp_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &NgpRuntimeConfigUpdate,
) -> Result<Option<NgpRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-ngp")]
    if let Some(ngp) = machine.as_any_mut().downcast_mut::<NgpMachine>() {
        let parsed_model = match update.model.as_deref() {
            None => None,
            Some(raw) => Some(parse_ngp_model_strict(raw)?),
        };
        let parsed_language = match update.language.as_deref() {
            None => None,
            Some(raw) => Some(parse_ngp_language_strict(raw)?),
        };
        let parsed_mono_palette = match update.mono_palette.as_deref() {
            None => None,
            Some(raw) => Some(parse_ngp_mono_palette_strict(raw)?),
        };
        let parsed_bios_mode = match update.bios_mode.as_deref() {
            None => None,
            Some(raw) => Some(parse_ngp_bios_mode_strict(raw)?),
        };

        let prev = ngp.config();
        let next = NgpConfig {
            model: parsed_model.unwrap_or(prev.model),
            language: parsed_language.unwrap_or(prev.language),
            lcd_color_correction: update
                .lcd_color_correction
                .unwrap_or(prev.lcd_color_correction),
            mono_palette: parsed_mono_palette.unwrap_or(prev.mono_palette),
            bios_mode: parsed_bios_mode.unwrap_or(prev.bios_mode),
        };
        let clear_rewind = ngp.set_config(next);
        return Ok(Some(snapshot_ngp_machine(ngp, clear_rewind)));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Clears optional local BYO `"ngp-bios"` on a live [`NgpMachine`], reverting cleanly to
/// Clean-Room HLE BIOS. Returns `Ok(true)` if cleared, `Ok(false)` if not an NGP machine.
pub fn clear_ngp_firmware(
    machine: &mut dyn NativeMachine,
    slot_id: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-ngp")]
    if let Some(ngp) = machine.as_any_mut().downcast_mut::<NgpMachine>() {
        ngp.clear_firmware(slot_id)?;
        return Ok(true);
    }
    let _ = (machine, slot_id);
    Ok(false)
}

/// Runtime configuration patch applied to a live `SystemId::Vb` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VbRuntimeConfigUpdate {
    pub stereo_mode: Option<String>,
    pub eye_select: Option<String>,
    pub anaglyph_ghosting: Option<u8>,
    pub parallax_scale: Option<u16>,
}

impl VbRuntimeConfigUpdate {
    /// Returns `true` when no Virtual Boy runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stereo_mode.is_none()
            && self.eye_select.is_none()
            && self.anaglyph_ghosting.is_none()
            && self.parallax_scale.is_none()
    }
}

/// Snapshot of live `SystemId::Vb` runtime configuration returned by
/// [`apply_vb_runtime_config`] and [`inspect_vb_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VbRuntimeConfigSnapshot {
    pub stereo_mode: String,
    pub eye_select: String,
    pub anaglyph_ghosting: u8,
    pub parallax_scale: u16,
    pub output_width: u16,
    pub output_height: u16,
    pub dimensions_changed: bool,
}

#[cfg(feature = "sys-vb")]
fn snapshot_vb_machine(vb: &VbMachine, dimensions_changed: bool) -> VbRuntimeConfigSnapshot {
    let cfg = vb.config();
    let (output_width, output_height) = cfg.stereo_mode.output_dimensions();
    VbRuntimeConfigSnapshot {
        stereo_mode: String::from(cfg.stereo_mode.as_str()),
        eye_select: String::from(cfg.eye_select.as_str()),
        anaglyph_ghosting: cfg.anaglyph_ghosting,
        parallax_scale: cfg.parallax_scale,
        output_width,
        output_height,
        dimensions_changed,
    }
}

/// Inspects the active Nintendo Virtual Boy runtime configuration of a concrete [`NativeMachine`].
/// Returns `None` when `machine` is not a [`VbMachine`] (or `sys-vb` is disabled).
#[must_use]
pub fn inspect_vb_runtime_config(machine: &dyn NativeMachine) -> Option<VbRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-vb")]
    if let Some(vb) = machine.as_any().downcast_ref::<VbMachine>() {
        return Some(snapshot_vb_machine(vb, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies a [`VbRuntimeConfigUpdate`] to a live [`VbMachine`].
///
/// Returns `Ok(None)` when `machine` is not a [`VbMachine`] (or `sys-vb` is disabled),
/// `Ok(Some(snapshot))` after applying all validated fields, or `Err(NativeEngineError::Config)`
/// without mutating the machine if any parameter is invalid.
pub fn apply_vb_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &VbRuntimeConfigUpdate,
) -> Result<Option<VbRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-vb")]
    if let Some(vb) = machine.as_any_mut().downcast_mut::<VbMachine>() {
        let parsed_stereo_mode = match update.stereo_mode.as_deref() {
            None => None,
            Some(raw) => Some(VbStereoMode::try_from_slug(raw).ok_or_else(|| {
                NativeEngineError::Config(format!(
                    "unknown Virtual Boy stereo mode '{raw}' (expected 'anaglyph-red-cyan', '2d-red', '2d-grayscale', 'sbs-3d', or 'anaglyph-red-blue')"
                ))
            })?),
        };
        let parsed_eye_select = match update.eye_select.as_deref() {
            None => None,
            Some(raw) => Some(VbEyeSelect::try_from_slug(raw).ok_or_else(|| {
                NativeEngineError::Config(format!(
                    "unknown Virtual Boy eye select '{raw}' (expected 'left' or 'right')"
                ))
            })?),
        };

        let prev = vb.config();
        let next = VbConfig {
            stereo_mode: parsed_stereo_mode.unwrap_or(prev.stereo_mode),
            eye_select: parsed_eye_select.unwrap_or(prev.eye_select),
            anaglyph_ghosting: update.anaglyph_ghosting.unwrap_or(prev.anaglyph_ghosting),
            parallax_scale: update.parallax_scale.unwrap_or(prev.parallax_scale),
        }
        .normalized();
        let dimensions_changed =
            prev.stereo_mode.output_dimensions() != next.stereo_mode.output_dimensions();
        vb.set_config(next);
        return Ok(Some(snapshot_vb_machine(vb, dimensions_changed)));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Runtime configuration patch applied to a live `SystemId::Dos` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DosRuntimeConfigUpdate {
    pub profile: Option<String>,
    pub ram_mb: Option<u8>,
    pub cga_composite: Option<bool>,
    pub use_wasm_jit: Option<bool>,
}

impl DosRuntimeConfigUpdate {
    /// Returns `true` when no MS-DOS runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.profile.is_none()
            && self.ram_mb.is_none()
            && self.cga_composite.is_none()
            && self.use_wasm_jit.is_none()
    }
}

/// Snapshot of live `SystemId::Dos` runtime configuration returned by
/// [`apply_dos_runtime_config`] and [`inspect_dos_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DosRuntimeConfigSnapshot {
    pub profile: String,
    pub ram_mb: u8,
    pub cga_composite: bool,
    pub use_wasm_jit: bool,
    pub native_jit_enabled: bool,
    pub recommended_rewind_stride: u8,
    pub clear_rewind: bool,
}

#[cfg(feature = "sys-dos")]
fn snapshot_dos_machine(dos: &DosMachine, clear_rewind: bool) -> DosRuntimeConfigSnapshot {
    let cfg = dos.config();
    DosRuntimeConfigSnapshot {
        profile: String::from(cfg.profile.slug()),
        ram_mb: cfg.ram_mb,
        cga_composite: cfg.cga_composite,
        use_wasm_jit: cfg.use_wasm_jit,
        native_jit_enabled: dos.native_jit_enabled(),
        recommended_rewind_stride: cfg.recommended_rewind_stride(),
        clear_rewind,
    }
}

/// Inspects the active IBM PC / MS-DOS runtime configuration of a concrete [`NativeMachine`].
#[must_use]
pub fn inspect_dos_runtime_config(machine: &dyn NativeMachine) -> Option<DosRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-dos")]
    if let Some(dos) = machine.as_any().downcast_ref::<DosMachine>() {
        return Some(snapshot_dos_machine(dos, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies a [`DosRuntimeConfigUpdate`] to a live [`DosMachine`].
pub fn apply_dos_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &DosRuntimeConfigUpdate,
) -> Result<Option<DosRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-dos")]
    if let Some(dos) = machine.as_any_mut().downcast_mut::<DosMachine>() {
        let parsed_profile = match update.profile.as_deref() {
            None => None,
            Some(raw) => Some(DosProfile::from_slug(raw).ok_or_else(|| {
                NativeEngineError::Config(format!(
                    "unknown DOS profile '{raw}' (expected 'pcxt8086', 'pcat286', or 'pc386dx')"
                ))
            })?),
        };
        if let Some(ram) = update.ram_mb {
            if ram == 0 || ram > wasmulator_dos::DOS_RAM_MAX_MB {
                return Err(NativeEngineError::Config(format!(
                    "invalid DOS RAM size '{ram}' MiB (expected 1..={})",
                    wasmulator_dos::DOS_RAM_MAX_MB
                )));
            }
        }

        let prev = dos.config();
        let next_profile = parsed_profile.unwrap_or(prev.profile);
        let next_ram = next_profile.clamp_ram_mb(update.ram_mb.unwrap_or(prev.ram_mb));
        let next_wasm_jit = if dos.native_jit_enabled() {
            false
        } else {
            update.use_wasm_jit.unwrap_or(prev.use_wasm_jit)
        };
        let next = DosConfig {
            profile: next_profile,
            ram_mb: next_ram,
            cga_composite: update.cga_composite.unwrap_or(prev.cga_composite),
            use_wasm_jit: next_wasm_jit,
        };
        let clear_rewind = dos.set_config(next);
        return Ok(Some(snapshot_dos_machine(dos, clear_rewind)));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Clears optional local BYO `"dos-bios"` / `"dos-vgabios"` on a live [`DosMachine`].
pub fn clear_dos_firmware(
    machine: &mut dyn NativeMachine,
    slot_id: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-dos")]
    if let Some(dos) = machine.as_any_mut().downcast_mut::<DosMachine>() {
        dos.clear_firmware(slot_id)?;
        return Ok(true);
    }
    let _ = (machine, slot_id);
    Ok(false)
}

/// Imports sparse `WCOV` Copy-on-Write HDD overlay bytes into a live [`DosMachine`] (`HDD_C`).
pub fn import_dos_cow_overlay(
    machine: &mut dyn NativeMachine,
    slot_id: u8,
    overlay_bytes: &[u8],
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-dos")]
    if let Some(dos) = machine.as_any_mut().downcast_mut::<DosMachine>() {
        dos.import_cow_overlay(slot_id, overlay_bytes)?;
        return Ok(true);
    }
    let _ = (machine, slot_id, overlay_bytes);
    Ok(false)
}

/// Exports sparse `WCOV` Copy-on-Write HDD overlay bytes from a live [`DosMachine`] (`HDD_C`).
#[must_use]
pub fn export_dos_cow_overlay(machine: &dyn NativeMachine, slot_id: u8) -> Option<Vec<u8>> {
    #[cfg(feature = "sys-dos")]
    if let Some(dos) = machine.as_any().downcast_ref::<DosMachine>() {
        return Some(dos.export_cow_overlay(slot_id));
    }
    let _ = (machine, slot_id);
    None
}

/// Exports writable media bytes (FDD A/B or HDD_C CoW overlay) from a live [`DosMachine`].
#[must_use]
pub fn export_dos_media_bytes(machine: &mut dyn NativeMachine, slot_id: u8) -> Option<Vec<u8>> {
    #[cfg(feature = "sys-dos")]
    if let Some(dos) = machine.as_any_mut().downcast_mut::<DosMachine>() {
        return Some(dos.export_media_bytes(slot_id));
    }
    let _ = (machine, slot_id);
    None
}

/// Returns whether a DOS media slot (`0=FDD_A`, `1=FDD_B`, `2=HDD_C`) has unflushed writes.
#[must_use]
pub fn dos_media_slot_dirty(machine: &dyn NativeMachine, slot_id: u8) -> bool {
    #[cfg(feature = "sys-dos")]
    if let Some(dos) = machine.as_any().downcast_ref::<DosMachine>() {
        return dos.media_slot_dirty(slot_id);
    }
    let _ = (machine, slot_id);
    false
}

/// Returns locked JSON CoW telemetry (`#12`) from a live [`DosMachine`].
#[must_use]
pub fn dos_cow_stats_json(machine: &dyn NativeMachine) -> Option<String> {
    #[cfg(feature = "sys-dos")]
    if let Some(dos) = machine.as_any().downcast_ref::<DosMachine>() {
        return Some(dos.cow_stats_json());
    }
    let _ = machine;
    None
}

/// Returns whether floppy drive `drive` is currently write-protected on a live
/// [`DosMachine`], [`FmTownsMachine`], [`C64Machine`], or [`AmigaMachine`], or `None` for
/// other systems / unmounted drives.
#[must_use]
pub fn fdd_is_write_protected(machine: &dyn NativeMachine, drive: usize) -> Option<bool> {
    #[cfg(feature = "sys-dos")]
    if let Some(dos) = machine.as_any().downcast_ref::<DosMachine>() {
        if drive < 2 && dos.bus().storage.fdc.is_disk_mounted(drive) {
            return Some(dos.bus().storage.fdc.is_write_protected(drive));
        }
        return None;
    }
    #[cfg(feature = "sys-fmtowns")]
    if let Some(ft) = machine.as_any().downcast_ref::<FmTownsMachine>() {
        if drive < 2 && ft.bus().storage.fdc.is_disk_mounted(drive) {
            return Some(ft.bus().storage.fdc.is_write_protected(drive));
        }
        return None;
    }
    #[cfg(feature = "sys-c64")]
    if let Some(c64) = machine.as_any().downcast_ref::<C64Machine>() {
        if drive == 0 && c64.bus().disk.is_mounted() {
            return Some(c64.bus().disk.write_protected);
        }
        return None;
    }
    #[cfg(feature = "sys-amiga")]
    if let Some(amiga) = machine.as_any().downcast_ref::<AmigaMachine>() {
        if drive < 4 && amiga.bus().floppy.drives[drive].is_mounted() {
            return Some(amiga.bus().floppy.drives[drive].write_protected);
        }
        return None;
    }
    let _ = (machine, drive);
    None
}

/// Runtime configuration patch applied to a live `SystemId::FmTowns` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FmTownsRuntimeConfigUpdate {
    pub profile: Option<String>,
    pub ram_mb: Option<u8>,
    pub scanline_mode: Option<String>,
    pub use_wasm_jit: Option<bool>,
}

impl FmTownsRuntimeConfigUpdate {
    /// Returns `true` when no FM Towns runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.profile.is_none()
            && self.ram_mb.is_none()
            && self.scanline_mode.is_none()
            && self.use_wasm_jit.is_none()
    }
}

/// Snapshot of live `SystemId::FmTowns` runtime configuration returned by
/// [`apply_fmtowns_runtime_config`] and [`inspect_fmtowns_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FmTownsRuntimeConfigSnapshot {
    pub profile: String,
    pub ram_mb: u8,
    pub scanline_mode: String,
    pub use_wasm_jit: bool,
    pub native_jit_enabled: bool,
    pub recommended_rewind_stride: u8,
    pub clear_rewind: bool,
}

#[cfg(feature = "sys-fmtowns")]
fn parse_fmtowns_scanline_strict(raw: &str) -> Result<FmTownsScanlineMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "0" => Ok(FmTownsScanlineMode::Off),
        "15khz" | "15k" => Ok(FmTownsScanlineMode::Khz15),
        "31khz" | "31k" => Ok(FmTownsScanlineMode::Khz31),
        _ => Err(NativeEngineError::Config(format!(
            "unknown FM Towns scanline mode '{raw}' (expected 'off', '15khz', or '31khz')"
        ))),
    }
}

#[cfg(feature = "sys-fmtowns")]
fn snapshot_fmtowns_machine(
    ft: &FmTownsMachine,
    clear_rewind: bool,
) -> FmTownsRuntimeConfigSnapshot {
    let cfg = ft.config();
    #[cfg(feature = "native-jit")]
    let native_jit_enabled = ft.native_jit_enabled();
    #[cfg(not(feature = "native-jit"))]
    let native_jit_enabled = false;
    FmTownsRuntimeConfigSnapshot {
        profile: String::from(cfg.profile.slug()),
        ram_mb: cfg.ram_mb,
        scanline_mode: String::from(cfg.scanline_mode.slug()),
        use_wasm_jit: cfg.use_wasm_jit,
        native_jit_enabled,
        recommended_rewind_stride: cfg.recommended_rewind_stride(),
        clear_rewind,
    }
}

/// Inspects the active Fujitsu FM Towns runtime configuration of a concrete [`NativeMachine`].
#[must_use]
pub fn inspect_fmtowns_runtime_config(
    machine: &dyn NativeMachine,
) -> Option<FmTownsRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-fmtowns")]
    if let Some(ft) = machine.as_any().downcast_ref::<FmTownsMachine>() {
        return Some(snapshot_fmtowns_machine(ft, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies an [`FmTownsRuntimeConfigUpdate`] to a live [`FmTownsMachine`].
pub fn apply_fmtowns_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &FmTownsRuntimeConfigUpdate,
) -> Result<Option<FmTownsRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-fmtowns")]
    if let Some(ft) = machine.as_any_mut().downcast_mut::<FmTownsMachine>() {
        let parsed_profile = match update.profile.as_deref() {
            None => None,
            Some(raw) => Some(FmTownsProfile::from_slug(raw).ok_or_else(|| {
                NativeEngineError::Config(format!(
                    "unknown FM Towns profile '{raw}' (expected 'fmtowns16', 'fmtowns20', or 'fmtowns33')"
                ))
            })?),
        };
        if let Some(ram) = update.ram_mb {
            if ram == 0 || ram > wasmulator_fmtowns::FMTOWNS_RAM_MAX_MB {
                return Err(NativeEngineError::Config(format!(
                    "invalid FM Towns RAM size '{ram}' MiB (expected 2..={})",
                    wasmulator_fmtowns::FMTOWNS_RAM_MAX_MB
                )));
            }
        }
        let parsed_scanlines = match update.scanline_mode.as_deref() {
            None => None,
            Some(raw) => Some(parse_fmtowns_scanline_strict(raw)?),
        };

        let prev = ft.config();
        let next_profile = parsed_profile.unwrap_or(prev.profile);
        let next_ram = next_profile.clamp_ram_mb(update.ram_mb.unwrap_or(prev.ram_mb));
        #[cfg(feature = "native-jit")]
        let native_jit_active = ft.native_jit_enabled();
        #[cfg(not(feature = "native-jit"))]
        let native_jit_active = false;
        let next_wasm_jit = if native_jit_active {
            false
        } else {
            update.use_wasm_jit.unwrap_or(prev.use_wasm_jit)
        };
        let next = FmTownsConfig {
            profile: next_profile,
            ram_mb: next_ram,
            scanline_mode: parsed_scanlines.unwrap_or(prev.scanline_mode),
            use_wasm_jit: next_wasm_jit,
        };
        let clear_rewind = ft.set_config(next);
        return Ok(Some(snapshot_fmtowns_machine(ft, clear_rewind)));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Clears optional local BYO FM Towns firmware (`fmtowns-{sys,dos,f20,fnt}`) on a live [`FmTownsMachine`].
pub fn clear_fmtowns_firmware(
    machine: &mut dyn NativeMachine,
    slot_id: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-fmtowns")]
    if let Some(ft) = machine.as_any_mut().downcast_mut::<FmTownsMachine>() {
        ft.clear_firmware(slot_id)?;
        return Ok(true);
    }
    let _ = (machine, slot_id);
    Ok(false)
}

/// Imports sparse `WCOV` Copy-on-Write SCSI HDD overlay bytes into a live [`FmTownsMachine`] (`HDD0`).
pub fn import_fmtowns_cow_overlay(
    machine: &mut dyn NativeMachine,
    slot_id: u8,
    overlay_bytes: &[u8],
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-fmtowns")]
    if let Some(ft) = machine.as_any_mut().downcast_mut::<FmTownsMachine>() {
        ft.import_cow_overlay(slot_id, overlay_bytes)?;
        return Ok(true);
    }
    let _ = (machine, slot_id, overlay_bytes);
    Ok(false)
}

/// Exports sparse `WCOV` Copy-on-Write SCSI HDD overlay bytes from a live [`FmTownsMachine`] (`HDD0`).
#[must_use]
pub fn export_fmtowns_cow_overlay(machine: &dyn NativeMachine, slot_id: u8) -> Option<Vec<u8>> {
    #[cfg(feature = "sys-fmtowns")]
    if let Some(ft) = machine.as_any().downcast_ref::<FmTownsMachine>() {
        return Some(ft.export_cow_overlay(slot_id));
    }
    let _ = (machine, slot_id);
    None
}

/// Exports writable media bytes (FDD0/1, HDD0 CoW overlay, or 8 KiB CMOS) from a live [`FmTownsMachine`].
#[must_use]
pub fn export_fmtowns_media_bytes(machine: &mut dyn NativeMachine, slot_id: u8) -> Option<Vec<u8>> {
    #[cfg(feature = "sys-fmtowns")]
    if let Some(ft) = machine.as_any_mut().downcast_mut::<FmTownsMachine>() {
        return Some(ft.export_media_bytes(slot_id));
    }
    let _ = (machine, slot_id);
    None
}

/// Returns whether an FM Towns media slot (`1=FDD0`, `2=FDD1`, `3=HDD0`, `4=CMOS`) has unflushed writes.
#[must_use]
pub fn fmtowns_media_slot_dirty(machine: &dyn NativeMachine, slot_id: u8) -> bool {
    #[cfg(feature = "sys-fmtowns")]
    if let Some(ft) = machine.as_any().downcast_ref::<FmTownsMachine>() {
        return ft.media_slot_dirty(slot_id);
    }
    let _ = (machine, slot_id);
    false
}

/// Returns locked JSON CoW telemetry (`#12`) from a live [`FmTownsMachine`].
#[must_use]
pub fn fmtowns_cow_stats_json(machine: &dyn NativeMachine) -> Option<String> {
    #[cfg(feature = "sys-fmtowns")]
    if let Some(ft) = machine.as_any().downcast_ref::<FmTownsMachine>() {
        return Some(ft.cow_stats_json());
    }
    let _ = machine;
    None
}

/// Runtime configuration patch applied to a live `SystemId::Mcd` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct McdRuntimeConfigUpdate {
    pub region: Option<String>,
    pub pad_mode: Option<String>,
    pub deinterlace: Option<String>,
    pub deinterlace_bob: Option<bool>,
    pub composite_blend: Option<bool>,
    pub bram_cart_enabled: Option<bool>,
}

impl McdRuntimeConfigUpdate {
    /// Returns `true` when no Sega Mega-CD runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.region.is_none()
            && self.pad_mode.is_none()
            && self.deinterlace.is_none()
            && self.deinterlace_bob.is_none()
            && self.composite_blend.is_none()
            && self.bram_cart_enabled.is_none()
    }
}

/// Snapshot of live `SystemId::Mcd` runtime configuration returned by
/// [`apply_mcd_runtime_config`] and [`inspect_mcd_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McdRuntimeConfigSnapshot {
    pub region: String,
    pub effective_region: String,
    pub pad_mode: String,
    pub deinterlace: String,
    pub deinterlace_bob: bool,
    pub composite_blend: bool,
    pub bram_cart_enabled: bool,
    pub using_byo_bios: bool,
    pub clear_rewind: bool,
}

#[cfg(feature = "sys-mcd")]
fn parse_mcd_region_strict(raw: &str) -> Result<McdRegion, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" | "0" => Ok(McdRegion::Auto),
        "us" | "usa" | "ntsc-u" | "1" => Ok(McdRegion::Us),
        "jp" | "jpn" | "ntsc-j" | "2" => Ok(McdRegion::Jp),
        "eu" | "eur" | "pal" | "3" => Ok(McdRegion::Eu),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Mega-CD region '{raw}' (expected 'auto', 'us', 'jp', or 'eu')"
        ))),
    }
}

#[cfg(feature = "sys-mcd")]
fn parse_mcd_pad_mode_strict(raw: &str) -> Result<wasmulator_mcd::McdPadMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "3-button" | "3button" | "3btn" | "3" => Ok(wasmulator_mcd::McdPadMode::ThreeButton),
        "6-button" | "6button" | "6btn" | "6" => Ok(wasmulator_mcd::McdPadMode::SixButton),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Mega-CD pad mode '{raw}' (expected '3-button', '6-button', '3button', or '6button')"
        ))),
    }
}

#[cfg(feature = "sys-mcd")]
fn parse_mcd_deinterlace_strict(raw: &str) -> Result<McdDeinterlaceMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "weave" | "0" => Ok(McdDeinterlaceMode::Weave),
        "bob" | "1" => Ok(McdDeinterlaceMode::Bob),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Mega-CD deinterlace mode '{raw}' (expected 'weave' or 'bob')"
        ))),
    }
}

#[cfg(feature = "sys-mcd")]
fn snapshot_mcd_machine(mcd: &McdMachine, clear_rewind: bool) -> McdRuntimeConfigSnapshot {
    let cfg = mcd.config();
    let eff = match mcd.effective_region() {
        wasmulator_mcd::McdEffectiveRegion::NtscU => "us",
        wasmulator_mcd::McdEffectiveRegion::NtscJ => "jp",
        wasmulator_mcd::McdEffectiveRegion::Pal => "eu",
    };
    let deinterlace = if cfg.video_options.deinterlace_bob {
        "bob"
    } else {
        "weave"
    };
    let pad_mode = if cfg.pad_mode.is_six_button() {
        "6button"
    } else {
        "3button"
    };
    McdRuntimeConfigSnapshot {
        region: String::from(cfg.region.as_str()),
        effective_region: String::from(eff),
        pad_mode: String::from(pad_mode),
        deinterlace: String::from(deinterlace),
        deinterlace_bob: cfg.video_options.deinterlace_bob,
        composite_blend: cfg.video_options.composite_blend,
        bram_cart_enabled: cfg.bram_cart_enabled,
        using_byo_bios: mcd.using_byo_bios(),
        clear_rewind,
    }
}

/// Inspects the active Sega Mega-CD runtime configuration of a concrete [`NativeMachine`].
#[must_use]
pub fn inspect_mcd_runtime_config(machine: &dyn NativeMachine) -> Option<McdRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-mcd")]
    if let Some(mcd) = machine.as_any().downcast_ref::<McdMachine>() {
        return Some(snapshot_mcd_machine(mcd, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies an [`McdRuntimeConfigUpdate`] to a live [`McdMachine`].
pub fn apply_mcd_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &McdRuntimeConfigUpdate,
) -> Result<Option<McdRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-mcd")]
    if let Some(mcd) = machine.as_any_mut().downcast_mut::<McdMachine>() {
        let parsed_region = match update.region.as_deref() {
            None => None,
            Some(raw) => Some(parse_mcd_region_strict(raw)?),
        };
        let parsed_pad = match update.pad_mode.as_deref() {
            None => None,
            Some(raw) => Some(parse_mcd_pad_mode_strict(raw)?),
        };
        let parsed_deinterlace = match update.deinterlace.as_deref() {
            None => None,
            Some(raw) => Some(parse_mcd_deinterlace_strict(raw)?.is_bob()),
        };

        let prev = mcd.config();
        let deinterlace_bob = parsed_deinterlace
            .or(update.deinterlace_bob)
            .unwrap_or(prev.video_options.deinterlace_bob);
        let next = McdConfig {
            region: parsed_region.unwrap_or(prev.region),
            pad_mode: parsed_pad.unwrap_or(prev.pad_mode),
            video_options: McdVideoOptions {
                deinterlace_bob,
                composite_blend: update
                    .composite_blend
                    .unwrap_or(prev.video_options.composite_blend),
            },
            bram_cart_enabled: update.bram_cart_enabled.unwrap_or(prev.bram_cart_enabled),
        };
        let clear_rewind = mcd.set_config(next);
        return Ok(Some(snapshot_mcd_machine(mcd, clear_rewind)));
    }

    let _ = (machine, update);
    Ok(None)
}

/// Clears optional local BYO Mega-CD BIOS (`mcd-bios-{jp,us,eu}`) on a live [`McdMachine`].
pub fn clear_mcd_firmware(
    machine: &mut dyn NativeMachine,
    slot_id: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-mcd")]
    if let Some(mcd) = machine.as_any_mut().downcast_mut::<McdMachine>() {
        mcd.clear_firmware(slot_id)?;
        return Ok(true);
    }
    let _ = (machine, slot_id);
    Ok(false)
}

/// Runtime configuration patch applied to a live `SystemId::C64` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct C64RuntimeConfigUpdate {
    pub region: Option<String>,
    pub sid_model: Option<String>,
    pub digi_boost: Option<bool>,
    pub show_borders: Option<bool>,
    pub joy_swap: Option<bool>,
    pub mouse_1351: Option<bool>,
    pub true_drive_1541: Option<bool>,
}

impl C64RuntimeConfigUpdate {
    /// Returns `true` when no Commodore 64 runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.region.is_none()
            && self.sid_model.is_none()
            && self.digi_boost.is_none()
            && self.show_borders.is_none()
            && self.joy_swap.is_none()
            && self.mouse_1351.is_none()
            && self.true_drive_1541.is_none()
    }
}

/// Snapshot of live `SystemId::C64` runtime configuration returned by
/// [`apply_c64_runtime_config`] and [`inspect_c64_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct C64RuntimeConfigSnapshot {
    pub region: String,
    pub sid_model: String,
    pub digi_boost: bool,
    pub show_borders: bool,
    pub joy_swap: bool,
    pub mouse_1351: bool,
    pub true_drive_1541: bool,
    pub dimensions_changed: bool,
    pub clear_rewind: bool,
}

#[cfg(feature = "sys-c64")]
fn parse_c64_region_strict(raw: &str) -> Result<C64Region, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pal" | "6569" | "eu" | "50hz" => Ok(C64Region::Pal),
        "ntsc" | "6567" | "6567r8" | "us" | "60hz" => Ok(C64Region::Ntsc),
        _ => Err(NativeEngineError::Config(format!(
            "unknown C64 region '{raw}' (expected 'pal' or 'ntsc')"
        ))),
    }
}

#[cfg(feature = "sys-c64")]
fn parse_c64_sid_model_strict(raw: &str) -> Result<SidModel, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "6581" | "mos6581" => Ok(SidModel::Mos6581),
        "8580" | "mos8580" | "8580r5" => Ok(SidModel::Mos8580),
        _ => Err(NativeEngineError::Config(format!(
            "unknown C64 SID model '{raw}' (expected '6581' or '8580')"
        ))),
    }
}

#[cfg(feature = "sys-c64")]
fn snapshot_c64_machine(
    c64: &C64Machine,
    dimensions_changed: bool,
    clear_rewind: bool,
) -> C64RuntimeConfigSnapshot {
    let cfg = c64.config();
    C64RuntimeConfigSnapshot {
        region: String::from(cfg.region.slug()),
        sid_model: String::from(sid_model_slug(cfg.sid_model)),
        digi_boost: cfg.digi_boost,
        show_borders: cfg.show_borders,
        joy_swap: cfg.joy_swap,
        mouse_1351: cfg.mouse_1351,
        true_drive_1541: cfg.true_drive_1541,
        dimensions_changed,
        clear_rewind,
    }
}

/// Inspects the active Commodore 64 runtime configuration of a concrete [`NativeMachine`].
#[must_use]
pub fn inspect_c64_runtime_config(machine: &dyn NativeMachine) -> Option<C64RuntimeConfigSnapshot> {
    #[cfg(feature = "sys-c64")]
    if let Some(c64) = machine.as_any().downcast_ref::<C64Machine>() {
        return Some(snapshot_c64_machine(c64, false, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies a [`C64RuntimeConfigUpdate`] to a live [`C64Machine`].
pub fn apply_c64_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &C64RuntimeConfigUpdate,
) -> Result<Option<C64RuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-c64")]
    if let Some(c64) = machine.as_any_mut().downcast_mut::<C64Machine>() {
        let parsed_region = match update.region.as_deref() {
            None => None,
            Some(raw) => Some(parse_c64_region_strict(raw)?),
        };
        let parsed_sid = match update.sid_model.as_deref() {
            None => None,
            Some(raw) => Some(parse_c64_sid_model_strict(raw)?),
        };
        let prev = c64.config();
        let prev_dims = prev.region.display_dimensions(prev.show_borders);
        let next = C64Config {
            region: parsed_region.unwrap_or(prev.region),
            sid_model: parsed_sid.unwrap_or(prev.sid_model),
            digi_boost: update.digi_boost.unwrap_or(prev.digi_boost),
            show_borders: update.show_borders.unwrap_or(prev.show_borders),
            joy_swap: update.joy_swap.unwrap_or(prev.joy_swap),
            mouse_1351: update.mouse_1351.unwrap_or(prev.mouse_1351),
            true_drive_1541: update.true_drive_1541.unwrap_or(prev.true_drive_1541),
        };
        let next_dims = next.region.display_dimensions(next.show_borders);
        let clear_rewind = c64.set_config(next);
        return Ok(Some(snapshot_c64_machine(
            c64,
            prev_dims != next_dims,
            clear_rewind,
        )));
    }
    let _ = (machine, update);
    Ok(None)
}

/// Clears optional local BYO C64 firmware (`c64-{kernal,basic,chargen,1541}`) on a live [`C64Machine`].
pub fn clear_c64_firmware(
    machine: &mut dyn NativeMachine,
    slot_id: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-c64")]
    if let Some(c64) = machine.as_any_mut().downcast_mut::<C64Machine>() {
        c64.clear_firmware(slot_id)?;
        return Ok(true);
    }
    let _ = (machine, slot_id);
    Ok(false)
}

/// Exports writable media bytes (`1=DISK8 .d64/.g64`, `4=EASYFLASH .crt`) from a live [`C64Machine`].
pub fn export_c64_media_bytes(machine: &mut dyn NativeMachine, slot_id: u8) -> Option<Vec<u8>> {
    #[cfg(feature = "sys-c64")]
    if let Some(c64) = machine.as_any_mut().downcast_mut::<C64Machine>() {
        return Some(c64.export_media_bytes(slot_id));
    }
    let _ = (machine, slot_id);
    None
}

/// Returns whether C64 media slot `slot_id` (`1=DISK8`, `4=EASYFLASH`) has unsaved writes.
#[must_use]
pub fn c64_media_slot_dirty(machine: &dyn NativeMachine, slot_id: u8) -> bool {
    #[cfg(feature = "sys-c64")]
    if let Some(c64) = machine.as_any().downcast_ref::<C64Machine>() {
        return c64.media_slot_dirty(slot_id);
    }
    let _ = (machine, slot_id);
    false
}

/// Runtime configuration patch applied to a live `SystemId::Amiga` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AmigaRuntimeConfigUpdate {
    pub model: Option<String>,
    pub region: Option<String>,
    pub chip_ram_kb: Option<u16>,
    pub slow_ram_kb: Option<u16>,
    pub fast_ram_mb: Option<u8>,
    pub deinterlace: Option<String>,
    pub deinterlace_bob: Option<bool>,
    pub audio_filter: Option<String>,
    pub stereo_separation: Option<u8>,
    pub floppy_turbo: Option<bool>,
    pub cd32_pad: Option<bool>,
}

impl AmigaRuntimeConfigUpdate {
    /// Returns `true` when no Commodore Amiga runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.region.is_none()
            && self.chip_ram_kb.is_none()
            && self.slow_ram_kb.is_none()
            && self.fast_ram_mb.is_none()
            && self.deinterlace.is_none()
            && self.deinterlace_bob.is_none()
            && self.audio_filter.is_none()
            && self.stereo_separation.is_none()
            && self.floppy_turbo.is_none()
            && self.cd32_pad.is_none()
    }
}

/// Snapshot of live `SystemId::Amiga` runtime configuration returned by
/// [`apply_amiga_runtime_config`] and [`inspect_amiga_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AmigaRuntimeConfigSnapshot {
    pub model: String,
    pub region: String,
    pub chip_ram_kb: u16,
    pub slow_ram_kb: u16,
    pub fast_ram_mb: u8,
    pub deinterlace: String,
    pub deinterlace_bob: bool,
    pub audio_filter: String,
    pub stereo_separation: u8,
    pub floppy_turbo: bool,
    pub cd32_pad: bool,
    pub recommended_rewind_stride: u8,
    pub clear_rewind: bool,
}

#[cfg(feature = "sys-amiga")]
fn parse_amiga_region_strict(raw: &str) -> Result<AmigaRegion, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pal" | "eu" | "50hz" => Ok(AmigaRegion::Pal),
        "ntsc" | "us" | "60hz" => Ok(AmigaRegion::Ntsc),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Amiga region '{raw}' (expected 'pal' or 'ntsc')"
        ))),
    }
}

#[cfg(feature = "sys-amiga")]
fn parse_amiga_deinterlace_strict(raw: &str) -> Result<AmigaDeinterlaceMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "weave" | "0" => Ok(AmigaDeinterlaceMode::Weave),
        "bob" | "1" => Ok(AmigaDeinterlaceMode::Bob),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Amiga deinterlace mode '{raw}' (expected 'weave' or 'bob')"
        ))),
    }
}

#[cfg(feature = "sys-amiga")]
fn parse_amiga_audio_filter_strict(raw: &str) -> Result<AmigaAudioFilterMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(AmigaAudioFilterMode::Auto),
        "on" | "1" | "true" => Ok(AmigaAudioFilterMode::On),
        "off" | "0" | "false" => Ok(AmigaAudioFilterMode::Off),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Amiga audio filter '{raw}' (expected 'auto', 'on', or 'off')"
        ))),
    }
}

#[cfg(feature = "sys-amiga")]
fn snapshot_amiga_machine(amiga: &AmigaMachine, clear_rewind: bool) -> AmigaRuntimeConfigSnapshot {
    let cfg = amiga.config();
    AmigaRuntimeConfigSnapshot {
        model: String::from(cfg.model.slug()),
        region: String::from(cfg.region.slug()),
        chip_ram_kb: cfg.chip_ram_kb,
        slow_ram_kb: cfg.slow_ram_kb,
        fast_ram_mb: cfg.fast_ram_mb,
        deinterlace: String::from(cfg.deinterlace.slug()),
        deinterlace_bob: cfg.deinterlace.is_bob(),
        audio_filter: String::from(cfg.audio_filter.slug()),
        stereo_separation: cfg.stereo_separation,
        floppy_turbo: cfg.floppy_turbo,
        cd32_pad: cfg.cd32_pad,
        recommended_rewind_stride: cfg.recommended_rewind_stride(),
        clear_rewind,
    }
}

/// Inspects the active Commodore Amiga runtime configuration of a concrete [`NativeMachine`].
#[must_use]
pub fn inspect_amiga_runtime_config(
    machine: &dyn NativeMachine,
) -> Option<AmigaRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-amiga")]
    if let Some(amiga) = machine.as_any().downcast_ref::<AmigaMachine>() {
        return Some(snapshot_amiga_machine(amiga, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies an [`AmigaRuntimeConfigUpdate`] to a live [`AmigaMachine`].
pub fn apply_amiga_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &AmigaRuntimeConfigUpdate,
) -> Result<Option<AmigaRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-amiga")]
    if let Some(amiga) = machine.as_any_mut().downcast_mut::<AmigaMachine>() {
        let parsed_model = match update.model.as_deref() {
            None => None,
            Some(raw) => Some(AmigaModel::from_slug(raw).ok_or_else(|| {
                NativeEngineError::Config(format!(
                    "unknown Amiga model '{raw}' (expected 'a500' or 'a1200')"
                ))
            })?),
        };
        let parsed_region = match update.region.as_deref() {
            None => None,
            Some(raw) => Some(parse_amiga_region_strict(raw)?),
        };
        let parsed_deinterlace = match update.deinterlace.as_deref() {
            None => None,
            Some(raw) => Some(parse_amiga_deinterlace_strict(raw)?),
        };
        let parsed_filter = match update.audio_filter.as_deref() {
            None => None,
            Some(raw) => Some(parse_amiga_audio_filter_strict(raw)?),
        };

        let prev = amiga.config();
        let next_model = parsed_model.unwrap_or(prev.model);
        let model_changed = next_model != prev.model;
        let next_chip_ram_kb = update.chip_ram_kb.unwrap_or(if model_changed {
            next_model.default_chip_ram_kb()
        } else {
            prev.chip_ram_kb
        });
        let next_slow_ram_kb = update.slow_ram_kb.unwrap_or(if model_changed {
            next_model.default_slow_ram_kb()
        } else {
            prev.slow_ram_kb
        });
        let next_fast_ram_mb = update.fast_ram_mb.unwrap_or(if model_changed {
            next_model.default_fast_ram_mb()
        } else {
            prev.fast_ram_mb
        });
        let next_deinterlace = parsed_deinterlace
            .or_else(|| update.deinterlace_bob.map(AmigaDeinterlaceMode::from_bob))
            .unwrap_or(prev.deinterlace);

        let next = AmigaConfig {
            model: next_model,
            region: parsed_region.unwrap_or(prev.region),
            chip_ram_kb: next_chip_ram_kb,
            slow_ram_kb: next_slow_ram_kb,
            fast_ram_mb: next_fast_ram_mb,
            deinterlace: next_deinterlace,
            audio_filter: parsed_filter.unwrap_or(prev.audio_filter),
            stereo_separation: update
                .stereo_separation
                .unwrap_or(prev.stereo_separation)
                .min(100),
            floppy_turbo: update.floppy_turbo.unwrap_or(prev.floppy_turbo),
            cd32_pad: update.cd32_pad.unwrap_or(prev.cd32_pad),
        }
        .normalized();
        let clear_rewind = amiga.set_config(next);
        return Ok(Some(snapshot_amiga_machine(amiga, clear_rewind)));
    }
    let _ = (machine, update);
    Ok(None)
}

/// Clears optional local BYO Amiga Kickstart ROM (`amiga-kickstart`) on a live [`AmigaMachine`].
pub fn clear_amiga_firmware(
    machine: &mut dyn NativeMachine,
    slot_id: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-amiga")]
    if let Some(amiga) = machine.as_any_mut().downcast_mut::<AmigaMachine>() {
        amiga.clear_firmware(slot_id)?;
        return Ok(true);
    }
    let _ = (machine, slot_id);
    Ok(false)
}

/// Imports sparse `WCOV` Copy-on-Write HDD overlay bytes into a live [`AmigaMachine`] (`HDF0`).
pub fn import_amiga_cow_overlay(
    machine: &mut dyn NativeMachine,
    slot_id: u8,
    bytes: &[u8],
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-amiga")]
    if let Some(amiga) = machine.as_any_mut().downcast_mut::<AmigaMachine>() {
        amiga.import_cow_overlay(slot_id, bytes)?;
        return Ok(true);
    }
    let _ = (machine, slot_id, bytes);
    Ok(false)
}

/// Exports sparse `WCOV` Copy-on-Write HDD overlay bytes from a live [`AmigaMachine`] (`HDF0`).
#[must_use]
pub fn export_amiga_cow_overlay(machine: &dyn NativeMachine, slot_id: u8) -> Option<Vec<u8>> {
    #[cfg(feature = "sys-amiga")]
    if let Some(amiga) = machine.as_any().downcast_ref::<AmigaMachine>() {
        return Some(amiga.export_cow_overlay(slot_id));
    }
    let _ = (machine, slot_id);
    None
}

/// Exports writable media bytes (`DF0..DF3` `.adf` or `HDF0` `WCOV`) from a live [`AmigaMachine`].
pub fn export_amiga_media_bytes(machine: &mut dyn NativeMachine, slot_id: u8) -> Option<Vec<u8>> {
    #[cfg(feature = "sys-amiga")]
    if let Some(amiga) = machine.as_any_mut().downcast_mut::<AmigaMachine>() {
        return Some(amiga.export_media_bytes(slot_id));
    }
    let _ = (machine, slot_id);
    None
}

/// Returns whether Amiga media slot `slot_id` (`0..=3 = DF0..DF3`, `4 = HDF0`) has unsaved writes.
#[must_use]
pub fn amiga_media_slot_dirty(machine: &dyn NativeMachine, slot_id: u8) -> bool {
    #[cfg(feature = "sys-amiga")]
    if let Some(amiga) = machine.as_any().downcast_ref::<AmigaMachine>() {
        return amiga.media_slot_dirty(slot_id);
    }
    let _ = (machine, slot_id);
    false
}

/// Returns locked JSON CoW telemetry (`#87`) from a live [`AmigaMachine`].
#[must_use]
pub fn amiga_cow_stats_json(machine: &dyn NativeMachine) -> Option<String> {
    #[cfg(feature = "sys-amiga")]
    if let Some(amiga) = machine.as_any().downcast_ref::<AmigaMachine>() {
        return Some(amiga.cow_stats_json());
    }
    let _ = machine;
    None
}

/// Runtime configuration patch applied to a live `SystemId::Coleco` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ColecoRuntimeConfigUpdate {
    pub region: Option<String>,
    pub sgm: Option<bool>,
    pub sprite_limit: Option<bool>,
    pub overscan_border: Option<bool>,
    pub bios_mode: Option<String>,
    pub controller: Option<String>,
}

impl ColecoRuntimeConfigUpdate {
    /// Returns `true` when no ColecoVision runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.region.is_none()
            && self.sgm.is_none()
            && self.sprite_limit.is_none()
            && self.overscan_border.is_none()
            && self.bios_mode.is_none()
            && self.controller.is_none()
    }
}

/// Snapshot of live `SystemId::Coleco` runtime configuration returned by
/// [`apply_coleco_runtime_config`] and [`inspect_coleco_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColecoRuntimeConfigSnapshot {
    pub region: String,
    pub sgm: bool,
    pub sprite_limit: bool,
    pub overscan_border: bool,
    pub bios_mode: String,
    pub controller: String,
    pub byo_bios_loaded: bool,
    pub byo_bios_active: bool,
    pub dimensions_changed: bool,
    pub clear_rewind: bool,
}

#[cfg(feature = "sys-coleco")]
fn parse_coleco_region_strict(raw: &str) -> Result<ColecoRegion, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ntsc" | "60hz" | "0" => Ok(ColecoRegion::Ntsc),
        "pal" | "50hz" | "1" => Ok(ColecoRegion::Pal),
        _ => Err(NativeEngineError::Config(format!(
            "unknown ColecoVision region '{raw}' (expected 'ntsc' or 'pal')"
        ))),
    }
}

#[cfg(feature = "sys-coleco")]
fn parse_coleco_bios_mode_strict(raw: &str) -> Result<ColecoBiosMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" | "0" => Ok(ColecoBiosMode::Auto),
        "hle" | "1" => Ok(ColecoBiosMode::Hle),
        "bios" | "byo" | "os7" | "2" => Ok(ColecoBiosMode::Bios),
        _ => Err(NativeEngineError::Config(format!(
            "unknown ColecoVision BIOS mode '{raw}' (expected 'auto', 'hle', or 'bios')"
        ))),
    }
}

#[cfg(feature = "sys-coleco")]
fn parse_coleco_controller_strict(raw: &str) -> Result<ColecoControllerMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "standard" | "0" => Ok(ColecoControllerMode::Standard),
        "super-action" | "superaction" | "sa" | "1" => Ok(ColecoControllerMode::SuperAction),
        "roller" | "spinner" | "trackball" | "2" => Ok(ColecoControllerMode::Roller),
        _ => Err(NativeEngineError::Config(format!(
            "unknown ColecoVision controller '{raw}' (expected 'standard', 'super-action', or 'roller')"
        ))),
    }
}

#[cfg(feature = "sys-coleco")]
fn snapshot_coleco_machine(
    coleco: &ColecoMachine,
    dimensions_changed: bool,
    clear_rewind: bool,
) -> ColecoRuntimeConfigSnapshot {
    let cfg = coleco.config();
    ColecoRuntimeConfigSnapshot {
        region: String::from(cfg.region.slug()),
        sgm: cfg.sgm,
        sprite_limit: cfg.sprite_limit,
        overscan_border: cfg.overscan_border,
        bios_mode: String::from(cfg.bios_mode.slug()),
        controller: String::from(cfg.controller.slug()),
        byo_bios_loaded: coleco.bus().byo_bios.is_some(),
        byo_bios_active: coleco.bus().byo_bios_active(),
        dimensions_changed,
        clear_rewind,
    }
}

/// Inspects the active ColecoVision runtime configuration of a concrete [`NativeMachine`].
#[must_use]
pub fn inspect_coleco_runtime_config(
    machine: &dyn NativeMachine,
) -> Option<ColecoRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-coleco")]
    if let Some(coleco) = machine.as_any().downcast_ref::<ColecoMachine>() {
        return Some(snapshot_coleco_machine(coleco, false, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies a [`ColecoRuntimeConfigUpdate`] to a live [`ColecoMachine`].
pub fn apply_coleco_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &ColecoRuntimeConfigUpdate,
) -> Result<Option<ColecoRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-coleco")]
    if let Some(coleco) = machine.as_any_mut().downcast_mut::<ColecoMachine>() {
        let parsed_region = match update.region.as_deref() {
            None => None,
            Some(raw) => Some(parse_coleco_region_strict(raw)?),
        };
        let parsed_bios = match update.bios_mode.as_deref() {
            None => None,
            Some(raw) => Some(parse_coleco_bios_mode_strict(raw)?),
        };
        let parsed_ctrl = match update.controller.as_deref() {
            None => None,
            Some(raw) => Some(parse_coleco_controller_strict(raw)?),
        };
        let prev = coleco.config();
        let prev_dims = prev.display_dimensions();
        let next = ColecoConfig {
            region: parsed_region.unwrap_or(prev.region),
            sgm: update.sgm.unwrap_or(prev.sgm),
            sprite_limit: update.sprite_limit.unwrap_or(prev.sprite_limit),
            overscan_border: update.overscan_border.unwrap_or(prev.overscan_border),
            bios_mode: parsed_bios.unwrap_or(prev.bios_mode),
            controller: parsed_ctrl.unwrap_or(prev.controller),
        };
        let next_dims = next.display_dimensions();
        let clear_rewind = coleco.set_config(next);
        return Ok(Some(snapshot_coleco_machine(
            coleco,
            prev_dims != next_dims,
            clear_rewind,
        )));
    }
    let _ = (machine, update);
    Ok(None)
}

/// Clears optional local BYO ColecoVision BIOS (`coleco-bios`) on a live [`ColecoMachine`].
pub fn clear_coleco_firmware(
    machine: &mut dyn NativeMachine,
    slot_id: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-coleco")]
    if let Some(coleco) = machine.as_any_mut().downcast_mut::<ColecoMachine>() {
        coleco.clear_firmware(slot_id)?;
        return Ok(true);
    }
    let _ = (machine, slot_id);
    Ok(false)
}

/// Exports media bytes (`0=CARTRIDGE`, `1=SAVE` EEPROM/SRAM) from a live [`ColecoMachine`].
#[must_use]
pub fn export_coleco_media_bytes(machine: &dyn NativeMachine, slot_id: u8) -> Option<Vec<u8>> {
    #[cfg(feature = "sys-coleco")]
    if let Some(coleco) = machine.as_any().downcast_ref::<ColecoMachine>() {
        return Some(coleco.export_media_bytes(slot_id));
    }
    let _ = (machine, slot_id);
    None
}

/// Returns whether ColecoVision save slot `slot_id` (`1=SAVE`) has unsaved writes.
#[must_use]
pub fn coleco_media_slot_dirty(machine: &dyn NativeMachine, slot_id: u8) -> bool {
    #[cfg(feature = "sys-coleco")]
    if let Some(coleco) = machine.as_any().downcast_ref::<ColecoMachine>() {
        return coleco.media_slot_dirty(slot_id);
    }
    let _ = (machine, slot_id);
    false
}

/// Runtime configuration patch applied to a live `SystemId::Atari` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AtariRuntimeConfigUpdate {
    pub model: Option<String>,
    pub region: Option<String>,
    pub phosphor_blend: Option<bool>,
    pub artifact_colors: Option<bool>,
    pub controller: Option<String>,
    pub pokey: Option<String>,
    pub hsc_enabled: Option<bool>,
}

impl AtariRuntimeConfigUpdate {
    /// Returns `true` when no Atari 2600/7800 runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.region.is_none()
            && self.phosphor_blend.is_none()
            && self.artifact_colors.is_none()
            && self.controller.is_none()
            && self.pokey.is_none()
            && self.hsc_enabled.is_none()
    }
}

/// Snapshot of live `SystemId::Atari` runtime configuration returned by
/// [`apply_atari_runtime_config`] and [`inspect_atari_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AtariRuntimeConfigSnapshot {
    pub model: String,
    pub active_model: String,
    pub region: String,
    pub phosphor_blend: bool,
    pub artifact_colors: bool,
    pub controller: String,
    pub pokey: String,
    pub hsc_enabled: bool,
    pub byo_bios_loaded: bool,
    pub dimensions_changed: bool,
    pub clear_rewind: bool,
}

#[cfg(feature = "sys-atari")]
fn parse_atari_model_strict(raw: &str) -> Result<AtariModel, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(AtariModel::Auto),
        "atari2600" | "atari-2600" | "2600" | "vcs" => Ok(AtariModel::Atari2600),
        "atari7800" | "atari-7800" | "7800" | "prosystem" => Ok(AtariModel::Atari7800),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Atari model '{raw}' (expected 'auto', 'atari2600', or 'atari7800')"
        ))),
    }
}

#[cfg(feature = "sys-atari")]
fn parse_atari_region_strict(raw: &str) -> Result<AtariRegion, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ntsc" | "60hz" => Ok(AtariRegion::Ntsc),
        "pal" | "50hz" => Ok(AtariRegion::Pal),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Atari region '{raw}' (expected 'ntsc' or 'pal')"
        ))),
    }
}

#[cfg(feature = "sys-atari")]
fn parse_atari_controller_strict(raw: &str) -> Result<AtariController, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "joystick" | "cx40" => Ok(AtariController::Joystick),
        "paddle" | "paddles" => Ok(AtariController::Paddle),
        "proline" | "pro-line" | "7800" | "2button" => Ok(AtariController::ProLine),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Atari controller '{raw}' (expected 'joystick', 'paddle', or 'proline')"
        ))),
    }
}

#[cfg(feature = "sys-atari")]
fn parse_atari_pokey_strict(raw: &str) -> Result<AtariPokeyMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(AtariPokeyMode::Auto),
        "off" | "none" => Ok(AtariPokeyMode::Off),
        "4000" | "$4000" => Ok(AtariPokeyMode::Addr4000),
        "0450" | "450" | "$0450" => Ok(AtariPokeyMode::Addr0450),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Atari POKEY mode '{raw}' (expected 'auto', 'off', '4000', or '0450')"
        ))),
    }
}

#[cfg(feature = "sys-atari")]
fn snapshot_atari_machine(
    atari: &AtariMachine,
    dimensions_changed: bool,
    clear_rewind: bool,
) -> AtariRuntimeConfigSnapshot {
    let cfg = atari.config();
    AtariRuntimeConfigSnapshot {
        model: String::from(cfg.model.slug()),
        active_model: String::from(atari.active_hardware().slug()),
        region: String::from(cfg.region.slug()),
        phosphor_blend: cfg.phosphor_blend,
        artifact_colors: cfg.artifact_colors,
        controller: String::from(cfg.controller.slug()),
        pokey: String::from(cfg.pokey.slug()),
        hsc_enabled: cfg.hsc_enabled,
        byo_bios_loaded: atari.bus().byo_bios.is_some(),
        dimensions_changed,
        clear_rewind,
    }
}

/// Inspects the active Atari 2600/7800 runtime configuration of a concrete [`NativeMachine`].
#[must_use]
pub fn inspect_atari_runtime_config(
    machine: &dyn NativeMachine,
) -> Option<AtariRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-atari")]
    if let Some(atari) = machine.as_any().downcast_ref::<AtariMachine>() {
        return Some(snapshot_atari_machine(atari, false, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies an [`AtariRuntimeConfigUpdate`] to a live [`AtariMachine`].
pub fn apply_atari_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &AtariRuntimeConfigUpdate,
) -> Result<Option<AtariRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-atari")]
    if let Some(atari) = machine.as_any_mut().downcast_mut::<AtariMachine>() {
        let parsed_model = match update.model.as_deref() {
            None => None,
            Some(raw) => Some(parse_atari_model_strict(raw)?),
        };
        let parsed_region = match update.region.as_deref() {
            None => None,
            Some(raw) => Some(parse_atari_region_strict(raw)?),
        };
        let parsed_ctrl = match update.controller.as_deref() {
            None => None,
            Some(raw) => Some(parse_atari_controller_strict(raw)?),
        };
        let parsed_pokey = match update.pokey.as_deref() {
            None => None,
            Some(raw) => Some(parse_atari_pokey_strict(raw)?),
        };
        let prev = atari.config();
        let prev_hw = atari.active_hardware();
        let next = AtariConfig {
            model: parsed_model.unwrap_or(prev.model),
            region: parsed_region.unwrap_or(prev.region),
            phosphor_blend: update.phosphor_blend.unwrap_or(prev.phosphor_blend),
            artifact_colors: update.artifact_colors.unwrap_or(prev.artifact_colors),
            controller: parsed_ctrl.unwrap_or(prev.controller),
            pokey: parsed_pokey.unwrap_or(prev.pokey),
            hsc_enabled: update.hsc_enabled.unwrap_or(prev.hsc_enabled),
        };
        let clear_rewind = atari.set_config(next);
        let dimensions_changed = prev_hw != atari.active_hardware() || prev.region != next.region;
        return Ok(Some(snapshot_atari_machine(
            atari,
            dimensions_changed,
            clear_rewind,
        )));
    }
    let _ = (machine, update);
    Ok(None)
}

/// Clears optional local BYO Atari 7800 BIOS (`a7800-bios`) on a live [`AtariMachine`].
pub fn clear_atari_firmware(
    machine: &mut dyn NativeMachine,
    slot_id: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-atari")]
    if let Some(atari) = machine.as_any_mut().downcast_mut::<AtariMachine>() {
        atari.clear_firmware(slot_id)?;
        return Ok(true);
    }
    let _ = (machine, slot_id);
    Ok(false)
}

/// Exports writable Atari save bytes (`1=HSC_NVRAM`, `2=SAVEKEY_EEPROM`) from a live [`AtariMachine`].
#[must_use]
pub fn export_atari_media_bytes(machine: &dyn NativeMachine, slot_id: u8) -> Option<Vec<u8>> {
    #[cfg(feature = "sys-atari")]
    if let Some(atari) = machine.as_any().downcast_ref::<AtariMachine>() {
        return Some(atari.export_media_bytes(slot_id));
    }
    let _ = (machine, slot_id);
    None
}

/// Returns whether Atari save slot `slot_id` (`1=HSC_NVRAM`, `2=SAVEKEY_EEPROM`) has unsaved writes.
#[must_use]
pub fn atari_media_slot_dirty(machine: &dyn NativeMachine, slot_id: u8) -> bool {
    #[cfg(feature = "sys-atari")]
    if let Some(atari) = machine.as_any().downcast_ref::<AtariMachine>() {
        return atari.media_slot_dirty(slot_id);
    }
    let _ = (machine, slot_id);
    false
}

/// Runtime configuration patch applied to a live `SystemId::Lynx` [`NativeMachine`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LynxRuntimeConfigUpdate {
    pub model: Option<String>,
    pub orientation: Option<String>,
    pub auto_rotate_controls: Option<bool>,
    pub lcd_color_correction: Option<bool>,
    pub lcd_grid: Option<bool>,
    pub bios_mode: Option<String>,
}

impl LynxRuntimeConfigUpdate {
    /// Returns `true` when no Atari Lynx runtime fields are set in this update.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.orientation.is_none()
            && self.auto_rotate_controls.is_none()
            && self.lcd_color_correction.is_none()
            && self.lcd_grid.is_none()
            && self.bios_mode.is_none()
    }
}

/// Snapshot of live `SystemId::Lynx` runtime configuration returned by
/// [`apply_lynx_runtime_config`] and [`inspect_lynx_runtime_config`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LynxRuntimeConfigSnapshot {
    pub model: String,
    pub orientation: String,
    pub effective_orientation: String,
    pub is_vertical: bool,
    pub auto_rotate_controls: bool,
    pub lcd_color_correction: bool,
    pub lcd_grid: bool,
    pub bios_mode: String,
    pub byo_bios_loaded: bool,
    pub byo_bios_active: bool,
    pub dimensions_changed: bool,
    pub clear_rewind: bool,
}

#[cfg(feature = "sys-lynx")]
fn parse_lynx_model_strict(raw: &str) -> Result<LynxModel, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "lynx1" | "lynx-1" | "lynx-i" | "mono" | "1" => Ok(LynxModel::Lynx1),
        "lynx2" | "lynx-2" | "lynx-ii" | "stereo" | "2" => Ok(LynxModel::Lynx2),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Atari Lynx model '{raw}' (expected 'lynx1' or 'lynx2')"
        ))),
    }
}

#[cfg(feature = "sys-lynx")]
fn parse_lynx_orientation_strict(raw: &str) -> Result<LynxOrientation, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(LynxOrientation::Auto),
        "normal" | "landscape" | "horizontal" | "none" | "0" => Ok(LynxOrientation::Normal),
        "left-90" | "left90" | "left" | "ccw" | "270" => Ok(LynxOrientation::Left90),
        "right-90" | "right90" | "right" | "cw" | "90" => Ok(LynxOrientation::Right90),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Atari Lynx orientation '{raw}' (expected 'auto', 'normal', 'left-90', or 'right-90')"
        ))),
    }
}

#[cfg(feature = "sys-lynx")]
fn parse_lynx_bios_mode_strict(raw: &str) -> Result<LynxBiosMode, NativeEngineError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(LynxBiosMode::Auto),
        "hle" | "clean-room" => Ok(LynxBiosMode::Hle),
        "bios" | "rom" | "byo" => Ok(LynxBiosMode::Bios),
        _ => Err(NativeEngineError::Config(format!(
            "unknown Atari Lynx BIOS mode '{raw}' (expected 'auto', 'hle', or 'bios')"
        ))),
    }
}

#[cfg(feature = "sys-lynx")]
fn snapshot_lynx_machine(
    lynx: &LynxMachine,
    dimensions_changed: bool,
    clear_rewind: bool,
) -> LynxRuntimeConfigSnapshot {
    let cfg = lynx.config();
    let eff = lynx.effective_orientation();
    LynxRuntimeConfigSnapshot {
        model: String::from(cfg.model.as_str()),
        orientation: String::from(cfg.orientation.as_str()),
        effective_orientation: String::from(eff.as_str()),
        is_vertical: eff.is_vertical(),
        auto_rotate_controls: cfg.auto_rotate_controls,
        lcd_color_correction: cfg.lcd_color_correction,
        lcd_grid: cfg.lcd_grid,
        bios_mode: String::from(cfg.bios_mode.as_str()),
        byo_bios_loaded: lynx.bus().byo_boot_rom.is_some(),
        byo_bios_active: lynx.bus().byo_boot_active(),
        dimensions_changed,
        clear_rewind,
    }
}

/// Inspects the active Atari Lynx runtime configuration of a concrete [`NativeMachine`].
#[must_use]
pub fn inspect_lynx_runtime_config(
    machine: &dyn NativeMachine,
) -> Option<LynxRuntimeConfigSnapshot> {
    #[cfg(feature = "sys-lynx")]
    if let Some(lynx) = machine.as_any().downcast_ref::<LynxMachine>() {
        return Some(snapshot_lynx_machine(lynx, false, false));
    }
    let _ = machine;
    None
}

/// Atomically validates and applies a [`LynxRuntimeConfigUpdate`] to a live [`LynxMachine`].
pub fn apply_lynx_runtime_config(
    machine: &mut dyn NativeMachine,
    update: &LynxRuntimeConfigUpdate,
) -> Result<Option<LynxRuntimeConfigSnapshot>, NativeEngineError> {
    #[cfg(feature = "sys-lynx")]
    if let Some(lynx) = machine.as_any_mut().downcast_mut::<LynxMachine>() {
        let parsed_model = match update.model.as_deref() {
            None => None,
            Some(raw) => Some(parse_lynx_model_strict(raw)?),
        };
        let parsed_orientation = match update.orientation.as_deref() {
            None => None,
            Some(raw) => Some(parse_lynx_orientation_strict(raw)?),
        };
        let parsed_bios = match update.bios_mode.as_deref() {
            None => None,
            Some(raw) => Some(parse_lynx_bios_mode_strict(raw)?),
        };
        let prev = lynx.config();
        let prev_eff = lynx.effective_orientation();
        let next = LynxConfig {
            model: parsed_model.unwrap_or(prev.model),
            orientation: parsed_orientation.unwrap_or(prev.orientation),
            auto_rotate_controls: update
                .auto_rotate_controls
                .unwrap_or(prev.auto_rotate_controls),
            lcd_color_correction: update
                .lcd_color_correction
                .unwrap_or(prev.lcd_color_correction),
            lcd_grid: update.lcd_grid.unwrap_or(prev.lcd_grid),
            bios_mode: parsed_bios.unwrap_or(prev.bios_mode),
        };
        let clear_rewind = lynx.set_config(next);
        let next_eff = lynx.effective_orientation();
        let dimensions_changed = prev_eff.dimensions() != next_eff.dimensions();
        return Ok(Some(snapshot_lynx_machine(
            lynx,
            dimensions_changed,
            clear_rewind,
        )));
    }
    let _ = (machine, update);
    Ok(None)
}

/// Clears optional local BYO Atari Lynx Boot ROM (`lynx-boot`) on a live [`LynxMachine`].
pub fn clear_lynx_firmware(
    machine: &mut dyn NativeMachine,
    slot_id: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-lynx")]
    if let Some(lynx) = machine.as_any_mut().downcast_mut::<LynxMachine>() {
        lynx.clear_firmware(slot_id)?;
        return Ok(true);
    }
    let _ = (machine, slot_id);
    Ok(false)
}

/// Exports media bytes (`0=CART`, `1=EEPROM`) from a live [`LynxMachine`].
#[must_use]
pub fn export_lynx_media_bytes(machine: &dyn NativeMachine, slot_id: u8) -> Option<Vec<u8>> {
    #[cfg(feature = "sys-lynx")]
    if let Some(lynx) = machine.as_any().downcast_ref::<LynxMachine>() {
        return Some(lynx.export_media_bytes(slot_id));
    }
    let _ = (machine, slot_id);
    None
}

/// Returns whether Atari Lynx EEPROM slot `slot_id` (`1=EEPROM`) has unsaved writes.
#[must_use]
pub fn lynx_media_slot_dirty(machine: &dyn NativeMachine, slot_id: u8) -> bool {
    #[cfg(feature = "sys-lynx")]
    if let Some(lynx) = machine.as_any().downcast_ref::<LynxMachine>() {
        return lynx.media_slot_dirty(slot_id);
    }
    let _ = (machine, slot_id);
    false
}

/// Stages a companion `.cue` track file (`name`, `bytes`) on a live DOS, FM Towns, or Mega-CD machine.
pub fn stage_cue_track(machine: &mut dyn NativeMachine, name: &str, bytes: Vec<u8>) -> bool {
    #[cfg(feature = "sys-dos")]
    if let Some(dos) = machine.as_any_mut().downcast_mut::<DosMachine>() {
        dos.mount_cue_track(name, bytes);
        return true;
    }
    #[cfg(feature = "sys-fmtowns")]
    if let Some(ft) = machine.as_any_mut().downcast_mut::<FmTownsMachine>() {
        ft.mount_cue_track(name.to_string(), bytes);
        return true;
    }
    #[cfg(feature = "sys-mcd")]
    if let Some(mcd) = machine.as_any_mut().downcast_mut::<McdMachine>() {
        mcd.mount_cue_track(name, bytes);
        return true;
    }
    let _ = (machine, name, bytes);
    false
}

/// Finalizes a previously staged `.cue` manifest on a live DOS, FM Towns, or Mega-CD machine.
pub fn load_staged_cue_manifest(
    machine: &mut dyn NativeMachine,
    cue_text: &str,
) -> Result<bool, NativeEngineError> {
    #[cfg(feature = "sys-dos")]
    if let Some(dos) = machine.as_any_mut().downcast_mut::<DosMachine>() {
        dos.load_cue_manifest(cue_text)?;
        return Ok(true);
    }
    #[cfg(feature = "sys-fmtowns")]
    if let Some(ft) = machine.as_any_mut().downcast_mut::<FmTownsMachine>() {
        ft.load_cue_manifest(cue_text)?;
        return Ok(true);
    }
    #[cfg(feature = "sys-mcd")]
    if let Some(mcd) = machine.as_any_mut().downcast_mut::<McdMachine>() {
        mcd.load_cue_manifest(cue_text)?;
        return Ok(true);
    }
    let _ = (machine, cue_text);
    Ok(false)
}

/// Returns the [`DebugInspector`] interface for a live [`NativeMachine`], including concrete
/// engines (`DosMachine`, `FmTownsMachine`) whose `DebugInspector` impl is exposed by downcast.
pub fn machine_inspector(machine: &mut dyn NativeMachine) -> Option<&mut dyn DebugInspector> {
    #[cfg(feature = "sys-dos")]
    if machine.as_any().is::<DosMachine>() {
        return machine
            .as_any_mut()
            .downcast_mut::<DosMachine>()
            .map(|m| m as &mut dyn DebugInspector);
    }
    #[cfg(feature = "sys-fmtowns")]
    if machine.as_any().is::<FmTownsMachine>() {
        return machine
            .as_any_mut()
            .downcast_mut::<FmTownsMachine>()
            .map(|m| m as &mut dyn DebugInspector);
    }
    machine.inspector()
}

#[cfg(all(feature = "sys-dos", feature = "native-jit"))]
fn extract_json_u64_field(json: &str, key: &str) -> u64 {
    let needle = format!("\"{key}\":");
    let Some(pos) = json.find(&needle) else {
        return 0;
    };
    let rest = &json[pos + needle.len()..];
    let digits: String = rest
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<u64>().unwrap_or(0)
}

/// Inspects live Stage 2B Cranelift native JIT telemetry on a concrete [`NativeMachine`],
/// returning `Some(...)` for systems that wire a native Cranelift JIT (PSP, N64, Dreamcast,
/// Sega Saturn, Sega 32X, MS-DOS, and FM Towns).
#[must_use]
pub fn inspect_native_jit_stats(machine: &dyn NativeMachine) -> Option<NativeJitRuntimeStats> {
    #[cfg(feature = "sys-psp")]
    if let Some(psp) = machine.as_any().downcast_ref::<PspMachine>() {
        return Some(NativeJitRuntimeStats {
            enabled: psp.native_jit_enabled(),
            active: psp.native_jit().is_native_active(),
            compilations: psp.native_jit().compilations(),
            jit_hits: psp.native_jit().jit_hits(),
        });
    }
    #[cfg(feature = "sys-n64")]
    if let Some(n64) = machine.as_any().downcast_ref::<N64Machine>() {
        return Some(NativeJitRuntimeStats {
            enabled: n64.native_jit_enabled(),
            active: n64.native_jit().is_native_active(),
            compilations: n64.native_jit().compilations(),
            jit_hits: n64.native_jit().jit_hits(),
        });
    }
    #[cfg(feature = "sys-dc")]
    if let Some(dc) = machine.as_any().downcast_ref::<DcMachine>() {
        return Some(NativeJitRuntimeStats {
            enabled: dc.native_jit_enabled(),
            active: dc.native_jit().is_native_active(),
            compilations: dc.native_jit().compilations(),
            jit_hits: dc.native_jit().jit_hits(),
        });
    }
    #[cfg(feature = "sys-saturn")]
    if let Some(saturn) = machine.as_any().downcast_ref::<SaturnMachine>() {
        return Some(NativeJitRuntimeStats {
            enabled: saturn.native_jit_enabled(),
            active: saturn.master_native_jit().is_native_active()
                || saturn.slave_native_jit().is_native_active(),
            compilations: saturn.master_native_jit().compilations()
                + saturn.slave_native_jit().compilations(),
            jit_hits: saturn.master_native_jit().jit_hits() + saturn.slave_native_jit().jit_hits(),
        });
    }
    #[cfg(feature = "sys-32x")]
    if let Some(m32x) = machine.as_any().downcast_ref::<Sega32xMachine>() {
        return Some(NativeJitRuntimeStats {
            enabled: m32x.use_native_jit(),
            active: m32x.master_native_jit().is_native_active()
                || m32x.slave_native_jit().is_native_active(),
            compilations: m32x.master_native_jit().compilations()
                + m32x.slave_native_jit().compilations(),
            jit_hits: m32x.master_native_jit().jit_hits() + m32x.slave_native_jit().jit_hits(),
        });
    }
    #[cfg(all(feature = "sys-dos", feature = "native-jit"))]
    if let Some(dos) = machine.as_any().downcast_ref::<DosMachine>() {
        let enabled = dos.native_jit_enabled();
        let json = dos.jit_stats_json();
        return Some(NativeJitRuntimeStats {
            enabled,
            active: enabled && native_jit_supported(),
            compilations: extract_json_u64_field(&json, "blocksCompiled"),
            jit_hits: extract_json_u64_field(&json, "blocksExecuted"),
        });
    }
    #[cfg(all(feature = "sys-fmtowns", feature = "native-jit"))]
    if let Some(ft) = machine.as_any().downcast_ref::<FmTownsMachine>() {
        let enabled = ft.native_jit_enabled();
        let st = ft.native_jit().stats();
        return Some(NativeJitRuntimeStats {
            enabled,
            active: enabled && native_jit_supported(),
            compilations: st.native_cache.blocks_compiled,
            jit_hits: st.jit_hits,
        });
    }
    let _ = machine;
    None
}

/// Returns all system engines compiled into this `wasmulator-native-engine` build.
#[must_use]
#[allow(clippy::vec_init_then_push)]
pub fn available_systems() -> Vec<SystemId> {
    let mut out = Vec::with_capacity(31);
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
    #[cfg(feature = "sys-32x")]
    out.push(SystemId::Sega32x);
    #[cfg(feature = "sys-sms")]
    out.push(SystemId::Sms);
    #[cfg(feature = "sys-x68k")]
    out.push(SystemId::X68k);
    #[cfg(feature = "sys-pc98")]
    out.push(SystemId::Pc98);
    #[cfg(feature = "sys-n64")]
    out.push(SystemId::N64);
    #[cfg(feature = "sys-dc")]
    out.push(SystemId::Dc);
    #[cfg(feature = "sys-saturn")]
    out.push(SystemId::Saturn);
    #[cfg(feature = "sys-neogeo")]
    out.push(SystemId::NeoGeo);
    #[cfg(feature = "sys-cps")]
    out.push(SystemId::Cps);
    #[cfg(feature = "sys-ws")]
    out.push(SystemId::Ws);
    #[cfg(feature = "sys-ngp")]
    out.push(SystemId::Ngp);
    #[cfg(feature = "sys-vb")]
    out.push(SystemId::Vb);
    #[cfg(feature = "sys-dos")]
    out.push(SystemId::Dos);
    #[cfg(feature = "sys-fmtowns")]
    out.push(SystemId::FmTowns);
    #[cfg(feature = "sys-mcd")]
    out.push(SystemId::Mcd);
    #[cfg(feature = "sys-c64")]
    out.push(SystemId::C64);
    #[cfg(feature = "sys-amiga")]
    out.push(SystemId::Amiga);
    #[cfg(feature = "sys-coleco")]
    out.push(SystemId::Coleco);
    #[cfg(feature = "sys-atari")]
    out.push(SystemId::Atari);
    #[cfg(feature = "sys-lynx")]
    out.push(SystemId::Lynx);
    out
}

/// Returns canonical lowercase system slugs for `AuthOk.availableSystems` and CLI queries.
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
    #[serde(
        alias = "dcRegion",
        alias = "dc_region",
        alias = "saturnRegion",
        alias = "saturn_region",
        alias = "sega32xRegion",
        alias = "sega32x_region",
        alias = "32xRegion",
        alias = "32x_region",
        alias = "neogeoRegion",
        alias = "neogeo_region",
        alias = "cpsRegion",
        alias = "cps_region",
        alias = "mcdRegion",
        alias = "mcd_region",
        alias = "c64Region",
        alias = "c64_region",
        alias = "amigaRegion",
        alias = "amiga_region",
        alias = "colecoRegion",
        alias = "coleco_region",
        alias = "atariRegion",
        alias = "atari_region",
        default
    )]
    pub region: Option<String>,
    #[serde(rename = "internalScale", alias = "internal_scale", default)]
    pub internal_scale: Option<u8>,
    #[serde(rename = "lcdColorCorrection", alias = "lcd_color_correction", default)]
    pub lcd_color_correction: Option<bool>,
    #[serde(default)]
    pub scanlines: Option<bool>,
    #[serde(rename = "savePath", alias = "save_path", default)]
    pub save_path: Option<String>,
    #[serde(rename = "hscSavePath", alias = "hsc_save_path", default)]
    pub hsc_save_path: Option<String>,
    #[serde(rename = "auxSavePaths", alias = "aux_save_paths", default)]
    pub aux_save_paths: Option<Vec<String>>,
    #[serde(
        rename = "expansionPak",
        alias = "expansion_pak",
        alias = "n64ExpansionPak",
        alias = "n64_expansion_pak",
        default
    )]
    pub expansion_pak: Option<bool>,
    #[serde(
        rename = "rspMode",
        alias = "rsp_mode",
        alias = "n64RspMode",
        alias = "n64_rsp_mode",
        default
    )]
    pub rsp_mode: Option<String>,
    #[serde(
        rename = "rdpMode",
        alias = "rdp_mode",
        alias = "n64RdpMode",
        alias = "n64_rdp_mode",
        default
    )]
    pub rdp_mode: Option<String>,
    #[serde(
        rename = "viAaDivot",
        alias = "vi_aa_divot",
        alias = "n64ViAaDivot",
        alias = "n64_vi_aa_divot",
        default
    )]
    pub vi_aa_divot: Option<bool>,
    #[serde(
        rename = "viGamma",
        alias = "vi_gamma",
        alias = "n64ViGamma",
        alias = "n64_vi_gamma",
        default
    )]
    pub vi_gamma: Option<bool>,
    #[serde(
        rename = "widescreen16x9",
        alias = "widescreen_16x9",
        alias = "n64Widescreen16x9",
        alias = "n64_widescreen",
        alias = "dcWidescreen16x9",
        alias = "dc_widescreen",
        default
    )]
    pub widescreen_16x9: Option<bool>,
    #[serde(rename = "dcCable", alias = "dc_cable", alias = "cable", default)]
    pub dc_cable: Option<String>,
    #[serde(
        rename = "dcOitEnabled",
        alias = "dc_oit_enabled",
        alias = "oitEnabled",
        alias = "oit_enabled",
        default
    )]
    pub dc_oit_enabled: Option<bool>,
    #[serde(
        rename = "dcModifierVolumes",
        alias = "dc_modifier_volumes",
        alias = "modifierVolumes",
        alias = "modifier_volumes",
        default
    )]
    pub dc_modifier_volumes: Option<bool>,
    #[serde(
        rename = "dcShowVmuLcd",
        alias = "dc_show_vmu_lcd",
        alias = "showVmuLcd",
        alias = "show_vmu_lcd",
        default
    )]
    pub dc_show_vmu_lcd: Option<bool>,
    #[serde(
        rename = "dcMaplePorts",
        alias = "dc_maple_ports",
        alias = "maplePorts",
        alias = "maple_ports",
        default
    )]
    pub dc_maple_ports: Option<Vec<String>>,
    #[serde(rename = "saturnScale", alias = "saturn_scale", default)]
    pub saturn_scale: Option<u8>,
    #[serde(
        rename = "saturnMeshSmoothAlpha",
        alias = "saturn_mesh_smooth_alpha",
        alias = "saturnMeshSmooth",
        alias = "saturn_mesh_smooth",
        alias = "meshSmoothAlpha",
        alias = "mesh_smooth_alpha",
        default
    )]
    pub saturn_mesh_smooth: Option<bool>,
    #[serde(
        rename = "saturnDeinterlaceBob",
        alias = "saturn_deinterlace_bob",
        alias = "deinterlaceBob",
        alias = "deinterlace_bob",
        default
    )]
    pub saturn_deinterlace_bob: Option<bool>,
    #[serde(
        rename = "saturnDeinterlace",
        alias = "saturn_deinterlace",
        alias = "deinterlace",
        default
    )]
    pub saturn_deinterlace: Option<String>,
    #[serde(
        rename = "saturnCartSlot",
        alias = "saturn_cart_slot",
        alias = "cartSlot",
        alias = "cart_slot",
        default
    )]
    pub saturn_cart_slot: Option<String>,
    #[serde(rename = "saturnPadMode", alias = "saturn_pad_mode", default)]
    pub saturn_pad_mode: Option<String>,
    #[serde(rename = "saturnWasmJit", alias = "saturn_wasm_jit", default)]
    pub saturn_wasm_jit: Option<bool>,
    #[serde(
        rename = "sega32xPadMode",
        alias = "sega32x_pad_mode",
        alias = "32xPadMode",
        alias = "32x_pad_mode",
        default
    )]
    pub sega32x_pad_mode: Option<String>,
    #[serde(
        rename = "sega32xCompositeBlend",
        alias = "sega32x_composite_blend",
        alias = "32xCompositeBlend",
        alias = "32x_composite_blend",
        alias = "compositeBlend",
        alias = "composite_blend",
        default
    )]
    pub sega32x_composite_blend: Option<bool>,
    #[serde(
        rename = "sega32xWasmJit",
        alias = "sega32x_wasm_jit",
        alias = "32xWasmJit",
        alias = "32x_wasm_jit",
        default
    )]
    pub sega32x_wasm_jit: Option<bool>,
    #[serde(rename = "useWasmJit", alias = "use_wasm_jit", default)]
    pub use_wasm_jit: Option<bool>,
    #[serde(
        rename = "neogeoMachineMode",
        alias = "neogeo_machine_mode",
        alias = "neogeoMode",
        alias = "neogeo_mode",
        default
    )]
    pub neogeo_machine_mode: Option<String>,
    #[serde(rename = "neogeoCropOverscan", alias = "neogeo_crop_overscan", default)]
    pub neogeo_crop_overscan: Option<bool>,
    #[serde(rename = "neogeoSpriteLimit", alias = "neogeo_sprite_limit", default)]
    pub neogeo_sprite_limit: Option<bool>,
    #[serde(rename = "neogeoBiosMode", alias = "neogeo_bios_mode", default)]
    pub neogeo_bios_mode: Option<String>,
    #[serde(rename = "neogeoDipSwitches", alias = "neogeo_dip_switches", default)]
    pub neogeo_dip_switches: Option<u8>,
    #[serde(rename = "cpsBoard", alias = "cps_board", default)]
    pub cps_board: Option<String>,
    #[serde(rename = "cpsRotation", alias = "cps_rotation", default)]
    pub cps_rotation: Option<String>,
    #[serde(
        rename = "cpsTateRotateControls",
        alias = "cps_tate_rotate_controls",
        default
    )]
    pub cps_tate_rotate_controls: Option<bool>,
    #[serde(rename = "cpsPlayers", alias = "cps_players", default)]
    pub cps_players: Option<u8>,
    #[serde(rename = "cpsQsoundEcho", alias = "cps_qsound_echo", default)]
    pub cps_qsound_echo: Option<bool>,
    #[serde(rename = "cpsDipA", alias = "cps_dip_a", default)]
    pub cps_dip_a: Option<u8>,
    #[serde(rename = "cpsDipB", alias = "cps_dip_b", default)]
    pub cps_dip_b: Option<u8>,
    #[serde(rename = "cpsDipC", alias = "cps_dip_c", default)]
    pub cps_dip_c: Option<u8>,
    #[serde(rename = "wsModel", alias = "ws_model", default)]
    pub ws_model: Option<String>,
    #[serde(rename = "wsOrientation", alias = "ws_orientation", default)]
    pub ws_orientation: Option<String>,
    #[serde(
        rename = "wsAutoRotateControls",
        alias = "ws_auto_rotate_controls",
        default
    )]
    pub ws_auto_rotate_controls: Option<bool>,
    #[serde(
        rename = "wsLcdColorCorrection",
        alias = "ws_lcd_color_correction",
        default
    )]
    pub ws_lcd_color_correction: Option<bool>,
    #[serde(rename = "wsLcdPersistence", alias = "ws_lcd_persistence", default)]
    pub ws_lcd_persistence: Option<bool>,
    #[serde(rename = "wsMonoPalette", alias = "ws_mono_palette", default)]
    pub ws_mono_palette: Option<String>,
    #[serde(rename = "ngpModel", alias = "ngp_model", default)]
    pub ngp_model: Option<String>,
    #[serde(rename = "ngpLanguage", alias = "ngp_language", default)]
    pub ngp_language: Option<String>,
    #[serde(
        rename = "ngpLcdColorCorrection",
        alias = "ngp_lcd_color_correction",
        default
    )]
    pub ngp_lcd_color_correction: Option<bool>,
    #[serde(rename = "ngpMonoPalette", alias = "ngp_mono_palette", default)]
    pub ngp_mono_palette: Option<String>,
    #[serde(rename = "ngpBiosMode", alias = "ngp_bios_mode", default)]
    pub ngp_bios_mode: Option<String>,
    #[serde(rename = "vbStereoMode", alias = "vb_stereo_mode", default)]
    pub vb_stereo_mode: Option<String>,
    #[serde(rename = "vbEyeSelect", alias = "vb_eye_select", default)]
    pub vb_eye_select: Option<String>,
    #[serde(rename = "vbAnaglyphGhosting", alias = "vb_anaglyph_ghosting", default)]
    pub vb_anaglyph_ghosting: Option<u8>,
    #[serde(rename = "vbParallaxScale", alias = "vb_parallax_scale", default)]
    pub vb_parallax_scale: Option<u16>,
    #[serde(rename = "dosProfile", alias = "dos_profile", default)]
    pub dos_profile: Option<String>,
    #[serde(rename = "dosRamMb", alias = "dos_ram_mb", default)]
    pub dos_ram_mb: Option<u8>,
    #[serde(rename = "dosCgaComposite", alias = "dos_cga_composite", default)]
    pub dos_cga_composite: Option<bool>,
    #[serde(rename = "dosWasmJit", alias = "dos_wasm_jit", default)]
    pub dos_wasm_jit: Option<bool>,
    #[serde(rename = "fmtownsProfile", alias = "fmtowns_profile", default)]
    pub fmtowns_profile: Option<String>,
    #[serde(rename = "fmtownsRamMb", alias = "fmtowns_ram_mb", default)]
    pub fmtowns_ram_mb: Option<u8>,
    #[serde(
        rename = "fmtownsScanlineMode",
        alias = "fmtowns_scanline_mode",
        alias = "fmtownsScanlines",
        alias = "fmtowns_scanlines",
        default
    )]
    pub fmtowns_scanline_mode: Option<String>,
    #[serde(rename = "fmtownsWasmJit", alias = "fmtowns_wasm_jit", default)]
    pub fmtowns_wasm_jit: Option<bool>,
    #[serde(rename = "mcdPadMode", alias = "mcd_pad_mode", default)]
    pub mcd_pad_mode: Option<String>,
    #[serde(rename = "mcdDeinterlace", alias = "mcd_deinterlace", default)]
    pub mcd_deinterlace: Option<String>,
    #[serde(rename = "mcdDeinterlaceBob", alias = "mcd_deinterlace_bob", default)]
    pub mcd_deinterlace_bob: Option<bool>,
    #[serde(rename = "mcdCompositeBlend", alias = "mcd_composite_blend", default)]
    pub mcd_composite_blend: Option<bool>,
    #[serde(
        rename = "mcdBramCartEnabled",
        alias = "mcd_bram_cart_enabled",
        alias = "mcdBramCart",
        alias = "mcd_bram_cart",
        default
    )]
    pub mcd_bram_cart_enabled: Option<bool>,
    #[serde(rename = "c64SidModel", alias = "c64_sid_model", default)]
    pub c64_sid_model: Option<String>,
    #[serde(rename = "c64DigiBoost", alias = "c64_digi_boost", default)]
    pub c64_digi_boost: Option<bool>,
    #[serde(rename = "c64ShowBorders", alias = "c64_show_borders", default)]
    pub c64_show_borders: Option<bool>,
    #[serde(rename = "c64JoySwap", alias = "c64_joy_swap", default)]
    pub c64_joy_swap: Option<bool>,
    #[serde(rename = "c64Mouse1351", alias = "c64_mouse_1351", default)]
    pub c64_mouse_1351: Option<bool>,
    #[serde(rename = "c64TrueDrive1541", alias = "c64_true_drive_1541", default)]
    pub c64_true_drive_1541: Option<bool>,
    #[serde(rename = "amigaModel", alias = "amiga_model", default)]
    pub amiga_model: Option<String>,
    #[serde(rename = "amigaChipRamKb", alias = "amiga_chip_ram_kb", default)]
    pub amiga_chip_ram_kb: Option<u16>,
    #[serde(rename = "amigaSlowRamKb", alias = "amiga_slow_ram_kb", default)]
    pub amiga_slow_ram_kb: Option<u16>,
    #[serde(rename = "amigaFastRamMb", alias = "amiga_fast_ram_mb", default)]
    pub amiga_fast_ram_mb: Option<u8>,
    #[serde(rename = "amigaDeinterlace", alias = "amiga_deinterlace", default)]
    pub amiga_deinterlace: Option<String>,
    #[serde(
        rename = "amigaDeinterlaceBob",
        alias = "amiga_deinterlace_bob",
        default
    )]
    pub amiga_deinterlace_bob: Option<bool>,
    #[serde(rename = "amigaAudioFilter", alias = "amiga_audio_filter", default)]
    pub amiga_audio_filter: Option<String>,
    #[serde(
        rename = "amigaStereoSep",
        alias = "amiga_stereo_sep",
        alias = "amigaStereoSeparation",
        alias = "amiga_stereo_separation",
        default
    )]
    pub amiga_stereo_sep: Option<u8>,
    #[serde(rename = "amigaFloppyTurbo", alias = "amiga_floppy_turbo", default)]
    pub amiga_floppy_turbo: Option<bool>,
    #[serde(rename = "amigaCd32Pad", alias = "amiga_cd32_pad", default)]
    pub amiga_cd32_pad: Option<bool>,
    #[serde(rename = "colecoSgm", alias = "coleco_sgm", default)]
    pub coleco_sgm: Option<bool>,
    #[serde(rename = "colecoSpriteLimit", alias = "coleco_sprite_limit", default)]
    pub coleco_sprite_limit: Option<bool>,
    #[serde(
        rename = "colecoOverscanBorder",
        alias = "coleco_overscan_border",
        default
    )]
    pub coleco_overscan_border: Option<bool>,
    #[serde(rename = "colecoBiosMode", alias = "coleco_bios_mode", default)]
    pub coleco_bios_mode: Option<String>,
    #[serde(rename = "colecoController", alias = "coleco_controller", default)]
    pub coleco_controller: Option<String>,
    #[serde(rename = "atariModel", alias = "atari_model", default)]
    pub atari_model: Option<String>,
    #[serde(rename = "atariPhosphorBlend", alias = "atari_phosphor_blend", default)]
    pub atari_phosphor_blend: Option<bool>,
    #[serde(
        rename = "atariArtifactColors",
        alias = "atari_artifact_colors",
        default
    )]
    pub atari_artifact_colors: Option<bool>,
    #[serde(rename = "atariController", alias = "atari_controller", default)]
    pub atari_controller: Option<String>,
    #[serde(rename = "atariPokey", alias = "atari_pokey", default)]
    pub atari_pokey: Option<String>,
    #[serde(
        rename = "atariHsc",
        alias = "atari_hsc",
        alias = "atariHscEnabled",
        alias = "atari_hsc_enabled",
        default
    )]
    pub atari_hsc: Option<bool>,
    #[serde(rename = "lynxModel", alias = "lynx_model", default)]
    pub lynx_model: Option<String>,
    #[serde(rename = "lynxOrientation", alias = "lynx_orientation", default)]
    pub lynx_orientation: Option<String>,
    #[serde(
        rename = "lynxAutoRotateControls",
        alias = "lynx_auto_rotate_controls",
        default
    )]
    pub lynx_auto_rotate_controls: Option<bool>,
    #[serde(
        rename = "lynxLcdColorCorrection",
        alias = "lynx_lcd_color_correction",
        default
    )]
    pub lynx_lcd_color_correction: Option<bool>,
    #[serde(rename = "lynxLcdGrid", alias = "lynx_lcd_grid", default)]
    pub lynx_lcd_grid: Option<bool>,
    #[serde(rename = "lynxBiosMode", alias = "lynx_bios_mode", default)]
    pub lynx_bios_mode: Option<String>,
}

/// Instantiates any enabled native system engine behind `Box<dyn NativeMachine>`.
///
/// Uses Stage 2B Cranelift native JIT on supported systems (e.g. PSP) whenever the host
/// architecture supports it. Call [`create_native_machine_with_jit`] to explicitly control
/// whether Cranelift native JIT is preferred.
pub fn create_native_machine(
    system: SystemId,
    params: &LoadSystemParams,
) -> Result<Box<dyn NativeMachine>, NativeEngineError> {
    create_native_machine_with_jit(system, params, native_jit_supported())
}

/// Instantiates any enabled native system engine behind `Box<dyn NativeMachine>`, choosing
/// Stage 2B Cranelift native JIT on supported targets (e.g. PSP) when `prefer_cranelift` is
/// `true` and the host CPU architecture supports native JIT execution.
pub fn create_native_machine_with_jit(
    system: SystemId,
    params: &LoadSystemParams,
    prefer_cranelift: bool,
) -> Result<Box<dyn NativeMachine>, NativeEngineError> {
    let scale = params.internal_scale.unwrap_or(1).clamp(1, 4);
    let lcd_cc = params.lcd_color_correction.unwrap_or(false);
    let _ = (scale, lcd_cc, prefer_cranelift);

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
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-nes feature disabled",
            )))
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
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-msx feature disabled",
            )))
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
            Err(NativeEngineError::UnsupportedSystem(String::from(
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
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-nds feature disabled",
            )))
        }
        SystemId::Psp => {
            #[cfg(feature = "sys-psp")]
            {
                let cfg = PspConfig::default()
                    .with_internal_3d_scale(scale)
                    .with_software_3d_enabled(true)
                    .with_use_wasm_jit(false)
                    .with_headless_utility_auto_confirm(true);
                let mut machine = if prefer_cranelift && native_jit_supported() {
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
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-psp feature disabled",
            )))
        }
        SystemId::Gba => {
            #[cfg(feature = "sys-gba")]
            {
                let cfg = GbaConfig::default().with_lcd_color_correction(lcd_cc);
                Ok(Box::new(GbaMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-gba"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-gba feature disabled",
            )))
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
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-gb feature disabled",
            )))
        }
        SystemId::Psx => {
            #[cfg(feature = "sys-psx")]
            {
                let mut cfg = PsxConfig::default().with_software_3d_enabled(true);
                cfg.video.resolution_scale = scale;
                Ok(Box::new(PsxMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-psx"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-psx feature disabled",
            )))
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
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-pce feature disabled",
            )))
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
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-pc88 feature disabled",
            )))
        }
        SystemId::Md => {
            #[cfg(feature = "sys-md")]
            {
                Ok(Box::new(MdMachine::with_config(MdConfig::default())))
            }
            #[cfg(not(feature = "sys-md"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-md feature disabled",
            )))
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
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-sms feature disabled",
            )))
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
            Err(NativeEngineError::UnsupportedSystem(String::from(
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
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-pc98 feature disabled",
            )))
        }
        SystemId::N64 => {
            #[cfg(feature = "sys-n64")]
            {
                let region = params
                    .region
                    .as_deref()
                    .map(N64Region::parse_str)
                    .unwrap_or(N64Region::Auto);
                let expansion_pak = params.expansion_pak.unwrap_or_else(|| {
                    !params.profile.as_deref().is_some_and(|p| {
                        p.eq_ignore_ascii_case("4mb")
                            || p.eq_ignore_ascii_case("4m")
                            || p.eq_ignore_ascii_case("standard")
                    })
                });
                let rsp_mode = params
                    .rsp_mode
                    .as_deref()
                    .map(parse_rsp_mode)
                    .unwrap_or(RspMode::Lle);
                let rdp_mode = params
                    .rdp_mode
                    .as_deref()
                    .map(N64RdpMode::parse_str)
                    .unwrap_or(N64RdpMode::WebGpuLle);
                let cfg = N64Config {
                    region,
                    rsp_mode,
                    expansion_pak,
                    video: N64VideoOptions {
                        internal_scale: scale,
                        rdp_mode,
                        vi_aa_divot: params.vi_aa_divot.unwrap_or(true),
                        vi_gamma: params.vi_gamma.unwrap_or(true),
                        widescreen_16x9: params.widescreen_16x9.unwrap_or(false),
                    },
                    software_rdp_enabled: true,
                    use_wasm_jit: false,
                    ..N64Config::default()
                };
                let mut machine = N64Machine::with_config(cfg);
                if prefer_cranelift && native_jit_supported() {
                    machine.set_native_jit_enabled(true);
                }
                Ok(Box::new(machine))
            }
            #[cfg(not(feature = "sys-n64"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-n64 feature disabled",
            )))
        }
        SystemId::Dc => {
            #[cfg(feature = "sys-dc")]
            {
                let region = params
                    .region
                    .as_deref()
                    .map(DcRegion::parse_str)
                    .unwrap_or(DcRegion::Auto);
                let cable = params
                    .dc_cable
                    .as_deref()
                    .map(DcCableKind::parse_str)
                    .unwrap_or(DcCableKind::Vga);
                let mut maple_ports = [DcMapleSlotKind::VmuRumble; 4];
                if let Some(ref raw_ports) = params.dc_maple_ports {
                    for (idx, raw) in raw_ports.iter().take(4).enumerate() {
                        maple_ports[idx] = DcMapleSlotKind::parse_str(raw);
                    }
                }
                let cfg = DcConfig {
                    region,
                    cable,
                    maple_ports,
                    video: DcVideoOptions {
                        internal_scale: scale,
                        oit_enabled: params.dc_oit_enabled.unwrap_or(true),
                        modifier_volumes: params.dc_modifier_volumes.unwrap_or(true),
                        widescreen_16x9: params.widescreen_16x9.unwrap_or(false),
                        show_vmu_lcd: params.dc_show_vmu_lcd.unwrap_or(true),
                    },
                    software_3d_enabled: true,
                    use_wasm_jit: false,
                };
                let mut machine = DcMachine::with_config(cfg);
                if prefer_cranelift && native_jit_supported() {
                    machine.set_native_jit_enabled(true);
                }
                Ok(Box::new(machine))
            }
            #[cfg(not(feature = "sys-dc"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-dc feature disabled",
            )))
        }
        SystemId::Saturn => {
            #[cfg(feature = "sys-saturn")]
            {
                let region = params
                    .region
                    .as_deref()
                    .map(SaturnRegion::parse_str)
                    .unwrap_or(SaturnRegion::Auto);
                let cart_slot = params
                    .saturn_cart_slot
                    .as_deref()
                    .map(SaturnCartSlot::parse_str)
                    .unwrap_or(SaturnCartSlot::Auto);
                let pad_mode = params
                    .saturn_pad_mode
                    .as_deref()
                    .map(SaturnPadMode::parse_str)
                    .unwrap_or(SaturnPadMode::Standard6Btn);
                let sat_scale = params
                    .saturn_scale
                    .or(params.internal_scale)
                    .unwrap_or(1)
                    .clamp(1, 4);
                let deinterlace_bob = params.saturn_deinterlace_bob.unwrap_or_else(|| {
                    params
                        .saturn_deinterlace
                        .as_deref()
                        .is_some_and(|s| s.trim().eq_ignore_ascii_case("bob"))
                });
                let use_wasm_jit = params
                    .saturn_wasm_jit
                    .or(params.use_wasm_jit)
                    .unwrap_or(false);
                let cfg = SaturnConfig {
                    region,
                    cart_slot,
                    pad_mode,
                    video: SaturnVideoOptions {
                        internal_scale: sat_scale,
                        mesh_smooth_alpha: params.saturn_mesh_smooth.unwrap_or(false),
                        deinterlace_bob,
                    },
                    use_wasm_jit,
                };
                let mut machine = SaturnMachine::with_config(cfg);
                if prefer_cranelift && native_jit_supported() && !use_wasm_jit {
                    machine.set_native_jit_enabled(true);
                }
                Ok(Box::new(machine))
            }
            #[cfg(not(feature = "sys-saturn"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-saturn feature disabled",
            )))
        }
        SystemId::Sega32x => {
            #[cfg(feature = "sys-32x")]
            {
                let region = params
                    .region
                    .as_deref()
                    .map(parse_32x_region)
                    .unwrap_or(Sega32xRegion::Auto);
                let pad_mode = match params.sega32x_pad_mode.as_deref() {
                    Some(raw)
                        if matches!(
                            raw.trim().to_ascii_lowercase().as_str(),
                            "3button" | "3-button" | "3btn" | "3"
                        ) =>
                    {
                        Sega32xPadMode::ThreeButton
                    }
                    _ => Sega32xPadMode::SixButton,
                };
                let use_wasm_jit = params
                    .sega32x_wasm_jit
                    .or(params.use_wasm_jit)
                    .unwrap_or(false);
                let cfg = Sega32xConfig {
                    region,
                    pad_mode,
                    video_options: Sega32xVideoOptions {
                        composite_blend: params.sega32x_composite_blend.unwrap_or(false),
                    },
                    use_wasm_jit,
                };
                let mut machine = Sega32xMachine::with_config(cfg);
                if prefer_cranelift && native_jit_supported() && !use_wasm_jit {
                    machine.set_use_native_jit(true);
                }
                Ok(Box::new(machine))
            }
            #[cfg(not(feature = "sys-32x"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-32x feature disabled",
            )))
        }
        SystemId::NeoGeo => {
            #[cfg(feature = "sys-neogeo")]
            {
                let machine_mode = params
                    .neogeo_machine_mode
                    .as_deref()
                    .or(params.profile.as_deref())
                    .map(NeoGeoMachineMode::parse_str)
                    .unwrap_or(NeoGeoMachineMode::Aes);
                let region = params
                    .region
                    .as_deref()
                    .map(NeoGeoRegion::parse_str)
                    .unwrap_or(NeoGeoRegion::Us);
                let bios_mode = params
                    .neogeo_bios_mode
                    .as_deref()
                    .map(NeoGeoBiosMode::parse_str)
                    .unwrap_or(NeoGeoBiosMode::Auto);
                let cfg = NeoGeoConfig {
                    machine_mode,
                    region,
                    crop_overscan: params.neogeo_crop_overscan.unwrap_or(false),
                    sprite_limit: params.neogeo_sprite_limit.unwrap_or(true),
                    bios_mode,
                    dip_switches: params.neogeo_dip_switches.unwrap_or(0),
                };
                Ok(Box::new(NeoGeoMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-neogeo"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-neogeo feature disabled",
            )))
        }
        SystemId::Cps => {
            #[cfg(feature = "sys-cps")]
            {
                let board = params
                    .cps_board
                    .as_deref()
                    .or(params.profile.as_deref())
                    .map(CpsBoardProfile::from_slug)
                    .unwrap_or(CpsBoardProfile::Auto);
                let rotation = params
                    .cps_rotation
                    .as_deref()
                    .map(CpsRotation::from_slug)
                    .unwrap_or(CpsRotation::Normal);
                let region = params
                    .region
                    .as_deref()
                    .map(CpsRegion::from_slug)
                    .unwrap_or(CpsRegion::Us);
                let players = CpsConfig::normalize_players(params.cps_players.unwrap_or(2));
                let cfg = CpsConfig {
                    board,
                    rotation,
                    tate_rotate_controls: params.cps_tate_rotate_controls.unwrap_or(true),
                    players,
                    region,
                    qsound_echo: params.cps_qsound_echo.unwrap_or(true),
                    dip_a: params.cps_dip_a.unwrap_or(0xFF),
                    dip_b: params.cps_dip_b.unwrap_or(0xFF),
                    dip_c: params.cps_dip_c.unwrap_or(0xFF),
                };
                Ok(Box::new(CpsMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-cps"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-cps feature disabled",
            )))
        }
        SystemId::Ws => {
            #[cfg(feature = "sys-ws")]
            {
                let model = params
                    .ws_model
                    .as_deref()
                    .or(params.profile.as_deref())
                    .map(WsModel::from_slug)
                    .unwrap_or(WsModel::Auto);
                let orientation = params
                    .ws_orientation
                    .as_deref()
                    .map(WsOrientation::from_slug)
                    .unwrap_or(WsOrientation::Auto);
                let mono_palette = params
                    .ws_mono_palette
                    .as_deref()
                    .map(WsMonoPalette::from_slug)
                    .unwrap_or(WsMonoPalette::Classic);
                let cfg = WsConfig {
                    model,
                    orientation,
                    auto_rotate_controls: params.ws_auto_rotate_controls.unwrap_or(true),
                    lcd_color_correction: params
                        .ws_lcd_color_correction
                        .or(params.lcd_color_correction)
                        .unwrap_or(true),
                    lcd_persistence: params.ws_lcd_persistence.unwrap_or(false),
                    mono_palette,
                };
                Ok(Box::new(WsMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-ws"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-ws feature disabled",
            )))
        }
        SystemId::Ngp => {
            #[cfg(feature = "sys-ngp")]
            {
                let model = params
                    .ngp_model
                    .as_deref()
                    .or(params.profile.as_deref())
                    .map(NgpModel::parse_str)
                    .unwrap_or(NgpModel::Auto);
                let language = params
                    .ngp_language
                    .as_deref()
                    .map(NgpLanguage::parse_str)
                    .unwrap_or(NgpLanguage::En);
                let mono_palette = params
                    .ngp_mono_palette
                    .as_deref()
                    .map(NgpMonoPalette::parse_str)
                    .unwrap_or(NgpMonoPalette::Grayscale);
                let bios_mode = params
                    .ngp_bios_mode
                    .as_deref()
                    .map(NgpBiosMode::parse_str)
                    .unwrap_or(NgpBiosMode::Auto);
                let cfg = NgpConfig {
                    model,
                    language,
                    lcd_color_correction: params
                        .ngp_lcd_color_correction
                        .or(params.lcd_color_correction)
                        .unwrap_or(true),
                    mono_palette,
                    bios_mode,
                };
                Ok(Box::new(NgpMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-ngp"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-ngp feature disabled",
            )))
        }
        SystemId::Vb => {
            #[cfg(feature = "sys-vb")]
            {
                let stereo_mode = params
                    .vb_stereo_mode
                    .as_deref()
                    .map(VbStereoMode::from_slug)
                    .unwrap_or(VbStereoMode::AnaglyphRedCyan);
                let eye_select = params
                    .vb_eye_select
                    .as_deref()
                    .map(VbEyeSelect::from_slug)
                    .unwrap_or(VbEyeSelect::Left);
                let cfg = VbConfig {
                    stereo_mode,
                    eye_select,
                    anaglyph_ghosting: params.vb_anaglyph_ghosting.unwrap_or(0),
                    parallax_scale: params.vb_parallax_scale.unwrap_or(100),
                }
                .normalized();
                Ok(Box::new(VbMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-vb"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-vb feature disabled",
            )))
        }
        SystemId::Dos => {
            #[cfg(feature = "sys-dos")]
            {
                let profile = params
                    .dos_profile
                    .as_deref()
                    .or(params.profile.as_deref())
                    .and_then(DosProfile::from_slug)
                    .unwrap_or(DosProfile::Pc386Dx);
                let ram_mb = profile.clamp_ram_mb(
                    params
                        .dos_ram_mb
                        .unwrap_or_else(|| profile.default_ram_mb()),
                );
                let enable_native_jit = prefer_cranelift && native_jit_supported();
                let use_wasm_jit = if enable_native_jit {
                    false
                } else {
                    params.dos_wasm_jit.or(params.use_wasm_jit).unwrap_or(false)
                };
                let cfg = DosConfig {
                    profile,
                    ram_mb,
                    cga_composite: params.dos_cga_composite.unwrap_or(false),
                    use_wasm_jit,
                };
                #[allow(unused_mut)]
                let mut machine = DosMachine::with_config(cfg);
                #[cfg(feature = "native-jit")]
                if enable_native_jit {
                    machine.set_native_jit_enabled(true);
                }
                Ok(Box::new(machine))
            }
            #[cfg(not(feature = "sys-dos"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-dos feature disabled",
            )))
        }
        SystemId::FmTowns => {
            #[cfg(feature = "sys-fmtowns")]
            {
                let profile = params
                    .fmtowns_profile
                    .as_deref()
                    .or(params.profile.as_deref())
                    .and_then(FmTownsProfile::from_slug)
                    .unwrap_or(FmTownsProfile::FmTowns33);
                let ram_mb = profile.clamp_ram_mb(
                    params
                        .fmtowns_ram_mb
                        .unwrap_or_else(|| profile.default_ram_mb()),
                );
                let scanline_mode = params
                    .fmtowns_scanline_mode
                    .as_deref()
                    .map(FmTownsScanlineMode::from_slug)
                    .unwrap_or(FmTownsScanlineMode::Off);
                let enable_native_jit = prefer_cranelift && native_jit_supported();
                let use_wasm_jit = if enable_native_jit {
                    false
                } else {
                    params
                        .fmtowns_wasm_jit
                        .or(params.use_wasm_jit)
                        .unwrap_or(false)
                };
                let cfg = FmTownsConfig {
                    profile,
                    ram_mb,
                    scanline_mode,
                    use_wasm_jit,
                };
                #[allow(unused_mut)]
                let mut machine = FmTownsMachine::with_config(cfg);
                #[cfg(feature = "native-jit")]
                if enable_native_jit {
                    machine.set_native_jit_enabled(true);
                }
                Ok(Box::new(machine))
            }
            #[cfg(not(feature = "sys-fmtowns"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-fmtowns feature disabled",
            )))
        }
        SystemId::Mcd => {
            #[cfg(feature = "sys-mcd")]
            {
                let region = params
                    .region
                    .as_deref()
                    .map(McdRegion::parse_str)
                    .unwrap_or(McdRegion::Auto);
                let pad_mode = params
                    .mcd_pad_mode
                    .as_deref()
                    .map(parse_mcd_pad_mode)
                    .unwrap_or(wasmulator_mcd::McdPadMode::SixButton);
                let deinterlace_bob = params.mcd_deinterlace_bob.unwrap_or_else(|| {
                    params
                        .mcd_deinterlace
                        .as_deref()
                        .map(McdDeinterlaceMode::parse_str)
                        .is_some_and(McdDeinterlaceMode::is_bob)
                });
                let cfg = McdConfig {
                    region,
                    pad_mode,
                    video_options: McdVideoOptions {
                        deinterlace_bob,
                        composite_blend: params.mcd_composite_blend.unwrap_or(false),
                    },
                    bram_cart_enabled: params.mcd_bram_cart_enabled.unwrap_or(true),
                };
                Ok(Box::new(McdMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-mcd"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-mcd feature disabled",
            )))
        }
        SystemId::C64 => {
            #[cfg(feature = "sys-c64")]
            {
                let cfg = C64Config {
                    region: params
                        .region
                        .as_deref()
                        .map(C64Region::from_slug)
                        .unwrap_or(C64Region::Pal),
                    sid_model: params
                        .c64_sid_model
                        .as_deref()
                        .map(sid_model_from_slug)
                        .unwrap_or(SidModel::Mos6581),
                    digi_boost: params.c64_digi_boost.unwrap_or(false),
                    show_borders: params.c64_show_borders.unwrap_or(true),
                    joy_swap: params.c64_joy_swap.unwrap_or(false),
                    mouse_1351: params.c64_mouse_1351.unwrap_or(false),
                    true_drive_1541: params.c64_true_drive_1541.unwrap_or(false),
                };
                Ok(Box::new(C64Machine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-c64"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-c64 feature disabled",
            )))
        }
        SystemId::Amiga => {
            #[cfg(feature = "sys-amiga")]
            {
                let model = params
                    .amiga_model
                    .as_deref()
                    .or(params.profile.as_deref())
                    .and_then(AmigaModel::from_slug)
                    .unwrap_or(AmigaModel::Amiga500);
                let deinterlace = params
                    .amiga_deinterlace
                    .as_deref()
                    .map(AmigaDeinterlaceMode::from_slug)
                    .or_else(|| {
                        params
                            .amiga_deinterlace_bob
                            .map(AmigaDeinterlaceMode::from_bob)
                    })
                    .unwrap_or(AmigaDeinterlaceMode::Weave);
                let cfg = AmigaConfig {
                    model,
                    region: params
                        .region
                        .as_deref()
                        .map(AmigaRegion::from_slug)
                        .unwrap_or(AmigaRegion::Pal),
                    chip_ram_kb: params
                        .amiga_chip_ram_kb
                        .unwrap_or_else(|| model.default_chip_ram_kb()),
                    slow_ram_kb: params
                        .amiga_slow_ram_kb
                        .unwrap_or_else(|| model.default_slow_ram_kb()),
                    fast_ram_mb: params
                        .amiga_fast_ram_mb
                        .unwrap_or_else(|| model.default_fast_ram_mb()),
                    deinterlace,
                    audio_filter: params
                        .amiga_audio_filter
                        .as_deref()
                        .map(AmigaAudioFilterMode::from_slug)
                        .unwrap_or(AmigaAudioFilterMode::Auto),
                    stereo_separation: params.amiga_stereo_sep.unwrap_or(70).min(100),
                    floppy_turbo: params.amiga_floppy_turbo.unwrap_or(false),
                    cd32_pad: params.amiga_cd32_pad.unwrap_or(false),
                }
                .normalized();
                Ok(Box::new(AmigaMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-amiga"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-amiga feature disabled",
            )))
        }
        SystemId::Coleco => {
            #[cfg(feature = "sys-coleco")]
            {
                let cfg = ColecoConfig {
                    region: params
                        .region
                        .as_deref()
                        .map(ColecoRegion::from_slug)
                        .unwrap_or(ColecoRegion::Ntsc),
                    sgm: params.coleco_sgm.unwrap_or(false),
                    sprite_limit: params.coleco_sprite_limit.unwrap_or(true),
                    overscan_border: params.coleco_overscan_border.unwrap_or(false),
                    bios_mode: params
                        .coleco_bios_mode
                        .as_deref()
                        .map(ColecoBiosMode::from_slug)
                        .unwrap_or(ColecoBiosMode::Auto),
                    controller: params
                        .coleco_controller
                        .as_deref()
                        .map(ColecoControllerMode::from_slug)
                        .unwrap_or(ColecoControllerMode::Standard),
                };
                Ok(Box::new(ColecoMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-coleco"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-coleco feature disabled",
            )))
        }
        SystemId::Atari => {
            #[cfg(feature = "sys-atari")]
            {
                let cfg = AtariConfig {
                    model: params
                        .atari_model
                        .as_deref()
                        .or(params.profile.as_deref())
                        .map(AtariModel::from_slug)
                        .unwrap_or(AtariModel::Auto),
                    region: params
                        .region
                        .as_deref()
                        .map(AtariRegion::from_slug)
                        .unwrap_or(AtariRegion::Ntsc),
                    phosphor_blend: params.atari_phosphor_blend.unwrap_or(false),
                    artifact_colors: params.atari_artifact_colors.unwrap_or(false),
                    controller: params
                        .atari_controller
                        .as_deref()
                        .map(AtariController::from_slug)
                        .unwrap_or(AtariController::Joystick),
                    pokey: params
                        .atari_pokey
                        .as_deref()
                        .map(AtariPokeyMode::from_slug)
                        .unwrap_or(AtariPokeyMode::Auto),
                    hsc_enabled: params.atari_hsc.unwrap_or(true),
                };
                Ok(Box::new(AtariMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-atari"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-atari feature disabled",
            )))
        }
        SystemId::Lynx => {
            #[cfg(feature = "sys-lynx")]
            {
                let cfg = LynxConfig {
                    model: params
                        .lynx_model
                        .as_deref()
                        .or(params.profile.as_deref())
                        .map(LynxModel::from_slug)
                        .unwrap_or(LynxModel::Lynx2),
                    orientation: params
                        .lynx_orientation
                        .as_deref()
                        .map(LynxOrientation::from_slug)
                        .unwrap_or(LynxOrientation::Auto),
                    auto_rotate_controls: params.lynx_auto_rotate_controls.unwrap_or(true),
                    lcd_color_correction: params
                        .lynx_lcd_color_correction
                        .or(params.lcd_color_correction)
                        .unwrap_or(true),
                    lcd_grid: params.lynx_lcd_grid.unwrap_or(false),
                    bios_mode: params
                        .lynx_bios_mode
                        .as_deref()
                        .map(LynxBiosMode::from_slug)
                        .unwrap_or(LynxBiosMode::Auto),
                };
                Ok(Box::new(LynxMachine::with_config(cfg)))
            }
            #[cfg(not(feature = "sys-lynx"))]
            Err(NativeEngineError::UnsupportedSystem(String::from(
                "sys-lynx feature disabled",
            )))
        }
    }
}

/// Default silent Red Book CD-DA track length (`4s` = `300` sectors @ 75 Hz) substituted when a
/// `.cue` sheet references optional missing `AUDIO` track files alongside a valid Track 01 data
/// track.
#[cfg(any(
    feature = "sys-psx",
    feature = "sys-pce",
    feature = "sys-saturn",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd"
))]
const SILENT_AUDIO_FALLBACK_SECTORS: u64 = 300;

/// Zero-allocation silent Red Book CD-DA audio backing storage used when a `.cue` sheet
/// references optional missing `AUDIO`-only track files (e.g. omitted `.wav` tracks) while
/// Track 01 data exists cleanly.
#[cfg(any(
    feature = "sys-psx",
    feature = "sys-pce",
    feature = "sys-saturn",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd"
))]
struct SilentAudioBlockStorage {
    len: u64,
}

#[cfg(any(
    feature = "sys-psx",
    feature = "sys-pce",
    feature = "sys-saturn",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd"
))]
impl SilentAudioBlockStorage {
    fn for_cue_file(cf: &wasmulator_cdrom_drive::CueFile) -> Self {
        let max_index_lba = cf
            .tracks
            .iter()
            .flat_map(|t| t.indices.iter().map(|&(_, lba)| u64::from(lba)))
            .max()
            .unwrap_or(0);
        let total_sectors = max_index_lba.saturating_add(SILENT_AUDIO_FALLBACK_SECTORS);
        let len = total_sectors.saturating_mul(wasmulator_cdrom_drive::RAW_SECTOR_SIZE as u64);
        Self { len }
    }
}

#[cfg(any(
    feature = "sys-psx",
    feature = "sys-pce",
    feature = "sys-saturn",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd"
))]
impl BlockStorage for SilentAudioBlockStorage {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(
        &mut self,
        offset: u64,
        out: &mut [u8],
    ) -> Result<usize, wasmulator_core_api::StorageError> {
        if offset > self.len {
            return Err(wasmulator_core_api::StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.len,
            });
        }
        let avail = (self.len - offset) as usize;
        let n = out.len().min(avail);
        out[..n].fill(0);
        Ok(n)
    }
}

/// Opens all backing track files declared by `sheet`, warning and substituting silent zero-filled
/// Red Book audio storage when an optional `AUDIO`-only track file (track number `> 1`) is missing
/// and Track 01 is a valid `MODE1`/`MODE2` data track. Always hard-fails if Track 01 or any data
/// track file is missing or unreadable.
#[cfg(any(
    feature = "sys-psx",
    feature = "sys-pce",
    feature = "sys-saturn",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd"
))]
pub fn open_cue_track_files<F, E>(
    sheet: &wasmulator_cdrom_drive::CueSheet,
    mut open_track: F,
) -> Result<Vec<Box<dyn BlockStorage>>, NativeEngineError>
where
    F: FnMut(&str) -> Result<Box<dyn BlockStorage>, E>,
    E: std::fmt::Display,
{
    let has_data_track_01 = sheet
        .files
        .iter()
        .flat_map(|f| &f.tracks)
        .any(|t| t.number == 1 && t.mode.is_data());

    let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(sheet.files.len());
    for cf in &sheet.files {
        let is_optional_audio_only = has_data_track_01
            && !cf.tracks.is_empty()
            && cf.tracks.iter().all(|t| t.number > 1 && t.mode.is_audio());
        match open_track(&cf.filename) {
            Ok(storage) => files.push(storage),
            Err(err) if is_optional_audio_only => {
                eprintln!(
                    "warning: missing optional .cue Red Book audio track '{}' ({err}); substituting silent audio track",
                    cf.filename
                );
                files.push(Box::new(SilentAudioBlockStorage::for_cue_file(cf)));
            }
            Err(err) => {
                return Err(NativeEngineError::Media(format!(
                    "failed to open .cue track '{}': {err}",
                    cf.filename
                )));
            }
        }
    }
    Ok(files)
}

/// Mounts a multi-track `.cue` disc into a PSX, PCE, or Saturn [`NativeMachine`], resolving sibling
/// track files through `open_track`. Returns `Ok(true)` if handled as a `.cue` disc, or `Ok(false)`
/// if `system` does not require special `.cue` multi-track mounting.
pub fn mount_cue_disc<F, E>(
    machine: &mut dyn NativeMachine,
    system: SystemId,
    cue_text: &str,
    mut open_track: F,
) -> Result<bool, NativeEngineError>
where
    F: FnMut(&str) -> Result<Box<dyn BlockStorage>, E>,
    E: std::fmt::Display,
{
    #[cfg(feature = "sys-psx")]
    if system == SystemId::Psx {
        let sheet = wasmulator_cdrom_drive::parse_cue(cue_text)
            .map_err(|e| NativeEngineError::Media(format!("invalid PSX .cue: {e}")))?;
        let files = open_cue_track_files(&sheet, &mut open_track)?;
        if let Some(psx) = machine.as_any_mut().downcast_mut::<PsxMachine>() {
            psx.mount_cue_disc(cue_text, files)?;
            return Ok(true);
        }
    }

    #[cfg(feature = "sys-pce")]
    if system == SystemId::Pce {
        let sheet = wasmulator_cdrom_drive::parse_cue(cue_text)
            .map_err(|e| NativeEngineError::Media(format!("invalid PCE .cue: {e}")))?;
        let files = open_cue_track_files(&sheet, &mut open_track)?;
        if let Some(pce) = machine.as_any_mut().downcast_mut::<PceMachine>() {
            pce.mount_cue_disc(cue_text, files)?;
            return Ok(true);
        }
    }

    #[cfg(feature = "sys-saturn")]
    if system == SystemId::Saturn {
        let sheet = wasmulator_cdrom_drive::parse_cue(cue_text)
            .map_err(|e| NativeEngineError::Media(format!("invalid Saturn .cue: {e}")))?;
        let files = open_cue_track_files(&sheet, &mut open_track)?;
        if let Some(saturn) = machine.as_any_mut().downcast_mut::<SaturnMachine>() {
            saturn.mount_cue(cue_text, files)?;
            return Ok(true);
        }
    }

    #[cfg(feature = "sys-dos")]
    if system == SystemId::Dos {
        let sheet = wasmulator_cdrom_drive::parse_cue(cue_text)
            .map_err(|e| NativeEngineError::Media(format!("invalid DOS .cue: {e}")))?;
        let files = open_cue_track_files(&sheet, &mut open_track)?;
        if let Some(dos) = machine.as_any_mut().downcast_mut::<DosMachine>() {
            let disc = wasmulator_cdrom_drive::OpenedDisc::open_cue(cue_text, files)
                .map_err(|e| NativeEngineError::Media(format!("failed to open DOS .cue: {e}")))?;
            dos.bus_mut().storage.cdrom =
                wasmulator_cdrom_drive::DiscTray::with_disc(Box::new(disc));
            dos.bus_mut().storage.atapi.reset();
            return Ok(true);
        }
    }

    #[cfg(feature = "sys-fmtowns")]
    if system == SystemId::FmTowns {
        let sheet = wasmulator_cdrom_drive::parse_cue(cue_text)
            .map_err(|e| NativeEngineError::Media(format!("invalid FM Towns .cue: {e}")))?;
        let files = open_cue_track_files(&sheet, &mut open_track)?;
        if let Some(ft) = machine.as_any_mut().downcast_mut::<FmTownsMachine>() {
            let disc =
                wasmulator_cdrom_drive::OpenedDisc::open_cue(cue_text, files).map_err(|e| {
                    NativeEngineError::Media(format!("failed to open FM Towns .cue: {e}"))
                })?;
            ft.bus_mut().storage.cdc.tray =
                wasmulator_cdrom_drive::DiscTray::with_disc(Box::new(disc));
            ft.bus_mut().storage.cdc.cdda_playing = false;
            ft.bus_mut().storage.cdc.cdda_sector_valid = false;
            return Ok(true);
        }
    }

    #[cfg(feature = "sys-mcd")]
    if system == SystemId::Mcd {
        let sheet = wasmulator_cdrom_drive::parse_cue(cue_text)
            .map_err(|e| NativeEngineError::Media(format!("invalid Mega-CD .cue: {e}")))?;
        let files = open_cue_track_files(&sheet, &mut open_track)?;
        if let Some(mcd) = machine.as_any_mut().downcast_mut::<McdMachine>() {
            mcd.mount_cue_files(cue_text, files)?;
            return Ok(true);
        }
    }

    let _ = (machine, system, cue_text, &mut open_track);
    Ok(false)
}

/// Companion track opener closure used by [`M3uDiscSource::CueSheet`].
pub type CueTrackOpener<'a> = Box<dyn FnMut(&str) -> Result<Box<dyn BlockStorage>, String> + 'a>;

/// Resolved backing source for a single entry inside a multi-disc `.m3u` playlist.
pub enum M3uDiscSource<'a> {
    /// Single-file optical image (`.iso`, `.bin`, `.chd`) opened via [`BlockStorage`].
    SingleFile(Box<dyn BlockStorage>),
    /// Multi-track `.cue` sheet with its UTF-8 text and a jailed companion track opener.
    CueSheet {
        cue_text: String,
        open_track: CueTrackOpener<'a>,
    },
}

/// Mounts a multi-disc `.m3u` playlist into a Mega-CD, PSX, or Saturn [`NativeMachine`],
/// resolving every playlist entry through `open_entry`.
///
/// Returns `Ok(true)` if handled as an `.m3u` playlist for `system`, or `Ok(false)` if
/// `system` does not support `.m3u` multi-disc mounting.
pub fn mount_m3u_playlist<'a, F, E>(
    machine: &mut dyn NativeMachine,
    system: SystemId,
    m3u_text: &str,
    mut open_entry: F,
) -> Result<bool, NativeEngineError>
where
    F: FnMut(&str) -> Result<M3uDiscSource<'a>, E>,
    E: std::fmt::Display,
{
    #[cfg(any(feature = "sys-mcd", feature = "sys-psx", feature = "sys-saturn"))]
    if matches!(system, SystemId::Mcd | SystemId::Psx | SystemId::Saturn) {
        let playlist = wasmulator_cdrom_drive::parse_m3u(m3u_text);
        if playlist.entries.is_empty() {
            return Err(NativeEngineError::Media(String::from(
                "empty .m3u playlist",
            )));
        }

        let mut discs: Vec<Box<dyn wasmulator_cdrom_drive::CdImage>> =
            Vec::with_capacity(playlist.entries.len());
        for entry in &playlist.entries {
            let source = open_entry(entry).map_err(|e| {
                NativeEngineError::Media(format!("failed to open .m3u entry '{entry}': {e}"))
            })?;
            let disc: Box<dyn wasmulator_cdrom_drive::CdImage> = match source {
                M3uDiscSource::SingleFile(storage) => {
                    let opened =
                        wasmulator_cdrom_drive::OpenedDisc::open_auto(storage).map_err(|e| {
                            NativeEngineError::Media(format!(
                                "failed to open .m3u disc '{entry}': {e}"
                            ))
                        })?;
                    Box::new(opened)
                }
                M3uDiscSource::CueSheet {
                    cue_text,
                    mut open_track,
                } => {
                    let sheet = wasmulator_cdrom_drive::parse_cue(&cue_text).map_err(|e| {
                        NativeEngineError::Media(format!(
                            "invalid .cue sheet '{entry}' in .m3u: {e}"
                        ))
                    })?;
                    let files = open_cue_track_files(&sheet, &mut *open_track)?;
                    let opened = wasmulator_cdrom_drive::OpenedDisc::open_cue(&cue_text, files)
                        .map_err(|e| {
                            NativeEngineError::Media(format!(
                                "failed to open .cue '{entry}' in .m3u: {e}"
                            ))
                        })?;
                    Box::new(opened)
                }
            };
            discs.push(disc);
        }

        match system {
            #[cfg(feature = "sys-mcd")]
            SystemId::Mcd => {
                if let Some(mcd) = machine.as_any_mut().downcast_mut::<McdMachine>() {
                    mcd.mount_multi_disc(discs)?;
                    return Ok(true);
                }
            }
            #[cfg(feature = "sys-psx")]
            SystemId::Psx => {
                if let Some(psx) = machine.as_any_mut().downcast_mut::<PsxMachine>() {
                    let mut iter = discs.into_iter();
                    if let Some(first) = iter.next() {
                        psx.mount_opened_disc(first)?;
                        for extra in iter {
                            psx.bus_mut().cdrom.tray.add_disc(extra);
                        }
                        return Ok(true);
                    }
                }
            }
            #[cfg(feature = "sys-saturn")]
            SystemId::Saturn => {
                if let Some(saturn) = machine.as_any_mut().downcast_mut::<SaturnMachine>() {
                    let mut iter = discs.into_iter();
                    if let Some(first) = iter.next() {
                        saturn.mount_disc_image(first, false)?;
                        for extra in iter {
                            saturn.bus_mut().cdblock.tray.add_disc(extra);
                        }
                        return Ok(true);
                    }
                }
            }
            _ => {}
        }
    }

    let _ = (machine, system, m3u_text, &mut open_entry);
    Ok(false)
}

/// Mounts a multi-track Dreamcast `.gdi` disc into a `SystemId::Dc` [`NativeMachine`], resolving
/// sibling track files through `open_track`. Returns `Ok(true)` if handled as a `.gdi` disc, or
/// `Ok(false)` if `system` is not Dreamcast.
pub fn mount_gdi_disc<F, E>(
    machine: &mut dyn NativeMachine,
    system: SystemId,
    gdi_text: &str,
    mut open_track: F,
) -> Result<bool, NativeEngineError>
where
    F: FnMut(&str) -> Result<Box<dyn BlockStorage>, E>,
    E: std::fmt::Display,
{
    #[cfg(feature = "sys-dc")]
    if system == SystemId::Dc {
        let sheet = wasmulator_cdrom_drive::parse_gdi(gdi_text)
            .map_err(|e| NativeEngineError::Media(format!("invalid Dreamcast .gdi: {e}")))?;
        let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(sheet.tracks.len());
        for track in &sheet.tracks {
            files.push(
                open_track(&track.filename).map_err(|e| NativeEngineError::Media(e.to_string()))?,
            );
        }
        if let Some(dc) = machine.as_any_mut().downcast_mut::<DcMachine>() {
            dc.mount_gdi(gdi_text, files)?;
            return Ok(true);
        }
    }

    let _ = (machine, system, gdi_text, &mut open_track);
    Ok(false)
}

/// Mounts a clean-room synthetic smoke ROM/ELF into `machine` for self-tests and live server
/// conformance checks with zero copyrighted assets.
pub fn mount_synthetic_smoke(
    machine: &mut dyn NativeMachine,
    system: SystemId,
) -> Result<(), NativeEngineError> {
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
        #[cfg(feature = "sys-n64")]
        SystemId::N64 => {
            let rom = wasmulator_n64::build_synthetic_smoke_z64();
            machine.mount_media(0, Box::new(MemoryBlockStorage::new_read_only(rom)))?;
        }
        // `DcMachine`, `SaturnMachine`, `Sega32xMachine`, `NeoGeoMachine`, `CpsMachine`, `WsMachine`,
        // `NgpMachine`, `VbMachine`, `DosMachine`, `FmTownsMachine`, `McdMachine`, `C64Machine`,
        // `AmigaMachine`, `ColecoMachine`, `AtariMachine`, and `LynxMachine` preload their
        // clean-room built-in smoke/HLE workloads.
        SystemId::Dc
        | SystemId::Saturn
        | SystemId::Sega32x
        | SystemId::NeoGeo
        | SystemId::Cps
        | SystemId::Ws
        | SystemId::Ngp
        | SystemId::Vb
        | SystemId::Dos
        | SystemId::FmTowns
        | SystemId::Mcd
        | SystemId::C64
        | SystemId::Amiga
        | SystemId::Coleco
        | SystemId::Atari
        | SystemId::Lynx => {}
        _ => {}
    }
    Ok(())
}

/// Allocates an [`OwnedFramebuffer`] sized to fit all displays described by `desc`.
#[must_use]
pub fn allocate_framebuffer_for_descriptor(desc: &SystemDescriptor) -> OwnedFramebuffer {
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

/// Builds a clean-room minimal iNES NROM test ROM (`16 KiB PRG + 8 KiB CHR`) that configures
/// the NES PPU backdrop palette and spins deterministically so live server tests can boot NES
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
/// ARM9/ARM7 `B .` for dual-display (`display_id = 0` & `1`) testing.
#[cfg(feature = "sys-nds")]
#[must_use]
pub fn build_synthetic_nds_rom() -> Vec<u8> {
    let arm9_base = 0x0200_0000u32;
    let arm7_base = 0x0238_0000u32;
    let arm9_off: usize = 0x8000;
    let arm7_off: usize = 0xA000;
    let total_len: usize = 0x10000;

    let arm9_code: [u32; 4] = [0xE3A0_0000, 0xE280_0001, 0xEAFF_FFFD, 0xEAFF_FFFE];
    let arm7_code: [u32; 2] = [0xE3A0_0000, 0xEAFF_FFFE];

    let mut rom = vec![0u8; total_len];
    rom[0x000..0x00C].copy_from_slice(b"WMLT_SRVR_ND");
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

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::{FrameContext, InputFrame, VecAudioSink};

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

    #[cfg(feature = "sys-n64")]
    #[test]
    fn n64_factory_runs_smoke_all_endians_config_and_native_jit() {
        use wasmulator_n64::{build_synthetic_smoke_z64, convert_z64_endian, RomEndian};

        // 1. Default NTSC 8 MiB Expansion Pak + Cranelift native JIT when host supports it
        let params = LoadSystemParams {
            system: String::from("n64"),
            region: Some(String::from("ntsc")),
            expansion_pak: Some(true),
            rsp_mode: Some(String::from("lle")),
            rdp_mode: Some(String::from("webgpu-lle")),
            internal_scale: Some(2),
            ..Default::default()
        };
        let mut machine = create_native_machine_with_jit(SystemId::N64, &params, true).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::N64);
        mount_synthetic_smoke(machine.as_mut(), SystemId::N64).unwrap();
        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            let stats = machine.run_frame(&mut ctx).unwrap();
            assert!(stats.cycles_executed > 0);
        }
        let meta = fb.meta(0).expect("N64 display 0");
        assert!(meta.presented);
        assert!(meta.width >= 320 && meta.height >= 240);

        let jit_stats = inspect_native_jit_stats(machine.as_ref()).expect("N64 JIT stats");
        assert_eq!(jit_stats.enabled, native_jit_supported());

        // 2. PAL 4 MiB + HLE RSP/RDP + .v64 / .n64 endianness normalization + save/mempak slots
        let pal_params = LoadSystemParams {
            system: String::from("n64"),
            region: Some(String::from("pal")),
            expansion_pak: Some(false),
            rsp_mode: Some(String::from("hle")),
            rdp_mode: Some(String::from("hle")),
            ..Default::default()
        };
        let mut pal_m = create_native_machine_with_jit(SystemId::N64, &pal_params, false).unwrap();
        let pal_jit = inspect_native_jit_stats(pal_m.as_ref()).expect("N64 JIT stats");
        assert!(!pal_jit.enabled);
        let z64 = build_synthetic_smoke_z64();
        for endian in [RomEndian::Z64, RomEndian::V64, RomEndian::N64] {
            let img = convert_z64_endian(&z64, endian);
            pal_m
                .mount_media(0, Box::new(MemoryBlockStorage::new_read_only(img)))
                .unwrap();
            pal_m
                .mount_media(
                    1,
                    Box::new(MemoryBlockStorage::new_writable(vec![0u8; 2048])),
                )
                .unwrap();
            pal_m
                .mount_media(
                    2,
                    Box::new(MemoryBlockStorage::new_writable(vec![0u8; 32 * 1024])),
                )
                .unwrap();
            let mut pfb = allocate_framebuffer_for_descriptor(pal_m.descriptor());
            let mut paudio = VecAudioSink::with_capacity_frames(2048);
            pfb.begin_frame();
            let mut pctx = FrameContext::new(&input, &mut pfb, &mut paudio);
            let pstats = pal_m.run_frame(&mut pctx).unwrap();
            assert!(pstats.cycles_executed > 0);
        }
    }

    #[test]
    fn synthetic_nes_rom_boots_and_renders_frame() {
        let params = LoadSystemParams {
            system: String::from("nes"),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::Nes, &params).unwrap();
        mount_synthetic_smoke(machine.as_mut(), SystemId::Nes).unwrap();
        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(2048);
        let input = InputFrame::neutral();
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        let stats = machine.run_frame(&mut ctx).unwrap();
        assert!(stats.cycles_executed > 0);
        let meta = fb.meta(0).expect("NES display 0");
        assert!(meta.presented);
        assert_eq!((meta.width, meta.height), (256, 240));
    }

    #[test]
    fn jit_backend_resolution_matches_host_arch() {
        assert_eq!(resolve_jit_backend(false), JitBackendKind::IrInterpreter);
        let expected = if native_jit_supported() {
            JitBackendKind::Cranelift
        } else {
            JitBackendKind::IrInterpreter
        };
        assert_eq!(resolve_jit_backend(true), expected);
    }

    #[cfg(feature = "sys-n64")]
    #[test]
    fn apply_n64_runtime_config_updates_all_fields_and_rejects_invalid_atomically() {
        let params = LoadSystemParams {
            system: String::from("n64"),
            ..Default::default()
        };
        let mut machine = create_native_machine_with_jit(SystemId::N64, &params, false).unwrap();

        let update = N64RuntimeConfigUpdate {
            rsp_mode: Some(String::from("hle")),
            rdp_mode: Some(String::from("hle")),
            expansion_pak: Some(false),
            region: Some(String::from("pal")),
            internal_scale: Some(4),
            vi_aa_divot: Some(false),
            vi_gamma: Some(false),
            widescreen_16x9: Some(true),
            controller_paks: vec![
                (0, String::from("rumble")),
                (1, String::from("none")),
                (2, String::from("mempak")),
                (3, String::from("rumble")),
            ],
        };
        let snap = apply_n64_runtime_config(machine.as_mut(), &update)
            .unwrap()
            .expect("N64 snapshot");
        assert_eq!(snap.rsp_mode, "hle");
        assert_eq!(snap.rdp_mode, "hle");
        assert!(!snap.expansion_pak);
        assert!(snap.rdram_resized);
        assert_eq!(snap.region, "pal");
        assert_eq!(snap.internal_scale, 4);
        assert!(!snap.vi_aa_divot);
        assert!(!snap.vi_gamma);
        assert!(snap.widescreen_16x9);
        assert_eq!(snap.controller_paks, ["rumble", "none", "mempak", "rumble"]);

        // Invalid pak must fail atomically without mutating prior RSP mode.
        let bad = N64RuntimeConfigUpdate {
            rsp_mode: Some(String::from("lle")),
            controller_paks: vec![(0, String::from("bogus-pak"))],
            ..Default::default()
        };
        assert!(apply_n64_runtime_config(machine.as_mut(), &bad).is_err());
        let after_err = inspect_n64_runtime_config(machine.as_ref()).expect("N64 snapshot");
        assert_eq!(after_err.rsp_mode, "hle");
        assert_eq!(after_err.controller_paks[0], "rumble");
    }

    #[cfg(feature = "sys-dc")]
    #[test]
    fn dc_factory_runs_smoke_elf_vmu_dual_display_and_native_jit() {
        use wasmulator_dc::{build_sh4_elf, build_synthetic_smoke_bin, DC_VMU_BYTES};

        // 1. Default VGA 60 Hz + built-in SH-4 smoke workload + Cranelift native JIT when supported
        let params = LoadSystemParams {
            system: String::from("dc"),
            region: Some(String::from("ntsc-u")),
            dc_cable: Some(String::from("vga")),
            internal_scale: Some(2),
            dc_oit_enabled: Some(true),
            dc_modifier_volumes: Some(true),
            dc_show_vmu_lcd: Some(true),
            ..Default::default()
        };
        let mut machine = create_native_machine_with_jit(SystemId::Dc, &params, true).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Dc);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Dc).unwrap();

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            let stats = machine.run_frame(&mut ctx).unwrap();
            assert!(stats.cycles_executed > 0);
        }
        let d0 = fb.meta(0).expect("DC primary PVR2 display 0");
        assert!(d0.presented);
        assert_eq!((d0.width, d0.height), (640, 480));
        let d1 = fb.meta(1).expect("DC VMU LCD display 1");
        assert!(d1.presented);
        assert_eq!((d1.width, d1.height), (48, 32));

        let jit_stats = inspect_native_jit_stats(machine.as_ref()).expect("DC JIT stats");
        assert_eq!(jit_stats.enabled, native_jit_supported());

        // 2. Mount SH-4 ELF + 128 KiB writable VMU A1 + PAL Composite cable with IR interpreter
        let pal_params = LoadSystemParams {
            system: String::from("dc"),
            region: Some(String::from("pal")),
            dc_cable: Some(String::from("composite")),
            ..Default::default()
        };
        let mut pal_m = create_native_machine_with_jit(SystemId::Dc, &pal_params, false).unwrap();
        let pal_jit = inspect_native_jit_stats(pal_m.as_ref()).expect("DC JIT stats");
        assert!(!pal_jit.enabled);
        let elf = build_sh4_elf(0x8C01_0000, &build_synthetic_smoke_bin());
        pal_m
            .mount_media(0, Box::new(MemoryBlockStorage::new_read_only(elf)))
            .unwrap();
        pal_m
            .mount_media(
                1,
                Box::new(MemoryBlockStorage::new_writable(vec![0u8; DC_VMU_BYTES])),
            )
            .unwrap();
        let mut pfb = allocate_framebuffer_for_descriptor(pal_m.descriptor());
        let mut paudio = VecAudioSink::with_capacity_frames(2048);
        pfb.begin_frame();
        let mut pctx = FrameContext::new(&input, &mut pfb, &mut paudio);
        let pstats = pal_m.run_frame(&mut pctx).unwrap();
        assert!(pstats.cycles_executed > 0);
    }

    #[cfg(feature = "sys-dc")]
    #[test]
    fn apply_dc_runtime_config_updates_all_fields_and_rejects_invalid_atomically() {
        let params = LoadSystemParams {
            system: String::from("dc"),
            ..Default::default()
        };
        let mut machine = create_native_machine_with_jit(SystemId::Dc, &params, false).unwrap();

        let update = DcRuntimeConfigUpdate {
            region: Some(String::from("pal")),
            cable: Some(String::from("rgb")),
            internal_scale: Some(3),
            oit_enabled: Some(false),
            modifier_volumes: Some(false),
            widescreen_16x9: Some(true),
            show_vmu_lcd: Some(false),
            maple_ports: vec![
                (0, String::from("vmu-only")),
                (1, String::from("rumble-only")),
                (2, String::from("none")),
                (3, String::from("vmu-rumble")),
            ],
        };
        let snap = apply_dc_runtime_config(machine.as_mut(), &update)
            .unwrap()
            .expect("DC snapshot");
        assert_eq!(snap.region, "pal");
        assert_eq!(snap.cable, "rgb");
        assert!(snap.timing_changed);
        assert_eq!(snap.internal_scale, 3);
        assert!(!snap.oit_enabled);
        assert!(!snap.modifier_volumes);
        assert!(snap.widescreen_16x9);
        assert!(!snap.show_vmu_lcd);
        assert_eq!(
            snap.maple_ports,
            ["vmu-only", "rumble-only", "none", "vmu-rumble"]
        );

        // Invalid Maple slot must fail atomically without mutating prior region/cable.
        let bad = DcRuntimeConfigUpdate {
            region: Some(String::from("ntsc-j")),
            maple_ports: vec![(0, String::from("bogus-device"))],
            ..Default::default()
        };
        assert!(apply_dc_runtime_config(machine.as_mut(), &bad).is_err());
        let after_err = inspect_dc_runtime_config(machine.as_ref()).expect("DC snapshot");
        assert_eq!(after_err.region, "pal");
        assert_eq!(after_err.cable, "rgb");
        assert_eq!(after_err.maple_ports[0], "vmu-only");
    }

    #[cfg(feature = "sys-dc")]
    #[test]
    fn load_system_params_accepts_dc_region_alias_and_preserves_primary_region_key() {
        use serde::de::value::{Error as DeError, MapDeserializer, StrDeserializer};
        use serde::de::{Deserializer, IntoDeserializer, Visitor};

        /// Minimal `serde` value adapter that supports both `String` and `Option<String>` fields.
        struct FlexStr<'a>(&'a str);
        impl<'de> IntoDeserializer<'de, DeError> for FlexStr<'de> {
            type Deserializer = Self;
            fn into_deserializer(self) -> Self::Deserializer {
                self
            }
        }
        impl<'de> Deserializer<'de> for FlexStr<'de> {
            type Error = DeError;
            fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
                StrDeserializer::new(self.0).deserialize_any(visitor)
            }
            fn deserialize_option<V: Visitor<'de>>(
                self,
                visitor: V,
            ) -> Result<V::Value, Self::Error> {
                visitor.visit_some(StrDeserializer::new(self.0))
            }
            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf unit unit_struct newtype_struct seq tuple
                tuple_struct map struct enum identifier ignored_any
            }
        }

        // Deserializing camelCase `dcRegion` (as sent by Web/Server clients) must populate `region`.
        let from_camel = LoadSystemParams::deserialize(MapDeserializer::<_, DeError>::new(
            [
                ("system", FlexStr("dc")),
                ("dcRegion", FlexStr("pal")),
                ("dcCable", FlexStr("rgb")),
            ]
            .into_iter(),
        ))
        .expect("dcRegion alias should deserialize");
        assert_eq!(from_camel.region.as_deref(), Some("pal"));
        assert_eq!(from_camel.dc_cable.as_deref(), Some("rgb"));

        // Primary key `"region"` and snake_case `"dc_region"` both deserialize cleanly.
        let from_primary = LoadSystemParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("system", FlexStr("dc")), ("region", FlexStr("ntsc-j"))].into_iter(),
        ))
        .expect("primary region key should deserialize");
        assert_eq!(from_primary.region.as_deref(), Some("ntsc-j"));

        let from_snake = LoadSystemParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("system", FlexStr("dc")), ("dc_region", FlexStr("ntsc-u"))].into_iter(),
        ))
        .expect("dc_region alias should deserialize");
        assert_eq!(from_snake.region.as_deref(), Some("ntsc-u"));

        // Creating a Dreamcast machine from `dcRegion: "pal"` preserves PAL region selection.
        let machine =
            create_native_machine_with_jit(SystemId::Dc, &from_camel, false).expect("DC machine");
        let snap = inspect_dc_runtime_config(machine.as_ref()).expect("DC runtime config");
        assert_eq!(snap.region, "pal");
        assert_eq!(snap.cable, "rgb");
    }

    #[cfg(feature = "sys-saturn")]
    #[test]
    fn saturn_factory_runs_smoke_cue_firmware_bup_config_and_native_jit() {
        use wasmulator_saturn::{
            build_sh2_elf, build_synthetic_saturn_cue_and_tracks, build_synthetic_smoke_bin,
            SATURN_BIOS_BYTES, SATURN_BOOT_ENTRY_PC, SATURN_BUP_INT_BYTES,
        };

        let params = LoadSystemParams {
            system: String::from("saturn"),
            region: Some(String::from("ntsc-u")),
            saturn_scale: Some(2),
            saturn_mesh_smooth: Some(true),
            saturn_deinterlace_bob: Some(true),
            saturn_cart_slot: Some(String::from("ram-4m")),
            saturn_pad_mode: Some(String::from("3d-pad")),
            ..Default::default()
        };
        let mut machine = create_native_machine_with_jit(SystemId::Saturn, &params, true).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Saturn);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Saturn).unwrap();

        let snap0 = inspect_saturn_runtime_config(machine.as_ref()).expect("Saturn config");
        assert_eq!(snap0.region, "ntsc-u");
        assert_eq!(snap0.cart_slot, "ram-4m");
        assert_eq!(snap0.pad_mode, "3d-pad");
        assert_eq!(snap0.internal_scale, 2);
        assert!(snap0.mesh_smooth_alpha);
        assert!(snap0.deinterlace_bob);
        assert_eq!(snap0.deinterlace, "bob");

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            let stats = machine.run_frame(&mut ctx).unwrap();
            assert!(stats.cycles_executed > 0);
        }
        let d0 = fb.meta(0).expect("Saturn display 0");
        assert!(d0.presented);
        assert!(d0.width >= 320 && d0.height >= 224);

        let jit_stats = inspect_native_jit_stats(machine.as_ref()).expect("Saturn JIT stats");
        assert_eq!(jit_stats.enabled, native_jit_supported());

        // Atomic runtime config update + invalid cart rejection
        let upd = SaturnRuntimeConfigUpdate {
            region: Some(String::from("pal")),
            cart_slot: Some(String::from("ram-1m")),
            pad_mode: Some(String::from("standard-6btn")),
            internal_scale: Some(4),
            mesh_smooth_alpha: Some(false),
            deinterlace_bob: Some(false),
            use_wasm_jit: Some(false),
        };
        let snap1 = apply_saturn_runtime_config(machine.as_mut(), &upd)
            .unwrap()
            .expect("Saturn updated");
        assert_eq!(snap1.region, "pal");
        assert_eq!(snap1.cart_slot, "ram-1m");
        assert_eq!(snap1.pad_mode, "standard-6btn");
        assert_eq!(snap1.internal_scale, 4);
        assert!(!snap1.mesh_smooth_alpha);
        assert!(!snap1.deinterlace_bob);
        assert!(snap1.clear_rewind);

        let bad = SaturnRuntimeConfigUpdate {
            region: Some(String::from("ntsc-j")),
            cart_slot: Some(String::from("bogus-cart")),
            ..Default::default()
        };
        assert!(apply_saturn_runtime_config(machine.as_mut(), &bad).is_err());
        assert_eq!(
            inspect_saturn_runtime_config(machine.as_ref())
                .unwrap()
                .region,
            "pal"
        );

        // Mount .cue multi-track disc, SH-2 BE ELF, optional BYO saturn-bios, and 32 KiB BUP save.
        let mut ir_m =
            create_native_machine_with_jit(SystemId::Saturn, &LoadSystemParams::default(), false)
                .unwrap();
        let (cue_text, track01, track02) = build_synthetic_saturn_cue_and_tracks(
            "CLEAN-ROOM SATURN",
            "JTUE",
            &build_synthetic_smoke_bin(),
            8,
        );
        let mounted = mount_cue_disc(ir_m.as_mut(), SystemId::Saturn, &cue_text, |name| {
            let bytes = if name.contains("01") {
                track01.clone()
            } else {
                track02.clone()
            };
            Ok::<Box<dyn BlockStorage>, std::io::Error>(Box::new(
                MemoryBlockStorage::new_read_only(bytes),
            ))
        })
        .unwrap();
        assert!(mounted);
        ir_m.mount_firmware("saturn-bios", vec![0u8; SATURN_BIOS_BYTES])
            .unwrap();
        ir_m.mount_media(
            1,
            Box::new(MemoryBlockStorage::new_writable(vec![
                0u8;
                SATURN_BUP_INT_BYTES
            ])),
        )
        .unwrap();
        let elf = build_sh2_elf(
            SATURN_BOOT_ENTRY_PC,
            SATURN_BOOT_ENTRY_PC,
            &build_synthetic_smoke_bin(),
        );
        ir_m.mount_media(0, Box::new(MemoryBlockStorage::new_read_only(elf)))
            .unwrap();
        let mut sfb = allocate_framebuffer_for_descriptor(ir_m.descriptor());
        let mut saudio = VecAudioSink::with_capacity_frames(2048);
        sfb.begin_frame();
        let mut sctx = FrameContext::new(&input, &mut sfb, &mut saudio);
        assert!(ir_m.run_frame(&mut sctx).unwrap().cycles_executed > 0);
    }

    #[cfg(feature = "sys-32x")]
    #[test]
    fn sega32x_factory_runs_smoke_firmware_sram_config_and_native_jit() {
        use wasmulator_32x::{
            build_synthetic_32x_smoke_rom, SEGA32X_BOOT_G_BYTES, SEGA32X_BOOT_M_BYTES,
            SEGA32X_BOOT_S_BYTES,
        };

        let params = LoadSystemParams {
            system: String::from("32x"),
            region: Some(String::from("ntsc-u")),
            sega32x_pad_mode: Some(String::from("6button")),
            sega32x_composite_blend: Some(true),
            ..Default::default()
        };
        let mut machine = create_native_machine_with_jit(SystemId::Sega32x, &params, true).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Sega32x);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Sega32x).unwrap();

        let snap0 = inspect_sega32x_runtime_config(machine.as_ref()).expect("32X config");
        assert_eq!(snap0.region, "ntsc-u");
        assert_eq!(snap0.pad_mode, "6button");
        assert!(snap0.composite_blend);

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            let stats = machine.run_frame(&mut ctx).unwrap();
            assert!(stats.cycles_executed > 0);
        }
        let d0 = fb.meta(0).expect("32X display 0");
        assert!(d0.presented);
        assert_eq!((d0.width, d0.height), (320, 224));

        let jit_stats = inspect_native_jit_stats(machine.as_ref()).expect("32X JIT stats");
        assert_eq!(jit_stats.enabled, native_jit_supported());

        // Atomic runtime config update + invalid pad mode rejection
        let upd = Sega32xRuntimeConfigUpdate {
            region: Some(String::from("pal")),
            pad_mode: Some(String::from("3button")),
            composite_blend: Some(false),
            use_wasm_jit: Some(false),
        };
        let snap1 = apply_sega32x_runtime_config(machine.as_mut(), &upd)
            .unwrap()
            .expect("32X updated");
        assert_eq!(snap1.region, "pal");
        assert_eq!(snap1.pad_mode, "3button");
        assert!(!snap1.composite_blend);
        assert!(snap1.timing_changed);

        let bad = Sega32xRuntimeConfigUpdate {
            region: Some(String::from("ntsc-j")),
            pad_mode: Some(String::from("9button")),
            ..Default::default()
        };
        assert!(apply_sega32x_runtime_config(machine.as_mut(), &bad).is_err());
        assert_eq!(
            inspect_sega32x_runtime_config(machine.as_ref())
                .unwrap()
                .region,
            "pal"
        );

        // Mount .32x ROM + optional BYO 32x-g / 32x-m / 32x-s firmware + writable SRAM slot 1.
        let mut ir_m =
            create_native_machine_with_jit(SystemId::Sega32x, &LoadSystemParams::default(), false)
                .unwrap();
        ir_m.mount_firmware("32x-g", vec![0u8; SEGA32X_BOOT_G_BYTES])
            .unwrap();
        ir_m.mount_firmware("32x-m", vec![0u8; SEGA32X_BOOT_M_BYTES])
            .unwrap();
        ir_m.mount_firmware("32x-s", vec![0u8; SEGA32X_BOOT_S_BYTES])
            .unwrap();
        ir_m.mount_media(
            0,
            Box::new(MemoryBlockStorage::new_read_only(
                build_synthetic_32x_smoke_rom(),
            )),
        )
        .unwrap();
        ir_m.mount_media(
            1,
            Box::new(MemoryBlockStorage::new_writable(vec![0u8; 8192])),
        )
        .unwrap();
        let mut fb2 = allocate_framebuffer_for_descriptor(ir_m.descriptor());
        let mut audio2 = VecAudioSink::with_capacity_frames(2048);
        fb2.begin_frame();
        let mut ctx2 = FrameContext::new(&input, &mut fb2, &mut audio2);
        assert!(ir_m.run_frame(&mut ctx2).unwrap().cycles_executed > 0);
    }

    #[cfg(feature = "sys-saturn")]
    #[test]
    fn mount_cue_disc_substitutes_silent_missing_audio_tracks_and_hard_fails_missing_track01() {
        use wasmulator_cdrom_drive::RAW_SECTOR_SIZE;
        use wasmulator_saturn::{build_synthetic_saturn_iso, build_synthetic_smoke_bin};

        let iso_bytes = build_synthetic_saturn_iso(
            "CLEAN-ROOM AUDIO FALLBACK",
            "JTUE",
            &build_synthetic_smoke_bin(),
        );
        let cue_with_missing_wav = concat!(
            "FILE \"game.iso\" BINARY\n",
            "  TRACK 01 MODE1/2048\n",
            "    INDEX 01 00:00:00\n",
            "    POSTGAP 00:02:00\n",
            "FILE \"02_TITLE.WAV\" WAVE\n",
            "  TRACK 02 AUDIO\n",
            "    PREGAP 00:12:00\n",
            "    INDEX 01 00:00:00\n",
            "FILE \"03_PAUSE.WAV\" WAVE\n",
            "  TRACK 03 AUDIO\n",
            "    PREGAP 00:01:00\n",
            "    INDEX 01 00:00:00\n",
        );

        let mut machine =
            create_native_machine_with_jit(SystemId::Saturn, &LoadSystemParams::default(), false)
                .unwrap();
        let mounted = mount_cue_disc(
            machine.as_mut(),
            SystemId::Saturn,
            cue_with_missing_wav,
            |name| {
                if name == "game.iso" {
                    Ok::<Box<dyn BlockStorage>, std::io::Error>(Box::new(
                        MemoryBlockStorage::new_read_only(iso_bytes.clone()),
                    ))
                } else {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("missing track {name}"),
                    ))
                }
            },
        )
        .expect("missing optional Red Book audio tracks should substitute silence");
        assert!(mounted);

        // Verify Track 01 data exists and Track 02/03 audio sectors read all-zero silence.
        let sat = machine
            .as_any_mut()
            .downcast_mut::<SaturnMachine>()
            .unwrap();
        let disc = sat
            .bus_mut()
            .cdblock
            .tray
            .active_disc_mut()
            .expect("Saturn disc mounted");
        let toc = disc.toc().clone();
        assert_eq!(toc.tracks.len(), 3);
        let tr2 = toc.track(2).expect("track 2");
        assert!(tr2.mode.is_audio());
        assert!(tr2.backed_sectors > 0);
        let mut raw = [0xAAu8; RAW_SECTOR_SIZE];
        disc.read_sector_2352(tr2.index1_lba, &mut raw)
            .expect("read silent track 2 sector");
        assert!(
            raw.iter().all(|&b| b == 0),
            "silent audio track must be zeroed"
        );

        // Machine must still boot and execute frames cleanly.
        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(2048);
        let input = InputFrame::neutral();
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        assert!(machine.run_frame(&mut ctx).unwrap().cycles_executed > 0);

        // Hard-fail if Track 01 data file is missing!
        let mut fail_m =
            create_native_machine_with_jit(SystemId::Saturn, &LoadSystemParams::default(), false)
                .unwrap();
        let err = mount_cue_disc(
            fail_m.as_mut(),
            SystemId::Saturn,
            cue_with_missing_wav,
            |name| {
                Err::<Box<dyn BlockStorage>, std::io::Error>(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("missing {name}"),
                ))
            },
        )
        .expect_err("missing Track 01 data track must hard-fail");
        assert!(
            err.to_string().contains("game.iso"),
            "unexpected error: {err}"
        );

        // Hard-fail if a missing track > 1 is a DATA track rather than AUDIO.
        let cue_two_data = concat!(
            "FILE \"game.iso\" BINARY\n",
            "  TRACK 01 MODE1/2048\n",
            "    INDEX 01 00:00:00\n",
            "FILE \"extra_data.bin\" BINARY\n",
            "  TRACK 02 MODE2/2352\n",
            "    INDEX 01 00:00:00\n",
        );
        let err2 = mount_cue_disc(fail_m.as_mut(), SystemId::Saturn, cue_two_data, |name| {
            if name == "game.iso" {
                Ok::<Box<dyn BlockStorage>, std::io::Error>(Box::new(
                    MemoryBlockStorage::new_read_only(iso_bytes.clone()),
                ))
            } else {
                Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("missing {name}"),
                ))
            }
        })
        .expect_err("missing non-audio data track must hard-fail");
        assert!(
            err2.to_string().contains("extra_data.bin"),
            "unexpected error: {err2}"
        );
    }

    #[cfg(feature = "sys-saturn")]
    #[test]
    fn saturn_inspect_native_jit_stats_aggregates_master_and_slave_sh2() {
        let mut machine =
            create_native_machine_with_jit(SystemId::Saturn, &LoadSystemParams::default(), true)
                .unwrap();
        mount_synthetic_smoke(machine.as_mut(), SystemId::Saturn).unwrap();

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..8 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            machine.run_frame(&mut ctx).unwrap();
        }

        let stats = inspect_native_jit_stats(machine.as_ref()).expect("Saturn JIT stats");
        let sat = machine.as_any().downcast_ref::<SaturnMachine>().unwrap();
        let expected_compilations =
            sat.master_native_jit().compilations() + sat.slave_native_jit().compilations();
        let expected_hits = sat.master_native_jit().jit_hits() + sat.slave_native_jit().jit_hits();
        assert_eq!(stats.enabled, sat.native_jit_enabled());
        assert_eq!(
            stats.active,
            sat.master_native_jit().is_native_active() || sat.slave_native_jit().is_native_active()
        );
        assert_eq!(stats.compilations, expected_compilations);
        assert_eq!(stats.jit_hits, expected_hits);
        if native_jit_supported() {
            assert!(stats.enabled);
            if sat.slave_native_jit().jit_hits() > 0 {
                assert!(
                    stats.jit_hits > sat.master_native_jit().jit_hits(),
                    "Saturn JIT hits must include Slave SH-2 hits"
                );
            }
        }
    }

    #[cfg(feature = "sys-neogeo")]
    #[test]
    fn neogeo_factory_runs_smoke_bios_saves_crop_config_and_dual_cpu_inspector() {
        use wasmulator_neogeo::{
            build_clean_room_hle_bios, build_synthetic_smoke_rom, firmware_ids, media_slots,
            NeoGeoMachineMode, NeoGeoRegion, NEOGEO_MEMCARD_BYTES, NEOGEO_NVRAM_BYTES,
        };

        let params = LoadSystemParams {
            system: String::from("neogeo"),
            neogeo_machine_mode: Some(String::from("mvs")),
            region: Some(String::from("jp")),
            neogeo_crop_overscan: Some(true),
            neogeo_sprite_limit: Some(false),
            neogeo_bios_mode: Some(String::from("hle")),
            neogeo_dip_switches: Some(0x2A),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::NeoGeo, &params).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::NeoGeo);
        mount_synthetic_smoke(machine.as_mut(), SystemId::NeoGeo).unwrap();

        let snap0 = inspect_neogeo_runtime_config(machine.as_ref()).expect("Neo Geo config");
        assert_eq!(snap0.machine_mode, "mvs");
        assert_eq!(snap0.region, "jp");
        assert!(snap0.crop_overscan);
        assert!(!snap0.sprite_limit);
        assert_eq!(snap0.bios_mode, "hle");
        assert_eq!(snap0.dip_switches, 0x2A);
        assert_eq!((snap0.output_width, snap0.output_height), (304, 224));

        // Step frames in cropped 304×224 MVS mode.
        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            let stats = machine.run_frame(&mut ctx).unwrap();
            assert!(stats.cycles_executed > 0);
        }
        let d0 = fb.meta(0).expect("Neo Geo display 0");
        assert!(d0.presented);
        assert_eq!((d0.width, d0.height), (304, 224));

        // Dual-CPU DebugInspector exposes 68000 (0) + Z80 (1).
        let insp = machine.inspector().expect("Neo Geo DebugInspector");
        assert_eq!(insp.cpu_count(), 2);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "D0"));
        assert!(insp.read_registers(1).iter().any(|r| r.name == "AF"));

        // Atomic runtime config update (switch back to AES US 320×224, 96-sprite limit) + invalid rejection.
        let upd = NeoGeoRuntimeConfigUpdate {
            machine_mode: Some(String::from("aes")),
            region: Some(String::from("us")),
            crop_overscan: Some(false),
            sprite_limit: Some(true),
            bios_mode: Some(String::from("auto")),
            dip_switches: Some(0x00),
        };
        let snap1 = apply_neogeo_runtime_config(machine.as_mut(), &upd)
            .unwrap()
            .expect("Neo Geo updated");
        assert_eq!(snap1.machine_mode, "aes");
        assert_eq!(snap1.region, "us");
        assert!(!snap1.crop_overscan);
        assert!(snap1.sprite_limit);
        assert_eq!(snap1.bios_mode, "auto");
        assert_eq!(snap1.dip_switches, 0x00);
        assert_eq!((snap1.output_width, snap1.output_height), (320, 224));
        assert!(snap1.clear_rewind);
        assert!(snap1.dimensions_changed);

        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
        let d0_full = fb.meta(0).expect("Neo Geo full display 0");
        assert_eq!((d0_full.width, d0_full.height), (320, 224));

        let bad = NeoGeoRuntimeConfigUpdate {
            machine_mode: Some(String::from("mvs")),
            bios_mode: Some(String::from("bogus-bios")),
            ..Default::default()
        };
        assert!(apply_neogeo_runtime_config(machine.as_mut(), &bad).is_err());
        assert_eq!(
            inspect_neogeo_runtime_config(machine.as_ref())
                .unwrap()
                .machine_mode,
            "aes"
        );

        // Mount BYO neogeo-bios, clear it cleanly, mount smoke .neo + AES Memcard + MVS NVRAM.
        let hle_bios = build_clean_room_hle_bios(NeoGeoMachineMode::Aes, NeoGeoRegion::Us);
        machine
            .mount_firmware(firmware_ids::NEOGEO_BIOS, hle_bios)
            .unwrap();
        assert!(clear_neogeo_firmware(machine.as_mut(), firmware_ids::NEOGEO_BIOS).unwrap());
        machine
            .mount_media(
                media_slots::CART,
                Box::new(MemoryBlockStorage::new_read_only(
                    build_synthetic_smoke_rom(),
                )),
            )
            .unwrap();
        machine
            .mount_media(
                media_slots::MEMCARD,
                Box::new(MemoryBlockStorage::new_writable(vec![
                    0u8;
                    NEOGEO_MEMCARD_BYTES
                ])),
            )
            .unwrap();
        machine
            .mount_media(
                media_slots::NVRAM,
                Box::new(MemoryBlockStorage::new_writable(vec![
                    0u8;
                    NEOGEO_NVRAM_BYTES
                ])),
            )
            .unwrap();
        fb.begin_frame();
        let mut ctx2 = FrameContext::new(&input, &mut fb, &mut audio);
        assert!(machine.run_frame(&mut ctx2).unwrap().cycles_executed > 0);
    }

    #[cfg(feature = "sys-cps")]
    #[test]
    fn cps_factory_runs_smoke_boards_tate_eeprom_config_and_dual_cpu_inspector() {
        use wasmulator_cps::{
            build_synthetic_smoke_rom_for_board, media_slots, CpsEffectiveBoard, CPS_EEPROM_BYTES,
        };

        let params = LoadSystemParams {
            system: String::from("cps"),
            cps_board: Some(String::from("cps2")),
            cps_rotation: Some(String::from("tate-cw")),
            cps_tate_rotate_controls: Some(true),
            cps_players: Some(4),
            region: Some(String::from("jp")),
            cps_qsound_echo: Some(false),
            cps_dip_a: Some(0xAA),
            cps_dip_b: Some(0xBB),
            cps_dip_c: Some(0xCC),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::Cps, &params).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Cps);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Cps).unwrap();

        let snap0 = inspect_cps_runtime_config(machine.as_ref()).expect("CPS config");
        assert_eq!(snap0.board, "cps2");
        assert_eq!(snap0.effective_board, "cps2");
        assert_eq!(snap0.rotation, "tate-cw");
        assert!(snap0.tate_rotate_controls);
        assert_eq!(snap0.players, 4);
        assert_eq!(snap0.region, "jp");
        assert!(!snap0.qsound_echo);
        assert_eq!((snap0.dip_a, snap0.dip_b, snap0.dip_c), (0xAA, 0xBB, 0xCC));
        assert_eq!((snap0.output_width, snap0.output_height), (224, 384));

        // Step frames in TATE CW 224×384 mode.
        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            let stats = machine.run_frame(&mut ctx).unwrap();
            assert!(stats.cycles_executed > 0);
        }
        let d0_tate = fb.meta(0).expect("CPS TATE display 0");
        assert!(d0_tate.presented);
        assert_eq!((d0_tate.width, d0_tate.height), (224, 384));

        // Dual-CPU DebugInspector exposes 68000 (0) + Z80 (1).
        let insp = machine.inspector().expect("CPS DebugInspector");
        assert_eq!(insp.cpu_count(), 2);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "D0"));
        assert!(insp.read_registers(1).iter().any(|r| r.name == "AF"));

        // Switch dynamically to Normal 384×224 CPS-1 QSound 2P + atomic invalid rejection.
        let upd = CpsRuntimeConfigUpdate {
            board: Some(String::from("cps1-qsound")),
            rotation: Some(String::from("normal")),
            tate_rotate_controls: Some(false),
            players: Some(2),
            region: Some(String::from("eu")),
            qsound_echo: Some(true),
            dip_a: Some(0xFE),
            dip_b: Some(0xFD),
            dip_c: Some(0xFC),
        };
        let snap1 = apply_cps_runtime_config(machine.as_mut(), &upd)
            .unwrap()
            .expect("CPS updated");
        assert_eq!(snap1.board, "cps1-qsound");
        assert_eq!(snap1.effective_board, "cps1-qsound");
        assert_eq!(snap1.rotation, "normal");
        assert!(!snap1.tate_rotate_controls);
        assert_eq!(snap1.players, 2);
        assert_eq!(snap1.region, "eu");
        assert!(snap1.qsound_echo);
        assert_eq!((snap1.dip_a, snap1.dip_b, snap1.dip_c), (0xFE, 0xFD, 0xFC));
        assert_eq!((snap1.output_width, snap1.output_height), (384, 224));
        assert!(snap1.clear_rewind);
        assert!(snap1.dimensions_changed);

        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
        let d0_norm = fb.meta(0).expect("CPS landscape display 0");
        assert_eq!((d0_norm.width, d0_norm.height), (384, 224));

        let bad = CpsRuntimeConfigUpdate {
            board: Some(String::from("cps1")),
            players: Some(3),
            ..Default::default()
        };
        assert!(apply_cps_runtime_config(machine.as_mut(), &bad).is_err());
        assert_eq!(
            inspect_cps_runtime_config(machine.as_ref()).unwrap().board,
            "cps1-qsound"
        );

        // Mount explicit CPS-2 smoke ROM + writable 93C46 EEPROM slot 1.
        machine
            .mount_media(
                media_slots::ROMSET,
                Box::new(MemoryBlockStorage::new_read_only(
                    build_synthetic_smoke_rom_for_board(CpsEffectiveBoard::Cps2),
                )),
            )
            .unwrap();
        machine
            .mount_media(
                media_slots::EEPROM,
                Box::new(MemoryBlockStorage::new_writable(vec![
                    0u8;
                    CPS_EEPROM_BYTES
                ])),
            )
            .unwrap();
        fb.begin_frame();
        let mut ctx2 = FrameContext::new(&input, &mut fb, &mut audio);
        assert!(machine.run_frame(&mut ctx2).unwrap().cycles_executed > 0);
    }

    #[cfg(feature = "sys-ws")]
    #[test]
    fn ws_factory_runs_smoke_tate_boot_firmware_clear_config_and_inspector() {
        use wasmulator_ws::{
            build_synthetic_smoke_rom, firmware_ids, media_slots, WS_BOOT_COLOR_BYTES,
        };

        let params = LoadSystemParams {
            system: String::from("ws"),
            ws_model: Some(String::from("color")),
            ws_orientation: Some(String::from("horizontal")),
            ws_auto_rotate_controls: Some(true),
            ws_lcd_color_correction: Some(true),
            ws_lcd_persistence: Some(false),
            ws_mono_palette: Some(String::from("classic")),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::Ws, &params).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Ws);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Ws).unwrap();

        let snap0 = inspect_ws_runtime_config(machine.as_ref()).expect("WS config");
        assert_eq!(snap0.model, "color");
        assert_eq!(snap0.effective_model, "color");
        assert_eq!(snap0.orientation, "horizontal");
        assert!(!snap0.effective_vertical);
        assert!(snap0.auto_rotate_controls);
        assert!(snap0.lcd_color_correction);
        assert!(!snap0.lcd_persistence);
        assert_eq!(snap0.mono_palette, "classic");
        assert_eq!((snap0.output_width, snap0.output_height), (224, 144));

        // Step frames in 224×144 horizontal mode.
        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            let stats = machine.run_frame(&mut ctx).unwrap();
            assert!(stats.cycles_executed > 0);
        }
        let d0_h = fb.meta(0).expect("WS display 0");
        assert!(d0_h.presented);
        assert_eq!((d0_h.width, d0_h.height), (224, 144));

        // Single-CPU V30MZ DebugInspector exposes 16-bit x86 registers.
        let insp = machine.inspector().expect("WS DebugInspector");
        assert_eq!(insp.cpu_count(), 1);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "AX"));
        assert!(insp.read_registers(0).iter().any(|r| r.name == "CS"));

        // Dynamic TATE vertical rotation (224×144 -> 144×224) + SwanCrystal + Amber palette + atomic error.
        let upd = WsRuntimeConfigUpdate {
            model: Some(String::from("swancrystal")),
            orientation: Some(String::from("vertical")),
            auto_rotate_controls: Some(true),
            lcd_color_correction: Some(false),
            lcd_persistence: Some(true),
            mono_palette: Some(String::from("amber")),
        };
        let snap1 = apply_ws_runtime_config(machine.as_mut(), &upd)
            .unwrap()
            .expect("WS updated");
        assert_eq!(snap1.model, "swancrystal");
        assert_eq!(snap1.effective_model, "swancrystal");
        assert_eq!(snap1.orientation, "vertical");
        assert!(snap1.effective_vertical);
        assert!(!snap1.lcd_color_correction);
        assert!(snap1.lcd_persistence);
        assert_eq!(snap1.mono_palette, "amber");
        assert_eq!((snap1.output_width, snap1.output_height), (144, 224));
        assert!(snap1.clear_rewind);
        assert!(snap1.dimensions_changed);

        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
        let d0_v = fb.meta(0).expect("WS TATE display 0");
        assert_eq!((d0_v.width, d0_v.height), (144, 224));

        let bad = WsRuntimeConfigUpdate {
            model: Some(String::from("mono")),
            mono_palette: Some(String::from("bogus-palette")),
            ..Default::default()
        };
        assert!(apply_ws_runtime_config(machine.as_mut(), &bad).is_err());
        assert_eq!(
            inspect_ws_runtime_config(machine.as_ref()).unwrap().model,
            "swancrystal"
        );

        // Mount optional BYO ws-boot (8 KiB Color) + clear cleanly back to Direct Boot.
        let mut dummy_boot = vec![0x90u8; WS_BOOT_COLOR_BYTES];
        dummy_boot[WS_BOOT_COLOR_BYTES - 16] = 0xEB;
        dummy_boot[WS_BOOT_COLOR_BYTES - 15] = 0xFE;
        machine
            .mount_firmware(firmware_ids::WS_BOOT, dummy_boot)
            .unwrap();
        assert!(clear_ws_firmware(machine.as_mut(), firmware_ids::WS_BOOT).unwrap());

        machine
            .mount_media(
                media_slots::CART,
                Box::new(MemoryBlockStorage::new_read_only(
                    build_synthetic_smoke_rom(),
                )),
            )
            .unwrap();
        fb.begin_frame();
        let mut ctx2 = FrameContext::new(&input, &mut fb, &mut audio);
        assert!(machine.run_frame(&mut ctx2).unwrap().cycles_executed > 0);
    }

    #[cfg(feature = "sys-ngp")]
    #[test]
    fn ngp_factory_runs_smoke_byo_bios_clear_config_and_dual_cpu_inspector() {
        use wasmulator_ngp::{
            build_clean_room_hle_bios, build_synthetic_smoke_rom, firmware_ids, media_slots,
            NGP_BIOS_BYTES,
        };

        let params = LoadSystemParams {
            system: String::from("ngp"),
            ngp_model: Some(String::from("color")),
            ngp_language: Some(String::from("en")),
            ngp_lcd_color_correction: Some(true),
            ngp_mono_palette: Some(String::from("grayscale")),
            ngp_bios_mode: Some(String::from("hle")),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::Ngp, &params).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Ngp);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Ngp).unwrap();

        let snap0 = inspect_ngp_runtime_config(machine.as_ref()).expect("NGP config");
        assert_eq!(snap0.model, "color");
        assert_eq!(snap0.effective_model, "color");
        assert_eq!(snap0.language, "en");
        assert!(snap0.lcd_color_correction);
        assert_eq!(snap0.mono_palette, "grayscale");
        assert_eq!(snap0.bios_mode, "hle");
        assert!(snap0.hle_active);
        assert_eq!((snap0.output_width, snap0.output_height), (160, 152));

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            let stats = machine.run_frame(&mut ctx).unwrap();
            assert!(stats.cycles_executed > 0);
        }
        let d0 = fb.meta(0).expect("NGP display 0");
        assert!(d0.presented);
        assert_eq!((d0.width, d0.height), (160, 152));

        // Dual-CPU DebugInspector exposes TLCS-900/H (0) + Z80A (1).
        let insp = machine.inspector().expect("NGP DebugInspector");
        assert_eq!(insp.cpu_count(), 2);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "XWA"));
        assert!(insp.read_registers(1).iter().any(|r| r.name == "AF"));

        // Switch to Mono JP + K1GE Green palette + atomic invalid rejection.
        let upd = NgpRuntimeConfigUpdate {
            model: Some(String::from("mono")),
            language: Some(String::from("jp")),
            lcd_color_correction: Some(false),
            mono_palette: Some(String::from("k1ge-green")),
            bios_mode: Some(String::from("auto")),
        };
        let snap1 = apply_ngp_runtime_config(machine.as_mut(), &upd)
            .unwrap()
            .expect("NGP updated");
        assert_eq!(snap1.model, "mono");
        assert_eq!(snap1.effective_model, "mono");
        assert_eq!(snap1.language, "jp");
        assert!(!snap1.lcd_color_correction);
        assert_eq!(snap1.mono_palette, "k1ge-green");
        assert_eq!(snap1.bios_mode, "auto");
        assert!(snap1.clear_rewind);

        let bad = NgpRuntimeConfigUpdate {
            model: Some(String::from("color")),
            bios_mode: Some(String::from("bogus")),
            ..Default::default()
        };
        assert!(apply_ngp_runtime_config(machine.as_mut(), &bad).is_err());
        assert_eq!(
            inspect_ngp_runtime_config(machine.as_ref()).unwrap().model,
            "mono"
        );

        // Mount optional BYO ngp-bios (64 KiB) + clear cleanly back to HLE BIOS.
        let byo_bios = build_clean_room_hle_bios();
        assert_eq!(byo_bios.len(), NGP_BIOS_BYTES);
        machine
            .mount_firmware(firmware_ids::NGP_BIOS, byo_bios)
            .unwrap();
        assert!(clear_ngp_firmware(machine.as_mut(), firmware_ids::NGP_BIOS).unwrap());

        machine
            .mount_media(
                media_slots::CART,
                Box::new(MemoryBlockStorage::new_read_only(
                    build_synthetic_smoke_rom(),
                )),
            )
            .unwrap();
        fb.begin_frame();
        let mut ctx2 = FrameContext::new(&input, &mut fb, &mut audio);
        assert!(machine.run_frame(&mut ctx2).unwrap().cycles_executed > 0);
    }

    #[cfg(feature = "sys-vb")]
    #[test]
    fn vb_factory_runs_smoke_sbs_768x224_config_and_v810_inspector() {
        use wasmulator_vb::{build_synthetic_smoke_rom, media_slots};

        let params = LoadSystemParams {
            system: String::from("vb"),
            vb_stereo_mode: Some(String::from("anaglyph-red-cyan")),
            vb_eye_select: Some(String::from("left")),
            vb_anaglyph_ghosting: Some(10),
            vb_parallax_scale: Some(115),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::Vb, &params).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Vb);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Vb).unwrap();

        let snap0 = inspect_vb_runtime_config(machine.as_ref()).expect("VB config");
        assert_eq!(snap0.stereo_mode, "anaglyph-red-cyan");
        assert_eq!(snap0.eye_select, "left");
        assert_eq!(snap0.anaglyph_ghosting, 10);
        assert_eq!(snap0.parallax_scale, 115);
        assert_eq!((snap0.output_width, snap0.output_height), (384, 224));

        // Step frames in 384×224 anaglyph mode.
        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            let stats = machine.run_frame(&mut ctx).unwrap();
            assert!(stats.cycles_executed > 0);
        }
        let d0 = fb.meta(0).expect("VB display 0");
        assert!(d0.presented);
        assert_eq!((d0.width, d0.height), (384, 224));

        // Single-CPU NEC V810 DebugInspector exposes R0..R31, PC, PSW.
        let insp = machine.inspector().expect("VB DebugInspector");
        assert_eq!(insp.cpu_count(), 1);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "R31"));
        assert!(insp.read_registers(0).iter().any(|r| r.name == "PSW"));

        // Dynamic resize to 768×224 Side-by-Side 3D + clamping + atomic invalid rejection.
        let upd = VbRuntimeConfigUpdate {
            stereo_mode: Some(String::from("sbs-3d")),
            eye_select: Some(String::from("right")),
            anaglyph_ghosting: Some(25),
            parallax_scale: Some(150),
        };
        let snap1 = apply_vb_runtime_config(machine.as_mut(), &upd)
            .unwrap()
            .expect("VB updated");
        assert_eq!(snap1.stereo_mode, "sbs-3d");
        assert_eq!(snap1.eye_select, "right");
        assert_eq!(snap1.anaglyph_ghosting, 25);
        assert_eq!(snap1.parallax_scale, 150);
        assert_eq!((snap1.output_width, snap1.output_height), (768, 224));
        assert!(snap1.dimensions_changed);

        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
        let d0_sbs = fb.meta(0).expect("VB SBS 3D display 0");
        assert_eq!((d0_sbs.width, d0_sbs.height), (768, 224));

        let bad = VbRuntimeConfigUpdate {
            stereo_mode: Some(String::from("bogus-mode")),
            eye_select: Some(String::from("left")),
            ..Default::default()
        };
        assert!(apply_vb_runtime_config(machine.as_mut(), &bad).is_err());
        assert_eq!(
            inspect_vb_runtime_config(machine.as_ref())
                .unwrap()
                .stereo_mode,
            "sbs-3d"
        );

        machine
            .mount_media(
                media_slots::CART,
                Box::new(MemoryBlockStorage::new_read_only(
                    build_synthetic_smoke_rom(),
                )),
            )
            .unwrap();
        fb.begin_frame();
        let mut ctx2 = FrameContext::new(&input, &mut fb, &mut audio);
        assert!(machine.run_frame(&mut ctx2).unwrap().cycles_executed > 0);
    }

    #[cfg(feature = "sys-dos")]
    #[test]
    fn dos_factory_runs_smoke_config_cow_cue_firmware_and_inspector() {
        use wasmulator_dos::{
            build_hle_bios_rom, build_synthetic_smoke_cdrom_cue_and_bin,
            build_synthetic_smoke_hdd_image, firmware_ids, media_slots,
        };

        let params = LoadSystemParams {
            system: String::from("dos"),
            dos_profile: Some(String::from("pc386dx")),
            dos_ram_mb: Some(16),
            dos_cga_composite: Some(false),
            use_wasm_jit: Some(false),
            ..Default::default()
        };
        let mut machine = create_native_machine_with_jit(SystemId::Dos, &params, false).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Dos);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Dos).unwrap();

        let snap0 = inspect_dos_runtime_config(machine.as_ref()).expect("DOS config");
        assert_eq!(snap0.profile, "pc386dx");
        assert_eq!(snap0.ram_mb, 16);
        assert!(!snap0.cga_composite);
        assert!(!snap0.use_wasm_jit);

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            assert!(machine.run_frame(&mut ctx).unwrap().cycles_executed > 0);
        }
        assert!(fb.meta(0).expect("DOS display 0").presented);

        let insp = machine_inspector(machine.as_mut()).expect("DOS DebugInspector");
        assert_eq!(insp.cpu_count(), 1);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "EAX"));

        // Runtime config update (clamps pcxt8086 RAM to 1 MiB) + strict invalid rejection
        let snap1 = apply_dos_runtime_config(
            machine.as_mut(),
            &DosRuntimeConfigUpdate {
                profile: Some(String::from("pcxt8086")),
                ram_mb: Some(16),
                cga_composite: Some(true),
                use_wasm_jit: Some(false),
            },
        )
        .unwrap()
        .expect("DOS updated");
        assert_eq!(snap1.profile, "pcxt8086");
        assert_eq!(snap1.ram_mb, 1);
        assert!(snap1.cga_composite);
        assert!(snap1.clear_rewind);

        assert!(apply_dos_runtime_config(
            machine.as_mut(),
            &DosRuntimeConfigUpdate {
                profile: Some(String::from("pentium99")),
                ..Default::default()
            }
        )
        .is_err());

        // Mount CoW HDD C: + verify stats JSON & overlay import/export round-trip
        let hdd = build_synthetic_smoke_hdd_image();
        machine
            .mount_media(
                media_slots::HDD_C,
                Box::new(MemoryBlockStorage::new_read_only(hdd)),
            )
            .unwrap();
        let cow_json = dos_cow_stats_json(machine.as_ref()).expect("DOS CoW stats");
        assert!(cow_json.contains("\"mounted\":true"));
        assert!(import_dos_cow_overlay(machine.as_mut(), media_slots::HDD_C, &[]).unwrap());
        let _ = export_dos_cow_overlay(machine.as_ref(), media_slots::HDD_C).unwrap();

        // Mount 0-copy .cue CD-ROM
        let (cue, bin) = build_synthetic_smoke_cdrom_cue_and_bin();
        assert!(
            mount_cue_disc(machine.as_mut(), SystemId::Dos, &cue, |_| Ok::<
                Box<dyn BlockStorage>,
                String,
            >(
                Box::new(MemoryBlockStorage::new_read_only(bin.clone()))
            ))
            .unwrap()
        );

        // Mount & clear optional BYO BIOS
        machine
            .mount_firmware(firmware_ids::BIOS, build_hle_bios_rom())
            .unwrap();
        assert!(clear_dos_firmware(machine.as_mut(), firmware_ids::BIOS).unwrap());
    }

    #[cfg(feature = "sys-fmtowns")]
    #[test]
    fn fmtowns_factory_runs_smoke_config_cow_cue_firmware_and_inspector() {
        use wasmulator_fmtowns::{
            build_hle_bios_rom, build_synthetic_cue_and_bin, build_synthetic_scsi_hdi,
            firmware_ids, media_slots,
        };

        let params = LoadSystemParams {
            system: String::from("fmtowns"),
            fmtowns_profile: Some(String::from("fmtowns33")),
            fmtowns_ram_mb: Some(16),
            fmtowns_scanline_mode: Some(String::from("15khz")),
            use_wasm_jit: Some(false),
            ..Default::default()
        };
        let mut machine =
            create_native_machine_with_jit(SystemId::FmTowns, &params, false).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::FmTowns);
        mount_synthetic_smoke(machine.as_mut(), SystemId::FmTowns).unwrap();

        let snap0 = inspect_fmtowns_runtime_config(machine.as_ref()).expect("FM Towns config");
        assert_eq!(snap0.profile, "fmtowns33");
        assert_eq!(snap0.ram_mb, 16);
        assert_eq!(snap0.scanline_mode, "15khz");
        assert!(!snap0.use_wasm_jit);

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            assert!(machine.run_frame(&mut ctx).unwrap().cycles_executed > 0);
        }
        assert!(fb.meta(0).expect("FM Towns display 0").presented);

        let insp = machine_inspector(machine.as_mut()).expect("FM Towns DebugInspector");
        assert_eq!(insp.cpu_count(), 1);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "EIP"));

        // Profile update clamps fmtowns16 RAM to 6 MiB + invalid scanline rejected atomically
        let snap1 = apply_fmtowns_runtime_config(
            machine.as_mut(),
            &FmTownsRuntimeConfigUpdate {
                profile: Some(String::from("fmtowns16")),
                ram_mb: Some(32),
                scanline_mode: Some(String::from("31khz")),
                use_wasm_jit: Some(false),
            },
        )
        .unwrap()
        .expect("FM Towns updated");
        assert_eq!(snap1.profile, "fmtowns16");
        assert_eq!(snap1.ram_mb, 6);
        assert_eq!(snap1.scanline_mode, "31khz");
        assert!(snap1.clear_rewind);

        assert!(apply_fmtowns_runtime_config(
            machine.as_mut(),
            &FmTownsRuntimeConfigUpdate {
                scanline_mode: Some(String::from("99khz")),
                ..Default::default()
            }
        )
        .is_err());

        // Mount CoW SCSI HDD0 + verify stats JSON & overlay import/export
        let hdi = build_synthetic_scsi_hdi();
        machine
            .mount_media(
                media_slots::HDD0,
                Box::new(MemoryBlockStorage::new_read_only(hdi)),
            )
            .unwrap();
        let cow_json = fmtowns_cow_stats_json(machine.as_ref()).expect("FM Towns CoW stats");
        assert!(cow_json.contains("\"mounted\":true"));
        assert!(import_fmtowns_cow_overlay(machine.as_mut(), media_slots::HDD0, &[]).unwrap());
        let _ = export_fmtowns_cow_overlay(machine.as_ref(), media_slots::HDD0).unwrap();

        // Mount 0-copy .cue CD-ROM
        let (cue, _bin_name, bin) = build_synthetic_cue_and_bin();
        assert!(
            mount_cue_disc(machine.as_mut(), SystemId::FmTowns, &cue, |_| Ok::<
                Box<dyn BlockStorage>,
                String,
            >(
                Box::new(MemoryBlockStorage::new_read_only(bin.clone()))
            ))
            .unwrap()
        );

        // Mount & clear optional BYO SYS ROM
        machine
            .mount_firmware(firmware_ids::SYS, build_hle_bios_rom())
            .unwrap();
        assert!(clear_fmtowns_firmware(machine.as_mut(), firmware_ids::SYS).unwrap());
    }

    #[cfg(feature = "sys-mcd")]
    #[test]
    fn mcd_factory_runs_smoke_config_bram_firmware_and_triple_cpu_inspector() {
        use wasmulator_mcd::{firmware_ids, media_slots, MCD_BIOS_BYTES};

        let params = LoadSystemParams {
            system: String::from("mcd"),
            region: Some(String::from("us")),
            mcd_pad_mode: Some(String::from("6button")),
            mcd_deinterlace: Some(String::from("weave")),
            mcd_composite_blend: Some(false),
            mcd_bram_cart_enabled: Some(true),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::Mcd, &params).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Mcd);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Mcd).unwrap();

        let snap0 = inspect_mcd_runtime_config(machine.as_ref()).expect("MCD config");
        assert_eq!(snap0.region, "us");
        assert_eq!(snap0.effective_region, "us");
        assert_eq!(snap0.pad_mode, "6button");
        assert_eq!(snap0.deinterlace, "weave");
        assert!(!snap0.composite_blend);
        assert!(snap0.bram_cart_enabled);

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            assert!(machine.run_frame(&mut ctx).unwrap().cycles_executed > 0);
        }
        assert!(fb.meta(0).expect("MCD display 0").presented);

        // Triple-CPU DebugInspector (0=Main 68k, 1=Sub 68k, 2=Z80)
        let insp = machine_inspector(machine.as_mut()).expect("MCD DebugInspector");
        assert_eq!(insp.cpu_count(), 3);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "D0"));
        assert!(insp.read_registers(1).iter().any(|r| r.name == "PC"));
        assert!(insp.read_registers(2).iter().any(|r| r.name == "AF"));

        // Runtime config update -> EU PAL + 3-button + bob + composite + cart disabled
        let snap1 = apply_mcd_runtime_config(
            machine.as_mut(),
            &McdRuntimeConfigUpdate {
                region: Some(String::from("eu")),
                pad_mode: Some(String::from("3-button")),
                deinterlace: Some(String::from("bob")),
                deinterlace_bob: None,
                composite_blend: Some(true),
                bram_cart_enabled: Some(false),
            },
        )
        .unwrap()
        .expect("MCD updated");
        assert_eq!(snap1.region, "eu");
        assert_eq!(snap1.effective_region, "eu");
        assert_eq!(snap1.pad_mode, "3button");
        assert_eq!(snap1.deinterlace, "bob");
        assert!(snap1.deinterlace_bob);
        assert!(snap1.composite_blend);
        assert!(!snap1.bram_cart_enabled);
        assert!(snap1.clear_rewind);

        assert!(apply_mcd_runtime_config(
            machine.as_mut(),
            &McdRuntimeConfigUpdate {
                region: Some(String::from("mars")),
                ..Default::default()
            }
        )
        .is_err());

        // Mount Internal 8 KiB + Cart 128 KiB BRAM
        machine
            .mount_media(
                media_slots::BRAM_INTERNAL,
                Box::new(MemoryBlockStorage::new_writable(vec![0u8; 8 * 1024])),
            )
            .unwrap();
        machine
            .mount_media(
                media_slots::BRAM_CART,
                Box::new(MemoryBlockStorage::new_writable(vec![0u8; 128 * 1024])),
            )
            .unwrap();

        // Mount & clear optional BYO BIOS
        let mut fake_bios = vec![0u8; MCD_BIOS_BYTES];
        fake_bios[0..4].copy_from_slice(&0x00FF_FE00u32.to_be_bytes());
        fake_bios[4..8].copy_from_slice(&0x0000_0200u32.to_be_bytes());
        fake_bios[0x200..0x202].copy_from_slice(&0x4E71u16.to_be_bytes()); // NOP
        fake_bios[0x202..0x204].copy_from_slice(&0x60FEu16.to_be_bytes()); // BRA.S .
        machine
            .mount_firmware(firmware_ids::BIOS_EU, fake_bios)
            .unwrap();
        assert!(clear_mcd_firmware(machine.as_mut(), firmware_ids::BIOS_EU).unwrap());
    }

    #[cfg(feature = "sys-c64")]
    #[test]
    fn c64_factory_runs_smoke_config_writable_media_firmware_and_inspector() {
        use wasmulator_c64::{
            build_clean_room_chargen, build_hle_basic_rom, build_hle_kernal_rom,
            build_synthetic_d64, build_synthetic_easyflash_crt, firmware_ids, media_slots,
        };

        let params = LoadSystemParams {
            system: String::from("c64"),
            region: Some(String::from("pal")),
            c64_sid_model: Some(String::from("6581")),
            c64_digi_boost: Some(false),
            c64_show_borders: Some(true),
            c64_joy_swap: Some(false),
            c64_mouse_1351: Some(false),
            c64_true_drive_1541: Some(false),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::C64, &params).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::C64);
        mount_synthetic_smoke(machine.as_mut(), SystemId::C64).unwrap();

        let snap0 = inspect_c64_runtime_config(machine.as_ref()).expect("C64 config");
        assert_eq!(snap0.region, "pal");
        assert_eq!(snap0.sid_model, "6581");
        assert!(!snap0.digi_boost);
        assert!(snap0.show_borders);
        assert!(!snap0.joy_swap);
        assert!(!snap0.mouse_1351);
        assert!(!snap0.true_drive_1541);

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            assert!(machine.run_frame(&mut ctx).unwrap().cycles_executed > 0);
        }
        let meta = fb.meta(0).expect("C64 display 0");
        assert!(meta.presented);
        assert_eq!((meta.width, meta.height), (384, 272));

        // DebugInspector (MOS 6510)
        let insp = machine_inspector(machine.as_mut()).expect("C64 DebugInspector");
        assert_eq!(insp.cpu_count(), 1);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "PC"));

        // Runtime config update -> NTSC + 8580 + digi_boost + cropped 320x200 + 1541 true drive
        let snap1 = apply_c64_runtime_config(
            machine.as_mut(),
            &C64RuntimeConfigUpdate {
                region: Some(String::from("ntsc")),
                sid_model: Some(String::from("8580")),
                digi_boost: Some(true),
                show_borders: Some(false),
                joy_swap: Some(true),
                mouse_1351: Some(true),
                true_drive_1541: Some(true),
            },
        )
        .unwrap()
        .expect("C64 updated");
        assert_eq!(snap1.region, "ntsc");
        assert_eq!(snap1.sid_model, "8580");
        assert!(snap1.digi_boost);
        assert!(!snap1.show_borders);
        assert!(snap1.joy_swap);
        assert!(snap1.mouse_1351);
        assert!(snap1.true_drive_1541);
        assert!(snap1.dimensions_changed);
        assert!(snap1.clear_rewind);

        let insp2 = machine_inspector(machine.as_mut()).expect("C64 DebugInspector w/ 1541");
        assert_eq!(insp2.cpu_count(), 2);

        // Strict invalid value rejection
        assert!(apply_c64_runtime_config(
            machine.as_mut(),
            &C64RuntimeConfigUpdate {
                sid_model: Some(String::from("9999")),
                ..Default::default()
            }
        )
        .is_err());

        // Writable .d64 & EasyFlash .crt mounts + export
        let d64 = build_synthetic_d64();
        machine
            .mount_media(
                media_slots::DISK8,
                Box::new(MemoryBlockStorage::new_writable(d64)),
            )
            .unwrap();
        assert_eq!(fdd_is_write_protected(machine.as_ref(), 0), Some(false));
        assert!(
            !export_c64_media_bytes(machine.as_mut(), media_slots::DISK8)
                .unwrap()
                .is_empty()
        );

        let ef = build_synthetic_easyflash_crt();
        machine
            .mount_media(
                media_slots::EASYFLASH,
                Box::new(MemoryBlockStorage::new_writable(ef)),
            )
            .unwrap();
        assert!(
            !export_c64_media_bytes(machine.as_mut(), media_slots::EASYFLASH)
                .unwrap()
                .is_empty()
        );

        // Mount & clear optional BYO ROMs
        machine
            .mount_firmware(firmware_ids::KERNAL, build_hle_kernal_rom().to_vec())
            .unwrap();
        machine
            .mount_firmware(firmware_ids::BASIC, build_hle_basic_rom().to_vec())
            .unwrap();
        machine
            .mount_firmware(firmware_ids::CHARGEN, build_clean_room_chargen().to_vec())
            .unwrap();
        assert!(clear_c64_firmware(machine.as_mut(), firmware_ids::KERNAL).unwrap());
        assert!(clear_c64_firmware(machine.as_mut(), firmware_ids::BASIC).unwrap());
        assert!(clear_c64_firmware(machine.as_mut(), firmware_ids::CHARGEN).unwrap());
    }

    #[cfg(feature = "sys-amiga")]
    #[test]
    fn amiga_factory_runs_smoke_config_cow_writable_adf_firmware_and_inspector() {
        use wasmulator_amiga::{
            build_smoke_adf, build_smoke_hdf, firmware_ids, media_slots, AmigaSmokeScenario,
            AMIGA_KICKSTART_512K,
        };

        let params = LoadSystemParams {
            system: String::from("amiga"),
            amiga_model: Some(String::from("a500")),
            region: Some(String::from("pal")),
            amiga_chip_ram_kb: Some(512),
            amiga_slow_ram_kb: Some(512),
            amiga_fast_ram_mb: Some(0),
            amiga_deinterlace: Some(String::from("weave")),
            amiga_audio_filter: Some(String::from("auto")),
            amiga_stereo_sep: Some(70),
            amiga_floppy_turbo: Some(false),
            amiga_cd32_pad: Some(false),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::Amiga, &params).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Amiga);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Amiga).unwrap();

        let snap0 = inspect_amiga_runtime_config(machine.as_ref()).expect("Amiga config");
        assert_eq!(snap0.model, "a500");
        assert_eq!(snap0.region, "pal");
        assert_eq!(snap0.chip_ram_kb, 512);
        assert_eq!(snap0.slow_ram_kb, 512);
        assert_eq!(snap0.fast_ram_mb, 0);
        assert_eq!(snap0.deinterlace, "weave");
        assert_eq!(snap0.audio_filter, "auto");
        assert_eq!(snap0.stereo_separation, 70);

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            assert!(machine.run_frame(&mut ctx).unwrap().cycles_executed > 0);
        }
        assert!(fb.meta(0).expect("Amiga display 0").presented);

        let insp = machine_inspector(machine.as_mut()).expect("Amiga DebugInspector");
        assert_eq!(insp.cpu_count(), 1);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "D0"));

        // Switch model a500 -> a1200 (defaults RAM to 2048K Chip / 0K Slow / 4M Fast) + NTSC + Bob
        let snap1 = apply_amiga_runtime_config(
            machine.as_mut(),
            &AmigaRuntimeConfigUpdate {
                model: Some(String::from("a1200")),
                region: Some(String::from("ntsc")),
                deinterlace: Some(String::from("bob")),
                audio_filter: Some(String::from("off")),
                stereo_separation: Some(100),
                floppy_turbo: Some(true),
                cd32_pad: Some(true),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("Amiga updated");
        assert_eq!(snap1.model, "a1200");
        assert_eq!(snap1.region, "ntsc");
        assert_eq!(snap1.chip_ram_kb, 2048);
        assert_eq!(snap1.slow_ram_kb, 0);
        assert_eq!(snap1.fast_ram_mb, 4);
        assert_eq!(snap1.deinterlace, "bob");
        assert!(snap1.deinterlace_bob);
        assert_eq!(snap1.audio_filter, "off");
        assert_eq!(snap1.stereo_separation, 100);
        assert!(snap1.floppy_turbo);
        assert!(snap1.cd32_pad);
        assert!(snap1.clear_rewind);

        // Strict invalid model rejection
        assert!(apply_amiga_runtime_config(
            machine.as_mut(),
            &AmigaRuntimeConfigUpdate {
                model: Some(String::from("a4000")),
                ..Default::default()
            }
        )
        .is_err());

        // Writable DF0 .adf + CoW HDF0 .hdf persistence & telemetry
        let df0 = build_smoke_adf(AmigaSmokeScenario::A1200PalAgaHam868020);
        machine
            .mount_media(
                media_slots::DF0,
                Box::new(MemoryBlockStorage::new_writable(df0)),
            )
            .unwrap();
        assert_eq!(fdd_is_write_protected(machine.as_ref(), 0), Some(false));
        assert!(
            !export_amiga_media_bytes(machine.as_mut(), media_slots::DF0)
                .unwrap()
                .is_empty()
        );

        let hdf = build_smoke_hdf(128);
        machine
            .mount_media(
                media_slots::HDF0,
                Box::new(MemoryBlockStorage::new_read_only(hdf)),
            )
            .unwrap();
        let cow_json = amiga_cow_stats_json(machine.as_ref()).expect("Amiga CoW stats");
        assert!(cow_json.contains("\"mounted\":true"));
        assert!(import_amiga_cow_overlay(machine.as_mut(), media_slots::HDF0, &[]).unwrap());
        let _ = export_amiga_cow_overlay(machine.as_ref(), media_slots::HDF0).unwrap();

        // Mount & clear optional BYO Kickstart ROM
        let mut fake_ks = vec![0u8; AMIGA_KICKSTART_512K];
        fake_ks[0..4].copy_from_slice(&0x0000_8000u32.to_be_bytes());
        fake_ks[4..8].copy_from_slice(&0x00F8_0010u32.to_be_bytes());
        fake_ks[0x10..0x12].copy_from_slice(&0x4E71u16.to_be_bytes());
        fake_ks[0x12..0x14].copy_from_slice(&0x60FEu16.to_be_bytes());
        machine
            .mount_firmware(firmware_ids::KICKSTART, fake_ks)
            .unwrap();
        assert!(clear_amiga_firmware(machine.as_mut(), firmware_ids::KICKSTART).unwrap());
    }

    #[cfg(feature = "sys-coleco")]
    #[test]
    fn coleco_factory_runs_smoke_config_save_firmware_and_inspector() {
        use wasmulator_coleco::{build_hle_os7_rom, firmware_ids, media_slots, ColecoRegion};

        let params = LoadSystemParams {
            system: String::from("coleco"),
            region: Some(String::from("ntsc")),
            coleco_sgm: Some(false),
            coleco_sprite_limit: Some(true),
            coleco_overscan_border: Some(false),
            coleco_bios_mode: Some(String::from("hle")),
            coleco_controller: Some(String::from("standard")),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::Coleco, &params).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Coleco);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Coleco).unwrap();

        let snap0 = inspect_coleco_runtime_config(machine.as_ref()).expect("Coleco config");
        assert_eq!(snap0.region, "ntsc");
        assert!(!snap0.sgm);
        assert!(snap0.sprite_limit);
        assert!(!snap0.overscan_border);
        assert_eq!(snap0.bios_mode, "hle");
        assert_eq!(snap0.controller, "standard");

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            assert!(machine.run_frame(&mut ctx).unwrap().cycles_executed > 0);
        }
        let meta = fb.meta(0).expect("Coleco display 0");
        assert!(meta.presented);
        assert_eq!((meta.width, meta.height), (256, 192));

        let insp = machine_inspector(machine.as_mut()).expect("Coleco DebugInspector");
        assert_eq!(insp.cpu_count(), 1);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "PC"));

        let snap1 = apply_coleco_runtime_config(
            machine.as_mut(),
            &ColecoRuntimeConfigUpdate {
                region: Some(String::from("pal")),
                sgm: Some(true),
                sprite_limit: Some(false),
                overscan_border: Some(true),
                bios_mode: Some(String::from("auto")),
                controller: Some(String::from("super-action")),
            },
        )
        .unwrap()
        .expect("Coleco updated");
        assert_eq!(snap1.region, "pal");
        assert!(snap1.sgm);
        assert!(!snap1.sprite_limit);
        assert!(snap1.overscan_border);
        assert_eq!(snap1.bios_mode, "auto");
        assert_eq!(snap1.controller, "super-action");
        assert!(snap1.dimensions_changed);
        assert!(snap1.clear_rewind);

        // Strict invalid config rejection
        assert!(apply_coleco_runtime_config(
            machine.as_mut(),
            &ColecoRuntimeConfigUpdate {
                controller: Some(String::from("bogus")),
                ..Default::default()
            }
        )
        .is_err());

        // Mount & clear optional BYO BIOS + export save slot
        let byo = build_hle_os7_rom(ColecoRegion::Pal).to_vec();
        machine
            .mount_firmware(firmware_ids::COLECO_BIOS, byo)
            .unwrap();
        assert!(
            inspect_coleco_runtime_config(machine.as_ref())
                .unwrap()
                .byo_bios_loaded
        );
        assert!(clear_coleco_firmware(machine.as_mut(), firmware_ids::COLECO_BIOS).unwrap());
        assert!(
            !inspect_coleco_runtime_config(machine.as_ref())
                .unwrap()
                .byo_bios_loaded
        );
        assert!(
            export_coleco_media_bytes(machine.as_ref(), media_slots::CARTRIDGE)
                .is_some_and(|b| !b.is_empty())
        );
        let _ = coleco_media_slot_dirty(machine.as_ref(), media_slots::SAVE);
    }

    #[cfg(feature = "sys-atari")]
    #[test]
    fn atari_factory_runs_smoke_config_2600_7800_save_firmware_and_inspector() {
        use wasmulator_atari::{firmware_ids, firmware_sizes, media_slots};

        let params = LoadSystemParams {
            system: String::from("atari"),
            atari_model: Some(String::from("atari2600")),
            region: Some(String::from("ntsc")),
            atari_phosphor_blend: Some(false),
            atari_artifact_colors: Some(false),
            atari_controller: Some(String::from("joystick")),
            atari_pokey: Some(String::from("off")),
            atari_hsc: Some(false),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::Atari, &params).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Atari);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Atari).unwrap();

        let snap0 = inspect_atari_runtime_config(machine.as_ref()).expect("Atari config");
        assert_eq!(snap0.model, "atari2600");
        assert_eq!(snap0.active_model, "atari2600");
        assert_eq!(snap0.region, "ntsc");
        assert_eq!(snap0.controller, "joystick");
        assert_eq!(snap0.pokey, "off");
        assert!(!snap0.hsc_enabled);

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            assert!(machine.run_frame(&mut ctx).unwrap().cycles_executed > 0);
        }
        assert!(fb.meta(0).expect("Atari display 0").presented);

        let insp = machine_inspector(machine.as_mut()).expect("Atari DebugInspector");
        assert_eq!(insp.cpu_count(), 1);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "PC"));

        let snap1 = apply_atari_runtime_config(
            machine.as_mut(),
            &AtariRuntimeConfigUpdate {
                model: Some(String::from("atari7800")),
                region: Some(String::from("pal")),
                phosphor_blend: Some(true),
                artifact_colors: Some(true),
                controller: Some(String::from("proline")),
                pokey: Some(String::from("0450")),
                hsc_enabled: Some(true),
            },
        )
        .unwrap()
        .expect("Atari updated");
        assert_eq!(snap1.model, "atari7800");
        assert_eq!(snap1.active_model, "atari7800");
        assert_eq!(snap1.region, "pal");
        assert!(snap1.phosphor_blend);
        assert!(snap1.artifact_colors);
        assert_eq!(snap1.controller, "proline");
        assert_eq!(snap1.pokey, "0450");
        assert!(snap1.hsc_enabled);
        assert!(snap1.dimensions_changed);
        assert!(snap1.clear_rewind);

        assert!(apply_atari_runtime_config(
            machine.as_mut(),
            &AtariRuntimeConfigUpdate {
                pokey: Some(String::from("9999")),
                ..Default::default()
            }
        )
        .is_err());

        // Mount & clear optional BYO Atari 7800 BIOS + HSC/SaveKey export
        let fake_bios = vec![0xEAu8; firmware_sizes::A7800_NTSC_BIOS];
        machine
            .mount_firmware(firmware_ids::A7800_BIOS, fake_bios)
            .unwrap();
        assert!(
            inspect_atari_runtime_config(machine.as_ref())
                .unwrap()
                .byo_bios_loaded
        );
        assert!(clear_atari_firmware(machine.as_mut(), firmware_ids::A7800_BIOS).unwrap());
        assert_eq!(
            export_atari_media_bytes(machine.as_ref(), media_slots::HSC_NVRAM)
                .unwrap()
                .len(),
            4096
        );
        assert_eq!(
            export_atari_media_bytes(machine.as_ref(), media_slots::SAVEKEY_EEPROM)
                .unwrap()
                .len(),
            32768
        );
        assert!(!atari_media_slot_dirty(
            machine.as_ref(),
            media_slots::HSC_NVRAM
        ));
    }

    #[cfg(feature = "sys-lynx")]
    #[test]
    fn lynx_factory_runs_smoke_config_tate_eeprom_firmware_and_inspector() {
        use wasmulator_lynx::{build_clean_room_hle_boot_rom, firmware_ids, media_slots};

        let params = LoadSystemParams {
            system: String::from("lynx"),
            lynx_model: Some(String::from("lynx2")),
            lynx_orientation: Some(String::from("normal")),
            lynx_auto_rotate_controls: Some(true),
            lynx_lcd_color_correction: Some(true),
            lynx_lcd_grid: Some(false),
            lynx_bios_mode: Some(String::from("hle")),
            ..Default::default()
        };
        let mut machine = create_native_machine(SystemId::Lynx, &params).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Lynx);
        mount_synthetic_smoke(machine.as_mut(), SystemId::Lynx).unwrap();

        let snap0 = inspect_lynx_runtime_config(machine.as_ref()).expect("Lynx config");
        assert_eq!(snap0.model, "lynx2");
        assert_eq!(snap0.orientation, "normal");
        assert_eq!(snap0.effective_orientation, "normal");
        assert!(!snap0.is_vertical);
        assert!(snap0.auto_rotate_controls);
        assert!(snap0.lcd_color_correction);
        assert!(!snap0.lcd_grid);
        assert_eq!(snap0.bios_mode, "hle");

        let mut fb = allocate_framebuffer_for_descriptor(machine.descriptor());
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let input = InputFrame::neutral();
        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            assert!(machine.run_frame(&mut ctx).unwrap().cycles_executed > 0);
        }
        let meta = fb.meta(0).expect("Lynx display 0");
        assert!(meta.presented);
        assert_eq!((meta.width, meta.height), (160, 102));

        let insp = machine_inspector(machine.as_mut()).expect("Lynx DebugInspector");
        assert_eq!(insp.cpu_count(), 1);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "PC"));

        // Live TATE rotation (left-90) updates dimensions WITHOUT clearing rewind!
        let snap_tate = apply_lynx_runtime_config(
            machine.as_mut(),
            &LynxRuntimeConfigUpdate {
                orientation: Some(String::from("left-90")),
                lcd_grid: Some(true),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("Lynx TATE updated");
        assert_eq!(snap_tate.effective_orientation, "left-90");
        assert!(snap_tate.is_vertical);
        assert!(snap_tate.lcd_grid);
        assert!(snap_tate.dimensions_changed);
        assert!(!snap_tate.clear_rewind);

        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        assert!(machine.run_frame(&mut ctx).unwrap().cycles_executed > 0);
        let meta_tate = fb.meta(0).expect("Lynx TATE display 0");
        assert_eq!((meta_tate.width, meta_tate.height), (102, 160));

        assert!(apply_lynx_runtime_config(
            machine.as_mut(),
            &LynxRuntimeConfigUpdate {
                orientation: Some(String::from("upside-down")),
                ..Default::default()
            }
        )
        .is_err());

        // Mount & clear optional BYO Boot ROM + EEPROM export
        let byo = build_clean_room_hle_boot_rom().to_vec();
        machine
            .mount_firmware(firmware_ids::LYNX_BOOT, byo)
            .unwrap();
        assert!(
            inspect_lynx_runtime_config(machine.as_ref())
                .unwrap()
                .byo_bios_loaded
        );
        assert!(clear_lynx_firmware(machine.as_mut(), firmware_ids::LYNX_BOOT).unwrap());
        assert!(export_lynx_media_bytes(machine.as_ref(), media_slots::CART)
            .is_some_and(|b| !b.is_empty()));
        let _ = lynx_media_slot_dirty(machine.as_ref(), media_slots::EEPROM);
    }
}
