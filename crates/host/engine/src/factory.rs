// SPDX-License-Identifier: MIT
//! Shared 18-system native machine factory, Stage 2B Cranelift native JIT wiring,
//! `.cue`/`.gdi` multi-track mounting, and clean-room synthetic smoke ROM builders.

use std::any::Any;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Machine, MemoryBlockStorage, OwnedFramebuffer, SystemDescriptor, SystemId,
};

#[cfg(feature = "sys-32x")]
use wasmulator_32x::{
    parse_32x_region, region_slug as sega32x_region_slug, Sega32xConfig, Sega32xMachine,
    Sega32xPadMode, Sega32xRegion, Sega32xVideoOptions,
};
#[cfg(feature = "sys-dc")]
use wasmulator_dc::{
    DcCableKind, DcConfig, DcMachine, DcMapleSlotKind, DcRegion, DcVideoOptions,
};
#[cfg(feature = "sys-gb")]
use wasmulator_gb::{GbConfig, GbHardwareProfile, GbMachine};
#[cfg(feature = "sys-gba")]
use wasmulator_gba::{GbaConfig, GbaMachine};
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
#[cfg(feature = "sys-saturn")]
use wasmulator_saturn::{
    SaturnCartSlot, SaturnConfig, SaturnMachine, SaturnPadMode, SaturnRegion, SaturnVideoOptions,
};
#[cfg(feature = "sys-sms")]
use wasmulator_sms::{SmsConfig, SmsMachine, SmsProfile};
#[cfg(feature = "sys-snes")]
use wasmulator_snes::{SnesConfig, SnesMachine, SnesRegion};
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

        let mut parsed_paks: Vec<(u8, N64PakKind)> = Vec::with_capacity(update.controller_paks.len());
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

/// Inspects live Stage 2B Cranelift native JIT telemetry on a concrete [`NativeMachine`],
/// returning `Some(...)` for systems that wire a native Cranelift JIT (PSP, N64, Dreamcast,
/// Sega Saturn, and Sega 32X).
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
            jit_hits: saturn.master_native_jit().jit_hits()
                + saturn.slave_native_jit().jit_hits(),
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
    let _ = machine;
    None
}

/// Returns all system engines compiled into this `wasmulator-native-engine` build.
#[must_use]
#[allow(clippy::vec_init_then_push)]
pub fn available_systems() -> Vec<SystemId> {
    let mut out = Vec::with_capacity(18);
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
    #[serde(
        rename = "dcCable",
        alias = "dc_cable",
        alias = "cable",
        default
    )]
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
    #[serde(
        rename = "saturnPadMode",
        alias = "saturn_pad_mode",
        default
    )]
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
                let use_wasm_jit = params.saturn_wasm_jit.or(params.use_wasm_jit).unwrap_or(false);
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
    }
}

/// Default silent Red Book CD-DA track length (`4s` = `300` sectors @ 75 Hz) substituted when a
/// `.cue` sheet references optional missing `AUDIO` track files alongside a valid Track 01 data
/// track.
#[cfg(any(feature = "sys-psx", feature = "sys-pce", feature = "sys-saturn"))]
const SILENT_AUDIO_FALLBACK_SECTORS: u64 = 300;

/// Zero-allocation silent Red Book CD-DA audio backing storage used when a `.cue` sheet
/// references optional missing `AUDIO`-only track files (e.g. omitted `.wav` tracks) while
/// Track 01 data exists cleanly.
#[cfg(any(feature = "sys-psx", feature = "sys-pce", feature = "sys-saturn"))]
struct SilentAudioBlockStorage {
    len: u64,
}

#[cfg(any(feature = "sys-psx", feature = "sys-pce", feature = "sys-saturn"))]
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

#[cfg(any(feature = "sys-psx", feature = "sys-pce", feature = "sys-saturn"))]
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
#[cfg(any(feature = "sys-psx", feature = "sys-pce", feature = "sys-saturn"))]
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

    let _ = (machine, system, cue_text, &mut open_track);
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
                open_track(&track.filename)
                    .map_err(|e| NativeEngineError::Media(e.to_string()))?,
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
        // `DcMachine`, `SaturnMachine`, and `Sega32xMachine` preload their clean-room built-in smoke workloads.
        SystemId::Dc | SystemId::Saturn | SystemId::Sega32x => {}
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
    fn native_factory_instantiates_all_18_systems() {
        let systems = available_systems();
        assert_eq!(
            systems.len(),
            18,
            "all-systems default feature must compile all 18 systems"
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
        assert_eq!(
            snap.controller_paks,
            ["rumble", "none", "mempak", "rumble"]
        );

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
        let sat = machine.as_any_mut().downcast_mut::<SaturnMachine>().unwrap();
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
        assert!(raw.iter().all(|&b| b == 0), "silent audio track must be zeroed");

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
            sat.master_native_jit().is_native_active()
                || sat.slave_native_jit().is_native_active()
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
}
