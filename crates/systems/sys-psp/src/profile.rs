// SPDX-License-Identifier: MIT
//! PSP timing constants, runtime configuration ([`PspConfig`]), and authoritative
//! [`SystemDescriptor`] ([`PSP_DESCRIPTOR`]).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, AxisDescriptor, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor,
    InputDeviceKind, InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// Default PSP Allegrex CPU clock frequency (`222 MHz`; titles may request up to `333 MHz`).
pub const PSP_DEFAULT_CPU_CLOCK_HZ: u32 = 222_000_000;
/// Maximum PSP Allegrex CPU clock frequency (`333 MHz`).
pub const PSP_MAX_CPU_CLOCK_HZ: u32 = 333_000_000;

/// Exact rational native refresh rate numerator (`60_000 / 1_001 ≈ 59.94006 Hz`).
pub const PSP_FPS_NUM: u32 = 60_000;
/// Exact rational native refresh rate denominator (`1_001`).
pub const PSP_FPS_DEN: u32 = 1_001;

/// Nominal frame duration in microseconds (`1_001_000_000 / 60_000 ≈ 16_683 us`).
pub const PSP_FRAME_US: u64 = 16_683;

/// PSP native LCD width in pixels (`16:9`).
pub const PSP_SCREEN_WIDTH: u16 = 480;
/// PSP native LCD height in pixels (`16:9`).
pub const PSP_SCREEN_HEIGHT: u16 = 272;

/// Native PSP audio mixer sample rate (`44,100 Hz`).
pub const PSP_AUDIO_SAMPLE_RATE_HZ: u32 = 44_100;
/// Exact native PSP audio sample rate as `f64` for `DrcResampler`.
pub const PSP_AUDIO_SAMPLE_RATE_HZ_EXACT: f64 = 44_100.0;

/// Minimum allowed hardware 3D internal resolution scale factor.
pub const PSP_MIN_3D_SCALE: u8 = 1;
/// Maximum allowed hardware 3D internal resolution scale factor.
pub const PSP_MAX_3D_SCALE: u8 = 4;

/// Default Main RAM size in MiB (PSP-1000 32 MiB layout; configurable up to 64 MiB).
pub const PSP_DEFAULT_RAM_MB: u8 = 32;
/// Maximum Main RAM size in MiB (PSP-2000/3000 64 MiB layout).
pub const PSP_MAX_RAM_MB: u8 = 64;

/// Media slot IDs matching [`PSP_DESCRIPTOR`].
pub mod media_slots {
    /// Slot 0: UMD ISO/CSO or executable (`.iso`, `.cso`, `.pbp`, `.elf`, `.prx`).
    pub const UMD_DISC: u8 = 0;
    /// Slot 1: Writable Memory Stick `ms0:/` container (`.sav`, `.img`, `.ms0`).
    pub const MEMORY_STICK: u8 = 1;
}

/// Optional BYO firmware/font slot IDs matching [`PSP_DESCRIPTOR`].
pub mod firmware_ids {
    pub const FONT: &str = "psp-font";
}

/// Complete PSP machine configuration (guest-serializable).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PspConfig {
    /// Official `1×–4×` internal GU 3D resolution scale factor.
    pub internal_3d_scale: u8,
    /// Optional PSP LCD color/gamma transfer LUT for 2D presentation.
    pub lcd_color_correction: bool,
    /// Radial deadzone percentage (`0..=50`) applied to the 2-axis analog stick.
    pub analog_deadzone_pct: u8,
    /// Clamps diagonal analog deflection to the unit circle (`true` by default).
    pub analog_circularity_clamp: bool,
    /// Main RAM capacity in MiB (`32` = PSP-1000 default, `64` = PSP-2000/3000).
    pub ram_size_mb: u8,
    /// Enables software 3D rasterization into the 2D `VideoSink` (on in CLI/TUI, off in Web
    /// where WebGPU/WebGL2 executes `WGP1` `SHADER_PSP_GU` at `1×–4×`).
    pub software_3d_enabled: bool,
    /// Selects Stage 2 `WasmJitBackend` (`true`) vs Stage 1 `DecodedBlockCache` (`false`).
    pub use_wasm_jit: bool,
    /// Automatically confirms `sceUtility` dialogs deterministically in headless CLI mode.
    pub headless_utility_auto_confirm: bool,
}

impl Default for PspConfig {
    fn default() -> Self {
        Self {
            internal_3d_scale: 1,
            lcd_color_correction: false,
            analog_deadzone_pct: 15,
            analog_circularity_clamp: true,
            ram_size_mb: PSP_DEFAULT_RAM_MB,
            software_3d_enabled: true,
            use_wasm_jit: false,
            headless_utility_auto_confirm: true,
        }
    }
}

impl PspConfig {
    /// Configuration preset tailored for browser Web Workers (`WasmulatorPsp`):
    /// hardware `WGP1` `SHADER_PSP_GU` rendering (SW3D disabled) and interactive Web modals for
    /// `sceUtility` dialogs.
    pub const fn for_wasm() -> Self {
        Self {
            internal_3d_scale: 1,
            lcd_color_correction: false,
            analog_deadzone_pct: 15,
            analog_circularity_clamp: true,
            ram_size_mb: PSP_DEFAULT_RAM_MB,
            software_3d_enabled: false,
            use_wasm_jit: false,
            headless_utility_auto_confirm: false,
        }
    }

    #[inline]
    pub const fn with_internal_3d_scale(mut self, scale: u8) -> Self {
        self.internal_3d_scale = clamp_3d_scale(scale);
        self
    }

    #[inline]
    pub const fn with_ram_size_mb(mut self, mb: u8) -> Self {
        self.ram_size_mb = clamp_ram_mb(mb);
        self
    }

    #[inline]
    pub const fn with_software_3d_enabled(mut self, enabled: bool) -> Self {
        self.software_3d_enabled = enabled;
        self
    }

    #[inline]
    pub const fn with_use_wasm_jit(mut self, enabled: bool) -> Self {
        self.use_wasm_jit = enabled;
        self
    }

    #[inline]
    pub const fn with_headless_utility_auto_confirm(mut self, enabled: bool) -> Self {
        self.headless_utility_auto_confirm = enabled;
        self
    }

    #[inline]
    pub const fn clamped_3d_scale(&self) -> u8 {
        clamp_3d_scale(self.internal_3d_scale)
    }

    #[inline]
    pub const fn ram_bytes(&self) -> usize {
        (clamp_ram_mb(self.ram_size_mb) as usize) * 1024 * 1024
    }
}

/// Clamps an internal 3D scale factor to the official `1..=4` range.
#[inline]
pub const fn clamp_3d_scale(scale: u8) -> u8 {
    if scale < PSP_MIN_3D_SCALE {
        PSP_MIN_3D_SCALE
    } else if scale > PSP_MAX_3D_SCALE {
        PSP_MAX_3D_SCALE
    } else {
        scale
    }
}

/// Clamps Main RAM size to supported PSP layouts (`32` or `64` MiB).
#[inline]
pub const fn clamp_ram_mb(mb: u8) -> u8 {
    if mb >= 48 {
        PSP_MAX_RAM_MB
    } else {
        PSP_DEFAULT_RAM_MB
    }
}

static PSP_GAMEPAD_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: button_bits::UP.trailing_zeros() as u8,
        id: "up",
        label: "D-Pad Up",
    },
    ButtonDescriptor {
        bit: button_bits::DOWN.trailing_zeros() as u8,
        id: "down",
        label: "D-Pad Down",
    },
    ButtonDescriptor {
        bit: button_bits::LEFT.trailing_zeros() as u8,
        id: "left",
        label: "D-Pad Left",
    },
    ButtonDescriptor {
        bit: button_bits::RIGHT.trailing_zeros() as u8,
        id: "right",
        label: "D-Pad Right",
    },
    ButtonDescriptor {
        bit: button_bits::Y.trailing_zeros() as u8,
        id: "n",
        label: "N",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "s",
        label: "S",
    },
    ButtonDescriptor {
        bit: button_bits::A.trailing_zeros() as u8,
        id: "e",
        label: "E",
    },
    ButtonDescriptor {
        bit: button_bits::X.trailing_zeros() as u8,
        id: "w",
        label: "W",
    },
    ButtonDescriptor {
        bit: button_bits::L.trailing_zeros() as u8,
        id: "l",
        label: "L",
    },
    ButtonDescriptor {
        bit: button_bits::R.trailing_zeros() as u8,
        id: "r",
        label: "R",
    },
    ButtonDescriptor {
        bit: button_bits::START.trailing_zeros() as u8,
        id: "start",
        label: "Start",
    },
    ButtonDescriptor {
        bit: button_bits::SELECT.trailing_zeros() as u8,
        id: "select",
        label: "Select",
    },
    ButtonDescriptor {
        bit: button_bits::HOME.trailing_zeros() as u8,
        id: "home",
        label: "Home",
    },
    ButtonDescriptor {
        bit: button_bits::HOLD.trailing_zeros() as u8,
        id: "hold",
        label: "Hold",
    },
];

static PSP_ANALOG_AXES: &[AxisDescriptor] = &[
    AxisDescriptor {
        index: 0,
        id: "lx",
        label: "Analog X",
        default_deadzone_pct: 15,
    },
    AxisDescriptor {
        index: 1,
        id: "ly",
        label: "Analog Y",
        default_deadzone_pct: 15,
    },
];

static PSP_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "Main LCD",
    max_width: PSP_SCREEN_WIDTH,
    max_height: PSP_SCREEN_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 16,
    aspect_den: 9,
    touch_capable: false,
}];

static PSP_INPUT_PORTS: &[InputPortDescriptor] = &[InputPortDescriptor {
    port_id: 0,
    label: "Handheld Controls",
    kind: InputDeviceKind::Gamepad {
        buttons: PSP_GAMEPAD_BUTTONS,
        axes: PSP_ANALOG_AXES,
    },
    required: true,
}];

static PSP_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::UMD_DISC,
        name: "UMD / Executable",
        extensions: &[".iso", ".cso", ".pbp", ".elf", ".prx"],
        writable: false,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::MEMORY_STICK,
        name: "Memory Stick (ms0:/)",
        extensions: &[".sav", ".img", ".ms0"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static PSP_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::FONT,
    display_name: "Optional BYO Font (Open Fallback Active)",
    required: false,
    hle_available: true,
    expected_size: None,
}];

/// Authoritative static capability descriptor for `sys-psp` (`SystemId::Psp`).
pub static PSP_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Psp,
    display_name: "PSP",
    native_fps_num: PSP_FPS_NUM,
    native_fps_den: PSP_FPS_DEN,
    displays: PSP_DISPLAYS,
    input_ports: PSP_INPUT_PORTS,
    media_slots: PSP_MEDIA_SLOTS,
    firmware_slots: PSP_FIRMWARE_SLOTS,
    supports_gpu_3d: true,
    supports_save_state: true,
    default_rewind_stride: 6,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psp_descriptor_matches_specification() {
        assert_eq!(PSP_DESCRIPTOR.id, SystemId::Psp);
        assert_eq!(PSP_DESCRIPTOR.display_name, "PSP");
        assert_eq!(PSP_DESCRIPTOR.native_fps_num, 60_000);
        assert_eq!(PSP_DESCRIPTOR.native_fps_den, 1_001);
        assert!((PSP_DESCRIPTOR.native_fps() - 59.94006).abs() < 0.001);
        assert!(PSP_DESCRIPTOR.supports_gpu_3d);
        assert!(PSP_DESCRIPTOR.supports_save_state);
        assert_eq!(PSP_DESCRIPTOR.default_rewind_stride, 6);

        assert_eq!(PSP_DESCRIPTOR.displays.len(), 1);
        let d0 = PSP_DESCRIPTOR.displays[0];
        assert_eq!((d0.max_width, d0.max_height), (480, 272));
        assert_eq!((d0.par_num, d0.par_den), (1, 1));
        assert_eq!((d0.aspect_num, d0.aspect_den), (16, 9));
        assert!(!d0.touch_capable);

        assert_eq!(PSP_DESCRIPTOR.input_ports.len(), 1);
        match PSP_DESCRIPTOR.input_ports[0].kind {
            InputDeviceKind::Gamepad { buttons, axes } => {
                let ids: Vec<&str> = buttons.iter().map(|b| b.id).collect();
                assert_eq!(
                    ids,
                    vec![
                        "up", "down", "left", "right", "n", "s", "e", "w", "l", "r", "start",
                        "select", "home", "hold"
                    ]
                );
                let axis_ids: Vec<&str> = axes.iter().map(|a| a.id).collect();
                assert_eq!(axis_ids, vec!["lx", "ly"]);
                assert_eq!(axes[0].default_deadzone_pct, 15);
                assert_eq!(axes[1].default_deadzone_pct, 15);
            }
            other => panic!("expected Gamepad, got {other:?}"),
        }

        assert_eq!(PSP_DESCRIPTOR.media_slots.len(), 2);
        assert_eq!(PSP_DESCRIPTOR.media_slots[0].slot_id, media_slots::UMD_DISC);
        assert!(!PSP_DESCRIPTOR.media_slots[0].required);
        assert!(!PSP_DESCRIPTOR.media_slots[0].writable);
        assert!(!PSP_DESCRIPTOR.media_slots[0].hot_swappable);
        assert_eq!(
            PSP_DESCRIPTOR.media_slots[0].extensions,
            &[".iso", ".cso", ".pbp", ".elf", ".prx"]
        );
        assert_eq!(
            PSP_DESCRIPTOR.media_slots[1].slot_id,
            media_slots::MEMORY_STICK
        );
        assert!(PSP_DESCRIPTOR.media_slots[1].writable);
        assert!(!PSP_DESCRIPTOR.media_slots[1].required);

        assert_eq!(PSP_DESCRIPTOR.firmware_slots.len(), 1);
        assert_eq!(PSP_DESCRIPTOR.firmware_slots[0].id, firmware_ids::FONT);
        assert!(PSP_DESCRIPTOR.firmware_slots[0].hle_available);
        assert!(!PSP_DESCRIPTOR.firmware_slots[0].required);
    }

    #[test]
    fn psp_config_clamping_and_presets() {
        assert_eq!(clamp_3d_scale(0), 1);
        assert_eq!(clamp_3d_scale(4), 4);
        assert_eq!(clamp_3d_scale(8), 4);
        assert_eq!(clamp_ram_mb(16), 32);
        assert_eq!(clamp_ram_mb(32), 32);
        assert_eq!(clamp_ram_mb(64), 64);

        let wasm_cfg = PspConfig::for_wasm();
        assert!(!wasm_cfg.software_3d_enabled);
        assert!(!wasm_cfg.headless_utility_auto_confirm);
        assert_eq!(wasm_cfg.ram_bytes(), 32 * 1024 * 1024);
    }
}
