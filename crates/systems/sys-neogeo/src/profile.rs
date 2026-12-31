// SPDX-License-Identifier: MIT
//! SNK Neo Geo (AES / MVS) hardware timing, machine profiles, region/BIOS configuration,
//! locked 2P button descriptors, media/firmware slots, and authoritative [`NEOGEO_DESCRIPTOR`]
//! / [`NEOGEO_MVS_DESCRIPTOR`] aligned 1:1 with `docs/systems/neogeo.md` and `apps/web`.

use alloc::format;
use alloc::string::String;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// MVS Master crystal frequency (`24.000000 MHz`).
pub const NEOGEO_MVS_MASTER_CLOCK_HZ: u32 = 24_000_000;
/// AES Master crystal frequency (`24.167829 MHz`, producing `59.5995 Hz` refresh).
pub const NEOGEO_AES_MASTER_CLOCK_HZ: u32 = 24_167_829;

/// Motorola 68000 clock frequency on MVS (`12.0 MHz`, `master / 2`).
pub const NEOGEO_M68K_CLOCK_HZ: u32 = 12_000_000;
/// Zilog Z80A sound CPU clock frequency (`4.0 MHz`, `master / 6`).
pub const NEOGEO_Z80_CLOCK_HZ: u32 = 4_000_000;
/// Yamaha YM2610 (OPNB) input clock on MVS (`8.0 MHz`, `master / 3`).
pub const NEOGEO_MVS_YM2610_CLOCK_HZ: u32 = 8_000_000;
/// Yamaha YM2610 (OPNB) input clock on AES (`24_167_829 / 3 = 8_055_943 Hz`).
pub const NEOGEO_AES_YM2610_CLOCK_HZ: u32 = 8_055_943;

/// Pixel clock cycles per scanline (`384` dots @ `6 MHz`).
pub const NEOGEO_PIXELS_PER_LINE: u32 = 384;
/// Active visible pixels per scanline (`320` dots before HBlank).
pub const NEOGEO_ACTIVE_PIXELS_PER_LINE: u32 = 320;
/// HBlank pixels per scanline (`64` dots).
pub const NEOGEO_HBLANK_PIXELS_PER_LINE: u32 =
    NEOGEO_PIXELS_PER_LINE - NEOGEO_ACTIVE_PIXELS_PER_LINE;

/// 68000 CPU cycles per scanline (`384 * 2 = 768` @ `12 MHz`).
pub const NEOGEO_M68K_CYCLES_PER_LINE: u32 = 768;
/// Z80A CPU cycles per scanline (`384 * 2 / 3 = 256` @ `4 MHz`).
pub const NEOGEO_Z80_CYCLES_PER_LINE: u32 = 256;
/// YM2610 master cycles per scanline (`384 * 4 / 3 = 512` @ `8 MHz`).
pub const NEOGEO_YM2610_CYCLES_PER_LINE: u32 = 512;

/// Total scanlines per frame (`264` lines: hardware vertical counter `$0F8..=$1FF`).
pub const NEOGEO_LINES_PER_FRAME: u16 = 264;
/// Hardware vertical counter base value at line 0 (`$0F8 = 248`, VBlank start).
pub const NEOGEO_VCOUNTER_START: u16 = 0x0F8;
/// First active visible scanline index within `0..264` (`$110 - $0F8 = 24`).
pub const NEOGEO_ACTIVE_LINE_START: u16 = 24;
/// Exclusive end of active visible scanlines (`24 + 224 = 248`, hardware vcounter `$1F0`).
pub const NEOGEO_ACTIVE_LINE_END: u16 = NEOGEO_ACTIVE_LINE_START + NEOGEO_DISPLAY_HEIGHT;
/// Scanline index where LSPC2 asserts VBlank IRQ (`IPL1`, hardware vcounter `$1F0` = line `248`),
/// providing the full authentic 40-scanline VBlank budget (`$1F0..$1FF` + `$0F8..$10F`).
pub const NEOGEO_VBLANK_IRQ_LINE: u16 = NEOGEO_ACTIVE_LINE_END;
/// Scanline index where `LSPCMODE` bit 6 reloads the raster timer (`$100 - $0F8 = 8`).
pub const NEOGEO_TIMER_VBLANK_RELOAD_LINE: u16 = 8;

/// Exact AES native frame rate numerator (`59.5995 Hz`).
pub const NEOGEO_AES_FPS_NUM: u32 = 595_995;
/// Exact AES native frame rate denominator.
pub const NEOGEO_AES_FPS_DEN: u32 = 10_000;

/// Exact MVS native frame rate numerator (`59.1856 Hz`).
pub const NEOGEO_MVS_FPS_NUM: u32 = 591_856;
/// Exact MVS native frame rate denominator.
pub const NEOGEO_MVS_FPS_DEN: u32 = 10_000;

/// Native full horizontal display width (`320` pixels).
pub const NEOGEO_DISPLAY_WIDTH: u16 = 320;
/// Overscan-cropped horizontal display width (`304` pixels; 8px cropped on left and right).
pub const NEOGEO_DISPLAY_CROPPED_WIDTH: u16 = 304;
/// Active visible vertical display height (`224` scanlines).
pub const NEOGEO_DISPLAY_HEIGHT: u16 = 224;

/// 68000 Work RAM capacity (`64 KiB`, `$100000..$10FFFF`).
pub const NEOGEO_WRAM_BYTES: usize = 64 * 1024;
/// Z80A Sound RAM capacity (`2 KiB`, `$F800..$FFFF`).
pub const NEOGEO_Z80_RAM_BYTES: usize = 2 * 1024;
/// System BIOS ROM size (`128 KiB`, `$C00000..$C1FFFF`).
pub const NEOGEO_BIOS_BYTES: usize = 128 * 1024;
/// AES Memory Card capacity (`2 KiB`, odd bytes of `$800000..$800FFF`).
pub const NEOGEO_MEMCARD_BYTES: usize = 2 * 1024;
/// MVS Backup NVRAM capacity (`64 KiB`, `$D00000..$D0FFFF`).
pub const NEOGEO_NVRAM_BYTES: usize = 64 * 1024;

/// Media slot IDs aligned 1:1 with `apps/web/src/abi/types.ts::NEOGEO_MEDIA_SLOT`.
pub mod media_slots {
    /// Neo Geo Cartridge (`.neo`, uncompressed `.zip` P/C/S/M/V bundle, or raw P-ROM).
    pub const CART: u8 = 0;
    /// AES Memory Card (`2 KiB`, `.mem`, `.mcr`, `.sav`).
    pub const MEMCARD: u8 = 1;
    /// MVS Backup NVRAM (`64 KiB`, `.nv`, `.nvram`, `.sav`, `.srm`).
    pub const NVRAM: u8 = 2;
}

/// Optional local BYO firmware slot identifiers aligned 1:1 with `apps/web`.
pub mod firmware_ids {
    /// Optional local user-provided Neo Geo System BIOS ROM (`128 KiB`).
    pub const NEOGEO_BIOS: &str = "neogeo-bios";
}

/// Locked Phase 17 SNK Neo Geo 2P button bit positions (`InputFrame.pad_buttons[0..2]`),
/// matching `apps/web/src/abi/input-frame.ts::NEOGEO_BUTTON_BITS`.
pub mod neogeo_button_bits {
    pub const UP: u32 = 1 << 0;
    pub const DOWN: u32 = 1 << 1;
    pub const LEFT: u32 = 1 << 2;
    pub const RIGHT: u32 = 1 << 3;
    pub const A: u32 = 1 << 4;
    pub const B: u32 = 1 << 5;
    pub const C: u32 = 1 << 6;
    pub const D: u32 = 1 << 7;
    pub const START: u32 = 1 << 8;
    pub const SELECT: u32 = 1 << 9;
    pub const COIN: u32 = 1 << 10;
    pub const SERVICE: u32 = 1 << 11;
    pub const TEST: u32 = 1 << 12;
}

/// Hardware machine profile (`AES` home console vs `MVS` arcade cabinet).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NeoGeoMachineMode {
    /// Home console (`59.5995 Hz`, `REG_STATUS_B` bit 7 = `0`, 2 KiB Memory Card).
    #[default]
    Aes = 0,
    /// Multi Video System arcade (`59.1856 Hz`, `REG_STATUS_B` bit 7 = `1`, Coin/Service/Test/DIPs + 64 KiB NVRAM).
    Mvs = 1,
}

impl NeoGeoMachineMode {
    /// Parses `"aes"` or `"mvs"` (case-insensitive; defaults to [`Self::Aes`]).
    pub fn parse_str(s: &str) -> Self {
        if s.eq_ignore_ascii_case("mvs") || s == "1" {
            Self::Mvs
        } else {
            Self::Aes
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Aes => "aes",
            Self::Mvs => "mvs",
        }
    }

    #[inline]
    pub const fn is_mvs(self) -> bool {
        matches!(self, Self::Mvs)
    }

    /// Returns the YM2610 input clock in Hz (`8_055_943` AES / `8_000_000` MVS).
    #[inline]
    pub const fn ym2610_clock_hz(self) -> u32 {
        match self {
            Self::Aes => NEOGEO_AES_YM2610_CLOCK_HZ,
            Self::Mvs => NEOGEO_MVS_YM2610_CLOCK_HZ,
        }
    }

    /// Returns the authoritative [`SystemDescriptor`] for this machine profile.
    #[inline]
    pub const fn descriptor(self) -> &'static SystemDescriptor {
        match self {
            Self::Aes => &NEOGEO_DESCRIPTOR,
            Self::Mvs => &NEOGEO_MVS_DESCRIPTOR,
        }
    }
}

/// Hardware territory / BIOS country code (`$C00400` / `$10FD83`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NeoGeoRegion {
    /// Japan (`BIOS_COUNTRY_CODE = 0`).
    Jp = 0,
    /// North America (`BIOS_COUNTRY_CODE = 1`).
    #[default]
    Us = 1,
    /// Europe (`BIOS_COUNTRY_CODE = 2`).
    Eu = 2,
}

impl NeoGeoRegion {
    /// Parses `"us"`, `"jp"`, or `"eu"` (case-insensitive; defaults to [`Self::Us`]).
    pub fn parse_str(s: &str) -> Self {
        if s.eq_ignore_ascii_case("jp") || s.eq_ignore_ascii_case("jpn") || s == "0" {
            Self::Jp
        } else if s.eq_ignore_ascii_case("eu") || s.eq_ignore_ascii_case("eur") || s == "2" {
            Self::Eu
        } else {
            Self::Us
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Jp => "jp",
            Self::Us => "us",
            Self::Eu => "eu",
        }
    }

    /// Hardware BIOS country code byte stored at `$C00400` / `$10FD83`.
    #[inline]
    pub const fn bios_country_code(self) -> u8 {
        self as u8
    }
}

/// BIOS selection mode (`Auto` prefers BYO `neogeo-bios` when mounted, falling back to Clean-Room HLE).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NeoGeoBiosMode {
    /// Use mounted local BYO `neogeo-bios` if present, otherwise Clean-Room HLE BIOS.
    #[default]
    Auto = 0,
    /// Force Clean-Room HLE BIOS even if BYO `neogeo-bios` is mounted.
    Hle = 1,
    /// Prefer BYO `neogeo-bios` (falls back cleanly to HLE if no BYO BIOS is mounted yet).
    Bios = 2,
}

impl NeoGeoBiosMode {
    /// Parses `"auto"`, `"hle"`, or `"bios"` (case-insensitive; defaults to [`Self::Auto`]).
    pub fn parse_str(s: &str) -> Self {
        if s.eq_ignore_ascii_case("hle") || s == "1" {
            Self::Hle
        } else if s.eq_ignore_ascii_case("bios") || s == "2" {
            Self::Bios
        } else {
            Self::Auto
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Hle => "hle",
            Self::Bios => "bios",
        }
    }
}

/// Complete runtime configuration bundle for [`crate::NeoGeoMachine`], matching
/// `apps/web/src/abi/types.ts::NeoGeoRuntimeConfig`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NeoGeoConfig {
    pub machine_mode: NeoGeoMachineMode,
    pub region: NeoGeoRegion,
    /// `false` = full `320×224` active output, `true` = `304×224` arcade overscan crop.
    pub crop_overscan: bool,
    /// `true` = authentic LSPC2 `96` sprites/scanline hardware limit; `false` = unlimited (`380`).
    pub sprite_limit: bool,
    pub bios_mode: NeoGeoBiosMode,
    /// MVS 8-bit hardware DIP switches (`$300001` active-LOW; default `0`).
    pub dip_switches: u8,
}

impl Default for NeoGeoConfig {
    #[inline]
    fn default() -> Self {
        Self {
            machine_mode: NeoGeoMachineMode::Aes,
            region: NeoGeoRegion::Us,
            crop_overscan: false,
            sprite_limit: true,
            bios_mode: NeoGeoBiosMode::Auto,
            dip_switches: 0,
        }
    }
}

impl NeoGeoConfig {
    /// Serializes video options to the JSON shape parsed by `apps/web/src/abi/wasm-loader.ts`.
    pub fn video_options_json(&self) -> String {
        format!(
            "{{\"crop_overscan\":{},\"sprite_limit\":{}}}",
            self.crop_overscan, self.sprite_limit
        )
    }

    /// Active output framebuffer width (`304` if `crop_overscan`, else `320`).
    #[inline]
    pub const fn output_width(&self) -> u16 {
        if self.crop_overscan {
            NEOGEO_DISPLAY_CROPPED_WIDTH
        } else {
            NEOGEO_DISPLAY_WIDTH
        }
    }
}

static NEOGEO_P1_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: 0,
        id: "up",
        label: "D-Pad Up",
    },
    ButtonDescriptor {
        bit: 1,
        id: "down",
        label: "D-Pad Down",
    },
    ButtonDescriptor {
        bit: 2,
        id: "left",
        label: "D-Pad Left",
    },
    ButtonDescriptor {
        bit: 3,
        id: "right",
        label: "D-Pad Right",
    },
    ButtonDescriptor {
        bit: 4,
        id: "a",
        label: "A",
    },
    ButtonDescriptor {
        bit: 5,
        id: "b",
        label: "B",
    },
    ButtonDescriptor {
        bit: 6,
        id: "c",
        label: "C",
    },
    ButtonDescriptor {
        bit: 7,
        id: "d",
        label: "D",
    },
    ButtonDescriptor {
        bit: 8,
        id: "start",
        label: "Start",
    },
    ButtonDescriptor {
        bit: 9,
        id: "select",
        label: "Select",
    },
    ButtonDescriptor {
        bit: 10,
        id: "coin",
        label: "Coin",
    },
    ButtonDescriptor {
        bit: 11,
        id: "service",
        label: "Service",
    },
    ButtonDescriptor {
        bit: 12,
        id: "test",
        label: "Test",
    },
];

static NEOGEO_P2_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: 0,
        id: "up",
        label: "D-Pad Up",
    },
    ButtonDescriptor {
        bit: 1,
        id: "down",
        label: "D-Pad Down",
    },
    ButtonDescriptor {
        bit: 2,
        id: "left",
        label: "D-Pad Left",
    },
    ButtonDescriptor {
        bit: 3,
        id: "right",
        label: "D-Pad Right",
    },
    ButtonDescriptor {
        bit: 4,
        id: "a",
        label: "A",
    },
    ButtonDescriptor {
        bit: 5,
        id: "b",
        label: "B",
    },
    ButtonDescriptor {
        bit: 6,
        id: "c",
        label: "C",
    },
    ButtonDescriptor {
        bit: 7,
        id: "d",
        label: "D",
    },
    ButtonDescriptor {
        bit: 8,
        id: "start",
        label: "Start",
    },
    ButtonDescriptor {
        bit: 9,
        id: "select",
        label: "Select",
    },
    ButtonDescriptor {
        bit: 10,
        id: "coin",
        label: "Coin",
    },
];

static NEOGEO_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "LSPC2 Display",
    max_width: NEOGEO_DISPLAY_WIDTH,
    max_height: NEOGEO_DISPLAY_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static NEOGEO_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 Arcade Stick",
        kind: InputDeviceKind::Gamepad {
            buttons: NEOGEO_P1_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 Arcade Stick",
        kind: InputDeviceKind::Gamepad {
            buttons: NEOGEO_P2_BUTTONS,
            axes: &[],
        },
        required: false,
    },
];

static NEOGEO_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CART,
        name: "Neo Geo Cartridge (.neo / .zip / P-C-S-M-V)",
        extensions: &["neo", "zip", "bin", "rom"],
        writable: false,
        required: true,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::MEMCARD,
        name: "AES Memory Card (2 KiB)",
        extensions: &["mem", "mcr", "sav"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::NVRAM,
        name: "MVS Backup NVRAM (64 KiB)",
        extensions: &["nv", "nvram", "sav", "srm"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static NEOGEO_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::NEOGEO_BIOS,
    display_name: "Neo Geo System BIOS ROM (128 KiB, optional BYO)",
    required: false,
    hle_available: true,
    expected_size: Some(NEOGEO_BIOS_BYTES as u32),
}];

/// Authoritative AES SNK Neo Geo [`SystemDescriptor`] (`SystemId::NeoGeo = 18`, `59.5995 Hz`).
pub static NEOGEO_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::NeoGeo,
    display_name: "SNK Neo Geo (AES / MVS)",
    native_fps_num: NEOGEO_AES_FPS_NUM,
    native_fps_den: NEOGEO_AES_FPS_DEN,
    displays: NEOGEO_DISPLAYS,
    input_ports: NEOGEO_INPUT_PORTS,
    media_slots: NEOGEO_MEDIA_SLOTS,
    firmware_slots: NEOGEO_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Authoritative MVS SNK Neo Geo [`SystemDescriptor`] (`SystemId::NeoGeo = 18`, `59.1856 Hz`).
pub static NEOGEO_MVS_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::NeoGeo,
    display_name: "SNK Neo Geo (AES / MVS)",
    native_fps_num: NEOGEO_MVS_FPS_NUM,
    native_fps_den: NEOGEO_MVS_FPS_DEN,
    displays: NEOGEO_DISPLAYS,
    input_ports: NEOGEO_INPUT_PORTS,
    media_slots: NEOGEO_MEDIA_SLOTS,
    firmware_slots: NEOGEO_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};
