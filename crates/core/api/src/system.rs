// SPDX-License-Identifier: MIT
//! System metadata descriptors, lifecycle types, execution stats, and core error types.

use alloc::string::String;
use core::fmt;
use serde::{Deserialize, Serialize};

use crate::savestate::SaveStateError;
use crate::storage::StorageError;

/// Stable numeric identifier for each emulated hardware family.
///
/// Discriminants `1..=5` cover the v1 roadmap (Phases 1–5), `6 = Gba` activates Phase 6
/// (`sys-gba`), `7 = Gb` activates Phase 7 (`sys-gb`), `8 = Psx` activates Phase 8
/// (`sys-psx`), `9 = Pce` activates Phase 9 (`sys-pce`), `10 = Pc88` activates Phase 10
/// (`sys-pc88`), `11 = Md` & `12 = Sms` activate Phase 11 (`sys-md` and independent `sys-sms`),
/// `13 = X68k` activates Phase 12 (`sys-x68k`), `14 = Pc98` activates Phase 13 (`sys-pc98`),
/// `15 = N64` activates Phase 14 (`sys-n64`), `16 = Dc` activates Phase 15 (`sys-dc`),
/// `17 = Saturn` & `30 = Sega32x` activate Phase 16 (`sys-saturn` and independent `sys-32x`),
/// `18 = NeoGeo` & `19 = Cps` activate Phase 17 (`sys-neogeo` and independent `sys-cps`),
/// `20 = Ws`, `21 = Ngp` & `22 = Vb` activate Phase 18 (`sys-ws`, `sys-ngp`, and `sys-vb`),
/// `23 = Dos`, `24 = FmTowns` & `31 = Mcd` activate Phase 19 (`sys-dos`, `sys-fmtowns`, and
/// independent `sys-mcd`), `25 = C64` & `26 = Amiga` activate Phase 20 (`sys-c64` and
/// `sys-amiga`), and `27 = Coleco`, `28 = Atari` & `29 = Lynx` activate Phase 21 (`sys-coleco`,
/// `sys-atari`, and `sys-lynx`).
/// Discriminants `1..=31` are active; `32..=35` remain permanently reserved in `docs/PLAN.md` to
/// preserve `.wstate` / `.wmov` wire compatibility and are activated as Wave 3 phases open.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SystemId {
    Nes = 1,
    Msx = 2,
    Snes = 3,
    Nds = 4,
    Psp = 5,
    Gba = 6,
    Gb = 7,
    Psx = 8,
    Pce = 9,
    Pc88 = 10,
    Md = 11,
    Sms = 12,
    X68k = 13,
    Pc98 = 14,
    N64 = 15,
    Dc = 16,
    Saturn = 17,
    NeoGeo = 18,
    Cps = 19,
    Ws = 20,
    Ngp = 21,
    Vb = 22,
    Dos = 23,
    FmTowns = 24,
    C64 = 25,
    Amiga = 26,
    Coleco = 27,
    Atari = 28,
    Lynx = 29,
    Sega32x = 30,
    Mcd = 31,
}

impl SystemId {
    /// Converts a raw little-endian `u16` discriminant into a [`SystemId`].
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::Nes),
            2 => Some(Self::Msx),
            3 => Some(Self::Snes),
            4 => Some(Self::Nds),
            5 => Some(Self::Psp),
            6 => Some(Self::Gba),
            7 => Some(Self::Gb),
            8 => Some(Self::Psx),
            9 => Some(Self::Pce),
            10 => Some(Self::Pc88),
            11 => Some(Self::Md),
            12 => Some(Self::Sms),
            13 => Some(Self::X68k),
            14 => Some(Self::Pc98),
            15 => Some(Self::N64),
            16 => Some(Self::Dc),
            17 => Some(Self::Saturn),
            18 => Some(Self::NeoGeo),
            19 => Some(Self::Cps),
            20 => Some(Self::Ws),
            21 => Some(Self::Ngp),
            22 => Some(Self::Vb),
            23 => Some(Self::Dos),
            24 => Some(Self::FmTowns),
            25 => Some(Self::C64),
            26 => Some(Self::Amiga),
            27 => Some(Self::Coleco),
            28 => Some(Self::Atari),
            29 => Some(Self::Lynx),
            30 => Some(Self::Sega32x),
            31 => Some(Self::Mcd),
            _ => None,
        }
    }

    /// Returns the lowercase canonical slug for CLI flags, filenames, and JSON.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nes => "nes",
            Self::Msx => "msx",
            Self::Snes => "snes",
            Self::Nds => "nds",
            Self::Psp => "psp",
            Self::Gba => "gba",
            Self::Gb => "gb",
            Self::Psx => "psx",
            Self::Pce => "pce",
            Self::Pc88 => "pc88",
            Self::Md => "md",
            Self::Sms => "sms",
            Self::X68k => "x68k",
            Self::Pc98 => "pc98",
            Self::N64 => "n64",
            Self::Dc => "dc",
            Self::Saturn => "saturn",
            Self::NeoGeo => "neogeo",
            Self::Cps => "cps",
            Self::Ws => "ws",
            Self::Ngp => "ngp",
            Self::Vb => "vb",
            Self::Dos => "dos",
            Self::FmTowns => "fmtowns",
            Self::C64 => "c64",
            Self::Amiga => "amiga",
            Self::Coleco => "coleco",
            Self::Atari => "atari",
            Self::Lynx => "lynx",
            Self::Sega32x => "32x",
            Self::Mcd => "mcd",
        }
    }

    /// Parses a case-insensitive system slug (`"nes"`, `"msx"`, `"snes"`, `"nds"`, `"psp"`, `"gba"`, `"gb"`, `"psx"`, `"pce"`, `"pc88"`, `"md"`, `"sms"`, `"x68k"`, `"pc98"`, `"n64"`, `"dc"`, `"saturn"`, `"neogeo"` / `"neo-geo"`, `"cps"` / `"cps1"` / `"cps-1"` / `"cps2"` / `"cps-2"`, `"ws"` / `"wsc"` / `"wonderswan"` / `"wonder-swan"`, `"ngp"` / `"ngpc"` / `"neogeopocket"` / `"neo-geo-pocket"`, `"vb"` / `"vboy"` / `"virtualboy"` / `"virtual-boy"`, `"dos"` / `"msdos"` / `"ms-dos"` / `"pc"`, `"fmtowns"` / `"fm-towns"` / `"towns"`, `"c64"` / `"commodore64"` / `"commodore-64"`, `"amiga"` / `"amiga500"` / `"a500"` / `"amiga1200"` / `"a1200"`, `"coleco"` / `"colecovision"` / `"coleco-vision"`, `"atari"` / `"atari2600"` / `"atari-2600"` / `"2600"` / `"vcs"` / `"atari7800"` / `"atari-7800"` / `"7800"` / `"prosystem"`, `"lynx"` / `"atarilynx"` / `"atari-lynx"`, `"32x"` / `"sega32x"` / `"sega-32x"`, `"mcd"` / `"megacd"` / `"mega-cd"` / `"segacd"` / `"sega-cd"`).
    pub fn from_slug(slug: &str) -> Option<Self> {
        if slug.eq_ignore_ascii_case("nes") {
            Some(Self::Nes)
        } else if slug.eq_ignore_ascii_case("msx") {
            Some(Self::Msx)
        } else if slug.eq_ignore_ascii_case("snes") {
            Some(Self::Snes)
        } else if slug.eq_ignore_ascii_case("nds") {
            Some(Self::Nds)
        } else if slug.eq_ignore_ascii_case("psp") {
            Some(Self::Psp)
        } else if slug.eq_ignore_ascii_case("gba") {
            Some(Self::Gba)
        } else if slug.eq_ignore_ascii_case("gb") {
            Some(Self::Gb)
        } else if slug.eq_ignore_ascii_case("psx") {
            Some(Self::Psx)
        } else if slug.eq_ignore_ascii_case("pce") {
            Some(Self::Pce)
        } else if slug.eq_ignore_ascii_case("pc88") {
            Some(Self::Pc88)
        } else if slug.eq_ignore_ascii_case("md") {
            Some(Self::Md)
        } else if slug.eq_ignore_ascii_case("sms") {
            Some(Self::Sms)
        } else if slug.eq_ignore_ascii_case("x68k") {
            Some(Self::X68k)
        } else if slug.eq_ignore_ascii_case("pc98") {
            Some(Self::Pc98)
        } else if slug.eq_ignore_ascii_case("n64") {
            Some(Self::N64)
        } else if slug.eq_ignore_ascii_case("dc") {
            Some(Self::Dc)
        } else if slug.eq_ignore_ascii_case("saturn") {
            Some(Self::Saturn)
        } else if slug.eq_ignore_ascii_case("neogeo") || slug.eq_ignore_ascii_case("neo-geo") {
            Some(Self::NeoGeo)
        } else if slug.eq_ignore_ascii_case("cps")
            || slug.eq_ignore_ascii_case("cps1")
            || slug.eq_ignore_ascii_case("cps-1")
            || slug.eq_ignore_ascii_case("cps2")
            || slug.eq_ignore_ascii_case("cps-2")
        {
            Some(Self::Cps)
        } else if slug.eq_ignore_ascii_case("ws")
            || slug.eq_ignore_ascii_case("wsc")
            || slug.eq_ignore_ascii_case("wonderswan")
            || slug.eq_ignore_ascii_case("wonder-swan")
        {
            Some(Self::Ws)
        } else if slug.eq_ignore_ascii_case("ngp")
            || slug.eq_ignore_ascii_case("ngpc")
            || slug.eq_ignore_ascii_case("neogeopocket")
            || slug.eq_ignore_ascii_case("neo-geo-pocket")
        {
            Some(Self::Ngp)
        } else if slug.eq_ignore_ascii_case("vb")
            || slug.eq_ignore_ascii_case("vboy")
            || slug.eq_ignore_ascii_case("virtualboy")
            || slug.eq_ignore_ascii_case("virtual-boy")
        {
            Some(Self::Vb)
        } else if slug.eq_ignore_ascii_case("dos")
            || slug.eq_ignore_ascii_case("msdos")
            || slug.eq_ignore_ascii_case("ms-dos")
            || slug.eq_ignore_ascii_case("pc")
        {
            Some(Self::Dos)
        } else if slug.eq_ignore_ascii_case("fmtowns")
            || slug.eq_ignore_ascii_case("fm-towns")
            || slug.eq_ignore_ascii_case("towns")
        {
            Some(Self::FmTowns)
        } else if slug.eq_ignore_ascii_case("c64")
            || slug.eq_ignore_ascii_case("commodore64")
            || slug.eq_ignore_ascii_case("commodore-64")
        {
            Some(Self::C64)
        } else if slug.eq_ignore_ascii_case("amiga")
            || slug.eq_ignore_ascii_case("amiga500")
            || slug.eq_ignore_ascii_case("a500")
            || slug.eq_ignore_ascii_case("amiga1200")
            || slug.eq_ignore_ascii_case("a1200")
        {
            Some(Self::Amiga)
        } else if slug.eq_ignore_ascii_case("coleco")
            || slug.eq_ignore_ascii_case("colecovision")
            || slug.eq_ignore_ascii_case("coleco-vision")
        {
            Some(Self::Coleco)
        } else if slug.eq_ignore_ascii_case("atari")
            || slug.eq_ignore_ascii_case("atari2600")
            || slug.eq_ignore_ascii_case("atari-2600")
            || slug.eq_ignore_ascii_case("2600")
            || slug.eq_ignore_ascii_case("vcs")
            || slug.eq_ignore_ascii_case("atari7800")
            || slug.eq_ignore_ascii_case("atari-7800")
            || slug.eq_ignore_ascii_case("7800")
            || slug.eq_ignore_ascii_case("prosystem")
        {
            Some(Self::Atari)
        } else if slug.eq_ignore_ascii_case("lynx")
            || slug.eq_ignore_ascii_case("atarilynx")
            || slug.eq_ignore_ascii_case("atari-lynx")
        {
            Some(Self::Lynx)
        } else if slug.eq_ignore_ascii_case("32x")
            || slug.eq_ignore_ascii_case("sega32x")
            || slug.eq_ignore_ascii_case("sega-32x")
        {
            Some(Self::Sega32x)
        } else if slug.eq_ignore_ascii_case("mcd")
            || slug.eq_ignore_ascii_case("megacd")
            || slug.eq_ignore_ascii_case("mega-cd")
            || slug.eq_ignore_ascii_case("segacd")
            || slug.eq_ignore_ascii_case("sega-cd")
        {
            Some(Self::Mcd)
        } else {
            None
        }
    }
}

impl fmt::Display for SystemId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Static capability descriptor exposed by every [`crate::Machine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SystemDescriptor {
    pub id: SystemId,
    /// Descriptive neutral display name (e.g. `"NES"`, `"MSX2+"`).
    pub display_name: &'static str,
    /// Exact rational frame rate numerator (e.g. `39_375_000` for NTSC NES).
    pub native_fps_num: u32,
    /// Exact rational frame rate denominator (e.g. `655_171` for NTSC NES).
    pub native_fps_den: u32,
    pub displays: &'static [DisplayDescriptor],
    pub input_ports: &'static [InputPortDescriptor],
    pub media_slots: &'static [MediaSlotDescriptor],
    pub firmware_slots: &'static [FirmwareSlotDescriptor],
    pub supports_gpu_3d: bool,
    pub supports_save_state: bool,
    /// Recommended Rewind snapshot stride (`1` for 8/16-bit, `4..=10` for NDS/PSP).
    pub default_rewind_stride: u8,
}

impl SystemDescriptor {
    /// Computes the nominal floating-point frame rate in Hz.
    #[inline]
    pub fn native_fps(&self) -> f64 {
        if self.native_fps_den == 0 {
            60.0
        } else {
            self.native_fps_num as f64 / self.native_fps_den as f64
        }
    }
}

/// Static metadata for a display output screen.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DisplayDescriptor {
    /// `0` = primary display, `1` = secondary display (e.g. NDS bottom screen or Dreamcast VMU `48×32` LCD).
    pub id: u8,
    pub label: &'static str,
    pub max_width: u16,
    pub max_height: u16,
    /// Pixel Aspect Ratio numerator (e.g. `8` for NTSC `8:7`).
    pub par_num: u16,
    /// Pixel Aspect Ratio denominator (e.g. `7` for NTSC `8:7`).
    pub par_den: u16,
    /// Display Aspect Ratio numerator (e.g. `4` for `4:3`, `16` for `16:9`).
    pub aspect_num: u16,
    /// Display Aspect Ratio denominator (e.g. `3` for `4:3`, `9` for `16:9`).
    pub aspect_den: u16,
    /// `true` when pointer clicks/touches map onto this display (e.g. NDS Display 1).
    pub touch_capable: bool,
}

/// Descriptor for a single digital button on a gamepad port.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ButtonDescriptor {
    /// Bit index (`0..32`) inside [`crate::InputFrame::pad_buttons`]`[port]`.
    pub bit: u8,
    /// Stable programmatic identifier (e.g. `"up"`, `"a"`, `"start"`).
    pub id: &'static str,
    /// Neutral human-readable label (e.g. `"D-Pad Up"`, `"A"`, `"N"`).
    pub label: &'static str,
}

/// Descriptor for an analog axis on a gamepad port.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AxisDescriptor {
    /// Axis index (`0` = LX, `1` = LY, `2` = RX, `3` = RY, `4` = LT, `5` = RT).
    pub index: u8,
    pub id: &'static str,
    pub label: &'static str,
    /// Recommended radial deadzone percentage (`0..=100`).
    pub default_deadzone_pct: u8,
}

/// Supported physical keyboard matrix layouts (used by MSX).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeyboardLayout {
    #[default]
    Intl = 0,
    Jis = 1,
    Korean2Bulsik = 2,
}

impl KeyboardLayout {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Intl),
            1 => Some(Self::Jis),
            2 => Some(Self::Korean2Bulsik),
            _ => None,
        }
    }
}

/// Input device class attached to a system port.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "type")]
pub enum InputDeviceKind {
    Gamepad {
        buttons: &'static [ButtonDescriptor],
        axes: &'static [AxisDescriptor],
    },
    KeyboardMatrix {
        rows: u8,
        cols: u8,
        layouts: &'static [KeyboardLayout],
    },
    Pointer {
        display_id: u8,
        relative: bool,
        buttons: u8,
    },
    Microphone,
}

/// Static descriptor for a single input port.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub struct InputPortDescriptor {
    pub port_id: u8,
    pub label: &'static str,
    pub kind: InputDeviceKind,
    pub required: bool,
}

/// Static descriptor for a removable or mounted media slot (cartridge, floppy, cassette, UMD).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MediaSlotDescriptor {
    pub slot_id: u8,
    pub name: &'static str,
    pub extensions: &'static [&'static str],
    pub writable: bool,
    pub required: bool,
    pub hot_swappable: bool,
}

/// Static descriptor for an optional or required user-supplied firmware / BIOS / wavebank slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FirmwareSlotDescriptor {
    pub slot_id: u8,
    pub id: &'static str,
    pub display_name: &'static str,
    pub required: bool,
    pub hle_available: bool,
    pub expected_size: Option<u32>,
}

/// Hard or soft machine reset request.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResetKind {
    Soft = 0,
    Hard = 1,
}

/// Telemetry returned by [`crate::Machine::run_frame`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameStats {
    pub cycles_executed: u64,
    pub instructions_executed: u64,
    pub frame_number: u64,
    pub audio_frames_produced: u32,
    pub gpu_command_bytes: u32,
    pub video_updated: bool,
    pub persistent_dirty: bool,
    /// Per-port haptic rumble motor intensities (`[low_motor, high_motor]` in `0..=255` for ports `0..4`).
    #[serde(default)]
    pub rumble: [[u8; 2]; 4],
}

/// Telemetry returned by [`crate::Machine::step_cycles`] and [`crate::Machine::step_instruction`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepStats {
    pub cycles_executed: u32,
    pub instructions_executed: u32,
    pub frame_completed: bool,
    pub hit_breakpoint: Option<u32>,
}

/// Unified error type returned across the core platform boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreError {
    InvalidMedia(String),
    UnsupportedMapper(u32),
    UnsupportedFormat(String),
    MissingFirmware(&'static str),
    EncryptedMediaUnsupported(&'static str),
    InvalidSlot(u8),
    Storage(StorageError),
    SaveState(SaveStateError),
    InvalidState(String),
    BufferTooSmall { needed: usize, available: usize },
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMedia(msg) => write!(f, "invalid media: {msg}"),
            Self::UnsupportedMapper(id) => write!(f, "unsupported mapper #{id}"),
            Self::UnsupportedFormat(msg) => write!(f, "unsupported format: {msg}"),
            Self::MissingFirmware(slot) => write!(f, "missing required firmware slot '{slot}'"),
            Self::EncryptedMediaUnsupported(msg) => {
                write!(
                    f,
                    "encrypted media is not supported without user firmware: {msg}"
                )
            }
            Self::InvalidSlot(slot) => write!(f, "invalid media slot {slot}"),
            Self::Storage(err) => write!(f, "storage error: {err}"),
            Self::SaveState(err) => write!(f, "savestate error: {err}"),
            Self::InvalidState(msg) => write!(f, "invalid machine state: {msg}"),
            Self::BufferTooSmall { needed, available } => {
                write!(
                    f,
                    "buffer too small: needed {needed} bytes, available {available}"
                )
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for CoreError {}

impl From<StorageError> for CoreError {
    #[inline]
    fn from(err: StorageError) -> Self {
        Self::Storage(err)
    }
}

impl From<SaveStateError> for CoreError {
    #[inline]
    fn from(err: SaveStateError) -> Self {
        Self::SaveState(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUTTONS: &[ButtonDescriptor] = &[ButtonDescriptor {
        bit: 4,
        id: "a",
        label: "A",
    }];
    const AXES: &[AxisDescriptor] = &[AxisDescriptor {
        index: 0,
        id: "lx",
        label: "Stick X",
        default_deadzone_pct: 12,
    }];
    const LAYOUTS: &[KeyboardLayout] = &[
        KeyboardLayout::Intl,
        KeyboardLayout::Jis,
        KeyboardLayout::Korean2Bulsik,
    ];

    #[test]
    fn system_id_round_trip_and_descriptor_fps() {
        for (raw, slug, expected) in [
            (1, "nes", SystemId::Nes),
            (2, "MSX", SystemId::Msx),
            (3, "snes", SystemId::Snes),
            (4, "Nds", SystemId::Nds),
            (5, "psp", SystemId::Psp),
            (6, "gba", SystemId::Gba),
            (6, "GBA", SystemId::Gba),
            (7, "gb", SystemId::Gb),
            (7, "GB", SystemId::Gb),
            (7, "Gb", SystemId::Gb),
            (8, "psx", SystemId::Psx),
            (8, "PSX", SystemId::Psx),
            (8, "Psx", SystemId::Psx),
            (9, "pce", SystemId::Pce),
            (9, "PCE", SystemId::Pce),
            (9, "Pce", SystemId::Pce),
            (10, "pc88", SystemId::Pc88),
            (10, "PC88", SystemId::Pc88),
            (10, "Pc88", SystemId::Pc88),
            (11, "md", SystemId::Md),
            (11, "MD", SystemId::Md),
            (11, "Md", SystemId::Md),
            (12, "sms", SystemId::Sms),
            (12, "SMS", SystemId::Sms),
            (12, "Sms", SystemId::Sms),
            (13, "x68k", SystemId::X68k),
            (13, "X68K", SystemId::X68k),
            (13, "X68k", SystemId::X68k),
            (14, "pc98", SystemId::Pc98),
            (14, "PC98", SystemId::Pc98),
            (14, "Pc98", SystemId::Pc98),
            (15, "n64", SystemId::N64),
            (15, "N64", SystemId::N64),
            (15, "N64", SystemId::N64),
            (16, "dc", SystemId::Dc),
            (16, "DC", SystemId::Dc),
            (16, "Dc", SystemId::Dc),
            (17, "saturn", SystemId::Saturn),
            (17, "SATURN", SystemId::Saturn),
            (17, "Saturn", SystemId::Saturn),
            (18, "neogeo", SystemId::NeoGeo),
            (18, "NEOGEO", SystemId::NeoGeo),
            (18, "NeoGeo", SystemId::NeoGeo),
            (19, "cps", SystemId::Cps),
            (19, "CPS", SystemId::Cps),
            (19, "Cps", SystemId::Cps),
            (20, "ws", SystemId::Ws),
            (20, "WS", SystemId::Ws),
            (20, "Ws", SystemId::Ws),
            (21, "ngp", SystemId::Ngp),
            (21, "NGP", SystemId::Ngp),
            (21, "Ngp", SystemId::Ngp),
            (22, "vb", SystemId::Vb),
            (22, "VB", SystemId::Vb),
            (22, "Vb", SystemId::Vb),
            (23, "dos", SystemId::Dos),
            (23, "DOS", SystemId::Dos),
            (23, "Dos", SystemId::Dos),
            (24, "fmtowns", SystemId::FmTowns),
            (24, "FMTOWNS", SystemId::FmTowns),
            (24, "FmTowns", SystemId::FmTowns),
            (25, "c64", SystemId::C64),
            (25, "C64", SystemId::C64),
            (26, "amiga", SystemId::Amiga),
            (26, "AMIGA", SystemId::Amiga),
            (26, "Amiga", SystemId::Amiga),
            (27, "coleco", SystemId::Coleco),
            (27, "COLECO", SystemId::Coleco),
            (27, "Coleco", SystemId::Coleco),
            (28, "atari", SystemId::Atari),
            (28, "ATARI", SystemId::Atari),
            (28, "Atari", SystemId::Atari),
            (29, "lynx", SystemId::Lynx),
            (29, "LYNX", SystemId::Lynx),
            (29, "Lynx", SystemId::Lynx),
            (30, "32x", SystemId::Sega32x),
            (30, "32X", SystemId::Sega32x),
            (31, "mcd", SystemId::Mcd),
            (31, "MCD", SystemId::Mcd),
            (31, "Mcd", SystemId::Mcd),
        ] {
            assert_eq!(SystemId::from_u16(raw), Some(expected));
            assert_eq!(expected as u16, raw);
            assert_eq!(SystemId::from_slug(slug), Some(expected));
            assert_eq!(expected.as_str(), slug.to_ascii_lowercase());
            assert_eq!(expected.to_string(), expected.as_str());
        }
        // Neo Geo slug aliases resolve cleanly to canonical `"neogeo"`.
        for alias in ["neo-geo", "NEO-GEO", "Neo-Geo"] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::NeoGeo));
        }
        assert_eq!(SystemId::NeoGeo.as_str(), "neogeo");
        // CPS-1 / CPS-2 slug aliases resolve cleanly to canonical `"cps"`.
        for alias in [
            "cps1", "CPS1", "cps-1", "CPS-1", "cps2", "CPS2", "cps-2", "CPS-2",
        ] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::Cps));
        }
        assert_eq!(SystemId::Cps.as_str(), "cps");
        // WonderSwan / Color slug aliases resolve cleanly to canonical `"ws"`.
        for alias in [
            "wsc",
            "WSC",
            "wonderswan",
            "WonderSwan",
            "wonder-swan",
            "WONDER-SWAN",
        ] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::Ws));
        }
        assert_eq!(SystemId::Ws.as_str(), "ws");
        // Neo Geo Pocket / Color slug aliases resolve cleanly to canonical `"ngp"`.
        for alias in [
            "ngpc",
            "NGPC",
            "neogeopocket",
            "NeoGeoPocket",
            "neo-geo-pocket",
            "NEO-GEO-POCKET",
        ] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::Ngp));
        }
        assert_eq!(SystemId::Ngp.as_str(), "ngp");
        // Virtual Boy slug aliases resolve cleanly to canonical `"vb"`.
        for alias in [
            "vboy",
            "VBOY",
            "virtualboy",
            "VirtualBoy",
            "virtual-boy",
            "VIRTUAL-BOY",
        ] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::Vb));
        }
        assert_eq!(SystemId::Vb.as_str(), "vb");
        // IBM PC / MS-DOS slug aliases resolve cleanly to canonical `"dos"`.
        for alias in ["msdos", "MSDOS", "ms-dos", "MS-DOS", "pc", "PC", "Pc"] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::Dos));
        }
        assert_eq!(SystemId::Dos.as_str(), "dos");
        // Fujitsu FM Towns slug aliases resolve cleanly to canonical `"fmtowns"`.
        for alias in [
            "fm-towns", "FM-TOWNS", "Fm-Towns", "towns", "TOWNS", "Towns",
        ] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::FmTowns));
        }
        assert_eq!(SystemId::FmTowns.as_str(), "fmtowns");
        // Commodore 64 slug aliases resolve cleanly to canonical `"c64"`.
        for alias in [
            "commodore64",
            "Commodore64",
            "COMMODORE64",
            "commodore-64",
            "COMMODORE-64",
        ] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::C64));
        }
        assert_eq!(SystemId::C64.as_str(), "c64");
        // Commodore Amiga slug aliases resolve cleanly to canonical `"amiga"`.
        for alias in [
            "amiga500",
            "Amiga500",
            "AMIGA500",
            "a500",
            "A500",
            "amiga1200",
            "Amiga1200",
            "AMIGA1200",
            "a1200",
            "A1200",
        ] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::Amiga));
        }
        assert_eq!(SystemId::Amiga.as_str(), "amiga");
        // ColecoVision slug aliases resolve cleanly to canonical `"coleco"`.
        for alias in [
            "colecovision",
            "ColecoVision",
            "COLECOVISION",
            "coleco-vision",
            "COLECO-VISION",
        ] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::Coleco));
        }
        assert_eq!(SystemId::Coleco.as_str(), "coleco");
        // Atari 2600 / 7800 slug aliases resolve cleanly to canonical `"atari"`.
        for alias in [
            "atari2600",
            "Atari2600",
            "ATARI2600",
            "atari-2600",
            "ATARI-2600",
            "2600",
            "vcs",
            "VCS",
            "atari7800",
            "Atari7800",
            "ATARI7800",
            "atari-7800",
            "ATARI-7800",
            "7800",
            "prosystem",
            "ProSystem",
            "PROSYSTEM",
        ] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::Atari));
        }
        assert_eq!(SystemId::Atari.as_str(), "atari");
        // Atari Lynx slug aliases resolve cleanly to canonical `"lynx"`.
        for alias in [
            "atarilynx",
            "AtariLynx",
            "ATARILYNX",
            "atari-lynx",
            "ATARI-LYNX",
        ] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::Lynx));
        }
        assert_eq!(SystemId::Lynx.as_str(), "lynx");
        // Sega 32X slug aliases resolve cleanly to canonical `"32x"`.
        for alias in ["sega32x", "SEGA32X", "Sega32x", "sega-32x", "SEGA-32X"] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::Sega32x));
        }
        assert_eq!(SystemId::Sega32x.as_str(), "32x");
        // Sega Mega-CD / Sega CD slug aliases resolve cleanly to canonical `"mcd"`.
        for alias in [
            "megacd", "MegaCD", "MEGACD", "mega-cd", "MEGA-CD", "segacd", "SegaCD", "SEGACD",
            "sega-cd", "SEGA-CD",
        ] {
            assert_eq!(SystemId::from_slug(alias), Some(SystemId::Mcd));
        }
        assert_eq!(SystemId::Mcd.as_str(), "mcd");
        // Reserved wire discriminants (`0`, `32..=35`) stay inactive until Wave 3 phases open.
        assert_eq!(SystemId::from_u16(0), None);
        for reserved in 32..=35 {
            assert_eq!(SystemId::from_u16(reserved), None);
        }
        assert_eq!(SystemId::from_u16(99), None);
        assert_eq!(SystemId::from_slug("unknown"), None);

        let desc = SystemDescriptor {
            id: SystemId::Nes,
            display_name: "NES",
            native_fps_num: 39_375_000,
            native_fps_den: 655_171,
            displays: &[],
            input_ports: &[
                InputPortDescriptor {
                    port_id: 0,
                    label: "P1",
                    kind: InputDeviceKind::Gamepad {
                        buttons: BUTTONS,
                        axes: AXES,
                    },
                    required: true,
                },
                InputPortDescriptor {
                    port_id: 1,
                    label: "Keyboard",
                    kind: InputDeviceKind::KeyboardMatrix {
                        rows: 11,
                        cols: 8,
                        layouts: LAYOUTS,
                    },
                    required: false,
                },
                InputPortDescriptor {
                    port_id: 2,
                    label: "Touch",
                    kind: InputDeviceKind::Pointer {
                        display_id: 1,
                        relative: false,
                        buttons: 1,
                    },
                    required: false,
                },
                InputPortDescriptor {
                    port_id: 3,
                    label: "Mic",
                    kind: InputDeviceKind::Microphone,
                    required: false,
                },
            ],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((desc.native_fps() - 60.0988).abs() < 0.001);
        assert_eq!(desc.input_ports.len(), 4);

        const GB_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "LCD",
            max_width: 160,
            max_height: 144,
            par_num: 1,
            par_den: 1,
            aspect_num: 10,
            aspect_den: 9,
            touch_capable: false,
        }];
        let gb_desc = SystemDescriptor {
            id: SystemId::Gb,
            display_name: "GB / GBC",
            native_fps_num: 4_194_304,
            native_fps_den: 70_224,
            displays: GB_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((gb_desc.native_fps() - 59.7275).abs() < 0.0005);
        assert_eq!(gb_desc.displays[0].max_width, 160);
        assert_eq!(gb_desc.displays[0].max_height, 144);

        const PCE_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "VCE",
            max_width: 512,
            max_height: 242,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
        }];
        let pce_desc = SystemDescriptor {
            id: SystemId::Pce,
            display_name: "PC Engine",
            native_fps_num: 21_477_272,
            native_fps_den: 358_770,
            displays: PCE_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((pce_desc.native_fps() - 59.8636).abs() < 0.0005);
        assert_eq!(pce_desc.displays[0].max_width, 512);
        assert_eq!(pce_desc.displays[0].max_height, 242);

        const X68K_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "CRTC",
            max_width: 1024,
            max_height: 512,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
        }];
        let x68k_desc = SystemDescriptor {
            id: SystemId::X68k,
            display_name: "Sharp X68000 / X68030",
            native_fps_num: 5545,
            native_fps_den: 100,
            displays: X68K_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 4,
        };
        assert!((x68k_desc.native_fps() - 55.45).abs() < 0.001);
        assert_eq!(x68k_desc.displays[0].max_width, 1024);
        assert_eq!(x68k_desc.displays[0].max_height, 512);
        assert_eq!(x68k_desc.default_rewind_stride, 4);

        const NEOGEO_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "LSPC2",
            max_width: 320,
            max_height: 224,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
        }];
        let neogeo_desc = SystemDescriptor {
            id: SystemId::NeoGeo,
            display_name: "SNK Neo Geo (AES / MVS)",
            native_fps_num: 595_995,
            native_fps_den: 10_000,
            displays: NEOGEO_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((neogeo_desc.native_fps() - 59.5995).abs() < 0.0005);
        assert_eq!(neogeo_desc.displays[0].max_width, 320);
        assert_eq!(neogeo_desc.displays[0].max_height, 224);

        const CPS_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "CPS PPU",
            max_width: 384,
            max_height: 224,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
        }];
        let cps_desc = SystemDescriptor {
            id: SystemId::Cps,
            display_name: "Capcom CPS-1 / CPS-2",
            native_fps_num: 596_374,
            native_fps_den: 10_000,
            displays: CPS_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((cps_desc.native_fps() - 59.6374).abs() < 0.0005);
        assert_eq!(cps_desc.displays[0].max_width, 384);
        assert_eq!(cps_desc.displays[0].max_height, 224);

        const WS_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "WonderSwan LCD",
            max_width: 224,
            max_height: 224,
            par_num: 1,
            par_den: 1,
            aspect_num: 14,
            aspect_den: 9,
            touch_capable: false,
        }];
        let ws_desc = SystemDescriptor {
            id: SystemId::Ws,
            display_name: "Bandai WonderSwan / Color",
            native_fps_num: 3_072_000,
            native_fps_den: 40_704,
            displays: WS_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((ws_desc.native_fps() - 75.4717).abs() < 0.0005);
        assert_eq!(ws_desc.displays[0].max_width, 224);
        assert_eq!(ws_desc.displays[0].max_height, 224);

        const NGP_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "K1GE / K2GE LCD",
            max_width: 160,
            max_height: 152,
            par_num: 1,
            par_den: 1,
            aspect_num: 20,
            aspect_den: 19,
            touch_capable: false,
        }];
        let ngp_desc = SystemDescriptor {
            id: SystemId::Ngp,
            display_name: "SNK Neo Geo Pocket / Color",
            native_fps_num: 6_144_000,
            native_fps_den: 102_485,
            displays: NGP_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((ngp_desc.native_fps() - 59.9502).abs() < 0.0005);
        assert_eq!(ngp_desc.displays[0].max_width, 160);
        assert_eq!(ngp_desc.displays[0].max_height, 152);

        const VB_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "VIP Stereo LED",
            max_width: 768,
            max_height: 224,
            par_num: 1,
            par_den: 1,
            aspect_num: 12,
            aspect_den: 7,
            touch_capable: false,
        }];
        let vb_desc = SystemDescriptor {
            id: SystemId::Vb,
            display_name: "Nintendo Virtual Boy",
            native_fps_num: 20_000_000,
            native_fps_den: 397_840,
            displays: VB_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((vb_desc.native_fps() - 50.2715).abs() < 0.0005);
        assert_eq!(vb_desc.displays[0].max_width, 768);
        assert_eq!(vb_desc.displays[0].max_height, 224);

        const DOS_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "VGA / VBE 2.0",
            max_width: 800,
            max_height: 600,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
        }];
        let dos_desc = SystemDescriptor {
            id: SystemId::Dos,
            display_name: "IBM PC / MS-DOS",
            native_fps_num: 25_175_000,
            native_fps_den: 359_200,
            displays: DOS_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 4,
        };
        assert!((dos_desc.native_fps() - 70.0863).abs() < 0.001);
        assert_eq!(dos_desc.displays[0].max_width, 800);
        assert_eq!(dos_desc.displays[0].max_height, 600);

        const FMTOWNS_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "Towns CRTC",
            max_width: 640,
            max_height: 480,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
        }];
        let fmtowns_desc = SystemDescriptor {
            id: SystemId::FmTowns,
            display_name: "Fujitsu FM Towns",
            native_fps_num: 5994,
            native_fps_den: 100,
            displays: FMTOWNS_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 4,
        };
        assert!((fmtowns_desc.native_fps() - 59.94).abs() < 0.001);
        assert_eq!(fmtowns_desc.displays[0].max_width, 640);
        assert_eq!(fmtowns_desc.displays[0].max_height, 480);

        const MCD_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "YM7101 VDP",
            max_width: 320,
            max_height: 480,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
        }];
        let mcd_desc = SystemDescriptor {
            id: SystemId::Mcd,
            display_name: "Sega Mega-CD / Sega CD",
            native_fps_num: 53_693_175,
            native_fps_den: 896_040,
            displays: MCD_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 2,
        };
        assert!((mcd_desc.native_fps() - 59.9227).abs() < 0.001);
        assert_eq!(mcd_desc.displays[0].max_width, 320);
        assert_eq!(mcd_desc.displays[0].max_height, 480);

        const C64_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "VIC-II",
            max_width: 384,
            max_height: 272,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
        }];
        let c64_desc = SystemDescriptor {
            id: SystemId::C64,
            display_name: "Commodore 64",
            native_fps_num: 985_248,
            native_fps_den: 19_656,
            displays: C64_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((c64_desc.native_fps() - 50.1245).abs() < 0.001);
        assert_eq!(c64_desc.displays[0].max_width, 384);
        assert_eq!(c64_desc.displays[0].max_height, 272);

        const AMIGA_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "Denise / Lisa",
            max_width: 640,
            max_height: 512,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
        }];
        let amiga_desc = SystemDescriptor {
            id: SystemId::Amiga,
            display_name: "Commodore Amiga (500 / 1200)",
            native_fps_num: 50,
            native_fps_den: 1,
            displays: AMIGA_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 2,
        };
        assert!((amiga_desc.native_fps() - 50.0).abs() < 0.001);
        assert_eq!(amiga_desc.displays[0].max_width, 640);
        assert_eq!(amiga_desc.displays[0].max_height, 512);

        const COLECO_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "TMS9918A",
            max_width: 256,
            max_height: 192,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
        }];
        let coleco_desc = SystemDescriptor {
            id: SystemId::Coleco,
            display_name: "ColecoVision",
            native_fps_num: 3_579_545,
            native_fps_den: 59_736,
            displays: COLECO_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((coleco_desc.native_fps() - 59.9227).abs() < 0.001);
        assert_eq!(coleco_desc.displays[0].max_width, 256);
        assert_eq!(coleco_desc.displays[0].max_height, 192);

        const ATARI_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "TIA / MARIA",
            max_width: 320,
            max_height: 240,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
        }];
        let atari_desc = SystemDescriptor {
            id: SystemId::Atari,
            display_name: "Atari 2600 / 7800",
            native_fps_num: 5994,
            native_fps_den: 100,
            displays: ATARI_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((atari_desc.native_fps() - 59.94).abs() < 0.001);
        assert_eq!(atari_desc.displays[0].max_width, 320);
        assert_eq!(atari_desc.displays[0].max_height, 240);

        const LYNX_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
            id: 0,
            label: "Mikey LCD",
            max_width: 160,
            max_height: 102,
            par_num: 1,
            par_den: 1,
            aspect_num: 80,
            aspect_den: 51,
            touch_capable: false,
        }];
        let lynx_desc = SystemDescriptor {
            id: SystemId::Lynx,
            display_name: "Atari Lynx",
            native_fps_num: 60,
            native_fps_den: 1,
            displays: LYNX_DISPLAYS,
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };
        assert!((lynx_desc.native_fps() - 60.0).abs() < 0.001);
        assert_eq!(lynx_desc.displays[0].max_width, 160);
        assert_eq!(lynx_desc.displays[0].max_height, 102);
    }

    #[test]
    fn frame_stats_rumble_defaults_to_zero_and_supports_1p_mbc5() {
        let stats = FrameStats::default();
        assert_eq!(stats.rumble, [[0, 0]; 4]);

        let mbc5_stats = FrameStats {
            rumble: [[255, 192], [0, 0], [0, 0], [0, 0]],
            ..FrameStats::default()
        };
        assert_eq!(mbc5_stats.rumble[0], [255, 192]);
        assert_eq!(mbc5_stats.rumble[1..], [[0, 0]; 3]);
    }
}
