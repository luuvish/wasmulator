// SPDX-License-Identifier: MIT
//! Clean-room Atari Lynx **Suzy** Hardware Sprite Engine (SCB Linked-List Blitter) & Hardware
//! Math Coprocessor (`$FC00..=$FCFF`).
//!
//! Features:
//! - Full SCB linked-list traversal directly in 64 KiB Main RAM (`SCBNEXT`, zero hot-loop heap
//!   allocations, strict cycle & bounds safety against malformed guest lists).
//! - Arbitrary 8.8 fixed-point horizontal/vertical scaling (`SPRHSIZ`, `SPRVSIZ`, `HSIZOFF`,
//!   `VSIZOFF`), signed 8.8 stretching (`STRETCH`, optional `VSTRECH`), and signed 8.8 tilting
//!   (`TILT`, `TILTACUM`), plus multi-quadrant traversal (`offset == 1`), H/V flip, and clipping.
//! - All 8 Atari Lynx sprite types (`Background`, `Background No-Coll`, `Boundary Shadow`,
//!   `Boundary`, `Normal`, `Non-Collideable`, `XOR`, `Shadow`), literal & RLE-packed sprite
//!   bitstreams, 1/2/3/4 bpp pen-index remapping (`$FCA0..=$FCA7`), and dedicated 4-bit
//!   hardware Collision Buffer (`COLLBAS`) with per-sprite depository writeback (`COLLOFF`) &
//!   `EVERON` detection.
//! - Suzy Hardware Math Unit: 16×16 → 32-bit signed/unsigned multiply (`AB * CD -> EFGH`),
//!   optional 32-bit accumulation (`JKLM += EFGH`), and 32÷16 → 32-bit divide (`EFGH / NP ->
//!   quotient ABCD, remainder JKLM`) with exact `SPRSYS` status flags.
//! - Accurate 65SC02 bus-halt DMA cycle accounting consumed via `Bus6502::{halt_low, on_halt_cycle}`.

use serde::{Deserialize, Serialize};

use crate::profile::{LYNX_DISPLAY_HEIGHT, LYNX_DISPLAY_WIDTH, LYNX_RAM_BYTES};

/// Hardware revision returned by `$FC88` (`SUZYHREV`).
pub const SUZY_HW_REV: u8 = 0x01;
/// Software revision returned by `$FC89` (`SUZYSREV`).
pub const SUZY_SW_REV: u8 = 0x00;

/// Safety cap preventing malformed/corrupt infinite SCB loops from hanging the host.
const MAX_SCBS_PER_GO: u32 = 2048;
/// Safety cap on output pixels per single `SPRGO` burst.
const MAX_PIXELS_PER_GO: u32 = 131_072;

/// Suzy hardware register offsets (`$FC00 + offset`).
pub mod reg {
    pub const TMPADRL: u8 = 0x00;
    pub const TMPADRH: u8 = 0x01;
    pub const TILTACUML: u8 = 0x02;
    pub const TILTACUMH: u8 = 0x03;
    pub const HOFFL: u8 = 0x04;
    pub const HOFFH: u8 = 0x05;
    pub const VOFFL: u8 = 0x06;
    pub const VOFFH: u8 = 0x07;
    pub const VIDBASL: u8 = 0x08;
    pub const VIDBASH: u8 = 0x09;
    pub const COLLBASL: u8 = 0x0A;
    pub const COLLBASH: u8 = 0x0B;
    pub const VIDADRL: u8 = 0x0C;
    pub const VIDADRH: u8 = 0x0D;
    pub const COLLADRL: u8 = 0x0E;
    pub const COLLADRH: u8 = 0x0F;
    pub const SCBNEXTL: u8 = 0x10;
    pub const SCBNEXTH: u8 = 0x11;
    pub const SPRDLINEL: u8 = 0x12;
    pub const SPRDLINEH: u8 = 0x13;
    pub const HPOSSTRTL: u8 = 0x14;
    pub const HPOSSTRTH: u8 = 0x15;
    pub const VPOSSTRTL: u8 = 0x16;
    pub const VPOSSTRTH: u8 = 0x17;
    pub const SPRHSIZL: u8 = 0x18;
    pub const SPRHSIZH: u8 = 0x19;
    pub const SPRVSIZL: u8 = 0x1A;
    pub const SPRVSIZH: u8 = 0x1B;
    pub const STRETCHL: u8 = 0x1C;
    pub const STRETCHH: u8 = 0x1D;
    pub const TILTL: u8 = 0x1E;
    pub const TILTH: u8 = 0x1F;
    pub const SPRDOFFL: u8 = 0x20;
    pub const SPRDOFFH: u8 = 0x21;
    pub const SPRVPOSL: u8 = 0x22;
    pub const SPRVPOSH: u8 = 0x23;
    pub const COLLOFFL: u8 = 0x24;
    pub const COLLOFFH: u8 = 0x25;
    pub const VSIZACUML: u8 = 0x26;
    pub const VSIZACUMH: u8 = 0x27;
    pub const HSIZOFFL: u8 = 0x28;
    pub const HSIZOFFH: u8 = 0x29;
    pub const VSIZOFFL: u8 = 0x2A;
    pub const VSIZOFFH: u8 = 0x2B;
    pub const SCBADRL: u8 = 0x2C;
    pub const SCBADRH: u8 = 0x2D;
    pub const PROCADRL: u8 = 0x2E;
    pub const PROCADRH: u8 = 0x2F;

    // Hardware Math Unit (`$FC52..=$FC6F`)
    pub const MATHD: u8 = 0x52;
    pub const MATHC: u8 = 0x53;
    pub const MATHB: u8 = 0x54;
    pub const MATHA: u8 = 0x55;
    pub const MATHP: u8 = 0x56;
    pub const MATHN: u8 = 0x57;
    pub const MATHH: u8 = 0x60;
    pub const MATHG: u8 = 0x61;
    pub const MATHF: u8 = 0x62;
    pub const MATHE: u8 = 0x63;
    pub const MATHM: u8 = 0x6C;
    pub const MATHL: u8 = 0x6D;
    pub const MATHK: u8 = 0x6E;
    pub const MATHJ: u8 = 0x6F;

    // Sprite control, status, pen palette, inputs & cartridge ports
    pub const SPRCTL0: u8 = 0x80;
    pub const SPRCTL1: u8 = 0x81;
    pub const SPRCOLL: u8 = 0x82;
    pub const SPRINIT: u8 = 0x83;
    pub const SUZYHREV: u8 = 0x88;
    pub const SUZYSREV: u8 = 0x89;
    pub const SUZYBUSEN: u8 = 0x90;
    pub const SPRGO: u8 = 0x91;
    pub const SPRSYS: u8 = 0x92;
    pub const PEN_BASE: u8 = 0xA0; // $FCA0..=$FCA7 (8 bytes = 16 × 4-bit pens)
    pub const JOYSTICK: u8 = 0xB0;
    pub const SWITCHES: u8 = 0xB1;
    pub const RCART0: u8 = 0xB2;
    pub const RCART1: u8 = 0xB3;
}

/// Atari Lynx Suzy 8 hardware sprite types (`SPRCTL0` bits `2..0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SpriteType {
    /// `0`: Opaque all pens; writes collision ID; no collision read/depository update.
    Background = 0,
    /// `1`: Opaque all pens; no collision read or write.
    BackgroundNoColl = 1,
    /// `2`: `0x00` transparent; `0x0E` shadow (video only); `0x0F` boundary (coll only); else both.
    BoundaryShadow = 2,
    /// `3`: `0x00` transparent; `0x0F` boundary (coll only); else video + coll.
    Boundary = 3,
    /// `4`: `0x00` transparent; all non-zero pens draw video + read/write collision.
    Normal = 4,
    /// `5`: `0x00` transparent; all non-zero pens draw video only (no collision).
    NonCollideable = 5,
    /// `6`: `0x00` transparent; XORs pen into video (`dst ^= pen`) + read/write collision.
    Xor = 6,
    /// `7`: `0x00` transparent; `0x0E` shadow (video only); else video + coll.
    Shadow = 7,
}

impl SpriteType {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 0x07 {
            0 => Self::Background,
            1 => Self::BackgroundNoColl,
            2 => Self::BoundaryShadow,
            3 => Self::Boundary,
            4 => Self::Normal,
            5 => Self::NonCollideable,
            6 => Self::Xor,
            _ => Self::Shadow,
        }
    }
}

/// Summary telemetry of the last `SPRGO` burst (for `DebugInspector` and unit tests).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuzyLastBurstStats {
    pub scbs_processed: u32,
    pub pixels_drawn: u32,
    pub dma_cycles: u32,
    pub last_scb_addr: u16,
    pub last_coll_hit: u8,
}

/// Complete serializable Atari Lynx Suzy state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Suzy {
    // Geometry & address registers
    pub tmpadr: u16,
    pub tiltacum: u16,
    pub hoff: i16,
    pub voff: i16,
    pub vidbas: u16,
    pub collbas: u16,
    pub vidadr: u16,
    pub colladr: u16,
    pub scbnext: u16,
    pub sprdline: u16,
    pub hposstrt: i16,
    pub vposstrt: i16,
    pub sprhsiz: u16,
    pub sprvsiz: u16,
    pub stretch: i16,
    pub tilt: i16,
    pub sprdoff: u16,
    pub sprvpos: i16,
    pub colloff: u16,
    pub vsizacum: u16,
    pub hsizoff: u16,
    pub vsizoff: u16,
    pub scbadr: u16,
    pub procadr: u16,

    // Hardware Math registers (`AB`, `CD`, `NP`, `EFGH`, `JKLM`)
    pub math_a: u8,
    pub math_b: u8,
    pub math_c: u8,
    pub math_d: u8,
    pub math_p: u8,
    pub math_n: u8,
    pub math_e: u8,
    pub math_f: u8,
    pub math_g: u8,
    pub math_h: u8,
    pub math_j: u8,
    pub math_k: u8,
    pub math_l: u8,
    pub math_m: u8,

    // Math status flags (mirrored in `SPRSYS` read)
    pub math_signed: bool,
    pub math_accumulate: bool,
    pub math_warning: bool,
    pub math_last_carry: bool,

    // Sprite control / system flags
    pub sprctl0: u8,
    pub sprctl1: u8,
    pub sprcoll: u8,
    pub sprinit: u8,
    pub suzy_bus_en: bool,
    pub sprgo_flags: u8,
    pub no_collide_global: bool,
    pub vstretch: bool,
    pub lefthand: bool,
    pub unsafe_access: bool,
    pub sprite_stopped: bool,
    pub everon_enabled: bool,

    /// 16-entry 4-bit pen index table (`$FCA0..=$FCA7`, packed 2 nibbles/byte).
    pub pen_index: [u8; 16],

    /// Latched active-HIGH `$FCB0` (`JOYSTICK`) and `$FCB1` (`SWITCHES`) inputs.
    pub joystick_reg: u8,
    pub switches_reg: u8,

    /// Remaining 65SC02 bus-halt DMA cycles owed for the active `SPRGO` burst.
    pub halt_cycles_remaining: u32,
    /// Total bus-halt cycles consumed since reset (telemetry).
    pub total_halt_cycles: u64,
    /// Telemetry from the most recent `SPRGO` execution.
    pub last_burst: SuzyLastBurstStats,
}

impl Default for Suzy {
    fn default() -> Self {
        Self::new()
    }
}

impl Suzy {
    pub fn new() -> Self {
        let mut s = Self {
            tmpadr: 0,
            tiltacum: 0,
            hoff: 0,
            voff: 0,
            vidbas: 0xA000,
            collbas: 0xC000,
            vidadr: 0,
            colladr: 0,
            scbnext: 0,
            sprdline: 0,
            hposstrt: 0,
            vposstrt: 0,
            sprhsiz: 0x0100,
            sprvsiz: 0x0100,
            stretch: 0,
            tilt: 0,
            sprdoff: 0,
            sprvpos: 0,
            colloff: 0,
            vsizacum: 0,
            hsizoff: 0x007F,
            vsizoff: 0x007F,
            scbadr: 0,
            procadr: 0,
            math_a: 0,
            math_b: 0,
            math_c: 0,
            math_d: 0,
            math_p: 0,
            math_n: 0,
            math_e: 0,
            math_f: 0,
            math_g: 0,
            math_h: 0,
            math_j: 0,
            math_k: 0,
            math_l: 0,
            math_m: 0,
            math_signed: false,
            math_accumulate: false,
            math_warning: false,
            math_last_carry: false,
            sprctl0: 0,
            sprctl1: 0,
            sprcoll: 0,
            sprinit: 0,
            suzy_bus_en: false,
            sprgo_flags: 0,
            no_collide_global: false,
            vstretch: false,
            lefthand: false,
            unsafe_access: false,
            sprite_stopped: false,
            everon_enabled: false,
            pen_index: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            joystick_reg: 0,
            switches_reg: 0,
            halt_cycles_remaining: 0,
            total_halt_cycles: 0,
            last_burst: SuzyLastBurstStats::default(),
        };
        s.reset(true);
        s
    }

    pub fn reset(&mut self, hle_post_boot: bool) {
        self.tmpadr = 0;
        self.tiltacum = 0;
        self.hoff = 0;
        self.voff = 0;
        self.vidbas = 0xA000;
        self.collbas = 0xC000;
        self.vidadr = 0;
        self.colladr = 0;
        self.scbnext = 0;
        self.sprdline = 0;
        self.hposstrt = 0;
        self.vposstrt = 0;
        self.sprhsiz = 0x0100;
        self.sprvsiz = 0x0100;
        self.stretch = 0;
        self.tilt = 0;
        self.sprdoff = 0;
        self.sprvpos = 0;
        self.colloff = 0;
        self.vsizacum = 0;
        self.hsizoff = 0x007F;
        self.vsizoff = 0x007F;
        self.scbadr = 0;
        self.procadr = 0;

        self.math_a = 0;
        self.math_b = 0;
        self.math_c = 0;
        self.math_d = 0;
        self.math_p = 0;
        self.math_n = 0;
        self.math_e = 0;
        self.math_f = 0;
        self.math_g = 0;
        self.math_h = 0;
        self.math_j = 0;
        self.math_k = 0;
        self.math_l = 0;
        self.math_m = 0;
        self.math_signed = false;
        self.math_accumulate = false;
        self.math_warning = false;
        self.math_last_carry = false;

        self.sprctl0 = 0;
        self.sprctl1 = 0;
        self.sprcoll = 0;
        self.sprinit = 0;
        self.suzy_bus_en = hle_post_boot;
        self.sprgo_flags = 0;
        self.no_collide_global = false;
        self.vstretch = false;
        self.lefthand = false;
        self.unsafe_access = false;
        self.sprite_stopped = false;
        self.everon_enabled = false;
        for (i, slot) in self.pen_index.iter_mut().enumerate() {
            *slot = i as u8;
        }
        self.halt_cycles_remaining = 0;
        self.total_halt_cycles = 0;
        self.last_burst = SuzyLastBurstStats::default();
    }

    #[inline]
    pub const fn is_halting_cpu(&self) -> bool {
        self.halt_cycles_remaining > 0
    }

    /// Consumes one yielded CPU bus cycle while Suzy DMA holds `HALT` low.
    #[inline]
    pub fn on_halt_cycle(&mut self) {
        if self.halt_cycles_remaining > 0 {
            self.halt_cycles_remaining -= 1;
            self.total_halt_cycles = self.total_halt_cycles.wrapping_add(1);
        }
    }

    /// Reads a Suzy register (`offset = addr & 0xFF`, excluding `RCART0`/`RCART1` handled by Bus).
    pub fn read_reg(&self, offset: u8) -> u8 {
        match offset {
            reg::TMPADRL => self.tmpadr as u8,
            reg::TMPADRH => (self.tmpadr >> 8) as u8,
            reg::TILTACUML => self.tiltacum as u8,
            reg::TILTACUMH => (self.tiltacum >> 8) as u8,
            reg::HOFFL => self.hoff as u8,
            reg::HOFFH => (self.hoff >> 8) as u8,
            reg::VOFFL => self.voff as u8,
            reg::VOFFH => (self.voff >> 8) as u8,
            reg::VIDBASL => self.vidbas as u8,
            reg::VIDBASH => (self.vidbas >> 8) as u8,
            reg::COLLBASL => self.collbas as u8,
            reg::COLLBASH => (self.collbas >> 8) as u8,
            reg::VIDADRL => self.vidadr as u8,
            reg::VIDADRH => (self.vidadr >> 8) as u8,
            reg::COLLADRL => self.colladr as u8,
            reg::COLLADRH => (self.colladr >> 8) as u8,
            reg::SCBNEXTL => self.scbnext as u8,
            reg::SCBNEXTH => (self.scbnext >> 8) as u8,
            reg::SPRDLINEL => self.sprdline as u8,
            reg::SPRDLINEH => (self.sprdline >> 8) as u8,
            reg::HPOSSTRTL => self.hposstrt as u8,
            reg::HPOSSTRTH => (self.hposstrt >> 8) as u8,
            reg::VPOSSTRTL => self.vposstrt as u8,
            reg::VPOSSTRTH => (self.vposstrt >> 8) as u8,
            reg::SPRHSIZL => self.sprhsiz as u8,
            reg::SPRHSIZH => (self.sprhsiz >> 8) as u8,
            reg::SPRVSIZL => self.sprvsiz as u8,
            reg::SPRVSIZH => (self.sprvsiz >> 8) as u8,
            reg::STRETCHL => self.stretch as u8,
            reg::STRETCHH => (self.stretch >> 8) as u8,
            reg::TILTL => self.tilt as u8,
            reg::TILTH => (self.tilt >> 8) as u8,
            reg::SPRDOFFL => self.sprdoff as u8,
            reg::SPRDOFFH => (self.sprdoff >> 8) as u8,
            reg::SPRVPOSL => self.sprvpos as u8,
            reg::SPRVPOSH => (self.sprvpos >> 8) as u8,
            reg::COLLOFFL => self.colloff as u8,
            reg::COLLOFFH => (self.colloff >> 8) as u8,
            reg::VSIZACUML => self.vsizacum as u8,
            reg::VSIZACUMH => (self.vsizacum >> 8) as u8,
            reg::HSIZOFFL => self.hsizoff as u8,
            reg::HSIZOFFH => (self.hsizoff >> 8) as u8,
            reg::VSIZOFFL => self.vsizoff as u8,
            reg::VSIZOFFH => (self.vsizoff >> 8) as u8,
            reg::SCBADRL => self.scbadr as u8,
            reg::SCBADRH => (self.scbadr >> 8) as u8,
            reg::PROCADRL => self.procadr as u8,
            reg::PROCADRH => (self.procadr >> 8) as u8,

            // Hardware Math registers
            reg::MATHD => self.math_d,
            reg::MATHC => self.math_c,
            reg::MATHB => self.math_b,
            reg::MATHA => self.math_a,
            reg::MATHP => self.math_p,
            reg::MATHN => self.math_n,
            reg::MATHH => self.math_h,
            reg::MATHG => self.math_g,
            reg::MATHF => self.math_f,
            reg::MATHE => self.math_e,
            reg::MATHM => self.math_m,
            reg::MATHL => self.math_l,
            reg::MATHK => self.math_k,
            reg::MATHJ => self.math_j,

            // Control & Status
            reg::SPRCTL0 => self.sprctl0,
            reg::SPRCTL1 => self.sprctl1,
            reg::SPRCOLL => self.sprcoll,
            reg::SPRINIT => self.sprinit,
            reg::SUZYHREV => SUZY_HW_REV,
            reg::SUZYSREV => SUZY_SW_REV,
            reg::SUZYBUSEN => u8::from(self.suzy_bus_en),
            reg::SPRGO => self.sprgo_flags,
            reg::SPRSYS => {
                let busy = self.halt_cycles_remaining > 0;
                (u8::from(self.math_warning) << 6)
                    | (u8::from(self.math_last_carry) << 5)
                    | (u8::from(self.lefthand) << 4)
                    | (u8::from(self.unsafe_access) << 3)
                    | (u8::from(self.sprite_stopped) << 2)
                    | (u8::from(busy) << 1)
                    | u8::from(busy)
            }
            0xA0..=0xA7 => {
                let idx = usize::from(offset - reg::PEN_BASE) * 2;
                ((self.pen_index[idx] & 0x0F) << 4) | (self.pen_index[idx + 1] & 0x0F)
            }
            reg::JOYSTICK => self.joystick_reg,
            reg::SWITCHES => self.switches_reg,
            _ => 0xFF,
        }
    }

    /// Writes a Suzy register (`offset = addr & 0xFF`, excluding `RCART0`/`RCART1`).
    ///
    /// Returns `true` if `SPRGO` (`$FC91`) triggered a sprite DMA execution burst.
    pub fn write_reg(
        &mut self,
        offset: u8,
        val: u8,
        ram: &mut [u8; LYNX_RAM_BYTES],
        dirty_pages: &mut [u64; 1],
    ) -> bool {
        match offset {
            reg::TMPADRL => self.tmpadr = (self.tmpadr & 0xFF00) | u16::from(val),
            reg::TMPADRH => self.tmpadr = (self.tmpadr & 0x00FF) | (u16::from(val) << 8),
            reg::TILTACUML => self.tiltacum = (self.tiltacum & 0xFF00) | u16::from(val),
            reg::TILTACUMH => self.tiltacum = (self.tiltacum & 0x00FF) | (u16::from(val) << 8),
            reg::HOFFL => self.hoff = ((self.hoff as u16 & 0xFF00) | u16::from(val)) as i16,
            reg::HOFFH => {
                self.hoff = ((self.hoff as u16 & 0x00FF) | (u16::from(val) << 8)) as i16;
            }
            reg::VOFFL => self.voff = ((self.voff as u16 & 0xFF00) | u16::from(val)) as i16,
            reg::VOFFH => {
                self.voff = ((self.voff as u16 & 0x00FF) | (u16::from(val) << 8)) as i16;
            }
            reg::VIDBASL => self.vidbas = (self.vidbas & 0xFF00) | u16::from(val),
            reg::VIDBASH => self.vidbas = (self.vidbas & 0x00FF) | (u16::from(val) << 8),
            reg::COLLBASL => self.collbas = (self.collbas & 0xFF00) | u16::from(val),
            reg::COLLBASH => self.collbas = (self.collbas & 0x00FF) | (u16::from(val) << 8),
            reg::VIDADRL => self.vidadr = (self.vidadr & 0xFF00) | u16::from(val),
            reg::VIDADRH => self.vidadr = (self.vidadr & 0x00FF) | (u16::from(val) << 8),
            reg::COLLADRL => self.colladr = (self.colladr & 0xFF00) | u16::from(val),
            reg::COLLADRH => self.colladr = (self.colladr & 0x00FF) | (u16::from(val) << 8),
            reg::SCBNEXTL => self.scbnext = (self.scbnext & 0xFF00) | u16::from(val),
            reg::SCBNEXTH => self.scbnext = (self.scbnext & 0x00FF) | (u16::from(val) << 8),
            reg::SPRDLINEL => self.sprdline = (self.sprdline & 0xFF00) | u16::from(val),
            reg::SPRDLINEH => self.sprdline = (self.sprdline & 0x00FF) | (u16::from(val) << 8),
            reg::HPOSSTRTL => {
                self.hposstrt = ((self.hposstrt as u16 & 0xFF00) | u16::from(val)) as i16;
            }
            reg::HPOSSTRTH => {
                self.hposstrt = ((self.hposstrt as u16 & 0x00FF) | (u16::from(val) << 8)) as i16;
            }
            reg::VPOSSTRTL => {
                self.vposstrt = ((self.vposstrt as u16 & 0xFF00) | u16::from(val)) as i16;
            }
            reg::VPOSSTRTH => {
                self.vposstrt = ((self.vposstrt as u16 & 0x00FF) | (u16::from(val) << 8)) as i16;
            }
            reg::SPRHSIZL => self.sprhsiz = (self.sprhsiz & 0xFF00) | u16::from(val),
            reg::SPRHSIZH => self.sprhsiz = (self.sprhsiz & 0x00FF) | (u16::from(val) << 8),
            reg::SPRVSIZL => self.sprvsiz = (self.sprvsiz & 0xFF00) | u16::from(val),
            reg::SPRVSIZH => self.sprvsiz = (self.sprvsiz & 0x00FF) | (u16::from(val) << 8),
            reg::STRETCHL => {
                self.stretch = ((self.stretch as u16 & 0xFF00) | u16::from(val)) as i16;
            }
            reg::STRETCHH => {
                self.stretch = ((self.stretch as u16 & 0x00FF) | (u16::from(val) << 8)) as i16;
            }
            reg::TILTL => self.tilt = ((self.tilt as u16 & 0xFF00) | u16::from(val)) as i16,
            reg::TILTH => self.tilt = ((self.tilt as u16 & 0x00FF) | (u16::from(val) << 8)) as i16,
            reg::SPRDOFFL => self.sprdoff = (self.sprdoff & 0xFF00) | u16::from(val),
            reg::SPRDOFFH => self.sprdoff = (self.sprdoff & 0x00FF) | (u16::from(val) << 8),
            reg::SPRVPOSL => {
                self.sprvpos = ((self.sprvpos as u16 & 0xFF00) | u16::from(val)) as i16;
            }
            reg::SPRVPOSH => {
                self.sprvpos = ((self.sprvpos as u16 & 0x00FF) | (u16::from(val) << 8)) as i16;
            }
            reg::COLLOFFL => self.colloff = (self.colloff & 0xFF00) | u16::from(val),
            reg::COLLOFFH => self.colloff = (self.colloff & 0x00FF) | (u16::from(val) << 8),
            reg::VSIZACUML => self.vsizacum = (self.vsizacum & 0xFF00) | u16::from(val),
            reg::VSIZACUMH => self.vsizacum = (self.vsizacum & 0x00FF) | (u16::from(val) << 8),
            reg::HSIZOFFL => self.hsizoff = (self.hsizoff & 0xFF00) | u16::from(val),
            reg::HSIZOFFH => self.hsizoff = (self.hsizoff & 0x00FF) | (u16::from(val) << 8),
            reg::VSIZOFFL => self.vsizoff = (self.vsizoff & 0xFF00) | u16::from(val),
            reg::VSIZOFFH => self.vsizoff = (self.vsizoff & 0x00FF) | (u16::from(val) << 8),
            reg::SCBADRL => self.scbadr = (self.scbadr & 0xFF00) | u16::from(val),
            reg::SCBADRH => self.scbadr = (self.scbadr & 0x00FF) | (u16::from(val) << 8),
            reg::PROCADRL => self.procadr = (self.procadr & 0xFF00) | u16::from(val),
            reg::PROCADRH => self.procadr = (self.procadr & 0x00FF) | (u16::from(val) << 8),

            // Hardware Math Unit writes (low-byte clear semantics per Atari Lynx Suzy manual)
            reg::MATHD => {
                self.math_d = val;
                self.math_c = 0;
            }
            reg::MATHC => self.math_c = val,
            reg::MATHB => {
                self.math_b = val;
                self.math_a = 0;
            }
            reg::MATHA => {
                self.math_a = val;
                self.execute_multiply();
            }
            reg::MATHP => {
                self.math_p = val;
                self.math_n = 0;
            }
            reg::MATHN => self.math_n = val,
            reg::MATHH => {
                self.math_h = val;
                self.math_g = 0;
            }
            reg::MATHG => self.math_g = val,
            reg::MATHF => {
                self.math_f = val;
                self.math_e = 0;
            }
            reg::MATHE => {
                self.math_e = val;
                self.execute_divide();
            }
            reg::MATHM => {
                self.math_m = val;
                self.math_l = 0;
            }
            reg::MATHL => self.math_l = val,
            reg::MATHK => {
                self.math_k = val;
                self.math_j = 0;
            }
            reg::MATHJ => self.math_j = val,

            // Sprite Engine control registers
            reg::SPRCTL0 => self.sprctl0 = val,
            reg::SPRCTL1 => self.sprctl1 = val,
            reg::SPRCOLL => self.sprcoll = val,
            reg::SPRINIT => self.sprinit = val,
            reg::SUZYBUSEN => self.suzy_bus_en = (val & 0x01) != 0,
            reg::SPRGO => {
                self.sprgo_flags = val;
                self.everon_enabled = (val & 0x04) != 0;
                if (val & 0x01) != 0 && self.suzy_bus_en {
                    self.sprite_stopped = false;
                    self.execute_sprite_list(ram, dirty_pages);
                    return true;
                }
            }
            reg::SPRSYS => {
                self.math_signed = (val & 0x80) != 0;
                self.math_accumulate = (val & 0x40) != 0;
                self.no_collide_global = (val & 0x20) != 0;
                self.vstretch = (val & 0x10) != 0;
                self.lefthand = (val & 0x08) != 0;
                if (val & 0x04) != 0 {
                    self.unsafe_access = false;
                }
                if (val & 0x02) != 0 {
                    self.sprite_stopped = true;
                }
            }
            0xA0..=0xA7 => {
                let idx = usize::from(offset - reg::PEN_BASE) * 2;
                self.pen_index[idx] = (val >> 4) & 0x0F;
                self.pen_index[idx + 1] = val & 0x0F;
            }
            _ => {}
        }
        false
    }

    // ---- Hardware Math Unit (`16×16 → 32` Multiply + Accumulate, `32÷16 → 32` Divide) ----

    fn execute_multiply(&mut self) {
        let ab = u16::from_le_bytes([self.math_b, self.math_a]);
        let cd = u16::from_le_bytes([self.math_d, self.math_c]);

        let product: u32 = if self.math_signed {
            let a_s = i32::from(ab as i16);
            let c_s = i32::from(cd as i16);
            a_s.wrapping_mul(c_s) as u32
        } else {
            u32::from(ab).wrapping_mul(u32::from(cd))
        };

        let [h, g, f, e] = product.to_le_bytes();
        self.math_h = h;
        self.math_g = g;
        self.math_f = f;
        self.math_e = e;

        self.math_warning = false;
        self.math_last_carry = false;

        if self.math_accumulate {
            let accum = u32::from_le_bytes([self.math_m, self.math_l, self.math_k, self.math_j]);
            if self.math_signed {
                let (sum_i32, signed_ovf) = (accum as i32).overflowing_add(product as i32);
                let (_, carry) = accum.overflowing_add(product);
                self.math_warning = signed_ovf;
                self.math_last_carry = carry;
                let [m, l, k, j] = (sum_i32 as u32).to_le_bytes();
                self.math_m = m;
                self.math_l = l;
                self.math_k = k;
                self.math_j = j;
            } else {
                let (sum, carry) = accum.overflowing_add(product);
                self.math_warning = carry;
                self.math_last_carry = carry;
                let [m, l, k, j] = sum.to_le_bytes();
                self.math_m = m;
                self.math_l = l;
                self.math_k = k;
                self.math_j = j;
            }
        }
    }

    fn execute_divide(&mut self) {
        let dividend = u32::from_le_bytes([self.math_h, self.math_g, self.math_f, self.math_e]);
        let divisor = u16::from_le_bytes([self.math_p, self.math_n]);

        if divisor == 0 {
            self.math_d = 0xFF;
            self.math_c = 0xFF;
            self.math_b = 0xFF;
            self.math_a = 0xFF;
            self.math_m = 0x00;
            self.math_l = 0x00;
            self.math_k = 0x00;
            self.math_j = 0x00;
            self.math_warning = true;
            self.math_last_carry = true;
            return;
        }

        let d = u32::from(divisor);
        let quotient = dividend / d;
        let remainder = dividend % d;

        let [qd, qc, qb, qa] = quotient.to_le_bytes();
        self.math_d = qd;
        self.math_c = qc;
        self.math_b = qb;
        self.math_a = qa;

        let [rm, rl, rk, rj] = remainder.to_le_bytes();
        self.math_m = rm;
        self.math_l = rl;
        self.math_k = rk;
        self.math_j = rj;

        self.math_warning = false;
        self.math_last_carry = false;
    }

    // ---- Hardware SCB Linked-List Sprite Blitter ----

    #[inline]
    fn read_ram_u16(ram: &[u8; LYNX_RAM_BYTES], addr: u16) -> u16 {
        let lo = ram[usize::from(addr)];
        let hi = ram[usize::from(addr.wrapping_add(1))];
        u16::from_le_bytes([lo, hi])
    }

    #[inline]
    fn write_ram_dirty(
        ram: &mut [u8; LYNX_RAM_BYTES],
        dirty_pages: &mut [u64; 1],
        addr: u16,
        val: u8,
    ) {
        let idx = usize::from(addr);
        if ram[idx] != val {
            ram[idx] = val;
            dirty_pages[0] |= 1u64 << (idx >> 12);
        }
    }

    /// Executes the entire SCB linked list beginning at `self.scbnext` directly into 64 KiB RAM
    /// and sets `self.halt_cycles_remaining` for accurate 65SC02 bus-halt DMA arbitration.
    fn execute_sprite_list(
        &mut self,
        ram: &mut [u8; LYNX_RAM_BYTES],
        dirty_pages: &mut [u64; 1],
    ) {
        let mut scbs_processed = 0u32;
        let mut total_pixels = 0u32;
        let mut dma_cycles = 0u32;
        let mut last_scb = self.scbnext;
        let mut last_coll = 0u8;

        while self.scbnext != 0 && scbs_processed < MAX_SCBS_PER_GO && total_pixels < MAX_PIXELS_PER_GO {
            let scb_addr = self.scbnext;
            self.scbadr = scb_addr;
            last_scb = scb_addr;
            scbs_processed += 1;
            dma_cycles = dma_cycles.saturating_add(15);

            self.sprctl0 = ram[usize::from(scb_addr)];
            self.sprctl1 = ram[usize::from(scb_addr.wrapping_add(1))];
            self.sprcoll = ram[usize::from(scb_addr.wrapping_add(2))];
            self.scbnext = Self::read_ram_u16(ram, scb_addr.wrapping_add(3));

            // Skip sprite bit (`SPRCTL1` bit 2) advances straight to next SCB.
            if (self.sprctl1 & 0x04) != 0 {
                continue;
            }

            self.sprdline = Self::read_ram_u16(ram, scb_addr.wrapping_add(5));
            self.hposstrt = Self::read_ram_u16(ram, scb_addr.wrapping_add(7)) as i16;
            self.vposstrt = Self::read_ram_u16(ram, scb_addr.wrapping_add(9)) as i16;

            let reload_depth = (self.sprctl1 >> 4) & 0x03;
            let mut cursor = scb_addr.wrapping_add(11);
            if reload_depth >= 1 {
                self.sprhsiz = Self::read_ram_u16(ram, cursor);
                self.sprvsiz = Self::read_ram_u16(ram, cursor.wrapping_add(2));
                cursor = cursor.wrapping_add(4);
                dma_cycles = dma_cycles.saturating_add(4);
            }
            if reload_depth >= 2 {
                self.stretch = Self::read_ram_u16(ram, cursor) as i16;
                cursor = cursor.wrapping_add(2);
                dma_cycles = dma_cycles.saturating_add(2);
            }
            if reload_depth >= 3 {
                self.tilt = Self::read_ram_u16(ram, cursor) as i16;
                cursor = cursor.wrapping_add(2);
                dma_cycles = dma_cycles.saturating_add(2);
            }

            let bpp = ((self.sprctl0 >> 6) & 0x03) + 1;
            let reuse_palette = (self.sprctl1 & 0x08) != 0;
            if !reuse_palette {
                let pal_bytes: u16 = match bpp {
                    1 => 1,
                    2 => 2,
                    3 => 4,
                    _ => 8,
                };
                for i in 0..pal_bytes {
                    let b = ram[usize::from(cursor.wrapping_add(i))];
                    let p = usize::from(i) * 2;
                    self.pen_index[p] = (b >> 4) & 0x0F;
                    self.pen_index[p + 1] = b & 0x0F;
                }
                dma_cycles = dma_cycles.saturating_add(u32::from(pal_bytes));
            }

            let (px, cyc, coll) =
                self.render_single_sprite(ram, dirty_pages, scb_addr, bpp, MAX_PIXELS_PER_GO - total_pixels);
            total_pixels = total_pixels.saturating_add(px);
            dma_cycles = dma_cycles.saturating_add(cyc);
            last_coll = coll;
        }

        // Minimum non-zero halt when any SCB was processed so bus-halt timing is always observable.
        if scbs_processed > 0 {
            dma_cycles = dma_cycles.max(16);
        }
        self.halt_cycles_remaining = self.halt_cycles_remaining.saturating_add(dma_cycles);
        self.last_burst = SuzyLastBurstStats {
            scbs_processed,
            pixels_drawn: total_pixels,
            dma_cycles,
            last_scb_addr: last_scb,
            last_coll_hit: last_coll,
        };
    }

    fn render_single_sprite(
        &mut self,
        ram: &mut [u8; LYNX_RAM_BYTES],
        dirty_pages: &mut [u64; 1],
        scb_addr: u16,
        bpp: u8,
        pixel_budget: u32,
    ) -> (u32, u32, u8) {
        let spr_type = SpriteType::from_u8(self.sprctl0);
        let hflip = (self.sprctl0 & 0x20) != 0;
        let vflip = (self.sprctl0 & 0x10) != 0;
        let is_literal = (self.sprctl1 & 0x80) != 0;
        let coll_id = self.sprcoll & 0x0F;
        let coll_enabled = !self.no_collide_global && (self.sprcoll & 0x20) == 0;

        let init_hsiz = self.sprhsiz;
        let init_vsiz = self.sprvsiz;
        let base_x = i32::from(self.hposstrt) - i32::from(self.hoff);
        let base_y = i32::from(self.vposstrt) - i32::from(self.voff);

        let mut quad = self.sprctl1 & 0x03;
        let mut cur_x_start = base_x;
        let mut cur_y = base_y;
        let mut cur_hsiz = i32::from(init_hsiz);
        let mut cur_vsiz = i32::from(init_vsiz);
        let mut vsiz_acum = i32::from(self.vsizoff);
        let mut tilt_acum: i32 = 0;

        let mut pixels_drawn = 0u32;
        let mut dma_cycles = 0u32;
        let mut max_coll_hit = 0u8;
        let mut everon = false;

        // Reusable stack buffer for one decoded scanline of raw pen indices (zero heap alloc!).
        let mut line_pens = [0u8; 512];

        let mut line_addr = self.sprdline;
        let mut quadrants_visited = 0u8;
        let mut lines_visited = 0u32;

        loop {
            if pixels_drawn >= pixel_budget || lines_visited >= 512 {
                break;
            }
            lines_visited += 1;

            let offset = ram[usize::from(line_addr)];
            self.sprdoff = u16::from(offset);
            self.procadr = line_addr;

            if offset == 0 {
                // End of sprite data.
                break;
            }
            if offset == 1 {
                // Advance to next quadrant (max 4 quadrants per sprite).
                line_addr = line_addr.wrapping_add(1);
                quadrants_visited += 1;
                if quadrants_visited >= 4 {
                    break;
                }
                quad = (quad + 1) & 0x03;
                cur_x_start = base_x;
                cur_y = base_y;
                cur_hsiz = i32::from(init_hsiz);
                cur_vsiz = i32::from(init_vsiz);
                vsiz_acum = i32::from(self.vsizoff);
                tilt_acum = 0;
                continue;
            }

            let data_bytes = usize::from(offset - 1);
            dma_cycles = dma_cycles.saturating_add(u32::from(offset) * 2);

            let line_len = decode_sprite_line(
                ram,
                line_addr.wrapping_add(1),
                data_bytes,
                bpp,
                is_literal,
                &mut line_pens,
            );
            line_addr = line_addr.wrapping_add(u16::from(offset));

            let h_dir: i32 = if ((quad & 0x01) != 0) ^ hflip { -1 } else { 1 };
            let v_dir: i32 = if ((quad & 0x02) != 0) ^ vflip { -1 } else { 1 };

            vsiz_acum += cur_vsiz.max(0);
            let repeat_rows = (vsiz_acum >> 8).min(256);
            vsiz_acum &= 0xFF;

            for _ in 0..repeat_rows {
                if pixels_drawn >= pixel_budget {
                    break;
                }

                let screen_y = if self.lefthand {
                    i32::from(LYNX_DISPLAY_HEIGHT) - 1 - cur_y
                } else {
                    cur_y
                };

                if (0..i32::from(LYNX_DISPLAY_HEIGHT)).contains(&screen_y) {
                    let row_offset = (screen_y as u16) * 80;
                    let vid_row_base = self.vidbas.wrapping_add(row_offset);
                    let coll_row_base = self.collbas.wrapping_add(row_offset);
                    self.vidadr = vid_row_base;
                    self.colladr = coll_row_base;

                    let mut hsiz_acum = i32::from(self.hsizoff);
                    let mut cur_x = cur_x_start;
                    let eff_hsiz = cur_hsiz.max(0);

                    for &raw_idx in &line_pens[..line_len] {
                        hsiz_acum += eff_hsiz;
                        let repeat_cols = (hsiz_acum >> 8).min(320);
                        hsiz_acum &= 0xFF;
                        if repeat_cols <= 0 {
                            continue;
                        }
                        let pen = self.pen_index[usize::from(raw_idx & 0x0F)] & 0x0F;

                        for _ in 0..repeat_cols {
                            let screen_x = if self.lefthand {
                                i32::from(LYNX_DISPLAY_WIDTH) - 1 - cur_x
                            } else {
                                cur_x
                            };
                            if (0..i32::from(LYNX_DISPLAY_WIDTH)).contains(&screen_x) {
                                everon = true;
                                let sx = screen_x as u16;
                                let byte_off = sx >> 1;
                                let hi_nib = (sx & 1) == 0;
                                let hit = plot_suzy_pixel(
                                    ram,
                                    dirty_pages,
                                    vid_row_base.wrapping_add(byte_off),
                                    coll_row_base.wrapping_add(byte_off),
                                    hi_nib,
                                    spr_type,
                                    pen,
                                    coll_id,
                                    coll_enabled,
                                );
                                if hit > max_coll_hit {
                                    max_coll_hit = hit;
                                }
                                pixels_drawn += 1;
                                dma_cycles = dma_cycles.saturating_add(1);
                                if pixels_drawn >= pixel_budget {
                                    break;
                                }
                            }
                            cur_x += h_dir;
                        }
                    }
                }

                cur_y += v_dir;
                self.sprvpos = cur_y as i16;

                // Apply per-line signed 8.8 horizontal stretch & optional vertical stretch.
                cur_hsiz = (cur_hsiz + i32::from(self.stretch)).clamp(0, 0xFFFF);
                if self.vstretch {
                    cur_vsiz = (cur_vsiz + i32::from(self.stretch)).clamp(0, 0xFFFF);
                }

                // Apply per-line signed 8.8 horizontal tilt accumulator.
                if self.tilt != 0 {
                    tilt_acum += i32::from(self.tilt);
                    let dx = tilt_acum >> 8;
                    tilt_acum &= 0xFF;
                    cur_x_start += dx;
                }
            }
        }

        self.sprhsiz = cur_hsiz as u16;
        self.sprvsiz = cur_vsiz as u16;
        self.vsizacum = vsiz_acum as u16;
        self.tiltacum = (tilt_acum & 0xFFFF) as u16;
        self.sprdline = line_addr;

        // Per-sprite collision depository writeback (`ram[scb_addr + COLLOFF]`).
        let writes_depository = coll_enabled
            && matches!(
                spr_type,
                SpriteType::BoundaryShadow
                    | SpriteType::Boundary
                    | SpriteType::Normal
                    | SpriteType::Xor
                    | SpriteType::Shadow
            );
        if writes_depository {
            let dep_addr = scb_addr.wrapping_add(self.colloff);
            let mut val = max_coll_hit & 0x0F;
            if self.everon_enabled && !everon {
                val |= 0x80;
            }
            Self::write_ram_dirty(ram, dirty_pages, dep_addr, val);
            dma_cycles = dma_cycles.saturating_add(2);
        }

        (pixels_drawn, dma_cycles, max_coll_hit)
    }
}

/// MSB-first bitstream reader over wrapped 64 KiB Main RAM (zero heap allocation).
struct BitReader<'a> {
    ram: &'a [u8; LYNX_RAM_BYTES],
    addr: u16,
    bytes_left: usize,
    cur_byte: u8,
    bits_in_byte: u8,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(ram: &'a [u8; LYNX_RAM_BYTES], start_addr: u16, byte_len: usize) -> Self {
        Self {
            ram,
            addr: start_addr,
            bytes_left: byte_len,
            cur_byte: 0,
            bits_in_byte: 0,
        }
    }

    #[inline]
    fn remaining_bits(&self) -> usize {
        self.bytes_left * 8 + usize::from(self.bits_in_byte)
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Option<u8> {
        if usize::from(n) > self.remaining_bits() {
            return None;
        }
        let mut out = 0u8;
        for _ in 0..n {
            if self.bits_in_byte == 0 {
                self.cur_byte = self.ram[usize::from(self.addr)];
                self.addr = self.addr.wrapping_add(1);
                self.bytes_left -= 1;
                self.bits_in_byte = 8;
            }
            out = (out << 1) | ((self.cur_byte >> 7) & 1);
            self.cur_byte <<= 1;
            self.bits_in_byte -= 1;
        }
        Some(out)
    }
}

/// Decodes one Atari Lynx sprite scanline (either totally literal or RLE/literal packed) into
/// `out_pens`, returning the number of raw pixel indices decoded.
fn decode_sprite_line(
    ram: &[u8; LYNX_RAM_BYTES],
    start_addr: u16,
    byte_len: usize,
    bpp: u8,
    is_literal: bool,
    out_pens: &mut [u8; 512],
) -> usize {
    let mut reader = BitReader::new(ram, start_addr, byte_len);
    let mut count = 0usize;

    if is_literal {
        while count < out_pens.len() {
            let Some(px) = reader.read_bits(bpp) else {
                break;
            };
            out_pens[count] = px;
            count += 1;
        }
    } else {
        // RLE / Literal packed bitstream:
        // - 5-bit header `0b00000`: end of scanline.
        // - `bit 4 == 1`: literal run of `(header & 0x0F) + 1` pixels (`1..=16`).
        // - `bit 4 == 0`: RLE packed run of `(header & 0x0F) + 1` pixels (`2..=16`) repeating 1 value.
        while count < out_pens.len() {
            let Some(hdr) = reader.read_bits(5) else {
                break;
            };
            if hdr == 0 {
                break;
            }
            let run_len = usize::from(hdr & 0x0F) + 1;
            if (hdr & 0x10) != 0 {
                for _ in 0..run_len {
                    if count >= out_pens.len() {
                        break;
                    }
                    let Some(px) = reader.read_bits(bpp) else {
                        return count;
                    };
                    out_pens[count] = px;
                    count += 1;
                }
            } else {
                let Some(px) = reader.read_bits(bpp) else {
                    break;
                };
                for _ in 0..run_len {
                    if count >= out_pens.len() {
                        break;
                    }
                    out_pens[count] = px;
                    count += 1;
                }
            }
        }
    }
    count
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn plot_suzy_pixel(
    ram: &mut [u8; LYNX_RAM_BYTES],
    dirty_pages: &mut [u64; 1],
    vid_addr: u16,
    coll_addr: u16,
    hi_nib: bool,
    spr_type: SpriteType,
    pen: u8,
    coll_id: u8,
    coll_enabled: bool,
) -> u8 {
    // Evaluate Atari Lynx Sprite Type visibility & collision matrix.
    let (draw_video, xor_video, touch_coll, read_coll) = match spr_type {
        SpriteType::Background => (true, false, coll_enabled, false),
        SpriteType::BackgroundNoColl => (true, false, false, false),
        SpriteType::BoundaryShadow => match pen {
            0x00 => (false, false, false, false),
            0x0E => (true, false, false, false),
            0x0F => (false, false, coll_enabled, coll_enabled),
            _ => (true, false, coll_enabled, coll_enabled),
        },
        SpriteType::Boundary => match pen {
            0x00 => (false, false, false, false),
            0x0F => (false, false, coll_enabled, coll_enabled),
            _ => (true, false, coll_enabled, coll_enabled),
        },
        SpriteType::Normal => {
            if pen == 0x00 {
                (false, false, false, false)
            } else {
                (true, false, coll_enabled, coll_enabled)
            }
        }
        SpriteType::NonCollideable => {
            if pen == 0x00 {
                (false, false, false, false)
            } else {
                (true, false, false, false)
            }
        }
        SpriteType::Xor => {
            if pen == 0x00 {
                (false, false, false, false)
            } else {
                (true, true, coll_enabled, coll_enabled)
            }
        }
        SpriteType::Shadow => match pen {
            0x00 => (false, false, false, false),
            0x0E => (true, false, false, false),
            _ => (true, false, coll_enabled, coll_enabled),
        },
    };

    if draw_video {
        let idx = usize::from(vid_addr);
        let old = ram[idx];
        let next = if xor_video {
            if hi_nib {
                old ^ ((pen & 0x0F) << 4)
            } else {
                old ^ (pen & 0x0F)
            }
        } else if hi_nib {
            (old & 0x0F) | ((pen & 0x0F) << 4)
        } else {
            (old & 0xF0) | (pen & 0x0F)
        };
        if next != old {
            ram[idx] = next;
            dirty_pages[0] |= 1u64 << (idx >> 12);
        }
    }

    let mut hit = 0u8;
    if touch_coll {
        let cidx = usize::from(coll_addr);
        let old_c = ram[cidx];
        if read_coll {
            hit = if hi_nib {
                (old_c >> 4) & 0x0F
            } else {
                old_c & 0x0F
            };
        }
        let next_c = if hi_nib {
            (old_c & 0x0F) | ((coll_id & 0x0F) << 4)
        } else {
            (old_c & 0xF0) | (coll_id & 0x0F)
        };
        if next_c != old_c {
            ram[cidx] = next_c;
            dirty_pages[0] |= 1u64 << (cidx >> 12);
        }
    }

    hit
}
