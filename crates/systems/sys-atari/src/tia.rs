// SPDX-License-Identifier: MIT
//! Clean-room color-clock-accurate Atari 2600 TIA (Television Interface Adapter).
//!
//! Clocked at `3.579545 MHz` (NTSC) / `3.546894 MHz` (PAL), `3` color clocks per 6507 CPU cycle,
//! `228` color clocks per scanline (`68` HBlank + `160` visible pixels):
//! - 20-bit asymmetric / reflected Playfield (`PF0`/`PF1`/`PF2`, score mode, priority)
//! - 2 Players (`P0`/`P1`) with `NUSIZ` multi-copy/width, `REFP` reflection, and `VDELP` delay
//! - 2 Missiles (`M0`/`M1`) with `NUSIZ` width/multi-copy and `RESMP` player lock
//! - 1 Ball (`BL`) with `CTRLPF` width and `VDELBL` delay
//! - `HMOVE` horizontal motion including normal 8-clock left comb and early-HMOVE (cycle 73/74)
//!   no-comb / left-only shift quirks
//! - All 15 hardware pixel collision latches (`CXM0P`–`CXBLPF` & `CXPPMM`)
//! - Dynamic `VSYNC`/`VBLANK` framing + optional 50/50 phosphor-persistence frame blend
//! - 2-channel TIA polynomial audio (`AUDC0/1`, `AUDF0/1`, `AUDV0/1`) at exact `÷114` color clock
//! - Analog RC paddle capacitor discharge/charge timing (`INPT0..3`) and latched fire (`INPT4..5`).

use serde::{Deserialize, Serialize};

use crate::palette::{blend_phosphor_50, AtariPalettes};
use crate::profile::{
    AtariRegion, A2600_NTSC_ACTIVE_HEIGHT, A2600_NTSC_HEIGHT, A2600_PAL_HEIGHT, A2600_WIDTH,
    TIA_CLOCKS_PER_LINE, TIA_HBLANK_CLOCKS,
};

/// TIA write register offsets (`addr & 0x3F`).
pub mod wreg {
    pub const VSYNC: u8 = 0x00;
    pub const VBLANK: u8 = 0x01;
    pub const WSYNC: u8 = 0x02;
    pub const RSYNC: u8 = 0x03;
    pub const NUSIZ0: u8 = 0x04;
    pub const NUSIZ1: u8 = 0x05;
    pub const COLUP0: u8 = 0x06;
    pub const COLUP1: u8 = 0x07;
    pub const COLUPF: u8 = 0x08;
    pub const COLUBK: u8 = 0x09;
    pub const CTRLPF: u8 = 0x0A;
    pub const REFP0: u8 = 0x0B;
    pub const REFP1: u8 = 0x0C;
    pub const PF0: u8 = 0x0D;
    pub const PF1: u8 = 0x0E;
    pub const PF2: u8 = 0x0F;
    pub const RESP0: u8 = 0x10;
    pub const RESP1: u8 = 0x11;
    pub const RESM0: u8 = 0x12;
    pub const RESM1: u8 = 0x13;
    pub const RESBL: u8 = 0x14;
    pub const AUDC0: u8 = 0x15;
    pub const AUDC1: u8 = 0x16;
    pub const AUDF0: u8 = 0x17;
    pub const AUDF1: u8 = 0x18;
    pub const AUDV0: u8 = 0x19;
    pub const AUDV1: u8 = 0x1A;
    pub const GRP0: u8 = 0x1B;
    pub const GRP1: u8 = 0x1C;
    pub const ENAM0: u8 = 0x1D;
    pub const ENAM1: u8 = 0x1E;
    pub const ENABL: u8 = 0x1F;
    pub const HMP0: u8 = 0x20;
    pub const HMP1: u8 = 0x21;
    pub const HMM0: u8 = 0x22;
    pub const HMM1: u8 = 0x23;
    pub const HMBL: u8 = 0x24;
    pub const VDELP0: u8 = 0x25;
    pub const VDELP1: u8 = 0x26;
    pub const VDELBL: u8 = 0x27;
    pub const RESMP0: u8 = 0x28;
    pub const RESMP1: u8 = 0x29;
    pub const HMOVE: u8 = 0x2A;
    pub const HMCLR: u8 = 0x2B;
    pub const CXCLR: u8 = 0x2C;
}

/// TIA read register offsets (`addr & 0x0F`).
pub mod rreg {
    pub const CXM0P: u8 = 0x00;
    pub const CXM1P: u8 = 0x01;
    pub const CXP0FB: u8 = 0x02;
    pub const CXP1FB: u8 = 0x03;
    pub const CXM0FB: u8 = 0x04;
    pub const CXM1FB: u8 = 0x05;
    pub const CXBLPF: u8 = 0x06;
    pub const CXPPMM: u8 = 0x07;
    pub const INPT0: u8 = 0x08;
    pub const INPT1: u8 = 0x09;
    pub const INPT2: u8 = 0x0A;
    pub const INPT3: u8 = 0x0B;
    pub const INPT4: u8 = 0x0C;
    pub const INPT5: u8 = 0x0D;
}

/// Maximum Atari 2600 framebuffer pixel count (`160 × 256`).
pub const TIA_FB_PIXELS: usize = (A2600_WIDTH as usize) * (A2600_PAL_HEIGHT as usize);

/// Single TIA polynomial audio channel (`AUDC`, `AUDF`, `AUDV`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TiaAudioChannel {
    pub audc: u8,
    pub audf: u8,
    pub audv: u8,
    pub freq_counter: u8,
    pub poly4: u8,
    pub poly5: u8,
    pub poly9: u16,
    pub div6: u8,
    pub out_bit: bool,
}

impl Default for TiaAudioChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl TiaAudioChannel {
    pub const fn new() -> Self {
        Self {
            audc: 0,
            audf: 0,
            audv: 0,
            freq_counter: 0,
            poly4: 0x0F,
            poly5: 0x1F,
            poly9: 0x1FF,
            div6: 0,
            out_bit: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    fn step_poly4(&mut self) -> bool {
        let out = (self.poly4 & 1) != 0;
        let fb = ((self.poly4 & 1) ^ ((self.poly4 >> 1) & 1)) & 1;
        self.poly4 = ((self.poly4 >> 1) | (fb << 3)) & 0x0F;
        if self.poly4 == 0 {
            self.poly4 = 0x0F;
        }
        out
    }

    #[inline]
    fn step_poly5(&mut self) -> bool {
        let out = (self.poly5 & 1) != 0;
        let fb = ((self.poly5 & 1) ^ ((self.poly5 >> 2) & 1)) & 1;
        self.poly5 = ((self.poly5 >> 1) | (fb << 4)) & 0x1F;
        if self.poly5 == 0 {
            self.poly5 = 0x1F;
        }
        out
    }

    #[inline]
    fn step_poly9(&mut self) -> bool {
        let out = (self.poly9 & 1) != 0;
        let fb = ((self.poly9 & 1) ^ ((self.poly9 >> 4) & 1)) & 1;
        self.poly9 = ((self.poly9 >> 1) | (fb << 8)) & 0x1FF;
        if self.poly9 == 0 {
            self.poly9 = 0x1FF;
        }
        out
    }

    /// Clocks this TIA audio channel once at the ~31.4 kHz audio clock (`color_clock / 114`).
    #[inline]
    pub fn tick(&mut self) {
        if self.freq_counter > 0 {
            self.freq_counter -= 1;
            return;
        }
        self.freq_counter = self.audf & 0x1F;

        let p5 = self.step_poly5();
        // Exact 5-bit LFSR state decodes (verified over 31-state cycle of x^5 + x^3 + 1):
        // - div31_pulse: states 0x1F (0) & 0x10 (18) -> 18 / 13 clocks apart (exact 13/18 duty)
        // - div15_5_pulse: states 0x1F (0) & 0x05 (15) -> 15 / 16 clocks apart (÷15.5)
        let div31_pulse = self.poly5 == 0x1F || self.poly5 == 0x10;
        let div15_5_pulse = self.poly5 == 0x1F || self.poly5 == 0x05;

        match self.audc & 0x0F {
            0x0 | 0xB => {
                // Constant high (DC / volume-only PCM)
                self.out_bit = true;
            }
            0x1 => {
                // 4-bit polynomial
                self.out_bit = self.step_poly4();
            }
            0x2 => {
                // Div-15.5 (2 pulses per 31 clocks, 15/16 apart) -> 4-bit polynomial
                if div15_5_pulse {
                    self.out_bit = self.step_poly4();
                }
            }
            0x3 => {
                // 5-bit poly clocks 4-bit poly
                if p5 {
                    self.out_bit = self.step_poly4();
                }
            }
            0x4 | 0x5 => {
                // Pure square wave (div 2)
                self.out_bit = !self.out_bit;
            }
            0x6 | 0xA => {
                // Div-31 pure bass tone: toggles on 2 poly5 states (13H / 18L duty)
                if div31_pulse {
                    self.out_bit = !self.out_bit;
                }
            }
            0x7 | 0x9 => {
                // 5-bit polynomial directly
                self.out_bit = p5;
            }
            0x8 => {
                // 9-bit white-noise polynomial
                self.out_bit = self.step_poly9();
            }
            0xC | 0xD => {
                // Pure div 6 (3 clocks high, 3 clocks low)
                self.div6 = (self.div6 + 1) % 6;
                self.out_bit = self.div6 < 3;
            }
            0xE => {
                // Div-93: clocks ÷6 on the 2 div-31 pulses (~50% duty over 93 clocks)
                if div31_pulse {
                    self.div6 = (self.div6 + 1) % 6;
                    self.out_bit = self.div6 < 3;
                }
            }
            0xF if p5 => {
                // 5-bit poly -> div 6
                self.div6 = (self.div6 + 1) % 6;
                self.out_bit = self.div6 < 3;
            }
            _ => {}
        }
    }

    /// Unipolar 4-bit TIA DAC output level (`0..=15`) matching real TIA silicon + DC blocker.
    #[inline]
    pub fn sample_level(&self) -> i32 {
        let v = i32::from(self.audv & 0x0F);
        if self.out_bit || matches!(self.audc & 0x0F, 0x00 | 0x0B) {
            v
        } else {
            0
        }
    }
}

/// Hardware 160-clock horizontal position & 8-bit graphic scan counter for TIA Players (`P0`/`P1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayerCounter {
    pub counter: u8,
    pub start_delay: u8,
    pub pending_main: bool,
    pub drawing: bool,
    pub drawing_main: bool,
    pub scan_bit: u8,
    pub scan_sub: u8,
}

/// Lookup table: `true` when counter `c` (`0..160`) will NOT hit any multi-copy start-trigger
/// (`12, 28, 60, 156`) during the next 3 color clocks (`c`, `c+1`, `c+2`).
const COUNTER_SAFE_3: [bool; 160] = {
    let mut t = [true; 160];
    t[10] = false;
    t[11] = false;
    t[12] = false;
    t[26] = false;
    t[27] = false;
    t[28] = false;
    t[58] = false;
    t[59] = false;
    t[60] = false;
    t[154] = false;
    t[155] = false;
    t[156] = false;
    t
};

#[inline(always)]
const fn advance_counter_3(c: u8) -> u8 {
    let n = c + 3;
    if n >= 160 {
        n - 160
    } else {
        n
    }
}

impl PlayerCounter {
    #[inline]
    pub const fn new() -> Self {
        Self {
            counter: 0,
            start_delay: 0,
            pending_main: false,
            drawing: false,
            drawing_main: false,
            scan_bit: 0,
            scan_sub: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn can_skip_3(&self) -> bool {
        !self.drawing && self.start_delay == 0 && COUNTER_SAFE_3[usize::from(self.counter)]
    }

    #[inline(always)]
    pub(crate) fn skip_3(&mut self) {
        self.counter = advance_counter_3(self.counter);
    }

    #[inline]
    pub fn reset_to(&mut self, counter: u8) {
        self.counter = counter % 160;
        self.start_delay = 0;
        self.pending_main = false;
        self.drawing = false;
        self.drawing_main = false;
        self.scan_bit = 0;
        self.scan_sub = 0;
    }

    /// Advances the player horizontal & scan counters by 1 color clock.
    /// Returns `(pixel_on, resmp_lock_pulse)`.
    #[inline(always)]
    pub fn clock(&mut self, nusiz: u8, grp: u8, reflect: bool) -> (bool, bool) {
        let c = self.counter;
        if !self.drawing && self.start_delay == 0 && (c & 0x03) != 0 {
            self.counter = if c == 159 { 0 } else { c + 1 };
            return (false, false);
        }
        let mut pixel = false;
        let mut resmp_pulse = false;
        if self.drawing {
            if self.drawing_main && self.scan_bit == 2 && self.scan_sub == 0 {
                resmp_pulse = true;
            }
            if grp != 0 {
                let shift = if reflect {
                    self.scan_bit
                } else {
                    7 - self.scan_bit
                };
                pixel = ((grp >> shift) & 1) != 0;
            }
            let width_div = match nusiz & 0x07 {
                5 => 2,
                7 => 4,
                _ => 1,
            };
            self.scan_sub += 1;
            if self.scan_sub >= width_div {
                self.scan_sub = 0;
                self.scan_bit += 1;
                if self.scan_bit >= 8 {
                    self.drawing = false;
                    self.drawing_main = false;
                }
            }
        }
        if self.start_delay != 0 {
            self.start_delay -= 1;
            if self.start_delay == 0 {
                self.drawing = true;
                self.drawing_main = self.pending_main;
                self.scan_bit = 0;
                self.scan_sub = 0;
            }
        }
        if (c & 0x03) == 0 {
            let mode = nusiz & 0x07;
            if c == 156 {
                // 2x/4x players incur +1 color clock startup delay vs 1x players
                self.start_delay = if mode == 5 || mode == 7 { 7 } else { 6 };
                self.pending_main = true;
            } else if c == 12 {
                if mode == 1 || mode == 3 {
                    self.start_delay = 6;
                    self.pending_main = false;
                }
            } else if c == 28 {
                if mode == 2 || mode == 3 || mode == 6 {
                    self.start_delay = 6;
                    self.pending_main = false;
                }
            } else if c == 60 && (mode == 4 || mode == 6) {
                self.start_delay = 6;
                self.pending_main = false;
            }
        }
        self.counter = if c == 159 { 0 } else { c + 1 };
        (pixel, resmp_pulse)
    }

    /// Computes the nominal visible screen X (`0..160`) where the main copy starts on a normal line.
    #[inline]
    pub const fn screen_x(&self, nusiz: u8) -> u8 {
        let mode = nusiz & 0x07;
        let base: u16 = if mode == 5 || mode == 7 { 164 } else { 163 };
        ((base - (self.counter as u16 % 160)) % 160) as u8
    }
}

/// Hardware 160-clock horizontal position & width counter for TIA Missiles (`M0`/`M1`) & Ball (`BL`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissileBallCounter {
    pub counter: u8,
    pub start_delay: u8,
    pub drawing: bool,
    pub width_pos: u8,
}

impl MissileBallCounter {
    #[inline]
    pub const fn new() -> Self {
        Self {
            counter: 0,
            start_delay: 0,
            drawing: false,
            width_pos: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn can_skip_3_missile(&self) -> bool {
        !self.drawing && self.start_delay == 0 && COUNTER_SAFE_3[usize::from(self.counter)]
    }

    #[inline(always)]
    pub(crate) fn can_skip_3_ball(&self) -> bool {
        !self.drawing && self.start_delay == 0 && (self.counter < 154 || self.counter > 156)
    }

    #[inline(always)]
    pub(crate) fn skip_3(&mut self) {
        self.counter = advance_counter_3(self.counter);
    }

    #[inline]
    pub fn reset_to(&mut self, counter: u8) {
        self.counter = counter % 160;
        self.start_delay = 0;
        self.drawing = false;
        self.width_pos = 0;
    }

    #[inline(always)]
    pub fn clock(&mut self, size_reg: u8, is_missile: bool, enabled: bool) -> bool {
        let c = self.counter;
        if !self.drawing && self.start_delay == 0 && (c & 0x03) != 0 {
            self.counter = if c == 159 { 0 } else { c + 1 };
            return false;
        }
        let mut pixel = false;
        if self.drawing {
            let w = 1u8 << ((size_reg >> 4) & 0x03);
            if self.width_pos < w {
                pixel = enabled;
            }
            self.width_pos += 1;
            if self.width_pos >= w {
                self.drawing = false;
            }
        }
        if self.start_delay != 0 {
            self.start_delay -= 1;
            if self.start_delay == 0 {
                self.drawing = true;
                self.width_pos = 0;
            }
        }
        if (c & 0x03) == 0 {
            if c == 156 {
                self.start_delay = 5;
            } else if is_missile {
                let mode = size_reg & 0x07;
                if (c == 12 && (mode == 1 || mode == 3))
                    || (c == 28 && (mode == 2 || mode == 3 || mode == 6))
                    || (c == 60 && (mode == 4 || mode == 6))
                {
                    self.start_delay = 5;
                }
            }
        }
        self.counter = if c == 159 { 0 } else { c + 1 };
        pixel
    }

    #[inline]
    pub const fn screen_x(&self) -> u8 {
        ((162u16 - (self.counter as u16 % 160)) % 160) as u8
    }
}

/// Serializable SaveState snapshot of [`Tia`] (excluding RGBA caches reconstructed from indices).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TiaState {
    pub region: AtariRegion,
    pub horiz_clock: u16,
    pub scanline: u16,
    pub frame_lines: u16,
    pub presented_height: u16,
    pub vsync: u8,
    pub vblank: u8,
    pub wsync_halt: bool,
    pub hmove_blank: bool,
    pub hmove_delay: u8,
    pub hm_start_delay: u8,
    pub hm_running: bool,
    pub hm_counter: u8,
    pub hm_active_mask: u8,
    pub nusiz0: u8,
    pub nusiz1: u8,
    pub colup0: u8,
    pub colup1: u8,
    pub colupf: u8,
    pub colubk: u8,
    pub ctrlpf: u8,
    pub refp0: u8,
    pub refp1: u8,
    pub pf0: u8,
    pub pf1: u8,
    pub pf2: u8,
    pub pf_bits: u32,
    pub pf_bits_pending: u32,
    pub pf_delay: u8,
    pub pf_latched_bit: bool,
    pub grp0: u8,
    pub grp1: u8,
    pub grp0_old: u8,
    pub grp1_old: u8,
    pub enam0: u8,
    pub enam1: u8,
    pub enabl: u8,
    pub enabl_old: u8,
    pub hmp0: u8,
    pub hmp1: u8,
    pub hmm0: u8,
    pub hmm1: u8,
    pub hmbl: u8,
    pub vdelp0: u8,
    pub vdelp1: u8,
    pub vdelbl: u8,
    pub resmp0: u8,
    pub resmp1: u8,
    pub p0: PlayerCounter,
    pub p1: PlayerCounter,
    pub m0: MissileBallCounter,
    pub m1: MissileBallCounter,
    pub bl: MissileBallCounter,
    pub cxm0p: u8,
    pub cxm1p: u8,
    pub cxp0fb: u8,
    pub cxp1fb: u8,
    pub cxm0fb: u8,
    pub cxm1fb: u8,
    pub cxblpf: u8,
    pub cxppmm: u8,
    pub audio_div: u16,
    pub audio_ch: [TiaAudioChannel; 2],
    pub paddle_pos: [u16; 4],
    pub paddle_charge_cycles: u32,
    pub inpt4_raw: bool,
    pub inpt5_raw: bool,
    pub inpt4_latched: bool,
    pub inpt5_latched: bool,
    pub proline_attached: [bool; 2],
    pub proline_two_btn: [bool; 2],
    pub proline_inpt: [bool; 4],
    pub bw_mode: bool,
    pub frame_complete: bool,
    pub vsync_seen_lines: u16,
}

/// Clean-room color-clock-accurate Atari 2600 TIA.
#[derive(Clone, Debug)]
pub struct Tia {
    pub region: AtariRegion,
    /// Current horizontal color clock within the scanline (`0..228`).
    pub horiz_clock: u16,
    /// Scanline counter since end of `VSYNC` (used to map visible lines to framebuffer rows).
    pub scanline: u16,
    /// Total scanlines elapsed in the current frame (tracks dynamic VSYNC length).
    pub frame_lines: u16,
    /// Active presented height for the completed frame (`192..=228` NTSC / `228..=256` PAL).
    pub presented_height: u16,
    pub vsync: u8,
    pub vblank: u8,
    /// True after `STA WSYNC`, holding 6507 `RDY` low until cycle 0 (`horiz_clock == 0`) begins.
    pub wsync_halt: bool,
    /// True when `HMOVE` extends HBlank by 8 clocks (`68..76`); reset at `horiz_clock == 0` (`SHB`).
    pub hmove_blank: bool,
    /// 3-clock delay from `HMOVE` write until `hmove_blank` latches.
    pub hmove_delay: u8,
    /// 3-clock delay after `hmove_blank` latch until the 15-step `HMEC` clock begins.
    pub hm_start_delay: u8,
    /// True while the 4-bit `HMOVE` counter (`0..15`) is actively stepping.
    pub hm_running: bool,
    /// Current 4-bit `HMOVE` comparator counter (`0..=15`).
    pub hm_counter: u8,
    /// Bitmask of objects receiving `HMEC` clocks during HBlank (`bit 0=P0, 1=P1, 2=M0, 3=M1, 4=BL`).
    pub hm_active_mask: u8,

    pub nusiz0: u8,
    pub nusiz1: u8,
    pub colup0: u8,
    pub colup1: u8,
    pub colupf: u8,
    pub colubk: u8,
    pub ctrlpf: u8,
    pub refp0: u8,
    pub refp1: u8,
    pub pf0: u8,
    pub pf1: u8,
    pub pf2: u8,
    /// Active 20-bit playfield pattern (`bit 0` = leftmost PF pixel `x=0..3`).
    pf_bits: u32,
    /// Pending 20-bit playfield pattern delayed by 2 color clocks on `PF0/PF1/PF2` writes.
    pf_bits_pending: u32,
    /// Remaining color clocks before `pf_bits_pending` commits into `pf_bits`.
    pf_delay: u8,
    /// Playfield pixel bit latched on each 4-color-clock (`hc & 3 == 0`) playfield boundary.
    pf_latched_bit: bool,

    pub grp0: u8,
    pub grp1: u8,
    pub grp0_old: u8,
    pub grp1_old: u8,
    pub enam0: u8,
    pub enam1: u8,
    pub enabl: u8,
    pub enabl_old: u8,

    pub hmp0: u8,
    pub hmp1: u8,
    pub hmm0: u8,
    pub hmm1: u8,
    pub hmbl: u8,

    pub vdelp0: u8,
    pub vdelp1: u8,
    pub vdelbl: u8,
    pub resmp0: u8,
    pub resmp1: u8,

    /// Per-object hardware 160-clock position & scan counters (`P0`, `P1`, `M0`, `M1`, `BL`).
    pub p0: PlayerCounter,
    pub p1: PlayerCounter,
    pub m0: MissileBallCounter,
    pub m1: MissileBallCounter,
    pub bl: MissileBallCounter,

    // All 15 hardware collision latches across 8 read registers.
    pub cxm0p: u8,
    pub cxm1p: u8,
    pub cxp0fb: u8,
    pub cxp1fb: u8,
    pub cxm0fb: u8,
    pub cxm1fb: u8,
    pub cxblpf: u8,
    pub cxppmm: u8,

    /// Divider generating the ~31.4 kHz TIA audio clock (`÷114` color clocks).
    pub audio_div: u16,
    pub audio_ch: [TiaAudioChannel; 2],

    /// Analog paddle charge thresholds in CPU cycles (`~200..~16_000` cycles = `3..210` lines).
    pub paddle_pos: [u16; 4],
    /// Elapsed CPU cycles since `VBLANK` bit 7 (capacitor dump) was cleared.
    pub paddle_charge_cycles: u32,
    /// Raw fire button pins (`true` = released / high, `false` = pressed / low).
    pub inpt4_raw: bool,
    pub inpt5_raw: bool,
    /// Latched fire button values when `VBLANK` bit 6 is set (`false` = pressed).
    pub inpt4_latched: bool,
    pub inpt5_latched: bool,
    /// True per port `[P1, P2]` when an Atari 7800 ProLine/Joystick is attached (not Paddle).
    pub proline_attached: [bool; 2],
    /// True per port `[P1, P2]` when `SWBCNT`/`SWCHB` selects 7800 ProLine 2-button mode.
    pub proline_two_btn: [bool; 2],
    /// Atari 7800 ProLine button states (`true` = pressed -> `INPTx` bit 7 = 1 in 2-button mode).
    pub proline_inpt: [bool; 4],
    /// Optional 2600 B&W TV switch mirror (when `true`, software reads `SWCHB` bit 3 = 0).
    pub bw_mode: bool,

    pub frame_complete: bool,
    pub vsync_seen_lines: u16,

    /// Current frame 7-bit TIA color indices (`160 × 256`, index `color >> 1`).
    pub fb_indices: Box<[u8; TIA_FB_PIXELS]>,
    /// Previous frame packed RGBA8888 buffer for 50/50 CRT phosphor-persistence blending.
    pub prev_rgba: Box<[u32; TIA_FB_PIXELS]>,
}

impl Tia {
    pub fn new(region: AtariRegion) -> Self {
        let mut t = Self {
            region,
            horiz_clock: 0,
            scanline: 0,
            frame_lines: 0,
            presented_height: region.a2600_default_height(),
            vsync: 0,
            vblank: 0,
            wsync_halt: false,
            hmove_blank: false,
            hmove_delay: 0,
            hm_start_delay: 0,
            hm_running: false,
            hm_counter: 15,
            hm_active_mask: 0,
            nusiz0: 0,
            nusiz1: 0,
            colup0: 0,
            colup1: 0,
            colupf: 0,
            colubk: 0,
            ctrlpf: 0,
            refp0: 0,
            refp1: 0,
            pf0: 0,
            pf1: 0,
            pf2: 0,
            pf_bits: 0,
            pf_bits_pending: 0,
            pf_delay: 0,
            pf_latched_bit: false,
            grp0: 0,
            grp1: 0,
            grp0_old: 0,
            grp1_old: 0,
            enam0: 0,
            enam1: 0,
            enabl: 0,
            enabl_old: 0,
            hmp0: 0,
            hmp1: 0,
            hmm0: 0,
            hmm1: 0,
            hmbl: 0,
            vdelp0: 0,
            vdelp1: 0,
            vdelbl: 0,
            resmp0: 0,
            resmp1: 0,
            p0: PlayerCounter::new(),
            p1: PlayerCounter::new(),
            m0: MissileBallCounter::new(),
            m1: MissileBallCounter::new(),
            bl: MissileBallCounter::new(),
            cxm0p: 0,
            cxm1p: 0,
            cxp0fb: 0,
            cxp1fb: 0,
            cxm0fb: 0,
            cxm1fb: 0,
            cxblpf: 0,
            cxppmm: 0,
            audio_div: 0,
            audio_ch: [TiaAudioChannel::new(), TiaAudioChannel::new()],
            paddle_pos: [6000; 4],
            paddle_charge_cycles: 0,
            inpt4_raw: true,
            inpt5_raw: true,
            inpt4_latched: true,
            inpt5_latched: true,
            proline_attached: [false; 2],
            proline_two_btn: [false; 2],
            proline_inpt: [false; 4],
            bw_mode: false,
            frame_complete: false,
            vsync_seen_lines: 0,
            fb_indices: Box::new([0u8; TIA_FB_PIXELS]),
            prev_rgba: Box::new([0xFF00_0000; TIA_FB_PIXELS]),
        };
        t.reset(region);
        t
    }

    pub fn reset(&mut self, region: AtariRegion) {
        self.region = region;
        self.horiz_clock = 0;
        self.scanline = 0;
        self.frame_lines = 0;
        self.presented_height = region.a2600_default_height();
        self.vsync = 0;
        self.vblank = 0;
        self.wsync_halt = false;
        self.hmove_blank = false;
        self.hmove_delay = 0;
        self.hm_start_delay = 0;
        self.hm_running = false;
        self.hm_counter = 15;
        self.hm_active_mask = 0;
        self.nusiz0 = 0;
        self.nusiz1 = 0;
        self.colup0 = 0;
        self.colup1 = 0;
        self.colupf = 0;
        self.colubk = 0;
        self.ctrlpf = 0;
        self.refp0 = 0;
        self.refp1 = 0;
        self.pf0 = 0;
        self.pf1 = 0;
        self.pf2 = 0;
        self.pf_bits = 0;
        self.pf_bits_pending = 0;
        self.pf_delay = 0;
        self.pf_latched_bit = false;
        self.grp0 = 0;
        self.grp1 = 0;
        self.grp0_old = 0;
        self.grp1_old = 0;
        self.enam0 = 0;
        self.enam1 = 0;
        self.enabl = 0;
        self.enabl_old = 0;
        self.hmp0 = 0;
        self.hmp1 = 0;
        self.hmm0 = 0;
        self.hmm1 = 0;
        self.hmbl = 0;
        self.vdelp0 = 0;
        self.vdelp1 = 0;
        self.vdelbl = 0;
        self.resmp0 = 0;
        self.resmp1 = 0;
        self.p0 = PlayerCounter::new();
        self.p1 = PlayerCounter::new();
        self.m0 = MissileBallCounter::new();
        self.m1 = MissileBallCounter::new();
        self.bl = MissileBallCounter::new();
        self.clear_collisions();
        self.audio_div = 0;
        self.audio_ch[0].reset();
        self.audio_ch[1].reset();
        self.paddle_charge_cycles = 0;
        self.inpt4_raw = true;
        self.inpt5_raw = true;
        self.inpt4_latched = true;
        self.inpt5_latched = true;
        self.proline_attached = [false; 2];
        self.proline_two_btn = [false; 2];
        self.proline_inpt = [false; 4];
        self.frame_complete = false;
        self.vsync_seen_lines = 0;
        self.fb_indices.fill(0);
        self.prev_rgba.fill(0xFF00_0000);
    }

    #[inline]
    pub const fn p0_screen_x(&self) -> u8 {
        self.p0.screen_x(self.nusiz0)
    }
    #[inline]
    pub const fn p1_screen_x(&self) -> u8 {
        self.p1.screen_x(self.nusiz1)
    }
    #[inline]
    pub const fn m0_screen_x(&self) -> u8 {
        self.m0.screen_x()
    }
    #[inline]
    pub const fn m1_screen_x(&self) -> u8 {
        self.m1.screen_x()
    }
    #[inline]
    pub const fn bl_screen_x(&self) -> u8 {
        self.bl.screen_x()
    }

    #[inline]
    pub fn clear_collisions(&mut self) {
        self.cxm0p = 0;
        self.cxm1p = 0;
        self.cxp0fb = 0;
        self.cxp1fb = 0;
        self.cxm0fb = 0;
        self.cxm1fb = 0;
        self.cxblpf = 0;
        self.cxppmm = 0;
    }

    #[inline]
    fn current_hblank_end(&self) -> u16 {
        if self.hmove_blank {
            TIA_HBLANK_CLOCKS + 8
        } else {
            TIA_HBLANK_CLOCKS
        }
    }

    #[inline]
    fn compute_pf_bits(&self) -> u32 {
        let p0 = u32::from((self.pf0 >> 4) & 0x0F);
        let p1 = u32::from(self.pf1.reverse_bits()) << 4;
        let p2 = u32::from(self.pf2) << 12;
        p0 | p1 | p2
    }

    /// Stages a Playfield register update through TIA's 2-color-clock write pipeline.
    #[inline]
    fn schedule_pf_update(&mut self) {
        self.pf_bits_pending = self.compute_pf_bits();
        self.pf_delay = 2;
    }

    /// Initial counter value when strobing `RESP0/1/RESM0/1/RESBL`:
    /// - During HBlank (`hc < hblank_end`): resets counter to `0` (`X=3` for 1×, `X=4` for 2×/4×, `X=2` for M/BL).
    /// - During visible (`hc >= hblank_end`): resets counter to `158` (2-clock visible reset lag ->
    ///   `X+5` for 1×, `X+6` for 2×/4×, `X+4` for M/BL; main copy suppressed on strobe line!).
    #[inline]
    fn strobe_reset_counter(&self) -> u8 {
        if self.horiz_clock < self.current_hblank_end() {
            0
        } else {
            158
        }
    }

    /// Writes a TIA register (`addr & 0x3F`).
    pub fn write(&mut self, reg: u8, val: u8) {
        match reg & 0x3F {
            wreg::VSYNC => {
                let was_on = (self.vsync & 0x02) != 0;
                let now_on = (val & 0x02) != 0;
                self.vsync = val;
                // Require at least 2 VSYNC scanlines so 1-cycle spurious VSYNC glitches do not cut frames.
                if was_on && !now_on && self.frame_lines >= 120 && self.vsync_seen_lines >= 2 {
                    self.finish_frame();
                } else if now_on && !was_on {
                    self.vsync_seen_lines = 0;
                }
            }
            wreg::VBLANK => {
                let prev_dump = (self.vblank & 0x80) != 0;
                let now_dump = (val & 0x80) != 0;
                if now_dump || (prev_dump && !now_dump) {
                    self.paddle_charge_cycles = 0;
                }
                if (val & 0x40) == 0 {
                    // Clearing latch resets latched fire states to live raw pins
                    self.inpt4_latched = self.inpt4_raw;
                    self.inpt5_latched = self.inpt5_raw;
                }
                self.vblank = val;
            }
            wreg::WSYNC => {
                // Halt 6507 via RDY low until start of next scanline (`horiz_clock == 0`).
                if self.horiz_clock != 0 {
                    self.wsync_halt = true;
                }
            }
            wreg::RSYNC => {
                self.horiz_clock = TIA_CLOCKS_PER_LINE - 3;
            }
            wreg::NUSIZ0 => self.nusiz0 = val & 0x37,
            wreg::NUSIZ1 => self.nusiz1 = val & 0x37,
            wreg::COLUP0 => self.colup0 = val & 0xFE,
            wreg::COLUP1 => self.colup1 = val & 0xFE,
            wreg::COLUPF => self.colupf = val & 0xFE,
            wreg::COLUBK => self.colubk = val & 0xFE,
            wreg::CTRLPF => self.ctrlpf = val & 0x37,
            wreg::REFP0 => self.refp0 = val & 0x08,
            wreg::REFP1 => self.refp1 = val & 0x08,
            wreg::PF0 => {
                self.pf0 = val & 0xF0;
                self.schedule_pf_update();
            }
            wreg::PF1 => {
                self.pf1 = val;
                self.schedule_pf_update();
            }
            wreg::PF2 => {
                self.pf2 = val;
                self.schedule_pf_update();
            }
            wreg::RESP0 => {
                let c = self.strobe_reset_counter();
                self.p0.reset_to(c);
            }
            wreg::RESP1 => {
                let c = self.strobe_reset_counter();
                self.p1.reset_to(c);
            }
            wreg::RESM0 => {
                let c = self.strobe_reset_counter();
                self.m0.reset_to(c);
            }
            wreg::RESM1 => {
                let c = self.strobe_reset_counter();
                self.m1.reset_to(c);
            }
            wreg::RESBL => {
                let c = self.strobe_reset_counter();
                self.bl.reset_to(c);
            }
            wreg::AUDC0 => self.audio_ch[0].audc = val & 0x0F,
            wreg::AUDC1 => self.audio_ch[1].audc = val & 0x0F,
            wreg::AUDF0 => self.audio_ch[0].audf = val & 0x1F,
            wreg::AUDF1 => self.audio_ch[1].audf = val & 0x1F,
            wreg::AUDV0 => self.audio_ch[0].audv = val & 0x0F,
            wreg::AUDV1 => self.audio_ch[1].audv = val & 0x0F,
            wreg::GRP0 => {
                self.grp0 = val;
                // Hardware vertical delay pipeline: writing GRP0 latches current GRP1 into GRP1_OLD!
                self.grp1_old = self.grp1;
            }
            wreg::GRP1 => {
                self.grp1 = val;
                // Writing GRP1 latches current GRP0 -> GRP0_OLD and ENABL -> ENABL_OLD!
                self.grp0_old = self.grp0;
                self.enabl_old = self.enabl;
            }
            wreg::ENAM0 => self.enam0 = val & 0x02,
            wreg::ENAM1 => self.enam1 = val & 0x02,
            wreg::ENABL => self.enabl = val & 0x02,
            wreg::HMP0 => self.hmp0 = val & 0xF0,
            wreg::HMP1 => self.hmp1 = val & 0xF0,
            wreg::HMM0 => self.hmm0 = val & 0xF0,
            wreg::HMM1 => self.hmm1 = val & 0xF0,
            wreg::HMBL => self.hmbl = val & 0xF0,
            wreg::VDELP0 => self.vdelp0 = val & 0x01,
            wreg::VDELP1 => self.vdelp1 = val & 0x01,
            wreg::VDELBL => self.vdelbl = val & 0x01,
            wreg::RESMP0 => self.resmp0 = val & 0x02,
            wreg::RESMP1 => self.resmp1 = val & 0x02,
            wreg::HMOVE => {
                // Real TIA 3-clock HMOVE strobe delay -> latches hmove_blank, then 3 clocks later
                // starts the 15-step ÷4 HMEC clock state machine.
                self.hmove_delay = 3;
            }
            wreg::HMCLR => {
                self.hmp0 = 0;
                self.hmp1 = 0;
                self.hmm0 = 0;
                self.hmm1 = 0;
                self.hmbl = 0;
            }
            wreg::CXCLR => self.clear_collisions(),
            _ => {}
        }
    }

    /// Reads a TIA collision or input status register (`addr & 0x0F`), preserving floating lower
    /// bus bits (`last_bus & 0x3F`).
    pub fn read(&self, reg: u8, last_bus: u8) -> u8 {
        let low = last_bus & 0x3F;
        match reg & 0x0F {
            rreg::CXM0P => (self.cxm0p & 0xC0) | low,
            rreg::CXM1P => (self.cxm1p & 0xC0) | low,
            rreg::CXP0FB => (self.cxp0fb & 0xC0) | low,
            rreg::CXP1FB => (self.cxp1fb & 0xC0) | low,
            rreg::CXM0FB => (self.cxm0fb & 0xC0) | low,
            rreg::CXM1FB => (self.cxm1fb & 0xC0) | low,
            rreg::CXBLPF => (self.cxblpf & 0x80) | low,
            rreg::CXPPMM => (self.cxppmm & 0xC0) | low,
            rreg::INPT0..=rreg::INPT3 => {
                let idx = usize::from((reg & 0x0F) - rreg::INPT0);
                let port = idx >> 1;
                let high = if self.proline_attached[port] {
                    // On Atari 7800 with ProLine/Joystick attached:
                    // 2-button mode drives INPT0..3 HIGH when button pressed; 1-button mode keeps LOW.
                    self.proline_two_btn[port] && self.proline_inpt[idx]
                } else if (self.vblank & 0x80) != 0 {
                    // Capacitors grounded/dumped while VBLANK bit 7 = 1.
                    false
                } else {
                    self.paddle_charge_cycles >= u32::from(self.paddle_pos[idx])
                };
                (u8::from(high) << 7) | low
            }
            rreg::INPT4 => {
                let bit = if (self.vblank & 0x40) != 0 {
                    self.inpt4_latched
                } else {
                    self.inpt4_raw
                };
                (u8::from(bit) << 7) | low
            }
            rreg::INPT5 => {
                let bit = if (self.vblank & 0x40) != 0 {
                    self.inpt5_latched
                } else {
                    self.inpt5_raw
                };
                (u8::from(bit) << 7) | low
            }
            _ => low,
        }
    }

    /// Side-effect-free debugger register read across `$00..=$3F`:
    /// - `$00..=$2C`: write register shadows (`VSYNC`, `COLUBK`, `PF0..PF2`, `AUDC/F/V`, `GRP`, `HM`, etc.)
    /// - `$30..=$3F`: live collision & input read registers (`CXM0P..INPT5`).
    pub fn peek_debug_reg(&self, reg: u8) -> u8 {
        match reg & 0x3F {
            wreg::VSYNC => self.vsync,
            wreg::VBLANK => self.vblank,
            wreg::NUSIZ0 => self.nusiz0,
            wreg::NUSIZ1 => self.nusiz1,
            wreg::COLUP0 => self.colup0,
            wreg::COLUP1 => self.colup1,
            wreg::COLUPF => self.colupf,
            wreg::COLUBK => self.colubk,
            wreg::CTRLPF => self.ctrlpf,
            wreg::REFP0 => self.refp0,
            wreg::REFP1 => self.refp1,
            wreg::PF0 => self.pf0,
            wreg::PF1 => self.pf1,
            wreg::PF2 => self.pf2,
            wreg::AUDC0 => self.audio_ch[0].audc,
            wreg::AUDC1 => self.audio_ch[1].audc,
            wreg::AUDF0 => self.audio_ch[0].audf,
            wreg::AUDF1 => self.audio_ch[1].audf,
            wreg::AUDV0 => self.audio_ch[0].audv,
            wreg::AUDV1 => self.audio_ch[1].audv,
            wreg::GRP0 => self.grp0,
            wreg::GRP1 => self.grp1,
            wreg::ENAM0 => self.enam0,
            wreg::ENAM1 => self.enam1,
            wreg::ENABL => self.enabl,
            wreg::HMP0 => self.hmp0,
            wreg::HMP1 => self.hmp1,
            wreg::HMM0 => self.hmm0,
            wreg::HMM1 => self.hmm1,
            wreg::HMBL => self.hmbl,
            wreg::VDELP0 => self.vdelp0,
            wreg::VDELP1 => self.vdelp1,
            wreg::VDELBL => self.vdelbl,
            wreg::RESMP0 => self.resmp0,
            wreg::RESMP1 => self.resmp1,
            0x30..=0x3F => self.read(reg & 0x0F, 0),
            _ => 0x00,
        }
    }

    /// Updates raw joystick fire inputs (`pressed = true` pulls pin low).
    #[inline]
    pub fn set_fire_buttons(&mut self, p1_pressed: bool, p2_pressed: bool) {
        self.inpt4_raw = !p1_pressed;
        self.inpt5_raw = !p2_pressed;
        if (self.vblank & 0x40) != 0 {
            if p1_pressed {
                self.inpt4_latched = false;
            }
            if p2_pressed {
                self.inpt5_latched = false;
            }
        } else {
            self.inpt4_latched = self.inpt4_raw;
            self.inpt5_latched = self.inpt5_raw;
        }
    }

    /// Instantaneous normalized unipolar output of both TIA audio channels in `[0.0, 1.0]`.
    #[inline]
    pub fn audio_sample_f32(&self) -> f32 {
        let sum = self.audio_ch[0].sample_level() + self.audio_ch[1].sample_level();
        // Max 30 across 2 channels (0..15 each); AtariAudio DC blocker centers cleanly
        (sum as f32) * (1.0 / 30.0)
    }

    /// Advances TIA audio polynomial counters and analog RC paddle capacitor charging by
    /// `color_clocks` (used in Atari 7800 mode where MARIA renders video while TIA continues
    /// generating 2-channel audio & sampling paddle pots).
    #[inline]
    pub fn step_audio_only(&mut self, color_clocks: u16) {
        if (self.vblank & 0x80) == 0 {
            let cyc = u32::from(color_clocks / 3).max(1);
            self.paddle_charge_cycles = self.paddle_charge_cycles.saturating_add(cyc);
        }
        self.audio_div += color_clocks;
        while self.audio_div >= 114 {
            self.audio_div -= 114;
            self.audio_ch[0].tick();
            self.audio_ch[1].tick();
        }
    }

    #[inline]
    fn finish_frame(&mut self) {
        let default_h = self.region.a2600_default_height();
        let top_crop: u16 = match self.region {
            AtariRegion::Ntsc => 22,
            AtariRegion::Pal => 30,
        };
        let min_h = match self.region {
            AtariRegion::Ntsc => A2600_NTSC_ACTIVE_HEIGHT,
            AtariRegion::Pal => A2600_NTSC_HEIGHT,
        };
        let raw_vis = self.scanline.saturating_sub(top_crop);
        let new_h = raw_vis.clamp(min_h, default_h);
        let prev_h = self.presented_height.min(A2600_PAL_HEIGHT);
        if new_h < prev_h {
            let start = usize::from(new_h) * usize::from(A2600_WIDTH);
            let end = usize::from(prev_h) * usize::from(A2600_WIDTH);
            if start < end && end <= self.fb_indices.len() {
                self.fb_indices[start..end].fill(0);
                self.prev_rgba[start..end].fill(0xFF00_0000);
            }
        }
        self.presented_height = new_h;
        self.scanline = 0;
        self.frame_lines = 0;
        self.vsync_seen_lines = 0;
        self.frame_complete = true;
    }

    /// Evaluates the 4-clock `HMEC` comparator and (when `in_hblank == true`) emits extra clocks
    /// to every object whose `hm_active_mask` latch remains set.
    #[inline(always)]
    fn tick_hmec(&mut self, in_hblank: bool, grp0: u8, grp1: u8, ref0: bool, ref1: bool, bl_en: bool) {
        let cnt = self.hm_counter;
        let mut mask = self.hm_active_mask;
        if mask != 0 {
            if (mask & 0x01) != 0 {
                if cnt == ((self.hmp0 >> 4) ^ 0x08) {
                    mask &= !0x01;
                } else if in_hblank {
                    let (_, r0) = self.p0.clock(self.nusiz0, grp0, ref0);
                    if r0 && (self.resmp0 & 0x02) != 0 {
                        self.m0.reset_to(0);
                    }
                }
            }
            if (mask & 0x02) != 0 {
                if cnt == ((self.hmp1 >> 4) ^ 0x08) {
                    mask &= !0x02;
                } else if in_hblank {
                    let (_, r1) = self.p1.clock(self.nusiz1, grp1, ref1);
                    if r1 && (self.resmp1 & 0x02) != 0 {
                        self.m1.reset_to(0);
                    }
                }
            }
            if (mask & 0x04) != 0 {
                if cnt == ((self.hmm0 >> 4) ^ 0x08) {
                    mask &= !0x04;
                } else if in_hblank {
                    let m0_en = (self.enam0 & 0x02) != 0 && (self.resmp0 & 0x02) == 0;
                    let _ = self.m0.clock(self.nusiz0, true, m0_en);
                }
            }
            if (mask & 0x08) != 0 {
                if cnt == ((self.hmm1 >> 4) ^ 0x08) {
                    mask &= !0x08;
                } else if in_hblank {
                    let m1_en = (self.enam1 & 0x02) != 0 && (self.resmp1 & 0x02) == 0;
                    let _ = self.m1.clock(self.nusiz1, true, m1_en);
                }
            }
            if (mask & 0x10) != 0 {
                if cnt == ((self.hmbl >> 4) ^ 0x08) {
                    mask &= !0x10;
                } else if in_hblank {
                    let _ = self.bl.clock(self.ctrlpf, false, bl_en);
                }
            }
            self.hm_active_mask = mask;
        }
        if self.hm_running {
            if self.hm_counter < 15 {
                self.hm_counter += 1;
            } else {
                self.hm_running = false;
            }
        }
    }

    /// Advances the Atari 2600 TIA by exactly `1` 6507 CPU cycle (`3` color clocks).
    #[inline]
    pub fn step_cpu_cycle(&mut self) {
        // ATR-01: Release WSYNC RDY halt at the start of cycle 0 (`horiz_clock == 0`) so
        // `STA WSYNC` on cycle 74 stalls cycle 75 and resumes cleanly on cycle 0 (`STA WSYNC; STA HMOVE` -> hc == 9).
        if self.horiz_clock == 0 {
            self.wsync_halt = false;
        }

        // Charge analog paddle RC capacitor counters when VBLANK bit 7 is clear
        if (self.vblank & 0x80) == 0 {
            self.paddle_charge_cycles = self.paddle_charge_cycles.saturating_add(1);
        }

        // Advance audio divider (3 color clocks)
        self.audio_div += 3;
        if self.audio_div >= 114 {
            self.audio_div -= 114;
            self.audio_ch[0].tick();
            self.audio_ch[1].tick();
        }

        let hc0 = self.horiz_clock;
        let no_hm_delays = !self.hm_running
            && self.hm_active_mask == 0
            && self.hmove_delay == 0
            && self.hm_start_delay == 0;

        // Bit-exact HBlank 3-clock fast path (~29% of every scanline): clocks hc0..hc0+3 all lie
        // strictly inside HBlank (< 68) with no HMEC activity and no scanline wrap.
        if no_hm_delays && hc0 <= TIA_HBLANK_CLOCKS - 3 {
            if self.pf_delay != 0 {
                if self.pf_delay <= 3 {
                    self.pf_delay = 0;
                    self.pf_bits = self.pf_bits_pending;
                } else {
                    self.pf_delay -= 3;
                }
            }
            self.horiz_clock = hc0 + 3;
            return;
        }

        let top_crop: u16 = match self.region {
            AtariRegion::Ntsc => 22,
            AtariRegion::Pal => 30,
        };
        let max_vis_h = self.region.a2600_default_height();
        let mut row_opt = if self.scanline >= top_crop && (self.scanline - top_crop) < max_vis_h {
            Some((self.scanline - top_crop) as usize * (A2600_WIDTH as usize))
        } else {
            None
        };

        let vblank_on = (self.vblank & 0x02) != 0 || (self.vsync & 0x02) != 0;
        let pf_reflect = (self.ctrlpf & 0x01) != 0;
        let score_mode = (self.ctrlpf & 0x02) != 0;
        let pf_priority = (self.ctrlpf & 0x04) != 0;

        // Bit-exact Active-Region 3-clock fast path (all 3 clocks strictly inside active video,
        // no HMEC/PF delays, no line wrap): when all 5 object counters are idle & away from
        // triggers, advance all 5 counters by 3 clocks without per-clock sprite/collision branches!
        let hblank_end0 = if self.hmove_blank {
            TIA_HBLANK_CLOCKS + 8
        } else {
            TIA_HBLANK_CLOCKS
        };
        if no_hm_delays
            && self.pf_delay == 0
            && hc0 >= hblank_end0
            && hc0 <= TIA_CLOCKS_PER_LINE - 4
            && self.p0.can_skip_3()
            && self.p1.can_skip_3()
            && self.m0.can_skip_3_missile()
            && self.m1.can_skip_3_missile()
            && self.bl.can_skip_3_ball()
        {
            self.p0.skip_3();
            self.p1.skip_3();
            self.m0.skip_3();
            self.m1.skip_3();
            self.bl.skip_3();
            self.horiz_clock = hc0 + 3;

            let x0 = (hc0 - TIA_HBLANK_CLOCKS) as usize;
            if let Some(row_base) = row_opt {
                if vblank_on {
                    // Still keep pf_latched_bit exact in case VBLANK clears mid-quad on next cycle
                    let aligned = (hc0 + 3) & !3;
                    if aligned < hc0 + 3 {
                        let pf_px = ((aligned - TIA_HBLANK_CLOCKS) as u8) >> 2;
                        let pf_bit = if pf_px < 20 {
                            pf_px
                        } else if pf_reflect {
                            39 - pf_px
                        } else {
                            pf_px - 20
                        };
                        self.pf_latched_bit = ((self.pf_bits >> pf_bit) & 1) != 0;
                    }
                    let dst = &mut self.fb_indices[row_base + x0..row_base + x0 + 3];
                    dst[0] = 0;
                    dst[1] = 0;
                    dst[2] = 0;
                } else {
                    let bk = self.colubk >> 1;
                    let dst = &mut self.fb_indices[row_base + x0..row_base + x0 + 3];
                    for (i, out_px) in dst.iter_mut().enumerate() {
                        let hc = hc0 + i as u16;
                        let x = (x0 + i) as u8;
                        if (hc & 0x03) == 0 {
                            let pf_px = x >> 2;
                            let pf_bit = if pf_px < 20 {
                                pf_px
                            } else if pf_reflect {
                                39 - pf_px
                            } else {
                                pf_px - 20
                            };
                            self.pf_latched_bit = ((self.pf_bits >> pf_bit) & 1) != 0;
                        }
                        *out_px = if self.pf_latched_bit {
                            let pf_color = if score_mode && !pf_priority {
                                if x < 80 {
                                    self.colup0
                                } else {
                                    self.colup1
                                }
                            } else {
                                self.colupf
                            };
                            pf_color >> 1
                        } else {
                            bk
                        };
                    }
                }
            } else {
                let aligned = (hc0 + 3) & !3;
                if aligned < hc0 + 3 {
                    let pf_px = ((aligned - TIA_HBLANK_CLOCKS) as u8) >> 2;
                    let pf_bit = if pf_px < 20 {
                        pf_px
                    } else if pf_reflect {
                        39 - pf_px
                    } else {
                        pf_px - 20
                    };
                    self.pf_latched_bit = ((self.pf_bits >> pf_bit) & 1) != 0;
                }
            }
            return;
        }

        let grp0 = if (self.vdelp0 & 1) != 0 {
            self.grp0_old
        } else {
            self.grp0
        };
        let grp1 = if (self.vdelp1 & 1) != 0 {
            self.grp1_old
        } else {
            self.grp1
        };
        let ref0 = (self.refp0 & 0x08) != 0;
        let ref1 = (self.refp1 & 0x08) != 0;
        let m0_en = (self.enam0 & 0x02) != 0 && (self.resmp0 & 0x02) == 0;
        let m1_en = (self.enam1 & 0x02) != 0 && (self.resmp1 & 0x02) == 0;
        let bl_en = if (self.vdelbl & 1) != 0 {
            (self.enabl_old & 0x02) != 0
        } else {
            (self.enabl & 0x02) != 0
        };

        // Render 3 exact color clocks
        for _ in 0..3 {
            let hc = self.horiz_clock;
            let hblank_end = if self.hmove_blank {
                TIA_HBLANK_CLOCKS + 8
            } else {
                TIA_HBLANK_CLOCKS
            };

            if hc < hblank_end {
                if (hc & 0x03) == 0 && (self.hm_running || self.hm_active_mask != 0) {
                    self.tick_hmec(true, grp0, grp1, ref0, ref1, bl_en);
                }
                if hc >= TIA_HBLANK_CLOCKS {
                    // Extended 8-clock HMOVE left-edge comb (black, collisions inhibited)
                    if let Some(row_base) = row_opt {
                        let x = usize::from(hc - TIA_HBLANK_CLOCKS);
                        self.fb_indices[row_base + x] = 0;
                    }
                }
            } else {
                let x = (hc - TIA_HBLANK_CLOCKS) as u8;
                if (hc & 0x03) == 0 {
                    if self.hm_running || self.hm_active_mask != 0 {
                        self.tick_hmec(false, grp0, grp1, ref0, ref1, bl_en);
                    }
                    // Latch playfield bit on each 4-clock playfield boundary (after 2-clock PF delay)
                    let pf_px = x >> 2;
                    let pf_bit = if pf_px < 20 {
                        pf_px
                    } else if pf_reflect {
                        39 - pf_px
                    } else {
                        pf_px - 20
                    };
                    self.pf_latched_bit = ((self.pf_bits >> pf_bit) & 1) != 0;
                }
                let pf = self.pf_latched_bit;

                // Clock all 5 hardware position/scan counters; RESMP locks M0/M1 on player beam pass!
                let (p0, r0) = self.p0.clock(self.nusiz0, grp0, ref0);
                if r0 && (self.resmp0 & 0x02) != 0 {
                    self.m0.reset_to(0);
                }
                let (p1, r1) = self.p1.clock(self.nusiz1, grp1, ref1);
                if r1 && (self.resmp1 & 0x02) != 0 {
                    self.m1.reset_to(0);
                }
                let m0 = self.m0.clock(self.nusiz0, true, m0_en);
                let m1 = self.m1.clock(self.nusiz1, true, m1_en);
                let bl = self.bl.clock(self.ctrlpf, false, bl_en);

                // Update all 15 hardware collision latches whenever outside HBlank (INCLUDING VBLANK!)
                if p0 | p1 | m0 | m1 | bl {
                    if m0 {
                        if p1 {
                            self.cxm0p |= 0x80;
                        }
                        if p0 {
                            self.cxm0p |= 0x40;
                        }
                        if pf {
                            self.cxm0fb |= 0x80;
                        }
                        if bl {
                            self.cxm0fb |= 0x40;
                        }
                        if m1 {
                            self.cxppmm |= 0x40;
                        }
                    }
                    if m1 {
                        if p0 {
                            self.cxm1p |= 0x80;
                        }
                        if p1 {
                            self.cxm1p |= 0x40;
                        }
                        if pf {
                            self.cxm1fb |= 0x80;
                        }
                        if bl {
                            self.cxm1fb |= 0x40;
                        }
                    }
                    if p0 {
                        if pf {
                            self.cxp0fb |= 0x80;
                        }
                        if bl {
                            self.cxp0fb |= 0x40;
                        }
                        if p1 {
                            self.cxppmm |= 0x80;
                        }
                    }
                    if p1 {
                        if pf {
                            self.cxp1fb |= 0x80;
                        }
                        if bl {
                            self.cxp1fb |= 0x40;
                        }
                    }
                    if bl && pf {
                        self.cxblpf |= 0x80;
                    }
                }

                if let Some(row_base) = row_opt {
                    let color_byte = if vblank_on {
                        0u8
                    } else {
                        let pf_color = if score_mode && !pf_priority {
                            if x < 80 {
                                self.colup0
                            } else {
                                self.colup1
                            }
                        } else {
                            self.colupf
                        };

                        if pf_priority {
                            if pf {
                                pf_color
                            } else if bl {
                                self.colupf
                            } else if p0 || m0 {
                                self.colup0
                            } else if p1 || m1 {
                                self.colup1
                            } else {
                                self.colubk
                            }
                        } else if p0 || m0 {
                            self.colup0
                        } else if p1 || m1 {
                            self.colup1
                        } else if pf {
                            pf_color
                        } else if bl {
                            self.colupf
                        } else {
                            self.colubk
                        }
                    };
                    self.fb_indices[row_base + usize::from(x)] = color_byte >> 1;
                }
            }

            // Advance 2-clock Playfield write pipeline
            if self.pf_delay != 0 {
                self.pf_delay -= 1;
                if self.pf_delay == 0 {
                    self.pf_bits = self.pf_bits_pending;
                }
            }

            // Advance horizontal clock & handle SHB (Set HBlank) at wrap 228 -> 0
            self.horiz_clock += 1;
            if self.horiz_clock >= TIA_CLOCKS_PER_LINE {
                self.horiz_clock = 0;
                self.hmove_blank = false;
                self.scanline = self.scanline.saturating_add(1);
                self.frame_lines = self.frame_lines.saturating_add(1);
                if (self.vsync & 0x02) != 0 {
                    self.vsync_seen_lines = self.vsync_seen_lines.saturating_add(1);
                }

                // Safety cap if ROM never strobes VSYNC so frames stay deterministic at 60/50 Hz
                let safety_lines = self.region.lines_per_frame() + 30;
                if self.frame_lines >= safety_lines {
                    self.finish_frame();
                }

                row_opt = if self.scanline >= top_crop && (self.scanline - top_crop) < max_vis_h {
                    Some((self.scanline - top_crop) as usize * (A2600_WIDTH as usize))
                } else {
                    None
                };
            }

            // Advance HMOVE 3-clock latch delay & 3-clock HMEC start delay AFTER SHB wrap so
            // cycles 73/74 naturally suppress the comb while cycle 75 latches comb on the new line.
            if self.hm_start_delay != 0 {
                self.hm_start_delay -= 1;
                if self.hm_start_delay == 0 {
                    self.hm_running = true;
                    self.hm_counter = 0;
                    self.hm_active_mask = 0x1F;
                }
            }
            if self.hmove_delay != 0 {
                self.hmove_delay -= 1;
                if self.hmove_delay == 0 {
                    self.hmove_blank = true;
                    self.hm_start_delay = 3;
                }
            }
        }
    }

    /// Converts the indexed 2600 framebuffer into packed RGBA8888 output with optional 50/50
    /// CRT phosphor-persistence frame blending.
    pub fn render_rgba_to(
        &mut self,
        palettes: &AtariPalettes,
        phosphor_blend: bool,
        dst: &mut [u8],
        stride_bytes: usize,
    ) -> (u16, u16) {
        let w = A2600_WIDTH as usize;
        let h = usize::from(self.presented_height.min(A2600_PAL_HEIGHT));
        let pal = palettes.tia(self.region);

        for y in 0..h {
            let src_row = y * w;
            let dst_row = y * stride_bytes;
            if dst_row + w * 4 > dst.len() {
                break;
            }
            let src_line = &self.fb_indices[src_row..src_row + w];
            let prev_line = &mut self.prev_rgba[src_row..src_row + w];
            let dst_line = &mut dst[dst_row..dst_row + w * 4];
            if phosphor_blend {
                for ((&idx, prev), out) in src_line
                    .iter()
                    .zip(prev_line.iter_mut())
                    .zip(dst_line.chunks_exact_mut(4))
                {
                    let rgba = blend_phosphor_50(pal[usize::from(idx & 0x7F)], *prev);
                    *prev = rgba;
                    out.copy_from_slice(&rgba.to_le_bytes());
                }
            } else {
                for ((&idx, prev), out) in src_line
                    .iter()
                    .zip(prev_line.iter_mut())
                    .zip(dst_line.chunks_exact_mut(4))
                {
                    let rgba = pal[usize::from(idx & 0x7F)];
                    *prev = rgba;
                    out.copy_from_slice(&rgba.to_le_bytes());
                }
            }
        }

        (A2600_WIDTH, h as u16)
    }

    pub fn save_state(&self) -> TiaState {
        TiaState {
            region: self.region,
            horiz_clock: self.horiz_clock,
            scanline: self.scanline,
            frame_lines: self.frame_lines,
            presented_height: self.presented_height,
            vsync: self.vsync,
            vblank: self.vblank,
            wsync_halt: self.wsync_halt,
            hmove_blank: self.hmove_blank,
            hmove_delay: self.hmove_delay,
            hm_start_delay: self.hm_start_delay,
            hm_running: self.hm_running,
            hm_counter: self.hm_counter,
            hm_active_mask: self.hm_active_mask,
            nusiz0: self.nusiz0,
            nusiz1: self.nusiz1,
            colup0: self.colup0,
            colup1: self.colup1,
            colupf: self.colupf,
            colubk: self.colubk,
            ctrlpf: self.ctrlpf,
            refp0: self.refp0,
            refp1: self.refp1,
            pf0: self.pf0,
            pf1: self.pf1,
            pf2: self.pf2,
            pf_bits: self.pf_bits,
            pf_bits_pending: self.pf_bits_pending,
            pf_delay: self.pf_delay,
            pf_latched_bit: self.pf_latched_bit,
            grp0: self.grp0,
            grp1: self.grp1,
            grp0_old: self.grp0_old,
            grp1_old: self.grp1_old,
            enam0: self.enam0,
            enam1: self.enam1,
            enabl: self.enabl,
            enabl_old: self.enabl_old,
            hmp0: self.hmp0,
            hmp1: self.hmp1,
            hmm0: self.hmm0,
            hmm1: self.hmm1,
            hmbl: self.hmbl,
            vdelp0: self.vdelp0,
            vdelp1: self.vdelp1,
            vdelbl: self.vdelbl,
            resmp0: self.resmp0,
            resmp1: self.resmp1,
            p0: self.p0,
            p1: self.p1,
            m0: self.m0,
            m1: self.m1,
            bl: self.bl,
            cxm0p: self.cxm0p,
            cxm1p: self.cxm1p,
            cxp0fb: self.cxp0fb,
            cxp1fb: self.cxp1fb,
            cxm0fb: self.cxm0fb,
            cxm1fb: self.cxm1fb,
            cxblpf: self.cxblpf,
            cxppmm: self.cxppmm,
            audio_div: self.audio_div,
            audio_ch: self.audio_ch.clone(),
            paddle_pos: self.paddle_pos,
            paddle_charge_cycles: self.paddle_charge_cycles,
            inpt4_raw: self.inpt4_raw,
            inpt5_raw: self.inpt5_raw,
            inpt4_latched: self.inpt4_latched,
            inpt5_latched: self.inpt5_latched,
            proline_attached: self.proline_attached,
            proline_two_btn: self.proline_two_btn,
            proline_inpt: self.proline_inpt,
            bw_mode: self.bw_mode,
            frame_complete: self.frame_complete,
            vsync_seen_lines: self.vsync_seen_lines,
        }
    }

    pub fn load_state(&mut self, s: &TiaState) {
        self.region = s.region;
        self.horiz_clock = s.horiz_clock % TIA_CLOCKS_PER_LINE;
        self.scanline = s.scanline;
        self.frame_lines = s.frame_lines;
        self.presented_height = s.presented_height.clamp(192, A2600_PAL_HEIGHT);
        self.vsync = s.vsync;
        self.vblank = s.vblank;
        self.wsync_halt = s.wsync_halt;
        self.hmove_blank = s.hmove_blank;
        self.hmove_delay = s.hmove_delay;
        self.hm_start_delay = s.hm_start_delay;
        self.hm_running = s.hm_running;
        self.hm_counter = s.hm_counter & 0x0F;
        self.hm_active_mask = s.hm_active_mask & 0x1F;
        self.nusiz0 = s.nusiz0;
        self.nusiz1 = s.nusiz1;
        self.colup0 = s.colup0;
        self.colup1 = s.colup1;
        self.colupf = s.colupf;
        self.colubk = s.colubk;
        self.ctrlpf = s.ctrlpf;
        self.refp0 = s.refp0;
        self.refp1 = s.refp1;
        self.pf0 = s.pf0;
        self.pf1 = s.pf1;
        self.pf2 = s.pf2;
        self.pf_bits = s.pf_bits;
        self.pf_bits_pending = s.pf_bits_pending;
        self.pf_delay = s.pf_delay;
        self.pf_latched_bit = s.pf_latched_bit;
        self.grp0 = s.grp0;
        self.grp1 = s.grp1;
        self.grp0_old = s.grp0_old;
        self.grp1_old = s.grp1_old;
        self.enam0 = s.enam0;
        self.enam1 = s.enam1;
        self.enabl = s.enabl;
        self.enabl_old = s.enabl_old;
        self.hmp0 = s.hmp0;
        self.hmp1 = s.hmp1;
        self.hmm0 = s.hmm0;
        self.hmm1 = s.hmm1;
        self.hmbl = s.hmbl;
        self.vdelp0 = s.vdelp0;
        self.vdelp1 = s.vdelp1;
        self.vdelbl = s.vdelbl;
        self.resmp0 = s.resmp0;
        self.resmp1 = s.resmp1;
        self.p0 = s.p0;
        self.p0.counter %= 160;
        self.p1 = s.p1;
        self.p1.counter %= 160;
        self.m0 = s.m0;
        self.m0.counter %= 160;
        self.m1 = s.m1;
        self.m1.counter %= 160;
        self.bl = s.bl;
        self.bl.counter %= 160;
        self.cxm0p = s.cxm0p;
        self.cxm1p = s.cxm1p;
        self.cxp0fb = s.cxp0fb;
        self.cxp1fb = s.cxp1fb;
        self.cxm0fb = s.cxm0fb;
        self.cxm1fb = s.cxm1fb;
        self.cxblpf = s.cxblpf;
        self.cxppmm = s.cxppmm;
        self.audio_div = s.audio_div % 114;
        self.audio_ch = s.audio_ch.clone();
        self.paddle_pos = s.paddle_pos;
        self.paddle_charge_cycles = s.paddle_charge_cycles;
        self.inpt4_raw = s.inpt4_raw;
        self.inpt5_raw = s.inpt5_raw;
        self.inpt4_latched = s.inpt4_latched;
        self.inpt5_latched = s.inpt5_latched;
        self.proline_attached = s.proline_attached;
        self.proline_two_btn = s.proline_two_btn;
        self.proline_inpt = s.proline_inpt;
        self.bw_mode = s.bw_mode;
        self.frame_complete = s.frame_complete;
        self.vsync_seen_lines = s.vsync_seen_lines;
    }
}
