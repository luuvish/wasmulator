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
                // Div-15 -> 4-bit poly (gated on poly5 == 0x1F/0x0F pattern)
                if p5 && (self.poly5 & 0x03) == 0x01 {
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
                // Div 31 (poly5 period pulse)
                self.out_bit = (self.poly5 & 0x10) != 0;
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
                // Div 93 (poly5 ÷ 3)
                if (self.poly5 & 0x1F) == 0x1F {
                    self.div6 = (self.div6 + 1) % 3;
                    self.out_bit = self.div6 == 0;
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

    #[inline]
    pub fn sample_level(&self) -> i32 {
        let v = i32::from(self.audv & 0x0F);
        if v == 0 {
            0
        } else if self.out_bit {
            v
        } else {
            -v
        }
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
    pub hmove_pending_next_line: bool,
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
    pub p0_pos: u8,
    pub p1_pos: u8,
    pub m0_pos: u8,
    pub m1_pos: u8,
    pub bl_pos: u8,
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
    pub proline_two_btn: bool,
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
    /// True after `STA WSYNC`, holding 6507 `RDY` low until `horiz_clock` wraps to `0`.
    pub wsync_halt: bool,
    /// True during current scanline when normal `HMOVE` extends HBlank by 8 clocks (`68..76`).
    pub hmove_blank: bool,
    pub hmove_pending_next_line: bool,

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
    /// Cached 20-bit playfield pattern (`bit 0` = leftmost PF pixel `x=0..3`).
    pf_bits: u32,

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

    /// Horizontal positions in visible screen coordinates (`0..160`).
    pub p0_pos: u8,
    pub p1_pos: u8,
    pub m0_pos: u8,
    pub m1_pos: u8,
    pub bl_pos: u8,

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
    /// True when Atari 7800 ProLine 2-button mode maps buttons onto `INPT0..3`.
    pub proline_two_btn: bool,
    /// Atari 7800 ProLine button states (`true` = pressed -> `INPTx` bit 7 = 1 on 7800!).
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
            hmove_pending_next_line: false,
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
            p0_pos: 0,
            p1_pos: 0,
            m0_pos: 0,
            m1_pos: 0,
            bl_pos: 0,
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
            proline_two_btn: false,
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
        self.hmove_pending_next_line = false;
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
        self.p0_pos = 0;
        self.p1_pos = 0;
        self.m0_pos = 0;
        self.m1_pos = 0;
        self.bl_pos = 0;
        self.clear_collisions();
        self.audio_div = 0;
        self.audio_ch[0].reset();
        self.audio_ch[1].reset();
        self.paddle_charge_cycles = 0;
        self.inpt4_raw = true;
        self.inpt5_raw = true;
        self.inpt4_latched = true;
        self.inpt5_latched = true;
        self.proline_two_btn = false;
        self.proline_inpt = [false; 4];
        self.frame_complete = false;
        self.vsync_seen_lines = 0;
        self.fb_indices.fill(0);
        self.prev_rgba.fill(0xFF00_0000);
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
    fn rebuild_pf_bits(&mut self) {
        let p0 = u32::from((self.pf0 >> 4) & 0x0F);
        let p1 = u32::from(self.pf1.reverse_bits()) << 4;
        let p2 = u32::from(self.pf2) << 12;
        self.pf_bits = p0 | p1 | p2;
    }

    #[inline]
    fn missile_lock_pos(player_pos: u8, nusiz: u8) -> u8 {
        let offset = match nusiz & 0x07 {
            5 => 6,  // double-width player center
            7 => 10, // quad-width player center
            _ => 3,  // standard-width player center
        };
        (player_pos + offset) % 160
    }

    #[inline]
    fn strobe_position(&self, is_player: bool) -> u8 {
        let latency = if is_player { 5u16 } else { 4u16 };
        if self.horiz_clock < TIA_HBLANK_CLOCKS {
            if is_player {
                3
            } else {
                2
            }
        } else {
            ((self.horiz_clock - TIA_HBLANK_CLOCKS + latency) % 160) as u8
        }
    }

    #[inline]
    fn apply_hmove_shift(pos: u8, hm_reg: u8, early: bool) -> u8 {
        let hm = i16::from((hm_reg as i8) >> 4); // -8..=+7 (positive = left, negative = right)
        let delta = if early {
            // Early HMOVE (cycle 73/74): extra +8 left bias, no right motion, no left-edge comb!
            hm + 8
        } else {
            hm
        };
        (i16::from(pos) - delta).rem_euclid(160) as u8
    }

    /// Writes a TIA register (`addr & 0x3F`).
    pub fn write(&mut self, reg: u8, val: u8) {
        match reg & 0x3F {
            wreg::VSYNC => {
                let was_on = (self.vsync & 0x02) != 0;
                let now_on = (val & 0x02) != 0;
                self.vsync = val;
                if was_on && !now_on && self.frame_lines >= 120 {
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
                self.rebuild_pf_bits();
            }
            wreg::PF1 => {
                self.pf1 = val;
                self.rebuild_pf_bits();
            }
            wreg::PF2 => {
                self.pf2 = val;
                self.rebuild_pf_bits();
            }
            wreg::RESP0 => {
                self.p0_pos = self.strobe_position(true);
                if (self.resmp0 & 0x02) != 0 {
                    self.m0_pos = Self::missile_lock_pos(self.p0_pos, self.nusiz0);
                }
            }
            wreg::RESP1 => {
                self.p1_pos = self.strobe_position(true);
                if (self.resmp1 & 0x02) != 0 {
                    self.m1_pos = Self::missile_lock_pos(self.p1_pos, self.nusiz1);
                }
            }
            wreg::RESM0 => {
                self.m0_pos = self.strobe_position(false);
            }
            wreg::RESM1 => {
                self.m1_pos = self.strobe_position(false);
            }
            wreg::RESBL => {
                self.bl_pos = self.strobe_position(false);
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
            wreg::RESMP0 => {
                self.resmp0 = val & 0x02;
                if (self.resmp0 & 0x02) != 0 {
                    self.m0_pos = Self::missile_lock_pos(self.p0_pos, self.nusiz0);
                }
            }
            wreg::RESMP1 => {
                self.resmp1 = val & 0x02;
                if (self.resmp1 & 0x02) != 0 {
                    self.m1_pos = Self::missile_lock_pos(self.p1_pos, self.nusiz1);
                }
            }
            wreg::HMOVE => {
                let early = self.horiz_clock >= 210;
                if !early && self.horiz_clock < 24 {
                    self.hmove_blank = true;
                }
                self.p0_pos = Self::apply_hmove_shift(self.p0_pos, self.hmp0, early);
                self.p1_pos = Self::apply_hmove_shift(self.p1_pos, self.hmp1, early);
                self.m0_pos = if (self.resmp0 & 0x02) != 0 {
                    Self::missile_lock_pos(self.p0_pos, self.nusiz0)
                } else {
                    Self::apply_hmove_shift(self.m0_pos, self.hmm0, early)
                };
                self.m1_pos = if (self.resmp1 & 0x02) != 0 {
                    Self::missile_lock_pos(self.p1_pos, self.nusiz1)
                } else {
                    Self::apply_hmove_shift(self.m1_pos, self.hmm1, early)
                };
                self.bl_pos = Self::apply_hmove_shift(self.bl_pos, self.hmbl, early);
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
                let high = if self.proline_two_btn {
                    // Atari 7800 ProLine 2-button mode: bit 7 is HIGH when button is pressed.
                    self.proline_inpt[idx]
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

    /// Instantaneous normalized mixed output of both TIA polynomial audio channels in `[-1, 1]`.
    #[inline]
    pub fn audio_sample_f32(&self) -> f32 {
        let sum = self.audio_ch[0].sample_level() + self.audio_ch[1].sample_level();
        // Max ±30 across 2 channels -> comfortable headroom ~0.85 peak
        (sum as f32) * (1.0 / 34.0)
    }

    /// Advances ONLY the TIA audio polynomial counters by `color_clocks` (used in Atari 7800 mode
    /// where MARIA renders video while TIA continues generating 2-channel audio).
    #[inline]
    pub fn step_audio_only(&mut self, color_clocks: u16) {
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
        self.presented_height = raw_vis.clamp(min_h, default_h);
        self.scanline = 0;
        self.frame_lines = 0;
        self.frame_complete = true;
    }

    #[inline]
    fn player_pixel_on(x: u8, pos: u8, nusiz: u8, grp: u8, reflect: bool) -> bool {
        if grp == 0 {
            return false;
        }
        let d = if x >= pos {
            x - pos
        } else {
            (u16::from(x) + 160 - u16::from(pos)) as u8
        };
        let mode = nusiz & 0x07;
        let bit_pos = match mode {
            0 => {
                if d < 8 {
                    d
                } else {
                    return false;
                }
            }
            1 => {
                if d < 8 {
                    d
                } else if (16..24).contains(&d) {
                    d - 16
                } else {
                    return false;
                }
            }
            2 => {
                if d < 8 {
                    d
                } else if (32..40).contains(&d) {
                    d - 32
                } else {
                    return false;
                }
            }
            3 => {
                if d < 8 {
                    d
                } else if (16..24).contains(&d) {
                    d - 16
                } else if (32..40).contains(&d) {
                    d - 32
                } else {
                    return false;
                }
            }
            4 => {
                if d < 8 {
                    d
                } else if (64..72).contains(&d) {
                    d - 64
                } else {
                    return false;
                }
            }
            5 => {
                if d < 16 {
                    d >> 1
                } else {
                    return false;
                }
            }
            6 => {
                if d < 8 {
                    d
                } else if (32..40).contains(&d) {
                    d - 32
                } else if (64..72).contains(&d) {
                    d - 64
                } else {
                    return false;
                }
            }
            _ => {
                if d < 32 {
                    d >> 2
                } else {
                    return false;
                }
            }
        };
        let shift = if reflect { bit_pos } else { 7 - bit_pos };
        ((grp >> shift) & 1) != 0
    }

    #[inline]
    fn missile_pixel_on(x: u8, pos: u8, nusiz: u8, enam: u8, resmp: u8) -> bool {
        if (enam & 0x02) == 0 || (resmp & 0x02) != 0 {
            return false;
        }
        let w = 1u8 << ((nusiz >> 4) & 0x03);
        let d = if x >= pos {
            x - pos
        } else {
            (u16::from(x) + 160 - u16::from(pos)) as u8
        };
        match nusiz & 0x07 {
            0 | 5 | 7 => d < w,
            1 => d < w || (d >= 16 && d < 16 + w),
            2 => d < w || (d >= 32 && d < 32 + w),
            3 => d < w || (d >= 16 && d < 16 + w) || (d >= 32 && d < 32 + w),
            4 => d < w || (d >= 64 && d < 64 + w),
            6 => d < w || (d >= 32 && d < 32 + w) || (d >= 64 && d < 64 + w),
            _ => false,
        }
    }

    /// Advances the Atari 2600 TIA by exactly `1` 6507 CPU cycle (`3` color clocks).
    #[inline]
    pub fn step_cpu_cycle(&mut self) {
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

        let top_crop: u16 = match self.region {
            AtariRegion::Ntsc => 22,
            AtariRegion::Pal => 30,
        };
        let max_vis_h = self.region.a2600_default_height();
        let row_opt = if self.scanline >= top_crop && (self.scanline - top_crop) < max_vis_h {
            Some((self.scanline - top_crop) as usize * (A2600_WIDTH as usize))
        } else {
            None
        };

        let hblank_end = if self.hmove_blank {
            TIA_HBLANK_CLOCKS + 8
        } else {
            TIA_HBLANK_CLOCKS
        };
        let vblank_on = (self.vblank & 0x02) != 0 || (self.vsync & 0x02) != 0;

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
        let bl_enabled = if (self.vdelbl & 1) != 0 {
            (self.enabl_old & 0x02) != 0
        } else {
            (self.enabl & 0x02) != 0
        };
        let bl_w = 1u8 << ((self.ctrlpf >> 4) & 0x03);
        let pf_reflect = (self.ctrlpf & 0x01) != 0;
        let score_mode = (self.ctrlpf & 0x02) != 0;
        let pf_priority = (self.ctrlpf & 0x04) != 0;

        // Render 3 exact color clocks
        for _ in 0..3 {
            let hc = self.horiz_clock;
            if hc >= TIA_HBLANK_CLOCKS {
                let x = (hc - TIA_HBLANK_CLOCKS) as u8;
                let color_byte = if vblank_on || hc < hblank_end {
                    0u8
                } else {
                    // Playfield lookup (4 clocks per PF bit)
                    let pf_px = x >> 2;
                    let pf_bit = if pf_px < 20 {
                        pf_px
                    } else if pf_reflect {
                        39 - pf_px
                    } else {
                        pf_px - 20
                    };
                    let pf = ((self.pf_bits >> pf_bit) & 1) != 0;

                    let p0 = Self::player_pixel_on(x, self.p0_pos, self.nusiz0, grp0, ref0);
                    let p1 = Self::player_pixel_on(x, self.p1_pos, self.nusiz1, grp1, ref1);
                    let m0 = Self::missile_pixel_on(
                        x,
                        self.m0_pos,
                        self.nusiz0,
                        self.enam0,
                        self.resmp0,
                    );
                    let m1 = Self::missile_pixel_on(
                        x,
                        self.m1_pos,
                        self.nusiz1,
                        self.enam1,
                        self.resmp1,
                    );
                    let bl = bl_enabled && {
                        let d = if x >= self.bl_pos {
                            x - self.bl_pos
                        } else {
                            (u16::from(x) + 160 - u16::from(self.bl_pos)) as u8
                        };
                        d < bl_w
                    };

                    // Update all 15 hardware collision latches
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

                    // Priority & score-mode color selection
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

                if let Some(row_base) = row_opt {
                    let idx = row_base + usize::from(x);
                    self.fb_indices[idx] = color_byte >> 1;
                }
            }

            self.horiz_clock += 1;
            if self.horiz_clock >= TIA_CLOCKS_PER_LINE {
                self.horiz_clock = 0;
                self.wsync_halt = false;
                self.hmove_blank = self.hmove_pending_next_line;
                self.hmove_pending_next_line = false;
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
            for x in 0..w {
                let color_idx = usize::from(self.fb_indices[src_row + x] & 0x7F);
                let mut rgba = pal[color_idx];
                if phosphor_blend {
                    let prev = self.prev_rgba[src_row + x];
                    rgba = blend_phosphor_50(rgba, prev);
                    self.prev_rgba[src_row + x] = rgba;
                } else {
                    self.prev_rgba[src_row + x] = rgba;
                }
                let off = dst_row + x * 4;
                dst[off..off + 4].copy_from_slice(&rgba.to_le_bytes());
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
            hmove_pending_next_line: self.hmove_pending_next_line,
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
            p0_pos: self.p0_pos,
            p1_pos: self.p1_pos,
            m0_pos: self.m0_pos,
            m1_pos: self.m1_pos,
            bl_pos: self.bl_pos,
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
        self.hmove_pending_next_line = s.hmove_pending_next_line;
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
        self.rebuild_pf_bits();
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
        self.p0_pos = s.p0_pos % 160;
        self.p1_pos = s.p1_pos % 160;
        self.m0_pos = s.m0_pos % 160;
        self.m1_pos = s.m1_pos % 160;
        self.bl_pos = s.bl_pos % 160;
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
        self.proline_two_btn = s.proline_two_btn;
        self.proline_inpt = s.proline_inpt;
        self.bw_mode = s.bw_mode;
        self.frame_complete = s.frame_complete;
        self.vsync_seen_lines = s.vsync_seen_lines;
    }
}
