// SPDX-License-Identifier: MIT
//! Clean-room OPL3-compatible FM synthesizer engine for Yamaha YMF278B (OPL4).
//!
//! 100% built-in synthesis requiring zero proprietary ROM:
//! - Two register banks (`FM1` bank 0, `FM2` bank 1) with 36 operators total
//! - Up to 18 2-operator channels or 6 4-operator + 6 2-operator channels (`$104`)
//! - All 8 OPL3 waveforms (`$E0..$F5`), OPL1/OPL2/OPL3 compatibility (`NEW`, `WSE`)
//! - 4-channel (`CHA..CHD`) and stereo (`L/R`) output routing
//! - Rhythm mode (6 melody + 5 rhythm instruments on Bank 0) and CSM speech mode

use crate::tables::{
    calc_ksl, eg_rate_inc, eval_opl3_waveform, ATTEN_SILENCE, CH_CAR_SLOT, CH_MOD_SLOT, MULT_TABLE,
};

/// Maximum 9-bit EG attenuation value representing full silence (`-96 dB`).
pub const EG_SILENCE: u16 = ATTEN_SILENCE;

const KEY_MELODY: u8 = 0x01;
const KEY_RHYTHM: u8 = 0x02;

#[derive(Copy, Clone)]
struct OpEvalCtx {
    fnum: u16,
    block: u8,
    am_atten: u32,
    pm_step: u8,
    dvb: bool,
    note_sel: bool,
    eg_timer: u32,
    opl3_mode: bool,
    wse: bool,
}

/// FM Envelope generator phase.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FmEgState {
    Off,
    Attack,
    Decay,
    Sustain,
    Release,
}

/// State and parameters of one OPL3 FM operator (36 total: 2 banks × 18 slots).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FmOperator {
    pub am: bool,
    pub vib: bool,
    pub egt: bool,
    pub ksr: bool,
    pub mult: u8,
    pub ksl: u8,
    pub tl: u8,
    pub ar: u8,
    pub dr: u8,
    pub sl: u8,
    pub rr: u8,
    /// Waveform select (`$E0..$F5` bits `2..0`, `0..=7`).
    pub waveform: u8,

    /// 20-bit phase accumulator (`top 10 bits = phase >> 10`).
    pub phase: u32,
    pub eg_state: FmEgState,
    /// 9-bit envelope attenuation (`0` = loudest, `511` = silence).
    pub eg_level: u16,
    pub key_mask: u8,
    pub csm_active: bool,
    pub prev_out: [i16; 2],
}

impl Default for FmOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl FmOperator {
    pub const fn new() -> Self {
        Self {
            am: false,
            vib: false,
            egt: false,
            ksr: false,
            mult: 0,
            ksl: 0,
            tl: 0,
            ar: 0,
            dr: 0,
            sl: 0,
            rr: 0,
            waveform: 0,
            phase: 0,
            eg_state: FmEgState::Off,
            eg_level: EG_SILENCE,
            key_mask: 0,
            csm_active: false,
            prev_out: [0, 0],
        }
    }

    fn set_key_source(&mut self, source: u8, on: bool) {
        let prev = self.key_mask;
        if on {
            self.key_mask |= source;
            if prev == 0 {
                self.phase = 0;
                self.eg_state = FmEgState::Attack;
            }
        } else {
            self.key_mask &= !source;
            if prev != 0 && self.key_mask == 0 && self.eg_state != FmEgState::Off {
                self.eg_state = FmEgState::Release;
            }
        }
    }

    fn trigger_csm(&mut self) {
        if self.key_mask == 0 {
            self.phase = 0;
            self.eg_state = FmEgState::Attack;
            self.csm_active = true;
        }
    }

    #[inline]
    fn phase_inc(&self, fnum: u16, block: u8, pm_step: u8, dvb: bool) -> u32 {
        let mut f = i32::from(fnum & 0x3FF);
        if self.vib {
            let mut top3 = f >> 7;
            if !dvb {
                top3 >>= 1;
            }
            let delta = match pm_step & 0x07 {
                1 | 3 => top3 >> 1,
                2 => top3,
                5 | 7 => -(top3 >> 1),
                6 => -top3,
                _ => 0,
            };
            f = (f + delta).max(0);
        }
        (((f as u32) << u32::from(block & 0x07)) * MULT_TABLE[usize::from(self.mult & 0x0F)]) >> 1
    }

    fn step_eg(&mut self, fnum: u16, block: u8, note_sel: bool, eg_timer: u32) {
        let f_bit = if note_sel {
            ((fnum >> 8) & 1) as u8
        } else {
            ((fnum >> 9) & 1) as u8
        };
        let key_code = ((block & 0x07) << 1) | f_bit;
        let rks = if self.ksr { key_code } else { key_code >> 2 };

        let eff = |base: u8| -> u8 {
            if base == 0 {
                0
            } else {
                (base * 4 + rks).min(63)
            }
        };

        match self.eg_state {
            FmEgState::Off => {
                self.eg_level = EG_SILENCE;
            }
            FmEgState::Attack => {
                let r = eff(self.ar);
                if r >= 60 {
                    self.eg_level = 0;
                    self.eg_state = FmEgState::Decay;
                } else {
                    let inc = eg_rate_inc(r, eg_timer);
                    if inc > 0 {
                        let delta = ((u32::from(self.eg_level) * u32::from(inc)) >> 3) + 1;
                        self.eg_level = self.eg_level.saturating_sub(delta as u16);
                        if self.eg_level == 0 {
                            self.eg_state = FmEgState::Decay;
                        }
                    }
                }
            }
            FmEgState::Decay => {
                let sl_target = if self.sl == 15 {
                    31 << 4
                } else {
                    u16::from(self.sl) << 4
                };
                if self.eg_level >= sl_target {
                    self.eg_state = FmEgState::Sustain;
                } else {
                    let inc = eg_rate_inc(eff(self.dr), eg_timer);
                    self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
                    if self.eg_level >= sl_target {
                        self.eg_state = FmEgState::Sustain;
                    }
                }
            }
            FmEgState::Sustain => {
                if !self.egt {
                    let inc = eg_rate_inc(eff(self.rr), eg_timer);
                    self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
                    if self.eg_level >= EG_SILENCE {
                        self.eg_state = FmEgState::Off;
                    }
                }
            }
            FmEgState::Release => {
                let inc = eg_rate_inc(eff(self.rr), eg_timer);
                self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
                if self.eg_level >= EG_SILENCE {
                    self.eg_state = FmEgState::Off;
                }
            }
        }

        if self.csm_active {
            self.csm_active = false;
            if self.key_mask == 0 && self.eg_state != FmEgState::Off {
                self.eg_state = FmEgState::Release;
            }
        }
    }

    #[inline]
    fn total_atten_log256(&self, fnum: u16, block: u8, am_atten: u32) -> u32 {
        let ksl = u32::from(calc_ksl(self.ksl, block, fnum));
        let am = if self.am { am_atten } else { 0 };
        let tl = u32::from(self.tl) << 2;
        let eg = u32::from(self.eg_level);
        (eg + tl + ksl + am) << 3
    }

    #[inline]
    fn effective_waveform(&self, opl3_mode: bool, wse: bool) -> u8 {
        if opl3_mode {
            self.waveform & 0x07
        } else if wse {
            self.waveform & 0x03
        } else {
            0
        }
    }
}

/// Channel-level parameters for one of the 18 OPL3 FM channels (2 banks × 9 channels).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FmChannel {
    /// 10-bit F-Number (`0..=1023`).
    pub fnum: u16,
    /// 3-bit octave Block (`0..=7`).
    pub block: u8,
    /// Key-on latch (`$B0..$B8` bit 5).
    pub key_on: bool,
    /// Self-feedback (`$C0..$C8` bits 3..1, `0..=7`).
    pub feedback: u8,
    /// Connection bit (`$C0..$C8` bit 0: `false` = FM, `true` = Additive).
    pub additive: bool,
    /// 4-channel output enable mask (`$C0..$C8` bits 7..4: bit0=A/L, bit1=B/R, bit2=C, bit3=D).
    pub out_mask: u8,
    /// Most recent mono output computed for this channel.
    pub last_output: i16,
}

impl Default for FmChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl FmChannel {
    pub const fn new() -> Self {
        Self {
            fnum: 0,
            block: 0,
            key_on: false,
            feedback: 0,
            additive: false,
            out_mask: 0x03, // Default L+R active before explicit write in OPL2 mode
            last_output: 0,
        }
    }
}

/// Complete OPL3 2-bank FM synthesizer engine.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Opl3Fm {
    /// 36 FM operators split by register bank (`[bank][slot]`).
    pub operators: [[FmOperator; 18]; 2],
    /// 18 FM channels split by register bank (`[bank][ch]`).
    pub channels: [[FmChannel; 9]; 2],
    /// OPL2 Waveform Select Enable (`$001` bit 5).
    pub wse: bool,
    /// OPL3 mode enable (`$105` bit 0 = `NEW`).
    pub opl3_mode: bool,
    /// 4-operator channel connection select (`$104` bits 5..0).
    pub four_op_sel: u8,
    /// CSM speech mode (`$008` bit 7).
    pub csm_mode: bool,
    /// Keyboard split / Note select (`$008` bit 6).
    pub note_sel: bool,
    /// Global rhythm / depth control (`$0BD`).
    pub rhythm_reg: u8,

    /// Global EG clock counter.
    pub eg_timer: u32,
    /// Global AM LFO phase (`0..13440`).
    pub am_phase: u16,
    /// Global PM/Vibrato LFO phase.
    pub pm_phase: u16,
    /// 23-bit rhythm percussion noise LFSR.
    pub noise_lfsr: u32,

    /// Last 4-channel outputs `[A, B, C, D]`.
    pub last_quad: [i16; 4],
    /// Last stereo output `(left, right)`.
    pub last_stereo: (i16, i16),
}

impl Default for Opl3Fm {
    fn default() -> Self {
        Self::new()
    }
}

impl Opl3Fm {
    pub const fn new() -> Self {
        Self {
            operators: [[FmOperator::new(); 18]; 2],
            channels: [[FmChannel::new(); 9]; 2],
            wse: false,
            opl3_mode: false,
            four_op_sel: 0,
            csm_mode: false,
            note_sel: false,
            rhythm_reg: 0,
            eg_timer: 0,
            am_phase: 0,
            pm_phase: 0,
            noise_lfsr: 1,
            last_quad: [0; 4],
            last_stereo: (0, 0),
        }
    }

    /// Return whether OPL3 extended mode (`$105` bit 0 = `NEW`) is enabled.
    #[inline]
    pub const fn is_opl3_mode(&self) -> bool {
        self.opl3_mode
    }

    /// Return whether rhythm mode (`$0BD` bit 5) is active on Bank 0 channels 6..8.
    #[inline]
    pub const fn is_rhythm_mode(&self) -> bool {
        (self.rhythm_reg & 0x20) != 0
    }

    /// Return whether the specified channel `(bank, ch)` is the primary channel of an active 4-op pair.
    #[inline]
    pub const fn is_4op_primary(&self, bank: usize, ch: usize) -> bool {
        if !self.opl3_mode || ch >= 3 || bank >= 2 {
            return false;
        }
        let bit = bank * 3 + ch;
        (self.four_op_sel & (1 << bit)) != 0
    }

    /// Return whether `(bank, ch)` is the secondary channel consumed by an active 4-op pair (`ch - 3`).
    #[inline]
    pub const fn is_4op_secondary(&self, bank: usize, ch: usize) -> bool {
        if !self.opl3_mode || ch < 3 || ch >= 6 || bank >= 2 {
            return false;
        }
        let bit = bank * 3 + (ch - 3);
        (self.four_op_sel & (1 << bit)) != 0
    }

    pub fn write_operator_20(&mut self, bank: usize, slot: usize, val: u8) {
        if bank == 1 && !self.opl3_mode {
            return;
        }
        let op = &mut self.operators[bank][slot];
        op.am = (val & 0x80) != 0;
        op.vib = (val & 0x40) != 0;
        op.egt = (val & 0x20) != 0;
        op.ksr = (val & 0x10) != 0;
        op.mult = val & 0x0F;
    }

    pub fn write_operator_40(&mut self, bank: usize, slot: usize, val: u8) {
        if bank == 1 && !self.opl3_mode {
            return;
        }
        let op = &mut self.operators[bank][slot];
        op.ksl = (val >> 6) & 0x03;
        op.tl = val & 0x3F;
    }

    pub fn write_operator_60(&mut self, bank: usize, slot: usize, val: u8) {
        if bank == 1 && !self.opl3_mode {
            return;
        }
        let op = &mut self.operators[bank][slot];
        op.ar = (val >> 4) & 0x0F;
        op.dr = val & 0x0F;
    }

    pub fn write_operator_80(&mut self, bank: usize, slot: usize, val: u8) {
        if bank == 1 && !self.opl3_mode {
            return;
        }
        let op = &mut self.operators[bank][slot];
        op.sl = (val >> 4) & 0x0F;
        op.rr = val & 0x0F;
    }

    pub fn write_operator_e0(&mut self, bank: usize, slot: usize, val: u8) {
        if bank == 1 && !self.opl3_mode {
            return;
        }
        self.operators[bank][slot].waveform = val & 0x07;
    }

    pub fn write_channel_a0(&mut self, bank: usize, ch: usize, val: u8) {
        if bank == 1 && !self.opl3_mode {
            return;
        }
        self.channels[bank][ch].fnum = (self.channels[bank][ch].fnum & 0x300) | u16::from(val);
    }

    pub fn write_channel_b0(&mut self, bank: usize, ch: usize, val: u8) {
        if bank == 1 && !self.opl3_mode {
            return;
        }
        let c = &mut self.channels[bank][ch];
        c.fnum = (c.fnum & 0x0FF) | (u16::from(val & 0x03) << 8);
        c.block = (val >> 2) & 0x07;
        let key_on = (val & 0x20) != 0;
        c.key_on = key_on;

        if self.is_4op_secondary(bank, ch) {
            // Secondary channel key-on is controlled by its primary channel in 4-op mode.
            return;
        }

        let m1 = CH_MOD_SLOT[ch];
        let c1 = CH_CAR_SLOT[ch];
        self.operators[bank][m1].set_key_source(KEY_MELODY, key_on);
        self.operators[bank][c1].set_key_source(KEY_MELODY, key_on);

        if self.is_4op_primary(bank, ch) {
            let m2 = CH_MOD_SLOT[ch + 3];
            let c2 = CH_CAR_SLOT[ch + 3];
            self.operators[bank][m2].set_key_source(KEY_MELODY, key_on);
            self.operators[bank][c2].set_key_source(KEY_MELODY, key_on);
        }
    }

    pub fn write_channel_c0(&mut self, bank: usize, ch: usize, val: u8) {
        if bank == 1 && !self.opl3_mode {
            return;
        }
        let c = &mut self.channels[bank][ch];
        c.feedback = (val >> 1) & 0x07;
        c.additive = (val & 0x01) != 0;
        c.out_mask = (val >> 4) & 0x0F;
    }

    pub fn write_rhythm_bd(&mut self, val: u8) {
        self.rhythm_reg = val;
        let ryt = (val & 0x20) != 0;
        let bd = ryt && (val & 0x10) != 0;
        let sd = ryt && (val & 0x08) != 0;
        let tom = ryt && (val & 0x04) != 0;
        let tc = ryt && (val & 0x02) != 0;
        let hh = ryt && (val & 0x01) != 0;

        self.operators[0][12].set_key_source(KEY_RHYTHM, bd);
        self.operators[0][15].set_key_source(KEY_RHYTHM, bd);
        self.operators[0][13].set_key_source(KEY_RHYTHM, hh);
        self.operators[0][16].set_key_source(KEY_RHYTHM, sd);
        self.operators[0][14].set_key_source(KEY_RHYTHM, tom);
        self.operators[0][17].set_key_source(KEY_RHYTHM, tc);
    }

    /// Trigger CSM key-on pulse on Timer 1 overflow when `csm_mode` is set.
    pub fn trigger_csm_pulse(&mut self) {
        if !self.csm_mode {
            return;
        }
        let bank_count = if self.opl3_mode { 2 } else { 1 };
        for bank in 0..bank_count {
            for op in &mut self.operators[bank] {
                op.trigger_csm();
            }
        }
    }

    /// Advance OPL3 FM synthesis by one sample and return stereo `(left, right)`.
    pub fn clock_sample(&mut self) -> (i16, i16) {
        self.eg_timer = self.eg_timer.wrapping_add(1);
        self.am_phase = (self.am_phase + 1) % 13_440;
        self.pm_phase = self.pm_phase.wrapping_add(1);

        let bit = (self.noise_lfsr
            ^ (self.noise_lfsr >> 8)
            ^ (self.noise_lfsr >> 9)
            ^ (self.noise_lfsr >> 22))
            & 1;
        self.noise_lfsr = ((self.noise_lfsr >> 1) | (bit << 22)) & 0x7F_FFFF;
        if self.noise_lfsr == 0 {
            self.noise_lfsr = 1;
        }

        let am_step = if self.am_phase < 6_720 {
            self.am_phase / 258
        } else {
            (13_439 - self.am_phase) / 258
        };
        let am_full = u32::from(am_step.min(26));
        let am_atten = if (self.rhythm_reg & 0x80) != 0 {
            am_full
        } else {
            am_full >> 2
        };

        let pm_step = ((self.pm_phase >> 10) & 0x07) as u8;
        let dvb = (self.rhythm_reg & 0x40) != 0;
        let rhythm = self.is_rhythm_mode();
        let bank_count = if self.opl3_mode { 2 } else { 1 };

        let mut quad = [0i32; 4];

        for bank in 0..bank_count {
            let max_melody = if bank == 0 && rhythm { 6 } else { 9 };
            for ch in 0..max_melody {
                if self.is_4op_secondary(bank, ch) {
                    continue;
                }
                let out = if self.is_4op_primary(bank, ch) {
                    self.step_4op_channel(bank, ch, am_atten, pm_step, dvb)
                } else {
                    self.step_2op_channel(bank, ch, am_atten, pm_step, dvb)
                };
                self.channels[bank][ch].last_output = out.clamp(-32_768, 32_767) as i16;
                self.route_channel(bank, ch, out, &mut quad);
            }
        }

        if rhythm {
            let bd = self.step_2op_channel(0, 6, am_atten, pm_step, dvb) * 2;
            self.channels[0][6].last_output = bd.clamp(-32_768, 32_767) as i16;
            self.route_channel(0, 6, bd, &mut quad);

            let (hh_sd, tom_tc) = self.step_rhythm_ch7_ch8(am_atten, pm_step, dvb);
            self.channels[0][7].last_output = hh_sd.clamp(-32_768, 32_767) as i16;
            self.channels[0][8].last_output = tom_tc.clamp(-32_768, 32_767) as i16;
            self.route_channel(0, 7, hh_sd, &mut quad);
            self.route_channel(0, 8, tom_tc, &mut quad);
        }

        for (dst, &src) in self.last_quad.iter_mut().zip(quad.iter()) {
            *dst = src.clamp(-32_768, 32_767) as i16;
        }
        // Stereo sum: Left = A + C, Right = B + D (OPL4 DO1+DO2 stereo mix).
        let left = (quad[0] + quad[2]).clamp(-32_768, 32_767) as i16;
        let right = (quad[1] + quad[3]).clamp(-32_768, 32_767) as i16;
        self.last_stereo = (left, right);
        (left, right)
    }

    #[inline]
    fn route_channel(&self, bank: usize, ch: usize, sample: i32, quad: &mut [i32; 4]) {
        if !self.opl3_mode {
            // OPL2 compatibility mode always routes equally to Left (A) and Right (B).
            quad[0] += sample;
            quad[1] += sample;
            return;
        }
        let mask = self.channels[bank][ch].out_mask;
        if (mask & 0x01) != 0 {
            quad[0] += sample;
        }
        if (mask & 0x02) != 0 {
            quad[1] += sample;
        }
        if (mask & 0x04) != 0 {
            quad[2] += sample;
        }
        if (mask & 0x08) != 0 {
            quad[3] += sample;
        }
    }

    #[inline]
    fn step_op_sample(op: &mut FmOperator, phase_mod: i32, ctx: OpEvalCtx) -> i32 {
        let inc = op.phase_inc(ctx.fnum, ctx.block, ctx.pm_step, ctx.dvb);
        op.phase = op.phase.wrapping_add(inc) & 0xF_FFFF;
        op.step_eg(ctx.fnum, ctx.block, ctx.note_sel, ctx.eg_timer);
        if op.eg_level >= EG_SILENCE {
            return 0;
        }
        let phase_10 = (op.phase >> 10).wrapping_add(phase_mod as u32);
        let atten = op.total_atten_log256(ctx.fnum, ctx.block, ctx.am_atten);
        let wf = op.effective_waveform(ctx.opl3_mode, ctx.wse);
        eval_opl3_waveform(phase_10, atten, wf)
    }

    fn step_2op_channel(
        &mut self,
        bank: usize,
        ch: usize,
        am_atten: u32,
        pm_step: u8,
        dvb: bool,
    ) -> i32 {
        let fb = self.channels[bank][ch].feedback;
        let additive = self.channels[bank][ch].additive;
        let ctx = OpEvalCtx {
            fnum: self.channels[bank][ch].fnum,
            block: self.channels[bank][ch].block,
            am_atten,
            pm_step,
            dvb,
            note_sel: self.note_sel,
            eg_timer: self.eg_timer,
            opl3_mode: self.opl3_mode,
            wse: self.wse,
        };

        let mod_idx = CH_MOD_SLOT[ch];
        let car_idx = CH_CAR_SLOT[ch];

        let mod_op = &mut self.operators[bank][mod_idx];
        let fb_mod = if fb == 0 {
            0i32
        } else {
            (i32::from(mod_op.prev_out[0]) + i32::from(mod_op.prev_out[1])) >> (9 - fb)
        };
        let mod_out = Self::step_op_sample(mod_op, fb_mod, ctx);
        mod_op.prev_out[1] = mod_op.prev_out[0];
        mod_op.prev_out[0] = mod_out as i16;

        let car_mod = if additive { 0 } else { mod_out >> 1 };
        let car_op = &mut self.operators[bank][car_idx];
        let car_out = Self::step_op_sample(car_op, car_mod, ctx);

        let raw = if additive { mod_out + car_out } else { car_out };
        raw >> 1
    }

    fn step_4op_channel(
        &mut self,
        bank: usize,
        ch: usize,
        am_atten: u32,
        pm_step: u8,
        dvb: bool,
    ) -> i32 {
        let fb = self.channels[bank][ch].feedback;
        let cnt0 = self.channels[bank][ch].additive;
        let cnt1 = self.channels[bank][ch + 3].additive;
        let ctx = OpEvalCtx {
            fnum: self.channels[bank][ch].fnum,
            block: self.channels[bank][ch].block,
            am_atten,
            pm_step,
            dvb,
            note_sel: self.note_sel,
            eg_timer: self.eg_timer,
            opl3_mode: self.opl3_mode,
            wse: self.wse,
        };

        let s1 = CH_MOD_SLOT[ch];
        let s2 = CH_CAR_SLOT[ch];
        let s3 = CH_MOD_SLOT[ch + 3];
        let s4 = CH_CAR_SLOT[ch + 3];

        // Operator 1 (with self-feedback)
        let op1 = &mut self.operators[bank][s1];
        let fb_mod = if fb == 0 {
            0i32
        } else {
            (i32::from(op1.prev_out[0]) + i32::from(op1.prev_out[1])) >> (9 - fb)
        };
        let out1 = Self::step_op_sample(op1, fb_mod, ctx);
        op1.prev_out[1] = op1.prev_out[0];
        op1.prev_out[0] = out1 as i16;

        // 4-op connection algorithms per YMF262/YMF278B specification:
        // (false, false) FM-FM: op1 -> op2 -> op3 -> op4 -> OUT
        // (false, true)  FM-AM: (op1 -> op2 -> OUT) + (op3 -> op4 -> OUT)
        // (true,  false) AM-FM: (op1 -> OUT) + (op2 -> op3 -> op4 -> OUT)
        // (true,  true)  AM-AM: (op1 -> OUT) + (op2 -> op3 -> OUT) + (op4 -> OUT)
        let op2_mod = if cnt0 { 0 } else { out1 >> 1 };
        let out2 = Self::step_op_sample(&mut self.operators[bank][s2], op2_mod, ctx);

        let op3_mod = match (cnt0, cnt1) {
            (false, true) => 0,
            _ => out2 >> 1,
        };
        let out3 = Self::step_op_sample(&mut self.operators[bank][s3], op3_mod, ctx);

        let op4_mod = match (cnt0, cnt1) {
            (true, true) => 0,
            _ => out3 >> 1,
        };
        let out4 = Self::step_op_sample(&mut self.operators[bank][s4], op4_mod, ctx);

        let raw = match (cnt0, cnt1) {
            (false, false) => out4,
            (false, true) => out2 + out4,
            (true, false) => out1 + out4,
            (true, true) => out1 + out3 + out4,
        };
        self.channels[bank][ch + 3].last_output = 0;
        raw >> 1
    }

    fn step_rhythm_ch7_ch8(&mut self, am_atten: u32, pm_step: u8, dvb: bool) -> (i32, i32) {
        let fnum7 = self.channels[0][7].fnum;
        let block7 = self.channels[0][7].block;
        let fnum8 = self.channels[0][8].fnum;
        let block8 = self.channels[0][8].block;
        let note_sel = self.note_sel;
        let eg_timer = self.eg_timer;
        let opl3_mode = self.opl3_mode;
        let wse = self.wse;
        let noise_bit = (self.noise_lfsr & 1) != 0;

        for (slot, fnum, block) in [
            (13usize, fnum7, block7),
            (16, fnum7, block7),
            (14, fnum8, block8),
            (17, fnum8, block8),
        ] {
            let op = &mut self.operators[0][slot];
            let inc = op.phase_inc(fnum, block, pm_step, dvb);
            op.phase = op.phase.wrapping_add(inc) & 0xF_FFFF;
            op.step_eg(fnum, block, note_sel, eg_timer);
        }

        let p7 = self.operators[0][13].phase >> 10;
        let p8 = self.operators[0][17].phase >> 10;
        let rm_bit = (((p7 >> 2) ^ (p7 >> 7)) & 1) | (((p8 >> 3) ^ (p8 >> 5)) & 1);

        let hh = if self.operators[0][13].eg_level >= EG_SILENCE {
            0
        } else {
            let phase = match (rm_bit != 0, noise_bit) {
                (true, true) => 0x2D0,
                (true, false) => 0x234,
                (false, true) => 0x0D0,
                (false, false) => 0x034,
            };
            let op = &self.operators[0][13];
            eval_opl3_waveform(
                phase,
                op.total_atten_log256(fnum7, block7, am_atten),
                op.effective_waveform(opl3_mode, wse),
            )
        };

        let sd = if self.operators[0][16].eg_level >= EG_SILENCE {
            0
        } else {
            let bit8 = ((p7 >> 8) & 1) != 0;
            let phase = if bit8 ^ noise_bit { 0x100 } else { 0x300 };
            let op = &self.operators[0][16];
            eval_opl3_waveform(
                phase,
                op.total_atten_log256(fnum7, block7, am_atten),
                op.effective_waveform(opl3_mode, wse),
            )
        };

        let tom = if self.operators[0][14].eg_level >= EG_SILENCE {
            0
        } else {
            let op = &self.operators[0][14];
            eval_opl3_waveform(
                op.phase >> 10,
                op.total_atten_log256(fnum8, block8, am_atten),
                op.effective_waveform(opl3_mode, wse),
            )
        };

        let tc = if self.operators[0][17].eg_level >= EG_SILENCE {
            0
        } else {
            let phase = if rm_bit != 0 { 0x100 } else { 0x300 };
            let op = &self.operators[0][17];
            eval_opl3_waveform(
                phase,
                op.total_atten_log256(fnum8, block8, am_atten),
                op.effective_waveform(opl3_mode, wse),
            )
        };

        (hh + sd, tom + tc)
    }
}
