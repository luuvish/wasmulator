// SPDX-License-Identifier: MIT
//! OPL1-compatible 9-channel 2-operator FM synthesizer engine for Yamaha Y8950.
//!
//! Supports 9 melody channels or 6 melody + 5 rhythm percussion instruments
//! (BD, SD, TOM, TC, HH), AM/VIB LFOs, KSL/KSR, feedback, additive/FM routing,
//! and CSM (Composite Sine Mode) speech synthesis trigger.

use crate::tables::{calc_ksl, eg_rate_inc, eval_sine, CH_CAR_SLOT, CH_MOD_SLOT, MULT_TABLE};

/// Maximum 9-bit EG attenuation value representing full silence (`-96 dB`).
pub const EG_SILENCE: u16 = 511;

/// Key-on source flag for normal channel melody key-on (`$B0..$B8` bit 5).
const KEY_MELODY: u8 = 0x01;
/// Key-on source flag for rhythm mode trigger (`$BD` bits 4..0).
const KEY_RHYTHM: u8 = 0x02;

/// Envelope generator state machine phase.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EgState {
    /// Silent / inactive (`eg_level == 511`).
    Off,
    /// Exponential attack ramp (`511 -> 0`).
    Attack,
    /// Linear dB decay (`0 -> sustain_level`).
    Decay,
    /// Sustain phase (holds if `egt == true`, decays at `rr` if percussive).
    Sustain,
    /// Key-off release ramp (`-> 511`).
    Release,
}

/// State and parameters of a single OPL1 FM operator (18 total on Y8950).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FmOperator {
    /// Tremolo (AM LFO) enable (`$20` bit 7).
    pub am: bool,
    /// Vibrato (PM LFO) enable (`$20` bit 6).
    pub vib: bool,
    /// Sustaining EG type (`$20` bit 5: `true` = hold sustain, `false` = percussive).
    pub egt: bool,
    /// Key Scale Rate (`$20` bit 4).
    pub ksr: bool,
    /// Frequency multiplier (`$20` bits 3..0).
    pub mult: u8,
    /// Key Scale Level (`$40` bits 7..6).
    pub ksl: u8,
    /// 6-bit Total Level attenuation (`$40` bits 5..0, 0.75 dB/step).
    pub tl: u8,
    /// 4-bit Attack Rate (`$60` bits 7..4).
    pub ar: u8,
    /// 4-bit Decay Rate (`$60` bits 3..0).
    pub dr: u8,
    /// 4-bit Sustain Level (`$80` bits 7..4).
    pub sl: u8,
    /// 4-bit Release Rate (`$80` bits 3..0).
    pub rr: u8,

    /// 20-bit phase accumulator (`top 10 bits = phase >> 10`).
    pub phase: u32,
    /// Current ADSR envelope phase.
    pub eg_state: EgState,
    /// Current 9-bit envelope attenuation (`0` = max, `511` = silence).
    pub eg_level: u16,
    /// Active key-on source bitmask (`KEY_MELODY | KEY_RHYTHM`).
    pub key_mask: u8,
    /// True for one sample after a CSM Timer 1 pulse until released.
    pub csm_active: bool,
    /// Previous two output samples (for modulator self-feedback).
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
            phase: 0,
            eg_state: EgState::Off,
            eg_level: EG_SILENCE,
            key_mask: 0,
            csm_active: false,
            prev_out: [0, 0],
        }
    }

    pub(crate) fn set_key_source(&mut self, source: u8, on: bool) {
        let prev = self.key_mask;
        if on {
            self.key_mask |= source;
            if prev == 0 {
                self.trigger_key_on();
            }
        } else {
            self.key_mask &= !source;
            if prev != 0 && self.key_mask == 0 && self.eg_state != EgState::Off {
                self.eg_state = EgState::Release;
            }
        }
    }

    pub(crate) fn trigger_key_on(&mut self) {
        self.phase = 0;
        self.eg_state = EgState::Attack;
    }

    pub(crate) fn trigger_csm(&mut self) {
        if self.key_mask == 0 {
            self.trigger_key_on();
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
            EgState::Off => {
                self.eg_level = EG_SILENCE;
            }
            EgState::Attack => {
                let r = eff(self.ar);
                if r >= 60 {
                    self.eg_level = 0;
                    self.eg_state = EgState::Decay;
                } else {
                    let inc = eg_rate_inc(r, eg_timer);
                    if inc > 0 {
                        let delta = ((u32::from(self.eg_level) * u32::from(inc)) >> 3) + 1;
                        self.eg_level = self.eg_level.saturating_sub(delta as u16);
                        if self.eg_level == 0 {
                            self.eg_state = EgState::Decay;
                        }
                    }
                }
            }
            EgState::Decay => {
                let sl_target = if self.sl == 15 {
                    31 << 4
                } else {
                    u16::from(self.sl) << 4
                };
                if self.eg_level >= sl_target {
                    self.eg_state = EgState::Sustain;
                } else {
                    let inc = eg_rate_inc(eff(self.dr), eg_timer);
                    self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
                    if self.eg_level >= sl_target {
                        self.eg_state = EgState::Sustain;
                    }
                }
            }
            EgState::Sustain => {
                if !self.egt {
                    let inc = eg_rate_inc(eff(self.rr), eg_timer);
                    self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
                    if self.eg_level >= EG_SILENCE {
                        self.eg_state = EgState::Off;
                    }
                }
            }
            EgState::Release => {
                let inc = eg_rate_inc(eff(self.rr), eg_timer);
                self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
                if self.eg_level >= EG_SILENCE {
                    self.eg_state = EgState::Off;
                }
            }
        }

        // CSM keys on for a single tick and immediately transitions into Release if unheld.
        if self.csm_active {
            self.csm_active = false;
            if self.key_mask == 0 && self.eg_state != EgState::Off {
                self.eg_state = EgState::Release;
            }
        }
    }

    #[inline]
    fn total_atten_log256(&self, fnum: u16, block: u8, am_atten: u32) -> u32 {
        let ksl = u32::from(calc_ksl(self.ksl, block, fnum));
        let am = if self.am { am_atten } else { 0 };
        let tl = u32::from(self.tl) << 2; // 0.75 dB -> 4 * 0.1875 dB
        let eg = u32::from(self.eg_level);
        (eg + tl + ksl + am) << 3
    }
}

/// Channel-level parameters for one of the 9 OPL1 FM channels.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FmChannel {
    /// 10-bit F-Number (`0..=1023`).
    pub fnum: u16,
    /// 3-bit octave Block (`0..=7`).
    pub block: u8,
    /// Melody key-on latch (`$B0..$B8` bit 5).
    pub key_on: bool,
    /// Modulator self-feedback level (`$C0..$C8` bits 3..1, `0..=7`).
    pub feedback: u8,
    /// Connection algorithm (`$C0..$C8` bit 0: `false` = FM, `true` = Additive).
    pub additive: bool,
    /// Most recently computed channel output sample.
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
            last_output: 0,
        }
    }
}

/// Complete OPL1 9-channel FM + 5-instrument rhythm synthesizer state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FmEngine {
    /// 18 FM operators (`0..18`).
    pub operators: [FmOperator; 18],
    /// 9 FM channels (`0..9`).
    pub channels: [FmChannel; 9],
    /// CSM speech synthesis mode (`$08` bit 7).
    pub csm_mode: bool,
    /// Keyboard split / Note select (`$08` bit 6).
    pub note_sel: bool,
    /// Global rhythm / depth control register (`$BD`).
    pub rhythm_reg: u8,
    /// Global envelope generator timer.
    pub eg_timer: u32,
    /// Global AM LFO counter (`0..13440`, ~3.7 Hz triangle wave).
    pub am_phase: u16,
    /// Global PM/Vibrato LFO counter (~6.1 Hz, 8-step cycle).
    pub pm_phase: u16,
    /// 23-bit noise LFSR for rhythm percussion (HH/SD/TC).
    pub noise_lfsr: u32,
    /// Most recent mixed FM mono sample.
    pub last_sample: i16,
}

impl Default for FmEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl FmEngine {
    pub const fn new() -> Self {
        Self {
            operators: [FmOperator::new(); 18],
            channels: [FmChannel::new(); 9],
            csm_mode: false,
            note_sel: false,
            rhythm_reg: 0,
            eg_timer: 0,
            am_phase: 0,
            pm_phase: 0,
            noise_lfsr: 1,
            last_sample: 0,
        }
    }

    /// Return whether rhythm mode (`$BD` bit 5) is enabled.
    #[inline]
    pub const fn is_rhythm_mode(&self) -> bool {
        (self.rhythm_reg & 0x20) != 0
    }

    /// Return AM depth (`true` = 4.8 dB, `false` = 1.0 dB).
    #[inline]
    pub const fn am_depth_high(&self) -> bool {
        (self.rhythm_reg & 0x80) != 0
    }

    /// Return Vibrato depth (`true` = 14 cents, `false` = 7 cents).
    #[inline]
    pub const fn vib_depth_high(&self) -> bool {
        (self.rhythm_reg & 0x40) != 0
    }

    pub fn write_operator_20(&mut self, slot: usize, val: u8) {
        let op = &mut self.operators[slot];
        op.am = (val & 0x80) != 0;
        op.vib = (val & 0x40) != 0;
        op.egt = (val & 0x20) != 0;
        op.ksr = (val & 0x10) != 0;
        op.mult = val & 0x0F;
    }

    pub fn write_operator_40(&mut self, slot: usize, val: u8) {
        let op = &mut self.operators[slot];
        op.ksl = (val >> 6) & 0x03;
        op.tl = val & 0x3F;
    }

    pub fn write_operator_60(&mut self, slot: usize, val: u8) {
        let op = &mut self.operators[slot];
        op.ar = (val >> 4) & 0x0F;
        op.dr = val & 0x0F;
    }

    pub fn write_operator_80(&mut self, slot: usize, val: u8) {
        let op = &mut self.operators[slot];
        op.sl = (val >> 4) & 0x0F;
        op.rr = val & 0x0F;
    }

    pub fn write_channel_a0(&mut self, ch: usize, val: u8) {
        self.channels[ch].fnum = (self.channels[ch].fnum & 0x300) | u16::from(val);
    }

    pub fn write_channel_b0(&mut self, ch: usize, val: u8) {
        let c = &mut self.channels[ch];
        c.fnum = (c.fnum & 0x0FF) | (u16::from(val & 0x03) << 8);
        c.block = (val >> 2) & 0x07;
        let key_on = (val & 0x20) != 0;
        c.key_on = key_on;
        let mod_slot = CH_MOD_SLOT[ch];
        let car_slot = CH_CAR_SLOT[ch];
        self.operators[mod_slot].set_key_source(KEY_MELODY, key_on);
        self.operators[car_slot].set_key_source(KEY_MELODY, key_on);
    }

    pub fn write_channel_c0(&mut self, ch: usize, val: u8) {
        let c = &mut self.channels[ch];
        c.feedback = (val >> 1) & 0x07;
        c.additive = (val & 0x01) != 0;
    }

    pub fn write_rhythm_bd(&mut self, val: u8) {
        self.rhythm_reg = val;
        let ryt = (val & 0x20) != 0;
        let bd = ryt && (val & 0x10) != 0;
        let sd = ryt && (val & 0x08) != 0;
        let tom = ryt && (val & 0x04) != 0;
        let tc = ryt && (val & 0x02) != 0;
        let hh = ryt && (val & 0x01) != 0;

        // Ch 6: BD (mod=12, car=15)
        self.operators[12].set_key_source(KEY_RHYTHM, bd);
        self.operators[15].set_key_source(KEY_RHYTHM, bd);
        // Ch 7: HH (mod=13), SD (car=16)
        self.operators[13].set_key_source(KEY_RHYTHM, hh);
        self.operators[16].set_key_source(KEY_RHYTHM, sd);
        // Ch 8: TOM (mod=14), TC (car=17)
        self.operators[14].set_key_source(KEY_RHYTHM, tom);
        self.operators[17].set_key_source(KEY_RHYTHM, tc);
    }

    /// Trigger CSM key-on pulse across all 9 channels (called on Timer 1 overflow when `csm_mode` is set).
    pub fn trigger_csm_pulse(&mut self) {
        if !self.csm_mode {
            return;
        }
        for op in &mut self.operators {
            op.trigger_csm();
        }
    }

    /// Advance the FM engine by one internal sample (`~49,716 Hz`) and return mono signed output.
    pub fn clock_sample(&mut self) -> i16 {
        self.eg_timer = self.eg_timer.wrapping_add(1);
        self.am_phase = (self.am_phase + 1) % 13_440;
        self.pm_phase = self.pm_phase.wrapping_add(1);

        // Advance 23-bit rhythm noise LFSR (polynomial x^23 + x^9 + x^8 + x + 1).
        let bit = (self.noise_lfsr
            ^ (self.noise_lfsr >> 8)
            ^ (self.noise_lfsr >> 9)
            ^ (self.noise_lfsr >> 22))
            & 1;
        self.noise_lfsr = ((self.noise_lfsr >> 1) | (bit << 22)) & 0x7F_FFFF;
        if self.noise_lfsr == 0 {
            self.noise_lfsr = 1;
        }

        // AM triangle LFO: 0..=26 in 0.1875 dB units (~4.875 dB when DAM=1, ~1.125 dB when DAM=0).
        let am_step = if self.am_phase < 6_720 {
            self.am_phase / 258
        } else {
            (13_439 - self.am_phase) / 258
        };
        let am_full = u32::from(am_step.min(26));
        let am_atten = if self.am_depth_high() {
            am_full
        } else {
            am_full >> 2
        };

        let pm_step = ((self.pm_phase >> 10) & 0x07) as u8;
        let dvb = self.vib_depth_high();
        let rhythm = self.is_rhythm_mode();
        let melody_count = if rhythm { 6 } else { 9 };

        let mut mix: i32 = 0;
        for ch in 0..melody_count {
            let out = self.step_melody_channel(ch, am_atten, pm_step, dvb);
            self.channels[ch].last_output = out.clamp(-32768, 32767) as i16;
            mix += out;
        }

        if rhythm {
            let bd = self.step_melody_channel(6, am_atten, pm_step, dvb) * 2;
            self.channels[6].last_output = bd.clamp(-32768, 32767) as i16;
            mix += bd;

            let (hh_sd, tom_tc) = self.step_rhythm_ch7_ch8(am_atten, pm_step, dvb);
            self.channels[7].last_output = hh_sd.clamp(-32768, 32767) as i16;
            self.channels[8].last_output = tom_tc.clamp(-32768, 32767) as i16;
            mix += hh_sd + tom_tc;
        }

        let sample = mix.clamp(-32768, 32767) as i16;
        self.last_sample = sample;
        sample
    }

    fn step_melody_channel(&mut self, ch: usize, am_atten: u32, pm_step: u8, dvb: bool) -> i32 {
        let fnum = self.channels[ch].fnum;
        let block = self.channels[ch].block;
        let fb = self.channels[ch].feedback;
        let additive = self.channels[ch].additive;
        let note_sel = self.note_sel;
        let eg_timer = self.eg_timer;

        let mod_idx = CH_MOD_SLOT[ch];
        let car_idx = CH_CAR_SLOT[ch];

        // 1. Modulator PG & EG
        let mod_op = &mut self.operators[mod_idx];
        let mod_inc = mod_op.phase_inc(fnum, block, pm_step, dvb);
        mod_op.phase = mod_op.phase.wrapping_add(mod_inc) & 0xF_FFFF;
        mod_op.step_eg(fnum, block, note_sel, eg_timer);

        let mod_out = if mod_op.eg_level >= EG_SILENCE {
            0
        } else {
            let fb_mod = if fb == 0 {
                0i32
            } else {
                let sum = i32::from(mod_op.prev_out[0]) + i32::from(mod_op.prev_out[1]);
                sum >> (9 - fb)
            };
            let phase_10 = (mod_op.phase >> 10).wrapping_add(fb_mod as u32);
            let atten = mod_op.total_atten_log256(fnum, block, am_atten);
            eval_sine(phase_10, atten)
        };
        mod_op.prev_out[1] = mod_op.prev_out[0];
        mod_op.prev_out[0] = mod_out as i16;

        // 2. Carrier PG & EG
        let car_op = &mut self.operators[car_idx];
        let car_inc = car_op.phase_inc(fnum, block, pm_step, dvb);
        car_op.phase = car_op.phase.wrapping_add(car_inc) & 0xF_FFFF;
        car_op.step_eg(fnum, block, note_sel, eg_timer);

        let car_out = if car_op.eg_level >= EG_SILENCE {
            0
        } else {
            let phase_10 = if additive {
                car_op.phase >> 10
            } else {
                (car_op.phase >> 10).wrapping_add((mod_out >> 1) as u32)
            };
            let atten = car_op.total_atten_log256(fnum, block, am_atten);
            eval_sine(phase_10, atten)
        };

        let raw = if additive { mod_out + car_out } else { car_out };
        // Scale 13-bit operator output cleanly (~3063 peak per single carrier, matching OPLL headroom).
        (raw * 3) >> 2
    }

    fn step_rhythm_ch7_ch8(&mut self, am_atten: u32, pm_step: u8, dvb: bool) -> (i32, i32) {
        let fnum7 = self.channels[7].fnum;
        let block7 = self.channels[7].block;
        let fnum8 = self.channels[8].fnum;
        let block8 = self.channels[8].block;
        let note_sel = self.note_sel;
        let eg_timer = self.eg_timer;
        let noise_bit = (self.noise_lfsr & 1) != 0;

        // Advance phase & EG for HH(13), SD(16), TOM(14), TC(17)
        let hh_inc = self.operators[13].phase_inc(fnum7, block7, pm_step, dvb);
        self.operators[13].phase = self.operators[13].phase.wrapping_add(hh_inc) & 0xF_FFFF;
        self.operators[13].step_eg(fnum7, block7, note_sel, eg_timer);

        let sd_inc = self.operators[16].phase_inc(fnum7, block7, pm_step, dvb);
        self.operators[16].phase = self.operators[16].phase.wrapping_add(sd_inc) & 0xF_FFFF;
        self.operators[16].step_eg(fnum7, block7, note_sel, eg_timer);

        let tom_inc = self.operators[14].phase_inc(fnum8, block8, pm_step, dvb);
        self.operators[14].phase = self.operators[14].phase.wrapping_add(tom_inc) & 0xF_FFFF;
        self.operators[14].step_eg(fnum8, block8, note_sel, eg_timer);

        let tc_inc = self.operators[17].phase_inc(fnum8, block8, pm_step, dvb);
        self.operators[17].phase = self.operators[17].phase.wrapping_add(tc_inc) & 0xF_FFFF;
        self.operators[17].step_eg(fnum8, block8, note_sel, eg_timer);

        // Shared rhythm ring-mod phase bit derived from HH (slot 13) and TC (slot 17) phases.
        let p7 = self.operators[13].phase >> 10;
        let p8 = self.operators[17].phase >> 10;
        let rm_bit = (((p7 >> 2) ^ (p7 >> 7)) & 1) | (((p8 >> 3) ^ (p8 >> 5)) & 1);

        // Hi-Hat (slot 13)
        let hh_out = if self.operators[13].eg_level >= EG_SILENCE {
            0
        } else {
            let phase = match (rm_bit != 0, noise_bit) {
                (true, true) => 0x200 | 0xD0,
                (true, false) => 0x200 | 0x34,
                (false, true) => 0xD0,
                (false, false) => 0x34,
            };
            let atten = self.operators[13].total_atten_log256(fnum7, block7, am_atten);
            eval_sine(phase, atten)
        };

        // Snare Drum (slot 16)
        let sd_out = if self.operators[16].eg_level >= EG_SILENCE {
            0
        } else {
            let bit8 = ((p7 >> 8) & 1) != 0;
            let phase = if bit8 ^ noise_bit { 0x100 } else { 0x300 };
            let atten = self.operators[16].total_atten_log256(fnum7, block7, am_atten);
            eval_sine(phase, atten)
        };

        // Tom-Tom (slot 14)
        let tom_out = if self.operators[14].eg_level >= EG_SILENCE {
            0
        } else {
            let phase = self.operators[14].phase >> 10;
            let atten = self.operators[14].total_atten_log256(fnum8, block8, am_atten);
            eval_sine(phase, atten)
        };

        // Top Cymbal (slot 17)
        let tc_out = if self.operators[17].eg_level >= EG_SILENCE {
            0
        } else {
            let phase = if rm_bit != 0 { 0x100 } else { 0x300 };
            let atten = self.operators[17].total_atten_log256(fnum8, block8, am_atten);
            eval_sine(phase, atten)
        };

        // Rhythm channels run at 2x gain relative to melody operators (scaled by 3/2 here).
        let ch7 = ((hh_out + sd_out) * 3) >> 1;
        let ch8 = ((tom_out + tc_out) * 3) >> 1;
        (ch7, ch8)
    }
}
