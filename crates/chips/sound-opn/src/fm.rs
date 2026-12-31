// SPDX-License-Identifier: MIT
//! Clean-room Yamaha OPN 4-Operator FM synthesis engine (`YM2203` / `YM2608` / `YM2610` / `YM2612`).
//!
//! Pure integer fixed-point synthesis with zero heap allocations and zero `dyn`:
//! - 6 channels × 4 operators (channels `0..3` active on YM2203; `0..6` on YM2608/YM2612;
//!   slots `[1, 2, 4, 5]` active on YM2610)
//! - 20-bit Phase Generator (11-bit F-Number, 3-bit Block, 4-bit Multiple `0.5x..15x`,
//!   3-bit signed Detune table indexed by 5-bit Keycode)
//! - 10-bit Envelope Generator (`0..=1023`, 0.09375 dB/step) with Attack, Decay 1,
//!   Decay 2, Release, 4-bit Sustain Level, 2-bit Key Scale Rate, 7-bit Total Level,
//!   and full SSG-EG modes (`$08..=$0F`: repeat, alternate, hold, invert)
//! - All 8 FM Algorithms (`0..=7`) and 3-bit Operator 1 self-feedback (`0..=7`)
//! - Global LFO (`$22`: 8 rates, 4 AMS depths, 8 PMS depths) and stereo L/R pan (`$B4..$B6`)
//! - Channel 3 Special/Extended 4-operator independent frequencies & CSM mode (`$27` bits `7..6`)

use crate::tables::{
    calc_keycode, eg_rate_inc, eval_sine_14bit, DETUNE_TABLE, LFO_AMS_SHIFT, LFO_PERIOD_SAMPLES,
    LFO_PM_TABLE, REG_SLOT_TO_OP,
};

/// Maximum 10-bit EG attenuation value representing full silence (`-96 dB`).
pub const EG_SILENCE: u16 = 0x3FF;

/// Envelope Generator state machine phase.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EgState {
    /// Silent / inactive (`eg_level == 1023`).
    Off,
    /// Exponential attack ramp (`eg_level -> 0`).
    Attack,
    /// Linear dB decay from `0` toward Sustain Level (`SL`).
    Decay1,
    /// Linear dB secondary decay / sustain ramp (`D2R`).
    Decay2,
    /// Key-off release ramp (`RR`) to `1023`.
    Release,
}

/// State and parameters of a single OPN FM operator (S1..S4).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FmOperator {
    // Register parameters
    /// 3-bit signed Detune (`DT1`, `$30..$3F` bits `6..4`).
    pub dt: u8,
    /// 4-bit Frequency Multiple (`MUL`, `$30..$3F` bits `3..0`: `0` = `0.5x`, `1..15` = `1x..15x`).
    pub mul: u8,
    /// 7-bit Total Level attenuation (`TL`, `$40..$4F` bits `6..0`, `0.75 dB/step`).
    pub tl: u8,
    /// 2-bit Key Scale Rate (`KS`/`RS`, `$50..$5F` bits `7..6`).
    pub ks: u8,
    /// 5-bit Attack Rate (`AR`, `$50..$5F` bits `4..0`).
    pub ar: u8,
    /// 1-bit LFO Amplitude Modulation enable (`AM-ON`, `$60..$6F` bit 7).
    pub am: bool,
    /// 5-bit Decay 1 Rate (`D1R`, `$60..$6F` bits `4..0`).
    pub d1r: u8,
    /// 5-bit Decay 2 / Sustain Rate (`D2R`, `$70..$7F` bits `4..0`).
    pub d2r: u8,
    /// 4-bit Sustain Level (`D1L`/`SL`, `$80..$8F` bits `7..4`, `15` -> `31 * 3 dB`).
    pub sl: u8,
    /// 4-bit Release Rate (`RR`, `$80..$8F` bits `3..0`).
    pub rr: u8,
    /// 4-bit SSG-EG control (`$90..$9F` bits `3..0`: enable, attack, alt, hold).
    pub ssg_eg: u8,

    // Runtime oscillator & envelope state
    /// 20-bit phase accumulator (`0..=0xF_FFFF`; top 10 bits index the sine LUT).
    pub phase: u32,
    /// Current Envelope Generator phase.
    pub eg_state: EgState,
    /// Current 10-bit EG attenuation (`0` = loudest, `1023` = silence).
    pub eg_level: u16,
    /// Register `$28` key-on latch.
    pub key_on: bool,
    /// Transient CSM Timer-A key-on latch (Ch3 only).
    pub csm_key_on: bool,
    /// SSG-EG runtime inversion toggle (flipped on alternate cycle boundaries).
    pub ssg_inverted: bool,
    /// SSG-EG runtime hold latch (freezes envelope after first cycle when HOLD=1).
    pub ssg_holding: bool,
    /// Previous two 14-bit signed outputs (used by OP1 self-feedback).
    pub prev_out: [i16; 2],
}

impl Default for FmOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl FmOperator {
    /// Construct a silent operator in power-on reset state.
    pub const fn new() -> Self {
        Self {
            dt: 0,
            mul: 0,
            tl: 0,
            ks: 0,
            ar: 0,
            am: false,
            d1r: 0,
            d2r: 0,
            sl: 0,
            rr: 0,
            ssg_eg: 0,
            phase: 0,
            eg_state: EgState::Off,
            eg_level: EG_SILENCE,
            key_on: false,
            csm_key_on: false,
            ssg_inverted: false,
            ssg_holding: false,
            prev_out: [0, 0],
        }
    }

    /// Sustain Level attenuation target in 10-bit EG units (`SL = 15` maps to `31 << 5 = 992`).
    #[inline]
    pub const fn sl_target(&self) -> u16 {
        let s = if self.sl == 15 { 31 } else { self.sl };
        (s as u16) << 5
    }

    #[inline]
    const fn eff_rate(base_5bit: u8, rks: u8) -> u8 {
        if base_5bit == 0 {
            0
        } else {
            let v = base_5bit * 2 + rks;
            if v > 63 {
                63
            } else {
                v
            }
        }
    }

    /// Trigger key-on transition (resets phase & SSG-EG polarity and starts Attack).
    pub fn trigger_key_on(&mut self, keycode: u8) {
        self.phase = 0;
        self.ssg_inverted = false;
        self.ssg_holding = false;
        let rks = keycode >> (3 - (self.ks & 0x03));
        let eff_ar = Self::eff_rate(self.ar, rks);
        if eff_ar >= 62 {
            self.eg_level = 0;
            self.eg_state = if self.sl == 0 {
                EgState::Decay2
            } else {
                EgState::Decay1
            };
        } else {
            self.eg_state = EgState::Attack;
        }
    }

    /// Trigger key-off transition (resolves any active SSG-EG inversion and enters Release).
    pub fn trigger_key_off(&mut self) {
        if self.eg_state == EgState::Off || self.eg_state == EgState::Release {
            return;
        }
        if (self.ssg_eg & 0x08) != 0 {
            let inv = self.ssg_inverted ^ ((self.ssg_eg & 0x04) != 0);
            if inv && self.eg_state != EgState::Attack {
                self.eg_level = 0x200u16.wrapping_sub(self.eg_level) & 0x3FF;
            }
            self.ssg_inverted = false;
            self.ssg_holding = false;
        }
        self.eg_state = EgState::Release;
    }

    /// Advance this operator's 20-bit Phase Generator by one FM sample.
    #[inline]
    pub fn step_phase(&mut self, fnum: u16, block: u8, keycode: u8, lfo_pm_delta: i32) {
        // Apply LFO PM modulation to 12-bit shifted F-Number (`fnum << 1`).
        let fnum_mod = (i32::from(fnum & 0x7FF) << 1)
            .saturating_add(lfo_pm_delta)
            .clamp(0, 0xFFF) as u32;
        let base_inc = (fnum_mod << u32::from(block & 0x07)) >> 2;

        // Apply 3-bit signed Detune (`DT1`) in 17-bit wrapping arithmetic.
        let dt_mag =
            u32::from(DETUNE_TABLE[usize::from(self.dt & 0x03)][usize::from(keycode & 31)]);
        let detuned = if (self.dt & 0x04) != 0 {
            base_inc.wrapping_sub(dt_mag) & 0x1_FFFF
        } else {
            base_inc.wrapping_add(dt_mag) & 0x1_FFFF
        };

        // Apply 4-bit Multiple (`0` = 0.5x, `1..=15` = 1x..15x).
        let phase_inc = if self.mul == 0 {
            detuned >> 1
        } else {
            detuned.wrapping_mul(u32::from(self.mul))
        };
        self.phase = self.phase.wrapping_add(phase_inc) & 0xF_FFFF;
    }

    /// Advance this operator's 10-bit Envelope Generator by one EG tick (1/3 FM sample rate).
    pub fn step_eg(&mut self, keycode: u8, eg_counter: u32) {
        let ssg_enabled = (self.ssg_eg & 0x08) != 0;
        if ssg_enabled && self.ssg_holding {
            return;
        }

        let rks = keycode >> (3 - (self.ks & 0x03));

        match self.eg_state {
            EgState::Off => {
                self.eg_level = EG_SILENCE;
            }
            EgState::Attack => {
                let eff = Self::eff_rate(self.ar, rks);
                if eff >= 62 {
                    self.eg_level = 0;
                    self.eg_state = if self.sl == 0 {
                        EgState::Decay2
                    } else {
                        EgState::Decay1
                    };
                } else {
                    let inc = eg_rate_inc(eff, eg_counter);
                    if inc > 0 {
                        let delta = ((!i32::from(self.eg_level)) * i32::from(inc)) >> 4;
                        self.eg_level = (i32::from(self.eg_level) + delta).max(0) as u16;
                        if self.eg_level == 0 {
                            self.eg_state = if self.sl == 0 {
                                EgState::Decay2
                            } else {
                                EgState::Decay1
                            };
                        }
                    }
                }
            }
            EgState::Decay1 => {
                let sl_target = self.sl_target();
                if self.eg_level >= sl_target {
                    self.eg_state = EgState::Decay2;
                } else {
                    let eff = Self::eff_rate(self.d1r, rks);
                    let mut inc = eg_rate_inc(eff, eg_counter);
                    if ssg_enabled {
                        inc <<= 2;
                    }
                    self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
                    if self.eg_level >= sl_target {
                        self.eg_state = EgState::Decay2;
                    }
                    if ssg_enabled && self.eg_level >= 0x200 {
                        self.handle_ssg_boundary(rks);
                    }
                }
            }
            EgState::Decay2 => {
                let eff = Self::eff_rate(self.d2r, rks);
                let mut inc = eg_rate_inc(eff, eg_counter);
                if ssg_enabled {
                    inc <<= 2;
                }
                self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
                if ssg_enabled && self.eg_level >= 0x200 {
                    self.handle_ssg_boundary(rks);
                }
            }
            EgState::Release => {
                let rr5 = (self.rr << 1) | 1;
                let eff = Self::eff_rate(rr5, rks);
                let mut inc = eg_rate_inc(eff, eg_counter);
                if ssg_enabled {
                    inc <<= 2;
                }
                self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
                if self.eg_level >= EG_SILENCE {
                    self.eg_level = EG_SILENCE;
                    self.eg_state = EgState::Off;
                }
            }
        }
    }

    fn handle_ssg_boundary(&mut self, rks: u8) {
        let att = (self.ssg_eg & 0x04) != 0;
        let alt = (self.ssg_eg & 0x02) != 0;
        let hold = (self.ssg_eg & 0x01) != 0;

        if hold {
            self.ssg_holding = true;
            if alt {
                self.ssg_inverted = true;
            }
            let final_high = att ^ alt;
            self.eg_level = if final_high { 0x200 } else { EG_SILENCE };
            return;
        }

        if alt {
            self.ssg_inverted = !self.ssg_inverted;
        } else {
            // Non-alternating SSG-EG repeat resets operator phase to 0.
            self.phase = 0;
        }

        let next_rising = self.ssg_inverted ^ att;
        if next_rising {
            self.eg_level = 0;
            self.eg_state = if self.sl == 0 {
                EgState::Decay2
            } else {
                EgState::Decay1
            };
        } else {
            let eff_ar = Self::eff_rate(self.ar, rks);
            if eff_ar >= 62 {
                self.eg_level = 0;
                self.eg_state = if self.sl == 0 {
                    EgState::Decay2
                } else {
                    EgState::Decay1
                };
            } else {
                self.eg_level = 0x200;
                self.eg_state = EgState::Attack;
            }
        }
    }

    /// Effective 10-bit EG attenuation after applying active SSG-EG inversion (`0..=1023`).
    #[inline]
    pub const fn effective_eg_level(&self) -> u16 {
        let ssg_enabled = (self.ssg_eg & 0x08) != 0;
        if ssg_enabled && matches!(self.eg_state, EgState::Decay1 | EgState::Decay2) {
            let inv = self.ssg_inverted ^ ((self.ssg_eg & 0x04) != 0);
            if inv {
                0x200u16.wrapping_sub(self.eg_level) & 0x3FF
            } else {
                self.eg_level
            }
        } else {
            self.eg_level
        }
    }

    /// Evaluate 14-bit signed operator output (`-8168..=+8168`) given phase modulation and LFO AM.
    #[inline]
    pub fn evaluate(&self, phase_mod_10: i32, lfo_am_atten: u16) -> i32 {
        let eg = self.effective_eg_level();
        let tl_eg = u16::from(self.tl) << 3; // 0.75 dB = 8 EG units
        let am_eg = if self.am { lfo_am_atten } else { 0 };
        let total_atten = u32::from(eg) + u32::from(tl_eg) + u32::from(am_eg);
        if total_atten >= u32::from(EG_SILENCE) {
            return 0;
        }
        let phase_10 = (self.phase >> 10).wrapping_add(phase_mod_10 as u32);
        eval_sine_14bit(phase_10, total_atten)
    }
}

/// State and parameters of a single 4-operator OPN FM channel.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FmChannel {
    /// Four operators in logical order `[S1/OP1, S2/OP2, S3/OP3, S4/OP4]`.
    pub ops: [FmOperator; 4],
    /// 11-bit F-Number (`0..=2047`).
    pub fnum: u16,
    /// 3-bit octave Block (`0..=7`).
    pub block: u8,
    /// Pending `$A4..$A6` high-byte latch committed on `$A0..$A2` write.
    pub fnum_hi_latch: u8,
    /// 3-bit Operator 1 self-feedback (`$B0..$B2` bits `5..3`).
    pub feedback: u8,
    /// 3-bit FM Algorithm (`$B0..$B2` bits `2..0`: `0..=7`).
    pub algorithm: u8,
    /// Left stereo output enable (`$B4..$B6` bit 7; default `true`).
    pub pan_left: bool,
    /// Right stereo output enable (`$B4..$B6` bit 6; default `true`).
    pub pan_right: bool,
    /// 2-bit LFO Amplitude Modulation Sensitivity (`$B4..$B6` bits `5..4`).
    pub ams: u8,
    /// 3-bit LFO Phase Modulation Sensitivity (`$B4..$B6` bits `2..0`).
    pub pms: u8,
    /// Most recently computed channel output sample (before panning/DAC).
    pub last_output: i32,
}

impl Default for FmChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl FmChannel {
    /// Construct a channel in power-on reset state (stereo L+R enabled, silent).
    pub const fn new() -> Self {
        Self {
            ops: [FmOperator::new(); 4],
            fnum: 0,
            block: 0,
            fnum_hi_latch: 0,
            feedback: 0,
            algorithm: 0,
            pan_left: true,
            pan_right: true,
            ams: 0,
            pms: 0,
            last_output: 0,
        }
    }
}

/// Complete 6-channel Yamaha OPN 4-Operator FM synthesis engine.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FmEngine {
    /// Six 4-operator FM channels (`0..3` on Port 0, `3..6` on Port 1).
    pub channels: [FmChannel; 6],
    /// Channel 3 (`channels[2]`) mode (`$27` bits `7..6`: `0` = normal, `1`/`3` = extended, `2` = CSM).
    pub ch3_mode: u8,
    /// Channel 3 extended per-operator 11-bit F-Numbers for `[OP1 ($A9), OP2 ($AA), OP3 ($A8)]`.
    /// (OP4 uses `channels[2].fnum` from `$A2/$A6`.)
    pub ch3_op_fnum: [u16; 3],
    /// Channel 3 extended per-operator 3-bit Blocks for `[OP1 ($AD), OP2 ($AE), OP3 ($AC)]`.
    pub ch3_op_block: [u8; 3],
    /// Pending `$AC..$AE` high-byte latches for `[OP1, OP2, OP3]`.
    pub ch3_hi_latch: [u8; 3],
    /// True when CSM Timer-A pulse is active for the current FM sample.
    pub csm_pulse_active: bool,

    /// Global LFO enable (`$22` bit 3).
    pub lfo_enable: bool,
    /// Global LFO frequency selector (`$22` bits `2..0`: `0..=7`).
    pub lfo_freq: u8,
    /// Sample counter dividing FM samples to LFO steps.
    pub lfo_sub_counter: u8,
    /// 7-bit global LFO phase (`0..=127`).
    pub lfo_counter: u8,

    /// 3-sample EG prescaler (`0..3`: EG steps once every 3 FM samples).
    pub eg_prescaler: u8,
    /// Global EG clock counter incremented once every 3 FM samples.
    pub eg_counter: u32,
}

impl Default for FmEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl FmEngine {
    /// Construct a new FM engine in power-on reset state.
    pub const fn new() -> Self {
        Self {
            channels: [FmChannel::new(); 6],
            ch3_mode: 0,
            ch3_op_fnum: [0; 3],
            ch3_op_block: [0; 3],
            ch3_hi_latch: [0; 3],
            csm_pulse_active: false,
            lfo_enable: false,
            lfo_freq: 0,
            lfo_sub_counter: 0,
            lfo_counter: 0,
            eg_prescaler: 0,
            eg_counter: 0,
        }
    }

    /// Reset all FM channels, LFO, Ch3 extended mode, and EG clocks.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Write global LFO register `$22` (YM2608 & YM2612).
    pub fn write_lfo(&mut self, val: u8) {
        self.lfo_enable = (val & 0x08) != 0;
        self.lfo_freq = val & 0x07;
        if !self.lfo_enable {
            self.lfo_counter = 0;
            self.lfo_sub_counter = 0;
        }
    }

    /// Update Channel 3 mode (`$27` bits `7..6`).
    pub fn set_ch3_mode(&mut self, mode: u8) {
        self.ch3_mode = mode & 0x03;
    }

    /// Trigger a transient CSM Timer-A key-on pulse across all 4 operators of Channel 3 (`channels[2]`).
    pub fn trigger_csm_pulse(&mut self) {
        if self.ch3_mode != 2 {
            return;
        }
        self.csm_pulse_active = true;
        for op_idx in 0..4 {
            let (fnum, block) = self.op_freq(2, op_idx);
            let kc = calc_keycode(block, fnum);
            let op = &mut self.channels[2].ops[op_idx];
            if !op.key_on {
                op.csm_key_on = true;
                op.trigger_key_on(kc);
            }
        }
    }

    /// Write Key-On / Key-Off register `$28` for channel `ch` (`0..6`) with 4-bit `op_mask` (`S4..S1`).
    pub fn write_key_on(&mut self, ch: usize, op_mask: u8) {
        if ch >= 6 {
            return;
        }
        for op_idx in 0..4 {
            let new_key = (op_mask & (1 << op_idx)) != 0;
            let (fnum, block) = self.op_freq(ch, op_idx);
            let kc = calc_keycode(block, fnum);
            let op = &mut self.channels[ch].ops[op_idx];
            let was_active = op.key_on || op.csm_key_on;
            op.key_on = new_key;
            let now_active = op.key_on || op.csm_key_on;
            if now_active && !was_active {
                op.trigger_key_on(kc);
            } else if !now_active && was_active {
                op.trigger_key_off();
            }
        }
    }

    /// Write an FM operator or channel register (`$30..=$B6`) on `port` (`0` = Ch `0..3`, `1` = Ch `3..6`).
    ///
    /// `allow_pan_lfo` is `true` for YM2608/YM2610/YM2612 and `false` for YM2203 (which ignores `$B4..$B6`).
    pub fn write_port_reg(&mut self, port: usize, reg: u8, val: u8, allow_pan_lfo: bool) {
        self.write_port_reg_masked(port, reg, val, allow_pan_lfo, 0x3F);
    }

    /// Write an FM operator or channel register (`$30..=$B6`) on `port`, ignoring channel slots
    /// whose bit is `0` in `channel_mask` (e.g. `0b0011_0110` for YM2610 slots `[1, 2, 4, 5]`).
    pub fn write_port_reg_masked(
        &mut self,
        port: usize,
        reg: u8,
        val: u8,
        allow_pan_lfo: bool,
        channel_mask: u8,
    ) {
        let base_ch = port * 3;
        match reg {
            0x30..=0x9F => {
                let ch_off = usize::from(reg & 0x03);
                if ch_off >= 3 {
                    return;
                }
                let ch = base_ch + ch_off;
                if (channel_mask & (1u8 << ch)) == 0 {
                    return;
                }
                let op_idx = REG_SLOT_TO_OP[usize::from((reg >> 2) & 0x03)];
                let op = &mut self.channels[ch].ops[op_idx];
                match reg & 0xF0 {
                    0x30 => {
                        op.dt = (val >> 4) & 0x07;
                        op.mul = val & 0x0F;
                    }
                    0x40 => {
                        op.tl = val & 0x7F;
                    }
                    0x50 => {
                        op.ks = (val >> 6) & 0x03;
                        op.ar = val & 0x1F;
                    }
                    0x60 => {
                        op.am = (val & 0x80) != 0;
                        op.d1r = val & 0x1F;
                    }
                    0x70 => {
                        op.d2r = val & 0x1F;
                    }
                    0x80 => {
                        op.sl = (val >> 4) & 0x0F;
                        op.rr = val & 0x0F;
                    }
                    0x90 => {
                        op.ssg_eg = val & 0x0F;
                    }
                    _ => {}
                }
            }
            0xA0..=0xA2 => {
                let ch = base_ch + usize::from(reg - 0xA0);
                if (channel_mask & (1u8 << ch)) == 0 {
                    return;
                }
                let hi = self.channels[ch].fnum_hi_latch;
                self.channels[ch].block = (hi >> 3) & 0x07;
                self.channels[ch].fnum = (u16::from(hi & 0x07) << 8) | u16::from(val);
            }
            0xA4..=0xA6 => {
                let ch = base_ch + usize::from(reg - 0xA4);
                if (channel_mask & (1u8 << ch)) == 0 {
                    return;
                }
                self.channels[ch].fnum_hi_latch = val & 0x3F;
            }
            // Channel 3 / YM2610 Port 0 Ch2 (internal slot 2) Special Mode frequency registers:
            // $A8/$AC -> OP3 (idx 2), $A9/$AD -> OP1 (idx 0), $AA/$AE -> OP2 (idx 1).
            0xA8..=0xAA if port == 0 && (channel_mask & (1u8 << 2)) != 0 => {
                let slot = match reg {
                    0xA9 => 0, // OP1
                    0xAA => 1, // OP2
                    _ => 2,    // $A8 -> OP3
                };
                let hi = self.ch3_hi_latch[slot];
                self.ch3_op_block[slot] = (hi >> 3) & 0x07;
                self.ch3_op_fnum[slot] = (u16::from(hi & 0x07) << 8) | u16::from(val);
            }
            0xAC..=0xAE if port == 0 && (channel_mask & (1u8 << 2)) != 0 => {
                let slot = match reg {
                    0xAD => 0, // OP1
                    0xAE => 1, // OP2
                    _ => 2,    // $AC -> OP3
                };
                self.ch3_hi_latch[slot] = val & 0x3F;
            }
            0xB0..=0xB2 => {
                let ch = base_ch + usize::from(reg - 0xB0);
                if (channel_mask & (1u8 << ch)) == 0 {
                    return;
                }
                self.channels[ch].feedback = (val >> 3) & 0x07;
                self.channels[ch].algorithm = val & 0x07;
            }
            0xB4..=0xB6 if allow_pan_lfo => {
                let ch = base_ch + usize::from(reg - 0xB4);
                if (channel_mask & (1u8 << ch)) == 0 {
                    return;
                }
                self.channels[ch].pan_left = (val & 0x80) != 0;
                self.channels[ch].pan_right = (val & 0x40) != 0;
                self.channels[ch].ams = (val >> 4) & 0x03;
                self.channels[ch].pms = val & 0x07;
            }
            _ => {}
        }
    }

    /// Resolve effective `(fnum, block)` for channel `ch` and operator `op_idx` (`0..4`).
    #[inline]
    pub const fn op_freq(&self, ch: usize, op_idx: usize) -> (u16, u8) {
        if ch == 2 && self.ch3_mode != 0 && op_idx < 3 {
            (self.ch3_op_fnum[op_idx], self.ch3_op_block[op_idx])
        } else {
            (self.channels[ch].fnum, self.channels[ch].block)
        }
    }

    /// Current LFO AM base attenuation (`0..=126` in 10-bit EG units; `0` when LFO disabled).
    #[inline]
    const fn lfo_am_raw(&self) -> u16 {
        if !self.lfo_enable {
            return 0;
        }
        let c = self.lfo_counter as u16;
        if c < 64 {
            c << 1
        } else {
            (127 - c) << 1
        }
    }

    /// Compute signed LFO PM delta for `fnum << 1` given channel `pms` (`0..=7`).
    #[inline]
    fn lfo_pm_delta(&self, fnum: u16, pms: u8) -> i32 {
        if !self.lfo_enable || pms == 0 {
            return 0;
        }
        let step = (self.lfo_counter >> 2) & 0x1F;
        let q = (step & 0x07) as usize;
        let idx = if (step & 0x08) != 0 { 7 - q } else { q };
        let mult = i32::from(LFO_PM_TABLE[usize::from(pms & 0x07)][idx]);
        // `fnum << 1` is 12-bit; `mult` is in units of `1/512`, so `((fnum << 1) * mult) >> 9 == (fnum * mult) >> 8`.
        let mag = (i32::from(fnum & 0x7FF) * mult) >> 8;
        if (step & 0x10) != 0 {
            -mag
        } else {
            mag
        }
    }

    /// Advance the FM engine by one internal FM sample and return mixed stereo `(left, right)`.
    ///
    /// - `active_channels`: `3` for YM2203 or YM2608 (`SCH=0`), `6` for YM2608 (`SCH=1`) / YM2612.
    /// - `stereo_pan`: `false` for mono YM2203, `true` for stereo YM2608/YM2612.
    /// - `ym2612_dac`: `Some((dac_enable, dac_sample_14bit, ladder_effect))` for YM2612, `None` otherwise.
    pub fn step_sample(
        &mut self,
        active_channels: usize,
        stereo_pan: bool,
        ym2612_dac: Option<(bool, i32, bool)>,
    ) -> (i32, i32) {
        let mask = (1u8 << active_channels.min(6)) - 1;
        self.step_sample_masked(mask, stereo_pan, ym2612_dac)
    }

    /// Advance the FM engine by one internal FM sample using an explicit 6-bit `channel_mask`
    /// (`0b00_0111` for 3-ch, `0b11_1111` for 6-ch, `0b11_0110` for YM2610 slots `[1, 2, 4, 5]`).
    ///
    /// Disabled slots are never stepped or mixed and always clear `last_output = 0`.
    pub fn step_sample_masked(
        &mut self,
        channel_mask: u8,
        stereo_pan: bool,
        ym2612_dac: Option<(bool, i32, bool)>,
    ) -> (i32, i32) {
        // 1. Advance global LFO (when enabled)
        if self.lfo_enable {
            self.lfo_sub_counter = self.lfo_sub_counter.wrapping_add(1);
            let period = LFO_PERIOD_SAMPLES[usize::from(self.lfo_freq & 0x07)];
            if self.lfo_sub_counter >= period {
                self.lfo_sub_counter = 0;
                self.lfo_counter = (self.lfo_counter + 1) & 0x7F;
            }
        }

        // 2. Advance EG clock (ticks once every 3 FM samples)
        self.eg_prescaler += 1;
        let tick_eg = if self.eg_prescaler >= 3 {
            self.eg_prescaler = 0;
            self.eg_counter = self.eg_counter.wrapping_add(1);
            true
        } else {
            false
        };
        let eg_counter = self.eg_counter;
        let am_raw = self.lfo_am_raw();

        let mut mix_l: i32 = 0;
        let mut mix_r: i32 = 0;

        for ch in 0..6 {
            if (channel_mask & (1u8 << ch)) == 0 {
                self.channels[ch].last_output = 0;
                continue;
            }
            let ams = self.channels[ch].ams;
            let pms = self.channels[ch].pms;
            let am_atten = if stereo_pan {
                am_raw >> LFO_AMS_SHIFT[usize::from(ams & 0x03)]
            } else {
                0
            };

            // Precompute per-operator frequencies (needed for Ch3 extended mode)
            let mut op_fnums = [0u16; 4];
            let mut op_blocks = [0u8; 4];
            for op_idx in 0..4 {
                let (f, b) = self.op_freq(ch, op_idx);
                op_fnums[op_idx] = f;
                op_blocks[op_idx] = b;
            }

            // Advance PG & EG for all 4 operators
            for op_idx in 0..4 {
                let fnum = op_fnums[op_idx];
                let block = op_blocks[op_idx];
                let kc = calc_keycode(block, fnum);
                let pm_delta = if stereo_pan {
                    self.lfo_pm_delta(fnum, pms)
                } else {
                    0
                };
                let op = &mut self.channels[ch].ops[op_idx];
                op.step_phase(fnum, block, kc, pm_delta);
                if tick_eg {
                    op.step_eg(kc, eg_counter);
                }
            }

            // Evaluate 4-operator FM algorithm topology
            let fb = self.channels[ch].feedback;
            let alg = self.channels[ch].algorithm;

            let fb_mod = if fb == 0 {
                0i32
            } else {
                let sum = i32::from(self.channels[ch].ops[0].prev_out[0])
                    + i32::from(self.channels[ch].ops[0].prev_out[1]);
                sum >> (10 - fb)
            };

            let o1 = self.channels[ch].ops[0].evaluate(fb_mod, am_atten);
            self.channels[ch].ops[0].prev_out[1] = self.channels[ch].ops[0].prev_out[0];
            self.channels[ch].ops[0].prev_out[0] = o1 as i16;

            let ch_fm_out = match alg & 0x07 {
                0 => {
                    // S1(fb) -> S2 -> S3 -> S4 -> OUT
                    let o2 = self.channels[ch].ops[1].evaluate(o1 >> 1, am_atten);
                    let o3 = self.channels[ch].ops[2].evaluate(o2 >> 1, am_atten);
                    self.channels[ch].ops[3].evaluate(o3 >> 1, am_atten)
                }
                1 => {
                    // (S1(fb) + S2) -> S3 -> S4 -> OUT
                    let o2 = self.channels[ch].ops[1].evaluate(0, am_atten);
                    let o3 = self.channels[ch].ops[2].evaluate((o1 + o2) >> 1, am_atten);
                    self.channels[ch].ops[3].evaluate(o3 >> 1, am_atten)
                }
                2 => {
                    // (S1(fb) + (S2 -> S3)) -> S4 -> OUT
                    let o2 = self.channels[ch].ops[1].evaluate(0, am_atten);
                    let o3 = self.channels[ch].ops[2].evaluate(o2 >> 1, am_atten);
                    self.channels[ch].ops[3].evaluate((o1 + o3) >> 1, am_atten)
                }
                3 => {
                    // ((S1(fb) -> S2) + S3) -> S4 -> OUT
                    let o2 = self.channels[ch].ops[1].evaluate(o1 >> 1, am_atten);
                    let o3 = self.channels[ch].ops[2].evaluate(0, am_atten);
                    self.channels[ch].ops[3].evaluate((o2 + o3) >> 1, am_atten)
                }
                4 => {
                    // (S1(fb) -> S2) + (S3 -> S4) -> OUT
                    let o2 = self.channels[ch].ops[1].evaluate(o1 >> 1, am_atten);
                    let o3 = self.channels[ch].ops[2].evaluate(0, am_atten);
                    let o4 = self.channels[ch].ops[3].evaluate(o3 >> 1, am_atten);
                    o2 + o4
                }
                5 => {
                    // S1(fb) -> (S2 + S3 + S4) -> OUT
                    let o2 = self.channels[ch].ops[1].evaluate(o1 >> 1, am_atten);
                    let o3 = self.channels[ch].ops[2].evaluate(o1 >> 1, am_atten);
                    let o4 = self.channels[ch].ops[3].evaluate(o1 >> 1, am_atten);
                    o2 + o3 + o4
                }
                6 => {
                    // (S1(fb) -> S2) + S3 + S4 -> OUT
                    let o2 = self.channels[ch].ops[1].evaluate(o1 >> 1, am_atten);
                    let o3 = self.channels[ch].ops[2].evaluate(0, am_atten);
                    let o4 = self.channels[ch].ops[3].evaluate(0, am_atten);
                    o2 + o3 + o4
                }
                _ => {
                    // Alg 7: S1(fb) + S2 + S3 + S4 -> OUT
                    let o2 = self.channels[ch].ops[1].evaluate(0, am_atten);
                    let o3 = self.channels[ch].ops[2].evaluate(0, am_atten);
                    let o4 = self.channels[ch].ops[3].evaluate(0, am_atten);
                    o1 + o2 + o3 + o4
                }
            };

            let ch_out = if let Some((dac_enable, dac_sample, ladder)) = ym2612_dac {
                let raw = if ch == 5 && dac_enable {
                    dac_sample
                } else {
                    ch_fm_out
                };
                // YM2612 saturates per-channel output to 14-bit signed, then outputs via 9-bit DAC.
                let clamped = raw.clamp(-8192, 8191);
                let q9 = clamped >> 5;
                if ladder {
                    // Discrete YM2612 DAC crossover step nonlinearity.
                    let shifted = if q9 >= 0 { q9 + 4 } else { q9 - 3 };
                    shifted << 5
                } else {
                    q9 << 5
                }
            } else {
                // YM2203 / YM2608 external floating-point DAC keeps generous 15-bit headroom.
                ch_fm_out.clamp(-16_384, 16_383)
            };

            self.channels[ch].last_output = ch_out;

            if stereo_pan {
                if self.channels[ch].pan_left {
                    mix_l += ch_out;
                } else if let Some((_, _, true)) = ym2612_dac {
                    // Muted channel on discrete YM2612 still exhibits positive crossover bias.
                    mix_l += 4 << 5;
                }
                if self.channels[ch].pan_right {
                    mix_r += ch_out;
                } else if let Some((_, _, true)) = ym2612_dac {
                    mix_r += 4 << 5;
                }
            } else {
                mix_l += ch_out;
                mix_r += ch_out;
            }
        }

        // 3. End transient CSM pulse after operators have had their key-on sample.
        if self.csm_pulse_active {
            self.csm_pulse_active = false;
            for op_idx in 0..4 {
                let op = &mut self.channels[2].ops[op_idx];
                if op.csm_key_on {
                    op.csm_key_on = false;
                    if !op.key_on {
                        op.trigger_key_off();
                    }
                }
            }
        }

        (mix_l, mix_r)
    }
}
