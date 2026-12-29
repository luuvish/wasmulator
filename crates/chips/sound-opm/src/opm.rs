// SPDX-License-Identifier: MIT
//! Clean-room Yamaha YM2151 (OPM) 8-channel 4-operator FM synthesizer core.
//!
//! Pure integer fixed-point synthesis (`#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn`,
//! zero heap allocations in hot loops):
//! - 8 channels × 4 operators (`M1`, `C1`, `M2`, `C2`), all 8 FM algorithms (`CON = 0..=7`),
//!   `M1` self-feedback (`FL = 0..=7`), and stereo `RL` output enable (`$20..$27` bits `7..6`).
//! - OPM pitch model: Key Code (`KC`, `$28..$2F`), 6-bit Key Fraction (`KF`, `$30..$37`),
//!   fine detune `DT1` (`0..=7`), coarse detune `DT2` (`0..=3`: `0, 600, 781, 950` cents),
//!   and frequency multiplier `MUL` (`0.5×, 1×..15×`).
//! - 10-bit Envelope Generator (`AR`, `D1R`, `D2R`, `RR`, `D1L`, `KS`, `TL`), `$08` Key-On/Off
//!   with 4-operator slot mask (`M1/C1/M2/C2`), and `CSM` mode.
//! - Global LFO (`$01` reset, `$18` `LFRQ`, `$19` `AMD`/`PMD`, `$1B` 4 waveforms + `CT1`/`CT2`
//!   pins, `$38..$3F` `PMS`/`AMS`, `$A0..$BF` per-operator `AMS-EN`).
//! - 17-bit LFSR Noise generator (`$0F` `NE` + 5-bit `NFRQ`) replacing Channel 7 `C2`.
//! - Dual hardware timers: Timer A (10-bit `$10/$11`), Timer B (8-bit `$12`), Control `$14`,
//!   status register (`BUSY`, `Timer A`, `Timer B`), and `irq_active()` / `ct1_ct2()`.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::tables::{
    atten_to_linear_14bit, eg_rate_inc, eval_sine_14bit, kc_to_ksc, DETUNE_TABLE, DT2_FINE_OFFSET,
    KC_NOTE_TO_SEMITONE, OPM_PHASE_INC_OCT7, PMS_SCALE, REG_SLOT_TO_OP,
};
use crate::StateError;

/// Default Sharp X68000 YM2151 master clock frequency (`4.000 MHz`).
pub const YM2151_X68K_CLOCK_HZ: u32 = 4_000_000;

/// Standard arcade YM2151 master clock frequency (`3.579545 MHz`, where `KC = 0x4A` = `440 Hz`).
pub const YM2151_ARCADE_CLOCK_HZ: u32 = 3_579_545;

/// Master clocks per internal YM2151 FM output sample (`8 channels × 4 operators × 2 = 64`).
pub const OPM_CLOCKS_PER_SAMPLE: u32 = 64;

/// Internal X68000 YM2151 sample rate (`4,000,000 / 64 = 62,500 Hz`).
pub const YM2151_X68K_SAMPLE_RATE_HZ: u32 = YM2151_X68K_CLOCK_HZ / OPM_CLOCKS_PER_SAMPLE;

/// Number of FM channels on the Yamaha YM2151.
pub const OPM_CHANNEL_COUNT: usize = 8;

/// Maximum 10-bit EG attenuation representing full silence (`-96 dB`).
pub const EG_SILENCE: u16 = 0x3FF;

/// Status register bit 0: Timer A overflow flag.
pub const STATUS_TIMER_A: u8 = 0x01;
/// Status register bit 1: Timer B overflow flag.
pub const STATUS_TIMER_B: u8 = 0x02;
/// Status register bit 7: Chip write busy flag.
pub const STATUS_BUSY: u8 = 0x80;

/// Fixed binary snapshot size in bytes for [`Ym2151::to_bytes`] / [`Ym2151::from_bytes`].
pub const YM2151_STATE_BYTES: usize = 932;

const STATE_MAGIC: [u8; 4] = *b"OPM1";
const STATE_VERSION: u8 = 1;
const MAX_PITCH_FINE: i32 = 8 * 768 - 1;

/// Envelope Generator state machine phase.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EgState {
    /// Silent / inactive (`eg_level == 1023`).
    Off,
    /// Exponential attack ramp (`eg_level -> 0`).
    Attack,
    /// Linear dB primary decay from `0` toward `D1L` sustain level.
    Decay1,
    /// Linear dB secondary decay / sustain ramp (`D2R`).
    Decay2,
    /// Key-off release ramp (`RR`) toward `1023`.
    Release,
}

impl EgState {
    #[inline]
    const fn to_u8(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Attack => 1,
            Self::Decay1 => 2,
            Self::Decay2 => 3,
            Self::Release => 4,
        }
    }

    #[inline]
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Off),
            1 => Some(Self::Attack),
            2 => Some(Self::Decay1),
            3 => Some(Self::Decay2),
            4 => Some(Self::Release),
            _ => None,
        }
    }
}

/// Global LFO waveform selected via register `$1B` bits `1..0`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LfoWaveform {
    /// `00`: Sawtooth wave.
    Sawtooth = 0,
    /// `01`: Square wave.
    Square = 1,
    /// `10`: Triangle wave.
    Triangle = 2,
    /// `11`: Pseudo-random noise (sample-and-hold per LFO step).
    Noise = 3,
}

impl LfoWaveform {
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x03 {
            0 => Self::Sawtooth,
            1 => Self::Square,
            2 => Self::Triangle,
            _ => Self::Noise,
        }
    }

    #[inline]
    const fn to_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Sawtooth),
            1 => Some(Self::Square),
            2 => Some(Self::Triangle),
            3 => Some(Self::Noise),
            _ => None,
        }
    }
}

/// State and register parameters of a single YM2151 FM operator (`M1`, `C1`, `M2`, or `C2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OpmOperator {
    /// 3-bit fine detune (`DT1`, `$40..$5F` bits `6..4`: `0..=7`).
    pub dt1: u8,
    /// 4-bit frequency multiplier (`MUL`, `$40..$5F` bits `3..0`: `0` = `0.5×`, `1..=15` = `1×..15×`).
    pub mul: u8,
    /// 7-bit Total Level attenuation (`TL`, `$60..$7F` bits `6..0`, `0.75 dB/step`).
    pub tl: u8,
    /// 2-bit Key Scale rate scaling (`KS`, `$80..$9F` bits `7..6`).
    pub ks: u8,
    /// 5-bit Attack Rate (`AR`, `$80..$9F` bits `4..0`).
    pub ar: u8,
    /// 1-bit LFO Amplitude Modulation enable (`AMS-EN`, `$A0..$BF` bit 7).
    pub ams_en: bool,
    /// 5-bit Decay 1 Rate (`D1R`, `$A0..$BF` bits `4..0`).
    pub d1r: u8,
    /// 2-bit coarse detune (`DT2`, `$C0..$DF` bits `7..6`: `0, 600, 781, 950` cents).
    pub dt2: u8,
    /// 5-bit Decay 2 / Sustain Rate (`D2R`, `$C0..$DF` bits `4..0`).
    pub d2r: u8,
    /// 4-bit Decay 1 / Sustain Level (`D1L`, `$E0..$FF` bits `7..4`, `15` -> `31 * 3 dB`).
    pub d1l: u8,
    /// 4-bit Release Rate (`RR`, `$E0..$FF` bits `3..0`).
    pub rr: u8,

    /// 20-bit phase accumulator (`0..=0xF_FFFF`; top 10 bits index sine table).
    pub phase: u32,
    /// Current Envelope Generator phase.
    pub eg_state: EgState,
    /// Current 10-bit EG attenuation (`0` = loudest, `1023` = silence).
    pub eg_level: u16,
    /// Register `$08` Key-On latch.
    pub key_on: bool,
    /// Transient CSM Timer-A Key-On latch.
    pub csm_key_on: bool,
    /// Previous two 14-bit signed outputs (used for `M1` self-feedback).
    pub prev_out: [i16; 2],
}

impl Default for OpmOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl OpmOperator {
    /// Construct a silent operator in power-on reset state.
    pub const fn new() -> Self {
        Self {
            dt1: 0,
            mul: 0,
            tl: 0,
            ks: 0,
            ar: 0,
            ams_en: false,
            d1r: 0,
            dt2: 0,
            d2r: 0,
            d1l: 0,
            rr: 0,
            phase: 0,
            eg_state: EgState::Off,
            eg_level: EG_SILENCE,
            key_on: false,
            csm_key_on: false,
            prev_out: [0, 0],
        }
    }

    /// Decay 1 / Sustain Level attenuation target in 10-bit EG units (`D1L = 15` -> `31 << 5 = 992`).
    #[inline]
    pub const fn d1l_target(&self) -> u16 {
        let s = if self.d1l == 15 { 31 } else { self.d1l };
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

    /// Trigger Key-On transition (resets phase accumulator to 0 and starts Attack).
    pub fn trigger_key_on(&mut self, ksc: u8) {
        self.phase = 0;
        let rks = ksc >> (3 - (self.ks & 0x03));
        let eff_ar = Self::eff_rate(self.ar, rks);
        if eff_ar >= 62 {
            self.eg_level = 0;
            self.eg_state = if self.d1l == 0 {
                EgState::Decay2
            } else {
                EgState::Decay1
            };
        } else {
            self.eg_state = EgState::Attack;
        }
    }

    /// Trigger Key-Off transition (enters Release if currently active).
    pub fn trigger_key_off(&mut self) {
        if self.eg_state == EgState::Off || self.eg_state == EgState::Release {
            return;
        }
        self.eg_state = EgState::Release;
    }

    /// Compute this operator's 20-bit phase increment per FM sample for `(base_pitch_fine, ksc, pm_fine)`.
    #[inline]
    pub fn calc_phase_inc(&self, base_pitch_fine: i32, ksc: u8, pm_fine: i32) -> u32 {
        let total_pitch =
            (base_pitch_fine + DT2_FINE_OFFSET[usize::from(self.dt2 & 0x03)] + pm_fine)
                .clamp(0, MAX_PITCH_FINE);
        let eff_oct = (total_pitch / 768) as u32;
        let eff_fine = (total_pitch % 768) as usize;
        let base_inc = OPM_PHASE_INC_OCT7[eff_fine] >> (7 - eff_oct);

        let dt_mag = u32::from(DETUNE_TABLE[usize::from(self.dt1 & 0x03)][usize::from(ksc & 31)]);
        let detuned = if (self.dt1 & 0x04) != 0 {
            base_inc.wrapping_sub(dt_mag) & 0x1_FFFF
        } else {
            base_inc.wrapping_add(dt_mag) & 0x1_FFFF
        };

        if self.mul == 0 {
            detuned >> 1
        } else {
            detuned.wrapping_mul(u32::from(self.mul))
        }
    }

    /// Advance this operator's 20-bit phase accumulator by one FM sample.
    #[inline]
    pub fn step_phase(&mut self, base_pitch_fine: i32, ksc: u8, pm_fine: i32) {
        let phase_inc = self.calc_phase_inc(base_pitch_fine, ksc, pm_fine);
        self.phase = self.phase.wrapping_add(phase_inc) & 0xF_FFFF;
    }

    /// Advance this operator's 10-bit Envelope Generator by one EG tick (1/3 FM sample rate).
    pub fn step_eg(&mut self, ksc: u8, eg_counter: u32) {
        let rks = ksc >> (3 - (self.ks & 0x03));

        match self.eg_state {
            EgState::Off => {
                self.eg_level = EG_SILENCE;
            }
            EgState::Attack => {
                let eff = Self::eff_rate(self.ar, rks);
                if eff >= 62 {
                    self.eg_level = 0;
                    self.eg_state = if self.d1l == 0 {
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
                            self.eg_state = if self.d1l == 0 {
                                EgState::Decay2
                            } else {
                                EgState::Decay1
                            };
                        }
                    }
                }
            }
            EgState::Decay1 => {
                let target = self.d1l_target();
                if self.eg_level >= target {
                    self.eg_state = EgState::Decay2;
                } else {
                    let eff = Self::eff_rate(self.d1r, rks);
                    let inc = eg_rate_inc(eff, eg_counter);
                    self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
                    if self.eg_level >= target {
                        self.eg_state = EgState::Decay2;
                    }
                }
            }
            EgState::Decay2 => {
                let eff = Self::eff_rate(self.d2r, rks);
                let inc = eg_rate_inc(eff, eg_counter);
                self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
            }
            EgState::Release => {
                let rr5 = (self.rr << 1) | 1;
                let eff = Self::eff_rate(rr5, rks);
                let inc = eg_rate_inc(eff, eg_counter);
                self.eg_level = self.eg_level.saturating_add(inc).min(EG_SILENCE);
                if self.eg_level >= EG_SILENCE {
                    self.eg_level = EG_SILENCE;
                    self.eg_state = EgState::Off;
                }
            }
        }
    }

    /// Compute total 10-bit attenuation including `TL` and LFO AM (when `ams_en` is set).
    #[inline]
    pub const fn total_atten(&self, lfo_am_atten: u16) -> u32 {
        let tl_eg = (self.tl as u32) << 3;
        let am_eg = if self.ams_en { lfo_am_atten as u32 } else { 0 };
        (self.eg_level as u32) + tl_eg + am_eg
    }

    /// Evaluate 14-bit signed sine output (`-8168..=+8168`) given phase modulation and LFO AM.
    #[inline]
    pub fn evaluate(&self, phase_mod_10: i32, lfo_am_atten: u16) -> i32 {
        let atten = self.total_atten(lfo_am_atten);
        if atten >= u32::from(EG_SILENCE) {
            return 0;
        }
        let phase_10 = (self.phase >> 10).wrapping_add(phase_mod_10 as u32);
        eval_sine_14bit(phase_10, atten)
    }

    /// Evaluate 14-bit signed white-noise output (for Channel 7 `C2` when `$0F` `NE = 1`).
    #[inline]
    pub fn evaluate_noise(&self, lfsr_bit: bool, lfo_am_atten: u16) -> i32 {
        let atten = self.total_atten(lfo_am_atten);
        let mag = atten_to_linear_14bit(atten);
        if lfsr_bit {
            mag
        } else {
            -mag
        }
    }
}

/// State and parameters of one YM2151 4-operator FM channel.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OpmChannel {
    /// Four operators in logical algorithm order: `[M1 (0), C1 (1), M2 (2), C2 (3)]`.
    pub ops: [OpmOperator; 4],
    /// 7-bit Key Code (`KC`, `$28..$2F`: bits `6..4` = octave `0..=7`, bits `3..0` = note code).
    pub kc: u8,
    /// 6-bit Key Fraction (`KF`, `$30..$37` bits `7..2`: `0..=63`, `1/64` semitone/step).
    pub kf: u8,
    /// 3-bit `M1` self-feedback (`FL`, `$20..$27` bits `5..3`: `0..=7`).
    pub feedback: u8,
    /// 3-bit FM algorithm (`CON`, `$20..$27` bits `2..0`: `0..=7`).
    pub algorithm: u8,
    /// Left channel output enable (`$20..$27` bit 6 = `L`).
    pub pan_left: bool,
    /// Right channel output enable (`$20..$27` bit 7 = `R`).
    pub pan_right: bool,
    /// 3-bit LFO Phase Modulation Sensitivity (`PMS`, `$38..$3F` bits `6..4`: `0..=7`).
    pub pms: u8,
    /// 2-bit LFO Amplitude Modulation Sensitivity (`AMS`, `$38..$3F` bits `1..0`: `0..=3`).
    pub ams: u8,
    /// Most recently evaluated channel output before stereo routing.
    pub last_output: i32,
}

impl Default for OpmChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl OpmChannel {
    /// Construct a channel in hardware power-on reset state (all registers cleared to `0`).
    pub const fn new() -> Self {
        Self {
            ops: [OpmOperator::new(); 4],
            kc: 0,
            kf: 0,
            feedback: 0,
            algorithm: 0,
            pan_left: false,
            pan_right: false,
            pms: 0,
            ams: 0,
            last_output: 0,
        }
    }

    /// Compute the 5-bit Key Scale Code (`0..=31`) for this channel's `KC`.
    #[inline]
    pub const fn ksc(&self) -> u8 {
        kc_to_ksc(self.kc)
    }

    /// Compute base fine pitch in `1/64`-semitone units (`0..=6143`) from `(KC, KF)`.
    #[inline]
    pub const fn base_pitch_fine(&self) -> i32 {
        let oct = ((self.kc >> 4) & 0x07) as i32;
        let semitone = KC_NOTE_TO_SEMITONE[(self.kc & 0x0F) as usize] as i32;
        oct * 768 + semitone * 64 + (self.kf as i32)
    }
}

/// Complete deterministic SaveState snapshot of [`Ym2151`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OpmSnapshot {
    pub clock_hz: u32,
    pub addr_latch: u8,
    pub test_reg: u8,
    pub lfo_reset: bool,
    pub lfo_freq: u8,
    pub lfo_amd: u8,
    pub lfo_pmd: u8,
    pub lfo_waveform: LfoWaveform,
    pub ct_pins: u8,
    pub lfo_accum: u32,
    pub lfo_phase: u8,
    pub lfo_lfsr: u32,
    pub lfo_noise_latch: u8,
    pub noise_enable: bool,
    pub noise_freq: u8,
    pub noise_lfsr: u32,
    pub noise_counter: u32,
    pub timer_a_latch: u16,
    pub timer_a_counter: u16,
    pub timer_a_load: bool,
    pub timer_a_irq_en: bool,
    pub timer_b_latch: u8,
    pub timer_b_counter: u8,
    pub timer_b_prescaler: u8,
    pub timer_b_load: bool,
    pub timer_b_irq_en: bool,
    pub csm_mode: bool,
    pub csm_pulse_active: bool,
    pub status_flags: u8,
    pub busy_cycles: u32,
    pub eg_prescaler: u8,
    pub eg_counter: u32,
    pub clock_accum: u32,
    pub last_stereo: (i16, i16),
    pub channels: [OpmChannel; OPM_CHANNEL_COUNT],
}

/// Clean-room Yamaha YM2151 (OPM) 8-channel 4-operator FM synthesizer.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ym2151 {
    clock_hz: u32,
    addr_latch: u8,
    test_reg: u8,

    /// Register `$01` bit 1: LFO Reset (`true` holds LFO counter at 0).
    lfo_reset: bool,
    /// Register `$18`: 8-bit LFO frequency (`LFRQ`).
    lfo_freq: u8,
    /// Register `$19` (bit 7 = 0): 7-bit Amplitude Modulation Depth (`AMD`, `0..=127`).
    lfo_amd: u8,
    /// Register `$19` (bit 7 = 1): 7-bit Phase Modulation Depth (`PMD`, `0..=127`).
    lfo_pmd: u8,
    /// Register `$1B` bits `1..0`: LFO waveform (`Sawtooth`, `Square`, `Triangle`, `Noise`).
    lfo_waveform: LfoWaveform,
    /// Register `$1B` bits `7..6` shifted down to bits `1..0` (`bit 1 = CT1 / $1B.7`, `bit 0 = CT2 / $1B.6`).
    ct_pins: u8,
    /// 30-bit LFO phase accumulator (`top 8 bits = lfo_phase`).
    lfo_accum: u32,
    /// Current 8-bit LFO phase step (`0..=255`).
    lfo_phase: u8,
    /// Dedicated 17-bit LFSR for LFO Noise waveform (`W = 3`).
    lfo_lfsr: u32,
    /// Latched 8-bit random sample for LFO Noise waveform.
    lfo_noise_latch: u8,

    /// Register `$0F` bit 7: Noise Enable (`NE`, replaces Ch7 `C2`).
    noise_enable: bool,
    /// Register `$0F` bits `4..0`: 5-bit Noise Frequency (`NFRQ`, `0..=31`).
    noise_freq: u8,
    /// 17-bit white-noise LFSR (`x^17 + x^14 + 1`).
    noise_lfsr: u32,
    /// Fractional noise step counter (advances by `2` per FM sample against `32 - NFRQ`).
    noise_counter: u32,

    /// Timer A 10-bit reload preset (`$10`/`$11`, `0..=1023`).
    timer_a_latch: u16,
    /// Timer A active 10-bit up-counter (overflows every `1024 - CLKA` FM samples).
    timer_a_counter: u16,
    /// Timer A running (`$14` bit 0).
    timer_a_load: bool,
    /// Timer A IRQ / status flag enable (`$14` bit 2).
    timer_a_irq_en: bool,

    /// Timer B 8-bit reload preset (`$12`, `0..=255`).
    timer_b_latch: u8,
    /// Timer B active 8-bit up-counter (overflows every `16 * (256 - CLKB)` FM samples).
    timer_b_counter: u8,
    /// Timer B 4-bit prescaler (`0..16` FM samples per Timer B tick).
    timer_b_prescaler: u8,
    /// Timer B running (`$14` bit 1).
    timer_b_load: bool,
    /// Timer B IRQ / status flag enable (`$14` bit 3).
    timer_b_irq_en: bool,

    /// Register `$14` bit 7: Composite Sine-wave Mode (`CSM`).
    csm_mode: bool,
    /// True while a 1-sample CSM Timer-A Key-On pulse is active.
    csm_pulse_active: bool,

    /// Latched timer overflow status flags (`bit 0 = Timer A`, `bit 1 = Timer B`).
    status_flags: u8,
    /// Remaining master clocks that `STATUS_BUSY` (bit 7) stays asserted after a data write.
    busy_cycles: u32,

    /// 3-sample EG prescaler (`0..3`: EG steps once every 3 FM samples).
    eg_prescaler: u8,
    /// Global EG clock counter.
    eg_counter: u32,

    /// Master clock remainder when stepping via [`Ym2151::step_cycles`].
    clock_accum: u32,
    /// Most recently generated stereo 16-bit sample `(L, R)`.
    last_stereo: (i16, i16),

    /// Eight 4-operator FM channels (`0..8`).
    channels: [OpmChannel; OPM_CHANNEL_COUNT],
}

impl Default for Ym2151 {
    fn default() -> Self {
        Self::new_x68k()
    }
}

impl Ym2151 {
    /// Construct a new YM2151 clocked at `clock_hz` (e.g. `4_000_000` Hz for X68000 or
    /// `3_579_545` Hz for standard arcade boards).
    pub const fn new(clock_hz: u32) -> Self {
        let hz = if clock_hz == 0 { 1 } else { clock_hz };
        Self {
            clock_hz: hz,
            addr_latch: 0,
            test_reg: 0,
            lfo_reset: false,
            lfo_freq: 0,
            lfo_amd: 0,
            lfo_pmd: 0,
            lfo_waveform: LfoWaveform::Sawtooth,
            ct_pins: 0,
            lfo_accum: 0,
            lfo_phase: 0,
            lfo_lfsr: 0x0001_5A37,
            lfo_noise_latch: 0,
            noise_enable: false,
            noise_freq: 0,
            noise_lfsr: 0x0000_0001,
            noise_counter: 0,
            timer_a_latch: 0,
            timer_a_counter: 0,
            timer_a_load: false,
            timer_a_irq_en: false,
            timer_b_latch: 0,
            timer_b_counter: 0,
            timer_b_prescaler: 0,
            timer_b_load: false,
            timer_b_irq_en: false,
            csm_mode: false,
            csm_pulse_active: false,
            status_flags: 0,
            busy_cycles: 0,
            eg_prescaler: 0,
            eg_counter: 0,
            clock_accum: 0,
            last_stereo: (0, 0),
            channels: [OpmChannel::new(); OPM_CHANNEL_COUNT],
        }
    }

    /// Construct a new YM2151 configured for the Sharp X68000 (`4.000 MHz` -> `62,500 Hz`).
    #[inline]
    pub const fn new_x68k() -> Self {
        Self::new(YM2151_X68K_CLOCK_HZ)
    }

    /// Reset all registers, channels, LFO, noise LFSR, timers, and status flags to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new(self.clock_hz);
    }

    /// Return the configured master input clock frequency in Hz.
    #[inline]
    pub const fn clock_hz(&self) -> u32 {
        self.clock_hz
    }

    /// Return the internal native audio sample rate in Hz (`clock_hz / 64`).
    #[inline]
    pub fn sample_rate_hz(&self) -> f64 {
        f64::from(self.clock_hz) / f64::from(OPM_CLOCKS_PER_SAMPLE)
    }

    /// Latch the active YM2151 register address (X68000 `$E90001`).
    #[inline]
    pub fn write_address(&mut self, addr: u8) {
        self.addr_latch = addr;
    }

    /// Write data to the currently latched register address (X68000 `$E90003`).
    ///
    /// Asserts `STATUS_BUSY` for one FM sample (`64` master clocks) per hardware specification;
    /// writes are always applied cleanly so batch initialization without polling never loses data.
    pub fn write_data(&mut self, val: u8) {
        self.busy_cycles = OPM_CLOCKS_PER_SAMPLE;
        let reg = self.addr_latch;
        match reg {
            0x01 => {
                self.test_reg = val;
                self.lfo_reset = (val & 0x02) != 0;
                if self.lfo_reset {
                    self.lfo_accum = 0;
                    self.lfo_phase = 0;
                }
            }
            0x08 => {
                self.write_key_on(val);
            }
            0x0F => {
                self.noise_enable = (val & 0x80) != 0;
                self.noise_freq = val & 0x1F;
            }
            0x10 => {
                self.timer_a_latch = (self.timer_a_latch & 0x0003) | (u16::from(val) << 2);
            }
            0x11 => {
                self.timer_a_latch = (self.timer_a_latch & 0x03FC) | u16::from(val & 0x03);
            }
            0x12 => {
                self.timer_b_latch = val;
            }
            0x14 => {
                self.write_timer_control(val);
            }
            0x18 => {
                self.lfo_freq = val;
            }
            0x19 => {
                if (val & 0x80) != 0 {
                    self.lfo_pmd = val & 0x7F;
                } else {
                    self.lfo_amd = val & 0x7F;
                }
            }
            0x1B => {
                self.ct_pins = (val >> 6) & 0x03;
                self.lfo_waveform = LfoWaveform::from_bits(val);
            }
            0x20..=0x27 => {
                let ch = usize::from(reg & 0x07);
                self.channels[ch].pan_right = (val & 0x80) != 0;
                self.channels[ch].pan_left = (val & 0x40) != 0;
                self.channels[ch].feedback = (val >> 3) & 0x07;
                self.channels[ch].algorithm = val & 0x07;
            }
            0x28..=0x2F => {
                let ch = usize::from(reg & 0x07);
                self.channels[ch].kc = val & 0x7F;
            }
            0x30..=0x37 => {
                let ch = usize::from(reg & 0x07);
                self.channels[ch].kf = (val >> 2) & 0x3F;
            }
            0x38..=0x3F => {
                let ch = usize::from(reg & 0x07);
                self.channels[ch].pms = (val >> 4) & 0x07;
                self.channels[ch].ams = val & 0x03;
            }
            0x40..=0xFF => {
                let ch = usize::from(reg & 0x07);
                let slot_group = usize::from((reg >> 3) & 0x03);
                let op_idx = REG_SLOT_TO_OP[slot_group];
                let op = &mut self.channels[ch].ops[op_idx];
                match reg & 0xE0 {
                    0x40 => {
                        op.dt1 = (val >> 4) & 0x07;
                        op.mul = val & 0x0F;
                    }
                    0x60 => {
                        op.tl = val & 0x7F;
                    }
                    0x80 => {
                        op.ks = (val >> 6) & 0x03;
                        op.ar = val & 0x1F;
                    }
                    0xA0 => {
                        op.ams_en = (val & 0x80) != 0;
                        op.d1r = val & 0x1F;
                    }
                    0xC0 => {
                        op.dt2 = (val >> 6) & 0x03;
                        op.d2r = val & 0x1F;
                    }
                    0xE0 => {
                        op.d1l = (val >> 4) & 0x0F;
                        op.rr = val & 0x0F;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    /// Convenience helper to write register `reg` with `val`.
    #[inline]
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        self.write_address(reg);
        self.write_data(val);
    }

    fn write_key_on(&mut self, val: u8) {
        let ch = usize::from(val & 0x07);
        let op_mask = (val >> 3) & 0x0F; // bit 0=M1, 1=C1, 2=M2, 3=C2
        let ksc = self.channels[ch].ksc();
        for op_idx in 0..4 {
            let new_key = (op_mask & (1 << op_idx)) != 0;
            let op = &mut self.channels[ch].ops[op_idx];
            let was_active = op.key_on || op.csm_key_on;
            op.key_on = new_key;
            let now_active = op.key_on || op.csm_key_on;
            if now_active && !was_active {
                op.trigger_key_on(ksc);
            } else if !now_active && was_active {
                op.trigger_key_off();
            }
        }
    }

    fn write_timer_control(&mut self, val: u8) {
        self.csm_mode = (val & 0x80) != 0;

        if (val & 0x10) != 0 {
            self.status_flags &= !STATUS_TIMER_A;
        }
        if (val & 0x20) != 0 {
            self.status_flags &= !STATUS_TIMER_B;
        }

        self.timer_a_irq_en = (val & 0x04) != 0;
        self.timer_b_irq_en = (val & 0x08) != 0;

        let new_load_a = (val & 0x01) != 0;
        if new_load_a && !self.timer_a_load {
            self.timer_a_counter = self.timer_a_latch;
        }
        self.timer_a_load = new_load_a;

        let new_load_b = (val & 0x02) != 0;
        if new_load_b && !self.timer_b_load {
            self.timer_b_counter = self.timer_b_latch;
            self.timer_b_prescaler = 0;
        }
        self.timer_b_load = new_load_b;
    }

    /// Read YM2151 status register (X68000 `$E90003` read):
    /// - Bit 7 (`0x80`): `BUSY`
    /// - Bit 1 (`0x02`): Timer B overflow flag
    /// - Bit 0 (`0x01`): Timer A overflow flag
    #[inline]
    pub const fn read_status(&self) -> u8 {
        let busy = if self.busy_cycles > 0 { STATUS_BUSY } else { 0 };
        busy | (self.status_flags & (STATUS_TIMER_A | STATUS_TIMER_B))
    }

    /// Return `true` while the chip write-busy flag (`STATUS_BUSY`) is asserted.
    #[inline]
    pub const fn is_busy(&self) -> bool {
        self.busy_cycles > 0
    }

    /// Return `true` when the YM2151 `/IRQ` output line is active (Timer A or Timer B flag set).
    #[inline]
    pub const fn irq_active(&self) -> bool {
        (self.status_flags & (STATUS_TIMER_A | STATUS_TIMER_B)) != 0
    }

    /// Alias for [`Ym2151::irq_active`] matching `sound-opn` / `sound-opl4` conventions.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.irq_active()
    }

    /// Return external control output pins `[CT1, CT2]` from register `$1B` bits `7..6`.
    ///
    /// - Bit 1 (`0x02`): `$1B` bit 7 (`CT1` in Yamaha YM2151 Application Manual)
    /// - Bit 0 (`0x01`): `$1B` bit 6 (`CT2` in Yamaha YM2151 Application Manual)
    #[inline]
    pub const fn ct1_ct2(&self) -> u8 {
        self.ct_pins & 0x03
    }

    /// Return the state of the `CT1` output pin (`$1B` bit 7).
    #[inline]
    pub const fn ct1(&self) -> bool {
        (self.ct_pins & 0x02) != 0
    }

    /// Return the state of the `CT2` output pin (`$1B` bit 6).
    #[inline]
    pub const fn ct2(&self) -> bool {
        (self.ct_pins & 0x01) != 0
    }

    /// Inspect all 8 FM channels.
    #[inline]
    pub const fn channels(&self) -> &[OpmChannel; OPM_CHANNEL_COUNT] {
        &self.channels
    }

    /// Inspect a single FM channel (`0..8`).
    #[inline]
    pub const fn channel(&self, ch: usize) -> &OpmChannel {
        &self.channels[ch]
    }

    /// Inspect current LFO state `(lfo_freq, amd, pmd, waveform, lfo_phase, lfo_reset)`.
    #[inline]
    pub const fn lfo_state(&self) -> (u8, u8, u8, LfoWaveform, u8, bool) {
        (
            self.lfo_freq,
            self.lfo_amd,
            self.lfo_pmd,
            self.lfo_waveform,
            self.lfo_phase,
            self.lfo_reset,
        )
    }

    /// Inspect current noise generator state `(noise_enable, noise_freq)`.
    #[inline]
    pub const fn noise_state(&self) -> (bool, u8) {
        (self.noise_enable, self.noise_freq)
    }

    /// Return most recent generated stereo 16-bit output `(L, R)` without advancing clocks.
    #[inline]
    pub const fn last_stereo_i16(&self) -> (i16, i16) {
        self.last_stereo
    }

    /// Return most recent generated stereo `f32` output `(L, R)` in `[-1.0, 1.0]`.
    #[inline]
    pub fn last_stereo_f32(&self) -> (f32, f32) {
        (
            f32::from(self.last_stereo.0) * (1.0 / 32_768.0),
            f32::from(self.last_stereo.1) * (1.0 / 32_768.0),
        )
    }

    #[inline]
    fn step_lfsr(lfsr: &mut u32) -> bool {
        let val = if *lfsr == 0 { 1 } else { *lfsr };
        let out = (val & 1) != 0;
        let feedback = (val ^ (val >> 3)) & 1;
        *lfsr = ((val >> 1) | (feedback << 16)) & 0x1_FFFF;
        out
    }

    fn step_lfo(&mut self) -> (u16, i32) {
        if self.lfo_reset {
            self.lfo_accum = 0;
            self.lfo_phase = 0;
        } else {
            let prev_phase = self.lfo_phase;
            let inc = (16u32 + u32::from(self.lfo_freq & 0x0F)) << u32::from(self.lfo_freq >> 4);
            self.lfo_accum = self.lfo_accum.wrapping_add(inc) & 0x3FFF_FFFF;
            self.lfo_phase = (self.lfo_accum >> 22) as u8;
            if self.lfo_phase != prev_phase {
                // Sample 8 fresh pseudo-random bits from the LFO LFSR on each LFO step.
                let mut byte = 0u8;
                for _ in 0..8 {
                    byte = (byte << 1) | u8::from(Self::step_lfsr(&mut self.lfo_lfsr));
                }
                self.lfo_noise_latch = byte;
            }
        }

        let p = self.lfo_phase;
        let (am_wave, pm_wave): (u16, i32) = match self.lfo_waveform {
            LfoWaveform::Sawtooth => (u16::from(p), i32::from(p as i8)),
            LfoWaveform::Square => {
                if p < 128 {
                    (0, 127)
                } else {
                    (255, -128)
                }
            }
            LfoWaveform::Triangle => {
                let am = if p < 128 {
                    u16::from(p) << 1
                } else {
                    (u16::from(255 - p) << 1) | 1
                };
                let pi = i32::from(p);
                let pm = if pi < 64 {
                    pi * 2
                } else if pi < 192 {
                    255 - pi * 2
                } else {
                    pi * 2 - 512
                };
                (am, pm)
            }
            LfoWaveform::Noise => (
                u16::from(self.lfo_noise_latch),
                i32::from(self.lfo_noise_latch as i8),
            ),
        };

        let am_base = ((u32::from(am_wave) * u32::from(self.lfo_amd)) >> 7) as u16;
        (am_base, pm_wave)
    }

    #[inline]
    fn lfo_am_for_channel(am_base: u16, ams: u8) -> u16 {
        match ams & 0x03 {
            0 => 0,
            1 => am_base,
            2 => am_base << 1,
            _ => am_base << 2,
        }
    }

    #[inline]
    fn lfo_pm_for_channel(&self, pm_wave: i32, pms: u8) -> i32 {
        let scale = PMS_SCALE[usize::from(pms & 0x07)];
        if scale == 0 || self.lfo_pmd == 0 || pm_wave == 0 {
            return 0;
        }
        let prod = pm_wave * i32::from(self.lfo_pmd) * scale;
        if prod < 0 {
            -((-prod) >> 18)
        } else {
            prod >> 18
        }
    }

    #[inline]
    fn step_noise(&mut self) -> bool {
        let period = 32u32 - u32::from(self.noise_freq & 0x1F);
        self.noise_counter = self.noise_counter.wrapping_add(2);
        while self.noise_counter >= period {
            self.noise_counter -= period;
            let _ = Self::step_lfsr(&mut self.noise_lfsr);
        }
        (self.noise_lfsr & 1) != 0
    }

    fn release_csm_pulse(&mut self) {
        if !self.csm_pulse_active {
            return;
        }
        self.csm_pulse_active = false;
        for ch in &mut self.channels {
            for op in &mut ch.ops {
                if op.csm_key_on {
                    op.csm_key_on = false;
                    if !op.key_on {
                        op.trigger_key_off();
                    }
                }
            }
        }
    }

    fn trigger_csm_pulse(&mut self) {
        self.csm_pulse_active = true;
        for ch in &mut self.channels {
            let ksc = ch.ksc();
            for op in &mut ch.ops {
                if !op.key_on {
                    op.csm_key_on = true;
                    op.trigger_key_on(ksc);
                }
            }
        }
    }

    #[inline]
    fn step_timers(&mut self) {
        if self.timer_a_load {
            self.timer_a_counter += 1;
            if self.timer_a_counter >= 1024 {
                self.timer_a_counter = self.timer_a_latch;
                if self.timer_a_irq_en {
                    self.status_flags |= STATUS_TIMER_A;
                }
                if self.csm_mode {
                    self.trigger_csm_pulse();
                }
            }
        }

        if self.timer_b_load {
            self.timer_b_prescaler += 1;
            if self.timer_b_prescaler >= 16 {
                self.timer_b_prescaler = 0;
                let (next, overflow) = self.timer_b_counter.overflowing_add(1);
                if overflow {
                    self.timer_b_counter = self.timer_b_latch;
                    if self.timer_b_irq_en {
                        self.status_flags |= STATUS_TIMER_B;
                    }
                } else {
                    self.timer_b_counter = next;
                }
            }
        }
    }

    /// Advance the YM2151 by one internal FM sample (`64` master clocks = `62,500 Hz` @ `4 MHz`)
    /// and return stereo 16-bit signed `(left, right)`.
    ///
    /// Zero heap allocations and zero dynamic dispatch in the hot loop.
    pub fn step_sample_i16(&mut self) -> (i16, i16) {
        self.busy_cycles = self.busy_cycles.saturating_sub(OPM_CLOCKS_PER_SAMPLE);
        self.step_sample_core()
    }

    fn step_sample_core(&mut self) -> (i16, i16) {
        // 1. Release previous sample's transient CSM pulse, then tick Timers A & B.
        self.release_csm_pulse();
        self.step_timers();

        // 2. Step Global LFO and Channel 7 white-noise LFSR.
        let (am_base, pm_wave) = self.step_lfo();
        let noise_bit = self.step_noise();

        // 3. Step EG clock (once every 3 FM samples).
        self.eg_prescaler += 1;
        let tick_eg = if self.eg_prescaler >= 3 {
            self.eg_prescaler = 0;
            self.eg_counter = self.eg_counter.wrapping_add(1);
            true
        } else {
            false
        };
        let eg_counter = self.eg_counter;
        let noise_en = self.noise_enable;

        let mut mix_l: i32 = 0;
        let mut mix_r: i32 = 0;

        for ch_idx in 0..OPM_CHANNEL_COUNT {
            let base_pitch = self.channels[ch_idx].base_pitch_fine();
            let ksc = self.channels[ch_idx].ksc();
            let am_atten = Self::lfo_am_for_channel(am_base, self.channels[ch_idx].ams);
            let pm_fine = self.lfo_pm_for_channel(pm_wave, self.channels[ch_idx].pms);

            for op_idx in 0..4 {
                let op = &mut self.channels[ch_idx].ops[op_idx];
                op.step_phase(base_pitch, ksc, pm_fine);
                if tick_eg {
                    op.step_eg(ksc, eg_counter);
                }
            }

            let ch = &mut self.channels[ch_idx];
            let fb = ch.feedback;
            let fb_mod = if fb == 0 {
                0i32
            } else {
                let sum = i32::from(ch.ops[0].prev_out[0]) + i32::from(ch.ops[0].prev_out[1]);
                sum >> (10 - fb)
            };

            let m1 = ch.ops[0].evaluate(fb_mod, am_atten);
            ch.ops[0].prev_out[1] = ch.ops[0].prev_out[0];
            ch.ops[0].prev_out[0] = m1 as i16;

            let use_noise_c2 = noise_en && ch_idx == 7;
            let eval_c2 = |mod_in: i32| -> i32 {
                if use_noise_c2 {
                    ch.ops[3].evaluate_noise(noise_bit, am_atten)
                } else {
                    ch.ops[3].evaluate(mod_in, am_atten)
                }
            };

            let ch_out = match ch.algorithm & 0x07 {
                0 => {
                    // M1(fb) -> C1 -> M2 -> C2 -> OUT
                    let c1 = ch.ops[1].evaluate(m1 >> 1, am_atten);
                    let m2 = ch.ops[2].evaluate(c1 >> 1, am_atten);
                    eval_c2(m2 >> 1)
                }
                1 => {
                    // (M1(fb) + C1) -> M2 -> C2 -> OUT
                    let c1 = ch.ops[1].evaluate(0, am_atten);
                    let m2 = ch.ops[2].evaluate((m1 + c1) >> 1, am_atten);
                    eval_c2(m2 >> 1)
                }
                2 => {
                    // (M1(fb) + (C1 -> M2)) -> C2 -> OUT
                    let c1 = ch.ops[1].evaluate(0, am_atten);
                    let m2 = ch.ops[2].evaluate(c1 >> 1, am_atten);
                    eval_c2((m1 + m2) >> 1)
                }
                3 => {
                    // ((M1(fb) -> C1) + M2) -> C2 -> OUT
                    let c1 = ch.ops[1].evaluate(m1 >> 1, am_atten);
                    let m2 = ch.ops[2].evaluate(0, am_atten);
                    eval_c2((c1 + m2) >> 1)
                }
                4 => {
                    // (M1(fb) -> C1) + (M2 -> C2) -> OUT
                    let c1 = ch.ops[1].evaluate(m1 >> 1, am_atten);
                    let m2 = ch.ops[2].evaluate(0, am_atten);
                    let c2 = eval_c2(m2 >> 1);
                    c1 + c2
                }
                5 => {
                    // M1(fb) -> (C1 + M2 + C2) -> OUT
                    let c1 = ch.ops[1].evaluate(m1 >> 1, am_atten);
                    let m2 = ch.ops[2].evaluate(m1 >> 1, am_atten);
                    let c2 = eval_c2(m1 >> 1);
                    c1 + m2 + c2
                }
                6 => {
                    // (M1(fb) -> C1) + M2 + C2 -> OUT
                    let c1 = ch.ops[1].evaluate(m1 >> 1, am_atten);
                    let m2 = ch.ops[2].evaluate(0, am_atten);
                    let c2 = eval_c2(0);
                    c1 + m2 + c2
                }
                _ => {
                    // Alg 7: M1(fb) + C1 + M2 + C2 -> OUT
                    let c1 = ch.ops[1].evaluate(0, am_atten);
                    let m2 = ch.ops[2].evaluate(0, am_atten);
                    let c2 = eval_c2(0);
                    m1 + c1 + m2 + c2
                }
            };

            let clamped = ch_out.clamp(-32_768, 32_767);
            ch.last_output = clamped;
            if ch.pan_left {
                mix_l += clamped;
            }
            if ch.pan_right {
                mix_r += clamped;
            }
        }

        // Shift right by 1 so all 8 channels at full TL=0 (`8 * 4084 = 32_672`) mix cleanly without clipping.
        let stereo = (
            (mix_l >> 1).clamp(-32_768, 32_767) as i16,
            (mix_r >> 1).clamp(-32_768, 32_767) as i16,
        );
        self.last_stereo = stereo;
        stereo
    }

    /// Advance one internal FM sample and return normalized stereo `(f32, f32)` in `[-1.0, 1.0]`.
    #[inline]
    pub fn step_sample_f32(&mut self) -> (f32, f32) {
        let (l, r) = self.step_sample_i16();
        (
            f32::from(l) * (1.0 / 32_768.0),
            f32::from(r) * (1.0 / 32_768.0),
        )
    }

    /// Alias for [`Ym2151::step_sample_f32`] matching `sound-opn` conventions.
    #[inline]
    pub fn step_sample(&mut self) -> (f32, f32) {
        self.step_sample_f32()
    }

    /// Advance by `master_cycles` of the YM2151 master clock, invoking `on_sample` with
    /// normalized `(f32, f32)` for each generated internal FM sample (`64` clocks/sample).
    pub fn step_cycles<F: FnMut(f32, f32)>(&mut self, master_cycles: u32, mut on_sample: F) {
        self.step_cycles_i16(master_cycles, |l, r| {
            on_sample(
                f32::from(l) * (1.0 / 32_768.0),
                f32::from(r) * (1.0 / 32_768.0),
            );
        });
    }

    /// Advance by `master_cycles` of the YM2151 master clock, invoking `on_sample` with
    /// signed 16-bit `(i16, i16)` for each generated internal FM sample (`64` clocks/sample).
    pub fn step_cycles_i16<F: FnMut(i16, i16)>(&mut self, master_cycles: u32, mut on_sample: F) {
        self.busy_cycles = self.busy_cycles.saturating_sub(master_cycles);
        let total = self.clock_accum.saturating_add(master_cycles);
        let samples = total / OPM_CLOCKS_PER_SAMPLE;
        self.clock_accum = total % OPM_CLOCKS_PER_SAMPLE;
        for _ in 0..samples {
            let (l, r) = self.step_sample_core();
            on_sample(l, r);
        }
    }

    /// Capture a structured deterministic [`OpmSnapshot`].
    pub fn save_snapshot(&self) -> OpmSnapshot {
        OpmSnapshot {
            clock_hz: self.clock_hz,
            addr_latch: self.addr_latch,
            test_reg: self.test_reg,
            lfo_reset: self.lfo_reset,
            lfo_freq: self.lfo_freq,
            lfo_amd: self.lfo_amd,
            lfo_pmd: self.lfo_pmd,
            lfo_waveform: self.lfo_waveform,
            ct_pins: self.ct_pins,
            lfo_accum: self.lfo_accum,
            lfo_phase: self.lfo_phase,
            lfo_lfsr: self.lfo_lfsr,
            lfo_noise_latch: self.lfo_noise_latch,
            noise_enable: self.noise_enable,
            noise_freq: self.noise_freq,
            noise_lfsr: self.noise_lfsr,
            noise_counter: self.noise_counter,
            timer_a_latch: self.timer_a_latch,
            timer_a_counter: self.timer_a_counter,
            timer_a_load: self.timer_a_load,
            timer_a_irq_en: self.timer_a_irq_en,
            timer_b_latch: self.timer_b_latch,
            timer_b_counter: self.timer_b_counter,
            timer_b_prescaler: self.timer_b_prescaler,
            timer_b_load: self.timer_b_load,
            timer_b_irq_en: self.timer_b_irq_en,
            csm_mode: self.csm_mode,
            csm_pulse_active: self.csm_pulse_active,
            status_flags: self.status_flags,
            busy_cycles: self.busy_cycles,
            eg_prescaler: self.eg_prescaler,
            eg_counter: self.eg_counter,
            clock_accum: self.clock_accum,
            last_stereo: self.last_stereo,
            channels: self.channels,
        }
    }

    /// Restore complete YM2151 state bit-exactly from an [`OpmSnapshot`].
    pub fn load_snapshot(&mut self, snap: &OpmSnapshot) {
        self.clock_hz = snap.clock_hz.max(1);
        self.addr_latch = snap.addr_latch;
        self.test_reg = snap.test_reg;
        self.lfo_reset = snap.lfo_reset;
        self.lfo_freq = snap.lfo_freq;
        self.lfo_amd = snap.lfo_amd & 0x7F;
        self.lfo_pmd = snap.lfo_pmd & 0x7F;
        self.lfo_waveform = snap.lfo_waveform;
        self.ct_pins = snap.ct_pins & 0x03;
        self.lfo_accum = snap.lfo_accum & 0x3FFF_FFFF;
        self.lfo_phase = snap.lfo_phase;
        self.lfo_lfsr = if snap.lfo_lfsr == 0 {
            1
        } else {
            snap.lfo_lfsr & 0x1_FFFF
        };
        self.lfo_noise_latch = snap.lfo_noise_latch;
        self.noise_enable = snap.noise_enable;
        self.noise_freq = snap.noise_freq & 0x1F;
        self.noise_lfsr = if snap.noise_lfsr == 0 {
            1
        } else {
            snap.noise_lfsr & 0x1_FFFF
        };
        self.noise_counter = snap.noise_counter;
        self.timer_a_latch = snap.timer_a_latch & 0x03FF;
        self.timer_a_counter = snap.timer_a_counter.min(1024);
        self.timer_a_load = snap.timer_a_load;
        self.timer_a_irq_en = snap.timer_a_irq_en;
        self.timer_b_latch = snap.timer_b_latch;
        self.timer_b_counter = snap.timer_b_counter;
        self.timer_b_prescaler = snap.timer_b_prescaler.min(16);
        self.timer_b_load = snap.timer_b_load;
        self.timer_b_irq_en = snap.timer_b_irq_en;
        self.csm_mode = snap.csm_mode;
        self.csm_pulse_active = snap.csm_pulse_active;
        self.status_flags = snap.status_flags & (STATUS_TIMER_A | STATUS_TIMER_B);
        self.busy_cycles = snap.busy_cycles;
        self.eg_prescaler = snap.eg_prescaler % 3;
        self.eg_counter = snap.eg_counter;
        self.clock_accum = snap.clock_accum % OPM_CLOCKS_PER_SAMPLE;
        self.last_stereo = snap.last_stereo;
        self.channels = snap.channels;
    }

    /// Serialize complete YM2151 state to a deterministic fixed-size little-endian byte array.
    ///
    /// Works in pure `#![no_std]` with zero heap allocation and without requiring `serde`.
    pub fn to_bytes(&self) -> [u8; YM2151_STATE_BYTES] {
        let mut buf = [0u8; YM2151_STATE_BYTES];

        let push_u8 = |b: &mut [u8], p: &mut usize, v: u8| {
            b[*p] = v;
            *p += 1;
        };
        let push_u16 = |b: &mut [u8], p: &mut usize, v: u16| {
            b[*p..*p + 2].copy_from_slice(&v.to_le_bytes());
            *p += 2;
        };
        let push_i16 = |b: &mut [u8], p: &mut usize, v: i16| {
            b[*p..*p + 2].copy_from_slice(&v.to_le_bytes());
            *p += 2;
        };
        let push_u32 = |b: &mut [u8], p: &mut usize, v: u32| {
            b[*p..*p + 4].copy_from_slice(&v.to_le_bytes());
            *p += 4;
        };
        let push_i32 = |b: &mut [u8], p: &mut usize, v: i32| {
            b[*p..*p + 4].copy_from_slice(&v.to_le_bytes());
            *p += 4;
        };

        buf[0..4].copy_from_slice(&STATE_MAGIC);
        let mut pos = 4usize;
        push_u8(&mut buf, &mut pos, STATE_VERSION);

        push_u32(&mut buf, &mut pos, self.clock_hz);
        push_u8(&mut buf, &mut pos, self.addr_latch);
        push_u8(&mut buf, &mut pos, self.test_reg);
        push_u8(&mut buf, &mut pos, u8::from(self.lfo_reset));
        push_u8(&mut buf, &mut pos, self.lfo_freq);
        push_u8(&mut buf, &mut pos, self.lfo_amd);
        push_u8(&mut buf, &mut pos, self.lfo_pmd);
        push_u8(&mut buf, &mut pos, self.lfo_waveform.to_u8());
        push_u8(&mut buf, &mut pos, self.ct_pins);
        push_u32(&mut buf, &mut pos, self.lfo_accum);
        push_u8(&mut buf, &mut pos, self.lfo_phase);
        push_u32(&mut buf, &mut pos, self.lfo_lfsr);
        push_u8(&mut buf, &mut pos, self.lfo_noise_latch);
        push_u8(&mut buf, &mut pos, u8::from(self.noise_enable));
        push_u8(&mut buf, &mut pos, self.noise_freq);
        push_u32(&mut buf, &mut pos, self.noise_lfsr);
        push_u32(&mut buf, &mut pos, self.noise_counter);
        push_u16(&mut buf, &mut pos, self.timer_a_latch);
        push_u16(&mut buf, &mut pos, self.timer_a_counter);
        push_u8(&mut buf, &mut pos, u8::from(self.timer_a_load));
        push_u8(&mut buf, &mut pos, u8::from(self.timer_a_irq_en));
        push_u8(&mut buf, &mut pos, self.timer_b_latch);
        push_u8(&mut buf, &mut pos, self.timer_b_counter);
        push_u8(&mut buf, &mut pos, self.timer_b_prescaler);
        push_u8(&mut buf, &mut pos, u8::from(self.timer_b_load));
        push_u8(&mut buf, &mut pos, u8::from(self.timer_b_irq_en));
        push_u8(&mut buf, &mut pos, u8::from(self.csm_mode));
        push_u8(&mut buf, &mut pos, u8::from(self.csm_pulse_active));
        push_u8(&mut buf, &mut pos, self.status_flags);
        push_u32(&mut buf, &mut pos, self.busy_cycles);
        push_u8(&mut buf, &mut pos, self.eg_prescaler);
        push_u32(&mut buf, &mut pos, self.eg_counter);
        push_u32(&mut buf, &mut pos, self.clock_accum);
        push_i16(&mut buf, &mut pos, self.last_stereo.0);
        push_i16(&mut buf, &mut pos, self.last_stereo.1);

        for ch in &self.channels {
            push_u8(&mut buf, &mut pos, ch.kc);
            push_u8(&mut buf, &mut pos, ch.kf);
            push_u8(&mut buf, &mut pos, ch.feedback);
            push_u8(&mut buf, &mut pos, ch.algorithm);
            push_u8(&mut buf, &mut pos, u8::from(ch.pan_left));
            push_u8(&mut buf, &mut pos, u8::from(ch.pan_right));
            push_u8(&mut buf, &mut pos, ch.pms);
            push_u8(&mut buf, &mut pos, ch.ams);
            push_i32(&mut buf, &mut pos, ch.last_output);
            for op in &ch.ops {
                push_u8(&mut buf, &mut pos, op.dt1);
                push_u8(&mut buf, &mut pos, op.mul);
                push_u8(&mut buf, &mut pos, op.tl);
                push_u8(&mut buf, &mut pos, op.ks);
                push_u8(&mut buf, &mut pos, op.ar);
                push_u8(&mut buf, &mut pos, u8::from(op.ams_en));
                push_u8(&mut buf, &mut pos, op.d1r);
                push_u8(&mut buf, &mut pos, op.dt2);
                push_u8(&mut buf, &mut pos, op.d2r);
                push_u8(&mut buf, &mut pos, op.d1l);
                push_u8(&mut buf, &mut pos, op.rr);
                push_u32(&mut buf, &mut pos, op.phase);
                push_u8(&mut buf, &mut pos, op.eg_state.to_u8());
                push_u16(&mut buf, &mut pos, op.eg_level);
                push_u8(&mut buf, &mut pos, u8::from(op.key_on));
                push_u8(&mut buf, &mut pos, u8::from(op.csm_key_on));
                push_i16(&mut buf, &mut pos, op.prev_out[0]);
                push_i16(&mut buf, &mut pos, op.prev_out[1]);
            }
        }

        debug_assert_eq!(pos, YM2151_STATE_BYTES);
        buf
    }

    /// Deserialize complete YM2151 state from a fixed-size byte array produced by [`Ym2151::to_bytes`].
    pub fn from_bytes(bytes: &[u8; YM2151_STATE_BYTES]) -> Result<Self, StateError> {
        if bytes[0..4] != STATE_MAGIC {
            return Err(StateError::InvalidMagic);
        }
        if bytes[4] != STATE_VERSION {
            return Err(StateError::UnsupportedVersion(bytes[4]));
        }

        let mut pos = 5usize;
        let read_u8 = |b: &[u8], p: &mut usize| -> u8 {
            let v = b[*p];
            *p += 1;
            v
        };
        let read_bool = |b: &[u8], p: &mut usize, name: &'static str| -> Result<bool, StateError> {
            match read_u8(b, p) {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(StateError::CorruptField(name)),
            }
        };
        let read_u16 = |b: &[u8], p: &mut usize| -> u16 {
            let v = u16::from_le_bytes([b[*p], b[*p + 1]]);
            *p += 2;
            v
        };
        let read_i16 = |b: &[u8], p: &mut usize| -> i16 {
            let v = i16::from_le_bytes([b[*p], b[*p + 1]]);
            *p += 2;
            v
        };
        let read_u32 = |b: &[u8], p: &mut usize| -> u32 {
            let v = u32::from_le_bytes([b[*p], b[*p + 1], b[*p + 2], b[*p + 3]]);
            *p += 4;
            v
        };
        let read_i32 = |b: &[u8], p: &mut usize| -> i32 {
            let v = i32::from_le_bytes([b[*p], b[*p + 1], b[*p + 2], b[*p + 3]]);
            *p += 4;
            v
        };

        let clock_hz = read_u32(bytes, &mut pos);
        if clock_hz == 0 {
            return Err(StateError::CorruptField("clock_hz"));
        }
        let addr_latch = read_u8(bytes, &mut pos);
        let test_reg = read_u8(bytes, &mut pos);
        let lfo_reset = read_bool(bytes, &mut pos, "lfo_reset")?;
        let lfo_freq = read_u8(bytes, &mut pos);
        let lfo_amd = read_u8(bytes, &mut pos);
        let lfo_pmd = read_u8(bytes, &mut pos);
        let lfo_waveform = LfoWaveform::from_u8(read_u8(bytes, &mut pos))
            .ok_or(StateError::CorruptField("lfo_waveform"))?;
        let ct_pins = read_u8(bytes, &mut pos);
        let lfo_accum = read_u32(bytes, &mut pos);
        let lfo_phase = read_u8(bytes, &mut pos);
        let lfo_lfsr = read_u32(bytes, &mut pos);
        let lfo_noise_latch = read_u8(bytes, &mut pos);
        let noise_enable = read_bool(bytes, &mut pos, "noise_enable")?;
        let noise_freq = read_u8(bytes, &mut pos);
        let noise_lfsr = read_u32(bytes, &mut pos);
        let noise_counter = read_u32(bytes, &mut pos);
        let timer_a_latch = read_u16(bytes, &mut pos);
        let timer_a_counter = read_u16(bytes, &mut pos);
        let timer_a_load = read_bool(bytes, &mut pos, "timer_a_load")?;
        let timer_a_irq_en = read_bool(bytes, &mut pos, "timer_a_irq_en")?;
        let timer_b_latch = read_u8(bytes, &mut pos);
        let timer_b_counter = read_u8(bytes, &mut pos);
        let timer_b_prescaler = read_u8(bytes, &mut pos);
        let timer_b_load = read_bool(bytes, &mut pos, "timer_b_load")?;
        let timer_b_irq_en = read_bool(bytes, &mut pos, "timer_b_irq_en")?;
        let csm_mode = read_bool(bytes, &mut pos, "csm_mode")?;
        let csm_pulse_active = read_bool(bytes, &mut pos, "csm_pulse_active")?;
        let status_flags = read_u8(bytes, &mut pos);
        let busy_cycles = read_u32(bytes, &mut pos);
        let eg_prescaler = read_u8(bytes, &mut pos);
        let eg_counter = read_u32(bytes, &mut pos);
        let clock_accum = read_u32(bytes, &mut pos);
        let last_l = read_i16(bytes, &mut pos);
        let last_r = read_i16(bytes, &mut pos);

        let mut channels = [OpmChannel::new(); OPM_CHANNEL_COUNT];
        for ch in &mut channels {
            ch.kc = read_u8(bytes, &mut pos) & 0x7F;
            ch.kf = read_u8(bytes, &mut pos) & 0x3F;
            ch.feedback = read_u8(bytes, &mut pos) & 0x07;
            ch.algorithm = read_u8(bytes, &mut pos) & 0x07;
            ch.pan_left = read_bool(bytes, &mut pos, "pan_left")?;
            ch.pan_right = read_bool(bytes, &mut pos, "pan_right")?;
            ch.pms = read_u8(bytes, &mut pos) & 0x07;
            ch.ams = read_u8(bytes, &mut pos) & 0x03;
            ch.last_output = read_i32(bytes, &mut pos);
            for op in &mut ch.ops {
                op.dt1 = read_u8(bytes, &mut pos) & 0x07;
                op.mul = read_u8(bytes, &mut pos) & 0x0F;
                op.tl = read_u8(bytes, &mut pos) & 0x7F;
                op.ks = read_u8(bytes, &mut pos) & 0x03;
                op.ar = read_u8(bytes, &mut pos) & 0x1F;
                op.ams_en = read_bool(bytes, &mut pos, "ams_en")?;
                op.d1r = read_u8(bytes, &mut pos) & 0x1F;
                op.dt2 = read_u8(bytes, &mut pos) & 0x03;
                op.d2r = read_u8(bytes, &mut pos) & 0x1F;
                op.d1l = read_u8(bytes, &mut pos) & 0x0F;
                op.rr = read_u8(bytes, &mut pos) & 0x0F;
                op.phase = read_u32(bytes, &mut pos) & 0xF_FFFF;
                op.eg_state = EgState::from_u8(read_u8(bytes, &mut pos))
                    .ok_or(StateError::CorruptField("eg_state"))?;
                op.eg_level = read_u16(bytes, &mut pos).min(EG_SILENCE);
                op.key_on = read_bool(bytes, &mut pos, "key_on")?;
                op.csm_key_on = read_bool(bytes, &mut pos, "csm_key_on")?;
                op.prev_out[0] = read_i16(bytes, &mut pos);
                op.prev_out[1] = read_i16(bytes, &mut pos);
            }
        }

        debug_assert_eq!(pos, YM2151_STATE_BYTES);

        let mut chip = Self::new(clock_hz);
        chip.load_snapshot(&OpmSnapshot {
            clock_hz,
            addr_latch,
            test_reg,
            lfo_reset,
            lfo_freq,
            lfo_amd,
            lfo_pmd,
            lfo_waveform,
            ct_pins,
            lfo_accum,
            lfo_phase,
            lfo_lfsr,
            lfo_noise_latch,
            noise_enable,
            noise_freq,
            noise_lfsr,
            noise_counter,
            timer_a_latch,
            timer_a_counter,
            timer_a_load,
            timer_a_irq_en,
            timer_b_latch,
            timer_b_counter,
            timer_b_prescaler,
            timer_b_load,
            timer_b_irq_en,
            csm_mode,
            csm_pulse_active,
            status_flags,
            busy_cycles,
            eg_prescaler,
            eg_counter,
            clock_accum,
            last_stereo: (last_l, last_r),
            channels,
        });
        Ok(chip)
    }

    /// Deserialize complete YM2151 state from a dynamically sized slice.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, StateError> {
        let arr: &[u8; YM2151_STATE_BYTES] =
            bytes.try_into().map_err(|_| StateError::InvalidLength {
                expected: YM2151_STATE_BYTES,
                actual: bytes.len(),
            })?;
        Self::from_bytes(arr)
    }

    /// Serialize complete YM2151 state into an owned `Vec<u8>`.
    #[cfg(feature = "alloc")]
    pub fn to_vec(&self) -> Vec<u8> {
        self.to_bytes().to_vec()
    }
}
