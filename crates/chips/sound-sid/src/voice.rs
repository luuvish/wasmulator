// SPDX-License-Identifier: MIT
//! Clean-room MOS 6581 / MOS 8580 SID voice oscillator and ADSR envelope generator.
//!
//! Implements one complete SID voice:
//! - 24-bit phase accumulator (`FREQ_LO`/`FREQ_HI`, 16-bit frequency step)
//! - 12-bit pulse width comparator (`PW_LO`/`PW_HI`)
//! - Triangle (with ring modulation), sawtooth, pulse, and 23-bit maximal-length LFSR noise
//!   (taps 22 & 17, tapped output bits 20/18/14/11/9/5/2/0)
//! - Hard sync, `TEST` bit phase reset + pulse hold + LFSR unlock, and combined-waveform LFSR
//!   lockup writeback
//! - Clean-room MOS 6581 (NMOS) vs MOS 8580 (HMOS-II) combined waveform bitline-contention curves
//! - Authentic 15-bit LFSR ADSR rate counter (16-entry hardware period table) and exponential
//!   decay/release counter (`0xFF/0x5D/0x36/0x1A/0x0E/0x06/0x00` thresholds)

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{reg, SidModel};

/// Initial power-on seed for the 23-bit noise LFSR (all 23 bits set).
pub const SID_NOISE_LFSR_SEED: u32 = 0x007F_FFFF;

/// Bitmask for the 23-bit noise LFSR.
pub const SID_NOISE_LFSR_MASK: u32 = 0x007F_FFFF;

/// Bitmask for the 24-bit voice phase accumulator.
pub const SID_PHASE_MASK: u32 = 0x00FF_FFFF;

/// Phase accumulator MSB mask (bit 23, used for hard sync and ring modulation).
pub const SID_PHASE_MSB_MASK: u32 = 0x0080_0000;

/// Phase accumulator bit 19 mask (rising edge clocks the 23-bit noise LFSR).
pub const SID_PHASE_NOISE_CLK_MASK: u32 = 0x0008_0000;

/// Bitmask of the 8 noise LFSR bits tapped onto the waveform bus (`20, 18, 14, 11, 9, 5, 2, 0`).
pub(crate) const NOISE_TAPPED_BITS_MASK: u32 =
    (1 << 20) | (1 << 18) | (1 << 14) | (1 << 11) | (1 << 9) | (1 << 5) | (1 << 2) | (1 << 0);

/// Floating 12-bit waveform bus hold time on MOS 6581 when `CTRL[7:4]` transitions to `0`
/// (`4,000` Φ2 cycles ≈ 4.1 ms, matching NMOS parasitic capacitance decay).
pub const SID_WAVE_DECAY_6581: u32 = 4_000;

/// Floating 12-bit waveform bus hold time on MOS 8580 when `CTRL[7:4]` transitions to `0`
/// (`165,000` Φ2 cycles ≈ 167 ms, matching HMOS-II capacitance hold used by 8580 digis).
pub const SID_WAVE_DECAY_8580: u32 = 165_000;

/// Initial reset value for the 15-bit ADSR rate-counter LFSR (all 15 bits set).
pub const ADSR_RATE_LFSR_RESET: u16 = 0x7FFF;

/// Exact MOS 6581 / 8580 ADSR rate-counter periods in Φ2 clock cycles for indices `0..=15`.
pub const ADSR_RATE_PERIODS: [u16; 16] = [
    9, 32, 63, 95, 149, 220, 267, 313, 392, 977, 1_954, 3_126, 3_907, 11_720, 19_532, 31_251,
];

/// Advance the 15-bit maximal-length ADSR rate-counter LFSR ($x^{15} + x + 1$) by one Φ2 cycle.
#[inline]
pub(crate) const fn adsr_lfsr15_step(state: u16) -> u16 {
    let feedback = ((state >> 1) ^ state) & 1;
    (state >> 1) | (feedback << 14)
}

/// Advance the 15-bit ADSR LFSR by `steps` cycles (used at compile time to build the target table).
const fn adsr_lfsr15_advance(mut state: u16, mut steps: u16) -> u16 {
    while steps > 0 {
        state = adsr_lfsr15_step(state);
        steps -= 1;
    }
    state
}

/// Build the 16-entry 15-bit LFSR comparator table corresponding to [`ADSR_RATE_PERIODS`].
const fn build_adsr_rate_targets() -> [u16; 16] {
    let mut table = [0u16; 16];
    let mut i = 0usize;
    while i < 16 {
        table[i] = adsr_lfsr15_advance(ADSR_RATE_LFSR_RESET, ADSR_RATE_PERIODS[i]);
        i += 1;
    }
    table
}

/// Precomputed 16-entry 15-bit LFSR comparator target values for [`ADSR_RATE_PERIODS`].
pub const ADSR_RATE_LFSR_TARGETS: [u16; 16] = build_adsr_rate_targets();

/// Authentic MOS 6581 / 8580 exponential decay/release counter threshold breakpoints.
///
/// Whenever the 8-bit envelope counter matches one of these values, the exponential divider period
/// latches to the corresponding entry in [`ADSR_EXPONENTIAL_PERIODS`]:
/// `0xFF -> 1`, `0x5D -> 2`, `0x36 -> 4`, `0x1A -> 8`, `0x0E -> 16`, `0x06 -> 30`, `0x00 -> 1`.
pub const ADSR_EXPONENTIAL_THRESHOLDS: [u8; 7] = [0xFF, 0x5D, 0x36, 0x1A, 0x0E, 0x06, 0x00];

/// Exponential divider periods corresponding to [`ADSR_EXPONENTIAL_THRESHOLDS`].
pub const ADSR_EXPONENTIAL_PERIODS: [u8; 7] = [1, 2, 4, 8, 16, 30, 1];

/// Current phase of a SID voice's ADSR envelope generator.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum EnvelopeState {
    /// Linear ramp upward from current level to `0xFF` at `attack` rate.
    Attack,
    /// Exponential ramp downward from `0xFF` to `sustain_level` at `decay` rate.
    Decay,
    /// Exponential ramp downward to `0x00` at `release` rate (holds at zero once reached).
    #[default]
    Release,
}

/// Deterministic SaveState snapshot of a single [`SidVoice`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SidVoiceSnapshot {
    pub freq: u16,
    pub pw: u16,
    pub control: u8,
    pub ad: u8,
    pub sr: u8,
    pub phase: u32,
    pub noise_lfsr: u32,
    pub waveform_output: u16,
    #[cfg_attr(feature = "serde", serde(default))]
    pub prev_waveform_output: u16,
    #[cfg_attr(feature = "serde", serde(default))]
    pub wave_decay_counter: u32,
    pub last_output: i32,
    pub env_state: EnvelopeState,
    pub env_counter: u8,
    pub rate_counter: u16,
    pub exp_counter: u8,
    pub exp_period: u8,
    pub hold_zero: bool,
}

/// State of one MOS 6581 / MOS 8580 SID voice channel (`0..3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SidVoice {
    /// 16-bit oscillator frequency register (`FREQ_HI:FREQ_LO`).
    freq: u16,
    /// 12-bit pulse width register (`PW_HI[3:0]:PW_LO`, `0..=4095`).
    pw: u16,
    /// Voice control register (`NOISE|PULSE|SAW|TRI|TEST|RING|SYNC|GATE`).
    control: u8,
    /// Attack (bits `7..=4`) and Decay (bits `3..=0`) register.
    ad: u8,
    /// Sustain (bits `7..=4`) and Release (bits `3..=0`) register.
    sr: u8,
    /// 24-bit phase accumulator (`0..=0x00FF_FFFF`).
    phase: u32,
    /// 23-bit maximal-length noise LFSR (taps 22 & 17).
    noise_lfsr: u32,
    /// Live 12-bit unsigned waveform output (`0..=0x0FFF`; upper 8 bits exposed on 6581 `OSC3`).
    waveform_output: u16,
    /// 1-cycle delayed 12-bit unsigned waveform latch (`0..=0x0FFF`; exposed on MOS 8580 `OSC3` & DAC).
    #[cfg_attr(feature = "serde", serde(default))]
    prev_waveform_output: u16,
    /// Remaining Φ2 cycles before a floating (`CTRL[7:4] == 0`) waveform bus decays to `0x000`.
    #[cfg_attr(feature = "serde", serde(default))]
    wave_decay_counter: u32,
    /// Signed envelope-modulated voice output (`[-32_640, +32_624]`).
    last_output: i32,
    /// Current ADSR envelope phase.
    env_state: EnvelopeState,
    /// Live 8-bit ADSR envelope amplitude (`0..=255`; Voice 3 exposed on `ENV3`).
    env_counter: u8,
    /// 15-bit LFSR ADSR rate counter (`1..=0x7FFF`, resets to `0x7FFF` on target match).
    rate_counter: u16,
    /// Exponential counter incremented on each decay/release rate match.
    exp_counter: u8,
    /// Current exponential divider period (`1, 2, 4, 8, 16, or 30`).
    exp_period: u8,
    /// Hardware zero-hold latch preventing envelope underflow below `0x00`.
    hold_zero: bool,
}

impl Default for SidVoice {
    fn default() -> Self {
        Self::new()
    }
}

impl SidVoice {
    /// Create a power-on reset SID voice.
    #[inline]
    pub const fn new() -> Self {
        Self {
            freq: 0,
            pw: 0,
            control: 0,
            ad: 0,
            sr: 0,
            phase: 0,
            noise_lfsr: SID_NOISE_LFSR_SEED,
            waveform_output: 0,
            prev_waveform_output: 0,
            wave_decay_counter: 0,
            last_output: 0,
            env_state: EnvelopeState::Release,
            env_counter: 0,
            rate_counter: ADSR_RATE_LFSR_RESET,
            exp_counter: 0,
            exp_period: 1,
            hold_zero: true,
        }
    }

    /// Reset this voice to power-on defaults.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    // -------------------------------------------------------------------------
    // Register writes
    // -------------------------------------------------------------------------

    #[inline]
    pub(crate) fn write_freq_lo(&mut self, val: u8) {
        self.freq = (self.freq & 0xFF00) | u16::from(val);
    }

    #[inline]
    pub(crate) fn write_freq_hi(&mut self, val: u8) {
        self.freq = (self.freq & 0x00FF) | (u16::from(val) << 8);
    }

    #[inline]
    pub(crate) fn write_pw_lo(&mut self, val: u8) {
        self.pw = (self.pw & 0x0F00) | u16::from(val);
    }

    #[inline]
    pub(crate) fn write_pw_hi(&mut self, val: u8) {
        self.pw = (self.pw & 0x00FF) | (u16::from(val & 0x0F) << 8);
    }

    #[inline]
    pub(crate) fn write_control(&mut self, val: u8, model: SidModel) {
        let prev_gate = (self.control & reg::CTRL_GATE) != 0;
        let next_gate = (val & reg::CTRL_GATE) != 0;
        let prev_test = (self.control & reg::CTRL_TEST) != 0;
        let next_test = (val & reg::CTRL_TEST) != 0;
        let prev_wave = (self.control >> 4) & 0x0F;
        let next_wave = (val >> 4) & 0x0F;

        self.control = val;

        // Real SID silicon holds phase at 0 while TEST=1 and clocks a `1` bit into the 23-bit
        // noise LFSR on the falling edge (`1 -> 0`) of TEST, unlocking LFSR lockup even after
        // combined NOISE+TEST writes (`$FF`/`$F8`/`$A8`).
        if next_test {
            self.phase = 0;
        } else if prev_test {
            self.noise_lfsr = ((self.noise_lfsr << 1) | 1) & SID_NOISE_LFSR_MASK;
        }

        // Clearing CTRL[7:4] leaves the 12-bit waveform bus floating (holding the last sample
        // until parasitic capacitance discharges to 0x000).
        if prev_wave != 0 && next_wave == 0 {
            self.wave_decay_counter = match model {
                SidModel::Mos6581 => SID_WAVE_DECAY_6581,
                SidModel::Mos8580 => SID_WAVE_DECAY_8580,
            };
        } else if next_wave != 0 {
            self.wave_decay_counter = 0;
        }

        // GATE edge transitions drive ADSR Attack/Release without prematurely re-arming
        // `hold_zero` on 1 -> 0, allowing authentic 0x00 -> 0xFF wraparound on quick 0 -> 1 -> 0.
        if !prev_gate && next_gate {
            self.env_state = EnvelopeState::Attack;
            self.hold_zero = false;
        } else if prev_gate && !next_gate {
            self.env_state = EnvelopeState::Release;
        }
    }

    #[inline]
    pub(crate) fn write_ad(&mut self, val: u8) {
        self.ad = val;
    }

    #[inline]
    pub(crate) fn write_sr(&mut self, val: u8) {
        self.sr = val;
    }

    // -------------------------------------------------------------------------
    // Public read-only getters (for TUI / DebugInspector / tests)
    // -------------------------------------------------------------------------

    /// 16-bit frequency register (`FREQ_HI:FREQ_LO`).
    #[inline]
    pub const fn freq(&self) -> u16 {
        self.freq
    }

    /// 12-bit pulse width register (`0..=4095`).
    #[inline]
    pub const fn pulse_width(&self) -> u16 {
        self.pw
    }

    /// Raw control register byte (`CTRL`).
    #[inline]
    pub const fn control(&self) -> u8 {
        self.control
    }

    /// Raw Attack/Decay register byte (`AD`).
    #[inline]
    pub const fn ad_reg(&self) -> u8 {
        self.ad
    }

    /// Raw Sustain/Release register byte (`SR`).
    #[inline]
    pub const fn sr_reg(&self) -> u8 {
        self.sr
    }

    /// 4-bit Attack rate index (`0..=15`).
    #[inline]
    pub const fn attack(&self) -> u8 {
        (self.ad >> 4) & 0x0F
    }

    /// 4-bit Decay rate index (`0..=15`).
    #[inline]
    pub const fn decay(&self) -> u8 {
        self.ad & 0x0F
    }

    /// 4-bit Sustain level nibble (`0..=15`).
    #[inline]
    pub const fn sustain(&self) -> u8 {
        (self.sr >> 4) & 0x0F
    }

    /// 8-bit expanded Sustain comparator level (`sustain * 0x11`: `0x00, 0x11, ..., 0xFF`).
    #[inline]
    pub const fn sustain_level(&self) -> u8 {
        let s = self.sustain();
        (s << 4) | s
    }

    /// 4-bit Release rate index (`0..=15`).
    #[inline]
    pub const fn release(&self) -> u8 {
        self.sr & 0x0F
    }

    /// `true` if `GATE` (bit 0) is set.
    #[inline]
    pub const fn gate(&self) -> bool {
        (self.control & reg::CTRL_GATE) != 0
    }

    /// `true` if `SYNC` (bit 1) is set.
    #[inline]
    pub const fn sync(&self) -> bool {
        (self.control & reg::CTRL_SYNC) != 0
    }

    /// `true` if `RING` (bit 2) is set.
    #[inline]
    pub const fn ring(&self) -> bool {
        (self.control & reg::CTRL_RING) != 0
    }

    /// `true` if `TEST` (bit 3) is set.
    #[inline]
    pub const fn test(&self) -> bool {
        (self.control & reg::CTRL_TEST) != 0
    }

    /// Active waveform selector bits (`CTRL & 0xF0`).
    #[inline]
    pub const fn waveform_bits(&self) -> u8 {
        self.control & 0xF0
    }

    /// Current 24-bit phase accumulator (`0..=0x00FF_FFFF`).
    #[inline]
    pub const fn phase(&self) -> u32 {
        self.phase
    }

    /// Current 23-bit noise LFSR state (`0..=0x007F_FFFF`).
    #[inline]
    pub const fn noise_lfsr(&self) -> u32 {
        self.noise_lfsr
    }

    /// Current 12-bit unsigned waveform output (`0..=0x0FFF`).
    #[inline]
    pub const fn waveform_output(&self) -> u16 {
        self.waveform_output
    }

    /// 1-cycle delayed 12-bit unsigned waveform latch (`0..=0x0FFF`, used by MOS 8580 `OSC3`/DAC).
    #[inline]
    pub const fn prev_waveform_output(&self) -> u16 {
        self.prev_waveform_output
    }

    /// Remaining Φ2 cycles before a floating (`CTRL[7:4] == 0`) waveform bus decays to `0x000`.
    #[inline]
    pub const fn wave_decay_counter(&self) -> u32 {
        self.wave_decay_counter
    }

    /// Upper 8 bits of the live 12-bit waveform output (exposed on MOS 6581 `OSC3`).
    #[inline]
    pub const fn osc_upper8(&self) -> u8 {
        (self.waveform_output >> 4) as u8
    }

    /// Upper 8 bits of the 1-cycle delayed 12-bit waveform latch (exposed on MOS 8580 `OSC3`).
    #[inline]
    pub const fn prev_osc_upper8(&self) -> u8 {
        (self.prev_waveform_output >> 4) as u8
    }

    /// Current ADSR envelope phase.
    #[inline]
    pub const fn env_state(&self) -> EnvelopeState {
        self.env_state
    }

    /// Current 8-bit ADSR envelope amplitude (`0..=255`; exposed on `ENV3` for Voice 3).
    #[inline]
    pub const fn env_counter(&self) -> u8 {
        self.env_counter
    }

    /// Current 15-bit LFSR ADSR rate counter state.
    #[inline]
    pub const fn rate_counter(&self) -> u16 {
        self.rate_counter
    }

    /// Current exponential divider counter (`0..exp_period`).
    #[inline]
    pub const fn exp_counter(&self) -> u8 {
        self.exp_counter
    }

    /// Current latched exponential divider period (`1, 2, 4, 8, 16, or 30`).
    #[inline]
    pub const fn exp_period(&self) -> u8 {
        self.exp_period
    }

    /// Most recently computed signed envelope-modulated output (`[-32_640, +32_624]`).
    #[inline]
    pub const fn last_output(&self) -> i32 {
        self.last_output
    }

    // -------------------------------------------------------------------------
    // Per-cycle oscillator & ADSR stepping
    // -------------------------------------------------------------------------

    /// Advance the 24-bit phase accumulator and 23-bit noise LFSR by one Φ2 cycle.
    ///
    /// Returns `true` if this voice's phase accumulator MSB (bit 23) transitioned `0 -> 1`,
    /// which triggers hard sync on the modulated voice.
    #[inline(always)]
    pub(crate) fn step_oscillator(&mut self) -> bool {
        if (self.control & reg::CTRL_TEST) != 0 {
            self.phase = 0;
            return false;
        }

        let prev = self.phase;
        let next = prev.wrapping_add(u32::from(self.freq)) & SID_PHASE_MASK;
        self.phase = next;

        let rising = (!prev) & next;

        // Rising edge of accumulator bit 19 clocks the 23-bit noise LFSR (taps 22 & 17).
        if (rising & SID_PHASE_NOISE_CLK_MASK) != 0 {
            let sr = self.noise_lfsr;
            let bit0 = ((sr >> 22) ^ (sr >> 17)) & 1;
            self.noise_lfsr = ((sr << 1) | bit0) & SID_NOISE_LFSR_MASK;
        }

        (rising & SID_PHASE_MSB_MASK) != 0
    }

    /// Apply hard sync reset if `SYNC` is enabled (and `TEST` is clear) when modulator MSB rises.
    #[inline(always)]
    pub(crate) fn apply_hard_sync(&mut self, modulator_msb_rising: bool) {
        if modulator_msb_rising
            && (self.control & reg::CTRL_SYNC) != 0
            && (self.control & reg::CTRL_TEST) == 0
        {
            self.phase = 0;
        }
    }

    /// Extract the 12-bit unsigned noise output from the 8 tapped 23-bit LFSR bits
    /// (`20, 18, 14, 11, 9, 5, 2, 0` placed in bits `11..=4`, bits `3..=0` = `0`).
    #[inline(always)]
    pub(crate) const fn noise_from_lfsr(sr: u32) -> u16 {
        (((sr & (1 << 20)) >> 9)
            | ((sr & (1 << 18)) >> 8)
            | ((sr & (1 << 14)) >> 5)
            | ((sr & (1 << 11)) >> 3)
            | ((sr & (1 << 9)) >> 2)
            | ((sr & (1 << 5)) << 1)
            | ((sr & (1 << 2)) << 3)
            | ((sr & (1 << 0)) << 4)) as u16
    }

    /// Cold path for combined waveforms (`0x3`, `0x5`, `0x6`, `0x7`, `0x9..=0xF`) including
    /// noise-combination LFSR lockup writeback.
    #[cold]
    #[inline(never)]
    fn evaluate_combined_wave(&mut self, wave_sel: u8, mod_phase: u32, model: SidModel) -> u16 {
        let phase = self.phase;
        let test = (self.control & reg::CTRL_TEST) != 0;

        let tri = {
            let msb = if (self.control & reg::CTRL_RING) != 0 {
                (phase ^ mod_phase) & SID_PHASE_MSB_MASK
            } else {
                phase & SID_PHASE_MSB_MASK
            };
            let folded = if msb != 0 { !phase } else { phase };
            ((folded >> 11) & 0x0FFE) as u16
        };
        let saw = ((phase >> 12) & 0x0FFF) as u16;
        let pulse_high = test || saw >= self.pw;

        match wave_sel {
            0x3 | 0x5 | 0x6 | 0x7 => {
                Self::combined_non_noise(wave_sel, tri, saw, pulse_high, model)
            }
            _ => {
                let other_sel = wave_sel & 0x07;
                let other = match other_sel {
                    0x1 => tri,
                    0x2 => saw,
                    0x4 => {
                        if pulse_high {
                            0x0FFF
                        } else {
                            0x0000
                        }
                    }
                    _ => Self::combined_non_noise(other_sel, tri, saw, pulse_high, model),
                };

                // Pull down any of the 8 tapped LFSR bits where the contending waveform drives 0.
                let mut keep_mask = !NOISE_TAPPED_BITS_MASK;
                if (other & 0x0800) != 0 {
                    keep_mask |= 1 << 20;
                }
                if (other & 0x0400) != 0 {
                    keep_mask |= 1 << 18;
                }
                if (other & 0x0200) != 0 {
                    keep_mask |= 1 << 14;
                }
                if (other & 0x0100) != 0 {
                    keep_mask |= 1 << 11;
                }
                if (other & 0x0080) != 0 {
                    keep_mask |= 1 << 9;
                }
                if (other & 0x0040) != 0 {
                    keep_mask |= 1 << 5;
                }
                if (other & 0x0020) != 0 {
                    keep_mask |= 1 << 2;
                }
                if (other & 0x0010) != 0 {
                    keep_mask |= 1 << 0;
                }
                self.noise_lfsr &= keep_mask;

                let noise = Self::noise_from_lfsr(self.noise_lfsr);
                match model {
                    SidModel::Mos6581 => noise & other & (other >> 1),
                    SidModel::Mos8580 => noise & other,
                }
            }
        }
    }

    /// Compute the 12-bit waveform output (including 6581 vs 8580 combined waveform physics,
    /// MOS 8580 1-cycle output pipeline delay, floating waveform bus decay on `wave_sel == 0`,
    /// and noise-combination LFSR writeback) and return the signed envelope-scaled DAC output.
    #[inline(always)]
    pub(crate) fn evaluate_output(&mut self, mod_phase: u32, model: SidModel) -> i32 {
        // Latch previous cycle's 12-bit waveform output for MOS 8580's 1-cycle output pipeline.
        self.prev_waveform_output = self.waveform_output;

        let wave_sel = (self.control >> 4) & 0x0F;
        if wave_sel == 0 {
            // Floating waveform bus: holds last 12-bit sample while capacitance decays to 0x000.
            if self.wave_decay_counter > 0 {
                self.wave_decay_counter -= 1;
                if self.wave_decay_counter == 0 {
                    self.waveform_output = 0;
                }
            } else {
                self.waveform_output = 0;
            }
        } else {
            let phase = self.phase;
            let out_12: u16 = match wave_sel {
                // Pure Sawtooth
                0x2 => ((phase >> 12) & 0x0FFF) as u16,
                // Pure Pulse
                0x4 => {
                    let saw = ((phase >> 12) & 0x0FFF) as u16;
                    if (self.control & reg::CTRL_TEST) != 0 || saw >= self.pw {
                        0x0FFF
                    } else {
                        0x0000
                    }
                }
                // Pure Triangle (optionally ring-modulated)
                0x1 => {
                    let msb = if (self.control & reg::CTRL_RING) != 0 {
                        (phase ^ mod_phase) & SID_PHASE_MSB_MASK
                    } else {
                        phase & SID_PHASE_MSB_MASK
                    };
                    let folded = if msb != 0 { !phase } else { phase };
                    ((folded >> 11) & 0x0FFE) as u16
                }
                // Pure Noise
                0x8 => Self::noise_from_lfsr(self.noise_lfsr),
                // Combined waveforms (cold path)
                _ => self.evaluate_combined_wave(wave_sel, mod_phase, model),
            };
            self.waveform_output = out_12;
        }

        // MOS 6581 feeds combinational waveform output to the DAC; MOS 8580 feeds the 1-cycle
        // delayed latch. Even when wave_sel == 0 and the bus has decayed to 0x000, the voice
        // DAC outputs `((0 - 2048) * env_counter) >> 4` (not midscale 0).
        let dac_wave = match model {
            SidModel::Mos6581 => self.waveform_output,
            SidModel::Mos8580 => self.prev_waveform_output,
        };
        let centered = i32::from(dac_wave) - 2048;
        let scaled = (centered * i32::from(self.env_counter)) >> 4;
        self.last_output = scaled;
        scaled
    }

    /// Clean-room open-drain MOS bitline-contention model for combined waveforms (`0x30`, `0x50`,
    /// `0x60`, `0x70`), capturing the distinct MOS 6581 (stronger NMOS pull-down) vs MOS 8580
    /// (cleaner HMOS-II threshold) curves with zero lookup-table leakage and O(1) bitwise math.
    #[inline]
    const fn combined_non_noise(
        wave_sel: u8,
        tri: u16,
        saw: u16,
        pulse_high: bool,
        model: SidModel,
    ) -> u16 {
        match wave_sel {
            // TRI + SAW (`0x30`)
            0x3 => {
                let ts = tri & saw;
                match model {
                    // 6581: strong NMOS pull-down collapses isolated bits (especially 2nd half)
                    // and steps the 1st half where adjacent bits reinforce each other.
                    SidModel::Mos6581 => ts & ((ts >> 1) | ((ts << 1) & 0x0800)),
                    // 8580: cleaner HMOS-II drive preserves both halves with mild threshold droop.
                    SidModel::Mos8580 => ts & (((tri | saw) >> 1) | 0x0800),
                }
            }
            // TRI + PULSE (`0x50`)
            0x5 => {
                if !pulse_high {
                    0x0000
                } else {
                    match model {
                        SidModel::Mos6581 => tri & ((tri >> 1) | ((tri << 1) & 0x0800)),
                        SidModel::Mos8580 => tri & ((tri >> 1) | (tri << 1) | 0x0C00),
                    }
                }
            }
            // SAW + PULSE (`0x60`)
            0x6 => {
                if !pulse_high {
                    0x0000
                } else {
                    match model {
                        SidModel::Mos6581 => saw & ((saw >> 1) | ((saw << 1) & 0x0800)),
                        SidModel::Mos8580 => saw & ((saw >> 1) | (saw << 1) | 0x0800),
                    }
                }
            }
            // TRI + SAW + PULSE (`0x70`)
            0x7 => {
                if !pulse_high {
                    0x0000
                } else {
                    let ts = tri & saw;
                    match model {
                        // 3-way NMOS contention on 6581 strongly attenuates all but wide 1-runs.
                        SidModel::Mos6581 => ts & (ts >> 1) & (ts >> 2),
                        // 8580 retains a clear complex harmonic output.
                        SidModel::Mos8580 => ts & ((ts >> 1) | (ts << 1) | 0x0800),
                    }
                }
            }
            _ => 0x0000,
        }
    }

    /// Update the exponential divider period latch if `env_counter` hits one of the 7 authentic
    /// MOS 6581 / 8580 hardware breakpoints (`0xFF/0x5D/0x36/0x1A/0x0E/0x06/0x00`).
    #[inline]
    fn update_exp_period(&mut self) {
        match self.env_counter {
            0xFF => self.exp_period = 1,
            0x5D => self.exp_period = 2,
            0x36 => self.exp_period = 4,
            0x1A => self.exp_period = 8,
            0x0E => self.exp_period = 16,
            0x06 => self.exp_period = 30,
            0x00 => self.exp_period = 1,
            _ => {}
        }
    }

    /// Return the current 15-bit LFSR comparator target for the active ADSR phase.
    #[inline(always)]
    pub(crate) const fn current_rate_target(&self) -> u16 {
        let rate_idx = match self.env_state {
            EnvelopeState::Attack => (self.ad >> 4) & 0x0F,
            EnvelopeState::Decay => self.ad & 0x0F,
            EnvelopeState::Release => self.sr & 0x0F,
        };
        ADSR_RATE_LFSR_TARGETS[rate_idx as usize]
    }

    /// Cold handler invoked only when the 15-bit ADSR rate-counter LFSR reaches its target.
    #[cold]
    #[inline(never)]
    fn step_envelope_on_match(&mut self) {
        self.rate_counter = ADSR_RATE_LFSR_RESET;

        match self.env_state {
            EnvelopeState::Attack => {
                // Real SID Attack bypasses the exponential divider without resetting `exp_counter`
                // and wraps `0xFF -> 0x00` if re-gated while already at `0xFF`.
                self.env_counter = self.env_counter.wrapping_add(1);
                if self.env_counter == 0xFF {
                    self.env_state = EnvelopeState::Decay;
                }
                self.update_exp_period();
            }
            EnvelopeState::Decay => {
                if self.hold_zero {
                    return;
                }
                self.exp_counter = self.exp_counter.wrapping_add(1);
                if self.exp_counter < self.exp_period {
                    return;
                }
                self.exp_counter = 0;
                if self.env_counter != self.sustain_level() {
                    self.env_counter = self.env_counter.wrapping_sub(1);
                    if self.env_counter == 0 {
                        self.hold_zero = true;
                    }
                    self.update_exp_period();
                }
            }
            EnvelopeState::Release => {
                if self.hold_zero {
                    return;
                }
                self.exp_counter = self.exp_counter.wrapping_add(1);
                if self.exp_counter < self.exp_period {
                    return;
                }
                self.exp_counter = 0;
                self.env_counter = self.env_counter.wrapping_sub(1);
                if self.env_counter == 0 {
                    self.hold_zero = true;
                }
                self.update_exp_period();
            }
        }
    }

    /// Advance the authentic ADSR envelope generator using a hoisted `rate_target` register.
    #[inline(always)]
    pub(crate) fn step_envelope_with_target(&mut self, rate_target: &mut u16) {
        let next_rc = adsr_lfsr15_step(self.rate_counter);
        self.rate_counter = next_rc;
        if next_rc == *rate_target {
            self.step_envelope_on_match();
            *rate_target = self.current_rate_target();
        }
    }

    /// Advance the authentic ADSR envelope generator (15-bit LFSR rate counter + exponential
    /// decay/release counter) by one Φ2 clock cycle.
    #[inline(always)]
    pub(crate) fn step_envelope(&mut self) {
        let target = self.current_rate_target();
        let next_rc = adsr_lfsr15_step(self.rate_counter);
        self.rate_counter = next_rc;
        if next_rc == target {
            self.step_envelope_on_match();
        }
    }

    // -------------------------------------------------------------------------
    // Snapshot & Sanitization
    // -------------------------------------------------------------------------

    #[inline]
    pub(crate) fn sanitize(&mut self) {
        self.pw &= 0x0FFF;
        self.phase &= SID_PHASE_MASK;
        self.noise_lfsr &= SID_NOISE_LFSR_MASK;
        self.waveform_output &= 0x0FFF;
        self.prev_waveform_output &= 0x0FFF;
        self.wave_decay_counter = self.wave_decay_counter.min(SID_WAVE_DECAY_8580);
        if self.rate_counter == 0 || self.rate_counter > ADSR_RATE_LFSR_RESET {
            self.rate_counter = ADSR_RATE_LFSR_RESET;
        }
        if !matches!(self.exp_period, 1 | 2 | 4 | 8 | 16 | 30) {
            self.exp_period = 1;
        }
        if self.exp_counter >= 30 {
            self.exp_counter = 0;
        }
    }

    #[inline]
    pub fn save_snapshot(&self) -> SidVoiceSnapshot {
        SidVoiceSnapshot {
            freq: self.freq,
            pw: self.pw,
            control: self.control,
            ad: self.ad,
            sr: self.sr,
            phase: self.phase,
            noise_lfsr: self.noise_lfsr,
            waveform_output: self.waveform_output,
            prev_waveform_output: self.prev_waveform_output,
            wave_decay_counter: self.wave_decay_counter,
            last_output: self.last_output,
            env_state: self.env_state,
            env_counter: self.env_counter,
            rate_counter: self.rate_counter,
            exp_counter: self.exp_counter,
            exp_period: self.exp_period,
            hold_zero: self.hold_zero,
        }
    }

    #[inline]
    pub fn load_snapshot(&mut self, snap: &SidVoiceSnapshot) {
        self.freq = snap.freq;
        self.pw = snap.pw;
        self.control = snap.control;
        self.ad = snap.ad;
        self.sr = snap.sr;
        self.phase = snap.phase;
        self.noise_lfsr = snap.noise_lfsr;
        self.waveform_output = snap.waveform_output;
        self.prev_waveform_output = snap.prev_waveform_output;
        self.wave_decay_counter = snap.wave_decay_counter;
        self.last_output = snap.last_output;
        self.env_state = snap.env_state;
        self.env_counter = snap.env_counter;
        self.rate_counter = snap.rate_counter;
        self.exp_counter = snap.exp_counter;
        self.exp_period = snap.exp_period;
        self.hold_zero = snap.hold_zero;
        self.sanitize();
    }
}
