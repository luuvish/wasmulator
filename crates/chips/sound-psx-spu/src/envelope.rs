// SPDX-License-Identifier: MIT
//! Clean-room PS1 / PSX SPU hardware ADSR envelope and volume sweep generator.
//!
//! Models the exact PlayStation 1 SPU envelope engine:
//! - Linear and pseudo-exponential increase (4× slower above `0x6000` for exponential increase)
//! - Linear and exponential decrease (`step = (step * level) >> 15`)
//! - Exact shift (`0..=31`) and step (`0..=3`) rate stepping shared by ADSR and volume sweeps.

/// Maximum positive ADSR envelope level (`0x7FFF`).
pub const ADSR_MAX_LEVEL: i32 = 0x7FFF;

/// Active phase of a voice's ADSR envelope generator.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AdsrPhase {
    #[default]
    Off,
    Attack,
    Decay,
    Sustain,
    Release,
}

/// Computes the exact PS1 hardware `(period_cycles, step_delta)` pair for one envelope tick.
///
/// - `decreasing`: `false` uses base steps `[+7, +6, +5, +4]`; `true` uses `[-8, -7, -6, -5]`.
/// - `exponential`:
///   - Increasing: 4× slower when `level > 0x6000` (pseudo-exponential "bent line" curve).
///   - Decreasing: multiplies step by `level / 32768` (`>> 15`, arithmetic shift toward `-inf`).
#[inline]
pub fn compute_envelope_step(
    shift: u8,
    step_index: u8,
    decreasing: bool,
    exponential: bool,
    level: i32,
) -> (u32, i32) {
    let shift = shift & 0x1F;
    let idx = i32::from(step_index & 0x03);
    let base_step = if decreasing { -8 + idx } else { 7 - idx };

    let mut period: u32 = if shift >= 11 { 1u32 << (shift - 11) } else { 1 };
    let mut step: i32 = if shift < 11 {
        base_step << (11 - shift)
    } else {
        base_step
    };

    if exponential {
        if !decreasing {
            if level > 0x6000 {
                if shift < 10 {
                    step >>= 2;
                } else {
                    period <<= 2;
                }
            }
        } else {
            step = (step * level) >> 15;
        }
    }

    (period, step)
}

/// Decoded hardware ADSR parameters stored across voice registers `+0x08` (`ADSR_LO`) and `+0x0A` (`ADSR_HI`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdsrConfig {
    pub raw_lo: u16,
    pub raw_hi: u16,
}

impl AdsrConfig {
    /// Attack Mode (`true` = pseudo-exponential, `false` = linear).
    #[inline]
    pub const fn attack_exp(self) -> bool {
        (self.raw_lo & 0x8000) != 0
    }

    /// Attack Shift (`0..=31`).
    #[inline]
    pub const fn attack_shift(self) -> u8 {
        ((self.raw_lo >> 10) & 0x1F) as u8
    }

    /// Attack Step index (`0..=3`).
    #[inline]
    pub const fn attack_step(self) -> u8 {
        ((self.raw_lo >> 8) & 0x03) as u8
    }

    /// Decay Shift (`0..=15`; Decay is always exponential decrease with step `-8`).
    #[inline]
    pub const fn decay_shift(self) -> u8 {
        ((self.raw_lo >> 4) & 0x0F) as u8
    }

    /// Sustain target level (`(nibble + 1) * 0x800`, spanning `0x0800..=0x8000`).
    #[inline]
    pub const fn sustain_level(self) -> i32 {
        (((self.raw_lo & 0x000F) as i32) + 1) << 11
    }

    /// Sustain Mode (`true` = exponential, `false` = linear).
    #[inline]
    pub const fn sustain_exp(self) -> bool {
        (self.raw_hi & 0x8000) != 0
    }

    /// Sustain Direction (`true` = decrease, `false` = increase).
    #[inline]
    pub const fn sustain_dec(self) -> bool {
        (self.raw_hi & 0x4000) != 0
    }

    /// Sustain Shift (`0..=31`).
    #[inline]
    pub const fn sustain_shift(self) -> u8 {
        ((self.raw_hi >> 8) & 0x1F) as u8
    }

    /// Sustain Step index (`0..=3`).
    #[inline]
    pub const fn sustain_step(self) -> u8 {
        ((self.raw_hi >> 6) & 0x03) as u8
    }

    /// Release Mode (`true` = exponential decrease, `false` = linear decrease).
    #[inline]
    pub const fn release_exp(self) -> bool {
        (self.raw_hi & 0x0020) != 0
    }

    /// Release Shift (`0..=31`; Release always uses step `-8`).
    #[inline]
    pub const fn release_shift(self) -> u8 {
        (self.raw_hi & 0x001F) as u8
    }
}

/// Stateful per-voice PSX SPU ADSR envelope generator.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdsrEnvelope {
    pub config: AdsrConfig,
    pub phase: AdsrPhase,
    /// Current signed 15-bit positive envelope volume (`0..=0x7FFF`).
    pub level: i32,
    pub counter: u32,
}

impl AdsrEnvelope {
    /// Creates an idle (`Off`, level `0`) ADSR envelope.
    #[inline]
    pub const fn new() -> Self {
        Self {
            config: AdsrConfig {
                raw_lo: 0,
                raw_hi: 0,
            },
            phase: AdsrPhase::Off,
            level: 0,
            counter: 0,
        }
    }

    /// Triggers `KON`: starts Attack from level `0`.
    #[inline]
    pub fn key_on(&mut self) {
        self.phase = AdsrPhase::Attack;
        self.level = 0;
        self.counter = 0;
    }

    /// Triggers `KOFF`: transitions any active phase into Release.
    #[inline]
    pub fn key_off(&mut self) {
        if self.phase != AdsrPhase::Off {
            self.phase = AdsrPhase::Release;
            self.counter = 0;
        }
    }

    /// Immediately silences the envelope (used on ADPCM one-shot `LOOP_END` without `LOOP_REPEAT`).
    #[inline]
    pub fn force_off(&mut self) {
        self.phase = AdsrPhase::Off;
        self.level = 0;
        self.counter = 0;
    }

    /// Writes `ADSR_CUR` (`+0x0C`) directly (`0..=0x7FFF`).
    #[inline]
    pub fn set_level(&mut self, raw: i16) {
        self.level = i32::from(raw).clamp(0, ADSR_MAX_LEVEL);
    }

    /// Reads `ADSR_CUR` (`+0x0C`).
    #[inline]
    pub const fn current_level(&self) -> i16 {
        self.level as i16
    }

    /// Advances the ADSR envelope by one 44.1 kHz sample tick.
    #[inline]
    pub fn tick(&mut self) {
        if self.phase == AdsrPhase::Off {
            self.level = 0;
            return;
        }

        if self.counter > 0 {
            self.counter -= 1;
            return;
        }

        match self.phase {
            AdsrPhase::Off => {
                self.level = 0;
            }
            AdsrPhase::Attack => {
                let (period, step) = compute_envelope_step(
                    self.config.attack_shift(),
                    self.config.attack_step(),
                    false,
                    self.config.attack_exp(),
                    self.level,
                );
                let next = self.level + step;
                if next >= ADSR_MAX_LEVEL {
                    self.level = ADSR_MAX_LEVEL;
                    self.phase = AdsrPhase::Decay;
                    self.counter = 0;
                } else {
                    self.level = next.max(0);
                    self.counter = period.saturating_sub(1);
                }
            }
            AdsrPhase::Decay => {
                let sustain_target = self.config.sustain_level();
                if self.level <= sustain_target {
                    self.phase = AdsrPhase::Sustain;
                    self.counter = 0;
                    return;
                }
                let (period, step) =
                    compute_envelope_step(self.config.decay_shift(), 0, true, true, self.level);
                self.level = (self.level + step).clamp(0, ADSR_MAX_LEVEL);
                if self.level <= sustain_target {
                    self.phase = AdsrPhase::Sustain;
                    self.counter = 0;
                } else {
                    self.counter = period.saturating_sub(1);
                }
            }
            AdsrPhase::Sustain => {
                let dec = self.config.sustain_dec();
                let (period, step) = compute_envelope_step(
                    self.config.sustain_shift(),
                    self.config.sustain_step(),
                    dec,
                    self.config.sustain_exp(),
                    self.level,
                );
                self.level = (self.level + step).clamp(0, ADSR_MAX_LEVEL);
                self.counter = period.saturating_sub(1);
            }
            AdsrPhase::Release => {
                let (period, step) = compute_envelope_step(
                    self.config.release_shift(),
                    0,
                    true,
                    self.config.release_exp(),
                    self.level,
                );
                let next = self.level + step;
                if next <= 0 {
                    self.level = 0;
                    self.phase = AdsrPhase::Off;
                    self.counter = 0;
                } else {
                    self.level = next.min(ADSR_MAX_LEVEL);
                    self.counter = period.saturating_sub(1);
                }
            }
        }
    }
}

/// Hardware PSX SPU volume register with direct fixed volume (`bit 15 == 0`) or automatic sweep
/// (`bit 15 == 1`), used for both Main L/R (`MVOLL`/`MVOLR`) and Voice 0..23 L/R (`VOL_L`/`VOL_R`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VolumeSweep {
    /// Raw 16-bit register value written by guest CPU.
    pub raw_reg: u16,
    /// Active signed 16-bit volume (`-0x8000..=+0x7FFF`).
    pub current: i16,
    /// Remaining sample ticks before next sweep step.
    pub counter: u32,
}

impl VolumeSweep {
    /// Creates a zeroed fixed-volume channel.
    #[inline]
    pub const fn new() -> Self {
        Self {
            raw_reg: 0,
            current: 0,
            counter: 0,
        }
    }

    /// Writes a 16-bit PSX volume register (`bit 15 == 0`: direct `(val << 1) as i16`; `bit 15 == 1`: sweep mode).
    #[inline]
    pub fn write(&mut self, val: u16) {
        self.raw_reg = val;
        if (val & 0x8000) == 0 {
            self.current = (val << 1) as i16;
            self.counter = 0;
        } else {
            self.counter = 0;
        }
    }

    /// Returns `true` when automatic sweep mode is enabled (`bit 15 == 1`).
    #[inline]
    pub const fn is_sweep(&self) -> bool {
        (self.raw_reg & 0x8000) != 0
    }

    /// Advances the volume sweep by one 44.1 kHz sample tick.
    #[inline]
    pub fn tick(&mut self) {
        if !self.is_sweep() {
            return;
        }
        if self.counter > 0 {
            self.counter -= 1;
            return;
        }

        let step_index = (self.raw_reg & 0x0003) as u8;
        let shift = ((self.raw_reg >> 2) & 0x1F) as u8;
        let negative_phase = (self.raw_reg & 0x1000) != 0;
        let decreasing = (self.raw_reg & 0x2000) != 0;
        let exponential = (self.raw_reg & 0x4000) != 0;

        let cur = i32::from(self.current);
        let mag = if negative_phase {
            (-cur).clamp(0, 0x8000)
        } else {
            cur.clamp(0, ADSR_MAX_LEVEL)
        };

        let (period, step) = compute_envelope_step(shift, step_index, decreasing, exponential, mag);

        let next = if !negative_phase {
            (cur + step).clamp(0, ADSR_MAX_LEVEL)
        } else {
            // Negative phase sweeps between 0 and -0x8000 (increasing magnitude moves toward -0x8000).
            (cur - step).clamp(i16::MIN as i32, 0)
        };

        self.current = next as i16;
        self.counter = period.saturating_sub(1);
    }
}
