// SPDX-License-Identifier: MIT
//! Clean-room procedural 6-channel Rhythm Synthesizer for Yamaha YM2608 (OPNA).
//!
//! Synthesizes all 6 YM2608 percussion instruments mathematically using pure integer
//! fixed-point sine oscillators, inharmonic metallic square clusters, pitch/amplitude
//! envelopes, and a 23-bit LFSR noise generator — **zero proprietary rhythm ROM dumps**.
//!
//! Implements Port 0 registers `$10..=$1D`:
//! - `$10`: Key-On (`bit 7 = 0`) / Dump (`bit 7 = 1`) for bits `5..0`:
//!   `0 = BD`, `1 = SD`, `2 = TOP`, `3 = HH`, `4 = TOM`, `5 = RIM`
//! - `$11`: Rhythm Total Level (`RTL`, bits `5..0`: `63` = max `0 dB`, `0` = silent)
//! - `$18..=$1D`: Per-channel L/R pan (`bits 7..6`) and Instrument Level (`IL`, bits `4..0`: `31` = max)

use crate::tables::{atten_to_linear_12, eval_sine_14bit};

/// Number of YM2608 rhythm percussion instruments.
pub const RHYTHM_CHANNEL_COUNT: usize = 6;

/// Rhythm instrument indices matching `$10` bit positions and `$18..=$1D` registers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum RhythmInstrument {
    /// Bass Drum (`$10` bit 0, `$18`).
    BassDrum = 0,
    /// Snare Drum (`$10` bit 1, `$19`).
    SnareDrum = 1,
    /// Top Cymbal (`$10` bit 2, `$1A`).
    TopCymbal = 2,
    /// Hi-Hat (`$10` bit 3, `$1B`).
    HiHat = 3,
    /// Tom-Tom (`$10` bit 4, `$1C`).
    Tom = 4,
    /// Rim Shot (`$10` bit 5, `$1D`).
    RimShot = 5,
}

/// Phase-step constants for metallic cymbal / hi-hat clusters at `55,467 Hz` (`freq * 2^32 / 55466.67`).
const TOP_METAL_INCS: [u32; 6] = [
    24_236_600,  // ~313 Hz
    36_161_300,  // ~467 Hz
    52_886_900,  // ~683 Hz
    72_864_700,  // ~941 Hz
    102_754_000, // ~1327 Hz
    163_461_000, // ~2111 Hz
];

const HH_METAL_INCS: [u32; 6] = [
    32_444_500,  // ~419 Hz
    48_860_400,  // ~631 Hz
    75_652_300,  // ~977 Hz
    114_833_600, // ~1483 Hz
    177_090_000, // ~2287 Hz
    271_868_000, // ~3511 Hz
];

/// State of one procedural rhythm percussion channel.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RhythmVoice {
    /// Left pan enable (`$18..$1D` bit 7).
    pub pan_left: bool,
    /// Right pan enable (`$18..$1D` bit 6).
    pub pan_right: bool,
    /// 5-bit Instrument Level (`$18..$1D` bits `4..0`: `31` = max, `0` = silent).
    pub level: u8,

    /// True while this drum voice is currently sounding.
    pub active: bool,
    /// Elapsed sample counter since key-on.
    pub age: u32,
    /// Primary 32-bit oscillator phase accumulator.
    pub phase1: u32,
    /// Secondary 32-bit oscillator phase accumulator.
    pub phase2: u32,
    /// Pitch-envelope state (32-bit phase-increment offset).
    pub pitch_env: u32,
    /// Amplitude attenuation in 4.8 log2 units (`0` = max, `>= 3072` = silent).
    pub env_atten: u32,
    /// Single-pole filter state for crisp noise/click shaping.
    pub filter_state: i32,
    /// Most recent unpanned voice sample.
    pub last_output: i32,
}

impl Default for RhythmVoice {
    fn default() -> Self {
        Self::new()
    }
}

impl RhythmVoice {
    /// Construct a silent rhythm voice in power-on reset state.
    pub const fn new() -> Self {
        Self {
            pan_left: true,
            pan_right: true,
            level: 0,
            active: false,
            age: 0,
            phase1: 0,
            phase2: 0,
            pitch_env: 0,
            env_atten: 3072,
            filter_state: 0,
            last_output: 0,
        }
    }

    /// Key on this voice from the start of its procedural percussive contour.
    pub fn key_on(&mut self, inst: usize) {
        self.active = true;
        self.age = 0;
        self.phase1 = 0;
        self.phase2 = 0;
        self.env_atten = 0;
        self.filter_state = 0;
        self.pitch_env = match inst {
            0 => 10_800_000, // BD initial pitch sweep (~140 Hz above ~52 Hz base)
            1 => 4_200_000,  // SD initial body pitch sweep
            4 => 10_000_000, // TOM pitch sweep (~130 Hz above ~130 Hz base)
            _ => 0,
        };
    }

    /// Immediately damp / silence this voice (`$10` bit 7 = 1).
    pub fn dump(&mut self) {
        self.active = false;
        self.env_atten = 3072;
        self.last_output = 0;
    }
}

/// Complete 6-channel clean-room procedural YM2608 Rhythm Synthesizer.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RhythmSynth {
    /// 6-bit Rhythm Total Level (`$11` bits `5..0`: `63` = max, `0` = silent).
    pub total_level: u8,
    /// Six percussion channels `[BD, SD, TOP, HH, TOM, RIM]`.
    pub voices: [RhythmVoice; RHYTHM_CHANNEL_COUNT],
    /// Six shared inharmonic metallic oscillator phases for TOP/HH shimmer.
    pub metal_phases_top: [u32; 6],
    /// Six shared inharmonic metallic oscillator phases for HH crispness.
    pub metal_phases_hh: [u32; 6],
    /// Deterministic 23-bit maximal-length LFSR for snare/hat/cymbal noise.
    pub noise_lfsr: u32,
}

impl Default for RhythmSynth {
    fn default() -> Self {
        Self::new()
    }
}

impl RhythmSynth {
    /// Construct a new procedural rhythm synth in power-on reset state.
    pub const fn new() -> Self {
        Self {
            total_level: 0,
            voices: [RhythmVoice::new(); RHYTHM_CHANNEL_COUNT],
            metal_phases_top: [0; 6],
            metal_phases_hh: [0; 6],
            noise_lfsr: 0x005A_A55A,
        }
    }

    /// Reset all voices, levels, and oscillators to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Write Port 0 `$10` (Key-On when bit 7 = 0; Dump when bit 7 = 1).
    pub fn write_key_control(&mut self, val: u8) {
        let dump = (val & 0x80) != 0;
        for i in 0..RHYTHM_CHANNEL_COUNT {
            if (val & (1 << i)) != 0 {
                if dump {
                    self.voices[i].dump();
                } else {
                    self.voices[i].key_on(i);
                }
            }
        }
    }

    /// Write Port 0 `$11` (Rhythm Total Level, bits `5..0`).
    pub fn write_total_level(&mut self, val: u8) {
        self.total_level = val & 0x3F;
    }

    /// Write Port 0 `$18..=$1D` (per-channel L/R pan & 5-bit Instrument Level).
    pub fn write_channel_reg(&mut self, ch: usize, val: u8) {
        if ch >= RHYTHM_CHANNEL_COUNT {
            return;
        }
        let v = &mut self.voices[ch];
        v.pan_left = (val & 0x80) != 0;
        v.pan_right = (val & 0x40) != 0;
        v.level = val & 0x1F;
    }

    #[inline]
    fn step_noise(&mut self) -> i32 {
        // 23-bit LFSR: x^23 + x^18 + 1
        let fb = ((self.noise_lfsr >> 22) ^ (self.noise_lfsr >> 17)) & 1;
        self.noise_lfsr = ((self.noise_lfsr << 1) | fb) & 0x7F_FFFF;
        if self.noise_lfsr == 0 {
            self.noise_lfsr = 1;
        }
        // Signed 13-bit noise sample in [-4096, +4095]
        ((self.noise_lfsr & 0x1FFF) as i32) - 4096
    }

    #[inline]
    fn eval_metal_cluster(phases: &mut [u32; 6], incs: &[u32; 6]) -> i32 {
        let mut xor_bits = 0u32;
        let mut sum = 0i32;
        for i in 0..6 {
            phases[i] = phases[i].wrapping_add(incs[i]);
            let bit = phases[i] >> 31;
            xor_bits ^= bit;
            sum += if bit != 0 { 1 } else { -1 };
        }
        let ring = if xor_bits != 0 { 2400 } else { -2400 };
        ring + sum * 500
    }

    /// Advance all 6 rhythm channels by one FM sample (`55,467 Hz`) and return stereo `(L, R)`.
    ///
    /// Pure integer fixed-point synthesis, zero heap allocation.
    pub fn step_sample(&mut self) -> (i32, i32) {
        let noise = self.step_noise();
        let top_metal = Self::eval_metal_cluster(&mut self.metal_phases_top, &TOP_METAL_INCS);
        let hh_metal = Self::eval_metal_cluster(&mut self.metal_phases_hh, &HH_METAL_INCS);

        let rtl = self.total_level;
        let mut mix_l: i32 = 0;
        let mut mix_r: i32 = 0;

        for inst in 0..RHYTHM_CHANNEL_COUNT {
            let v = &mut self.voices[inst];
            if !v.active {
                v.last_output = 0;
                continue;
            }

            let raw_sample = match inst {
                0 => {
                    // Bass Drum: pitched sine (~192 Hz -> ~52 Hz) + short beater click
                    let inc = 4_026_000u32.wrapping_add(v.pitch_env);
                    v.phase1 = v.phase1.wrapping_add(inc);
                    v.pitch_env = v.pitch_env.saturating_sub(v.pitch_env >> 8);
                    let body = eval_sine_14bit(v.phase1 >> 22, 0);
                    let click = if v.age < 96 {
                        (noise * (96 - v.age as i32)) >> 6
                    } else {
                        0
                    };
                    if v.age.is_multiple_of(6) {
                        v.env_atten += 1;
                    }
                    body + click
                }
                1 => {
                    // Snare Drum: resonant drum tone (~195 -> ~145 Hz) + crisp high-pass snare wire noise
                    let inc = 11_228_000u32.wrapping_add(v.pitch_env);
                    v.phase1 = v.phase1.wrapping_add(inc);
                    v.pitch_env = v.pitch_env.saturating_sub(v.pitch_env >> 7);
                    let body = eval_sine_14bit(v.phase1 >> 22, 16) >> 1;
                    let hp = noise - v.filter_state;
                    v.filter_state = (v.filter_state * 3 + noise) >> 2;
                    if v.age.is_multiple_of(4) {
                        v.env_atten += 1;
                    }
                    let body_mix = if v.age < 4000 { body } else { body >> 2 };
                    body_mix + hp
                }
                2 => {
                    // Top Cymbal: metallic 6-oscillator ring cluster + high-pass shimmer
                    let hp = noise - v.filter_state;
                    v.filter_state = (v.filter_state + noise) >> 1;
                    if v.age.is_multiple_of(14) {
                        v.env_atten += 1;
                    }
                    top_metal + (hp >> 1)
                }
                3 => {
                    // Hi-Hat: tight high-frequency metallic cluster + crisp air noise
                    let hp = noise - v.filter_state;
                    v.filter_state = (v.filter_state + noise) >> 1;
                    if v.age.is_multiple_of(2) {
                        v.env_atten += 1;
                    }
                    hh_metal + (hp >> 1)
                }
                4 => {
                    // Tom-Tom: pitched drum body (~260 Hz -> ~130 Hz) + subtle 2nd harmonic
                    let inc = 10_066_000u32.wrapping_add(v.pitch_env);
                    v.phase1 = v.phase1.wrapping_add(inc);
                    v.phase2 = v.phase2.wrapping_add(inc.wrapping_mul(2));
                    v.pitch_env = v.pitch_env.saturating_sub(v.pitch_env >> 9);
                    let fund = eval_sine_14bit(v.phase1 >> 22, 0);
                    let harm = eval_sine_14bit(v.phase2 >> 22, 96) >> 2;
                    if v.age.is_multiple_of(5) {
                        v.env_atten += 1;
                    }
                    fund + harm
                }
                _ => {
                    // Rim Shot: sharp wooden dual-tone strike (~475 Hz + ~1680 Hz) + woody snap
                    v.phase1 = v.phase1.wrapping_add(36_780_000);
                    v.phase2 = v.phase2.wrapping_add(130_087_000);
                    let t1 = eval_sine_14bit(v.phase1 >> 22, 0);
                    let t2 = eval_sine_14bit(v.phase2 >> 22, 48);
                    let snap = if v.age < 64 { noise } else { 0 };
                    v.env_atten += 1;
                    (t1 >> 1) + (t2 >> 1) + snap
                }
            };

            v.age = v.age.wrapping_add(1);
            if v.env_atten >= 2560 {
                v.active = false;
                v.last_output = 0;
                continue;
            }

            // Combine procedural decay envelope with YM2608 RTL ($11) & IL ($18..$1D) in -0.75 dB steps.
            if rtl == 0 || v.level == 0 {
                v.last_output = 0;
                continue;
            }
            let level_atten = (u32::from(63 - rtl) + u32::from(31 - v.level)) << 5;
            let total_atten = v.env_atten + level_atten;
            let gain = atten_to_linear_12(total_atten); // 0..=4084 (~1.0 at 4096)
            let out = (raw_sample * gain) >> 11;
            v.last_output = out;

            if v.pan_left {
                mix_l += out;
            }
            if v.pan_right {
                mix_r += out;
            }
        }

        (mix_l, mix_r)
    }
}
