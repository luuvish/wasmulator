// SPDX-License-Identifier: MIT
//! Clean-room TI SN76489 / Sega DCSG / Toshiba T6W28 Programmable Sound Generator (PSG).
//!
//! Shared between Sega Mega Drive (`sys-md`), Sega Master System / Game Gear (`sys-sms`),
//! Sega 32X (`sys-32x`), and SNK Neo Geo Pocket / Color (`sys-ngp` via [`T6w28`]).
//!
//! - [`Sn76489`]: 3 10-bit square-wave tone channels (with exact Sega zero/one period flat-high
//!   PCM playback behavior), 1 periodic/white LFSR noise channel (exact Sega 16-bit tapped
//!   feedback `0x0009` and TI 15-bit `0x0003` variant), 4-bit logarithmic volume attenuation
//!   (`2 dB/step`, `0xF = silence`), latch/data register write protocol, Game Gear stereo panning
//!   register (`$06`), deterministic stereo `f32`/`i16` sample generation, and guest-only
//!   SaveState snapshots.
//! - [`T6w28`]: Toshiba T6W28 dual-port stereo PSG (`write_right` `$4000` for right-channel
//!   volumes & 15-bit LFSR noise control, `write_left` `$4001` for left-channel volumes & 3
//!   square-wave tone periods, independent L/R latches & soft-panning 4-bit attenuations).

#![no_std]
#![forbid(unsafe_code)]

mod t6w28;

pub use t6w28::{
    T6w28, T6w28Snapshot, T6W28_LFSR_BITS, T6W28_LFSR_SEED, T6W28_LFSR_TAPS, T6W28_STATE_BYTES,
};

/// Input clock prescaler divisor (`f_internal = f_clock / 16`).
///
/// Full tone square-wave frequency is `f_clock / (32 * period)`.
/// Fixed noise shift rates are `f_clock / 512`, `f_clock / 1024`, and `f_clock / 2048`.
pub const CLOCK_DIVISOR: u8 = 16;

/// Sega VDP-integrated DCSG 16-bit noise LFSR white-noise feedback tap mask (bits 0 and 3).
pub const SEGA_LFSR_TAPS: u16 = 0x0009;

/// Sega VDP-integrated DCSG 16-bit noise LFSR initial seed (bit 15 set).
pub const SEGA_LFSR_SEED: u16 = 0x8000;

/// Original Texas Instruments SN76489 15-bit noise LFSR white-noise feedback tap mask (bits 0 and 1).
pub const TI_LFSR_TAPS: u16 = 0x0003;

/// Original Texas Instruments SN76489 15-bit noise LFSR initial seed (bit 14 set).
pub const TI_LFSR_SEED: u16 = 0x4000;

/// Power-on default for the Game Gear `$06` stereo panning register (all 4 channels routed L+R).
pub const DEFAULT_STEREO_PAN: u8 = 0xFF;

/// 16-level logarithmic volume attenuation table (`10^(-2 * k / 20)` = `-2 dB/step`, `0xF = silence`).
pub const VOLUME_LUT_F32: [f32; 16] = [
    1.0,
    0.794_328_2,
    0.630_957_37,
    0.501_187_2,
    0.398_107_17,
    0.316_227_76,
    0.251_188_64,
    0.199_526_24,
    0.158_489_32,
    0.125_892_55,
    0.1,
    0.079_432_82,
    0.063_095_73,
    0.050_118_724,
    0.039_810_717,
    0.0,
];

/// Per-channel 16-bit signed integer DAC volume steps (`-2 dB/step`, `0xF = 0`, max `8191` so
/// summing all 4 channels stays within `[-32764, +32764]` with zero overflow).
pub const VOLUME_LUT_I16: [i16; 16] = [
    8191, 6506, 5168, 4105, 3261, 2590, 2057, 1634, 1298, 1031, 819, 651, 517, 411, 326, 0,
];

/// Hardware silicon variant selecting LFSR topology and tone period `0`/`1` edge behavior.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Sn76489Variant {
    /// Sega VDP-integrated DCSG (Master System, Game Gear, Mega Drive):
    /// 16-bit LFSR with `0x0009` taps (`seed = 0x8000`) and flat-high `+1` tone output for
    /// period `0` or `1` (used for 4-bit volume-DAC PCM sample playback).
    #[default]
    SegaDcsg,
    /// Original Texas Instruments SN76489 / SN76489A (SG-1000, ColecoVision, BBC Micro):
    /// 15-bit LFSR with `0x0003` taps (`seed = 0x4000`), tone period `0` acts as `1024`,
    /// and tone period `1` oscillates normally at `f_clock / 32`.
    TiSn76489,
}

impl Sn76489Variant {
    /// White-noise LFSR feedback tap mask for this variant.
    #[inline]
    pub const fn lfsr_taps(self) -> u16 {
        match self {
            Self::SegaDcsg => SEGA_LFSR_TAPS,
            Self::TiSn76489 => TI_LFSR_TAPS,
        }
    }

    /// Initial LFSR seed loaded on reset and on every noise control register write.
    #[inline]
    pub const fn lfsr_seed(self) -> u16 {
        match self {
            Self::SegaDcsg => SEGA_LFSR_SEED,
            Self::TiSn76489 => TI_LFSR_SEED,
        }
    }

    /// LFSR register width in bits (`16` for Sega DCSG, `15` for TI SN76489).
    #[inline]
    pub const fn lfsr_bits(self) -> u8 {
        match self {
            Self::SegaDcsg => 16,
            Self::TiSn76489 => 15,
        }
    }

    #[inline]
    const fn to_u8(self) -> u8 {
        match self {
            Self::SegaDcsg => 0,
            Self::TiSn76489 => 1,
        }
    }

    #[inline]
    const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::TiSn76489,
            _ => Self::SegaDcsg,
        }
    }
}

/// Guest-only deterministic SaveState snapshot of [`Sn76489`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sn76489Snapshot {
    pub variant: Sn76489Variant,
    pub tone_period: [u16; 3],
    pub tone_counter: [u16; 3],
    pub tone_output: [bool; 3],
    pub volume: [u8; 4],
    pub noise_control: u8,
    pub noise_counter: u16,
    pub noise_flip: bool,
    pub noise_lfsr: u16,
    pub stereo: u8,
    pub latched_channel: u8,
    pub latched_is_volume: bool,
    pub prescaler: u8,
}

/// Clean-room TI SN76489 / Sega DCSG PSG chip state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sn76489 {
    variant: Sn76489Variant,
    /// 10-bit tone period registers for channels 0..=2 (`0..=1023`).
    tone_period: [u16; 3],
    /// Countdown period counters for tone channels 0..=2.
    tone_counter: [u16; 3],
    /// Current square-wave output polarity (`true` = `+1`, `false` = `-1`).
    tone_output: [bool; 3],
    /// 4-bit volume attenuation for all 4 channels (`0` = max volume, `15` = silence).
    volume: [u8; 4],
    /// 3-bit noise control register (`bit 2`: white/periodic, `bits 1..0`: shift rate select).
    noise_control: u8,
    /// Countdown counter for the noise generator clock.
    noise_counter: u16,
    /// Noise clock flip-flop (LFSR shifts on rising edge `false -> true`).
    noise_flip: bool,
    /// Current LFSR state (bit 0 is the live noise output).
    noise_lfsr: u16,
    /// Game Gear stereo panning register (`$06`): bits `0..=3` = R ch0..3, bits `4..=7` = L ch0..3.
    stereo: u8,
    /// Latched channel index (`0..=3`) for subsequent data-only writes.
    latched_channel: u8,
    /// Latched register kind (`false` = tone/noise, `true` = volume) for data-only writes.
    latched_is_volume: bool,
    /// Input clock `/16` prescaler (`0..16`).
    prescaler: u8,
}

impl Default for Sn76489 {
    fn default() -> Self {
        Self::new_sega()
    }
}

impl Sn76489 {
    /// Create a new SN76489 / DCSG instance in power-on reset state.
    pub const fn new(variant: Sn76489Variant) -> Self {
        Self {
            variant,
            tone_period: [0; 3],
            tone_counter: [0; 3],
            tone_output: [true; 3],
            volume: [0x0F; 4],
            noise_control: 0,
            noise_counter: 0,
            noise_flip: false,
            noise_lfsr: variant.lfsr_seed(),
            stereo: DEFAULT_STEREO_PAN,
            latched_channel: 0,
            latched_is_volume: false,
            prescaler: 0,
        }
    }

    /// Create a Sega DCSG instance (Master System, Game Gear, Mega Drive).
    pub const fn new_sega() -> Self {
        Self::new(Sn76489Variant::SegaDcsg)
    }

    /// Create an original TI SN76489 instance (SG-1000 / ColecoVision).
    pub const fn new_ti() -> Self {
        Self::new(Sn76489Variant::TiSn76489)
    }

    /// Reset all registers, counters, LFSR, latch, prescaler, and stereo panning to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new(self.variant);
    }

    /// Return the configured silicon variant.
    #[inline]
    pub const fn variant(&self) -> Sn76489Variant {
        self.variant
    }

    /// Write a byte to the PSG register port using the SN76489 latch/data protocol.
    ///
    /// - Bit 7 = `1` (Latch/Data): `1 c c t d d d d` latches channel `cc` (`0..=3`), type `t`
    ///   (`0` = tone/noise, `1` = volume attenuation), and writes the low 4 bits `dddd`.
    /// - Bit 7 = `0` (Data-only): `0 _ d d d d d d` updates the currently latched register:
    ///   - Tone (`ch 0..=2`, `t = 0`): writes upper 6 bits of the 10-bit tone period.
    ///   - Volume (`t = 1`): writes low 4 bits to the latched channel's attenuation.
    ///   - Noise (`ch = 3`, `t = 0`): writes low 3 bits to noise control and reloads the LFSR.
    pub fn write(&mut self, val: u8) {
        if (val & 0x80) != 0 {
            let ch = (val >> 5) & 0x03;
            let is_vol = (val & 0x10) != 0;
            let data = val & 0x0F;
            self.latched_channel = ch;
            self.latched_is_volume = is_vol;

            if is_vol {
                self.volume[usize::from(ch)] = data;
            } else if ch < 3 {
                let idx = usize::from(ch);
                self.tone_period[idx] = (self.tone_period[idx] & 0x03F0) | u16::from(data);
            } else {
                self.noise_control = data & 0x07;
                self.noise_lfsr = self.variant.lfsr_seed();
            }
        } else {
            let ch = self.latched_channel;
            if self.latched_is_volume {
                self.volume[usize::from(ch)] = val & 0x0F;
            } else if ch < 3 {
                let idx = usize::from(ch);
                self.tone_period[idx] =
                    (self.tone_period[idx] & 0x000F) | (u16::from(val & 0x3F) << 4);
            } else {
                self.noise_control = val & 0x07;
                self.noise_lfsr = self.variant.lfsr_seed();
            }
        }
    }

    /// Write the Game Gear stereo panning register (`$06`).
    ///
    /// - Bits `0..=3`: enable Tone 0, Tone 1, Tone 2, Noise on the **Right** channel.
    /// - Bits `4..=7`: enable Tone 0, Tone 1, Tone 2, Noise on the **Left** channel.
    #[inline]
    pub fn write_stereo(&mut self, val: u8) {
        self.stereo = val;
    }

    /// Return the current Game Gear stereo panning register (`$06`).
    #[inline]
    pub const fn stereo(&self) -> u8 {
        self.stereo
    }

    /// Return the 10-bit tone period register for channel `ch` (`0..=2`, returns `0` if `>= 3`).
    #[inline]
    pub const fn tone_period(&self, ch: usize) -> u16 {
        if ch < 3 {
            self.tone_period[ch]
        } else {
            0
        }
    }

    /// Return the 4-bit volume attenuation register for channel `ch` (`0..=3`, `0x0F` if `>= 4`).
    #[inline]
    pub const fn volume(&self, ch: usize) -> u8 {
        if ch < 4 {
            self.volume[ch]
        } else {
            0x0F
        }
    }

    /// Return the 3-bit noise control register (`bit 2` = white/periodic, `bits 1..0` = shift rate).
    #[inline]
    pub const fn noise_control(&self) -> u8 {
        self.noise_control
    }

    /// Return `true` when white noise mode is selected (`noise_control` bit 2 = 1), `false` for periodic.
    #[inline]
    pub const fn noise_is_white(&self) -> bool {
        (self.noise_control & 0x04) != 0
    }

    /// Return the 2-bit noise shift rate selector (`0`=/512, `1`=/1024, `2`=/2048, `3`=Tone Ch2).
    #[inline]
    pub const fn noise_rate_select(&self) -> u8 {
        self.noise_control & 0x03
    }

    /// Return the live noise LFSR register state (bit 0 is the current noise output).
    #[inline]
    pub const fn noise_lfsr(&self) -> u16 {
        self.noise_lfsr
    }

    /// Return the effective digital output polarity for tone channels `[0, 1, 2]`.
    ///
    /// On [`Sn76489Variant::SegaDcsg`], a tone period of `0` or `1` forces constant `true` (`+1`)
    /// output for flat-high PCM playback.
    #[inline]
    pub const fn tone_outputs(&self) -> [bool; 3] {
        [
            self.effective_tone_output(0),
            self.effective_tone_output(1),
            self.effective_tone_output(2),
        ]
    }

    /// Return the live digital noise output bit (`(noise_lfsr & 1) != 0`).
    #[inline]
    pub const fn noise_output(&self) -> bool {
        (self.noise_lfsr & 1) != 0
    }

    /// Return the currently latched channel index (`0..=3`).
    #[inline]
    pub const fn latched_channel(&self) -> u8 {
        self.latched_channel
    }

    /// Return `true` if a volume register is currently latched, `false` for tone/noise.
    #[inline]
    pub const fn latched_is_volume(&self) -> bool {
        self.latched_is_volume
    }

    #[inline]
    const fn effective_tone_output(&self, ch: usize) -> bool {
        match self.variant {
            Sn76489Variant::SegaDcsg if self.tone_period[ch] <= 1 => true,
            _ => self.tone_output[ch],
        }
    }

    /// Advance the PSG by a single input clock cycle (typically `3.579545 MHz` NTSC).
    #[inline]
    pub fn tick(&mut self) {
        self.prescaler += 1;
        if self.prescaler >= CLOCK_DIVISOR {
            self.prescaler = 0;
            self.step_psg_tick();
        }
    }

    /// Advance the PSG by `cycles` input clock cycles.
    pub fn step_cycles(&mut self, cycles: u32) {
        let total = u32::from(self.prescaler) + cycles;
        let ticks = total / u32::from(CLOCK_DIVISOR);
        self.prescaler = (total % u32::from(CLOCK_DIVISOR)) as u8;
        for _ in 0..ticks {
            self.step_psg_tick();
        }
    }

    /// Advance the PSG by `cycles` input clock cycles and return the stereo `f32` `(left, right)`
    /// sample averaged over all internal `/16` PSG ticks elapsed (or instantaneous sample if 0
    /// internal ticks elapsed).
    pub fn tick_stereo_f32(&mut self, cycles: u32) -> (f32, f32) {
        let total = u32::from(self.prescaler) + cycles;
        let ticks = total / u32::from(CLOCK_DIVISOR);
        self.prescaler = (total % u32::from(CLOCK_DIVISOR)) as u8;
        if ticks == 0 {
            return self.sample_stereo_f32();
        }
        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;
        for _ in 0..ticks {
            self.step_psg_tick();
            let (l, r) = self.sample_stereo_f32();
            sum_l += l;
            sum_r += r;
        }
        let inv = 1.0 / (ticks as f32);
        (sum_l * inv, sum_r * inv)
    }

    /// Advance the PSG by `cycles` input clock cycles and return the stereo `i16` `(left, right)`
    /// sample averaged deterministically in pure integer arithmetic over all internal `/16` PSG
    /// ticks elapsed (or instantaneous sample if 0 internal ticks elapsed).
    pub fn tick_stereo_i16(&mut self, cycles: u32) -> (i16, i16) {
        let total = u32::from(self.prescaler) + cycles;
        let ticks = total / u32::from(CLOCK_DIVISOR);
        self.prescaler = (total % u32::from(CLOCK_DIVISOR)) as u8;
        if ticks == 0 {
            return self.sample_stereo_i16();
        }
        let mut sum_l = 0i64;
        let mut sum_r = 0i64;
        for _ in 0..ticks {
            self.step_psg_tick();
            let (l, r) = self.sample_stereo_i16();
            sum_l += i64::from(l);
            sum_r += i64::from(r);
        }
        let denom = i64::from(ticks);
        ((sum_l / denom) as i16, (sum_r / denom) as i16)
    }

    /// Advance all 4 internal channels by one `/16` prescaled PSG tick.
    #[inline]
    pub fn step_psg_tick(&mut self) {
        // 1. Tone channels 0..=2
        for ch in 0..3 {
            if self.tone_counter[ch] > 0 {
                self.tone_counter[ch] -= 1;
            }
            if self.tone_counter[ch] == 0 {
                let period = self.tone_period[ch];
                match self.variant {
                    Sn76489Variant::SegaDcsg => {
                        if period <= 1 {
                            self.tone_counter[ch] = 1;
                            self.tone_output[ch] = true;
                        } else {
                            self.tone_counter[ch] = period;
                            self.tone_output[ch] = !self.tone_output[ch];
                        }
                    }
                    Sn76489Variant::TiSn76489 => {
                        self.tone_counter[ch] = if period == 0 { 1024 } else { period };
                        self.tone_output[ch] = !self.tone_output[ch];
                    }
                }
            }
        }

        // 2. Noise channel (shift on rising edge of noise flip-flop -> /512, /1024, /2048, or Ch2)
        if self.noise_counter > 0 {
            self.noise_counter -= 1;
        }
        if self.noise_counter == 0 {
            self.noise_counter = self.noise_reload();
            self.noise_flip = !self.noise_flip;
            if self.noise_flip {
                self.shift_noise_lfsr();
            }
        }
    }

    #[inline]
    const fn noise_reload(&self) -> u16 {
        match self.noise_control & 0x03 {
            0 => 0x10, // 16 PSG ticks * 2 half-cycles * 16 clocks = /512
            1 => 0x20, // 32 PSG ticks * 2 half-cycles * 16 clocks = /1024
            2 => 0x40, // 64 PSG ticks * 2 half-cycles * 16 clocks = /2048
            _ => match self.variant {
                Sn76489Variant::SegaDcsg => {
                    let p = self.tone_period[2];
                    if p <= 1 {
                        1
                    } else {
                        p
                    }
                }
                Sn76489Variant::TiSn76489 => {
                    let p = self.tone_period[2];
                    if p == 0 {
                        1024
                    } else {
                        p
                    }
                }
            },
        }
    }

    #[inline]
    fn shift_noise_lfsr(&mut self) {
        let feedback: u16 = if (self.noise_control & 0x04) != 0 {
            // White noise: even/odd parity of tapped bits (`0x0009` on Sega 16-bit, `0x0003` on TI 15-bit).
            ((self.noise_lfsr & self.variant.lfsr_taps()).count_ones() & 1) as u16
        } else {
            // Periodic noise: bit 0 feeds directly back into the MSB.
            self.noise_lfsr & 1
        };

        match self.variant {
            Sn76489Variant::SegaDcsg => {
                self.noise_lfsr = (self.noise_lfsr >> 1) | (feedback << 15);
            }
            Sn76489Variant::TiSn76489 => {
                self.noise_lfsr = ((self.noise_lfsr >> 1) | (feedback << 14)) & 0x7FFF;
            }
        }
    }

    /// Return instantaneous per-channel signed outputs `[Tone0, Tone1, Tone2, Noise]` in `-1.0..=1.0`.
    ///
    /// Channels muted with attenuation `0xF` output exact `0.0`. Sega tone channels with period
    /// `0` or `1` output constant `+VOLUME_LUT_F32[atten]` for PCM sample playback.
    #[inline]
    pub fn channel_outputs_f32(&self) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for (ch, slot) in out.iter_mut().enumerate().take(3) {
            let vol = VOLUME_LUT_F32[usize::from(self.volume[ch] & 0x0F)];
            if vol != 0.0 {
                *slot = if self.effective_tone_output(ch) {
                    vol
                } else {
                    -vol
                };
            }
        }
        let nvol = VOLUME_LUT_F32[usize::from(self.volume[3] & 0x0F)];
        if nvol != 0.0 {
            out[3] = if self.noise_output() { nvol } else { -nvol };
        }
        out
    }

    /// Return instantaneous per-channel signed integer outputs `[Tone0, Tone1, Tone2, Noise]`
    /// scaled to `[-8191, +8191]` (sum of all 4 fits safely in `i16`).
    #[inline]
    pub const fn channel_outputs_i16(&self) -> [i16; 4] {
        let t0 = self.tone_channel_i16(0);
        let t1 = self.tone_channel_i16(1);
        let t2 = self.tone_channel_i16(2);
        let nvol = VOLUME_LUT_I16[(self.volume[3] & 0x0F) as usize];
        let n = if nvol == 0 {
            0
        } else if self.noise_output() {
            nvol
        } else {
            -nvol
        };
        [t0, t1, t2, n]
    }

    #[inline]
    const fn tone_channel_i16(&self, ch: usize) -> i16 {
        let vol = VOLUME_LUT_I16[(self.volume[ch] & 0x0F) as usize];
        if vol == 0 {
            0
        } else if self.effective_tone_output(ch) {
            vol
        } else {
            -vol
        }
    }

    /// Return instantaneous mixed stereo `f32` `(left, right)` in `-1.0..=1.0`, applying the Game
    /// Gear `$06` stereo panning enables (`0xFF` = centered stereo / mono-equivalent).
    #[inline]
    pub fn sample_stereo_f32(&self) -> (f32, f32) {
        let ch = self.channel_outputs_f32();
        let pan = self.stereo;
        let mut left = 0.0f32;
        let mut right = 0.0f32;
        for (i, &sample) in ch.iter().enumerate() {
            if (pan & (1 << (i + 4))) != 0 {
                left += sample;
            }
            if (pan & (1 << i)) != 0 {
                right += sample;
            }
        }
        (left * 0.25, right * 0.25)
    }

    /// Return instantaneous mixed stereo `i16` `(left, right)` in `[-32764, +32764]`, applying the
    /// Game Gear `$06` stereo panning enables.
    #[inline]
    pub const fn sample_stereo_i16(&self) -> (i16, i16) {
        let ch = self.channel_outputs_i16();
        let pan = self.stereo;
        let mut left: i32 = 0;
        let mut right: i32 = 0;
        let mut i = 0usize;
        while i < 4 {
            if (pan & (1 << (i + 4))) != 0 {
                left += ch[i] as i32;
            }
            if (pan & (1 << i)) != 0 {
                right += ch[i] as i32;
            }
            i += 1;
        }
        (left as i16, right as i16)
    }

    /// Return instantaneous mixed mono `f32` output in `-1.0..=1.0` (unpanned average of 4 channels).
    #[inline]
    pub fn sample_mono_f32(&self) -> f32 {
        let [t0, t1, t2, n] = self.channel_outputs_f32();
        (t0 + t1 + t2 + n) * 0.25
    }

    /// Return instantaneous mixed mono `i16` output in `[-32764, +32764]` (unpanned sum of 4 channels).
    #[inline]
    pub const fn sample_mono_i16(&self) -> i16 {
        let [t0, t1, t2, n] = self.channel_outputs_i16();
        (t0 as i32 + t1 as i32 + t2 as i32 + n as i32) as i16
    }

    /// Capture a guest-only deterministic [`Sn76489Snapshot`] for SaveState serialization.
    #[inline]
    pub const fn snapshot(&self) -> Sn76489Snapshot {
        Sn76489Snapshot {
            variant: self.variant,
            tone_period: self.tone_period,
            tone_counter: self.tone_counter,
            tone_output: self.tone_output,
            volume: self.volume,
            noise_control: self.noise_control,
            noise_counter: self.noise_counter,
            noise_flip: self.noise_flip,
            noise_lfsr: self.noise_lfsr,
            stereo: self.stereo,
            latched_channel: self.latched_channel,
            latched_is_volume: self.latched_is_volume,
            prescaler: self.prescaler,
        }
    }

    /// Restore complete chip state from a [`Sn76489Snapshot`].
    pub fn restore(&mut self, snap: &Sn76489Snapshot) {
        self.variant = snap.variant;
        self.tone_period = [
            snap.tone_period[0] & 0x03FF,
            snap.tone_period[1] & 0x03FF,
            snap.tone_period[2] & 0x03FF,
        ];
        self.tone_counter = [
            snap.tone_counter[0] & 0x07FF,
            snap.tone_counter[1] & 0x07FF,
            snap.tone_counter[2] & 0x07FF,
        ];
        self.tone_output = snap.tone_output;
        self.volume = [
            snap.volume[0] & 0x0F,
            snap.volume[1] & 0x0F,
            snap.volume[2] & 0x0F,
            snap.volume[3] & 0x0F,
        ];
        self.noise_control = snap.noise_control & 0x07;
        self.noise_counter = snap.noise_counter & 0x07FF;
        self.noise_flip = snap.noise_flip;
        self.noise_lfsr = match snap.variant {
            Sn76489Variant::SegaDcsg => snap.noise_lfsr,
            Sn76489Variant::TiSn76489 => snap.noise_lfsr & 0x7FFF,
        };
        self.stereo = snap.stereo;
        self.latched_channel = snap.latched_channel & 0x03;
        self.latched_is_volume = snap.latched_is_volume;
        self.prescaler = snap.prescaler % CLOCK_DIVISOR;
    }

    /// Serialize complete PSG state into a deterministic 32-byte little-endian binary snapshot.
    pub fn to_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0] = self.variant.to_u8();
        out[1] = self.prescaler;
        out[2..4].copy_from_slice(&self.tone_period[0].to_le_bytes());
        out[4..6].copy_from_slice(&self.tone_period[1].to_le_bytes());
        out[6..8].copy_from_slice(&self.tone_period[2].to_le_bytes());
        out[8..10].copy_from_slice(&self.tone_counter[0].to_le_bytes());
        out[10..12].copy_from_slice(&self.tone_counter[1].to_le_bytes());
        out[12..14].copy_from_slice(&self.tone_counter[2].to_le_bytes());
        out[14..18].copy_from_slice(&self.volume);
        out[18] = self.noise_control;
        out[19..21].copy_from_slice(&self.noise_counter.to_le_bytes());
        out[21..23].copy_from_slice(&self.noise_lfsr.to_le_bytes());
        out[23] = self.stereo;
        out[24] = self.latched_channel & 0x03;
        let mut flags = 0u8;
        if self.tone_output[0] {
            flags |= 1 << 0;
        }
        if self.tone_output[1] {
            flags |= 1 << 1;
        }
        if self.tone_output[2] {
            flags |= 1 << 2;
        }
        if self.noise_flip {
            flags |= 1 << 3;
        }
        if self.latched_is_volume {
            flags |= 1 << 4;
        }
        out[25] = flags;
        out
    }

    /// Restore PSG state from a 32-byte snapshot produced by [`Sn76489::to_bytes`].
    pub fn from_bytes(bytes: &[u8; 32]) -> Self {
        let variant = Sn76489Variant::from_u8(bytes[0]);
        let flags = bytes[25];
        let snap = Sn76489Snapshot {
            variant,
            tone_period: [
                u16::from_le_bytes([bytes[2], bytes[3]]),
                u16::from_le_bytes([bytes[4], bytes[5]]),
                u16::from_le_bytes([bytes[6], bytes[7]]),
            ],
            tone_counter: [
                u16::from_le_bytes([bytes[8], bytes[9]]),
                u16::from_le_bytes([bytes[10], bytes[11]]),
                u16::from_le_bytes([bytes[12], bytes[13]]),
            ],
            tone_output: [
                (flags & (1 << 0)) != 0,
                (flags & (1 << 1)) != 0,
                (flags & (1 << 2)) != 0,
            ],
            volume: [bytes[14], bytes[15], bytes[16], bytes[17]],
            noise_control: bytes[18],
            noise_counter: u16::from_le_bytes([bytes[19], bytes[20]]),
            noise_flip: (flags & (1 << 3)) != 0,
            noise_lfsr: u16::from_le_bytes([bytes[21], bytes[22]]),
            stereo: bytes[23],
            latched_channel: bytes[24],
            latched_is_volume: (flags & (1 << 4)) != 0,
            prescaler: bytes[1],
        };
        let mut psg = Self::new(variant);
        psg.restore(&snap);
        psg
    }
}
