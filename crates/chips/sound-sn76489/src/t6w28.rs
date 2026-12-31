// SPDX-License-Identifier: MIT
//! Clean-room Toshiba **T6W28** dual-port stereo Programmable Sound Generator (PSG) for
//! SNK Neo Geo Pocket / Neo Geo Pocket Color (`sys-ngp`).
//!
//! ## Silicon Architecture
//! The Toshiba T6W28 is a custom stereo derivative of the TI SN76489A PSG clocked at
//! `3.072 MHz` (Z80 clock) with a `/16` internal prescaler (`CLOCK_DIVISOR = 16`). It exposes
//! two independent register write ports on the Z80 bus:
//!
//! - **Right Port (`$4000`, [`T6w28::write_right`])**: controls the 4-bit **Right** speaker
//!   attenuations for all 4 channels (`Tone 0..2` + `Noise`) and the **Noise** generator
//!   control register (`ch 3`, white/periodic mode + shift rate `0..=3`), with its own
//!   independent latch (`latched_channel_right`, `latched_is_volume_right`).
//! - **Left Port (`$4001`, [`T6w28::write_left`])**: controls the 4-bit **Left** speaker
//!   attenuations for all 4 channels (`Tone 0..2` + `Noise`) and the 3 10-bit square-wave
//!   **Tone** period registers (`ch 0..=2`), with its own independent latch
//!   (`latched_channel_left`, `latched_is_volume_left`).
//!
//! ## Tone & Noise Timing
//! - **3 Square-Wave Tone Channels (`ch 0..=2`)**: 10-bit down-counter period (`f_clock / (32 * N)`).
//!   Follows Toshiba T6W28 silicon reload behavior:
//!   - `period == 0` reloads `1` (identical to `period == 1`, oscillating ultrasonically at
//!     `f_clock / 32 = 96 kHz` rather than TI SN76489A's `1024` / `93.75 Hz` buzz).
//!   - `period == 1` reloads `1` and oscillates every `/16` PSG tick (`f_clock / 32`).
//!     (Unlike Sega DCSG, the Neo Geo Pocket provides dedicated dual 8-bit PCM DACs on `$A2`/`$A3`
//!     rather than relying on flat-high tone period `0`/`1` volume-DAC playback.)
//! - **1 LFSR Noise Channel (`ch 3`)**: 15-bit LFSR (`T6W28_LFSR_BITS = 15`) initialized to
//!   `T6W28_LFSR_SEED = 0x4000` (bit 14 set) on reset and on every noise control write.
//!   - White noise (`bit 2 = 1`): XOR feedback parity across `T6W28_LFSR_TAPS = 0x0003` (bits 0 & 1).
//!   - Periodic noise (`bit 2 = 0`): bit 0 circulates directly back into bit 14 (15-step cycle).
//!   - Shift rate (`bits 1..0`): `0` = `/512`, `1` = `/1024`, `2` = `/2048`, `3` = tracks
//!     Tone Channel 2's 10-bit period (`0` -> `1`, otherwise `tone_period[2]`).
//! - **Stereo Mixing**: Each of the 4 channels is independently attenuated for the Left and Right
//!   outputs via 4-bit `-2 dB/step` logarithmic attenuation (`0x0 = max`, `0xF = silence`),
//!   outputting symmetric zero-centered bipolar `±vol` levels for click-free host mixing
//!   (hardware silicon outputs unipolar `0..+vol` before AC coupling).

use crate::{CLOCK_DIVISOR, TI_LFSR_SEED, TI_LFSR_TAPS, VOLUME_LUT_F32, VOLUME_LUT_I16};

/// Toshiba T6W28 15-bit noise LFSR white-noise feedback tap mask (bits 0 and 1).
pub const T6W28_LFSR_TAPS: u16 = TI_LFSR_TAPS;

/// Toshiba T6W28 15-bit noise LFSR initial seed (bit 14 set).
pub const T6W28_LFSR_SEED: u16 = TI_LFSR_SEED;

/// Toshiba T6W28 noise LFSR width in bits (`15`).
pub const T6W28_LFSR_BITS: u8 = 15;

/// Fixed byte length of [`T6w28::to_bytes`] / [`T6w28::from_bytes`] binary snapshots.
pub const T6W28_STATE_BYTES: usize = 32;

/// Guest-only deterministic SaveState snapshot of [`T6w28`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct T6w28Snapshot {
    pub tone_period: [u16; 3],
    pub tone_counter: [u16; 3],
    pub tone_output: [bool; 3],
    pub volume_left: [u8; 4],
    pub volume_right: [u8; 4],
    pub noise_control: u8,
    pub noise_counter: u16,
    pub noise_flip: bool,
    pub noise_lfsr: u16,
    pub latched_channel_left: u8,
    pub latched_is_volume_left: bool,
    pub latched_channel_right: u8,
    pub latched_is_volume_right: bool,
    pub prescaler: u8,
}

/// Clean-room Toshiba T6W28 dual-port stereo PSG chip state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct T6w28 {
    /// 10-bit tone period registers for channels `0..=2` (`0..=1023`), controlled via `write_left`.
    tone_period: [u16; 3],
    /// Countdown period counters for tone channels `0..=2`.
    tone_counter: [u16; 3],
    /// Current square-wave output polarity (`true` = `+1`, `false` = `-1`).
    tone_output: [bool; 3],
    /// Independent 4-bit Left-channel volume attenuation for `[Tone0, Tone1, Tone2, Noise]`
    /// (`0` = max volume, `15` = silence), controlled via `write_left`.
    volume_left: [u8; 4],
    /// Independent 4-bit Right-channel volume attenuation for `[Tone0, Tone1, Tone2, Noise]`
    /// (`0` = max volume, `15` = silence), controlled via `write_right`.
    volume_right: [u8; 4],
    /// 3-bit noise control register (`bit 2`: white/periodic, `bits 1..0`: shift rate select),
    /// controlled via `write_right`.
    noise_control: u8,
    /// Countdown counter for the noise generator clock.
    noise_counter: u16,
    /// Noise clock flip-flop (LFSR shifts on rising edge `false -> true`).
    noise_flip: bool,
    /// Current 15-bit LFSR state (bit 0 is the live noise output).
    noise_lfsr: u16,
    /// Left port (`$4001`) latched channel index (`0..=3`) for subsequent data-only writes.
    latched_channel_left: u8,
    /// Left port (`$4001`) latched register kind (`false` = tone/noise, `true` = volume).
    latched_is_volume_left: bool,
    /// Right port (`$4000`) latched channel index (`0..=3`) for subsequent data-only writes.
    latched_channel_right: u8,
    /// Right port (`$4000`) latched register kind (`false` = tone/noise, `true` = volume).
    latched_is_volume_right: bool,
    /// Input clock `/16` prescaler (`0..16`).
    prescaler: u8,
}

impl Default for T6w28 {
    fn default() -> Self {
        Self::new()
    }
}

impl T6w28 {
    /// Create a new Toshiba T6W28 instance in power-on reset state (all channels muted L/R,
    /// 15-bit LFSR seeded to `0x4000`, both port latches cleared).
    pub const fn new() -> Self {
        Self {
            tone_period: [0; 3],
            tone_counter: [0; 3],
            tone_output: [true; 3],
            volume_left: [0x0F; 4],
            volume_right: [0x0F; 4],
            noise_control: 0,
            noise_counter: 0,
            noise_flip: false,
            noise_lfsr: T6W28_LFSR_SEED,
            latched_channel_left: 0,
            latched_is_volume_left: false,
            latched_channel_right: 0,
            latched_is_volume_right: false,
            prescaler: 0,
        }
    }

    /// Reset all registers, counters, LFSR, left/right latches, and prescaler to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Write a byte to the T6W28 **Right** register port (Z80 `$4000`).
    ///
    /// Uses an independent latch (`latched_channel_right`, `latched_is_volume_right`):
    /// - Volume writes (`t = 1`, `ch 0..=3`): update `volume_right[ch]` (`0` = max, `15` = silent).
    /// - Noise writes (`t = 0`, `ch = 3`): update 3-bit `noise_control` and reload `noise_lfsr`
    ///   to `0x4000` (applies to both latch bytes and data-only bytes when noise is latched).
    /// - Tone frequency writes (`t = 0`, `ch 0..=2`): update only the Right port latch without
    ///   modifying the 3 square-wave tone generators (which belong to the Left port `$4001`).
    pub fn write_right(&mut self, val: u8) {
        if (val & 0x80) != 0 {
            let ch = (val >> 5) & 0x03;
            let is_vol = (val & 0x10) != 0;
            let data = val & 0x0F;
            self.latched_channel_right = ch;
            self.latched_is_volume_right = is_vol;

            if is_vol {
                self.volume_right[usize::from(ch)] = data;
            } else if ch == 3 {
                self.noise_control = data & 0x07;
                self.noise_lfsr = T6W28_LFSR_SEED;
            }
        } else {
            let ch = self.latched_channel_right;
            if self.latched_is_volume_right {
                self.volume_right[usize::from(ch)] = val & 0x0F;
            } else if ch == 3 {
                self.noise_control = val & 0x07;
                self.noise_lfsr = T6W28_LFSR_SEED;
            }
        }
    }

    /// Write a byte to the T6W28 **Left** register port (Z80 `$4001`).
    ///
    /// Uses an independent latch (`latched_channel_left`, `latched_is_volume_left`):
    /// - Volume writes (`t = 1`, `ch 0..=3`): update `volume_left[ch]` (`0` = max, `15` = silent).
    /// - Tone frequency writes (`t = 0`, `ch 0..=2`): latch byte writes low 4 bits and subsequent
    ///   data-only bytes write upper 6 bits of the 10-bit `tone_period[ch]`.
    /// - Noise writes (`t = 0`, `ch = 3`): update only the Left port latch without modifying
    ///   the noise generator (which belongs to the Right port `$4000`).
    pub fn write_left(&mut self, val: u8) {
        if (val & 0x80) != 0 {
            let ch = (val >> 5) & 0x03;
            let is_vol = (val & 0x10) != 0;
            let data = val & 0x0F;
            self.latched_channel_left = ch;
            self.latched_is_volume_left = is_vol;

            if is_vol {
                self.volume_left[usize::from(ch)] = data;
            } else if ch < 3 {
                let idx = usize::from(ch);
                self.tone_period[idx] = (self.tone_period[idx] & 0x03F0) | u16::from(data);
            }
        } else {
            let ch = self.latched_channel_left;
            if self.latched_is_volume_left {
                self.volume_left[usize::from(ch)] = val & 0x0F;
            } else if ch < 3 {
                let idx = usize::from(ch);
                self.tone_period[idx] =
                    (self.tone_period[idx] & 0x000F) | (u16::from(val & 0x3F) << 4);
            }
        }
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

    /// Return the 4-bit **Left** speaker volume attenuation for channel `ch` (`0..=3`, `0x0F` if `>= 4`).
    #[inline]
    pub const fn volume_left(&self, ch: usize) -> u8 {
        if ch < 4 {
            self.volume_left[ch]
        } else {
            0x0F
        }
    }

    /// Return the 4-bit **Right** speaker volume attenuation for channel `ch` (`0..=3`, `0x0F` if `>= 4`).
    #[inline]
    pub const fn volume_right(&self, ch: usize) -> u8 {
        if ch < 4 {
            self.volume_right[ch]
        } else {
            0x0F
        }
    }

    /// Return all 4 Left-channel 4-bit volume attenuations `[Tone0, Tone1, Tone2, Noise]`.
    #[inline]
    pub const fn volumes_left(&self) -> [u8; 4] {
        self.volume_left
    }

    /// Return all 4 Right-channel 4-bit volume attenuations `[Tone0, Tone1, Tone2, Noise]`.
    #[inline]
    pub const fn volumes_right(&self) -> [u8; 4] {
        self.volume_right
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

    /// Return the live 15-bit noise LFSR register state (bit 0 is the current noise output).
    #[inline]
    pub const fn noise_lfsr(&self) -> u16 {
        self.noise_lfsr
    }

    /// Return the live digital square-wave output polarities for tone channels `[0, 1, 2]`.
    #[inline]
    pub const fn tone_outputs(&self) -> [bool; 3] {
        self.tone_output
    }

    /// Return the live digital noise output bit (`(noise_lfsr & 1) != 0`).
    #[inline]
    pub const fn noise_output(&self) -> bool {
        (self.noise_lfsr & 1) != 0
    }

    /// Return the Left port (`$4001`) currently latched channel index (`0..=3`).
    #[inline]
    pub const fn latched_channel_left(&self) -> u8 {
        self.latched_channel_left
    }

    /// Return `true` if the Left port (`$4001`) has a volume register latched, `false` for tone/noise.
    #[inline]
    pub const fn latched_is_volume_left(&self) -> bool {
        self.latched_is_volume_left
    }

    /// Return the Right port (`$4000`) currently latched channel index (`0..=3`).
    #[inline]
    pub const fn latched_channel_right(&self) -> u8 {
        self.latched_channel_right
    }

    /// Return `true` if the Right port (`$4000`) has a volume register latched, `false` for tone/noise.
    #[inline]
    pub const fn latched_is_volume_right(&self) -> bool {
        self.latched_is_volume_right
    }

    /// Return the current `/16` input-clock prescaler remainder (`0..16`).
    #[inline]
    pub const fn prescaler(&self) -> u8 {
        self.prescaler
    }

    /// Advance the T6W28 by a single input clock cycle (`3.072 MHz` Z80 clock on Neo Geo Pocket).
    #[inline]
    pub fn tick(&mut self) {
        self.prescaler += 1;
        if self.prescaler >= CLOCK_DIVISOR {
            self.prescaler = 0;
            self.step_psg_tick();
        }
    }

    /// Advance the T6W28 by `cycles` input clock cycles.
    pub fn step_cycles(&mut self, cycles: u32) {
        let total = u64::from(self.prescaler) + u64::from(cycles);
        let div = u64::from(CLOCK_DIVISOR);
        let ticks = total / div;
        self.prescaler = (total % div) as u8;
        for _ in 0..ticks {
            self.step_psg_tick();
        }
    }

    /// Advance the T6W28 by `cycles` input clock cycles and return the stereo `f32` `(left, right)`
    /// sample averaged over all internal `/16` PSG ticks elapsed (or instantaneous sample if 0
    /// internal ticks elapsed).
    pub fn tick_stereo_f32(&mut self, cycles: u32) -> (f32, f32) {
        let total = u64::from(self.prescaler) + u64::from(cycles);
        let div = u64::from(CLOCK_DIVISOR);
        let ticks = total / div;
        self.prescaler = (total % div) as u8;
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

    /// Advance the T6W28 by `cycles` input clock cycles and return the stereo `i16` `(left, right)`
    /// sample averaged deterministically in pure integer arithmetic over all internal `/16` PSG
    /// ticks elapsed (or instantaneous sample if 0 internal ticks elapsed).
    pub fn tick_stereo_i16(&mut self, cycles: u32) -> (i16, i16) {
        let total = u64::from(self.prescaler) + u64::from(cycles);
        let div = u64::from(CLOCK_DIVISOR);
        let ticks = total / div;
        self.prescaler = (total % div) as u8;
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
        let denom = ticks as i64;
        ((sum_l / denom) as i16, (sum_r / denom) as i16)
    }

    /// Advance all 4 internal channels by one `/16` prescaled PSG tick.
    #[inline]
    pub fn step_psg_tick(&mut self) {
        // 1. Tone channels 0..=2 (Toshiba T6W28 reload: period 0 -> 1, matching period 1 at f_clock/32).
        for ch in 0..3 {
            if self.tone_counter[ch] > 0 {
                self.tone_counter[ch] -= 1;
            }
            if self.tone_counter[ch] == 0 {
                let period = self.tone_period[ch];
                self.tone_counter[ch] = if period == 0 { 1 } else { period };
                self.tone_output[ch] = !self.tone_output[ch];
            }
        }

        // 2. Noise channel (shift on rising edge of noise flip-flop -> /512, /1024, /2048, or Ch2).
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
            _ => {
                let p = self.tone_period[2];
                if p == 0 {
                    1
                } else {
                    p
                }
            }
        }
    }

    #[inline]
    fn shift_noise_lfsr(&mut self) {
        let feedback: u16 = if (self.noise_control & 0x04) != 0 {
            // White noise: parity of 15-bit T6W28 feedback taps `0x0003` (bits 0 and 1).
            ((self.noise_lfsr & T6W28_LFSR_TAPS).count_ones() & 1) as u16
        } else {
            // Periodic noise: bit 0 feeds directly back into bit 14.
            self.noise_lfsr & 1
        };
        self.noise_lfsr = ((self.noise_lfsr >> 1) | (feedback << 14)) & 0x7FFF;
    }

    #[inline]
    fn channel_outputs_for_volumes_f32(&self, volumes: &[u8; 4]) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for (ch, slot) in out.iter_mut().enumerate().take(3) {
            let vol = VOLUME_LUT_F32[usize::from(volumes[ch] & 0x0F)];
            if vol != 0.0 {
                *slot = if self.tone_output[ch] { vol } else { -vol };
            }
        }
        let nvol = VOLUME_LUT_F32[usize::from(volumes[3] & 0x0F)];
        if nvol != 0.0 {
            out[3] = if self.noise_output() { nvol } else { -nvol };
        }
        out
    }

    #[inline]
    const fn channel_outputs_for_volumes_i16(&self, volumes: &[u8; 4]) -> [i16; 4] {
        [
            signed_vol_i16(volumes[0], self.tone_output[0]),
            signed_vol_i16(volumes[1], self.tone_output[1]),
            signed_vol_i16(volumes[2], self.tone_output[2]),
            signed_vol_i16(volumes[3], self.noise_output()),
        ]
    }

    /// Return instantaneous per-channel signed **Left** outputs `[Tone0, Tone1, Tone2, Noise]`
    /// in `-1.0..=1.0`, attenuated by `volume_left[0..4]`.
    #[inline]
    pub fn channel_outputs_left_f32(&self) -> [f32; 4] {
        self.channel_outputs_for_volumes_f32(&self.volume_left)
    }

    /// Return instantaneous per-channel signed **Right** outputs `[Tone0, Tone1, Tone2, Noise]`
    /// in `-1.0..=1.0`, attenuated by `volume_right[0..4]`.
    #[inline]
    pub fn channel_outputs_right_f32(&self) -> [f32; 4] {
        self.channel_outputs_for_volumes_f32(&self.volume_right)
    }

    /// Return instantaneous per-channel signed **Left** integer outputs `[Tone0, Tone1, Tone2, Noise]`
    /// scaled to `[-8191, +8191]`, attenuated by `volume_left[0..4]`.
    #[inline]
    pub const fn channel_outputs_left_i16(&self) -> [i16; 4] {
        self.channel_outputs_for_volumes_i16(&self.volume_left)
    }

    /// Return instantaneous per-channel signed **Right** integer outputs `[Tone0, Tone1, Tone2, Noise]`
    /// scaled to `[-8191, +8191]`, attenuated by `volume_right[0..4]`.
    #[inline]
    pub const fn channel_outputs_right_i16(&self) -> [i16; 4] {
        self.channel_outputs_for_volumes_i16(&self.volume_right)
    }

    /// Return instantaneous mixed stereo `f32` `(left, right)` in `-1.0..=1.0`, mixing all 4
    /// channels with their independent Left (`volume_left[0..4]`) and Right (`volume_right[0..4]`)
    /// 4-bit logarithmic attenuations.
    #[inline]
    pub fn sample_stereo_f32(&self) -> (f32, f32) {
        let [l0, l1, l2, l3] = self.channel_outputs_left_f32();
        let [r0, r1, r2, r3] = self.channel_outputs_right_f32();
        ((l0 + l1 + l2 + l3) * 0.25, (r0 + r1 + r2 + r3) * 0.25)
    }

    /// Return instantaneous mixed stereo `i16` `(left, right)` in `[-32764, +32764]`, mixing all 4
    /// channels with their independent Left (`volume_left[0..4]`) and Right (`volume_right[0..4]`)
    /// 4-bit logarithmic attenuations.
    #[inline]
    pub const fn sample_stereo_i16(&self) -> (i16, i16) {
        let [l0, l1, l2, l3] = self.channel_outputs_left_i16();
        let [r0, r1, r2, r3] = self.channel_outputs_right_i16();
        let left = l0 as i32 + l1 as i32 + l2 as i32 + l3 as i32;
        let right = r0 as i32 + r1 as i32 + r2 as i32 + r3 as i32;
        (left as i16, right as i16)
    }

    /// Capture a guest-only deterministic [`T6w28Snapshot`] for SaveState serialization.
    #[inline]
    pub const fn save_snapshot(&self) -> T6w28Snapshot {
        T6w28Snapshot {
            tone_period: self.tone_period,
            tone_counter: self.tone_counter,
            tone_output: self.tone_output,
            volume_left: self.volume_left,
            volume_right: self.volume_right,
            noise_control: self.noise_control,
            noise_counter: self.noise_counter,
            noise_flip: self.noise_flip,
            noise_lfsr: self.noise_lfsr,
            latched_channel_left: self.latched_channel_left,
            latched_is_volume_left: self.latched_is_volume_left,
            latched_channel_right: self.latched_channel_right,
            latched_is_volume_right: self.latched_is_volume_right,
            prescaler: self.prescaler,
        }
    }

    /// Restore complete chip state from a [`T6w28Snapshot`], sanitizing bitfield widths.
    pub fn load_snapshot(&mut self, snap: &T6w28Snapshot) {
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
        self.volume_left = [
            snap.volume_left[0] & 0x0F,
            snap.volume_left[1] & 0x0F,
            snap.volume_left[2] & 0x0F,
            snap.volume_left[3] & 0x0F,
        ];
        self.volume_right = [
            snap.volume_right[0] & 0x0F,
            snap.volume_right[1] & 0x0F,
            snap.volume_right[2] & 0x0F,
            snap.volume_right[3] & 0x0F,
        ];
        self.noise_control = snap.noise_control & 0x07;
        self.noise_counter = snap.noise_counter & 0x07FF;
        self.noise_flip = snap.noise_flip;
        self.noise_lfsr = snap.noise_lfsr & 0x7FFF;
        self.latched_channel_left = snap.latched_channel_left & 0x03;
        self.latched_is_volume_left = snap.latched_is_volume_left;
        self.latched_channel_right = snap.latched_channel_right & 0x03;
        self.latched_is_volume_right = snap.latched_is_volume_right;
        self.prescaler = snap.prescaler % CLOCK_DIVISOR;
    }

    /// Alias for [`T6w28::save_snapshot`] matching [`crate::Sn76489::snapshot`].
    #[inline]
    pub const fn snapshot(&self) -> T6w28Snapshot {
        self.save_snapshot()
    }

    /// Alias for [`T6w28::load_snapshot`] matching [`crate::Sn76489::restore`].
    #[inline]
    pub fn restore(&mut self, snap: &T6w28Snapshot) {
        self.load_snapshot(snap);
    }

    /// Serialize complete T6W28 state into a deterministic 32-byte little-endian binary snapshot.
    pub fn to_bytes(&self) -> [u8; T6W28_STATE_BYTES] {
        let mut out = [0u8; T6W28_STATE_BYTES];
        out[0] = self.prescaler;
        out[1..3].copy_from_slice(&self.tone_period[0].to_le_bytes());
        out[3..5].copy_from_slice(&self.tone_period[1].to_le_bytes());
        out[5..7].copy_from_slice(&self.tone_period[2].to_le_bytes());
        out[7..9].copy_from_slice(&self.tone_counter[0].to_le_bytes());
        out[9..11].copy_from_slice(&self.tone_counter[1].to_le_bytes());
        out[11..13].copy_from_slice(&self.tone_counter[2].to_le_bytes());
        out[13..17].copy_from_slice(&self.volume_left);
        out[17..21].copy_from_slice(&self.volume_right);
        out[21] = self.noise_control;
        out[22..24].copy_from_slice(&self.noise_counter.to_le_bytes());
        out[24..26].copy_from_slice(&self.noise_lfsr.to_le_bytes());
        out[26] = (self.latched_channel_left & 0x03) | ((self.latched_channel_right & 0x03) << 2);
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
        if self.latched_is_volume_left {
            flags |= 1 << 4;
        }
        if self.latched_is_volume_right {
            flags |= 1 << 5;
        }
        out[27] = flags;
        out
    }

    /// Restore T6W28 state from a 32-byte snapshot produced by [`T6w28::to_bytes`].
    pub fn from_bytes(bytes: &[u8; T6W28_STATE_BYTES]) -> Self {
        let latches = bytes[26];
        let flags = bytes[27];
        let snap = T6w28Snapshot {
            tone_period: [
                u16::from_le_bytes([bytes[1], bytes[2]]),
                u16::from_le_bytes([bytes[3], bytes[4]]),
                u16::from_le_bytes([bytes[5], bytes[6]]),
            ],
            tone_counter: [
                u16::from_le_bytes([bytes[7], bytes[8]]),
                u16::from_le_bytes([bytes[9], bytes[10]]),
                u16::from_le_bytes([bytes[11], bytes[12]]),
            ],
            tone_output: [
                (flags & (1 << 0)) != 0,
                (flags & (1 << 1)) != 0,
                (flags & (1 << 2)) != 0,
            ],
            volume_left: [bytes[13], bytes[14], bytes[15], bytes[16]],
            volume_right: [bytes[17], bytes[18], bytes[19], bytes[20]],
            noise_control: bytes[21],
            noise_counter: u16::from_le_bytes([bytes[22], bytes[23]]),
            noise_flip: (flags & (1 << 3)) != 0,
            noise_lfsr: u16::from_le_bytes([bytes[24], bytes[25]]),
            latched_channel_left: latches & 0x03,
            latched_is_volume_left: (flags & (1 << 4)) != 0,
            latched_channel_right: (latches >> 2) & 0x03,
            latched_is_volume_right: (flags & (1 << 5)) != 0,
            prescaler: bytes[0],
        };
        let mut psg = Self::new();
        psg.load_snapshot(&snap);
        psg
    }
}

#[inline]
const fn signed_vol_i16(atten: u8, high: bool) -> i16 {
    let vol = VOLUME_LUT_I16[(atten & 0x0F) as usize];
    if vol == 0 {
        0
    } else if high {
        vol
    } else {
        -vol
    }
}
