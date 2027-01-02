// SPDX-License-Identifier: MIT
//! Complete clean-room Fujitsu FM Towns audio subsystem:
//! - **Ricoh RF5C68** (`wasmulator-sound-rf5c68`, `Rf5c68Variant::Rf5c68` @ `8.0 MHz`,
//!   8-channel 8-bit sign-magnitude PCM, 64 KiB banked Wave RAM `$C220_0000..$C220_1FFF` +
//!   I/O `$04F0..$04F8`)
//! - **Yamaha YM2612 OPN2** (`wasmulator-sound-opn`, `OpnVariant::Ym2612` @ `7.2 MHz` ->
//!   `50,000 Hz` internal FM rate, 6-channel FM + Ch6 DAC + Timer A/B IRQ, I/O `$04D8..$04DE`)
//! - **PIT Ch1 Beeper** square-wave tone generator (`$0060`)
//! - **Red Book CD-DA** stereo playback (`44,100 Hz` exact integer Bresenham mix)
//! - **Electronic Volume & Sound IRQ Control** (`$04E0..$04EC` -> PIC `IRQ13`)
//! - **48 kHz 16-tap+ SIMD Windowed-Sinc `DrcResampler`** with 1st-order DC blocker and
//!   hard clamp (`peak <= 1.0`, zero NaN/Inf).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_opn::{NoIoPorts, OpnChip, OpnSnapshot, OpnVariant};
use wasmulator_sound_rf5c68::{Rf5c68, Rf5c68Snapshot, RF5C68_FMTOWNS_CLOCK_8MHZ};

/// Authentic FM Towns YM2612 OPN2 master clock (`7.200 MHz` / `144` = exact `50,000 Hz`).
pub const FMTOWNS_YM2612_CLOCK_HZ: u32 = 7_200_000;
/// Exact internal native mixing rate (`50,000 Hz`).
pub const FMTOWNS_NATIVE_AUDIO_RATE_HZ: u32 = 50_000;
/// Red Book CD-DA native stereo sample rate (`44,100 Hz`).
pub const CDDA_RATE_HZ: u32 = 44_100;

/// Pre-allocated native stereo sample staging capacity (4096 stereo frames = 8192 `f32`).
const SAMPLE_BUF_CAPACITY: usize = 8192;
/// 1st-order DC-blocking high-pass coefficient at 50 kHz (~24 Hz cutoff).
const DC_BLOCK_ALPHA: f32 = 0.9970;

/// Serializable guest-only audio SaveState snapshot (includes full 64 KiB RF5C68 Wave RAM).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FmTownsAudioState {
    pub ym2612: OpnSnapshot,
    pub rf5c68: Rf5c68Snapshot,
    pub elec_vol: [u8; 8],
    #[serde(default = "default_elec_vol_mask")]
    pub elec_vol_en: u8,
    #[serde(default = "default_elec_vol_mask")]
    pub elec_vol_c32: u8,
    #[serde(default)]
    pub elec_vol_data_latch: u8,
    pub elec_vol_idx: u8,
    pub mute_reg: u8,
    pub irq_status: u8,
    pub irq_mask: u8,
    pub pcm_irq_status: u8,
    pub pcm_irq_mask: u8,
    pub cpu_cycle_accum: u64,
    pub cdda_accum: u64,
    pub cdda_hold_l: f32,
    pub cdda_hold_r: f32,
    pub beep_phase: f32,
    pub dc_prev_in_l: f32,
    pub dc_prev_out_l: f32,
    pub dc_prev_in_r: f32,
    pub dc_prev_out_r: f32,
    pub resampler: DrcResamplerSnapshot,
}

#[inline]
const fn default_elec_vol_mask() -> u8 {
    0xFF
}

/// Complete FM Towns audio engine mixing YM2612 + RF5C68 + CD-DA + PIT Beeper -> 48 kHz DRC.
pub struct FmTownsAudio {
    pub ym2612: OpnChip,
    pub rf5c68: Rf5c68,
    /// Fujitsu MB87078 Electronic Volume 6-bit per-channel attenuation (`0..=63`, `63` = 0 dB).
    /// Ch 0/1 = Line L/R, Ch 2/3 = CD-DA L/R, Ch 4/5 = FM/PCM L/R, Ch 6/7 = Aux L/R.
    pub elec_vol: [u8; 8],
    /// Per-channel MB87078 output enable bitmask (`bit i = 1` unmuted, `0` muted).
    pub elec_vol_en: u8,
    /// Per-channel MB87078 `C32` range bitmask (`bit i = 1` 0 dB range, `0` = -32 dB attenuation).
    pub elec_vol_c32: u8,
    /// Data byte staged via `$04E0` and latched into the selected channel on `$04E1` (`C0` bit 5).
    pub elec_vol_data_latch: u8,
    /// Last control byte written to `$04E1` (channel / `C32` / `EN` / `C0`).
    pub elec_vol_idx: u8,
    /// Sound mute / line control (`$04E7`/`$04E8`).
    pub mute_reg: u8,
    /// `$04E9` Sound IRQ status (`bit 0` = FM Timer IRQ, `bit 1` = PCM IRQ).
    pub irq_status: u8,
    /// `$04EA` Sound IRQ mask (`bit 0` = enable FM IRQ, `bit 1` = enable PCM IRQ).
    pub irq_mask: u8,
    /// `$04EB` PCM channel IRQ status (bits `7..0` = RF5C68 channels `7..0` loop/end events).
    pub pcm_irq_status: u8,
    /// `$04EC` PCM channel IRQ mask (bits `7..0` = enable RF5C68 channel IRQ).
    pub pcm_irq_mask: u8,

    /// Exact integer Bresenham accumulator stepping CPU cycles -> 50 kHz native samples.
    pub cpu_cycle_accum: u64,
    /// Exact integer Bresenham accumulator stepping 50 kHz -> 44.1 kHz CD-DA samples.
    pub cdda_accum: u64,
    pub cdda_hold_l: f32,
    pub cdda_hold_r: f32,
    /// PIT #0 Ch2 beeper phase accumulator (`0.0..1.0`).
    pub beep_phase: f32,

    /// 1st-order stereo DC-blocking filter state.
    dc_prev_in_l: f32,
    dc_prev_out_l: f32,
    dc_prev_in_r: f32,
    dc_prev_out_r: f32,

    /// Pre-allocated interleaved stereo staging buffer (`[L0, R0, L1, R1, ...]`).
    sample_buf: Vec<f32>,
    /// 16-tap+ SIMD windowed-Sinc 48 kHz Dynamic Rate Control resampler.
    resampler: DrcResampler,
}

impl Default for FmTownsAudio {
    fn default() -> Self {
        Self::new()
    }
}

impl FmTownsAudio {
    pub fn new() -> Self {
        let mut a = Self {
            ym2612: OpnChip::new(OpnVariant::Ym2612, FMTOWNS_YM2612_CLOCK_HZ),
            rf5c68: Rf5c68::new_fmtowns_8mhz(),
            elec_vol: [0x3F; 8], // Maximum default gain
            elec_vol_en: 0xFF,   // All channels unmuted by default
            elec_vol_c32: 0xFF,  // 0 dB normal attenuation range
            elec_vol_data_latch: 0x3F,
            elec_vol_idx: 0,
            mute_reg: 0x00,
            irq_status: 0,
            irq_mask: 0x03, // Enable FM + PCM IRQ by default
            pcm_irq_status: 0,
            pcm_irq_mask: 0,
            cpu_cycle_accum: 0,
            cdda_accum: 0,
            cdda_hold_l: 0.0,
            cdda_hold_r: 0.0,
            beep_phase: 0.0,
            dc_prev_in_l: 0.0,
            dc_prev_out_l: 0.0,
            dc_prev_in_r: 0.0,
            dc_prev_out_r: 0.0,
            sample_buf: Vec::with_capacity(SAMPLE_BUF_CAPACITY),
            resampler: DrcResampler::new(DrcConfig::default()),
        };
        a.resampler.set_rates(
            f64::from(FMTOWNS_NATIVE_AUDIO_RATE_HZ),
            f64::from(CANONICAL_SAMPLE_RATE_HZ),
        );
        a.reset();
        a
    }

    pub fn reset(&mut self) {
        self.ym2612.reset();
        self.rf5c68.reset();
        self.rf5c68.set_clock_hz(RF5C68_FMTOWNS_CLOCK_8MHZ);
        self.elec_vol = [0x3F; 8];
        self.elec_vol_en = 0xFF;
        self.elec_vol_c32 = 0xFF;
        self.elec_vol_data_latch = 0x3F;
        self.elec_vol_idx = 0;
        self.mute_reg = 0x00;
        self.irq_status = 0;
        self.irq_mask = 0x03;
        self.pcm_irq_status = 0;
        self.pcm_irq_mask = 0;
        self.cpu_cycle_accum = 0;
        self.cdda_accum = 0;
        self.cdda_hold_l = 0.0;
        self.cdda_hold_r = 0.0;
        self.beep_phase = 0.0;
        self.dc_prev_in_l = 0.0;
        self.dc_prev_out_l = 0.0;
        self.dc_prev_in_r = 0.0;
        self.dc_prev_out_r = 0.0;
        self.sample_buf.clear();
        self.resampler.reset();
    }

    /// Computes linear gain (`0.0..=1.0`) for MB87078 channel `ch` (`0..8`), honoring `EN` mute
    /// and `C32` (-32 dB attenuation) bits.
    #[inline]
    pub fn elec_vol_gain(&self, ch: usize) -> f32 {
        if ch >= 8 {
            return 1.0;
        }
        let bit = 1u8 << ch;
        if (self.elec_vol_en & bit) == 0 {
            return 0.0;
        }
        let base = f32::from(self.elec_vol[ch].min(63)) * (1.0 / 63.0);
        if (self.elec_vol_c32 & bit) == 0 {
            base * 0.025
        } else {
            base
        }
    }

    /// Reads FM Towns YM2612 (`$04D8..$04DE`), Electronic Volume/IRQ (`$04E0..$04EC`),
    /// or RF5C68 direct I/O mirror (`$04F0..$04FF`).
    pub fn read_io(&self, port: u16) -> u8 {
        match port {
            0x04D8 | 0x04DA | 0x04DC | 0x04DE => self.ym2612.read_status(),
            0x04E0 => self.elec_vol_data_latch,
            0x04E1 => self.elec_vol_idx,
            0x04E7 | 0x04E8 => self.mute_reg,
            0x04E9 => {
                let mut st = self.irq_status & 0x02;
                if self.ym2612.irq_pending() {
                    st |= 0x01;
                }
                st
            }
            0x04EA => self.irq_mask,
            0x04EB => self.pcm_irq_status,
            0x04EC => self.pcm_irq_mask,
            0x04F0..=0x04FF => self.rf5c68.read_reg((port - 0x04F0) as u8),
            _ => 0xFF,
        }
    }

    /// Writes FM Towns YM2612 (`$04D8..$04DE`), Electronic Volume/IRQ (`$04E0..$04EC`),
    /// or RF5C68 direct I/O mirror (`$04F0..$04F8`).
    pub fn write_io(&mut self, port: u16, val: u8) {
        let mut io = NoIoPorts;
        match port {
            0x04D8 => self.ym2612.write_addr_port0(val),
            0x04DA => {
                self.ym2612.write_data_port0(val, &mut io);
                if self.ym2612.irq_pending() {
                    self.irq_status |= 0x01;
                } else {
                    self.irq_status &= !0x01;
                }
            }
            0x04DC => self.ym2612.write_addr_port1(val),
            0x04DE => {
                self.ym2612.write_data_port1(val, &mut io);
                if self.ym2612.irq_pending() {
                    self.irq_status |= 0x01;
                } else {
                    self.irq_status &= !0x01;
                }
            }
            // Authentic Fujitsu MB87078 Electronic Volume:
            // `$04E0` stages 6-bit volume data (`0..=63`);
            // `$04E1` selects channel (`bits 1..0` + `bit 4` chip select -> `0..7`),
            // updates `C32` (`bit 2`), `EN` unmute (`bit 3`), and latches staged data when `C0` (`bit 5`) is set.
            0x04E0 => {
                self.elec_vol_data_latch = val & 0x3F;
            }
            0x04E1 => {
                self.elec_vol_idx = val;
                let ch = usize::from((val & 0x03) | ((val & 0x10) >> 2));
                let bit = 1u8 << ch;
                if (val & 0x04) != 0 {
                    self.elec_vol_c32 |= bit;
                } else {
                    self.elec_vol_c32 &= !bit;
                }
                if (val & 0x08) != 0 {
                    self.elec_vol_en |= bit;
                } else {
                    self.elec_vol_en &= !bit;
                }
                if (val & 0x20) != 0 {
                    self.elec_vol[ch] = self.elec_vol_data_latch & 0x3F;
                }
            }
            0x04E7 | 0x04E8 => self.mute_reg = val,
            0x04E9 => {
                self.irq_status &= !val;
                if (val & 0x02) != 0 {
                    self.pcm_irq_status = 0;
                }
            }
            0x04EA => self.irq_mask = val & 0x03,
            0x04EB => {
                self.pcm_irq_status &= !val;
                if (self.pcm_irq_status & self.pcm_irq_mask) == 0 {
                    self.irq_status &= !0x02;
                }
            }
            0x04EC => {
                self.pcm_irq_mask = val;
                if (self.pcm_irq_status & self.pcm_irq_mask) == 0 {
                    self.irq_status &= !0x02;
                }
            }
            0x04F0..=0x04F8 => self.rf5c68.write_reg((port - 0x04F0) as u8, val),
            _ => {}
        }
    }

    /// Returns `true` when composite Sound IRQ13 (YM2612 Timer A/B or RF5C68 PCM) is pending.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        let fm_irq = self.ym2612.irq_pending() && (self.irq_mask & 0x01) != 0;
        let pcm_irq = (self.irq_status & 0x02) != 0 && (self.irq_mask & 0x02) != 0;
        fm_irq || pcm_irq
    }

    /// Advances YM2612, RF5C68, CD-DA, and PIT beeper by `cpu_cycles` at `cpu_clock_hz`.
    /// Returns `true` if Sound IRQ13 is active after stepping.
    pub fn step_cycles<F: FnMut() -> (i16, i16)>(
        &mut self,
        cpu_cycles: u32,
        cpu_clock_hz: u32,
        beeper_hz: f32,
        mut next_cdda_sample: F,
    ) -> bool {
        let denom = u64::from(cpu_clock_hz.max(1));
        self.cpu_cycle_accum += u64::from(cpu_cycles) * u64::from(FMTOWNS_NATIVE_AUDIO_RATE_HZ);
        let native_samples = (self.cpu_cycle_accum / denom) as u32;
        self.cpu_cycle_accum %= denom;

        if native_samples == 0 {
            return self.irq_pending();
        }

        let mut io = NoIoPorts;
        // Authentic FM Towns MB87078 wiring: Ch 2/3 = CD-DA L/R, Ch 4/5 = FM/PCM L/R.
        let cdda_gain_l = self.elec_vol_gain(2);
        let cdda_gain_r = self.elec_vol_gain(3);
        let fmpcm_gain_l = self.elec_vol_gain(4);
        let fmpcm_gain_r = self.elec_vol_gain(5);
        let muted = (self.mute_reg & 0x01) != 0;
        let beep_step = if beeper_hz > 15.0 && beeper_hz < 20_000.0 {
            beeper_hz / (FMTOWNS_NATIVE_AUDIO_RATE_HZ as f32)
        } else {
            0.0
        };

        for _ in 0..native_samples {
            // 1. YM2612 6-ch FM + Ch6 DAC + Timers A/B at native 50 kHz
            let (fm_l, fm_r) = self.ym2612.step_sample(&mut io);

            // 2. Ricoh RF5C68 8-ch 8-bit sign-magnitude PCM via exact integer Bresenham
            let (pcm_l, pcm_r) = self
                .rf5c68
                .step_host_sample_f32(FMTOWNS_NATIVE_AUDIO_RATE_HZ);

            // 3. Red Book CD-DA stereo (44.1 kHz -> 50 kHz exact integer Bresenham)
            self.cdda_accum += u64::from(CDDA_RATE_HZ);
            if self.cdda_accum >= u64::from(FMTOWNS_NATIVE_AUDIO_RATE_HZ) {
                self.cdda_accum -= u64::from(FMTOWNS_NATIVE_AUDIO_RATE_HZ);
                let (cl, cr) = next_cdda_sample();
                self.cdda_hold_l = f32::from(cl) * (1.0 / 32_768.0);
                self.cdda_hold_r = f32::from(cr) * (1.0 / 32_768.0);
            }

            // 4. PIT #0 Ch2 hardware beeper
            let beep = if beep_step > 0.0 {
                self.beep_phase += beep_step;
                if self.beep_phase >= 1.0 {
                    self.beep_phase -= 1.0;
                }
                if self.beep_phase < 0.5 {
                    0.12f32
                } else {
                    -0.12f32
                }
            } else {
                0.0
            };

            let (raw_l, raw_r) = if muted {
                (0.0f32, 0.0f32)
            } else {
                (
                    (fm_l * 0.55 + pcm_l * 0.65) * fmpcm_gain_l
                        + self.cdda_hold_l * cdda_gain_l * 0.55
                        + beep,
                    (fm_r * 0.55 + pcm_r * 0.65) * fmpcm_gain_r
                        + self.cdda_hold_r * cdda_gain_r * 0.55
                        + beep,
                )
            };

            // 1st-order DC blocker + finite hard clamp
            let out_l = raw_l - self.dc_prev_in_l + DC_BLOCK_ALPHA * self.dc_prev_out_l;
            self.dc_prev_in_l = raw_l;
            self.dc_prev_out_l = if out_l.is_finite() { out_l } else { 0.0 };

            let out_r = raw_r - self.dc_prev_in_r + DC_BLOCK_ALPHA * self.dc_prev_out_r;
            self.dc_prev_in_r = raw_r;
            self.dc_prev_out_r = if out_r.is_finite() { out_r } else { 0.0 };

            if self.sample_buf.len() + 2 <= SAMPLE_BUF_CAPACITY {
                self.sample_buf.push(self.dc_prev_out_l.clamp(-1.0, 1.0));
                self.sample_buf.push(self.dc_prev_out_r.clamp(-1.0, 1.0));
            }
        }

        if self.ym2612.irq_pending() {
            self.irq_status |= 0x01;
        } else {
            self.irq_status &= !0x01;
        }

        // Wire Ricoh RF5C68 `$FF` loop sentinel / 4 KiB bank-wrap events into `$04EB` & `$04E9` bit 1
        let loop_events = self.rf5c68.take_loop_event_mask();
        let masked_pcm = loop_events & self.pcm_irq_mask;
        if masked_pcm != 0 {
            self.pcm_irq_status |= masked_pcm;
            self.irq_status |= 0x02;
        }
        self.irq_pending()
    }

    /// Resamples accumulated native stereo frames through the 16-tap+ SIMD windowed-Sinc
    /// `DrcResampler` into `sink`, returning the exact count of 48 kHz stereo frames written.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let target_rate = sink.sample_rate_hz().max(8_000);
        self.resampler.set_rates(
            f64::from(FMTOWNS_NATIVE_AUDIO_RATE_HZ),
            f64::from(target_rate),
        );
        self.resampler.update_drc(drc_fill_ratio);
        let mut count_sink = CountingAudioSink {
            inner: sink,
            frames_written: 0,
        };
        if !self.sample_buf.is_empty() {
            for pair in self.sample_buf.chunks_exact(2) {
                self.resampler
                    .push_stereo(pair[0], pair[1], &mut count_sink);
            }
            self.resampler.flush(&mut count_sink);
            self.sample_buf.clear();
        }
        count_sink.frames_written
    }

    pub fn save_state(&self) -> FmTownsAudioState {
        FmTownsAudioState {
            ym2612: self.ym2612.save_snapshot(),
            rf5c68: self.rf5c68.save_snapshot(),
            elec_vol: self.elec_vol,
            elec_vol_en: self.elec_vol_en,
            elec_vol_c32: self.elec_vol_c32,
            elec_vol_data_latch: self.elec_vol_data_latch,
            elec_vol_idx: self.elec_vol_idx,
            mute_reg: self.mute_reg,
            irq_status: self.irq_status,
            irq_mask: self.irq_mask,
            pcm_irq_status: self.pcm_irq_status,
            pcm_irq_mask: self.pcm_irq_mask,
            cpu_cycle_accum: self.cpu_cycle_accum,
            cdda_accum: self.cdda_accum,
            cdda_hold_l: self.cdda_hold_l,
            cdda_hold_r: self.cdda_hold_r,
            beep_phase: self.beep_phase,
            dc_prev_in_l: self.dc_prev_in_l,
            dc_prev_out_l: self.dc_prev_out_l,
            dc_prev_in_r: self.dc_prev_in_r,
            dc_prev_out_r: self.dc_prev_out_r,
            resampler: self.resampler.snapshot(),
        }
    }

    pub fn load_state(&mut self, st: &FmTownsAudioState) {
        self.ym2612.load_snapshot(&st.ym2612);
        self.rf5c68.load_snapshot(&st.rf5c68);
        self.elec_vol = st.elec_vol;
        self.elec_vol_en = st.elec_vol_en;
        self.elec_vol_c32 = st.elec_vol_c32;
        self.elec_vol_data_latch = st.elec_vol_data_latch & 0x3F;
        self.elec_vol_idx = st.elec_vol_idx;
        self.mute_reg = st.mute_reg;
        self.irq_status = st.irq_status;
        self.irq_mask = st.irq_mask;
        self.pcm_irq_status = st.pcm_irq_status;
        self.pcm_irq_mask = st.pcm_irq_mask;
        self.cpu_cycle_accum = st.cpu_cycle_accum;
        self.cdda_accum = st.cdda_accum;
        self.cdda_hold_l = st.cdda_hold_l;
        self.cdda_hold_r = st.cdda_hold_r;
        self.beep_phase = st.beep_phase;
        self.dc_prev_in_l = st.dc_prev_in_l;
        self.dc_prev_out_l = st.dc_prev_out_l;
        self.dc_prev_in_r = st.dc_prev_in_r;
        self.dc_prev_out_r = st.dc_prev_out_r;
        self.sample_buf.clear();
        self.resampler.restore(&st.resampler);
    }
}

struct CountingAudioSink<'a> {
    inner: &'a mut dyn AudioSink,
    frames_written: u32,
}

impl AudioSink for CountingAudioSink<'_> {
    #[inline]
    fn sample_rate_hz(&self) -> u32 {
        self.inner.sample_rate_hz()
    }

    #[inline]
    fn push_stereo_f32(&mut self, interleaved: &[f32]) {
        self.frames_written = self
            .frames_written
            .saturating_add((interleaved.len() / 2) as u32);
        self.inner.push_stereo_f32(interleaved);
    }

    #[inline]
    fn buffer_fill_ratio(&self) -> f32 {
        self.inner.buffer_fill_ratio()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::VecAudioSink;

    #[test]
    fn ym2612_timer_irq_rf5c68_pcm_cdda_and_beeper_audio_mix() {
        let mut audio = FmTownsAudio::new();
        // Configure YM2612 Timer A fast overflow -> Sound IRQ13
        audio.write_io(0x04D8, 0x24);
        audio.write_io(0x04DA, 0xFF);
        audio.write_io(0x04D8, 0x25);
        audio.write_io(0x04DA, 0x03); // Latch = 1023 -> overflows every 1 FM sample!
        audio.write_io(0x04D8, 0x27);
        audio.write_io(0x04DA, 0x05); // Load + Enable Timer A

        // Program RF5C68 ch0 with constant positive wave byte + `$FF` loop
        audio.rf5c68.write_wave_ram(0, 0xE0); // +96 sign-magnitude
        audio.rf5c68.write_wave_ram(1, 0x60); // -96 sign-magnitude
        audio.rf5c68.write_wave_ram(2, 0xFF);
        audio.write_io(0x04F7, 0xC0); // Sound enable + ch0
        audio.write_io(0x04F0, 0xFF); // ENV
        audio.write_io(0x04F1, 0xFF); // PAN L=15 R=15
        audio.write_io(0x04F2, 0x00);
        audio.write_io(0x04F3, 0x08); // FD = 0x0800
        audio.write_io(0x04F8, 0xFE); // Ch0 ON

        let mut phase = 0i32;
        let irq = audio.step_cycles(550_000, 33_000_000, 440.0, || {
            phase = -phase;
            if phase == 0 {
                phase = 8000;
            }
            (phase as i16, -phase as i16)
        });
        assert!(irq, "YM2612 Timer A overflow must assert Sound IRQ13");

        let mut sink = VecAudioSink::with_capacity_frames(2048);
        let produced = audio.flush_audio(&mut sink, 0.5);
        assert!(
            produced >= 700,
            "expected ~800 stereo frames at 48 kHz, got {produced}"
        );
        assert!(sink
            .samples()
            .iter()
            .all(|s| s.is_finite() && s.abs() <= 1.0));
        assert!(sink.samples().iter().any(|s| s.abs() > 0.05));

        // Audio SaveState snapshot round-trip
        let snap = audio.save_state();
        let mut audio2 = FmTownsAudio::new();
        audio2.load_state(&snap);
        assert_eq!(audio2.save_state(), snap);
    }
}
