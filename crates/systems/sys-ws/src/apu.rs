// SPDX-License-Identifier: MIT
//! Clean-room Bandai WonderSwan / WonderSwan Color 4-Channel Wavetable + Hyper Voice Stereo DMA
//! Audio Processing Unit (`$80..$95` + Color Hyper Voice `$64..$6B`) feeding `wasmulator-runtime`'s
//! 16-tap+ SIMD windowed-Sinc 48 kHz [`DrcResampler`].
//!
//! Hardware architecture:
//! - **4 Wavetable Channels**: `32 × 4-bit` samples in IRAM at `(wave_base << 6)`, 11-bit period
//!   (`2048 - freq`), independent L/R 4-bit volumes (`$88..$8B`).
//!   - **Channel 2 Direct PCM Voice (`$90 bit 5`)**: Uses `$89` as unsigned 8-bit PCM scaled by `$94`.
//!   - **Channel 3 Hardware Sweep (`$8C/$8D`, `$90 bit 6`)**: Signed 8-bit delta added to `freq[2]`
//!     every `(sweep_time + 1) × 8192` master cycles.
//!   - **Channel 4 15-bit LFSR Noise (`$8E/$92/$93`, `$90 bit 7`)**: Selectable tap `[14,10,13,4,8,6,9,11]`
//!     XOR bit `7` inverted.
//! - **Hyper Voice Stereo DMA (Color / SwanCrystal `$64..$6B`, `$95`)**: Stereo/mono 8-bit unsigned,
//!   8-bit signed, or 16-bit signed PCM stream driven by SDMA (`$4A..$52`) with volume shift.
//! - **Exact `48,000 Hz` Hardware Tick**: `3_072_000 / 64 = 48_000 Hz` exact (`636` samples per
//!   `75.4717 Hz` frame) with zero heap allocations in hot loops.

use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};

/// Master cycles per native `48,000 Hz` APU sample (`3_072_000 / 48_000 = 64`).
pub const WS_APU_CYCLES_PER_SAMPLE: u32 = 64;

/// Native WonderSwan APU sample rate (`48,000 Hz`).
pub const WS_APU_SAMPLE_RATE_HZ: u32 = CANONICAL_SAMPLE_RATE_HZ;

/// WonderSwan 15-bit Noise LFSR tap bit positions for `$8E bits 2..0`.
pub const WS_NOISE_TAPS: [u8; 8] = [14, 10, 13, 4, 8, 6, 9, 11];

/// Deterministic guest-only SaveState snapshot of [`WsApu`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WsApuSaveState {
    pub freq: [u16; 4],
    pub vol: [u8; 4],
    pub phase_cnt: [u16; 4],
    pub sample_pos: [u8; 4],
    pub sweep_value: i8,
    pub sweep_time: u8,
    pub sweep_cnt: u32,
    pub noise_ctrl: u8,
    pub noise_lfsr: u16,
    pub wave_base: u8,
    pub snd_ctrl: u8,
    pub snd_out_ctrl: u8,
    pub voice_ctrl: u8,
    pub hyper_ctrl_lo: u8,
    pub hyper_ctrl_hi: u8,
    pub hyper_out_l: i16,
    pub hyper_out_r: i16,
    pub hyper_channel_toggle: bool,
    pub hyper_byte_latch: u8,
    pub hyper_half_pending: bool,
    pub resampler: DrcResamplerSnapshot,
}

/// Clean-room WonderSwan / Color 4-Channel Wavetable + Hyper Voice Stereo Audio Unit.
pub struct WsApu {
    /// 11-bit frequency registers (`$80..$87`), `0..=2047`.
    pub freq: [u16; 4],
    /// L/R 4-bit volumes (`$88..$8B`); `$89` also carries Ch2 Direct PCM Voice sample.
    pub vol: [u8; 4],
    /// Countdown phase counters in master cycles (`1..=2048`).
    pub phase_cnt: [u16; 4],
    /// Current 5-bit waveform sample index (`0..31`) per channel.
    pub sample_pos: [u8; 4],

    // Ch3 Hardware Sweep (`$8C/$8D`)
    pub sweep_value: i8,
    pub sweep_time: u8,
    pub sweep_cnt: u32,

    // Ch4 15-bit LFSR Noise (`$8E/$92/$93`)
    pub noise_ctrl: u8,
    pub noise_lfsr: u16,

    // Global audio control (`$8F..$94`)
    pub wave_base: u8,
    pub snd_ctrl: u8,
    pub snd_out_ctrl: u8,
    pub voice_ctrl: u8,

    // Color Hyper Voice Stereo DMA (`$64..$6B`, `$95`)
    pub hyper_ctrl_lo: u8,
    pub hyper_ctrl_hi: u8,
    pub hyper_out_l: i16,
    pub hyper_out_r: i16,
    pub hyper_channel_toggle: bool,
    pub hyper_byte_latch: u8,
    pub hyper_half_pending: bool,

    // Reusable per-frame stereo sample queue (`[L0, R0, ...]`) + SIMD 48 kHz DRC resampler
    pending_pcm: Vec<f32>,
    resampler: DrcResampler,
}

impl Default for WsApu {
    fn default() -> Self {
        Self::new()
    }
}

impl WsApu {
    pub fn new() -> Self {
        let mut apu = Self {
            freq: [0; 4],
            vol: [0; 4],
            phase_cnt: [2048; 4],
            sample_pos: [0; 4],
            sweep_value: 0,
            sweep_time: 0,
            sweep_cnt: 8192,
            noise_ctrl: 0,
            noise_lfsr: 0,
            wave_base: 0,
            snd_ctrl: 0,
            snd_out_ctrl: 0x89,
            voice_ctrl: 0,
            hyper_ctrl_lo: 0,
            hyper_ctrl_hi: 0,
            hyper_out_l: 0,
            hyper_out_r: 0,
            hyper_channel_toggle: false,
            hyper_byte_latch: 0,
            hyper_half_pending: false,
            pending_pcm: Vec::with_capacity(2048),
            resampler: DrcResampler::new(DrcConfig::new(
                f64::from(WS_APU_SAMPLE_RATE_HZ),
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
        };
        apu.reset();
        apu
    }

    pub fn reset(&mut self) {
        self.freq = [0; 4];
        self.vol = [0; 4];
        self.phase_cnt = [2048; 4];
        self.sample_pos = [0; 4];
        self.sweep_value = 0;
        self.sweep_time = 0;
        self.sweep_cnt = 8192;
        self.noise_ctrl = 0;
        self.noise_lfsr = 0;
        self.wave_base = 0;
        self.snd_ctrl = 0;
        // Headphones connected (bit 7) + headphones enabled (bit 3) + speaker enabled (bit 0).
        self.snd_out_ctrl = 0x89;
        self.voice_ctrl = 0;
        self.hyper_ctrl_lo = 0;
        self.hyper_ctrl_hi = 0;
        self.hyper_out_l = 0;
        self.hyper_out_r = 0;
        self.hyper_channel_toggle = false;
        self.hyper_byte_latch = 0;
        self.hyper_half_pending = false;
        self.pending_pcm.clear();
        self.resampler.reset();
    }

    // ---- I/O Ports (`$64..$6B` Hyper Voice, `$80..$95` Wavetable APU) ----

    pub fn io_read8(&self, port: u8, is_color: bool) -> u8 {
        match port {
            0x64 if is_color => self.hyper_out_l as u8,
            0x65 if is_color => (self.hyper_out_l >> 8) as u8,
            0x66 if is_color => self.hyper_out_r as u8,
            0x67 if is_color => (self.hyper_out_r >> 8) as u8,
            0x68 if is_color => {
                ((i32::from(self.hyper_out_l) + i32::from(self.hyper_out_r)) >> 1) as u8
            }
            0x69 if is_color => {
                (((i32::from(self.hyper_out_l) + i32::from(self.hyper_out_r)) >> 1) >> 8) as u8
            }
            0x6A if is_color => self.hyper_ctrl_lo,
            0x6B if is_color => self.hyper_ctrl_hi,
            0x80 => self.freq[0] as u8,
            0x81 => (self.freq[0] >> 8) as u8,
            0x82 => self.freq[1] as u8,
            0x83 => (self.freq[1] >> 8) as u8,
            0x84 => self.freq[2] as u8,
            0x85 => (self.freq[2] >> 8) as u8,
            0x86 => self.freq[3] as u8,
            0x87 => (self.freq[3] >> 8) as u8,
            0x88 => self.vol[0],
            0x89 => self.vol[1],
            0x8A => self.vol[2],
            0x8B => self.vol[3],
            0x8C => self.sweep_value as u8,
            0x8D => self.sweep_time,
            0x8E => self.noise_ctrl & 0x17,
            0x8F => self.wave_base,
            0x90 => self.snd_ctrl,
            0x91 => self.snd_out_ctrl | 0x80,
            0x92 => self.noise_lfsr as u8,
            0x93 => ((self.noise_lfsr >> 8) & 0x7F) as u8,
            0x94 => self.voice_ctrl,
            0x95 => 0x00,
            _ => 0x00,
        }
    }

    pub fn io_write8(&mut self, port: u8, val: u8, is_color: bool) {
        match port {
            0x6A if is_color => {
                self.hyper_ctrl_lo = val;
                if (val & 0x80) == 0 {
                    self.hyper_out_l = 0;
                    self.hyper_out_r = 0;
                }
            }
            0x6B if is_color => {
                self.hyper_ctrl_hi = val & 0x6F;
                if (val & 0x10) != 0 {
                    self.hyper_out_l = 0;
                    self.hyper_out_r = 0;
                    self.hyper_channel_toggle = false;
                    self.hyper_half_pending = false;
                }
            }
            0x80 => self.freq[0] = (self.freq[0] & 0x0700) | u16::from(val),
            0x81 => self.freq[0] = (self.freq[0] & 0x00FF) | (u16::from(val & 0x07) << 8),
            0x82 => self.freq[1] = (self.freq[1] & 0x0700) | u16::from(val),
            0x83 => self.freq[1] = (self.freq[1] & 0x00FF) | (u16::from(val & 0x07) << 8),
            0x84 => self.freq[2] = (self.freq[2] & 0x0700) | u16::from(val),
            0x85 => self.freq[2] = (self.freq[2] & 0x00FF) | (u16::from(val & 0x07) << 8),
            0x86 => self.freq[3] = (self.freq[3] & 0x0700) | u16::from(val),
            0x87 => self.freq[3] = (self.freq[3] & 0x00FF) | (u16::from(val & 0x07) << 8),
            0x88 => self.vol[0] = val,
            0x89 => self.vol[1] = val,
            0x8A => self.vol[2] = val,
            0x8B => self.vol[3] = val,
            0x8C => self.sweep_value = val as i8,
            0x8D => {
                self.sweep_time = val & 0x1F;
                self.sweep_cnt = (u32::from(self.sweep_time) + 1) * 8192;
            }
            0x8E => {
                self.noise_ctrl = val & 0x17;
                if (val & 0x08) != 0 {
                    self.noise_lfsr = 0;
                }
            }
            0x8F => self.wave_base = val,
            0x90 => self.snd_ctrl = val,
            0x91 => self.snd_out_ctrl = (val & 0x0F) | 0x80,
            0x94 => self.voice_ctrl = val & 0x0F,
            0x95 if is_color => self.push_hyper_voice_byte(val),
            _ => {}
        }
    }

    /// Writes a direct PCM sample byte into Channel 2 Voice (`$89`, used by SDMA when target=0).
    #[inline]
    pub fn write_ch2_voice_sample(&mut self, sample: u8) {
        self.vol[1] = sample;
    }

    /// Feeds one byte from SDMA (`$52 bit 4 = 1`) or port `$95` into Color Hyper Voice Stereo DMA.
    pub fn push_hyper_voice_byte(&mut self, byte: u8) {
        if (self.hyper_ctrl_lo & 0x80) == 0 {
            return;
        }
        let scale_mode = (self.hyper_ctrl_lo >> 2) & 0x03;
        let vol_shift = self.hyper_ctrl_lo & 0x03;

        let raw_i16: i16 = if scale_mode == 3 {
            // 16-bit signed LE mode (2 bytes per channel sample)
            if !self.hyper_half_pending {
                self.hyper_byte_latch = byte;
                self.hyper_half_pending = true;
                return;
            }
            self.hyper_half_pending = false;
            i16::from_le_bytes([self.hyper_byte_latch, byte])
        } else {
            let s32 = match scale_mode {
                0 => (i32::from(byte) - 128) << 8,    // unsigned 8-bit centered
                1 => -((i32::from(byte) - 128) << 8), // unsigned 8-bit negated
                _ => i32::from(byte as i8) << 8,      // signed 8-bit
            };
            s32.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
        };

        let scaled = raw_i16 >> vol_shift;
        let chan_mode = (self.hyper_ctrl_hi >> 5) & 0x03;
        match chan_mode {
            0 => {
                // Stereo alternating Left / Right
                if !self.hyper_channel_toggle {
                    self.hyper_out_l = scaled;
                } else {
                    self.hyper_out_r = scaled;
                }
                self.hyper_channel_toggle = !self.hyper_channel_toggle;
            }
            1 => {
                self.hyper_out_l = scaled;
                self.hyper_out_r = 0;
            }
            2 => {
                self.hyper_out_l = 0;
                self.hyper_out_r = scaled;
            }
            _ => {
                self.hyper_out_l = scaled;
                self.hyper_out_r = scaled;
            }
        }
    }

    /// Advances the 15-bit Noise LFSR by one step.
    #[inline(always)]
    fn clock_noise_lfsr(&mut self) {
        let tap = WS_NOISE_TAPS[usize::from(self.noise_ctrl & 0x07)];
        let bit7 = (self.noise_lfsr >> 7) & 1;
        let tap_bit = (self.noise_lfsr >> tap) & 1;
        let new_bit = (1 ^ bit7 ^ tap_bit) & 1;
        self.noise_lfsr = ((self.noise_lfsr << 1) | new_bit) & 0x7FFF;
    }

    /// Reads the current 4-bit sample (`0..=15`) for channel `ch` (`0..4`) from IRAM Wave RAM.
    #[inline(always)]
    fn read_wave_sample(&self, iram: &[u8; 65536], iram_mask: usize, ch: usize) -> u8 {
        let base = (usize::from(self.wave_base) << 6) + ch * 16;
        let pos = usize::from(self.sample_pos[ch] & 31);
        let byte = iram[(base + (pos >> 1)) & iram_mask];
        if (pos & 1) == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        }
    }

    /// Advances all 4 wavetable channels, Ch3 sweep, and Ch4 LFSR noise by exactly `64` master
    /// cycles (`1` native `48,000 Hz` sample) and pushes `(left, right)` into `pending_pcm`.
    pub fn step_64_cycles(&mut self, iram: &[u8; 65536], color_mode: bool) {
        let iram_mask = if color_mode { 0xFFFF } else { 0x3FFF };

        // 1. Channel 3 Hardware Frequency Sweep
        if (self.snd_ctrl & 0x44) == 0x44 {
            if self.sweep_cnt <= WS_APU_CYCLES_PER_SAMPLE {
                let period = (u32::from(self.sweep_time) + 1) * 8192;
                self.sweep_cnt = period.saturating_sub(WS_APU_CYCLES_PER_SAMPLE - self.sweep_cnt);
                let next = (i32::from(self.freq[2]) + i32::from(self.sweep_value)) & 0x07FF;
                self.freq[2] = next as u16;
            } else {
                self.sweep_cnt -= WS_APU_CYCLES_PER_SAMPLE;
            }
        }

        // 2. Advance each enabled channel's phase counter by 64 master cycles in O(1)
        let ch2_voice = (self.snd_ctrl & 0x20) != 0;
        let ch4_noise = (self.snd_ctrl & 0x80) != 0 && (self.noise_ctrl & 0x10) != 0;

        for ch in 0..4usize {
            if (self.snd_ctrl & (1 << ch)) == 0 {
                continue;
            }
            if ch == 1 && ch2_voice {
                continue;
            }
            let period = (2048u32.saturating_sub(u32::from(self.freq[ch] & 0x07FF))).max(1);
            let cur = u32::from(self.phase_cnt[ch]);
            if cur > WS_APU_CYCLES_PER_SAMPLE {
                self.phase_cnt[ch] = (cur - WS_APU_CYCLES_PER_SAMPLE) as u16;
            } else {
                let rem = WS_APU_CYCLES_PER_SAMPLE - cur;
                let ticks = 1 + rem / period;
                let leftover = period - (rem % period);
                self.phase_cnt[ch] = leftover as u16;
                if ch == 3 && ch4_noise {
                    // Advance LFSR for every tick (capped gracefully at 64 ticks per 64 cycles).
                    for _ in 0..ticks {
                        self.clock_noise_lfsr();
                    }
                } else {
                    self.sample_pos[ch] = (self.sample_pos[ch].wrapping_add(ticks as u8)) & 31;
                }
            }
        }

        // 3. Mix 4 channels + Hyper Voice Stereo
        let mut mix_l: i32 = 0;
        let mut mix_r: i32 = 0;

        let output_enabled = (self.snd_out_ctrl & 0x09) != 0;
        if output_enabled {
            for ch in 0..4usize {
                if (self.snd_ctrl & (1 << ch)) == 0 {
                    continue;
                }
                if ch == 1 && ch2_voice {
                    // Channel 2 Direct PCM Voice (`$89` unsigned 8-bit centered, scaled by `$94`)
                    let pcm = i32::from(self.vol[1]) - 128; // -128..=127
                    let vl = match (self.voice_ctrl >> 2) & 0x03 {
                        0 => 0,
                        1 => 1,
                        _ => 2,
                    };
                    let vr = match self.voice_ctrl & 0x03 {
                        0 => 0,
                        1 => 1,
                        _ => 2,
                    };
                    // Scale to match wavetable headroom (max ±255 * 2 -> ±510; wavetable max ±8 * 15 = ±120)
                    mix_l += (pcm * vl) >> 1;
                    mix_r += (pcm * vr) >> 1;
                } else {
                    let s4: i32 = if ch == 3 && ch4_noise {
                        if (self.noise_lfsr & 1) != 0 {
                            15
                        } else {
                            0
                        }
                    } else {
                        i32::from(self.read_wave_sample(iram, iram_mask, ch))
                    };
                    // Center 4-bit sample around 0 (`-15..=+15` in half-steps: `s4 * 2 - 15`)
                    let centered = s4 * 2 - 15;
                    let vl = i32::from((self.vol[ch] >> 4) & 0x0F);
                    let vr = i32::from(self.vol[ch] & 0x0F);
                    mix_l += centered * vl;
                    mix_r += centered * vr;
                }
            }

            // Speaker-only attenuation if headphones disabled
            if (self.snd_out_ctrl & 0x08) == 0 && (self.snd_out_ctrl & 0x01) != 0 {
                let shift = (self.snd_out_ctrl >> 1) & 0x03;
                let mono = (mix_l + mix_r) >> (shift + 1);
                mix_l = mono;
                mix_r = mono;
            }
        }

        // Convert wavetable mix (nominal range `±900`) to `f32` and add Hyper Voice Stereo (`±32768`)
        let mut fl = (mix_l as f32) * (1.0 / 1280.0);
        let mut fr = (mix_r as f32) * (1.0 / 1280.0);

        if color_mode && (self.hyper_ctrl_lo & 0x80) != 0 && output_enabled {
            fl += (f32::from(self.hyper_out_l)) * (0.45 / 32768.0);
            fr += (f32::from(self.hyper_out_r)) * (0.45 / 32768.0);
        }

        self.pending_pcm.push(fl.clamp(-1.0, 1.0));
        self.pending_pcm.push(fr.clamp(-1.0, 1.0));
    }

    /// Flushes accumulated `48 kHz` stereo samples through [`DrcResampler`] into `sink`.
    /// Returns the number of stereo frames written to `sink`.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        if self.pending_pcm.is_empty() {
            return 0;
        }
        let target_rate = sink.sample_rate_hz().max(8000);
        self.resampler
            .set_rates(f64::from(WS_APU_SAMPLE_RATE_HZ), f64::from(target_rate));
        self.resampler.update_drc(drc_fill_ratio);

        struct CountingSink<'a> {
            inner: &'a mut dyn AudioSink,
            frames: u32,
        }
        impl AudioSink for CountingSink<'_> {
            fn sample_rate_hz(&self) -> u32 {
                self.inner.sample_rate_hz()
            }
            fn push_stereo_f32(&mut self, interleaved_lr: &[f32]) {
                self.frames = self
                    .frames
                    .saturating_add((interleaved_lr.len() / 2) as u32);
                self.inner.push_stereo_f32(interleaved_lr);
            }
            fn buffer_fill_ratio(&self) -> f32 {
                self.inner.buffer_fill_ratio()
            }
        }

        let mut counter = CountingSink {
            inner: sink,
            frames: 0,
        };
        self.resampler
            .push_stereo_slice(&self.pending_pcm, &mut counter);
        self.pending_pcm.clear();
        counter.frames
    }

    pub fn save_state(&self) -> WsApuSaveState {
        WsApuSaveState {
            freq: self.freq,
            vol: self.vol,
            phase_cnt: self.phase_cnt,
            sample_pos: self.sample_pos,
            sweep_value: self.sweep_value,
            sweep_time: self.sweep_time,
            sweep_cnt: self.sweep_cnt,
            noise_ctrl: self.noise_ctrl,
            noise_lfsr: self.noise_lfsr,
            wave_base: self.wave_base,
            snd_ctrl: self.snd_ctrl,
            snd_out_ctrl: self.snd_out_ctrl,
            voice_ctrl: self.voice_ctrl,
            hyper_ctrl_lo: self.hyper_ctrl_lo,
            hyper_ctrl_hi: self.hyper_ctrl_hi,
            hyper_out_l: self.hyper_out_l,
            hyper_out_r: self.hyper_out_r,
            hyper_channel_toggle: self.hyper_channel_toggle,
            hyper_byte_latch: self.hyper_byte_latch,
            hyper_half_pending: self.hyper_half_pending,
            resampler: self.resampler.snapshot(),
        }
    }

    pub fn load_state(&mut self, st: &WsApuSaveState) {
        self.freq = st.freq;
        self.vol = st.vol;
        self.phase_cnt = st.phase_cnt;
        self.sample_pos = st.sample_pos;
        self.sweep_value = st.sweep_value;
        self.sweep_time = st.sweep_time;
        self.sweep_cnt = st.sweep_cnt;
        self.noise_ctrl = st.noise_ctrl;
        self.noise_lfsr = st.noise_lfsr;
        self.wave_base = st.wave_base;
        self.snd_ctrl = st.snd_ctrl;
        self.snd_out_ctrl = st.snd_out_ctrl;
        self.voice_ctrl = st.voice_ctrl;
        self.hyper_ctrl_lo = st.hyper_ctrl_lo;
        self.hyper_ctrl_hi = st.hyper_ctrl_hi;
        self.hyper_out_l = st.hyper_out_l;
        self.hyper_out_r = st.hyper_out_r;
        self.hyper_channel_toggle = st.hyper_channel_toggle;
        self.hyper_byte_latch = st.hyper_byte_latch;
        self.hyper_half_pending = st.hyper_half_pending;
        self.pending_pcm.clear();
        self.resampler.restore(&st.resampler);
    }
}
