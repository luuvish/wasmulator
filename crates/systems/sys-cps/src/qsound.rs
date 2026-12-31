// SPDX-License-Identifier: MIT
//! 100% Clean-Room HLE QSound DSP (`sys-cps`) — ZERO proprietary QSound DSP ROMs!
//!
//! Implements the Capcom CPS-1 QSound & CPS-2 Z80 host register interface:
//! - `$D000`: 16-bit data high byte latch
//! - `$D001`: 16-bit data low byte latch
//! - `$D002`: Command / register address write (dispatches `(data_hi << 8) | data_lo`)
//! - `$D007`: Status read (`0x80` = DSP ready)
//!
//! Synthesis capabilities (pure `#![no_std]`, zero `dyn`, zero heap allocations in hot loops,
//! bit-exact deterministic integer/fixed-point DSP across CLI & WASM):
//! - **16-channel 8-bit signed PCM**: 64 KiB bank select, 16-bit start/current/loop/end
//!   addresses, 4.12 unsigned pitch delta (`0x1000` = `1.0×`), linear interpolation, per-channel
//!   16-bit volume, and **33-position stereo spatial panning + inter-aural phase/delay widening**.
//! - **3-channel 4-bit ADPCM**: OKI/Dialogic-compatible 49-step ADPCM decoding at 1/3 DSP rate
//!   (`~8012.8 Hz`), per-channel bank/start/end/volume/panning and key-on/off control.
//! - **Toggleable Echo / Reverb Feedback Delay Line** (`qsound_echo`): configurable delay up to
//!   `1536` stereo samples (`~64 ms`), 1-pole damped feedback, and per-channel echo send levels.

use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_sound_okim6295::OkiAdpcmState;

/// Native QSound DSP stereo output sample rate (`60 MHz / 2496 = 24,038.4615 Hz`).
pub const QSOUND_SAMPLE_RATE_HZ: f64 = 60_000_000.0 / 2496.0;

/// Number of 8-bit signed PCM channels (`16`).
pub const QSOUND_PCM_CHANNELS: usize = 16;

/// Number of 4-bit ADPCM channels (`3`).
pub const QSOUND_ADPCM_CHANNELS: usize = 3;

/// Number of discrete stereo spatial panning positions (`0..=32`, center = `16`).
pub const QSOUND_PAN_POSITIONS: usize = 33;

/// Maximum stereo spatial inter-aural delay ring length (power of 2 for branchless masking).
const SPATIAL_DELAY_LEN: usize = 32;
const SPATIAL_DELAY_MASK: usize = SPATIAL_DELAY_LEN - 1;

/// Maximum echo feedback delay buffer length in stereo frames (`~64 ms` @ `24.038 kHz`).
pub const QSOUND_ECHO_BUF_LEN: usize = 1536;

/// Hardware QSound echo delay base offset subtracted from `0xD9` writes (`0x0554..=0x0954` -> `0..=1024`).
pub const QSOUND_ECHO_DELAY_BASE_OFFSET: u16 = 0x0554;

/// QSound DSP ready status bit returned on Z80 `$D007` reads.
pub const QSOUND_STATUS_READY: u8 = 0x80;

/// Clean-room 33-position equal-power-inspired Q10 stereo spatial panning gain table `[left, right]`
/// (`0` = far left, `16` = center `[724, 724]`, `32` = far right; `1024 = 1.0`).
const PAN_GAIN_Q10: [[i32; 2]; QSOUND_PAN_POSITIONS] = [
    [1024, 64],
    [1022, 110],
    [1018, 156],
    [1012, 202],
    [1004, 248],
    [994, 293],
    [982, 338],
    [968, 382],
    [952, 426],
    [934, 469],
    [914, 511],
    [892, 552],
    [868, 591],
    [841, 628],
    [808, 663],
    [769, 695],
    [724, 724],
    [695, 769],
    [663, 808],
    [628, 841],
    [591, 868],
    [552, 892],
    [511, 914],
    [469, 934],
    [426, 952],
    [382, 968],
    [338, 982],
    [293, 994],
    [248, 1004],
    [202, 1012],
    [156, 1018],
    [110, 1022],
    [64, 1024],
];

/// Clean-room inter-aural time delay (ITD) taps in samples `[left_delay, right_delay]`
/// for the 33 QSound spatial pan positions (`0..=16` samples on the far ear).
const PAN_ITD_TAPS: [[usize; 2]; QSOUND_PAN_POSITIONS] = [
    [0, 16],
    [0, 15],
    [0, 14],
    [0, 13],
    [0, 12],
    [0, 11],
    [0, 10],
    [0, 9],
    [0, 8],
    [0, 7],
    [0, 6],
    [0, 5],
    [0, 4],
    [0, 3],
    [0, 2],
    [0, 1],
    [0, 0],
    [1, 0],
    [2, 0],
    [3, 0],
    [4, 0],
    [5, 0],
    [6, 0],
    [7, 0],
    [8, 0],
    [9, 0],
    [10, 0],
    [11, 0],
    [12, 0],
    [13, 0],
    [14, 0],
    [15, 0],
    [16, 0],
];

/// Single 8-bit signed PCM channel inside [`QSoundDsp`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QSoundPcmChannel {
    /// 64 KiB sample ROM bank index (`0..=0x7FFF`).
    pub bank: u16,
    /// Current 16.12 fixed-point sample offset within the 64 KiB bank (`addr << 12 | frac`).
    pub pos_q12: u32,
    /// Start address latched via reg 1.
    pub start_addr: u16,
    /// Loop length subtracted from `pos` when `pos >= end_addr` (`0` = one-shot).
    pub loop_len: u16,
    /// End address (exclusive/wrap boundary).
    pub end_addr: u16,
    /// Unsigned 4.12 pitch increment per DSP sample (`0x1000 = 1.0`).
    pub pitch: u16,
    /// Signed 16-bit channel volume (`-32768..=32767`; negative values invert phase).
    pub volume: i16,
    /// Spatial pan position (`0..=32`, center = `16`).
    pub pan: u8,
    /// Per-channel echo send level (`0x0000..=0x7FFF`).
    pub echo_send: u16,
    /// Key-on / active playback flag.
    pub active: bool,
    /// Most recent interpolated sample (for telemetry).
    pub last_sample: i16,
}

impl Default for QSoundPcmChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl QSoundPcmChannel {
    pub const fn new() -> Self {
        Self {
            bank: 0,
            pos_q12: 0,
            start_addr: 0,
            loop_len: 0,
            end_addr: 0,
            pitch: 0,
            volume: 0,
            pan: 16,
            echo_send: 0,
            active: false,
            last_sample: 0,
        }
    }

    #[inline]
    fn sample_byte(rom: &[u8], bank: u16, offset: u16) -> i32 {
        if rom.is_empty() {
            return 0;
        }
        let phys = (usize::from(bank) << 16) | usize::from(offset);
        let idx = phys % rom.len();
        i32::from(rom[idx] as i8)
    }

    /// Steps one DSP sample with 4.12 linear interpolation and returns signed 16-bit attenuated sample.
    #[inline]
    fn step(&mut self, rom: &[u8]) -> i32 {
        if !self.active || self.pitch == 0 || self.volume == 0 || rom.is_empty() {
            self.last_sample = 0;
            return 0;
        }
        let cur_addr = (self.pos_q12 >> 12) as u16;
        let frac = (self.pos_q12 & 0x0FFF) as i32;
        let s0 = Self::sample_byte(rom, self.bank, cur_addr);
        let s1 = Self::sample_byte(rom, self.bank, cur_addr.wrapping_add(1));
        // Linear interpolation in Q12 -> scale 8-bit sample (-128..127) into ~15-bit signed range.
        let interp_q12 = (s0 << 12) + (s1 - s0) * frac;
        let sample_15 = interp_q12 >> 5; // -16384..+16383

        // Advance 16.12 phase and handle end/loop boundary.
        let next_pos = self.pos_q12.wrapping_add(u32::from(self.pitch));
        let end_q12 = u32::from(self.end_addr) << 12;
        if self.end_addr > self.start_addr && next_pos >= end_q12 {
            if self.loop_len > 0 {
                let loop_q12 = u32::from(self.loop_len) << 12;
                let wrapped = next_pos.saturating_sub(loop_q12);
                self.pos_q12 = wrapped;
            } else {
                self.active = false;
                self.pos_q12 = end_q12;
            }
        } else {
            self.pos_q12 = next_pos;
        }

        // Apply signed 16-bit channel volume (negative values invert phase).
        let vol_gain = i32::from(self.volume).clamp(-0x4000, 0x4000);
        let out = (sample_15 * vol_gain) >> 13;
        self.last_sample = out.clamp(-32_768, 32_767) as i16;
        out
    }
}

/// Single 4-bit ADPCM channel inside [`QSoundDsp`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QSoundAdpcmChannel {
    pub bank: u16,
    pub start_addr: u16,
    pub end_addr: u16,
    pub cur_addr: u16,
    pub volume: u16,
    pub pan: u8,
    pub playing: bool,
    pub low_nibble: bool,
    pub divider: u8,
    pub adpcm: OkiAdpcmState,
    pub last_sample: i16,
}

impl Default for QSoundAdpcmChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl QSoundAdpcmChannel {
    pub const fn new() -> Self {
        Self {
            bank: 0,
            start_addr: 0,
            end_addr: 0,
            cur_addr: 0,
            volume: 0x1000,
            pan: 16,
            playing: false,
            low_nibble: false,
            divider: 0,
            adpcm: OkiAdpcmState::new(),
            last_sample: 0,
        }
    }

    pub fn trigger(&mut self, enable: bool) {
        if enable {
            self.playing = self.start_addr < self.end_addr;
            self.cur_addr = self.start_addr;
            self.low_nibble = false;
            self.divider = 0;
            self.adpcm.reset();
        } else {
            self.playing = false;
            self.last_sample = 0;
        }
    }

    #[inline]
    fn step(&mut self, rom: &[u8]) -> i32 {
        if !self.playing || self.volume == 0 || rom.is_empty() {
            self.last_sample = 0;
            return 0;
        }
        // ADPCM decodes at 1/3 QSound DSP sample rate (~8012.8 Hz), holding between steps.
        if self.divider == 0 {
            self.divider = 2;
            if self.cur_addr > self.end_addr {
                self.playing = false;
                self.last_sample = 0;
                return 0;
            }
            let phys = (usize::from(self.bank) << 16) | usize::from(self.cur_addr);
            let byte = rom[phys % rom.len()];
            let nibble = if !self.low_nibble {
                self.low_nibble = true;
                (byte >> 4) & 0x0F
            } else {
                self.low_nibble = false;
                if self.cur_addr == self.end_addr {
                    self.playing = false;
                } else {
                    self.cur_addr = self.cur_addr.wrapping_add(1);
                }
                byte & 0x0F
            };
            let decoded_12 = i32::from(self.adpcm.decode_nibble(nibble));
            let vol = i32::from(self.volume).min(0x4000);
            let out = ((decoded_12 << 3) * vol) >> 13;
            self.last_sample = out.clamp(-32_768, 32_767) as i16;
        } else {
            self.divider -= 1;
        }
        i32::from(self.last_sample)
    }
}

/// Deterministic guest-only SaveState snapshot of [`QSoundDsp`] (zero sample ROM bytes!).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QSoundSnapshot {
    pub data_latch: u16,
    pub last_cmd: u8,
    pub pcm: [QSoundPcmChannel; QSOUND_PCM_CHANNELS],
    pub adpcm: [QSoundAdpcmChannel; QSOUND_ADPCM_CHANNELS],
    pub echo_enabled: bool,
    pub echo_feedback: u16,
    pub echo_delay: u16,
    pub echo_pos: u16,
    pub echo_lp_l: i32,
    pub echo_lp_r: i32,
    pub echo_buf_l: Vec<i16>,
    pub echo_buf_r: Vec<i16>,
    pub spatial_ring_l: [i32; SPATIAL_DELAY_LEN],
    pub spatial_ring_r: [i32; SPATIAL_DELAY_LEN],
    pub spatial_pos: u8,
}

/// 100% Clean-Room HLE QSound DSP (`16-ch PCM + 3-ch ADPCM + 33-pos Spatial Pan + Echo`).
pub struct QSoundDsp {
    /// Latched 16-bit host data written via Z80 `$D000` (hi) and `$D001` (lo).
    pub data_latch: u16,
    /// Most recent command byte written to `$D002`.
    pub last_cmd: u8,
    /// 16-channel 8-bit signed PCM voices.
    pub pcm: [QSoundPcmChannel; QSOUND_PCM_CHANNELS],
    /// 3-channel 4-bit ADPCM voices.
    pub adpcm: [QSoundAdpcmChannel; QSOUND_ADPCM_CHANNELS],
    /// User/runtime toggle for echo/reverb feedback delay line (`CpsConfig::qsound_echo`).
    pub echo_enabled: bool,
    /// Echo feedback gain (`0x0000..=0x7FFF`, Q15).
    pub echo_feedback: u16,
    /// Active echo delay in DSP samples (`0..=1024`).
    pub echo_delay: u16,
    echo_pos: usize,
    echo_lp_l: i32,
    echo_lp_r: i32,
    echo_buf_l: [i16; QSOUND_ECHO_BUF_LEN],
    echo_buf_r: [i16; QSOUND_ECHO_BUF_LEN],
    /// Per-ear scatter-add spatial ITD/phase-widening delay lines (`32` samples).
    spatial_ring_l: [i32; SPATIAL_DELAY_LEN],
    spatial_ring_r: [i32; SPATIAL_DELAY_LEN],
    spatial_pos: usize,
}

impl Default for QSoundDsp {
    fn default() -> Self {
        Self::new(true)
    }
}

impl QSoundDsp {
    /// Constructs a clean-room HLE QSound DSP with configurable echo enable.
    pub fn new(echo_enabled: bool) -> Self {
        Self {
            data_latch: 0,
            last_cmd: 0,
            pcm: [QSoundPcmChannel::new(); QSOUND_PCM_CHANNELS],
            adpcm: [QSoundAdpcmChannel::new(); QSOUND_ADPCM_CHANNELS],
            echo_enabled,
            echo_feedback: 0,
            echo_delay: 0,
            echo_pos: 0,
            echo_lp_l: 0,
            echo_lp_r: 0,
            echo_buf_l: [0; QSOUND_ECHO_BUF_LEN],
            echo_buf_r: [0; QSOUND_ECHO_BUF_LEN],
            spatial_ring_l: [0; SPATIAL_DELAY_LEN],
            spatial_ring_r: [0; SPATIAL_DELAY_LEN],
            spatial_pos: 0,
        }
    }

    /// Resets all voices, latches, spatial delay lines, and echo buffers while preserving `echo_enabled`.
    pub fn reset(&mut self) {
        let echo = self.echo_enabled;
        *self = Self::new(echo);
    }

    #[inline]
    pub fn set_echo_enabled(&mut self, enabled: bool) {
        self.echo_enabled = enabled;
        if !enabled {
            self.echo_buf_l.fill(0);
            self.echo_buf_r.fill(0);
            self.echo_lp_l = 0;
            self.echo_lp_r = 0;
        }
    }

    /// Writes Z80 `$D000` (data high byte).
    #[inline]
    pub fn write_data_hi(&mut self, val: u8) {
        self.data_latch = (self.data_latch & 0x00FF) | (u16::from(val) << 8);
    }

    /// Writes Z80 `$D001` (data low byte).
    #[inline]
    pub fn write_data_lo(&mut self, val: u8) {
        self.data_latch = (self.data_latch & 0xFF00) | u16::from(val);
    }

    /// Reads Z80 `$D007` DSP status register (always ready `0x80`).
    #[inline]
    pub const fn read_status(&self) -> u8 {
        QSOUND_STATUS_READY
    }

    /// Normalizes a QSound pan value (`0x110..=0x130` or direct `0..=32`) into `0..=32`.
    #[inline]
    pub const fn decode_pan(val: u16) -> u8 {
        if val >= 0x0110 && val <= 0x0130 {
            (val - 0x0110) as u8
        } else if val <= 32 {
            val as u8
        } else {
            16
        }
    }

    /// Writes Z80 `$D002` command register, dispatching `self.data_latch` to the addressed
    /// PCM channel, ADPCM channel, spatial panner, or echo/reverb DSP parameter.
    pub fn write_command(&mut self, cmd: u8) {
        let val = self.data_latch;
        self.last_cmd = cmd;

        match cmd {
            // 16-channel PCM registers: `ch = cmd >> 3`, `reg = cmd & 7`
            0x00..=0x7F => {
                let ch = usize::from(cmd >> 3);
                let reg = cmd & 0x07;
                if reg == 0 {
                    // Hardware QSound DL-1425 maps `(ch << 3) + 0` (`0x78` = Ch0, `0x00` = Ch1, ...)
                    // to `pcm[(ch + 1) & 15].bank`.
                    self.pcm[(ch + 1) & 0x0F].bank = val & 0x7FFF;
                } else {
                    let voice = &mut self.pcm[ch];
                    match reg {
                        1 => {
                            // Start / current sample offset (integer part).
                            voice.start_addr = val;
                            voice.pos_q12 = u32::from(val) << 12;
                            if voice.pitch != 0 && voice.volume != 0 {
                                voice.active = true;
                            }
                        }
                        2 => {
                            // 4.12 unsigned pitch increment.
                            voice.pitch = val;
                            if val != 0 && voice.volume != 0 {
                                voice.active = true;
                            } else if val == 0 {
                                voice.active = false;
                            }
                        }
                        3 => {
                            // 16-bit fractional phase register (upper 12 bits -> fractional Q12).
                            // Does NOT mute/deactivate the voice when written as 0x0000!
                            voice.pos_q12 = (voice.pos_q12 & !0x0FFF) | u32::from(val >> 4);
                        }
                        4 => {
                            // Loop length (`0` = one-shot).
                            voice.loop_len = val;
                        }
                        5 => {
                            // End address.
                            voice.end_addr = val;
                        }
                        6 => {
                            // Signed 16-bit channel volume.
                            voice.volume = val as i16;
                            if val != 0 && voice.pitch != 0 {
                                voice.active = true;
                            } else if val == 0 {
                                voice.active = false;
                            }
                        }
                        _ => {
                            // Reg 7 reserved / auxiliary.
                        }
                    }
                }
            }
            // 16-channel PCM 33-position stereo spatial panning (`0x80..=0x8F`)
            0x80..=0x8F => {
                let ch = usize::from(cmd - 0x80);
                self.pcm[ch].pan = Self::decode_pan(val);
            }
            // 3-channel ADPCM stereo panning (`0x90..=0x92`)
            0x90..=0x92 => {
                let ch = usize::from(cmd - 0x90);
                self.adpcm[ch].pan = Self::decode_pan(val);
            }
            // Global echo feedback gain (`0x93`)
            0x93 => {
                self.echo_feedback = val & 0x7FFF;
            }
            // Per-channel echo send level (`0xBA..=0xC9`)
            0xBA..=0xC9 => {
                let ch = usize::from(cmd - 0xBA);
                self.pcm[ch].echo_send = val & 0x7FFF;
            }
            // 3-channel ADPCM stride-4 per channel (`0xCA..=0xD5`):
            // `(ch << 2) + 0xCA = start`, `+0xCB = end`, `+0xCC = bank`, `+0xCD = volume`.
            0xCA..=0xD5 => {
                let rel = cmd - 0xCA;
                let ch = usize::from(rel >> 2);
                match rel & 3 {
                    0 => self.adpcm[ch].start_addr = val,
                    1 => self.adpcm[ch].end_addr = val,
                    2 => self.adpcm[ch].bank = val & 0x7FFF,
                    _ => self.adpcm[ch].volume = val,
                }
            }
            // 3-channel ADPCM key-on / key-off (`0xD6..=0xD8`)
            0xD6..=0xD8 => {
                let ch = usize::from(cmd - 0xD6);
                self.adpcm[ch].trigger(val != 0);
            }
            // Global echo delay tap length (`0xD9`):
            // Real QSound drivers write `end_pos` around `0x0554..=0x0954` (`DELAY_BASE_OFFSET = 0x0554`);
            // values `< 0x0500` are accepted as direct small clean-room sample delays.
            0xD9 => {
                let delay = if val >= QSOUND_ECHO_DELAY_BASE_OFFSET {
                    (val - QSOUND_ECHO_DELAY_BASE_OFFSET).min(1024)
                } else if val >= 0x0500 {
                    0
                } else {
                    val.min(1024)
                };
                self.echo_delay = delay;
            }
            _ => {}
        }
    }

    /// Returns a 19-bit active channel mask (`bits 0..15` = PCM, `bits 16..18` = ADPCM).
    #[inline]
    pub fn active_channel_mask(&self) -> u32 {
        let mut mask = 0u32;
        for (i, ch) in self.pcm.iter().enumerate() {
            if ch.active {
                mask |= 1u32 << i;
            }
        }
        for (i, ch) in self.adpcm.iter().enumerate() {
            if ch.playing {
                mask |= 1u32 << (16 + i);
            }
        }
        mask
    }

    /// Generates one stereo `(left, right)` `f32` sample in `[-1.0, 1.0]` at `24,038.46 Hz`.
    ///
    /// Applies per-channel 33-position spatial panning, inter-aural phase/delay widening,
    /// and optional damped stereo echo feedback with zero heap allocations.
    #[inline]
    pub fn step_sample(&mut self, sample_rom: &[u8]) -> (f32, f32) {
        let wp = self.spatial_pos;
        let mut dry_l = 0i32;
        let mut dry_r = 0i32;
        let mut echo_in_l = 0i32;
        let mut echo_in_r = 0i32;

        // 1. Mix 16 PCM channels with independent per-channel exact ITD scatter-add (0..=16 samples).
        for ch in &mut self.pcm {
            if !ch.active {
                continue;
            }
            let s = ch.step(sample_rom);
            if s == 0 {
                continue;
            }
            let pan_idx = usize::from(ch.pan.min((QSOUND_PAN_POSITIONS - 1) as u8));
            let [gl, gr] = PAN_GAIN_Q10[pan_idx];
            let [dl, dr] = PAN_ITD_TAPS[pan_idx];

            let ch_l = (s * gl) >> 10;
            let ch_r = (s * gr) >> 10;

            if dl == 0 {
                dry_l = dry_l.saturating_add(ch_l);
            } else {
                let slot = (wp + dl) & SPATIAL_DELAY_MASK;
                self.spatial_ring_l[slot] = self.spatial_ring_l[slot].saturating_add(ch_l);
                // Subtle cross-ear anti-phase widening cue (~-18 dB at 6-sample offset).
                let cross = (wp + 6) & SPATIAL_DELAY_MASK;
                self.spatial_ring_r[cross] = self.spatial_ring_r[cross].saturating_sub(ch_l >> 3);
            }
            if dr == 0 {
                dry_r = dry_r.saturating_add(ch_r);
            } else {
                let slot = (wp + dr) & SPATIAL_DELAY_MASK;
                self.spatial_ring_r[slot] = self.spatial_ring_r[slot].saturating_add(ch_r);
                let cross = (wp + 6) & SPATIAL_DELAY_MASK;
                self.spatial_ring_l[cross] = self.spatial_ring_l[cross].saturating_sub(ch_r >> 3);
            }

            if self.echo_enabled && ch.echo_send > 0 {
                let send = i32::from(ch.echo_send);
                echo_in_l = echo_in_l.saturating_add((ch_l * send) >> 15);
                echo_in_r = echo_in_r.saturating_add((ch_r * send) >> 15);
            }
        }

        // 2. Mix 3 ADPCM channels with 33-position spatial panning + independent ITD.
        for ch in &mut self.adpcm {
            if !ch.playing {
                continue;
            }
            let s = ch.step(sample_rom);
            if s == 0 {
                continue;
            }
            let pan_idx = usize::from(ch.pan.min((QSOUND_PAN_POSITIONS - 1) as u8));
            let [gl, gr] = PAN_GAIN_Q10[pan_idx];
            let [dl, dr] = PAN_ITD_TAPS[pan_idx];
            let ch_l = (s * gl) >> 10;
            let ch_r = (s * gr) >> 10;
            if dl == 0 {
                dry_l = dry_l.saturating_add(ch_l);
            } else {
                let slot = (wp + dl) & SPATIAL_DELAY_MASK;
                self.spatial_ring_l[slot] = self.spatial_ring_l[slot].saturating_add(ch_l);
            }
            if dr == 0 {
                dry_r = dry_r.saturating_add(ch_r);
            } else {
                let slot = (wp + dr) & SPATIAL_DELAY_MASK;
                self.spatial_ring_r[slot] = self.spatial_ring_r[slot].saturating_add(ch_r);
            }
        }

        // 3. Drain current slot of the per-ear spatial ITD delay ring (exact per-voice delay!).
        let itd_l = self.spatial_ring_l[wp];
        let itd_r = self.spatial_ring_r[wp];
        self.spatial_ring_l[wp] = 0;
        self.spatial_ring_r[wp] = 0;
        self.spatial_pos = (wp + 1) & SPATIAL_DELAY_MASK;

        let mut mix_l = dry_l.saturating_add(itd_l);
        let mut mix_r = dry_r.saturating_add(itd_r);

        // 4. Toggleable damped stereo echo / reverb feedback delay line.
        if self.echo_enabled && self.echo_delay > 0 {
            let delay = (usize::from(self.echo_delay)).clamp(1, QSOUND_ECHO_BUF_LEN - 1);
            let read_pos = (self.echo_pos + QSOUND_ECHO_BUF_LEN - delay) % QSOUND_ECHO_BUF_LEN;
            let tap_l = i32::from(self.echo_buf_l[read_pos]);
            let tap_r = i32::from(self.echo_buf_r[read_pos]);

            // 1-pole low-pass damping in feedback path (`0.75 * tap + 0.25 * prev`).
            self.echo_lp_l = (tap_l * 3 + self.echo_lp_l) >> 2;
            self.echo_lp_r = (tap_r * 3 + self.echo_lp_r) >> 2;

            let fb = i32::from(self.echo_feedback.min(0x6000));
            // Subtle ping-pong stereo cross-coupling for rich arcade hall echo.
            let next_l = echo_in_l + ((((self.echo_lp_l * 3 + self.echo_lp_r) >> 2) * fb) >> 15);
            let next_r = echo_in_r + ((((self.echo_lp_r * 3 + self.echo_lp_l) >> 2) * fb) >> 15);
            self.echo_buf_l[self.echo_pos] = next_l.clamp(-32_768, 32_767) as i16;
            self.echo_buf_r[self.echo_pos] = next_r.clamp(-32_768, 32_767) as i16;
            self.echo_pos = (self.echo_pos + 1) % QSOUND_ECHO_BUF_LEN;

            mix_l = mix_l.saturating_add(tap_l >> 1);
            mix_r = mix_r.saturating_add(tap_r >> 1);
        }

        // Normalize into [-1.0, 1.0] with generous 16-channel headroom.
        const NORM: f32 = 1.0 / 32_768.0;
        (
            ((mix_l as f32) * NORM).clamp(-1.0, 1.0),
            ((mix_r as f32) * NORM).clamp(-1.0, 1.0),
        )
    }

    pub fn save_snapshot(&self) -> QSoundSnapshot {
        QSoundSnapshot {
            data_latch: self.data_latch,
            last_cmd: self.last_cmd,
            pcm: self.pcm,
            adpcm: self.adpcm,
            echo_enabled: self.echo_enabled,
            echo_feedback: self.echo_feedback,
            echo_delay: self.echo_delay,
            echo_pos: self.echo_pos as u16,
            echo_lp_l: self.echo_lp_l,
            echo_lp_r: self.echo_lp_r,
            echo_buf_l: self.echo_buf_l.to_vec(),
            echo_buf_r: self.echo_buf_r.to_vec(),
            spatial_ring_l: self.spatial_ring_l,
            spatial_ring_r: self.spatial_ring_r,
            spatial_pos: self.spatial_pos as u8,
        }
    }

    pub fn load_snapshot(&mut self, st: &QSoundSnapshot) {
        self.data_latch = st.data_latch;
        self.last_cmd = st.last_cmd;
        self.pcm = st.pcm;
        self.adpcm = st.adpcm;
        self.echo_enabled = st.echo_enabled;
        self.echo_feedback = st.echo_feedback;
        self.echo_delay = st.echo_delay.min((QSOUND_ECHO_BUF_LEN - 1) as u16);
        self.echo_pos = usize::from(st.echo_pos) % QSOUND_ECHO_BUF_LEN;
        self.echo_lp_l = st.echo_lp_l;
        self.echo_lp_r = st.echo_lp_r;
        self.echo_buf_l.fill(0);
        self.echo_buf_r.fill(0);
        let nl = st.echo_buf_l.len().min(QSOUND_ECHO_BUF_LEN);
        let nr = st.echo_buf_r.len().min(QSOUND_ECHO_BUF_LEN);
        self.echo_buf_l[..nl].copy_from_slice(&st.echo_buf_l[..nl]);
        self.echo_buf_r[..nr].copy_from_slice(&st.echo_buf_r[..nr]);
        self.spatial_ring_l = st.spatial_ring_l;
        self.spatial_ring_r = st.spatial_ring_r;
        self.spatial_pos = usize::from(st.spatial_pos) & SPATIAL_DELAY_MASK;
    }
}
