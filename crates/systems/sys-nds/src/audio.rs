// SPDX-License-Identifier: MIT
//! Clean-room 16-channel NDS ARM7 Sound Engine (PCM8, PCM16, IMA-ADPCM, PSG ch 8–13,
//! Noise ch 14–15, panning/volume/repeat/one-shot, 2 sound capture channels, `SOUNDCNT`,
//! `SOUNDBIAS`) outputting native 32,768 Hz stereo `f32` samples with zero hot-loop allocations.

use serde::{Deserialize, Serialize};

use crate::profile::{NDS_ARM7_CYCLES_PER_SAMPLE, NDS_AUDIO_SAMPLE_RATE_HZ};

/// Number of hardware ARM7 sound channels.
pub const NDS_SOUND_CHANNELS: usize = 16;
/// Number of hardware ARM7 sound capture units.
pub const NDS_CAPTURE_CHANNELS: usize = 2;

/// Public standard IMA-ADPCM index step delta table (8 entries, symmetric for sign bit).
const ADPCM_INDEX_TABLE: [i8; 8] = [-1, -1, -1, -1, 2, 4, 6, 8];

/// Public standard IMA-ADPCM quantizer step size table (89 entries).
const ADPCM_STEP_TABLE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

/// Static-dispatch memory interface used by [`NdsAudio`] for DMA sample reads and capture writes.
pub trait AudioMemoryBus {
    fn read_u8(&self, addr: u32) -> u8;
    fn write_u8(&mut self, addr: u32, val: u8);

    #[inline]
    fn read_u16(&self, addr: u32) -> u16 {
        let a = addr & !1;
        u16::from_le_bytes([self.read_u8(a), self.read_u8(a.wrapping_add(1))])
    }

    #[inline]
    fn read_u32(&self, addr: u32) -> u32 {
        let a = addr & !3;
        u32::from_le_bytes([
            self.read_u8(a),
            self.read_u8(a.wrapping_add(1)),
            self.read_u8(a.wrapping_add(2)),
            self.read_u8(a.wrapping_add(3)),
        ])
    }

    #[inline]
    fn write_u16(&mut self, addr: u32, val: u16) {
        let a = addr & !1;
        let le = val.to_le_bytes();
        self.write_u8(a, le[0]);
        self.write_u8(a.wrapping_add(1), le[1]);
    }
}

/// Decoded NDS sound channel playback format (`SOUNDxCNT` bits 29..30).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SoundFormat {
    Pcm8 = 0,
    Pcm16 = 1,
    ImaAdpcm = 2,
    PsgOrNoise = 3,
}

impl SoundFormat {
    #[inline]
    pub const fn from_cnt(cnt: u32) -> Self {
        match (cnt >> 29) & 3 {
            0 => Self::Pcm8,
            1 => Self::Pcm16,
            2 => Self::ImaAdpcm,
            _ => Self::PsgOrNoise,
        }
    }
}

/// Hardware state for one of the 16 ARM7 sound channels.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoundChannel {
    /// `SOUNDxCNT` (`$0400_0400 + x*16`).
    pub cnt: u32,
    /// `SOUNDxSAD` (`$0400_0404 + x*16`, 27-bit word-aligned start address).
    pub sad: u32,
    /// `SOUNDxTMR` (`$0400_0408 + x*16`, timer reload value).
    pub tmr: u16,
    /// `SOUNDxPNT` (`$0400_040A + x*16`, loop start in 32-bit words).
    pub pnt: u16,
    /// `SOUNDxLEN` (`$0400_040C + x*16`, 22-bit length after loop point in 32-bit words).
    pub len: u32,

    // Active runtime state
    pub active: bool,
    pub timer_accum: u32,
    /// Byte offset from `sad` for PCM8/PCM16/ADPCM.
    pub byte_pos: u32,
    /// High-nibble toggle for IMA-ADPCM (`false` = low nibble, `true` = high nibble).
    pub adpcm_high_nibble: bool,
    pub adpcm_header_loaded: bool,
    pub adpcm_pcm: i16,
    pub adpcm_index: i8,
    pub adpcm_loop_pcm: i16,
    pub adpcm_loop_index: i8,
    pub adpcm_loop_saved: bool,
    /// Current 8-step square-wave phase (channels 8..13).
    pub psg_phase: u8,
    /// 15-bit LFSR state for noise (channels 14..15).
    pub noise_lfsr: u16,
    /// Most recently latched signed 16-bit sample (`-32768..=32767`).
    pub current_sample: i16,
}

impl Default for SoundChannel {
    fn default() -> Self {
        Self {
            cnt: 0,
            sad: 0,
            tmr: 0,
            pnt: 0,
            len: 0,
            active: false,
            timer_accum: 0,
            byte_pos: 0,
            adpcm_high_nibble: false,
            adpcm_header_loaded: false,
            adpcm_pcm: 0,
            adpcm_index: 0,
            adpcm_loop_pcm: 0,
            adpcm_loop_index: 0,
            adpcm_loop_saved: false,
            psg_phase: 0,
            noise_lfsr: 0x7FFF,
            current_sample: 0,
        }
    }
}

impl SoundChannel {
    /// Returns channel playback format.
    #[inline]
    pub const fn format(&self) -> SoundFormat {
        SoundFormat::from_cnt(self.cnt)
    }

    /// ARM7 clock cycles per sample tick (`2 × (0x10000 - tmr)`).
    #[inline]
    pub const fn period_arm7_cycles(&self) -> u32 {
        (0x1_0000u32 - self.tmr as u32) << 1
    }

    /// Volume multiplier (`0..=128`; hardware maps `127 -> 128`).
    #[inline]
    pub const fn volume_mul(&self) -> i32 {
        let v = (self.cnt & 0x7F) as i32;
        if v == 127 {
            128
        } else {
            v
        }
    }

    /// Volume divider right shift (`0, 1, 2, 4`).
    #[inline]
    pub const fn volume_shift(&self) -> u32 {
        match (self.cnt >> 8) & 3 {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => 4,
        }
    }

    /// Panning factor (`0..=128`, `0` = full left, `64` = center, `128` = full right).
    #[inline]
    pub const fn panning(&self) -> i32 {
        let p = ((self.cnt >> 16) & 0x7F) as i32;
        if p == 127 {
            128
        } else {
            p
        }
    }

    /// Starts/reloads playback when `SOUNDxCNT` bit 31 transitions 0 -> 1.
    pub fn trigger_start(&mut self) {
        self.active = true;
        self.cnt |= 1 << 31;
        self.timer_accum = 0;
        self.byte_pos = 0;
        self.adpcm_high_nibble = false;
        self.adpcm_header_loaded = false;
        self.adpcm_pcm = 0;
        self.adpcm_index = 0;
        self.adpcm_loop_pcm = 0;
        self.adpcm_loop_index = 0;
        self.adpcm_loop_saved = false;
        self.psg_phase = 0;
        self.noise_lfsr = 0x7FFF;
        self.current_sample = 0;
    }

    /// Stops playback and clears `SOUNDxCNT` bit 31 (preserving `current_sample` if Hold bit 15 set).
    #[inline]
    pub fn stop(&mut self) {
        self.active = false;
        self.cnt &= !(1 << 31);
        if (self.cnt & (1 << 15)) == 0 {
            self.current_sample = 0;
        }
    }

    /// Advances this channel by `arm7_cycles` using static-dispatch memory reads.
    #[inline]
    fn advance<B: AudioMemoryBus>(&mut self, channel_idx: usize, bus: &B, arm7_cycles: u32) {
        if !self.active {
            if (self.cnt & (1 << 15)) == 0 {
                self.current_sample = 0;
            }
            return;
        }

        let period = self.period_arm7_cycles().max(2);
        self.timer_accum = self.timer_accum.saturating_add(arm7_cycles);
        while self.timer_accum >= period {
            self.timer_accum -= period;
            self.step_one_tick(channel_idx, bus);
            if !self.active {
                break;
            }
        }
    }

    fn step_one_tick<B: AudioMemoryBus>(&mut self, channel_idx: usize, bus: &B) {
        let format = self.format();
        let loop_start_bytes = (self.pnt as u32) * 4;
        let total_bytes = (self.pnt as u32).saturating_add(self.len) * 4;
        let repeat_mode = (self.cnt >> 27) & 3;

        match format {
            SoundFormat::Pcm8 => {
                if total_bytes == 0 {
                    self.stop();
                    return;
                }
                if self.byte_pos >= total_bytes {
                    if repeat_mode == 1 {
                        self.byte_pos = loop_start_bytes;
                    } else {
                        self.stop();
                        return;
                    }
                }
                let raw = bus.read_u8(self.sad.wrapping_add(self.byte_pos)) as i8;
                self.current_sample = (raw as i16) << 8;
                self.byte_pos += 1;
                if self.byte_pos >= total_bytes && repeat_mode == 1 {
                    self.byte_pos = loop_start_bytes;
                }
            }
            SoundFormat::Pcm16 => {
                if total_bytes < 2 {
                    self.stop();
                    return;
                }
                if self.byte_pos + 1 >= total_bytes {
                    if repeat_mode == 1 {
                        self.byte_pos = loop_start_bytes;
                    } else {
                        self.stop();
                        return;
                    }
                }
                let raw = bus.read_u16(self.sad.wrapping_add(self.byte_pos)) as i16;
                self.current_sample = raw;
                self.byte_pos += 2;
                if self.byte_pos >= total_bytes && repeat_mode == 1 {
                    self.byte_pos = loop_start_bytes;
                }
            }
            SoundFormat::ImaAdpcm => {
                if total_bytes < 4 {
                    self.stop();
                    return;
                }
                let loop_save_pos = loop_start_bytes.max(4);
                if !self.adpcm_header_loaded {
                    let hdr = bus.read_u32(self.sad);
                    self.adpcm_pcm = (hdr & 0xFFFF) as i16;
                    self.adpcm_index = ((hdr >> 16) & 0x7F).min(88) as i8;
                    self.adpcm_header_loaded = true;
                    self.byte_pos = 4;
                    self.adpcm_high_nibble = false;
                    self.current_sample = self.adpcm_pcm;
                    return;
                }
                if self.byte_pos >= total_bytes {
                    if repeat_mode == 1 {
                        if total_bytes <= 4 {
                            self.current_sample = self.adpcm_pcm;
                            return;
                        }
                        self.byte_pos = loop_save_pos;
                        self.adpcm_high_nibble = false;
                        if self.adpcm_loop_saved {
                            self.adpcm_pcm = self.adpcm_loop_pcm;
                            self.adpcm_index = self.adpcm_loop_index;
                        }
                    } else {
                        self.stop();
                        return;
                    }
                }
                if !self.adpcm_loop_saved
                    && self.byte_pos == loop_save_pos
                    && !self.adpcm_high_nibble
                {
                    self.adpcm_loop_pcm = self.adpcm_pcm;
                    self.adpcm_loop_index = self.adpcm_index;
                    self.adpcm_loop_saved = true;
                }

                let byte = bus.read_u8(self.sad.wrapping_add(self.byte_pos));
                let nibble = if self.adpcm_high_nibble {
                    self.adpcm_high_nibble = false;
                    self.byte_pos += 1;
                    (byte >> 4) & 0x0F
                } else {
                    self.adpcm_high_nibble = true;
                    byte & 0x0F
                };

                let step = ADPCM_STEP_TABLE[self.adpcm_index as usize];
                let mut diff = step >> 3;
                if (nibble & 1) != 0 {
                    diff += step >> 2;
                }
                if (nibble & 2) != 0 {
                    diff += step >> 1;
                }
                if (nibble & 4) != 0 {
                    diff += step;
                }
                let next_pcm = if (nibble & 8) != 0 {
                    (self.adpcm_pcm as i32 - diff).clamp(-0x7FFF, 0x7FFF)
                } else {
                    (self.adpcm_pcm as i32 + diff).clamp(-0x7FFF, 0x7FFF)
                };
                self.adpcm_pcm = next_pcm as i16;
                self.adpcm_index = (self.adpcm_index as i32
                    + ADPCM_INDEX_TABLE[(nibble & 7) as usize] as i32)
                    .clamp(0, 88) as i8;
                self.current_sample = self.adpcm_pcm;

                if self.byte_pos >= total_bytes && !self.adpcm_high_nibble && repeat_mode == 1 {
                    self.byte_pos = loop_save_pos;
                    if self.adpcm_loop_saved {
                        self.adpcm_pcm = self.adpcm_loop_pcm;
                        self.adpcm_index = self.adpcm_loop_index;
                    }
                }
            }
            SoundFormat::PsgOrNoise => {
                if (8..=13).contains(&channel_idx) {
                    let duty = ((self.cnt >> 24) & 7) as u8;
                    self.current_sample = if duty == 7 {
                        -0x7FFF
                    } else if self.psg_phase >= (7 - duty) {
                        0x7FFF
                    } else {
                        -0x7FFF
                    };
                    self.psg_phase = (self.psg_phase + 1) & 7;
                } else if channel_idx == 14 || channel_idx == 15 {
                    let carry = self.noise_lfsr & 1;
                    self.noise_lfsr >>= 1;
                    if carry != 0 {
                        self.noise_lfsr ^= 0x6000;
                        self.current_sample = -0x7FFF;
                    } else {
                        self.current_sample = 0x7FFF;
                    }
                } else {
                    self.current_sample = 0;
                }
            }
        }
    }

    /// Computes `(left_contrib, right_contrib)` after channel volume multiplier, divider, and pan.
    #[inline]
    fn mixed_stereo(&self) -> (i32, i32) {
        if !self.active && (self.cnt & (1 << 15)) == 0 {
            return (0, 0);
        }
        let s = self.current_sample as i64;
        let vol = self.volume_mul() as i64;
        let scaled = (s * vol) >> (7 + self.volume_shift());
        let pan = self.panning() as i64;
        let left = ((scaled * (128 - pan)) >> 7) as i32;
        let right = ((scaled * pan) >> 7) as i32;
        (left, right)
    }
}

/// Hardware state for one of the 2 ARM7 sound capture units (`SNDCAP0`/`SNDCAP1`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoundCapture {
    /// `SNDCAPxCNT` (`$0400_0508` / `$0400_0509`).
    pub cnt: u8,
    /// `SNDCAPxDAD` (`$0400_0510` / `$0400_0518`, 27-bit word-aligned destination).
    pub dad: u32,
    /// `SNDCAPxLEN` (`$0400_0514` / `$0400_051C`, capture buffer length in 32-bit words).
    pub len: u16,
    /// Current byte offset into capture buffer.
    pub byte_pos: u32,
    /// Timer accumulator synchronized with associated channel (Ch1 for Cap0, Ch3 for Cap1).
    pub timer_accum: u32,
}

impl SoundCapture {
    #[inline]
    pub const fn is_active(&self) -> bool {
        (self.cnt & 0x80) != 0
    }

    #[inline]
    pub const fn one_shot(&self) -> bool {
        (self.cnt & 0x04) != 0
    }

    #[inline]
    pub const fn is_pcm8(&self) -> bool {
        (self.cnt & 0x08) != 0
    }

    #[inline]
    pub const fn source_is_channel(&self) -> bool {
        (self.cnt & 0x02) != 0
    }

    #[inline]
    pub fn write_cnt(&mut self, val: u8) {
        let was_active = self.is_active();
        self.cnt = val & 0x8F;
        if !was_active && self.is_active() {
            self.byte_pos = 0;
            self.timer_accum = 0;
        }
    }

    fn advance<B: AudioMemoryBus>(
        &mut self,
        bus: &mut B,
        arm7_cycles: u32,
        timer_period: u32,
        sample: i16,
    ) {
        if !self.is_active() {
            return;
        }
        let total_bytes = (self.len as u32).max(1) * 4;
        let period = timer_period.max(2);
        self.timer_accum = self.timer_accum.saturating_add(arm7_cycles);
        while self.timer_accum >= period {
            self.timer_accum -= period;
            let addr = self.dad.wrapping_add(self.byte_pos);
            if self.is_pcm8() {
                bus.write_u8(addr, (sample >> 8) as u8);
                self.byte_pos += 1;
            } else {
                bus.write_u16(addr, sample as u16);
                self.byte_pos += 2;
            }
            if self.byte_pos >= total_bytes {
                self.byte_pos = 0;
                if self.one_shot() {
                    self.cnt &= !0x80;
                    break;
                }
            }
        }
    }
}

/// Complete 16-channel NDS ARM7 Sound Engine + 2 Sound Capture units.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NdsAudio {
    pub channels: [SoundChannel; NDS_SOUND_CHANNELS],
    pub captures: [SoundCapture; NDS_CAPTURE_CHANNELS],
    /// `SOUNDCNT` (`$0400_0500`).
    pub soundcnt: u16,
    /// `SOUNDBIAS` (`$0400_0504`, default `0x0200`).
    pub soundbias: u16,
    /// Remainder ARM7 cycles toward the next 32,768 Hz (`1024`-cycle) output sample.
    pub sample_cycle_accum: u32,
}

impl Default for NdsAudio {
    fn default() -> Self {
        Self::new()
    }
}

impl NdsAudio {
    /// Native output sample rate in Hz (`32,768 Hz`).
    pub const SAMPLE_RATE_HZ: u32 = NDS_AUDIO_SAMPLE_RATE_HZ;

    pub fn new() -> Self {
        Self {
            channels: core::array::from_fn(|_| SoundChannel::default()),
            captures: [SoundCapture::default(), SoundCapture::default()],
            soundcnt: 0,
            soundbias: 0x0200,
            sample_cycle_accum: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Reads a 32-bit ARM7 sound register at offset `0x400..0x520` (`addr & 0xFFF`).
    pub fn read_reg32(&self, offset: u32) -> u32 {
        if (0x400..0x500).contains(&offset) {
            let ch = ((offset - 0x400) >> 4) as usize;
            let reg = offset & 0x0F;
            let c = &self.channels[ch];
            return match reg {
                0x00 => c.cnt,
                0x04 => c.sad,
                0x08 => (c.tmr as u32) | ((c.pnt as u32) << 16),
                0x0C => c.len,
                _ => 0,
            };
        }
        match offset {
            0x500 => self.soundcnt as u32,
            0x504 => self.soundbias as u32,
            0x508 => (self.captures[0].cnt as u32) | ((self.captures[1].cnt as u32) << 8),
            0x510 => self.captures[0].dad,
            0x514 => self.captures[0].len as u32,
            0x518 => self.captures[1].dad,
            0x51C => self.captures[1].len as u32,
            _ => 0,
        }
    }

    /// Reads a 16-bit ARM7 sound register at offset `0x400..0x520`.
    pub fn read_reg16(&self, offset: u32) -> u16 {
        let word = self.read_reg32(offset & !3);
        if (offset & 2) != 0 {
            (word >> 16) as u16
        } else {
            word as u16
        }
    }

    /// Reads an 8-bit ARM7 sound register at offset `0x400..0x520`.
    pub fn read_reg8(&self, offset: u32) -> u8 {
        let word = self.read_reg32(offset & !3);
        ((word >> ((offset & 3) * 8)) & 0xFF) as u8
    }

    /// Writes a 32-bit ARM7 sound register at offset `0x400..0x520`.
    pub fn write_reg32(&mut self, offset: u32, val: u32) {
        if (0x400..0x500).contains(&offset) {
            let ch = ((offset - 0x400) >> 4) as usize;
            let reg = offset & 0x0F;
            let c = &mut self.channels[ch];
            match reg {
                0x00 => {
                    let was_on = (c.cnt & (1 << 31)) != 0;
                    c.cnt = val & 0xFF7F_837F;
                    let now_on = (c.cnt & (1 << 31)) != 0;
                    if !was_on && now_on {
                        c.trigger_start();
                    } else if !now_on {
                        c.stop();
                    }
                }
                0x04 => c.sad = val & 0x07FF_FFFC,
                0x08 => {
                    c.tmr = (val & 0xFFFF) as u16;
                    c.pnt = ((val >> 16) & 0xFFFF) as u16;
                }
                0x0C => c.len = val & 0x003F_FFFF,
                _ => {}
            }
            return;
        }
        match offset {
            0x500 => self.soundcnt = (val as u16) & 0xBF7F,
            0x504 => self.soundbias = (val as u16) & 0x03FF,
            0x508 => {
                self.captures[0].write_cnt((val & 0xFF) as u8);
                self.captures[1].write_cnt(((val >> 8) & 0xFF) as u8);
            }
            0x510 => self.captures[0].dad = val & 0x07FF_FFFC,
            0x514 => self.captures[0].len = (val & 0xFFFF) as u16,
            0x518 => self.captures[1].dad = val & 0x07FF_FFFC,
            0x51C => self.captures[1].len = (val & 0xFFFF) as u16,
            _ => {}
        }
    }

    /// Writes a 16-bit ARM7 sound register at offset `0x400..0x520`.
    pub fn write_reg16(&mut self, offset: u32, val: u16) {
        let aligned = offset & !3;
        let cur = self.read_reg32(aligned);
        let merged = if (offset & 2) != 0 {
            (cur & 0x0000_FFFF) | ((val as u32) << 16)
        } else {
            (cur & 0xFFFF_0000) | (val as u32)
        };
        self.write_reg32(aligned, merged);
    }

    /// Writes an 8-bit ARM7 sound register at offset `0x400..0x520`.
    pub fn write_reg8(&mut self, offset: u32, val: u8) {
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        let cur = self.read_reg32(aligned);
        let merged = (cur & !(0xFFu32 << shift)) | ((val as u32) << shift);
        self.write_reg32(aligned, merged);
    }

    /// Advances the 16-channel mixer and 2 capture units by one native 32,768 Hz sample period
    /// (`1024` ARM7 cycles), returning normalized stereo `[left, right]` in `[-1.0, 1.0]`.
    pub fn step_sample<B: AudioMemoryBus>(&mut self, bus: &mut B) -> [f32; 2] {
        let mut mixer_l: i32 = 0;
        let mut mixer_r: i32 = 0;
        let mut ch0_l: i32 = 0;
        let mut ch1_l: i32 = 0;
        let mut ch1_r: i32 = 0;
        let mut ch2_r: i32 = 0;
        let mut ch3_l: i32 = 0;
        let mut ch3_r: i32 = 0;

        let skip_ch1 = (self.soundcnt & (1 << 12)) != 0;
        let skip_ch3 = (self.soundcnt & (1 << 13)) != 0;

        for idx in 0..NDS_SOUND_CHANNELS {
            self.channels[idx].advance(idx, bus, NDS_ARM7_CYCLES_PER_SAMPLE);
            let (l, r) = self.channels[idx].mixed_stereo();
            match idx {
                0 => {
                    ch0_l = l;
                    mixer_l += l;
                    mixer_r += r;
                }
                1 => {
                    ch1_l = l;
                    ch1_r = r;
                    if !skip_ch1 {
                        mixer_l += l;
                        mixer_r += r;
                    }
                }
                2 => {
                    ch2_r = r;
                    mixer_l += l;
                    mixer_r += r;
                }
                3 => {
                    ch3_l = l;
                    ch3_r = r;
                    if !skip_ch3 {
                        mixer_l += l;
                        mixer_r += r;
                    }
                }
                _ => {
                    mixer_l += l;
                    mixer_r += r;
                }
            }
        }

        // Advance Sound Capture 0 (paired with Channel 1 timer) & Capture 1 (Channel 3 timer).
        let cap0_src = if self.captures[0].source_is_channel() {
            ch0_l.clamp(-32768, 32767) as i16
        } else {
            mixer_l.clamp(-32768, 32767) as i16
        };
        let cap1_src = if self.captures[1].source_is_channel() {
            ch2_r.clamp(-32768, 32767) as i16
        } else {
            mixer_r.clamp(-32768, 32767) as i16
        };
        let cap0_period = self.channels[1].period_arm7_cycles();
        let cap1_period = self.channels[3].period_arm7_cycles();
        self.captures[0].advance(bus, NDS_ARM7_CYCLES_PER_SAMPLE, cap0_period, cap0_src);
        self.captures[1].advance(bus, NDS_ARM7_CYCLES_PER_SAMPLE, cap1_period, cap1_src);

        if (self.soundcnt & (1 << 15)) == 0 {
            return [0.0, 0.0];
        }

        let left_raw = match (self.soundcnt >> 8) & 3 {
            0 => mixer_l,
            1 => ch1_l,
            2 => ch3_l,
            _ => ch1_l + ch3_l,
        };
        let right_raw = match (self.soundcnt >> 10) & 3 {
            0 => mixer_r,
            1 => ch1_r,
            2 => ch3_r,
            _ => ch1_r + ch3_r,
        };

        let master_vol = {
            let v = (self.soundcnt & 0x7F) as i32;
            if v == 127 {
                128
            } else {
                v
            }
        };

        // Apply master volume (`>> 7`) and scale to [-1.0, 1.0] without DC offset bias
        // (bias in hardware is strictly an unsigned DAC shift centered on SOUNDBIAS).
        let out_l = ((left_raw as i64 * master_vol as i64) >> 7) as f32 / 32_768.0;
        let out_r = ((right_raw as i64 * master_vol as i64) >> 7) as f32 / 32_768.0;
        [out_l.clamp(-1.0, 1.0), out_r.clamp(-1.0, 1.0)]
    }

    /// Advances by `arm7_cycles` and writes interleaved stereo `f32` samples into `out_stereo`,
    /// returning the number of stereo frames written (zero heap allocations).
    pub fn step_cycles<B: AudioMemoryBus>(
        &mut self,
        bus: &mut B,
        arm7_cycles: u32,
        out_stereo: &mut [f32],
    ) -> usize {
        self.sample_cycle_accum = self.sample_cycle_accum.saturating_add(arm7_cycles);
        let max_frames = out_stereo.len() / 2;
        let mut produced = 0usize;
        while self.sample_cycle_accum >= NDS_ARM7_CYCLES_PER_SAMPLE {
            self.sample_cycle_accum -= NDS_ARM7_CYCLES_PER_SAMPLE;
            let [l, r] = self.step_sample(bus);
            if produced < max_frames {
                out_stereo[produced * 2] = l;
                out_stereo[produced * 2 + 1] = r;
                produced += 1;
            }
        }
        produced
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FlatAudioRam(Vec<u8>);

    impl AudioMemoryBus for FlatAudioRam {
        fn read_u8(&self, addr: u32) -> u8 {
            self.0.get(addr as usize).copied().unwrap_or(0)
        }

        fn write_u8(&mut self, addr: u32, val: u8) {
            if let Some(slot) = self.0.get_mut(addr as usize) {
                *slot = val;
            }
        }
    }

    #[test]
    fn audio_pcm8_pcm16_adpcm_psg_noise_and_capture() {
        let mut ram = FlatAudioRam(vec![0u8; 4096]);
        // PCM8 buffer at 0x000: [64, -64, 64, -64]
        ram.0[0..4].copy_from_slice(&[64u8, (-64i8) as u8, 64u8, (-64i8) as u8]);
        // PCM16 buffer at 0x100: [16384, -16384]
        ram.0[0x100..0x102].copy_from_slice(&16384i16.to_le_bytes());
        ram.0[0x102..0x104].copy_from_slice(&(-16384i16).to_le_bytes());
        // IMA-ADPCM buffer at 0x200: header pcm=0, idx=10, nibbles 0x07, 0x0F...
        ram.0[0x200..0x202].copy_from_slice(&0i16.to_le_bytes());
        ram.0[0x202] = 10;
        ram.0[0x203] = 0;
        ram.0[0x204..0x208].copy_from_slice(&[0x77, 0xFF, 0x33, 0x88]);

        let mut audio = NdsAudio::new();
        // Enable master mixer at full volume (127)
        audio.write_reg16(0x500, (1 << 15) | 127);

        // Ch0: PCM8, full vol (127), pan=0 (full left), loop, timer=0xFE00 (period=1024)
        audio.write_reg32(0x404, 0x000);
        audio.write_reg32(0x408, 0xFE00); // tmr=0xFE00, pnt=0
        audio.write_reg32(0x40C, 1); // 4 bytes
        audio.write_reg32(0x400, (1 << 31) | (1 << 27) | 127);
        let s0 = audio.step_sample(&mut ram);
        assert!(s0[0] > 0.2 && s0[1].abs() < 1e-6);

        // Ch1: PCM16, full vol, pan=127 (full right), one-shot
        audio.write_reg32(0x400, 0); // mute ch0
        audio.write_reg32(0x414, 0x100);
        audio.write_reg32(0x418, 0xFE00);
        audio.write_reg32(0x41C, 1); // 4 bytes = 2 samples
        audio.write_reg32(0x410, (1 << 31) | (1 << 29) | (2 << 27) | (127 << 16) | 127);
        let s1 = audio.step_sample(&mut ram);
        assert!(s1[1] > 0.45 && s1[0].abs() < 1e-6);
        let s2 = audio.step_sample(&mut ram);
        assert!(s2[1] < -0.45);
        // Next tick detects end of one-shot buffer and stops cleanly
        let s3 = audio.step_sample(&mut ram);
        assert!(s3[1].abs() < 1e-6);
        assert!(!audio.channels[1].active);

        // Ch2: IMA-ADPCM (tick 1 emits header pcm=0, tick 2 decodes nibble 0 = 0x7 > 0)
        audio.write_reg32(0x424, 0x200);
        audio.write_reg32(0x428, 0xFE00);
        audio.write_reg32(0x42C, 2); // 8 bytes total (4B hdr + 4B data)
        audio.write_reg32(0x420, (1 << 31) | (2 << 29) | (1 << 27) | (64 << 16) | 127);
        let s_adpcm_hdr = audio.step_sample(&mut ram);
        assert!(s_adpcm_hdr[0].abs() < 1e-6 && s_adpcm_hdr[1].abs() < 1e-6);
        let s_adpcm = audio.step_sample(&mut ram);
        assert!(s_adpcm[0] > 0.0 && s_adpcm[1] > 0.0);
        audio.write_reg32(0x420, 0);

        // Ch8: PSG 50% duty square wave (duty=3 -> 4 low, 4 high)
        audio.write_reg32(0x488, 0xFE00);
        audio.write_reg32(0x480, (1 << 31) | (3 << 29) | (3 << 24) | (64 << 16) | 127);
        let mut saw_neg = false;
        let mut saw_pos = false;
        for _ in 0..8 {
            let [l, _] = audio.step_sample(&mut ram);
            if l < -0.2 {
                saw_neg = true;
            }
            if l > 0.2 {
                saw_pos = true;
            }
        }
        assert!(saw_neg && saw_pos);
        audio.write_reg32(0x480, 0);

        // Ch14: Noise LFSR produces varying non-zero samples
        audio.write_reg32(0x4E8, 0xFE00);
        audio.write_reg32(0x4E0, (1 << 31) | (3 << 29) | (64 << 16) | 127);
        let mut noise_vals = Vec::new();
        for _ in 0..16 {
            noise_vals.push(audio.step_sample(&mut ram)[0]);
        }
        assert!(noise_vals.iter().any(|&v| v > 0.0));
        assert!(noise_vals.iter().any(|&v| v < 0.0));

        // Capture 0: captures mixer left into RAM at 0x800 (PCM16, 1 word = 2 samples)
        audio.write_reg32(0x418, 0xFE00); // Ch1 timer drives Cap0
        audio.write_reg32(0x510, 0x800);
        audio.write_reg32(0x514, 1); // 4 bytes
        audio.write_reg8(0x508, 0x84); // Start + One-Shot + PCM16 + Mixer
        let mut out_buf = [0.0f32; 8];
        let frames = audio.step_cycles(&mut ram, NDS_ARM7_CYCLES_PER_SAMPLE * 2, &mut out_buf);
        assert_eq!(frames, 2);
        assert!(!audio.captures[0].is_active());
        let cap_sample0 = i16::from_le_bytes([ram.0[0x800], ram.0[0x801]]);
        assert_ne!(cap_sample0, 0);

        // Serde SaveState round-trip
        let encoded = postcard::to_allocvec(&audio).unwrap();
        let decoded: NdsAudio = postcard::from_bytes(&encoded).unwrap();
        assert_eq!(decoded, audio);
    }

    #[test]
    fn adpcm_initial_header_tick_pnt_zero_loop_and_psg_duty7() {
        let mut ram = FlatAudioRam(vec![0u8; 1024]);
        // IMA-ADPCM at 0x100: initial pcm = 4096, index = 20; 4 bytes of data (8 nibbles)
        ram.0[0x100..0x102].copy_from_slice(&4096i16.to_le_bytes());
        ram.0[0x102] = 20;
        ram.0[0x103] = 0;
        ram.0[0x104..0x108].copy_from_slice(&[0x77, 0x77, 0x77, 0x77]);

        let mut audio = NdsAudio::new();
        audio.write_reg16(0x500, (1 << 15) | 127);

        // Ch0: IMA-ADPCM, loop mode (repeat=1), pnt=0, len=2 (total=8B: 4B hdr + 4B data)
        audio.write_reg32(0x404, 0x100);
        audio.write_reg32(0x408, 0xFE00); // tmr=0xFE00 (1 tick per sample), pnt=0
        audio.write_reg32(0x40C, 2);
        audio.write_reg32(0x400, (1 << 31) | (2 << 29) | (1 << 27) | (64 << 16) | 127);

        // Tick 1 MUST emit header adpcm_pcm (4096) BEFORE decoding nibble 0
        let _ = audio.step_sample(&mut ram);
        assert_eq!(audio.channels[0].current_sample, 4096);
        assert_eq!(audio.channels[0].adpcm_index, 20);
        assert_eq!(audio.channels[0].byte_pos, 4);
        assert!(!audio.channels[0].adpcm_high_nibble);

        // Ticks 2..=9 decode the 8 nibbles of the first loop pass
        let mut first_pass = [0i16; 8];
        for slot in &mut first_pass {
            let _ = audio.step_sample(&mut ram);
            *slot = audio.channels[0].current_sample;
        }
        assert!(audio.channels[0].adpcm_loop_saved);
        assert_eq!(audio.channels[0].adpcm_loop_pcm, 4096);
        assert_eq!(audio.channels[0].adpcm_loop_index, 20);
        assert!(first_pass[0] > 4096);
        assert!(first_pass[7] > first_pass[0]);

        // Ticks 10..=17 must restore (4096, 20) at byte 4 and reproduce first_pass identically!
        let mut second_pass = [0i16; 8];
        for slot in &mut second_pass {
            let _ = audio.step_sample(&mut ram);
            *slot = audio.channels[0].current_sample;
        }
        assert_eq!(second_pass, first_pass);
        audio.write_reg32(0x400, 0);

        // PSG Ch8 duty == 7 must output 0% high (-0x7FFF for all 8 phase steps)
        audio.write_reg32(0x488, 0xFE00);
        audio.write_reg32(0x480, (1 << 31) | (3 << 29) | (7 << 24) | (64 << 16) | 127);
        for step in 0..16 {
            let [l, r] = audio.step_sample(&mut ram);
            assert_eq!(
                audio.channels[8].current_sample, -0x7FFF,
                "PSG duty=7 step {step} must be -0x7FFF"
            );
            assert!(l < -0.4 && r < -0.4);
        }
    }
}
