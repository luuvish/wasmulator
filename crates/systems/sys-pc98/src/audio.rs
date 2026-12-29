// SPDX-License-Identifier: MIT
//! Complete clean-room NEC PC-9801 / PC-9821 audio subsystem:
//! - PC-9801-26K: Yamaha YM2203 OPN (`$188/$18A`, 3.9936 MHz)
//! - PC-9801-86: Yamaha YM2608 OPNA (`$188..$18E`, 7.9872 MHz) + Sound ID (`$A460`) +
//!   32 KiB 16-bit Stereo PCM FIFO (`$A466..$A46C`) with IRQ12
//! - PC-9821 CS4231 WSS: 16-bit Stereo PCM codec (`$F40..$F47`) with IRQ12
//! - PIT Ch1 hardware beeper (gated by PPI `$37` `0x06`/`0x07`)
//! - OPN SSG 2-player Atari/PC-98 joypad I/O (`$0E`/`$0F`)
//! - 16-tap+ SIMD windowed-Sinc 48 kHz `DrcResampler` with post-clamp (`peak <= 1.0`, 0 NaN/Inf).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime_common::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_opn::{OpnChip, OpnSnapshot, OpnVariant};
use wasmulator_sound_psg::PsgIoPorts;

use crate::profile::ResolvedSoundBoard;

/// YM2203 OPN master clock (`3.9936 MHz`).
pub const OPN_26K_CLOCK_HZ: u32 = 3_993_600;
/// YM2608 OPNA master clock (`7.9872 MHz`).
pub const OPN_86_CLOCK_HZ: u32 = 7_987_200;
/// PC-9801-86 stereo PCM FIFO capacity (`32 KiB`).
pub const PCM86_FIFO_BYTES: usize = 32 * 1024;
/// CS4231 WSS PIO PCM ring buffer capacity (`16 KiB`).
pub const CS4231_FIFO_BYTES: usize = 16 * 1024;

/// Pre-allocated stereo sample buffer capacity (4096 stereo frames = 8192 `f32`).
const SAMPLE_BUF_CAPACITY: usize = 8192;
/// 1st-order DC-blocking high-pass filter coefficient at ~55.47 kHz.
const DC_BLOCK_ALPHA: f32 = 0.9970;
/// PC-9801-86 PCM FIFO playback sample rates indexed by `$A468` bits `2..0`.
const PCM86_RATES_HZ: [u32; 8] = [44_100, 33_075, 22_050, 16_538, 11_025, 8_269, 5_513, 4_134];
/// CS4231 WSS base sample rates (indexed by `I8` bits `3..0`: bit 0 selects XTAL2 16.9344 vs XTAL1 24.576 MHz).
const CS4231_RATES_HZ: [u32; 16] = [
    8_000, 5_513, 16_000, 11_025, 27_429, 18_900, 32_000, 22_050, 48_000, 37_800, 44_100, 44_100,
    48_000, 33_075, 9_600, 6_615,
];

/// OPN SSG 2-player Atari/PC-98 joypad I/O adapter (`$0E`/`$0F`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc98JoypadIo {
    /// Active-high button bitmasks (`button_bits::*`) for P1 and P2.
    pub pads: [u32; 2],
    /// Last value written to SSG Port B (`$0F`); bit 6 selects P2 (`1`) vs P1 (`0`).
    pub port_b: u8,
}

impl Pc98JoypadIo {
    #[inline]
    fn encode_pad(bits: u32) -> u8 {
        // Active-low PC-98/Atari 6-button layout:
        // bit 0 = Up, bit 1 = Down, bit 2 = Left, bit 3 = Right, bit 4 = Trigger A, bit 5 = Trigger B
        let mut out = 0xFFu8;
        if (bits & button_bits::UP) != 0 {
            out &= !0x01;
        }
        if (bits & button_bits::DOWN) != 0 {
            out &= !0x02;
        }
        if (bits & button_bits::LEFT) != 0 {
            out &= !0x04;
        }
        if (bits & button_bits::RIGHT) != 0 {
            out &= !0x08;
        }
        if (bits & button_bits::A) != 0 {
            out &= !0x10;
        }
        if (bits & button_bits::B) != 0 {
            out &= !0x20;
        }
        out
    }
}

impl PsgIoPorts for Pc98JoypadIo {
    #[inline]
    fn read_port_a(&mut self) -> u8 {
        let sel = usize::from((self.port_b & 0x40) != 0);
        Self::encode_pad(self.pads[sel])
    }

    #[inline]
    fn read_port_b(&mut self) -> u8 {
        self.port_b
    }

    #[inline]
    fn write_port_b(&mut self, val: u8) {
        self.port_b = val;
    }
}

/// PC-9801-86 32 KiB 16-bit Stereo PCM FIFO (`$A466..=$A46C`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pcm86Fifo {
    pub sound_id_reg: u8,
    pub vol_reg: u8,
    pub ctrl_reg: u8,
    pub fmt_reg: u8,
    pub irq_threshold: u16,
    pub irq_flag: bool,
    pub fifo: Vec<u8>,
    pub read_pos: usize,
    pub write_pos: usize,
    pub count: usize,
    pub phase_accum: u64,
    pub last_l: f32,
    pub last_r: f32,
}

impl Default for Pcm86Fifo {
    fn default() -> Self {
        Self::new()
    }
}

impl Pcm86Fifo {
    pub fn new() -> Self {
        Self {
            sound_id_reg: 0x01, // OPNA enabled
            vol_reg: 0x00,
            ctrl_reg: 0x00,
            fmt_reg: 0x30, // 16-bit stereo default
            irq_threshold: 128,
            irq_flag: false,
            fifo: vec![0u8; PCM86_FIFO_BYTES],
            read_pos: 0,
            write_pos: 0,
            count: 0,
            phase_accum: 0,
            last_l: 0.0,
            last_r: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.sound_id_reg = 0x01;
        self.vol_reg = 0x00;
        self.ctrl_reg = 0x00;
        self.fmt_reg = 0x30;
        self.irq_threshold = 128;
        self.irq_flag = false;
        self.fifo.fill(0);
        self.read_pos = 0;
        self.write_pos = 0;
        self.count = 0;
        self.phase_accum = 0;
        self.last_l = 0.0;
        self.last_r = 0.0;
    }

    #[inline]
    pub fn push_byte(&mut self, val: u8) {
        if self.count < PCM86_FIFO_BYTES {
            self.fifo[self.write_pos] = val;
            self.write_pos = (self.write_pos + 1) & (PCM86_FIFO_BYTES - 1);
            self.count += 1;
        }
    }

    #[inline]
    fn pop_byte(&mut self) -> u8 {
        if self.count == 0 {
            return 0;
        }
        let b = self.fifo[self.read_pos];
        self.read_pos = (self.read_pos + 1) & (PCM86_FIFO_BYTES - 1);
        self.count -= 1;
        b
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.irq_flag && (self.ctrl_reg & 0x20) != 0
    }

    pub fn read_port(&self, port: u16) -> u8 {
        match port {
            0xA460 => 0x40 | (self.sound_id_reg & 0x03),
            0xA466 => {
                let mut st = self.vol_reg & 0x3F;
                if self.count >= PCM86_FIFO_BYTES {
                    st |= 0x80; // FIFO full
                }
                if self.count == 0 {
                    st |= 0x40; // FIFO empty
                }
                st
            }
            0xA468 => {
                let mut st = self.ctrl_reg & !0x10;
                if self.irq_flag {
                    st |= 0x10;
                }
                st
            }
            0xA46A => self.fmt_reg,
            _ => 0xFF,
        }
    }

    pub fn write_port(&mut self, port: u16, val: u8) {
        match port {
            0xA460 => {
                self.sound_id_reg = val & 0x03;
            }
            0xA466 => {
                self.vol_reg = val;
            }
            0xA468 => {
                if (val & 0x08) != 0 {
                    self.read_pos = 0;
                    self.write_pos = 0;
                    self.count = 0;
                    self.last_l = 0.0;
                    self.last_r = 0.0;
                }
                if (val & 0x10) == 0 {
                    self.irq_flag = false;
                }
                self.ctrl_reg = val;
            }
            0xA46A => {
                if (self.ctrl_reg & 0x20) != 0 {
                    self.irq_threshold = (u16::from(val) + 1) * 128;
                } else {
                    self.fmt_reg = val;
                }
            }
            0xA46C => {
                self.push_byte(val);
            }
            _ => {}
        }
    }

    /// Steps one native OPN sample tick (`native_rate_hz`) and returns stereo `[-0.5, 0.5]`.
    #[inline]
    pub fn step_sample(&mut self, native_rate_hz: u64) -> (f32, f32) {
        if (self.ctrl_reg & 0x80) == 0 {
            return (0.0, 0.0);
        }
        let pcm_rate = u64::from(PCM86_RATES_HZ[usize::from(self.ctrl_reg & 7)]);
        self.phase_accum += pcm_rate;
        if self.phase_accum >= native_rate_hz {
            self.phase_accum -= native_rate_hz;
            let is_8bit = (self.fmt_reg & 0x40) != 0;
            let stereo = (self.fmt_reg & 0x30) == 0x30;
            let needed = match (is_8bit, stereo) {
                (true, false) => 1,
                (true, true) | (false, false) => 2,
                (false, true) => 4,
            };
            if self.count >= needed {
                match (is_8bit, stereo) {
                    (true, false) => {
                        let s = (self.pop_byte() as i8) as f32 / 128.0;
                        self.last_l = s;
                        self.last_r = s;
                    }
                    (true, true) => {
                        self.last_l = (self.pop_byte() as i8) as f32 / 128.0;
                        self.last_r = (self.pop_byte() as i8) as f32 / 128.0;
                    }
                    (false, false) => {
                        let hi = self.pop_byte();
                        let lo = self.pop_byte();
                        let s = i16::from_be_bytes([hi, lo]) as f32 / 32768.0;
                        self.last_l = s;
                        self.last_r = s;
                    }
                    (false, true) => {
                        let l_hi = self.pop_byte();
                        let l_lo = self.pop_byte();
                        let r_hi = self.pop_byte();
                        let r_lo = self.pop_byte();
                        self.last_l = i16::from_be_bytes([l_hi, l_lo]) as f32 / 32768.0;
                        self.last_r = i16::from_be_bytes([r_hi, r_lo]) as f32 / 32768.0;
                    }
                }
                if self.count <= usize::from(self.irq_threshold) && (self.ctrl_reg & 0x20) != 0 {
                    self.irq_flag = true;
                }
            } else {
                self.last_l = 0.0;
                self.last_r = 0.0;
                if (self.ctrl_reg & 0x20) != 0 {
                    self.irq_flag = true;
                }
            }
        }
        (self.last_l * 0.45, self.last_r * 0.45)
    }
}

/// PC-9821 CS4231 Windows Sound System 16-bit Stereo PCM Codec (`$F40..=$F47`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cs4231Codec {
    pub index_reg: u8,
    pub regs: [u8; 32],
    pub status_reg: u8,
    pub fifo: Vec<u8>,
    pub read_pos: usize,
    pub write_pos: usize,
    pub count: usize,
    pub sample_countdown: u16,
    pub phase_accum: u64,
    pub last_l: f32,
    pub last_r: f32,
}

impl Default for Cs4231Codec {
    fn default() -> Self {
        Self::new()
    }
}

impl Cs4231Codec {
    pub fn new() -> Self {
        let mut regs = [0u8; 32];
        regs[12] = 0x8A; // MODE2 / CS4231 ID
        regs[25] = 0xA0; // CS4231A version ID
        Self {
            index_reg: 0,
            regs,
            status_reg: 0x00,
            fifo: vec![0u8; CS4231_FIFO_BYTES],
            read_pos: 0,
            write_pos: 0,
            count: 0,
            sample_countdown: 0,
            phase_accum: 0,
            last_l: 0.0,
            last_r: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.index_reg = 0;
        self.regs.fill(0);
        self.regs[12] = 0x8A;
        self.regs[25] = 0xA0;
        self.status_reg = 0;
        self.fifo.fill(0);
        self.read_pos = 0;
        self.write_pos = 0;
        self.count = 0;
        self.sample_countdown = 0;
        self.phase_accum = 0;
        self.last_l = 0.0;
        self.last_r = 0.0;
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        (self.status_reg & 0x01) != 0 && (self.regs[10] & 0x02) != 0
    }

    pub fn read_port(&self, port: u16) -> u8 {
        match port {
            0xF40 => 0x80, // PC-9821 WSS sound board ID
            0xF44 => self.index_reg,
            0xF45 => self.regs[usize::from(self.index_reg & 0x1F)],
            0xF46 => {
                let mut st = self.status_reg & 0x01;
                if self.count < CS4231_FIFO_BYTES {
                    st |= 0x02; // PRDY (PIO playback ready)
                }
                st
            }
            0xF47 => 0x00,
            _ => 0xFF,
        }
    }

    pub fn write_port(&mut self, port: u16, val: u8) {
        match port {
            0xF44 => self.index_reg = val,
            0xF45 => {
                let idx = usize::from(self.index_reg & 0x1F);
                self.regs[idx] = val;
                if idx == 14 || idx == 15 {
                    self.sample_countdown = u16::from_le_bytes([self.regs[15], self.regs[14]]);
                }
            }
            0xF46 => {
                // Any write to status clears pending interrupt
                self.status_reg &= !0x01;
            }
            0xF47 if self.count < CS4231_FIFO_BYTES => {
                self.fifo[self.write_pos] = val;
                self.write_pos = (self.write_pos + 1) & (CS4231_FIFO_BYTES - 1);
                self.count += 1;
            }
            _ => {}
        }
    }

    #[inline]
    fn pop_byte(&mut self) -> u8 {
        if self.count == 0 {
            return 0;
        }
        let b = self.fifo[self.read_pos];
        self.read_pos = (self.read_pos + 1) & (CS4231_FIFO_BYTES - 1);
        self.count -= 1;
        b
    }

    #[inline]
    pub fn step_sample(&mut self, native_rate_hz: u64) -> (f32, f32) {
        // I9 bit 0 = PEN (Playback Enable)
        if (self.regs[9] & 0x01) == 0 {
            return (0.0, 0.0);
        }
        let rate = u64::from(CS4231_RATES_HZ[usize::from(self.regs[8] & 0x0F)]);
        self.phase_accum += rate;
        if self.phase_accum >= native_rate_hz {
            self.phase_accum -= native_rate_hz;
            let fmt = (self.regs[8] >> 5) & 0x07;
            let stereo = (self.regs[8] & 0x10) != 0;
            let is_16bit = fmt == 2 || fmt == 6;
            let needed = match (is_16bit, stereo) {
                (false, false) => 1,
                (false, true) | (true, false) => 2,
                (true, true) => 4,
            };
            if self.count >= needed {
                match (is_16bit, stereo) {
                    (false, false) => {
                        let s = (f32::from(self.pop_byte()) - 128.0) / 128.0;
                        self.last_l = s;
                        self.last_r = s;
                    }
                    (false, true) => {
                        self.last_l = (f32::from(self.pop_byte()) - 128.0) / 128.0;
                        self.last_r = (f32::from(self.pop_byte()) - 128.0) / 128.0;
                    }
                    (true, false) => {
                        let lo = self.pop_byte();
                        let hi = self.pop_byte();
                        let s = i16::from_le_bytes([lo, hi]) as f32 / 32768.0;
                        self.last_l = s;
                        self.last_r = s;
                    }
                    (true, true) => {
                        let l_lo = self.pop_byte();
                        let l_hi = self.pop_byte();
                        let r_lo = self.pop_byte();
                        let r_hi = self.pop_byte();
                        self.last_l = i16::from_le_bytes([l_lo, l_hi]) as f32 / 32768.0;
                        self.last_r = i16::from_le_bytes([r_lo, r_hi]) as f32 / 32768.0;
                    }
                }
            } else {
                self.last_l = 0.0;
                self.last_r = 0.0;
            }
            if self.sample_countdown == 0 {
                if (self.regs[10] & 0x02) != 0 {
                    self.status_reg |= 0x01;
                }
                self.sample_countdown = u16::from_le_bytes([self.regs[15], self.regs[14]]);
            } else {
                self.sample_countdown -= 1;
            }
        }
        (self.last_l * 0.45, self.last_r * 0.45)
    }
}

/// Serializable deterministic SaveState snapshot of [`Pc98Audio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pc98AudioState {
    pub board: ResolvedSoundBoard,
    pub opn: OpnSnapshot,
    pub pcm86: Pcm86Fifo,
    pub cs4231: Cs4231Codec,
    pub joypad_io: Pc98JoypadIo,
    pub resampler: DrcResamplerSnapshot,
    pub beep_on: bool,
    pub beep_freq_hz: u32,
    pub beep_phase: u64,
    pub beep_high: bool,
    pub hp_prev_in_l: f32,
    pub hp_prev_in_r: f32,
    pub hp_prev_out_l: f32,
    pub hp_prev_out_r: f32,
    pub opn_cycle_rem: u64,
    pub sample_buf: Vec<f32>,
}

/// Zero-allocation finite clamping audio sink wrapper counting output stereo frames.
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
    fn buffer_fill_ratio(&self) -> f32 {
        self.inner.buffer_fill_ratio()
    }

    #[inline]
    fn push_stereo_f32(&mut self, samples: &[f32]) {
        self.frames_written = self
            .frames_written
            .saturating_add((samples.len() / 2) as u32);
        let mut clamped = [0.0f32; 256];
        for chunk in samples.chunks(clamped.len()) {
            let n = chunk.len();
            for (dst, &s) in clamped[..n].iter_mut().zip(chunk.iter()) {
                *dst = if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
            }
            self.inner.push_stereo_f32(&clamped[..n]);
        }
    }
}

/// Unified NEC PC-9801 / PC-9821 audio engine.
pub struct Pc98Audio {
    pub board: ResolvedSoundBoard,
    pub opn: OpnChip,
    pub pcm86: Pcm86Fifo,
    pub cs4231: Cs4231Codec,
    pub joypad_io: Pc98JoypadIo,
    pub beep_on: bool,
    pub beep_freq_hz: u32,
    beep_phase: u64,
    beep_high: bool,
    hp_prev_in_l: f32,
    hp_prev_in_r: f32,
    hp_prev_out_l: f32,
    hp_prev_out_r: f32,
    opn_cycle_rem: u64,
    resampler: DrcResampler,
    sample_buf: Vec<f32>,
}

impl Pc98Audio {
    fn make_opn(board: ResolvedSoundBoard) -> OpnChip {
        match board {
            ResolvedSoundBoard::Board26k => OpnChip::new(OpnVariant::Ym2203, OPN_26K_CLOCK_HZ),
            ResolvedSoundBoard::Board86 | ResolvedSoundBoard::Board86Cs4231 => {
                OpnChip::new(OpnVariant::Ym2608, OPN_86_CLOCK_HZ)
            }
        }
    }

    pub fn new(board: ResolvedSoundBoard) -> Self {
        let opn = Self::make_opn(board);
        let native_rate = opn.sample_rate_hz();
        Self {
            board,
            opn,
            pcm86: Pcm86Fifo::new(),
            cs4231: Cs4231Codec::new(),
            joypad_io: Pc98JoypadIo::default(),
            beep_on: false,
            beep_freq_hz: 2_000,
            beep_phase: 0,
            beep_high: false,
            hp_prev_in_l: 0.0,
            hp_prev_in_r: 0.0,
            hp_prev_out_l: 0.0,
            hp_prev_out_r: 0.0,
            opn_cycle_rem: 0,
            resampler: DrcResampler::new(DrcConfig::new(
                native_rate,
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            sample_buf: Vec::with_capacity(SAMPLE_BUF_CAPACITY),
        }
    }

    pub fn reconfigure(&mut self, board: ResolvedSoundBoard) {
        self.board = board;
        self.opn = Self::make_opn(board);
        self.pcm86.reset();
        self.cs4231.reset();
        self.beep_on = false;
        self.beep_phase = 0;
        self.beep_high = false;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.opn_cycle_rem = 0;
        self.resampler.reset();
        self.resampler.set_rates(
            self.opn.sample_rate_hz(),
            f64::from(CANONICAL_SAMPLE_RATE_HZ),
        );
        self.sample_buf.clear();
    }

    pub fn reset(&mut self) {
        self.opn.reset();
        self.pcm86.reset();
        self.cs4231.reset();
        self.joypad_io = Pc98JoypadIo::default();
        self.beep_on = false;
        self.beep_freq_hz = 2_000;
        self.beep_phase = 0;
        self.beep_high = false;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.opn_cycle_rem = 0;
        self.resampler.reset();
        self.sample_buf.clear();
    }

    #[inline]
    pub const fn has_86(&self) -> bool {
        matches!(
            self.board,
            ResolvedSoundBoard::Board86 | ResolvedSoundBoard::Board86Cs4231
        )
    }

    #[inline]
    pub const fn has_cs4231(&self) -> bool {
        matches!(self.board, ResolvedSoundBoard::Board86Cs4231)
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.opn.irq_pending()
            || (self.has_86() && self.pcm86.irq_pending())
            || (self.has_cs4231() && self.cs4231.irq_pending())
    }

    // ---- I/O Port Dispatch (`$188/$18A/$18C/$18E`, `$A460..$A46C`, `$F40..$F47`) ----

    pub fn read_port(&mut self, port: u16) -> u8 {
        match port {
            0x188 => self.opn.read_status(),
            0x18A => self.opn.read_data_port0(&mut self.joypad_io),
            0x18C => {
                if self.has_86() && (self.pcm86.sound_id_reg & 0x01) != 0 {
                    self.opn.read_status_ext()
                } else {
                    0xFF
                }
            }
            0x18E => {
                if self.has_86() && (self.pcm86.sound_id_reg & 0x01) != 0 {
                    self.opn.read_data_port1()
                } else {
                    0xFF
                }
            }
            0xA460 | 0xA466 | 0xA468 | 0xA46A => {
                if self.has_86() {
                    self.pcm86.read_port(port)
                } else {
                    0xFF
                }
            }
            0xF40 | 0xF44..=0xF47 if self.has_cs4231() => self.cs4231.read_port(port),
            _ => 0xFF,
        }
    }

    pub fn write_port(&mut self, port: u16, val: u8) {
        match port {
            0x188 => self.opn.write_addr_port0(val),
            0x18A => self.opn.write_data_port0(val, &mut self.joypad_io),
            0x18C => {
                if self.has_86() && (self.pcm86.sound_id_reg & 0x01) != 0 {
                    self.opn.write_addr_port1(val);
                }
            }
            0x18E => {
                if self.has_86() && (self.pcm86.sound_id_reg & 0x01) != 0 {
                    self.opn.write_data_port1(val, &mut self.joypad_io);
                }
            }
            0xA460 | 0xA466 | 0xA468 | 0xA46A | 0xA46C => {
                if self.has_86() {
                    self.pcm86.write_port(port, val);
                }
            }
            0xF44..=0xF47 if self.has_cs4231() => self.cs4231.write_port(port, val),
            _ => {}
        }
    }

    /// Advances OPN/OPNA, PC-9801-86 PCM FIFO, CS4231 WSS, and PIT beeper by `cpu_cycles`
    /// given the active CPU clock rate `cpu_clock_hz`.
    pub fn advance_cpu_cycles(&mut self, cpu_cycles: u32, cpu_clock_hz: u32) {
        if cpu_cycles == 0 || cpu_clock_hz == 0 {
            return;
        }
        let opn_hz = match self.board {
            ResolvedSoundBoard::Board26k => u64::from(OPN_26K_CLOCK_HZ),
            ResolvedSoundBoard::Board86 | ResolvedSoundBoard::Board86Cs4231 => {
                u64::from(OPN_86_CLOCK_HZ)
            }
        };
        let total = self.opn_cycle_rem + u64::from(cpu_cycles) * opn_hz;
        let opn_cycles = (total / u64::from(cpu_clock_hz)) as u32;
        self.opn_cycle_rem = total % u64::from(cpu_clock_hz);
        if opn_cycles == 0 {
            return;
        }

        let native_rate_hz = (self.opn.sample_rate_hz().round() as u64).max(1);
        let has_86 = self.has_86();
        let has_cs = self.has_cs4231();
        let beep_on = self.beep_on;
        let beep_freq = u64::from(self.beep_freq_hz.clamp(20, 20_000));
        let mut beep_phase = self.beep_phase;
        let mut beep_high = self.beep_high;
        let mut hp_in_l = self.hp_prev_in_l;
        let mut hp_in_r = self.hp_prev_in_r;
        let mut hp_out_l = self.hp_prev_out_l;
        let mut hp_out_r = self.hp_prev_out_r;

        let pcm86 = &mut self.pcm86;
        let cs4231 = &mut self.cs4231;
        let joypad = &mut self.joypad_io;
        let buf = &mut self.sample_buf;

        self.opn.step_cycles(opn_cycles, joypad, |opn_l, opn_r| {
            let (p86_l, p86_r) = if has_86 {
                pcm86.step_sample(native_rate_hz)
            } else {
                (0.0, 0.0)
            };
            let (cs_l, cs_r) = if has_cs {
                cs4231.step_sample(native_rate_hz)
            } else {
                (0.0, 0.0)
            };

            let beep_s = if beep_on {
                beep_phase += beep_freq * 2;
                if beep_phase >= native_rate_hz {
                    beep_phase %= native_rate_hz;
                    beep_high = !beep_high;
                }
                if beep_high {
                    0.18
                } else {
                    -0.18
                }
            } else {
                beep_phase = 0;
                beep_high = false;
                0.0
            };

            let raw_l = opn_l + p86_l + cs_l + beep_s;
            let raw_r = opn_r + p86_r + cs_r + beep_s;

            let out_l = raw_l - hp_in_l + DC_BLOCK_ALPHA * hp_out_l;
            hp_in_l = raw_l;
            hp_out_l = out_l;

            let out_r = raw_r - hp_in_r + DC_BLOCK_ALPHA * hp_out_r;
            hp_in_r = raw_r;
            hp_out_r = out_r;

            if buf.len() + 2 <= buf.capacity() {
                buf.push(out_l.clamp(-1.0, 1.0));
                buf.push(out_r.clamp(-1.0, 1.0));
            }
        });

        self.beep_phase = beep_phase;
        self.beep_high = beep_high;
        self.hp_prev_in_l = hp_in_l;
        self.hp_prev_in_r = hp_in_r;
        self.hp_prev_out_l = hp_out_l;
        self.hp_prev_out_r = hp_out_r;
    }

    /// Resamples buffered audio via 16-tap+ SIMD windowed-Sinc 48 kHz `DrcResampler`.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler
            .set_rates(self.opn.sample_rate_hz(), out_rate);
        self.resampler.update_drc(drc_fill_ratio);

        let mut counting = CountingAudioSink {
            inner: sink,
            frames_written: 0,
        };
        if !self.sample_buf.is_empty() {
            for pair in self.sample_buf.chunks_exact(2) {
                self.resampler.push_stereo(pair[0], pair[1], &mut counting);
            }
            self.resampler.flush(&mut counting);
            self.sample_buf.clear();
        }
        counting.frames_written
    }

    pub fn save_state(&self) -> Pc98AudioState {
        Pc98AudioState {
            board: self.board,
            opn: self.opn.save_snapshot(),
            pcm86: self.pcm86.clone(),
            cs4231: self.cs4231.clone(),
            joypad_io: self.joypad_io,
            resampler: self.resampler.snapshot(),
            beep_on: self.beep_on,
            beep_freq_hz: self.beep_freq_hz,
            beep_phase: self.beep_phase,
            beep_high: self.beep_high,
            hp_prev_in_l: self.hp_prev_in_l,
            hp_prev_in_r: self.hp_prev_in_r,
            hp_prev_out_l: self.hp_prev_out_l,
            hp_prev_out_r: self.hp_prev_out_r,
            opn_cycle_rem: self.opn_cycle_rem,
            sample_buf: self.sample_buf.clone(),
        }
    }

    pub fn load_state(&mut self, state: &Pc98AudioState) {
        if self.board != state.board {
            self.board = state.board;
            self.opn = Self::make_opn(state.board);
        }
        self.opn.load_snapshot(&state.opn);
        self.pcm86 = state.pcm86.clone();
        self.cs4231 = state.cs4231.clone();
        self.joypad_io = state.joypad_io;
        self.resampler.restore(&state.resampler);
        self.beep_on = state.beep_on;
        self.beep_freq_hz = state.beep_freq_hz;
        self.beep_phase = state.beep_phase;
        self.beep_high = state.beep_high;
        self.hp_prev_in_l = state.hp_prev_in_l;
        self.hp_prev_in_r = state.hp_prev_in_r;
        self.hp_prev_out_l = state.hp_prev_out_l;
        self.hp_prev_out_r = state.hp_prev_out_r;
        self.opn_cycle_rem = state.opn_cycle_rem;
        self.sample_buf.clear();
        let n = state.sample_buf.len().min(self.sample_buf.capacity());
        self.sample_buf.extend_from_slice(&state.sample_buf[..n]);
    }
}
