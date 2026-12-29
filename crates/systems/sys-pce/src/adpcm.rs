// SPDX-License-Identifier: MIT
//! Clean-room OKI MSM5205 ADPCM Decoder & 64 KiB ADPCM RAM Controller (`$1808..=$180E`):
//! - 64 KiB dedicated ADPCM sample RAM with auto-increment read/write ports
//! - Programmable playback frequency divider (`32_000 / (16 - freq)` Hz)
//! - Half-length (`< 32 KiB`) and end-of-sample (`== 0`) IRQ2 flags
//! - Authentic 49-step 4-bit OKI MSM5205 ADPCM decoding with 12-bit clamped predictor

use serde::{Deserialize, Serialize};

/// OKI MSM5205 ADPCM RAM size (`64 KiB`).
pub const ADPCM_RAM_BYTES: usize = 64 * 1024;

/// Standard documented 49-entry OKI MSM5205 step-size table.
const MSM5205_STEP_TABLE: [i32; 49] = [
    16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130,
    143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552,
];

/// Standard OKI MSM5205 step-index adjustment table indexed by 3-bit magnitude (`nibble & 7`).
const MSM5205_INDEX_ADJUST: [i32; 8] = [-1, -1, -1, -1, 2, 4, 6, 8];

/// Serializable OKI MSM5205 ADPCM unit snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdpcmSaveState {
    pub ram: Vec<u8>,
    pub addr_latch: u16,
    pub read_addr: u16,
    pub write_addr: u16,
    pub length: u32,
    pub control: u8,
    pub dma_control: u8,
    pub freq_div: u8,
    pub read_buffer: u8,
    pub playing: bool,
    pub nibble_hi: bool,
    pub current_byte: u8,
    pub predictor: i32,
    pub step_index: i32,
    pub sample_phase: f64,
    pub half_irq: bool,
    pub end_irq: bool,
    pub last_output: f32,
}

/// Clean-room OKI MSM5205 ADPCM controller and 64 KiB sample RAM.
#[derive(Clone, Debug)]
pub struct Adpcm {
    /// 64 KiB dedicated ADPCM sample RAM.
    pub ram: Vec<u8>,
    /// 16-bit address/length latch (`$1808` lo, `$1809` hi).
    pub addr_latch: u16,
    /// Current 16-bit read pointer inside ADPCM RAM.
    pub read_addr: u16,
    /// Current 16-bit write pointer inside ADPCM RAM.
    pub write_addr: u16,
    /// Remaining playback byte counter (`0..=65536`).
    pub length: u32,
    /// ADPCM control register (`$180D`).
    pub control: u8,
    /// ADPCM DMA control register (`$180B`).
    pub dma_control: u8,
    /// Playback frequency register (`$180E`, `0..=15`; rate = `32000 / (16 - freq)` Hz).
    pub freq_div: u8,
    /// Prefetched read latch returned on `$180A` reads.
    pub read_buffer: u8,
    /// Whether ADPCM playback is currently active.
    pub playing: bool,
    /// Next nibble selector (`true` = high nibble `bits 7..4`, `false` = low nibble `bits 3..0`).
    pub nibble_hi: bool,
    /// Cached byte currently being decoded into 2 nibbles.
    pub current_byte: u8,
    /// 12-bit signed predictor (`-2048..=2047`).
    pub predictor: i32,
    /// Current MSM5205 step-table index (`0..=48`).
    pub step_index: i32,
    /// Fractional sample clock phase accumulator.
    pub sample_phase: f64,
    /// ADPCM Half-length interrupt status (`length < 0x8000`).
    pub half_irq: bool,
    /// ADPCM End-of-playback interrupt status (`length == 0`).
    pub end_irq: bool,
    /// Latest decoded mono output sample in `[-1.0, 1.0]`.
    pub last_output: f32,
}

impl Default for Adpcm {
    fn default() -> Self {
        Self::new()
    }
}

impl Adpcm {
    pub fn new() -> Self {
        Self {
            ram: vec![0u8; ADPCM_RAM_BYTES],
            addr_latch: 0,
            read_addr: 0,
            write_addr: 0,
            length: 0,
            control: 0,
            dma_control: 0,
            freq_div: 0,
            read_buffer: 0,
            playing: false,
            nibble_hi: true,
            current_byte: 0,
            predictor: 0,
            step_index: 0,
            sample_phase: 0.0,
            half_irq: false,
            end_irq: false,
            last_output: 0.0,
        }
    }

    pub fn reset(&mut self, clear_ram: bool) {
        if clear_ram {
            self.ram.fill(0);
        }
        self.addr_latch = 0;
        self.read_addr = 0;
        self.write_addr = 0;
        self.length = 0;
        self.control = 0;
        self.dma_control = 0;
        self.freq_div = 0;
        self.read_buffer = 0;
        self.playing = false;
        self.nibble_hi = true;
        self.current_byte = 0;
        self.predictor = 0;
        self.step_index = 0;
        self.sample_phase = 0.0;
        self.half_irq = false;
        self.end_irq = false;
        self.last_output = 0.0;
    }

    /// Resets only the MSM5205 decoder state (invoked by `$180D` bit 7).
    pub fn soft_reset_decoder(&mut self) {
        self.playing = false;
        self.nibble_hi = true;
        self.predictor = 0;
        self.step_index = 0;
        self.sample_phase = 0.0;
        self.half_irq = false;
        self.end_irq = false;
        self.length = 0;
        self.last_output = 0.0;
    }

    /// Active OKI MSM5205 sample rate in Hz (`32_000 / (16 - freq_div)` -> `2000..=32000` Hz).
    #[inline]
    pub fn sample_rate_hz(&self) -> f64 {
        let denom = (16 - i32::from(self.freq_div & 0x0F)).max(1);
        32_000.0 / f64::from(denom)
    }

    /// Updates half (`< 0x8000`) and end (`== 0`) interrupt flags from `self.length`.
    #[inline]
    fn update_length_flags(&mut self) {
        self.half_irq = self.length < 0x8000;
        self.end_irq = self.length == 0;
    }

    /// Writes one byte into ADPCM RAM at `write_addr`, auto-incrementing when enabled.
    #[inline]
    pub fn write_data_port(&mut self, val: u8) {
        self.ram[self.write_addr as usize] = val;
        if (self.control & 0x02) != 0 {
            self.write_addr = self.write_addr.wrapping_add(1);
        }
        if self.length < ADPCM_RAM_BYTES as u32 {
            self.length = self.length.saturating_add(1);
        }
        self.update_length_flags();
    }

    /// Reads one byte from ADPCM RAM via `$180A`, auto-incrementing when enabled.
    #[inline]
    pub fn read_data_port(&mut self) -> u8 {
        let val = self.ram[self.read_addr as usize];
        self.read_buffer = val;
        if (self.control & 0x08) != 0 {
            self.read_addr = self.read_addr.wrapping_add(1);
        }
        if self.length > 0 {
            self.length -= 1;
            self.update_length_flags();
        }
        val
    }

    /// Writes to `$1808..=$180E` ADPCM registers (`reg` = `offset & 0xFF`).
    #[inline]
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        match reg {
            0x08 => self.addr_latch = (self.addr_latch & 0xFF00) | u16::from(val),
            0x09 => self.addr_latch = (self.addr_latch & 0x00FF) | (u16::from(val) << 8),
            0x0A => self.write_data_port(val),
            0x0B => self.dma_control = val & 0x03,
            0x0D => {
                let prev = self.control;
                self.control = val;
                if (val & 0x80) != 0 {
                    self.soft_reset_decoder();
                    return;
                }
                if (val & 0x01) != 0 {
                    self.write_addr = self.addr_latch;
                }
                if (val & 0x04) != 0 {
                    self.read_addr = self.addr_latch;
                    self.nibble_hi = true;
                }
                if (val & 0x10) != 0 {
                    self.length = u32::from(self.addr_latch);
                    self.update_length_flags();
                }
                if (val & 0x20) != 0 {
                    if (prev & 0x20) == 0 {
                        self.predictor = 0;
                        self.step_index = 0;
                        self.nibble_hi = true;
                        self.sample_phase = 0.0;
                    }
                    self.playing = true;
                } else {
                    self.playing = false;
                }
            }
            0x0E => self.freq_div = val & 0x0F,
            _ => {}
        }
    }

    /// Reads from `$1808..=$180E` ADPCM registers (`reg` = `offset & 0xFF`).
    #[inline]
    pub fn read_reg(&mut self, reg: u8) -> u8 {
        match reg {
            0x0A => self.read_data_port(),
            0x0B => self.dma_control,
            0x0C => {
                let mut st = 0u8;
                if self.end_irq {
                    st |= 0x01;
                }
                if self.playing {
                    st |= 0x08;
                }
                st
            }
            0x0D => self.control,
            0x0E => self.freq_div,
            _ => 0x00,
        }
    }

    /// Side-effect-free peek for debugger inspection.
    #[inline]
    pub const fn peek_reg(&self, reg: u8) -> u8 {
        match reg {
            0x0A => self.read_buffer,
            0x0B => self.dma_control,
            0x0C => {
                let mut st = 0u8;
                if self.end_irq {
                    st |= 0x01;
                }
                if self.playing {
                    st |= 0x08;
                }
                st
            }
            0x0D => self.control,
            0x0E => self.freq_div,
            _ => 0x00,
        }
    }

    /// Decodes a single 4-bit OKI MSM5205 ADPCM nibble into `[-1.0, 1.0]`.
    #[inline]
    pub fn decode_nibble(&mut self, nibble: u8) -> f32 {
        let step = MSM5205_STEP_TABLE[self.step_index.clamp(0, 48) as usize];
        let mut diff = step >> 3;
        if (nibble & 0x01) != 0 {
            diff += step >> 2;
        }
        if (nibble & 0x02) != 0 {
            diff += step >> 1;
        }
        if (nibble & 0x04) != 0 {
            diff += step;
        }
        if (nibble & 0x08) != 0 {
            self.predictor = (self.predictor - diff).clamp(-2048, 2047);
        } else {
            self.predictor = (self.predictor + diff).clamp(-2048, 2047);
        }
        self.step_index =
            (self.step_index + MSM5205_INDEX_ADJUST[(nibble & 0x07) as usize]).clamp(0, 48);
        self.last_output = (self.predictor as f32) * (1.0 / 2048.0);
        self.last_output
    }

    /// Advances ADPCM playback by one audio mixer tick at `mixer_rate_hz` and returns mono `f32`.
    #[inline]
    pub fn step_sample(&mut self, mixer_rate_hz: f64) -> f32 {
        if !self.playing {
            // Smoothly decay output toward 0 when stopped to avoid DC pops.
            self.last_output *= 0.98;
            if self.last_output.abs() < 1e-6 {
                self.last_output = 0.0;
            }
            return self.last_output;
        }

        let rate = self.sample_rate_hz();
        self.sample_phase += rate / mixer_rate_hz;
        while self.sample_phase >= 1.0 {
            self.sample_phase -= 1.0;
            if self.nibble_hi {
                if self.length == 0 {
                    self.end_irq = true;
                    if (self.control & 0x40) != 0 {
                        // Auto-stop enabled (`$180D` bit 6).
                        self.playing = false;
                        self.control &= !0x20;
                        return self.last_output;
                    }
                }
                self.current_byte = self.ram[self.read_addr as usize];
                self.read_addr = self.read_addr.wrapping_add(1);
                if self.length > 0 {
                    self.length -= 1;
                    self.update_length_flags();
                }
                let hi = (self.current_byte >> 4) & 0x0F;
                self.decode_nibble(hi);
                self.nibble_hi = false;
            } else {
                let lo = self.current_byte & 0x0F;
                self.decode_nibble(lo);
                self.nibble_hi = true;
            }
        }
        self.last_output
    }

    pub fn save_state(&self) -> AdpcmSaveState {
        AdpcmSaveState {
            ram: self.ram.clone(),
            addr_latch: self.addr_latch,
            read_addr: self.read_addr,
            write_addr: self.write_addr,
            length: self.length,
            control: self.control,
            dma_control: self.dma_control,
            freq_div: self.freq_div,
            read_buffer: self.read_buffer,
            playing: self.playing,
            nibble_hi: self.nibble_hi,
            current_byte: self.current_byte,
            predictor: self.predictor,
            step_index: self.step_index,
            sample_phase: self.sample_phase,
            half_irq: self.half_irq,
            end_irq: self.end_irq,
            last_output: self.last_output,
        }
    }

    pub fn load_state(&mut self, st: &AdpcmSaveState) {
        if st.ram.len() == ADPCM_RAM_BYTES {
            self.ram.copy_from_slice(&st.ram);
        }
        self.addr_latch = st.addr_latch;
        self.read_addr = st.read_addr;
        self.write_addr = st.write_addr;
        self.length = st.length;
        self.control = st.control;
        self.dma_control = st.dma_control;
        self.freq_div = st.freq_div & 0x0F;
        self.read_buffer = st.read_buffer;
        self.playing = st.playing;
        self.nibble_hi = st.nibble_hi;
        self.current_byte = st.current_byte;
        self.predictor = st.predictor.clamp(-2048, 2047);
        self.step_index = st.step_index.clamp(0, 48);
        self.sample_phase = if st.sample_phase.is_finite() {
            st.sample_phase
        } else {
            0.0
        };
        self.half_irq = st.half_irq;
        self.end_irq = st.end_irq;
        self.last_output = st.last_output;
    }
}
