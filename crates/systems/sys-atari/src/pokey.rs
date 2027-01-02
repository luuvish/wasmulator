// SPDX-License-Identifier: MIT
//! Clean-room Atari POKEY 4-channel audio & PRNG chip for Atari 7800 cartridges
//! (mapped at `$4000..=$400F` or `$0450..=$045F` per `.a78` header / runtime override).
//!
//! Supports:
//! - 4 audio channels (`AUDF1..4`, `AUDC1..4`) with 8-bit and 16-bit joined dividers (`AUDCTL`)
//! - `64 kHz` (`÷28`), `15 kHz` (`÷114`), and `1.79 MHz` (Ch1/Ch3) clock bases
//! - 4-bit, 5-bit, 9-bit, and 17-bit LFSR polynomial noise generators + `RANDOM` (`$0A`) read
//! - Hardware high-pass filters (Ch1 clocked by Ch3, Ch2 clocked by Ch4)
//! - 4-bit volume-only PCM DAC mode (`AUDC` bit 4)
//! - Zero heap allocation and zero dynamic dispatch in hot paths.

use serde::{Deserialize, Serialize};

/// POKEY register offsets (`addr & 0x0F`).
pub mod reg {
    pub const AUDF1: u8 = 0x00;
    pub const AUDC1: u8 = 0x01;
    pub const AUDF2: u8 = 0x02;
    pub const AUDC2: u8 = 0x03;
    pub const AUDF3: u8 = 0x04;
    pub const AUDC3: u8 = 0x05;
    pub const AUDF4: u8 = 0x06;
    pub const AUDC4: u8 = 0x07;
    pub const AUDCTL: u8 = 0x08;
    pub const STIMER: u8 = 0x09;
    pub const RANDOM: u8 = 0x0A;
    pub const SKCTL: u8 = 0x0F;
}

/// Serializable SaveState snapshot of [`Pokey`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PokeyState {
    pub audf: [u8; 4],
    pub audc: [u8; 4],
    pub audctl: u8,
    pub skctl: u8,
    pub div_counter: [u32; 4],
    pub out_bit: [bool; 4],
    pub hp_latch: [bool; 2],
    pub base_div: u16,
    pub poly4: u8,
    pub poly5: u8,
    pub poly9: u16,
    pub poly17: u32,
}

/// Clean-room 4-channel Atari POKEY audio & PRNG chip.
#[derive(Clone, Debug)]
pub struct Pokey {
    pub audf: [u8; 4],
    pub audc: [u8; 4],
    pub audctl: u8,
    pub skctl: u8,
    div_counter: [u32; 4],
    out_bit: [bool; 4],
    hp_latch: [bool; 2],
    base_div: u16,
    poly4: u8,
    poly5: u8,
    poly9: u16,
    poly17: u32,
}

impl Default for Pokey {
    fn default() -> Self {
        Self::new()
    }
}

impl Pokey {
    pub fn new() -> Self {
        let mut p = Self {
            audf: [0; 4],
            audc: [0; 4],
            audctl: 0,
            skctl: 0x03,
            div_counter: [1; 4],
            out_bit: [false; 4],
            hp_latch: [false; 2],
            base_div: 28,
            poly4: 0x0F,
            poly5: 0x1F,
            poly9: 0x1FF,
            poly17: 0x1_FFFF,
        };
        p.reset();
        p
    }

    pub fn reset(&mut self) {
        self.audf = [0; 4];
        self.audc = [0; 4];
        self.audctl = 0;
        self.skctl = 0x03;
        self.div_counter = [1; 4];
        self.out_bit = [false; 4];
        self.hp_latch = [false; 2];
        self.base_div = 28;
        self.poly4 = 0x0F;
        self.poly5 = 0x1F;
        self.poly9 = 0x1FF;
        self.poly17 = 0x1_FFFF;
    }

    #[inline]
    fn base_clock_period(&self) -> u16 {
        if (self.audctl & 0x01) != 0 {
            114 // 15 kHz base clock
        } else {
            28 // 64 kHz base clock
        }
    }

    #[inline]
    fn in_init_state(&self) -> bool {
        (self.skctl & 0x03) == 0
    }

    #[inline]
    fn reload_pair(&mut self, lo_ch: usize) {
        let fast = if lo_ch == 0 {
            (self.audctl & 0x40) != 0
        } else {
            (self.audctl & 0x20) != 0
        };
        self.div_counter[lo_ch] = u32::from(self.audf[lo_ch]) + if fast { 7 } else { 1 };
        self.div_counter[lo_ch + 1] = u32::from(self.audf[lo_ch + 1]) + 1;
    }

    #[inline]
    fn reload_channel(&mut self, ch: usize) {
        let ch1_fast = (self.audctl & 0x40) != 0;
        let ch3_fast = (self.audctl & 0x20) != 0;

        match ch {
            0 => {
                self.div_counter[0] = u32::from(self.audf[0]) + if ch1_fast { 4 } else { 1 };
            }
            1 => {
                self.div_counter[1] = u32::from(self.audf[1]) + 1;
            }
            2 => {
                self.div_counter[2] = u32::from(self.audf[2]) + if ch3_fast { 4 } else { 1 };
            }
            _ => {
                self.div_counter[3] = u32::from(self.audf[3]) + 1;
            }
        }
    }

    pub fn write(&mut self, reg_offset: u8, val: u8) {
        match reg_offset & 0x0F {
            0x00 => self.audf[0] = val,
            0x01 => self.audc[0] = val,
            0x02 => self.audf[1] = val,
            0x03 => self.audc[1] = val,
            0x04 => self.audf[2] = val,
            0x05 => self.audc[2] = val,
            0x06 => self.audf[3] = val,
            0x07 => self.audc[3] = val,
            0x08 => {
                self.audctl = val;
                self.base_div = self.base_clock_period();
            }
            0x09 => {
                // STIMER: reload all 4 audio frequency counters in phase, set output flip-flops
                // high, and reset high-pass filter latches.
                let join12 = (self.audctl & 0x10) != 0;
                let join34 = (self.audctl & 0x08) != 0;
                if join12 {
                    self.reload_pair(0);
                } else {
                    self.reload_channel(0);
                    self.reload_channel(1);
                }
                if join34 {
                    self.reload_pair(2);
                } else {
                    self.reload_channel(2);
                    self.reload_channel(3);
                }
                self.out_bit = [true; 4];
                self.hp_latch = [false; 2];
            }
            0x0F => {
                self.skctl = val;
                if self.in_init_state() {
                    self.poly4 = 0x0F;
                    self.poly5 = 0x1F;
                    self.poly9 = 0x1FF;
                    self.poly17 = 0x1_FFFF;
                }
            }
            _ => {}
        }
    }

    pub fn read(&self, reg_offset: u8) -> u8 {
        match reg_offset & 0x0F {
            0x0A => {
                if self.in_init_state() {
                    0xFF
                } else if (self.audctl & 0x80) != 0 {
                    ((self.poly9 >> 1) & 0xFF) as u8
                } else {
                    ((self.poly17 >> 9) & 0xFF) as u8
                }
            }
            _ => 0xFF,
        }
    }

    /// Side-effect-free debug register inspector exposing write-shadowed POKEY registers + `RANDOM`.
    #[inline]
    pub fn peek_debug_reg(&self, reg_offset: u8) -> u8 {
        match reg_offset & 0x0F {
            0x00 => self.audf[0],
            0x01 => self.audc[0],
            0x02 => self.audf[1],
            0x03 => self.audc[1],
            0x04 => self.audf[2],
            0x05 => self.audc[2],
            0x06 => self.audf[3],
            0x07 => self.audc[3],
            0x08 => self.audctl,
            0x0A => self.read(0x0A),
            0x0F => self.skctl,
            _ => 0x00,
        }
    }

    #[inline]
    fn step_polys(&mut self) {
        // 4-bit maximal LFSR (period 15): x^4 + x^3 + 1
        let fb4 = ((self.poly4 >> 3) ^ (self.poly4 >> 2)) & 1;
        self.poly4 = ((self.poly4 << 1) | fb4) & 0x0F;
        if self.poly4 == 0 {
            self.poly4 = 0x0F;
        }

        // 5-bit maximal LFSR (period 31): x^5 + x^3 + 1
        let fb5 = ((self.poly5 >> 4) ^ (self.poly5 >> 2)) & 1;
        self.poly5 = ((self.poly5 << 1) | fb5) & 0x1F;
        if self.poly5 == 0 {
            self.poly5 = 0x1F;
        }

        // 9-bit maximal LFSR (period 511): x^9 + x^4 + 1
        let fb9 = ((self.poly9 >> 8) ^ (self.poly9 >> 3)) & 1;
        self.poly9 = ((self.poly9 << 1) | fb9) & 0x1FF;
        if self.poly9 == 0 {
            self.poly9 = 0x1FF;
        }

        // 17-bit maximal LFSR (period 131071): x^17 + x^12 + 1
        let fb17 = ((self.poly17 >> 16) ^ (self.poly17 >> 11)) & 1;
        self.poly17 = ((self.poly17 << 1) | fb17) & 0x1_FFFF;
        if self.poly17 == 0 {
            self.poly17 = 0x1_FFFF;
        }
    }

    #[inline]
    fn clock_channel_output(&mut self, ch: usize) {
        let ctrl = self.audc[ch];
        // Bit 4 = Volume-Only PCM mode (ignore poly divider output)
        if (ctrl & 0x10) != 0 {
            return;
        }
        let dist = (ctrl >> 5) & 0x07;
        // Bit 7 (dist & 4 == 0): gate by 5-bit polynomial counter!
        if (dist & 0x04) == 0 && (self.poly5 & 1) == 0 {
            return;
        }
        match dist & 0x03 {
            // dist 0 / 4: 17-bit (or 9-bit) poly noise
            0 => {
                self.out_bit[ch] = if (self.audctl & 0x80) != 0 {
                    (self.poly9 & 1) != 0
                } else {
                    (self.poly17 & 1) != 0
                };
            }
            // dist 1 / 5: pure square wave (toggle)
            1 | 3 => {
                self.out_bit[ch] = !self.out_bit[ch];
            }
            // dist 2 / 6: 4-bit polynomial noise
            2 => {
                self.out_bit[ch] = (self.poly4 & 1) != 0;
            }
            _ => {}
        }
    }

    /// Advances POKEY by `1` CPU cycle (`1.79 MHz` NTSC / `1.77 MHz` PAL).
    #[inline]
    pub fn step_cycle(&mut self) {
        // Real POKEY init state (SKCTL & 3 == 0) halts & resets ONLY the polynomial counters;
        // audio timers, pure tones, and volume-only PCM continue running normally.
        if !self.in_init_state() {
            self.step_polys();
        }

        self.base_div = self.base_div.saturating_sub(1);
        let base_tick = if self.base_div == 0 {
            self.base_div = self.base_clock_period();
            true
        } else {
            false
        };

        let ch1_fast = (self.audctl & 0x40) != 0;
        let ch3_fast = (self.audctl & 0x20) != 0;
        let join12 = (self.audctl & 0x10) != 0;
        let join34 = (self.audctl & 0x08) != 0;

        // Channel 0 & Channel 1 (true Ch0 -> Ch1 16-bit cascade when join12 is set)
        if join12 {
            if ch1_fast || base_tick {
                self.div_counter[0] = self.div_counter[0].saturating_sub(1);
                if self.div_counter[0] == 0 {
                    self.clock_channel_output(0);
                    self.div_counter[1] = self.div_counter[1].saturating_sub(1);
                    if self.div_counter[1] == 0 {
                        self.reload_pair(0);
                        self.clock_channel_output(1);
                    } else {
                        self.div_counter[0] = 256;
                    }
                }
            }
        } else {
            if ch1_fast || base_tick {
                self.div_counter[0] = self.div_counter[0].saturating_sub(1);
                if self.div_counter[0] == 0 {
                    self.reload_channel(0);
                    self.clock_channel_output(0);
                }
            }
            if base_tick {
                self.div_counter[1] = self.div_counter[1].saturating_sub(1);
                if self.div_counter[1] == 0 {
                    self.reload_channel(1);
                    self.clock_channel_output(1);
                }
            }
        }

        // Channel 2 & Channel 3 (true Ch2 -> Ch3 16-bit cascade when join34 is set)
        let mut ch2_underflow = false;
        let mut ch3_underflow = false;
        if join34 {
            if ch3_fast || base_tick {
                self.div_counter[2] = self.div_counter[2].saturating_sub(1);
                if self.div_counter[2] == 0 {
                    self.clock_channel_output(2);
                    ch2_underflow = true;
                    self.div_counter[3] = self.div_counter[3].saturating_sub(1);
                    if self.div_counter[3] == 0 {
                        self.reload_pair(2);
                        self.clock_channel_output(3);
                        ch3_underflow = true;
                    } else {
                        self.div_counter[2] = 256;
                    }
                }
            }
        } else {
            if ch3_fast || base_tick {
                self.div_counter[2] = self.div_counter[2].saturating_sub(1);
                if self.div_counter[2] == 0 {
                    self.reload_channel(2);
                    self.clock_channel_output(2);
                    ch2_underflow = true;
                }
            }
            if base_tick {
                self.div_counter[3] = self.div_counter[3].saturating_sub(1);
                if self.div_counter[3] == 0 {
                    self.reload_channel(3);
                    self.clock_channel_output(3);
                    ch3_underflow = true;
                }
            }
        }

        // Hardware high-pass filter flip-flops:
        // Ch 2 underflow clocks HP latch 0 (for Ch 0); Ch 3 underflow clocks HP latch 1 (for Ch 1).
        if ch2_underflow {
            self.hp_latch[0] = self.out_bit[0];
        }
        if ch3_underflow {
            self.hp_latch[1] = self.out_bit[1];
        }
    }

    /// Advances POKEY by `cycles` CPU cycles.
    #[inline]
    pub fn step_cycles(&mut self, cycles: u32) {
        for _ in 0..cycles {
            self.step_cycle();
        }
    }

    /// Returns the instantaneous mixed unipolar POKEY DAC output in `[0.0, 1.0]`
    /// (centered smoothly by `AtariAudio`'s first-order DC blocker).
    #[inline]
    pub fn sample_f32(&self) -> f32 {
        let hp1 = (self.audctl & 0x04) != 0;
        let hp2 = (self.audctl & 0x02) != 0;
        let mut sum = 0i32;

        for ch in 0..4 {
            let ctrl = self.audc[ch];
            let vol = i32::from(ctrl & 0x0F);
            if (ctrl & 0x10) != 0 {
                // Volume-only PCM mode: strictly monotonic unipolar 0..+15
                sum += vol;
            } else if vol > 0 {
                let mut bit = self.out_bit[ch];
                if ch == 0 && hp1 {
                    bit ^= self.hp_latch[0];
                } else if ch == 1 && hp2 {
                    bit ^= self.hp_latch[1];
                }
                if bit {
                    sum += vol;
                }
            }
        }
        // 4 channels × max +15 = +60 -> normalized [0.0, 1.0]
        (sum as f32) * (1.0 / 60.0)
    }

    pub fn save_state(&self) -> PokeyState {
        PokeyState {
            audf: self.audf,
            audc: self.audc,
            audctl: self.audctl,
            skctl: self.skctl,
            div_counter: self.div_counter,
            out_bit: self.out_bit,
            hp_latch: self.hp_latch,
            base_div: self.base_div,
            poly4: self.poly4,
            poly5: self.poly5,
            poly9: self.poly9,
            poly17: self.poly17,
        }
    }

    pub fn load_state(&mut self, s: &PokeyState) {
        self.audf = s.audf;
        self.audc = s.audc;
        self.audctl = s.audctl;
        self.skctl = s.skctl;
        self.div_counter = s.div_counter;
        self.out_bit = s.out_bit;
        self.hp_latch = s.hp_latch;
        self.base_div = s.base_div.max(1);
        self.poly4 = if s.poly4 == 0 { 0x0F } else { s.poly4 & 0x0F };
        self.poly5 = if s.poly5 == 0 { 0x1F } else { s.poly5 & 0x1F };
        self.poly9 = if s.poly9 == 0 { 0x1FF } else { s.poly9 & 0x1FF };
        self.poly17 = if s.poly17 == 0 {
            0x1_FFFF
        } else {
            s.poly17 & 0x1_FFFF
        };
    }
}
