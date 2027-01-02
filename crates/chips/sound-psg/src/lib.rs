// SPDX-License-Identifier: MIT
//! Clean-room AY-3-8910 / YM2149 / Sunsoft 5B Programmable Sound Generator (PSG).
//!
//! Shared between NES Sunsoft 5B (`sys-nes`) and MSX (`sys-msx`).
//! Supports 3 square-wave tone channels, a 17-bit LFSR noise generator,
//! a 16-shape hardware envelope generator, channel mixer, logarithmic DAC
//! volume LUTs, and external I/O port hooks for MSX joystick/mouse ports.

#![no_std]
#![forbid(unsafe_code)]

/// Hardware chip variant selecting envelope DAC resolution and clock divider.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PsgVariant {
    /// General Instrument AY-3-8910 (16-step envelope, -3 dB/step DAC, `/8` prescaler).
    Ay38910,
    /// Yamaha YM2149F (32-step envelope, -1.5 dB/step DAC, `/8` prescaler).
    Ym2149,
    /// NES Sunsoft 5B (YM2149F derivative clocked at 1.79 MHz with internal `/2` divider -> `/16` prescaler).
    Sunsoft5B,
}

/// External I/O port interface for PSG registers R14 (Port A) and R15 (Port B).
///
/// Used by MSX to connect joystick ports and mouse strobe lines; NES Sunsoft 5B
/// can use [`NoIoPorts`] or the convenience methods without an I/O handler.
pub trait PsgIoPorts {
    /// Read external pins on I/O Port A (R14 when R7 bit 6 = 0).
    fn read_port_a(&mut self) -> u8 {
        0xFF
    }
    /// Read external pins on I/O Port B (R15 when R7 bit 7 = 0).
    fn read_port_b(&mut self) -> u8 {
        0xFF
    }
    /// Write output latch to I/O Port A (R14 when R7 bit 6 = 1).
    fn write_port_a(&mut self, _val: u8) {}
    /// Write output latch to I/O Port B (R15 when R7 bit 7 = 1).
    fn write_port_b(&mut self, _val: u8) {}
}

/// Dummy I/O port implementation for chips without external I/O pins (e.g., Sunsoft 5B).
#[derive(Copy, Clone, Debug, Default)]
pub struct NoIoPorts;

impl PsgIoPorts for NoIoPorts {}

/// Read/write bit masks for the 16 PSG registers (R0..=R15).
const REG_MASKS: [u8; 16] = [
    0xFF, 0x0F, // R0, R1: Channel A 12-bit tone period
    0xFF, 0x0F, // R2, R3: Channel B 12-bit tone period
    0xFF, 0x0F, // R4, R5: Channel C 12-bit tone period
    0x1F, // R6: 5-bit noise period
    0xFF, // R7: Mixer & I/O direction
    0x1F, // R8: Channel A amplitude / envelope select
    0x1F, // R9: Channel B amplitude / envelope select
    0x1F, // R10: Channel C amplitude / envelope select
    0xFF, 0xFF, // R11, R12: 16-bit envelope period
    0x0F, // R13: 4-bit envelope shape
    0xFF, // R14: Port A data
    0xFF, // R15: Port B data
];

/// 16-level AY-3-8910 logarithmic DAC volume table (`2^(-(15-k)/2)`, -3 dB/step, 0 = mute).
pub const VOLUME_LUT_16: [f32; 16] = [
    0.0,
    0.007_812_5,
    0.011_048_543,
    0.015_625,
    0.022_097_087,
    0.031_25,
    0.044_194_174,
    0.062_5,
    0.088_388_35,
    0.125,
    0.176_776_7,
    0.25,
    0.353_553_38,
    0.5,
    0.707_106_77,
    1.0,
];

/// 32-level YM2149 / Sunsoft 5B logarithmic DAC volume table (`2^(-(31-k)/4)`, -1.5 dB/step, 0 = mute).
pub const VOLUME_LUT_32: [f32; 32] = [
    0.0,
    0.005_524_272,
    0.006_569_508,
    0.007_812_5,
    0.009_290_681,
    0.011_048_543,
    0.013_139_016,
    0.015_625,
    0.018_581_362,
    0.022_097_087,
    0.026_278_032,
    0.031_25,
    0.037_162_725,
    0.044_194_174,
    0.052_556_064,
    0.062_5,
    0.074_325_45,
    0.088_388_35,
    0.105_112_13,
    0.125,
    0.148_650_9,
    0.176_776_7,
    0.210_224_26,
    0.25,
    0.297_301_8,
    0.353_553_38,
    0.420_448_5,
    0.5,
    0.594_603_6,
    0.707_106_77,
    0.840_896_4,
    1.0,
];

/// Clean-room AY-3-8910 / YM2149 / Sunsoft 5B PSG chip state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Psg {
    variant: PsgVariant,
    /// Latched register address (`0..=15`; values `>= 16` ignore writes / read 0xFF).
    addr_latch: u8,
    /// Register file (`R0..=R15`).
    regs: [u8; 16],
    /// Input clock prescaler counter (`0..prescaler_div`).
    prescaler: u8,
    /// 12-bit tone period counters for channels A, B, C.
    tone_counter: [u16; 3],
    /// Current square-wave output polarity (`false` = low, `true` = high).
    tone_output: [bool; 3],
    /// Noise half-rate toggle & 5-bit period counter.
    noise_prescale_flip: bool,
    noise_counter: u8,
    /// 17-bit maximal-length LFSR (`bit0 ^ bit3 -> bit16`, initialized to 1).
    noise_lfsr: u32,
    /// Envelope half-rate toggle (used on AY-3-8910 16-step mode) & 16-bit period counter.
    env_prescale_flip: bool,
    env_counter: u16,
    /// Current envelope volume step (`0..=31` on YM2149/5B; `0..=15` on AY-3-8910).
    env_level: u8,
    /// Current envelope direction (`true` = ascending / attack, `false` = descending / decay).
    env_attacking: bool,
    /// True once a non-repeating envelope shape reaches its final held level.
    env_holding: bool,
}

impl Default for Psg {
    fn default() -> Self {
        Self::new(PsgVariant::Ay38910)
    }
}

impl Psg {
    /// Create a new PSG instance in power-on reset state.
    pub const fn new(variant: PsgVariant) -> Self {
        Self {
            variant,
            addr_latch: 0,
            // Real GI AY-3-8910 / YM2149 /RESET clears all 16 registers (R0..=R15) to 0x00;
            // channels remain silent because R8..=R10 amplitude registers reset to 0x00.
            regs: [0; 16],
            prescaler: 0,
            tone_counter: [0; 3],
            tone_output: [false; 3],
            noise_prescale_flip: false,
            noise_counter: 0,
            noise_lfsr: 1,
            env_prescale_flip: false,
            env_counter: 0,
            env_level: 0,
            env_attacking: false,
            env_holding: true,
        }
    }

    /// Return the configured chip variant.
    #[inline]
    pub const fn variant(&self) -> PsgVariant {
        self.variant
    }

    /// Reset all registers, counters, LFSR, and envelope generator to power-on defaults.
    pub fn reset(&mut self) {
        *self = Self::new(self.variant);
    }

    /// Latch the active register address (typically written via the address port).
    #[inline]
    pub fn write_address(&mut self, addr: u8) {
        self.addr_latch = addr;
    }

    /// Return the currently latched register address.
    #[inline]
    pub const fn address_latch(&self) -> u8 {
        self.addr_latch
    }

    /// Write data to the currently latched register without external I/O port callbacks.
    #[inline]
    pub fn write_data(&mut self, val: u8) {
        let mut io = NoIoPorts;
        self.write_data_with_io(val, &mut io);
    }

    /// Write data to a specific register directly (convenience helper).
    #[inline]
    pub fn write_register(&mut self, reg: u8, val: u8) {
        self.write_address(reg);
        self.write_data(val);
    }

    /// Write data to the currently latched register, notifying `io` on Port A/B output writes.
    pub fn write_data_with_io<I: PsgIoPorts>(&mut self, val: u8, io: &mut I) {
        let reg = self.addr_latch;
        if reg >= 16 {
            return;
        }
        let idx = usize::from(reg);
        let masked = val & REG_MASKS[idx];
        self.regs[idx] = masked;

        match reg {
            7 => {
                // Switching a port to output drives its latched data immediately.
                if (masked & 0x40) != 0 {
                    io.write_port_a(self.regs[14]);
                }
                if (masked & 0x80) != 0 {
                    io.write_port_b(self.regs[15]);
                }
            }
            13 => {
                self.restart_envelope(masked);
            }
            14 if (self.regs[7] & 0x40) != 0 => {
                io.write_port_a(masked);
            }
            15 if (self.regs[7] & 0x80) != 0 => {
                io.write_port_b(masked);
            }
            _ => {}
        }
    }

    /// Read data from the currently latched register (no external I/O pins connected).
    #[inline]
    pub fn read_data(&self) -> u8 {
        let reg = self.addr_latch;
        if reg >= 16 {
            return 0xFF;
        }
        match reg {
            14 if (self.regs[7] & 0x40) == 0 => 0xFF,
            15 if (self.regs[7] & 0x80) == 0 => 0xFF,
            _ => self.regs[usize::from(reg)],
        }
    }

    /// Read data from the currently latched register with external I/O port callbacks.
    pub fn read_data_with_io<I: PsgIoPorts>(&self, io: &mut I) -> u8 {
        let reg = self.addr_latch;
        if reg >= 16 {
            return 0xFF;
        }
        match reg {
            14 => {
                if (self.regs[7] & 0x40) == 0 {
                    io.read_port_a()
                } else {
                    self.regs[14]
                }
            }
            15 => {
                if (self.regs[7] & 0x80) == 0 {
                    io.read_port_b()
                } else {
                    self.regs[15]
                }
            }
            _ => self.regs[usize::from(reg)],
        }
    }

    /// Inspect raw register value (`0..=15`).
    #[inline]
    pub const fn register(&self, reg: usize) -> u8 {
        if reg < 16 {
            self.regs[reg]
        } else {
            0
        }
    }

    /// Current 17-bit noise LFSR state (bit 0 is current noise output).
    #[inline]
    pub const fn noise_lfsr(&self) -> u32 {
        self.noise_lfsr
    }

    /// Current envelope DAC level (`0..=15` for AY-3-8910, `0..=31` for YM2149/Sunsoft 5B).
    #[inline]
    pub const fn envelope_level(&self) -> u8 {
        self.env_level
    }

    /// Current digital tone square-wave outputs `[A, B, C]`.
    #[inline]
    pub const fn tone_outputs(&self) -> [bool; 3] {
        self.tone_output
    }

    /// Return the 12-bit tone period for channel `ch` (`0..3`).
    #[inline]
    pub const fn tone_period(&self, ch: usize) -> u16 {
        let lo = self.regs[ch * 2] as u16;
        let hi = (self.regs[ch * 2 + 1] & 0x0F) as u16;
        lo | (hi << 8)
    }

    /// Return the 5-bit noise period.
    #[inline]
    pub const fn noise_period(&self) -> u8 {
        self.regs[6] & 0x1F
    }

    /// Return the 16-bit envelope period.
    #[inline]
    pub const fn envelope_period(&self) -> u16 {
        (self.regs[11] as u16) | ((self.regs[12] as u16) << 8)
    }

    #[inline]
    const fn prescaler_divisor(&self) -> u8 {
        match self.variant {
            PsgVariant::Ay38910 | PsgVariant::Ym2149 => 8,
            PsgVariant::Sunsoft5B => 16,
        }
    }

    #[inline]
    const fn env_max_level(&self) -> u8 {
        match self.variant {
            PsgVariant::Ay38910 => 15,
            PsgVariant::Ym2149 | PsgVariant::Sunsoft5B => 31,
        }
    }

    fn restart_envelope(&mut self, shape: u8) {
        let attack = (shape & 0x04) != 0;
        self.env_counter = 0;
        self.env_prescale_flip = false;
        self.env_attacking = attack;
        self.env_holding = false;
        self.env_level = if attack { 0 } else { self.env_max_level() };
    }

    /// Advance the PSG by one input clock cycle.
    #[inline]
    pub fn tick(&mut self) {
        self.prescaler += 1;
        if self.prescaler >= self.prescaler_divisor() {
            self.prescaler = 0;
            self.step_prescaled_tick();
        }
    }

    /// Advance the PSG by `cycles` input clock cycles.
    pub fn step_cycles(&mut self, cycles: u32) {
        let div = u32::from(self.prescaler_divisor());
        let total = u32::from(self.prescaler) + cycles;
        let ticks = total / div;
        self.prescaler = (total % div) as u8;
        for _ in 0..ticks {
            self.step_prescaled_tick();
        }
    }

    #[inline]
    fn step_prescaled_tick(&mut self) {
        // 1. Tone generators (channels A, B, C)
        for ch in 0..3 {
            let period = self.tone_period(ch).max(1);
            self.tone_counter[ch] = self.tone_counter[ch].wrapping_add(1);
            if self.tone_counter[ch] >= period {
                self.tone_counter[ch] = 0;
                self.tone_output[ch] = !self.tone_output[ch];
            }
        }

        // 2. Noise generator (17-bit LFSR clocked at half tone prescaler rate)
        self.noise_prescale_flip = !self.noise_prescale_flip;
        if self.noise_prescale_flip {
            let np = self.noise_period().max(1);
            self.noise_counter = self.noise_counter.wrapping_add(1);
            if self.noise_counter >= np {
                self.noise_counter = 0;
                let feedback = (self.noise_lfsr ^ (self.noise_lfsr >> 3)) & 1;
                self.noise_lfsr = ((self.noise_lfsr >> 1) | (feedback << 16)) & 0x1_FFFF;
                if self.noise_lfsr == 0 {
                    self.noise_lfsr = 1;
                }
            }
        }

        // 3. Hardware envelope generator
        let run_env = match self.variant {
            PsgVariant::Ay38910 => {
                self.env_prescale_flip = !self.env_prescale_flip;
                self.env_prescale_flip
            }
            PsgVariant::Ym2149 | PsgVariant::Sunsoft5B => true,
        };
        if run_env {
            let ep = self.envelope_period().max(1);
            self.env_counter = self.env_counter.wrapping_add(1);
            if self.env_counter >= ep {
                self.env_counter = 0;
                self.step_envelope();
            }
        }
    }

    fn step_envelope(&mut self) {
        if self.env_holding {
            return;
        }
        let max_level = self.env_max_level();
        if self.env_attacking {
            if self.env_level < max_level {
                self.env_level += 1;
                return;
            }
        } else if self.env_level > 0 {
            self.env_level -= 1;
            return;
        }

        // End of one ramp phase — apply CONT, ALT, HOLD bits from R13.
        let shape = self.regs[13] & 0x0F;
        let cont = (shape & 0x08) != 0;
        let alt = (shape & 0x02) != 0;
        let hold = (shape & 0x01) != 0;

        if !cont {
            // Shapes 0..=7 always drop to 0 and hold.
            self.env_level = 0;
            self.env_holding = true;
            return;
        }

        if alt {
            self.env_attacking = !self.env_attacking;
        }
        if hold {
            self.env_holding = true;
            self.env_level = if self.env_attacking { max_level } else { 0 };
        } else {
            self.env_level = if self.env_attacking { 0 } else { max_level };
        }
    }

    /// Return the current normalized unipolar amplitude (`0.0..=1.0`) for each channel `[A, B, C]`.
    pub fn channel_outputs(&self) -> [f32; 3] {
        let mixer = self.regs[7];
        let noise_high = (self.noise_lfsr & 1) != 0;
        let mut out = [0.0f32; 3];

        for (ch, slot) in out.iter_mut().enumerate() {
            let tone_enabled = (mixer & (1 << ch)) == 0;
            let noise_enabled = (mixer & (1 << (ch + 3))) == 0;
            // When both tone and noise are disabled for a channel, the gate stays high (DC mode).
            let gate = (!tone_enabled || self.tone_output[ch]) && (!noise_enabled || noise_high);
            if !gate {
                continue;
            }
            let amp_reg = self.regs[8 + ch];
            let use_env = (amp_reg & 0x10) != 0;
            *slot = match self.variant {
                PsgVariant::Ay38910 => {
                    let level = if use_env {
                        self.env_level & 0x0F
                    } else {
                        amp_reg & 0x0F
                    };
                    VOLUME_LUT_16[usize::from(level)]
                }
                PsgVariant::Ym2149 | PsgVariant::Sunsoft5B => {
                    let level = if use_env {
                        self.env_level & 0x1F
                    } else {
                        let v4 = amp_reg & 0x0F;
                        if v4 == 0 {
                            0
                        } else {
                            v4 * 2 + 1
                        }
                    };
                    VOLUME_LUT_32[usize::from(level)]
                }
            };
        }
        out
    }

    /// Return mixed mono unipolar output in `0.0..=1.0` (average of the 3 channels).
    #[inline]
    pub fn sample_f32(&self) -> f32 {
        let [a, b, c] = self.channel_outputs();
        (a + b + c) * (1.0 / 3.0)
    }

    /// Return mixed mono 16-bit signed PCM sample (`0..=32767`).
    #[inline]
    pub fn sample_i16(&self) -> i16 {
        (self.sample_f32() * 32767.0) as i16
    }

    /// Serialize complete PSG state into a deterministic 38-byte snapshot.
    pub fn to_bytes(&self) -> [u8; 38] {
        let mut out = [0u8; 38];
        out[0] = match self.variant {
            PsgVariant::Ay38910 => 0,
            PsgVariant::Ym2149 => 1,
            PsgVariant::Sunsoft5B => 2,
        };
        out[1] = self.addr_latch;
        out[2..18].copy_from_slice(&self.regs);
        out[18] = self.prescaler;
        out[19..21].copy_from_slice(&self.tone_counter[0].to_le_bytes());
        out[21..23].copy_from_slice(&self.tone_counter[1].to_le_bytes());
        out[23..25].copy_from_slice(&self.tone_counter[2].to_le_bytes());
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
        if self.noise_prescale_flip {
            flags |= 1 << 3;
        }
        if self.env_prescale_flip {
            flags |= 1 << 4;
        }
        if self.env_attacking {
            flags |= 1 << 5;
        }
        if self.env_holding {
            flags |= 1 << 6;
        }
        out[25] = flags;
        out[26] = self.noise_counter;
        out[27..31].copy_from_slice(&self.noise_lfsr.to_le_bytes());
        out[31..33].copy_from_slice(&self.env_counter.to_le_bytes());
        out[33] = self.env_level;
        out
    }

    /// Restore PSG state from a 38-byte snapshot produced by [`Psg::to_bytes`].
    pub fn from_bytes(bytes: &[u8; 38]) -> Self {
        let variant = match bytes[0] {
            1 => PsgVariant::Ym2149,
            2 => PsgVariant::Sunsoft5B,
            _ => PsgVariant::Ay38910,
        };
        let mut regs = [0u8; 16];
        regs.copy_from_slice(&bytes[2..18]);
        let flags = bytes[25];
        let mut lfsr = [0u8; 4];
        lfsr.copy_from_slice(&bytes[27..31]);
        Self {
            variant,
            addr_latch: bytes[1],
            regs,
            prescaler: bytes[18],
            tone_counter: [
                u16::from_le_bytes([bytes[19], bytes[20]]),
                u16::from_le_bytes([bytes[21], bytes[22]]),
                u16::from_le_bytes([bytes[23], bytes[24]]),
            ],
            tone_output: [
                (flags & (1 << 0)) != 0,
                (flags & (1 << 1)) != 0,
                (flags & (1 << 2)) != 0,
            ],
            noise_prescale_flip: (flags & (1 << 3)) != 0,
            noise_counter: bytes[26],
            noise_lfsr: u32::from_le_bytes(lfsr) & 0x1_FFFF,
            env_prescale_flip: (flags & (1 << 4)) != 0,
            env_counter: u16::from_le_bytes([bytes[31], bytes[32]]),
            env_level: bytes[33],
            env_attacking: (flags & (1 << 5)) != 0,
            env_holding: (flags & (1 << 6)) != 0,
        }
    }
}
