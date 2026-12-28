// SPDX-License-Identifier: MIT
//! Clean-room Konami SCC (`K051649`) and SCC+ (`K052539`) 5-channel wavetable synthesizer.
//!
//! - 5 channels with 32-byte signed 8-bit wavetables, 12-bit frequency dividers, 4-bit volumes,
//!   and per-channel enable flags.
//! - In classic SCC mode (`K051649`, or SCC+ compatibility mode with mode register bit 5 = 0),
//!   channels 3 and 4 share waveform bank 3 (`$9860..=$987F`).
//! - In SCC+ mode (`K052539`, mode register `$BFFE`/`$BFFF` bit 5 = 1), channel 4 has its own
//!   independent 32-byte waveform at `$B880..=$B89F`, and mode bits `0..=2`/`4` control RAM/ROM
//!   switching for the 4 cartridge banks.
//! - Zero heap allocations and O(1) cycle stepping in hot loops.

use serde::{Deserialize, Serialize};

/// Hardware silicon variant (classic SCC vs SCC+ / Sound Cartridge).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SccVariant {
    /// Konami K051649 (4 distinct 32-byte wavetables; ch 3 & ch 4 share wave 3).
    #[default]
    Scc,
    /// Konami K052539 (mode-switchable via `$BFFE`/`$BFFF`; 5 independent waves in SCC+ mode).
    SccPlus,
}

/// Internal per-channel oscillator state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct SccChannel {
    /// 12-bit frequency period register (`0..=4095`). Values `<= 8` mute output.
    freq: u16,
    /// 4-bit channel volume (`0..=15`).
    volume: u8,
    /// Remaining Z80 clock cycles until next waveform step.
    counter: u16,
    /// Current 5-bit index into the 32-byte wavetable (`0..=31`).
    phase: u8,
}

/// Mode register bit masks for SCC+ (`$BFFE` / `$BFFF`).
pub mod scc_mode_bits {
    /// Bank 0 (`$4000..=$5FFF`) writable RAM mode.
    pub const RAM_BANK0: u8 = 1 << 0;
    /// Bank 1 (`$6000..=$7FFF`) writable RAM mode.
    pub const RAM_BANK1: u8 = 1 << 1;
    /// Bank 2 (`$8000..=$9FFF`) writable RAM mode (disables SCC compatibility mapping).
    pub const RAM_BANK2: u8 = 1 << 2;
    /// All 4 banks in writable RAM mode (overrides individual bits; enables RAM in bank 3).
    pub const RAM_ALL: u8 = 1 << 4;
    /// SCC+ native register map (`$B800..=$BFFF`, independent 5th channel wavetable).
    pub const SCC_PLUS_MODE: u8 = 1 << 5;
}

/// Deterministic Konami SCC / SCC+ sound generator with full `serde` SaveState support.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scc {
    variant: SccVariant,
    /// 5 × 32-byte signed 8-bit wavetables (in classic SCC mode, ch 4 reads `waves[3]`).
    waves: [[i8; 32]; 5],
    channels: [SccChannel; 5],
    /// Channel output enable mask (bits `0..=4`).
    enable_mask: u8,
    /// Deformation/test register (`$98E0..=$98FF` in SCC, `$B8C0..=$B8DF` in SCC+).
    deformation: u8,
    /// SCC+ mode register written via `$BFFE` / `$BFFF` (always `0` on classic SCC).
    mode_reg: u8,
}

impl Default for Scc {
    fn default() -> Self {
        Self::new(SccVariant::Scc)
    }
}

impl Scc {
    /// Creates a new SCC or SCC+ sound generator in its deterministic power-on state.
    pub fn new(variant: SccVariant) -> Self {
        Self {
            variant,
            waves: [[0i8; 32]; 5],
            channels: [SccChannel::default(); 5],
            enable_mask: 0,
            deformation: 0,
            mode_reg: 0,
        }
    }

    /// Resets registers, phase counters, and wavetables.
    pub fn reset(&mut self) {
        self.waves = [[0i8; 32]; 5];
        self.channels = [SccChannel::default(); 5];
        self.enable_mask = 0;
        self.deformation = 0;
        self.mode_reg = 0;
    }

    #[inline]
    pub const fn variant(&self) -> SccVariant {
        self.variant
    }

    /// Returns the raw SCC+ mode register (`$BFFE`/`$BFFF`).
    #[inline]
    pub const fn mode(&self) -> u8 {
        self.mode_reg
    }

    /// Writes the SCC+ mode selection register (`$BFFE` / `$BFFF`). Ignored on classic SCC.
    #[inline]
    pub fn write_mode(&mut self, value: u8) {
        if self.variant == SccVariant::SccPlus {
            self.mode_reg = value;
        }
    }

    /// Returns `true` when operating in SCC+ native mode (independent 5th wavetable at `$B800`).
    #[inline]
    pub const fn is_scc_plus_mode(&self) -> bool {
        matches!(self.variant, SccVariant::SccPlus)
            && (self.mode_reg & scc_mode_bits::SCC_PLUS_MODE) != 0
    }

    /// Returns whether cartridge bank `bank` (`0..=3`) is configured as writable RAM on SCC+.
    #[inline]
    pub const fn is_ram_bank(&self, bank: usize) -> bool {
        if !matches!(self.variant, SccVariant::SccPlus) {
            return false;
        }
        if (self.mode_reg & scc_mode_bits::RAM_ALL) != 0 {
            return bank < 4;
        }
        match bank {
            0 => (self.mode_reg & scc_mode_bits::RAM_BANK0) != 0,
            1 => (self.mode_reg & scc_mode_bits::RAM_BANK1) != 0,
            2 => (self.mode_reg & scc_mode_bits::RAM_BANK2) != 0,
            _ => false,
        }
    }

    /// Returns the current channel enable bitmask (bits `0..=4`).
    #[inline]
    pub const fn enable_mask(&self) -> u8 {
        self.enable_mask
    }

    /// Returns the wavetable slice currently used by channel `ch` (`0..=4`).
    #[inline]
    pub fn channel_wave(&self, ch: usize) -> &[i8; 32] {
        let wave_idx = if ch == 4 && !self.is_scc_plus_mode() {
            3
        } else {
            ch.min(4)
        };
        &self.waves[wave_idx]
    }

    /// Reads from the classic SCC window (`offset = addr & 0x07FF`, i.e. `$9800..=$9FFF`).
    pub fn read_scc(&self, offset: u16) -> u8 {
        let off = (offset & 0x00FF) as usize;
        if off < 0x80 {
            let ch = off >> 5;
            let idx = off & 0x1F;
            self.waves[ch][idx] as u8
        } else {
            0xFF
        }
    }

    /// Writes to the classic SCC window (`offset = addr & 0x07FF`, i.e. `$9800..=$9FFF`).
    pub fn write_scc(&mut self, offset: u16, value: u8) {
        let off = (offset & 0x00FF) as usize;
        match off {
            0x00..=0x7F => {
                let ch = off >> 5;
                let idx = off & 0x1F;
                self.waves[ch][idx] = value as i8;
            }
            0x80..=0x89 | 0xA0..=0xA9 => {
                let reg = off & 0x0F;
                let ch = reg >> 1;
                self.write_freq_byte(ch, (reg & 1) != 0, value);
            }
            0x8A..=0x8E | 0xAA..=0xAE => {
                let ch = (off & 0x0F) - 0x0A;
                self.channels[ch].volume = value & 0x0F;
            }
            0x8F | 0xAF => {
                self.enable_mask = value & 0x1F;
            }
            0xE0..=0xFF => {
                self.deformation = value;
            }
            _ => {}
        }
    }

    /// Reads from the SCC+ native window (`offset = addr & 0x07FF`, i.e. `$B800..=$BFFF`).
    pub fn read_scc_plus(&self, offset: u16) -> u8 {
        let off = (offset & 0x00FF) as usize;
        if off < 0xA0 {
            let ch = off >> 5;
            let idx = off & 0x1F;
            self.waves[ch][idx] as u8
        } else {
            0xFF
        }
    }

    /// Writes to the SCC+ native window (`offset = addr & 0x07FF`, i.e. `$B800..=$BFFF`).
    pub fn write_scc_plus(&mut self, offset: u16, value: u8) {
        let off = (offset & 0x00FF) as usize;
        match off {
            0x00..=0x9F => {
                let ch = off >> 5;
                let idx = off & 0x1F;
                self.waves[ch][idx] = value as i8;
            }
            0xA0..=0xA9 => {
                let reg = off - 0xA0;
                let ch = reg >> 1;
                self.write_freq_byte(ch, (reg & 1) != 0, value);
            }
            0xAA..=0xAE => {
                let ch = off - 0xAA;
                self.channels[ch].volume = value & 0x0F;
            }
            0xAF => {
                self.enable_mask = value & 0x1F;
            }
            0xC0..=0xDF => {
                self.deformation = value;
            }
            _ => {}
        }
    }

    #[inline]
    fn write_freq_byte(&mut self, ch: usize, high: bool, value: u8) {
        let c = &mut self.channels[ch];
        if high {
            c.freq = (c.freq & 0x00FF) | ((u16::from(value & 0x0F)) << 8);
        } else {
            c.freq = (c.freq & 0x0F00) | u16::from(value);
        }
        // Hardware reloads the period divider on frequency updates; deform bit 5 resets phase.
        c.counter = c.freq;
        if (self.deformation & 0x20) != 0 {
            c.phase = 0;
        }
    }

    /// Advances all 5 channel oscillators by `z80_cycles` clock cycles in O(1) time.
    #[inline]
    pub fn tick(&mut self, z80_cycles: u32) {
        if z80_cycles == 0 {
            return;
        }
        let clock_shift = (self.deformation & 0x03) as u32;
        let eff_cycles = match clock_shift {
            1 => z80_cycles << 8,
            2 | 3 => z80_cycles << 4,
            _ => z80_cycles,
        };
        for ch in &mut self.channels {
            if ch.freq <= 8 {
                continue;
            }
            let period = u32::from(ch.freq) + 1;
            let cnt = u32::from(ch.counter);
            if eff_cycles <= cnt {
                ch.counter = (cnt - eff_cycles) as u16;
            } else {
                let rem = eff_cycles - cnt - 1;
                let steps = 1 + (rem / period);
                ch.phase = ((u32::from(ch.phase) + steps) & 31) as u8;
                ch.counter = (period - 1 - (rem % period)) as u16;
            }
        }
    }

    /// Computes the current instantaneous mixed signed sample across all 5 channels (`-600..=595`).
    #[inline]
    pub fn sample_raw(&self) -> i32 {
        let plus_mode = self.is_scc_plus_mode();
        let mut sum = 0i32;
        for i in 0..5 {
            if (self.enable_mask & (1 << i)) == 0 {
                continue;
            }
            let ch = &self.channels[i];
            if ch.freq <= 8 || ch.volume == 0 {
                continue;
            }
            let wave_bank = if i == 4 && !plus_mode { 3 } else { i };
            let sample = i32::from(self.waves[wave_bank][ch.phase as usize]);
            // Hardware 11-bit DAC scales signed 8-bit sample * 4-bit volume / 16.
            sum += (sample * i32::from(ch.volume)) >> 4;
        }
        sum
    }

    /// Returns the current instantaneous mixed output scaled to `i16`.
    #[inline]
    pub fn sample_i16(&self) -> i16 {
        // Max amplitude is 5 * 120 = 600 -> scale by 48 -> [-28800, 28560].
        (self.sample_raw() * 48).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    }

    /// Returns the current instantaneous mixed output normalized to `[-1.0, 1.0]`.
    #[inline]
    pub fn sample_f32(&self) -> f32 {
        // 5 channels * 120 peak = 600.0 exact full-scale normalization.
        self.sample_raw() as f32 * (1.0 / 600.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scc_channel4_and_5_share_wave3_while_scc_plus_separates_them() {
        // Classic SCC: ch 3 & ch 4 share wave 3
        let mut scc = Scc::new(SccVariant::Scc);
        for i in 0..32u16 {
            scc.write_scc(0x60 + i, 64); // wave 3 = +64
        }
        // Enable channel 4 (index 4) only, freq = 100, vol = 15
        scc.write_scc(0x88, 100);
        scc.write_scc(0x89, 0);
        scc.write_scc(0x8E, 15);
        scc.write_scc(0x8F, 1 << 4);
        assert_eq!(scc.sample_raw(), (64 * 15) >> 4);

        // SCC+: switch to SCC+ native mode via mode register bit 5
        let mut scc_plus = Scc::new(SccVariant::SccPlus);
        assert!(!scc_plus.is_scc_plus_mode());
        scc_plus.write_mode(scc_mode_bits::SCC_PLUS_MODE);
        assert!(scc_plus.is_scc_plus_mode());

        // Write distinct waves for ch 3 (+64) and ch 4 (-64)
        for i in 0..32u16 {
            scc_plus.write_scc_plus(0x60 + i, 64);
            scc_plus.write_scc_plus(0x80 + i, (-64i8) as u8);
        }
        assert_eq!(scc_plus.read_scc_plus(0x60), 64);
        assert_eq!(scc_plus.read_scc_plus(0x80) as i8, -64);

        // Enable ch 3 & ch 4 at equal volume -> cancel out to 0!
        scc_plus.write_scc_plus(0xA6, 200);
        scc_plus.write_scc_plus(0xA7, 0);
        scc_plus.write_scc_plus(0xA8, 200);
        scc_plus.write_scc_plus(0xA9, 0);
        scc_plus.write_scc_plus(0xAD, 15);
        scc_plus.write_scc_plus(0xAE, 15);
        scc_plus.write_scc_plus(0xAF, (1 << 3) | (1 << 4));
        assert_eq!(scc_plus.sample_raw(), 0);

        // Disable ch 3 -> ch 4 alone outputs negative wave (-64 * 15 >> 4 = -60)
        scc_plus.write_scc_plus(0xAF, 1 << 4);
        assert_eq!(scc_plus.sample_raw(), (-64 * 15) >> 4);
    }

    #[test]
    fn scc_o1_batch_tick_matches_single_cycle_stepping() {
        let mut batch = Scc::new(SccVariant::Scc);
        let mut single = Scc::new(SccVariant::Scc);

        for i in 0..32u16 {
            let val = ((i as i8).wrapping_mul(7)) as u8;
            batch.write_scc(i, val);
            single.write_scc(i, val);
        }
        batch.write_scc(0x80, 37);
        batch.write_scc(0x81, 0);
        batch.write_scc(0x8A, 12);
        batch.write_scc(0x8F, 1);

        single.write_scc(0x80, 37);
        single.write_scc(0x81, 0);
        single.write_scc(0x8A, 12);
        single.write_scc(0x8F, 1);

        for step in [1u32, 7, 13, 38, 99, 250, 1024] {
            batch.tick(step);
            for _ in 0..step {
                single.tick(1);
            }
            assert_eq!(batch, single);
            assert_eq!(batch.sample_raw(), single.sample_raw());
        }
    }

    #[test]
    fn scc_plus_ram_mode_and_savestate_round_trip() {
        let mut scc = Scc::new(SccVariant::SccPlus);
        scc.write_mode(scc_mode_bits::RAM_BANK0 | scc_mode_bits::RAM_BANK2);
        assert!(scc.is_ram_bank(0));
        assert!(!scc.is_ram_bank(1));
        assert!(scc.is_ram_bank(2));
        assert!(!scc.is_ram_bank(3));

        scc.write_mode(scc_mode_bits::RAM_ALL | scc_mode_bits::SCC_PLUS_MODE);
        for bank in 0..4 {
            assert!(scc.is_ram_bank(bank));
        }

        scc.write_scc_plus(0x05, 0x55);
        scc.write_scc_plus(0xA0, 120);
        scc.write_scc_plus(0xAA, 10);
        scc.write_scc_plus(0xAF, 0x01);
        scc.tick(500);

        let encoded = postcard::to_allocvec(&scc).expect("serialize Scc");
        let decoded: Scc = postcard::from_bytes(&encoded).expect("deserialize Scc");
        assert_eq!(decoded, scc);
    }
}
