// SPDX-License-Identifier: MIT
//! Konami VRC mapper family:
//! - Mappers 21 / 22 / 23 / 25: VRC2 / VRC4 (all pin variants, flexible PRG/CHR banking, IRQ)
//! - Mappers 24 / 26: VRC6 (VRC6a / VRC6b, banking, IRQ, 2-pulse + sawtooth expansion audio)
//! - Mapper 85: VRC7 (banking, IRQ, 6-ch FM expansion audio via `wasmulator-sound-opll`)

use serde::{Deserialize, Serialize};
use wasmulator_sound_opll::{Opll, OpllVariant};

use crate::cartridge::{CartridgeHeader, Mirroring};
use crate::mappers::{bank_offset, PrgPageMapping};

/// Shared Konami VRC scanline/cycle IRQ unit used by VRC4, VRC6, and VRC7.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VrcIrq {
    pub latch: u8,
    pub counter: u8,
    pub enabled: bool,
    pub enable_after_ack: bool,
    pub cycle_mode: bool,
    pub pending: bool,
    pub prescaler: i16,
}

impl VrcIrq {
    #[inline]
    pub fn write_latch_full(&mut self, val: u8) {
        self.latch = val;
    }

    #[inline]
    pub fn write_latch_lo(&mut self, val: u8) {
        self.latch = (self.latch & 0xF0) | (val & 0x0F);
    }

    #[inline]
    pub fn write_latch_hi(&mut self, val: u8) {
        self.latch = (self.latch & 0x0F) | ((val & 0x0F) << 4);
    }

    pub fn write_control(&mut self, val: u8) {
        self.enable_after_ack = (val & 0x01) != 0;
        self.enabled = (val & 0x02) != 0;
        self.cycle_mode = (val & 0x04) != 0;
        self.pending = false;
        if self.enabled {
            self.counter = self.latch;
            self.prescaler = 341;
        }
    }

    pub fn write_ack(&mut self) {
        self.pending = false;
        self.enabled = self.enable_after_ack;
    }

    /// Clocks the VRC IRQ prescaler/counter by `cpu_cycles` CPU cycles.
    pub fn step_cycles(&mut self, cpu_cycles: u32) {
        if !self.enabled {
            return;
        }
        if self.cycle_mode {
            for _ in 0..cpu_cycles {
                self.clock_counter();
            }
        } else {
            for _ in 0..cpu_cycles {
                self.prescaler -= 3;
                if self.prescaler <= 0 {
                    self.prescaler += 341;
                    self.clock_counter();
                }
            }
        }
    }

    #[inline]
    fn clock_counter(&mut self) {
        if self.counter == 0xFF {
            self.counter = self.latch;
            self.pending = true;
        } else {
            self.counter = self.counter.wrapping_add(1);
        }
    }
}

/// Konami VRC2 / VRC4 (Mappers 21, 22, 23, 25).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Vrc24 {
    mapper_id: u16,
    submapper_id: u8,
    is_vrc2: bool,
    prg_bank0: u8,
    prg_bank1: u8,
    prg_swap_mode: bool,
    chr_banks: [u16; 8],
    mirroring: Mirroring,
    irq: VrcIrq,
}

impl Vrc24 {
    pub fn new(header: &CartridgeHeader) -> Self {
        let is_vrc2 = header.mapper_id == 22
            || (header.mapper_id == 23 && header.submapper_id == 3)
            || (header.mapper_id == 25 && header.submapper_id == 3);
        Self {
            mapper_id: header.mapper_id,
            submapper_id: header.submapper_id,
            is_vrc2,
            prg_bank0: 0,
            prg_bank1: 1,
            prg_swap_mode: false,
            chr_banks: [0; 8],
            mirroring: header.mirroring,
            irq: VrcIrq::default(),
        }
    }

    /// Decodes the effective 2-bit register sub-address `(a1 << 1) | a0` from CPU address lines.
    fn decode_sub_reg(&self, addr: u16) -> u16 {
        let (a0, a1) = match (self.mapper_id, self.submapper_id) {
            // Mapper 21: VRC4a (A1, A2) / VRC4c (A6, A7)
            (21, 1) => ((addr >> 1) & 1, (addr >> 2) & 1),
            (21, 2) => ((addr >> 6) & 1, (addr >> 7) & 1),
            (21, _) => (
                ((addr >> 1) | (addr >> 6)) & 1,
                ((addr >> 2) | (addr >> 7)) & 1,
            ),
            // Mapper 22: VRC2a (A1, A0 swapped)
            (22, _) => ((addr >> 1) & 1, addr & 1),
            // Mapper 23: VRC4f/VRC2b (A0, A1) / VRC4e (A2, A3)
            (23, 1) | (23, 3) => (addr & 1, (addr >> 1) & 1),
            (23, 2) => ((addr >> 2) & 1, (addr >> 3) & 1),
            (23, _) => ((addr | (addr >> 2)) & 1, ((addr >> 1) | (addr >> 3)) & 1),
            // Mapper 25: VRC4b/VRC2c (A1, A0) / VRC4d (A3, A2)
            (25, 1) | (25, 3) => ((addr >> 1) & 1, addr & 1),
            (25, 2) => ((addr >> 3) & 1, (addr >> 2) & 1),
            _ => (((addr >> 1) | (addr >> 3)) & 1, (addr | (addr >> 2)) & 1),
        };
        (a1 << 1) | a0
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        if addr < 0x8000 {
            return false;
        }
        let sub = self.decode_sub_reg(addr);
        match addr & 0xF000 {
            0x8000 => {
                self.prg_bank0 = val & 0x1F;
                true
            }
            0x9000 => {
                if self.is_vrc2 {
                    self.mirroring = if (val & 0x01) != 0 {
                        Mirroring::Horizontal
                    } else {
                        Mirroring::Vertical
                    };
                    false
                } else {
                    match sub {
                        0 | 1 => {
                            self.mirroring = match val & 0x03 {
                                0 => Mirroring::Vertical,
                                1 => Mirroring::Horizontal,
                                2 => Mirroring::SingleScreenLower,
                                _ => Mirroring::SingleScreenUpper,
                            };
                            false
                        }
                        2 | 3 => {
                            self.prg_swap_mode = (val & 0x02) != 0;
                            true
                        }
                        _ => false,
                    }
                }
            }
            0xA000 => {
                self.prg_bank1 = val & 0x1F;
                true
            }
            0xB000..=0xE000 => {
                let pair = usize::from((addr - 0xB000) >> 12); // 0..=3
                let bank_idx = pair * 2 + usize::from((sub >> 1) & 1);
                if (sub & 1) == 0 {
                    self.chr_banks[bank_idx] =
                        (self.chr_banks[bank_idx] & 0x1F0) | u16::from(val & 0x0F);
                } else {
                    self.chr_banks[bank_idx] =
                        (self.chr_banks[bank_idx] & 0x00F) | (u16::from(val & 0x1F) << 4);
                }
                false
            }
            0xF000 if !self.is_vrc2 => {
                match sub {
                    0 => self.irq.write_latch_lo(val),
                    1 => self.irq.write_latch_hi(val),
                    2 => self.irq.write_control(val),
                    _ => self.irq.write_ack(),
                }
                false
            }
            _ => false,
        }
    }

    pub fn step_cycles(&mut self, cpu_cycles: u32) {
        if !self.is_vrc2 {
            self.irq.step_cycles(cpu_cycles);
        }
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        !self.is_vrc2 && self.irq.pending
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let bank8_count = (prg_rom_len / (8 * 1024)).max(1);
        let second_last = bank8_count.saturating_sub(2);
        let last = bank8_count.saturating_sub(1);
        let sub = (page_4k & 1) * 4096;
        let bank = match page_4k {
            8 | 9 => {
                if self.prg_swap_mode {
                    second_last
                } else {
                    usize::from(self.prg_bank0)
                }
            }
            10 | 11 => usize::from(self.prg_bank1),
            12 | 13 => {
                if self.prg_swap_mode {
                    usize::from(self.prg_bank0)
                } else {
                    second_last
                }
            }
            _ => last,
        };
        PrgPageMapping::Rom(bank_offset(bank, 8 * 1024, prg_rom_len) + sub)
    }

    #[inline]
    pub fn chr_offset(&self, addr: u16, chr_len: usize) -> usize {
        let slot = usize::from((addr >> 10) & 7);
        let raw_bank = self.chr_banks[slot];
        let bank = if self.mapper_id == 22 {
            usize::from(raw_bank >> 1)
        } else {
            usize::from(raw_bank)
        };
        bank_offset(bank, 1024, chr_len) + usize::from(addr & 0x03FF)
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}

/// VRC6 expansion pulse channel.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Vrc6Pulse {
    mode: bool,
    duty: u8,
    volume: u8,
    period: u16,
    enabled: bool,
    divider: u16,
    duty_step: u8,
}

impl Vrc6Pulse {
    fn write(&mut self, reg: u16, val: u8) {
        match reg {
            0 => {
                self.mode = (val & 0x80) != 0;
                self.duty = (val >> 4) & 0x07;
                self.volume = val & 0x0F;
            }
            1 => {
                self.period = (self.period & 0x0F00) | u16::from(val);
            }
            2 => {
                self.period = (self.period & 0x00FF) | (u16::from(val & 0x0F) << 8);
                self.enabled = (val & 0x80) != 0;
                if !self.enabled {
                    self.duty_step = 15;
                }
            }
            _ => {}
        }
    }

    fn clock(&mut self, freq_shift: u8) {
        if !self.enabled {
            return;
        }
        if self.divider == 0 {
            self.divider = self.period >> freq_shift;
            self.duty_step = self.duty_step.wrapping_sub(1) & 0x0F;
        } else {
            self.divider -= 1;
        }
    }

    #[inline]
    fn output(&self) -> u8 {
        if !self.enabled {
            return 0;
        }
        if self.mode || self.duty_step <= self.duty {
            self.volume
        } else {
            0
        }
    }
}

/// VRC6 expansion sawtooth channel.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Vrc6Sawtooth {
    rate: u8,
    period: u16,
    enabled: bool,
    divider: u16,
    step: u8,
    accum: u8,
}

impl Vrc6Sawtooth {
    fn write(&mut self, reg: u16, val: u8) {
        match reg {
            0 => {
                self.rate = val & 0x3F;
            }
            1 => {
                self.period = (self.period & 0x0F00) | u16::from(val);
            }
            2 => {
                self.period = (self.period & 0x00FF) | (u16::from(val & 0x0F) << 8);
                self.enabled = (val & 0x80) != 0;
                if !self.enabled {
                    self.accum = 0;
                    self.step = 0;
                }
            }
            _ => {}
        }
    }

    fn clock(&mut self, freq_shift: u8) {
        if !self.enabled {
            return;
        }
        if self.divider == 0 {
            self.divider = self.period >> freq_shift;
            self.step += 1;
            if self.step >= 14 {
                self.step = 0;
                self.accum = 0;
            } else if (self.step & 1) == 0 {
                self.accum = self.accum.wrapping_add(self.rate);
            }
        } else {
            self.divider -= 1;
        }
    }

    #[inline]
    fn output(&self) -> u8 {
        if !self.enabled {
            0
        } else {
            self.accum >> 3
        }
    }
}

/// Konami VRC6 (Mapper 24 = VRC6a, Mapper 26 = VRC6b) with 3-ch expansion audio & IRQ.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Vrc6 {
    swap_a0_a1: bool,
    prg_16k: u8,
    prg_8k: u8,
    chr_regs: [u8; 8],
    ppu_mode: u8,
    prg_ram_enabled: bool,
    mirroring: Mirroring,
    irq: VrcIrq,
    audio_halt: bool,
    audio_freq_shift: u8,
    pulse1: Vrc6Pulse,
    pulse2: Vrc6Pulse,
    saw: Vrc6Sawtooth,
}

impl Vrc6 {
    pub fn new(header: &CartridgeHeader, swap_a0_a1: bool) -> Self {
        Self {
            swap_a0_a1,
            prg_16k: 0,
            prg_8k: 0,
            chr_regs: [0, 1, 2, 3, 4, 5, 6, 7],
            ppu_mode: 0,
            prg_ram_enabled: true,
            mirroring: header.mirroring,
            irq: VrcIrq::default(),
            audio_halt: false,
            audio_freq_shift: 0,
            pulse1: Vrc6Pulse::default(),
            pulse2: Vrc6Pulse::default(),
            saw: Vrc6Sawtooth::default(),
        }
    }

    #[inline]
    fn sub_reg(&self, addr: u16) -> u16 {
        let low = addr & 0x03;
        if self.swap_a0_a1 {
            ((low & 1) << 1) | ((low >> 1) & 1)
        } else {
            low
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        if addr < 0x8000 {
            return false;
        }
        let sub = self.sub_reg(addr);
        match addr & 0xF000 {
            0x8000 => {
                self.prg_16k = val & 0x0F;
                true
            }
            0x9000 => {
                if sub == 3 {
                    self.audio_halt = (val & 0x01) != 0;
                    self.audio_freq_shift = if (val & 0x04) != 0 {
                        8
                    } else if (val & 0x02) != 0 {
                        4
                    } else {
                        0
                    };
                } else {
                    self.pulse1.write(sub, val);
                }
                false
            }
            0xA000 => {
                self.pulse2.write(sub, val);
                false
            }
            0xB000 => {
                if sub == 3 {
                    self.ppu_mode = val;
                    self.prg_ram_enabled = (val & 0x80) != 0;
                    self.mirroring = match (val >> 2) & 0x03 {
                        0 => Mirroring::Vertical,
                        1 => Mirroring::Horizontal,
                        2 => Mirroring::SingleScreenLower,
                        _ => Mirroring::SingleScreenUpper,
                    };
                } else {
                    self.saw.write(sub, val);
                }
                false
            }
            0xC000 => {
                self.prg_8k = val & 0x1F;
                true
            }
            0xD000 => {
                self.chr_regs[usize::from(sub)] = val;
                false
            }
            0xE000 => {
                self.chr_regs[4 + usize::from(sub)] = val;
                false
            }
            0xF000 => {
                match sub {
                    0 => self.irq.write_latch_full(val),
                    1 => self.irq.write_control(val),
                    2 => self.irq.write_ack(),
                    _ => {}
                }
                false
            }
            _ => false,
        }
    }

    pub fn step_cycles(&mut self, cpu_cycles: u32) {
        self.irq.step_cycles(cpu_cycles);
        if !self.audio_halt {
            let shift = self.audio_freq_shift;
            for _ in 0..cpu_cycles {
                self.pulse1.clock(shift);
                self.pulse2.clock(shift);
                self.saw.clock(shift);
            }
        }
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.irq.pending
    }

    #[inline]
    pub fn prg_ram_enabled(&self) -> bool {
        self.prg_ram_enabled
    }

    #[inline]
    pub fn audio_sample(&self) -> f32 {
        let sum = u16::from(self.pulse1.output())
            + u16::from(self.pulse2.output())
            + u16::from(self.saw.output());
        // Max VRC6 sum is 15 + 15 + 31 = 61 -> linear scale matching NES expansion mix.
        (f32::from(sum) / 61.0) * 0.40
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        match page_4k {
            8..=11 => {
                let sub = (page_4k - 8) * 4096;
                PrgPageMapping::Rom(
                    bank_offset(usize::from(self.prg_16k), 16 * 1024, prg_rom_len) + sub,
                )
            }
            12 | 13 => {
                let sub = (page_4k & 1) * 4096;
                PrgPageMapping::Rom(
                    bank_offset(usize::from(self.prg_8k), 8 * 1024, prg_rom_len) + sub,
                )
            }
            _ => {
                let last8 = (prg_rom_len / (8 * 1024)).saturating_sub(1);
                let sub = (page_4k & 1) * 4096;
                PrgPageMapping::Rom(bank_offset(last8, 8 * 1024, prg_rom_len) + sub)
            }
        }
    }

    #[inline]
    pub fn chr_offset(&self, addr: u16, chr_len: usize) -> usize {
        let slot = usize::from((addr >> 10) & 7);
        let inner = usize::from(addr & 0x03FF);
        let mode = self.ppu_mode & 0x03;
        let a10_mask = (self.ppu_mode & 0x20) != 0;
        let bank = match mode {
            0 => usize::from(self.chr_regs[slot]),
            1 => {
                let r = usize::from(self.chr_regs[slot >> 1]);
                if a10_mask {
                    (r & !1) | (slot & 1)
                } else {
                    (r << 1) | (slot & 1)
                }
            }
            _ => {
                if slot < 4 {
                    usize::from(self.chr_regs[slot])
                } else {
                    let r = usize::from(self.chr_regs[4 + ((slot - 4) >> 1)]);
                    if a10_mask {
                        (r & !1) | (slot & 1)
                    } else {
                        (r << 1) | (slot & 1)
                    }
                }
            }
        };
        bank_offset(bank, 1024, chr_len) + inner
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}

/// Konami VRC7 (Mapper 85) with 6-channel FM expansion audio via `wasmulator-sound-opll`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Vrc7 {
    submapper_id: u8,
    prg_banks: [u8; 3],
    chr_banks: [u8; 8],
    mirroring: Mirroring,
    prg_ram_enabled: bool,
    audio_silence: bool,
    irq: VrcIrq,
    opll: Opll,
}

impl Vrc7 {
    pub fn new(header: &CartridgeHeader) -> Self {
        Self {
            submapper_id: header.submapper_id,
            prg_banks: [0, 1, 2],
            chr_banks: [0, 1, 2, 3, 4, 5, 6, 7],
            mirroring: header.mirroring,
            prg_ram_enabled: true,
            audio_silence: false,
            irq: VrcIrq::default(),
            opll: Opll::new(OpllVariant::Vrc7),
        }
    }

    #[inline]
    fn decode_hi_bit(&self, addr: u16) -> bool {
        match self.submapper_id {
            1 => (addr & 0x08) != 0, // VRC7b
            2 => (addr & 0x10) != 0, // VRC7a
            _ => (addr & 0x18) != 0, // Auto-detect both A3 & A4
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        if addr < 0x8000 {
            return false;
        }
        let hi = self.decode_hi_bit(addr);
        match addr & 0xF000 {
            0x8000 => {
                if hi {
                    self.prg_banks[1] = val & 0x3F;
                } else {
                    self.prg_banks[0] = val & 0x3F;
                }
                true
            }
            0x9000 => {
                if (addr & 0x0020) != 0 && hi {
                    // $9030: VRC7 OPLL data register write
                    self.opll.write_data(val);
                    false
                } else if hi {
                    // $9010: VRC7 OPLL address register latch
                    self.opll.write_address(val);
                    false
                } else {
                    self.prg_banks[2] = val & 0x3F;
                    true
                }
            }
            0xA000 => {
                self.chr_banks[usize::from(hi)] = val;
                false
            }
            0xB000 => {
                self.chr_banks[2 + usize::from(hi)] = val;
                false
            }
            0xC000 => {
                self.chr_banks[4 + usize::from(hi)] = val;
                false
            }
            0xD000 => {
                self.chr_banks[6 + usize::from(hi)] = val;
                false
            }
            0xE000 => {
                if hi {
                    self.irq.write_latch_full(val);
                } else {
                    self.mirroring = match val & 0x03 {
                        0 => Mirroring::Vertical,
                        1 => Mirroring::Horizontal,
                        2 => Mirroring::SingleScreenLower,
                        _ => Mirroring::SingleScreenUpper,
                    };
                    self.audio_silence = (val & 0x40) != 0;
                    self.prg_ram_enabled = (val & 0x80) != 0;
                    if self.audio_silence {
                        self.opll.reset();
                    }
                }
                false
            }
            0xF000 => {
                if hi {
                    self.irq.write_ack();
                } else {
                    self.irq.write_control(val);
                }
                false
            }
            _ => false,
        }
    }

    pub fn step_cycles(&mut self, cpu_cycles: u32) {
        self.irq.step_cycles(cpu_cycles);
        if !self.audio_silence {
            // VRC7 OPLL clock = 3.579545 MHz = 2 × NTSC CPU clock.
            self.opll.step_cycles(cpu_cycles.saturating_mul(2));
        }
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.irq.pending
    }

    #[inline]
    pub fn prg_ram_enabled(&self) -> bool {
        self.prg_ram_enabled
    }

    #[inline]
    pub fn audio_sample(&self) -> f32 {
        if self.audio_silence {
            0.0
        } else {
            self.opll.current_sample_f32() * 0.55
        }
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let bank8_count = (prg_rom_len / (8 * 1024)).max(1);
        let sub = (page_4k & 1) * 4096;
        let bank = match page_4k {
            8 | 9 => usize::from(self.prg_banks[0]),
            10 | 11 => usize::from(self.prg_banks[1]),
            12 | 13 => usize::from(self.prg_banks[2]),
            _ => bank8_count.saturating_sub(1),
        };
        PrgPageMapping::Rom(bank_offset(bank, 8 * 1024, prg_rom_len) + sub)
    }

    #[inline]
    pub fn chr_offset(&self, addr: u16, chr_len: usize) -> usize {
        let slot = usize::from((addr >> 10) & 7);
        bank_offset(usize::from(self.chr_banks[slot]), 1024, chr_len) + usize::from(addr & 0x03FF)
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}
