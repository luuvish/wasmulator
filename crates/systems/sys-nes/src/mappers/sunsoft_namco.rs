// SPDX-License-Identifier: MIT
//! Expansion-audio mappers with CPU-cycle IRQs:
//! - Mapper 69: Sunsoft FME-7 / Sunsoft 5B (8 KiB PRG/CHR banking, 16-bit IRQ, `sound-psg` audio)
//! - Mapper 19: Namco 163 (fine CHR/nametable banking, 15-bit IRQ, 1–8 ch wavetable audio)

use serde::{Deserialize, Serialize};
use wasmulator_sound_psg::{Psg, PsgVariant};

use crate::cartridge::{CartridgeHeader, Mirroring};
use crate::mappers::{bank_offset, PrgPageMapping};

/// Mapper 69: Sunsoft FME-7 / Sunsoft 5B with `wasmulator-sound-psg` (`PsgVariant::Sunsoft5B`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SunsoftFme7 {
    command: u8,
    chr_banks: [u8; 8],
    /// Bank 0 (`$6000..$7FFF` — bit 6 = RAM select, bit 7 = RAM enable) + Banks 1..3 (`$8000..$DFFF`).
    prg_banks: [u8; 4],
    mirroring: Mirroring,
    irq_enabled: bool,
    irq_counter_enabled: bool,
    irq_counter: u16,
    irq_pending: bool,
    psg: Psg,
}

impl SunsoftFme7 {
    pub fn new(header: &CartridgeHeader) -> Self {
        Self {
            command: 0,
            chr_banks: [0, 1, 2, 3, 4, 5, 6, 7],
            prg_banks: [0xC0, 0, 1, 2],
            mirroring: header.mirroring,
            irq_enabled: false,
            irq_counter_enabled: false,
            irq_counter: 0,
            irq_pending: false,
            psg: Psg::new(PsgVariant::Sunsoft5B),
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        match addr {
            0x8000..=0x9FFF => {
                self.command = val & 0x0F;
                false
            }
            0xA000..=0xBFFF => match self.command {
                0..=7 => {
                    self.chr_banks[usize::from(self.command)] = val;
                    false
                }
                8..=11 => {
                    self.prg_banks[usize::from(self.command - 8)] = val;
                    true
                }
                12 => {
                    self.mirroring = match val & 0x03 {
                        0 => Mirroring::Vertical,
                        1 => Mirroring::Horizontal,
                        2 => Mirroring::SingleScreenLower,
                        _ => Mirroring::SingleScreenUpper,
                    };
                    false
                }
                13 => {
                    self.irq_enabled = (val & 0x01) != 0;
                    self.irq_counter_enabled = (val & 0x80) != 0;
                    self.irq_pending = false;
                    false
                }
                14 => {
                    self.irq_counter = (self.irq_counter & 0xFF00) | u16::from(val);
                    false
                }
                15 => {
                    self.irq_counter = (self.irq_counter & 0x00FF) | (u16::from(val) << 8);
                    false
                }
                _ => false,
            },
            0xC000..=0xDFFF => {
                self.psg.write_address(val & 0x0F);
                false
            }
            0xE000..=0xFFFF => {
                self.psg.write_data(val);
                false
            }
            _ => false,
        }
    }

    pub fn step_cycles(&mut self, cpu_cycles: u32) {
        if self.irq_counter_enabled {
            let prev = self.irq_counter;
            let dec = cpu_cycles as u64;
            let next = (u64::from(prev)).wrapping_sub(dec);
            if dec > u64::from(prev) && self.irq_enabled {
                self.irq_pending = true;
            }
            self.irq_counter = (next & 0xFFFF) as u16;
        }
        self.psg.step_cycles(cpu_cycles);
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.irq_pending
    }

    /// Reads `$6000..=$7FFF` (can map either PRG-RAM or PRG-ROM depending on command 8 bits 6..7).
    pub fn read_6000(&self, addr: u16, prg_rom: &[u8], prg_ram: &[u8], open_bus: u8) -> u8 {
        let reg = self.prg_banks[0];
        let is_ram = (reg & 0x40) != 0;
        let bank = usize::from(reg & 0x3F);
        let inner = usize::from(addr & 0x1FFF);
        if is_ram {
            if (reg & 0x80) != 0 && !prg_ram.is_empty() {
                let off = bank_offset(bank, 8 * 1024, prg_ram.len()) + inner;
                prg_ram[off]
            } else {
                open_bus
            }
        } else {
            let off = bank_offset(bank, 8 * 1024, prg_rom.len()) + inner;
            prg_rom.get(off).copied().unwrap_or(open_bus)
        }
    }

    /// Writes `$6000..=$7FFF` when RAM mode and RAM enable are both set. Returns `true` if written.
    pub fn write_6000(&self, addr: u16, val: u8, prg_ram: &mut [u8]) -> bool {
        let reg = self.prg_banks[0];
        if (reg & 0xC0) == 0xC0 && !prg_ram.is_empty() {
            let bank = usize::from(reg & 0x3F);
            let off = bank_offset(bank, 8 * 1024, prg_ram.len()) + usize::from(addr & 0x1FFF);
            prg_ram[off] = val;
            true
        } else {
            false
        }
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let bank8_count = (prg_rom_len / (8 * 1024)).max(1);
        let sub = (page_4k & 1) * 4096;
        let bank = match page_4k {
            8 | 9 => usize::from(self.prg_banks[1] & 0x3F),
            10 | 11 => usize::from(self.prg_banks[2] & 0x3F),
            12 | 13 => usize::from(self.prg_banks[3] & 0x3F),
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
    pub fn audio_sample(&self) -> f32 {
        self.psg.sample_f32() * 0.45
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}

/// Mapper 19: Namco 163 (fine CHR/nametable banking, 15-bit CPU-cycle IRQ, 1–8 ch wavetable audio).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Namco163 {
    chr_banks: [u8; 8],
    nt_banks: [u8; 4],
    prg_banks: [u8; 3],
    sound_disable: bool,
    ciram_disable_lo: bool,
    ciram_disable_hi: bool,
    irq_counter: u16,
    irq_enabled: bool,
    irq_pending: bool,
    /// 128-byte internal wavetable & channel register RAM.
    sound_ram: Vec<u8>,
    sound_addr: u8,
    sound_auto_inc: bool,
    /// Active time-division multiplexing audio state.
    audio_cycle_accum: u8,
    audio_cur_channel: u8,
    channel_outputs: [f32; 8],
    mixed_audio: f32,
}

impl Namco163 {
    pub fn new(_header: &CartridgeHeader) -> Self {
        Self {
            chr_banks: [0, 1, 2, 3, 4, 5, 6, 7],
            nt_banks: [0xE0, 0xE1, 0xE0, 0xE1],
            prg_banks: [0, 1, 2],
            sound_disable: false,
            ciram_disable_lo: false,
            ciram_disable_hi: false,
            irq_counter: 0,
            irq_enabled: false,
            irq_pending: false,
            sound_ram: vec![0u8; 128],
            sound_addr: 0,
            sound_auto_inc: false,
            audio_cycle_accum: 0,
            audio_cur_channel: 7,
            channel_outputs: [0.0; 8],
            mixed_audio: 0.0,
        }
    }

    /// Reads Namco 163 registers (`$4800..=$5FFF`).
    pub fn cpu_read_ex(&mut self, addr: u16) -> Option<u8> {
        match addr {
            0x4800..=0x4FFF => {
                let val = self.sound_ram[usize::from(self.sound_addr & 0x7F)];
                if self.sound_auto_inc {
                    self.sound_addr = (self.sound_addr.wrapping_add(1)) & 0x7F;
                }
                Some(val)
            }
            0x5000..=0x57FF => Some((self.irq_counter & 0xFF) as u8),
            0x5800..=0x5FFF => {
                let hi = ((self.irq_counter >> 8) as u8) & 0x7F;
                Some(hi | if self.irq_enabled { 0x80 } else { 0 })
            }
            _ => None,
        }
    }

    /// Side-effect-free peek for `$4800..=$5FFF`.
    pub fn cpu_peek_ex(&self, addr: u16) -> Option<u8> {
        match addr {
            0x4800..=0x4FFF => Some(self.sound_ram[usize::from(self.sound_addr & 0x7F)]),
            0x5000..=0x57FF => Some((self.irq_counter & 0xFF) as u8),
            0x5800..=0x5FFF => {
                let hi = ((self.irq_counter >> 8) as u8) & 0x7F;
                Some(hi | if self.irq_enabled { 0x80 } else { 0 })
            }
            _ => None,
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        match addr {
            0x4800..=0x4FFF => {
                self.sound_ram[usize::from(self.sound_addr & 0x7F)] = val;
                if self.sound_auto_inc {
                    self.sound_addr = (self.sound_addr.wrapping_add(1)) & 0x7F;
                }
                false
            }
            0x5000..=0x57FF => {
                self.irq_counter = (self.irq_counter & 0x7F00) | u16::from(val);
                self.irq_pending = false;
                false
            }
            0x5800..=0x5FFF => {
                self.irq_counter = (self.irq_counter & 0x00FF) | (u16::from(val & 0x7F) << 8);
                self.irq_enabled = (val & 0x80) != 0;
                self.irq_pending = false;
                false
            }
            0x8000..=0xBFFF => {
                let slot = usize::from((addr - 0x8000) >> 11); // 0..=7
                self.chr_banks[slot] = val;
                false
            }
            0xC000..=0xDFFF => {
                let slot = usize::from((addr - 0xC000) >> 11); // 0..=3
                self.nt_banks[slot] = val;
                false
            }
            0xE000..=0xE7FF => {
                self.prg_banks[0] = val & 0x3F;
                self.sound_disable = (val & 0x40) != 0;
                true
            }
            0xE800..=0xEFFF => {
                self.prg_banks[1] = val & 0x3F;
                self.ciram_disable_lo = (val & 0x40) != 0;
                self.ciram_disable_hi = (val & 0x80) != 0;
                true
            }
            0xF000..=0xF7FF => {
                self.prg_banks[2] = val & 0x3F;
                true
            }
            0xF800..=0xFFFF => {
                self.sound_addr = val & 0x7F;
                self.sound_auto_inc = (val & 0x80) != 0;
                false
            }
            _ => false,
        }
    }

    pub fn step_cycles(&mut self, cpu_cycles: u32) {
        if self.irq_enabled && self.irq_counter < 0x7FFF {
            let next = u32::from(self.irq_counter).saturating_add(cpu_cycles);
            if next >= 0x7FFF {
                self.irq_counter = 0x7FFF;
                self.irq_pending = true;
            } else {
                self.irq_counter = next as u16;
            }
        }

        if self.sound_disable {
            self.mixed_audio = 0.0;
            return;
        }

        // Namco 163 clocks one active wavetable channel every 15 CPU cycles.
        let mut rem = cpu_cycles;
        while rem > 0 {
            let need = u32::from(15u8.saturating_sub(self.audio_cycle_accum));
            if rem < need {
                self.audio_cycle_accum += rem as u8;
                break;
            }
            rem -= need;
            self.audio_cycle_accum = 0;
            self.update_current_audio_channel();
        }
    }

    fn update_current_audio_channel(&mut self) {
        let num_channels = ((self.sound_ram[0x7F] >> 4) & 0x07) + 1; // 1..=8
        let first_ch = 8 - num_channels;
        if self.audio_cur_channel < first_ch || self.audio_cur_channel > 7 {
            self.audio_cur_channel = 7;
        }
        let ch = usize::from(self.audio_cur_channel);
        let base = 0x40 + ch * 8;

        let freq = u32::from(self.sound_ram[base])
            | (u32::from(self.sound_ram[base + 2]) << 8)
            | (u32::from(self.sound_ram[base + 4] & 0x03) << 16);
        let mut phase = u32::from(self.sound_ram[base + 1])
            | (u32::from(self.sound_ram[base + 3]) << 8)
            | (u32::from(self.sound_ram[base + 5]) << 16);
        let wave_len = 256u32 - u32::from(self.sound_ram[base + 4] & 0xFC);
        let wave_len_phase = wave_len << 16;

        phase = (phase + freq) % wave_len_phase.max(1);
        self.sound_ram[base + 1] = (phase & 0xFF) as u8;
        self.sound_ram[base + 3] = ((phase >> 8) & 0xFF) as u8;
        self.sound_ram[base + 5] = ((phase >> 16) & 0xFF) as u8;

        let wave_offset = u32::from(self.sound_ram[base + 6]);
        let sample_pos = (wave_offset + (phase >> 16)) & 0xFF;
        let byte = self.sound_ram[usize::from((sample_pos >> 1) as u8)];
        let nibble = if (sample_pos & 1) == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        };
        let vol = self.sound_ram[base + 7] & 0x0F;
        // Centered 4-bit wavetable sample (-8..+7) scaled by 4-bit volume.
        let centered = (i16::from(nibble) - 8) * i16::from(vol);
        self.channel_outputs[ch] = f32::from(centered) / 120.0;

        // Average across active channels to emulate hardware TDM smoothing.
        let mut sum = 0.0f32;
        for c in usize::from(first_ch)..8 {
            sum += self.channel_outputs[c];
        }
        self.mixed_audio = (sum / f32::from(num_channels)) * 0.45;

        if self.audio_cur_channel <= first_ch {
            self.audio_cur_channel = 7;
        } else {
            self.audio_cur_channel -= 1;
        }
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.irq_pending
    }

    #[inline]
    pub fn audio_sample(&self) -> f32 {
        self.mixed_audio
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

    /// Reads CHR pattern table (`$0000..=$1FFF`), routing `$E0..=$FF` to CIRAM unless disabled.
    pub fn read_chr(&self, addr: u16, chr_mem: &[u8], ciram: &[u8]) -> u8 {
        let slot = usize::from((addr >> 10) & 7);
        let inner = usize::from(addr & 0x03FF);
        let bank = self.chr_banks[slot];
        let ciram_disabled = if slot < 4 {
            self.ciram_disable_lo
        } else {
            self.ciram_disable_hi
        };
        if bank >= 0xE0 && !ciram_disabled {
            ciram[(usize::from(bank & 1) << 10) | inner]
        } else {
            let off = bank_offset(usize::from(bank), 1024, chr_mem.len()) + inner;
            chr_mem.get(off).copied().unwrap_or(0)
        }
    }

    /// Writes CHR pattern table (`$0000..=$1FFF`) when mapped to CIRAM or CHR-RAM.
    pub fn write_chr(
        &self,
        addr: u16,
        val: u8,
        chr_mem: &mut [u8],
        chr_is_ram: bool,
        ciram: &mut [u8],
    ) {
        let slot = usize::from((addr >> 10) & 7);
        let inner = usize::from(addr & 0x03FF);
        let bank = self.chr_banks[slot];
        let ciram_disabled = if slot < 4 {
            self.ciram_disable_lo
        } else {
            self.ciram_disable_hi
        };
        if bank >= 0xE0 && !ciram_disabled {
            ciram[(usize::from(bank & 1) << 10) | inner] = val;
        } else if chr_is_ram && !chr_mem.is_empty() {
            let off = bank_offset(usize::from(bank), 1024, chr_mem.len()) + inner;
            if let Some(cell) = chr_mem.get_mut(off) {
                *cell = val;
            }
        }
    }

    /// Reads nametable (`$2000..=$2FFF`): `$E0..=$FF` -> CIRAM, `< $E0` -> CHR-ROM.
    pub fn read_nametable(&self, addr: u16, chr_mem: &[u8], ciram: &[u8]) -> u8 {
        let slot = usize::from((addr >> 10) & 3);
        let inner = usize::from(addr & 0x03FF);
        let bank = self.nt_banks[slot];
        if bank >= 0xE0 {
            ciram[(usize::from(bank & 1) << 10) | inner]
        } else {
            let off = bank_offset(usize::from(bank), 1024, chr_mem.len()) + inner;
            chr_mem.get(off).copied().unwrap_or(0)
        }
    }

    /// Writes nametable (`$2000..=$2FFF`): writes to CIRAM when `$E0..=$FF`.
    pub fn write_nametable(&self, addr: u16, val: u8, ciram: &mut [u8]) {
        let slot = usize::from((addr >> 10) & 3);
        let inner = usize::from(addr & 0x03FF);
        let bank = self.nt_banks[slot];
        if bank >= 0xE0 {
            ciram[(usize::from(bank & 1) << 10) | inner] = val;
        }
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        match self.nt_banks.map(|b| b & 1) {
            [0, 1, 0, 1] => Mirroring::Vertical,
            [0, 0, 1, 1] => Mirroring::Horizontal,
            [0, 0, 0, 0] => Mirroring::SingleScreenLower,
            [1, 1, 1, 1] => Mirroring::SingleScreenUpper,
            _ => Mirroring::FourScreen,
        }
    }
}
