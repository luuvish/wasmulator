// SPDX-License-Identifier: MIT
//! Mapper 5: Nintendo MMC5 (ExROM) — PRG/CHR banking, 1 KiB ExRAM (extended attributes),
//! vertical split screen, scanline IRQ, hardware 8×8 unsigned multiplier, and 2-pulse + PCM audio.

use serde::{Deserialize, Serialize};

use crate::cartridge::Mirroring;
use crate::mappers::{bank_offset, PrgPageMapping};

/// Standard NES length counter table shared with MMC5 pulse channels.
const LENGTH_TABLE: [u8; 32] = [
    10, 254, 20, 2, 40, 4, 80, 6, 160, 8, 60, 10, 14, 12, 26, 14, 12, 16, 24, 18, 48, 20, 96, 22,
    192, 24, 72, 26, 16, 28, 32, 30,
];

const DUTY_TABLE: [[u8; 8]; 4] = [
    [0, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 0, 0, 0],
    [1, 0, 0, 1, 1, 1, 1, 1],
];

/// Single MMC5 expansion pulse channel (identical to 2A03 pulse without sweep or low-period mute).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Mmc5Pulse {
    enabled: bool,
    duty: u8,
    duty_pos: u8,
    length_halt: bool,
    constant_vol: bool,
    volume: u8,
    env_start: bool,
    env_divider: u8,
    env_decay: u8,
    timer_period: u16,
    timer_counter: u16,
    length_counter: u8,
}

impl Mmc5Pulse {
    fn write_reg(&mut self, reg: u8, val: u8) {
        match reg & 3 {
            0 => {
                self.duty = (val >> 6) & 0x03;
                self.length_halt = (val & 0x20) != 0;
                self.constant_vol = (val & 0x10) != 0;
                self.volume = val & 0x0F;
            }
            1 => {} // No sweep unit on MMC5 pulse channels.
            2 => {
                self.timer_period = (self.timer_period & 0x0700) | u16::from(val);
            }
            3 => {
                self.timer_period = (self.timer_period & 0x00FF) | (u16::from(val & 0x07) << 8);
                if self.enabled {
                    self.length_counter = LENGTH_TABLE[usize::from(val >> 3)];
                }
                self.duty_pos = 0;
                self.env_start = true;
            }
            _ => {}
        }
    }

    fn set_enabled(&mut self, en: bool) {
        self.enabled = en;
        if !en {
            self.length_counter = 0;
        }
    }

    fn clock_timer(&mut self) {
        if self.timer_counter == 0 {
            self.timer_counter = self.timer_period;
            self.duty_pos = (self.duty_pos.wrapping_sub(1)) & 7;
        } else {
            self.timer_counter -= 1;
        }
    }

    fn clock_quarter_frame(&mut self) {
        // Envelope
        if self.env_start {
            self.env_start = false;
            self.env_decay = 15;
            self.env_divider = self.volume;
        } else if self.env_divider == 0 {
            self.env_divider = self.volume;
            if self.env_decay > 0 {
                self.env_decay -= 1;
            } else if self.length_halt {
                self.env_decay = 15;
            }
        } else {
            self.env_divider -= 1;
        }
        // MMC5 length counters clock at 120 Hz (handled on half-frame).
    }

    fn clock_length(&mut self) {
        if !self.length_halt && self.length_counter > 0 {
            self.length_counter -= 1;
        }
    }

    #[inline]
    fn output(&self) -> u8 {
        if !self.enabled || self.length_counter == 0 {
            return 0;
        }
        if DUTY_TABLE[usize::from(self.duty)][usize::from(self.duty_pos)] == 0 {
            return 0;
        }
        if self.constant_vol {
            self.volume
        } else {
            self.env_decay
        }
    }
}

/// Complete MMC5 (Mapper 5 / ExROM) implementation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mmc5 {
    // PRG / CHR configuration
    prg_mode: u8,
    chr_mode: u8,
    prg_ram_protect1: u8,
    prg_ram_protect2: u8,
    exram_mode: u8,
    nt_mapping: u8,
    fill_tile: u8,
    fill_attr: u8,
    /// `$5113..=$5117`
    prg_regs: [u8; 5],
    /// `$5120..=$512B` (10-bit values incorporating `$5130` upper bits)
    chr_regs: [u16; 12],
    chr_upper_bits: u8,
    last_chr_write_b: bool,

    // Vertical split screen (`$5200..=$5202`)
    split_mode: u8,
    split_scroll: u8,
    split_bank: u8,

    // Scanline IRQ (`$5203..=$5204`)
    irq_target_scanline: u8,
    irq_enabled: bool,
    irq_pending: bool,
    in_frame: bool,
    scanline_counter: u8,

    // Hardware 8x8 unsigned multiplier (`$5205..=$5206`)
    mul_a: u8,
    mul_b: u8,

    // 1 KiB internal ExRAM (`$5C00..=$5FFF`)
    exram: Vec<u8>,

    // Expansion audio (`$5000..=$5015`)
    pulse1: Mmc5Pulse,
    pulse2: Mmc5Pulse,
    pcm_mode_read: bool,
    pcm_irq_enable: bool,
    pcm_irq_pending: bool,
    pcm_dac: u8,
    audio_half_cycle: bool,
    audio_frame_accum: u16,
    audio_frame_half: bool,
}

impl Default for Mmc5 {
    fn default() -> Self {
        Self::new()
    }
}

impl Mmc5 {
    pub fn new() -> Self {
        Self {
            prg_mode: 3,
            chr_mode: 0,
            prg_ram_protect1: 0,
            prg_ram_protect2: 0,
            exram_mode: 0,
            nt_mapping: 0,
            fill_tile: 0,
            fill_attr: 0,
            // Power-on: $5117 = $FF (last 8 KiB PRG-ROM bank at $E000..$FFFF).
            prg_regs: [0, 0x80, 0x80, 0x80, 0xFF],
            chr_regs: [0; 12],
            chr_upper_bits: 0,
            last_chr_write_b: false,
            split_mode: 0,
            split_scroll: 0,
            split_bank: 0,
            irq_target_scanline: 0,
            irq_enabled: false,
            irq_pending: false,
            in_frame: false,
            scanline_counter: 0,
            mul_a: 0xFF,
            mul_b: 0xFF,
            exram: vec![0u8; 1024],
            pulse1: Mmc5Pulse::default(),
            pulse2: Mmc5Pulse::default(),
            pcm_mode_read: false,
            pcm_irq_enable: false,
            pcm_irq_pending: false,
            pcm_dac: 0,
            audio_half_cycle: false,
            audio_frame_accum: 0,
            audio_frame_half: false,
        }
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        (self.irq_enabled && self.irq_pending) || (self.pcm_irq_enable && self.pcm_irq_pending)
    }

    #[inline]
    pub fn prg_ram_writable(&self) -> bool {
        self.prg_ram_protect1 == 0x02 && self.prg_ram_protect2 == 0x01
    }

    #[inline]
    pub fn exram_mode(&self) -> u8 {
        self.exram_mode
    }

    #[inline]
    pub fn exram(&self) -> &[u8] {
        &self.exram
    }

    #[inline]
    pub fn split_config(&self) -> (bool, bool, u8, u8, u8) {
        let enabled = (self.split_mode & 0x80) != 0 && self.exram_mode <= 1;
        let right_side = (self.split_mode & 0x40) != 0;
        let threshold = self.split_mode & 0x1F;
        (
            enabled,
            right_side,
            threshold,
            self.split_scroll,
            self.split_bank,
        )
    }

    /// Reads an MMC5 register or ExRAM in `$5000..=$5FFF` (with side effects like `$5204` IRQ ack).
    pub fn cpu_read_ex(&mut self, addr: u16, open_bus: u8) -> Option<u8> {
        match addr {
            0x5010 => {
                let mut v = if self.pcm_mode_read { 0x01 } else { 0x00 };
                if self.pcm_irq_pending && self.pcm_irq_enable {
                    v |= 0x80;
                }
                self.pcm_irq_pending = false;
                Some(v)
            }
            0x5015 => {
                let mut v = 0u8;
                if self.pulse1.length_counter > 0 {
                    v |= 0x01;
                }
                if self.pulse2.length_counter > 0 {
                    v |= 0x02;
                }
                Some(v)
            }
            0x5204 => {
                let mut v = 0u8;
                if self.irq_pending {
                    v |= 0x80;
                }
                if self.in_frame {
                    v |= 0x40;
                }
                self.irq_pending = false;
                Some(v)
            }
            0x5205 => {
                let prod = u16::from(self.mul_a) * u16::from(self.mul_b);
                Some((prod & 0x00FF) as u8)
            }
            0x5206 => {
                let prod = u16::from(self.mul_a) * u16::from(self.mul_b);
                Some((prod >> 8) as u8)
            }
            0x5C00..=0x5FFF => {
                if self.exram_mode >= 2 {
                    Some(self.exram[usize::from(addr & 0x03FF)])
                } else {
                    Some(open_bus)
                }
            }
            _ => None,
        }
    }

    /// Side-effect-free peek for debugger/disassembler in `$5000..=$5FFF`.
    pub fn cpu_peek_ex(&self, addr: u16) -> Option<u8> {
        match addr {
            0x5015 => {
                let mut v = 0u8;
                if self.pulse1.length_counter > 0 {
                    v |= 0x01;
                }
                if self.pulse2.length_counter > 0 {
                    v |= 0x02;
                }
                Some(v)
            }
            0x5204 => {
                let mut v = 0u8;
                if self.irq_pending {
                    v |= 0x80;
                }
                if self.in_frame {
                    v |= 0x40;
                }
                Some(v)
            }
            0x5205 => Some(((u16::from(self.mul_a) * u16::from(self.mul_b)) & 0xFF) as u8),
            0x5206 => Some(((u16::from(self.mul_a) * u16::from(self.mul_b)) >> 8) as u8),
            0x5C00..=0x5FFF => Some(self.exram[usize::from(addr & 0x03FF)]),
            _ => None,
        }
    }

    /// Writes MMC5 registers (`$5000..=$5FFF`). Returns `true` if PRG mappings changed.
    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        match addr {
            0x5000..=0x5003 => {
                self.pulse1.write_reg((addr & 3) as u8, val);
                false
            }
            0x5004..=0x5007 => {
                self.pulse2.write_reg((addr & 3) as u8, val);
                false
            }
            0x5010 => {
                self.pcm_mode_read = (val & 0x01) != 0;
                self.pcm_irq_enable = (val & 0x80) != 0;
                false
            }
            0x5011 => {
                if !self.pcm_mode_read {
                    if val == 0 {
                        self.pcm_irq_pending = true;
                    } else {
                        self.pcm_dac = val;
                    }
                }
                false
            }
            0x5015 => {
                self.pulse1.set_enabled((val & 0x01) != 0);
                self.pulse2.set_enabled((val & 0x02) != 0);
                false
            }
            0x5100 => {
                self.prg_mode = val & 0x03;
                true
            }
            0x5101 => {
                self.chr_mode = val & 0x03;
                false
            }
            0x5102 => {
                self.prg_ram_protect1 = val & 0x03;
                false
            }
            0x5103 => {
                self.prg_ram_protect2 = val & 0x03;
                false
            }
            0x5104 => {
                self.exram_mode = val & 0x03;
                false
            }
            0x5105 => {
                self.nt_mapping = val;
                false
            }
            0x5106 => {
                self.fill_tile = val;
                false
            }
            0x5107 => {
                self.fill_attr = val & 0x03;
                false
            }
            0x5113..=0x5117 => {
                self.prg_regs[usize::from(addr - 0x5113)] = val;
                true
            }
            0x5120..=0x512B => {
                let idx = usize::from(addr - 0x5120);
                self.chr_regs[idx] = u16::from(val) | (u16::from(self.chr_upper_bits & 0x03) << 8);
                self.last_chr_write_b = idx >= 8;
                false
            }
            0x5130 => {
                self.chr_upper_bits = val & 0x03;
                false
            }
            0x5200 => {
                self.split_mode = val;
                false
            }
            0x5201 => {
                self.split_scroll = val;
                false
            }
            0x5202 => {
                self.split_bank = val;
                false
            }
            0x5203 => {
                self.irq_target_scanline = val;
                false
            }
            0x5204 => {
                self.irq_enabled = (val & 0x80) != 0;
                false
            }
            0x5205 => {
                self.mul_a = val;
                false
            }
            0x5206 => {
                self.mul_b = val;
                false
            }
            0x5C00..=0x5FFF => {
                // Mode 3 = read-only ExRAM; Modes 0/1/2 allow writes (modes 0/1 write 0 if not rendering
                // on strict hardware, though allowing direct writes during rendering/init is standard).
                if self.exram_mode != 3 {
                    self.exram[usize::from(addr & 0x03FF)] = val;
                }
                false
            }
            _ => false,
        }
    }

    /// Maps `$6000..=$7FFF` into cartridge PRG-RAM via `$5113`.
    #[inline]
    pub fn prg_ram_offset_6000(&self, addr: u16, prg_ram_len: usize) -> usize {
        let bank = usize::from(self.prg_regs[0] & 0x07);
        bank_offset(bank, 8 * 1024, prg_ram_len) + usize::from(addr & 0x1FFF)
    }

    /// Resolves a `$8000..=$FFFF` 4 KiB page (`8..=15`) to PRG-ROM or PRG-RAM.
    pub fn prg_page_mapping(
        &self,
        page_4k: usize,
        prg_rom_len: usize,
        prg_ram_len: usize,
    ) -> PrgPageMapping {
        match self.prg_mode {
            0 => {
                // Single 32 KiB ROM bank from $5117 (bits 2..7).
                let bank32 = usize::from((self.prg_regs[4] & 0x7C) >> 2);
                let sub = (page_4k - 8) * 4096;
                PrgPageMapping::Rom(bank_offset(bank32, 32 * 1024, prg_rom_len) + sub)
            }
            1 => {
                // Two 16 KiB banks: $8000..$BFFF ($5115, RAM or ROM), $C000..$FFFF ($5117, ROM).
                let sub = (page_4k & 3) * 4096;
                if page_4k < 12 {
                    let reg = self.prg_regs[2];
                    let bank16 = usize::from((reg & 0x7E) >> 1);
                    if (reg & 0x80) != 0 {
                        PrgPageMapping::Rom(bank_offset(bank16, 16 * 1024, prg_rom_len) + sub)
                    } else {
                        PrgPageMapping::Ram(bank_offset(bank16, 16 * 1024, prg_ram_len) + sub)
                    }
                } else {
                    let bank16 = usize::from((self.prg_regs[4] & 0x7E) >> 1);
                    PrgPageMapping::Rom(bank_offset(bank16, 16 * 1024, prg_rom_len) + sub)
                }
            }
            2 => {
                // $8000..$BFFF = 16 KiB ($5115), $C000..$DFFF = 8 KiB ($5116), $E000..$FFFF = 8 KiB ROM ($5117).
                if page_4k < 12 {
                    let reg = self.prg_regs[2];
                    let bank16 = usize::from((reg & 0x7E) >> 1);
                    let sub = (page_4k & 3) * 4096;
                    if (reg & 0x80) != 0 {
                        PrgPageMapping::Rom(bank_offset(bank16, 16 * 1024, prg_rom_len) + sub)
                    } else {
                        PrgPageMapping::Ram(bank_offset(bank16, 16 * 1024, prg_ram_len) + sub)
                    }
                } else if page_4k < 14 {
                    let reg = self.prg_regs[3];
                    let bank8 = usize::from(reg & 0x7F);
                    let sub = (page_4k & 1) * 4096;
                    if (reg & 0x80) != 0 {
                        PrgPageMapping::Rom(bank_offset(bank8, 8 * 1024, prg_rom_len) + sub)
                    } else {
                        PrgPageMapping::Ram(bank_offset(bank8, 8 * 1024, prg_ram_len) + sub)
                    }
                } else {
                    let bank8 = usize::from(self.prg_regs[4] & 0x7F);
                    let sub = (page_4k & 1) * 4096;
                    PrgPageMapping::Rom(bank_offset(bank8, 8 * 1024, prg_rom_len) + sub)
                }
            }
            _ => {
                // Mode 3: Four 8 KiB banks ($5114, $5115, $5116 RAM/ROM; $5117 ROM).
                let slot = (page_4k - 8) >> 1; // 0..=3
                let sub = (page_4k & 1) * 4096;
                let reg = self.prg_regs[1 + slot];
                let bank8 = usize::from(reg & 0x7F);
                if slot == 3 || (reg & 0x80) != 0 {
                    PrgPageMapping::Rom(bank_offset(bank8, 8 * 1024, prg_rom_len) + sub)
                } else {
                    PrgPageMapping::Ram(bank_offset(bank8, 8 * 1024, prg_ram_len) + sub)
                }
            }
        }
    }

    /// Resolves CHR offset using either Set A (sprites / 8×8 default) or Set B (BG in 8×16 sprite mode).
    pub fn chr_offset(&self, addr: u16, chr_len: usize, use_bg_set: bool) -> usize {
        if use_bg_set {
            // Set B ($5128..$512B), mirrored across both $0000 and $1000 halves.
            let a = usize::from(addr & 0x0FFF);
            match self.chr_mode {
                0 => {
                    bank_offset(usize::from(self.chr_regs[11]), 8 * 1024, chr_len)
                        + usize::from(addr & 0x1FFF)
                }
                1 => bank_offset(usize::from(self.chr_regs[11]), 4 * 1024, chr_len) + a,
                2 => {
                    let reg = if (addr & 0x0800) == 0 {
                        self.chr_regs[9]
                    } else {
                        self.chr_regs[11]
                    };
                    bank_offset(usize::from(reg), 2 * 1024, chr_len) + (a & 0x07FF)
                }
                _ => {
                    let idx = 8 + ((a >> 10) & 3);
                    bank_offset(usize::from(self.chr_regs[idx]), 1024, chr_len) + (a & 0x03FF)
                }
            }
        } else {
            // Set A ($5120..$5127).
            match self.chr_mode {
                0 => {
                    bank_offset(usize::from(self.chr_regs[7]), 8 * 1024, chr_len)
                        + usize::from(addr & 0x1FFF)
                }
                1 => {
                    let reg = if addr < 0x1000 {
                        self.chr_regs[3]
                    } else {
                        self.chr_regs[7]
                    };
                    bank_offset(usize::from(reg), 4 * 1024, chr_len) + usize::from(addr & 0x0FFF)
                }
                2 => {
                    let slot = usize::from((addr >> 11) & 3);
                    let reg = self.chr_regs[slot * 2 + 1];
                    bank_offset(usize::from(reg), 2 * 1024, chr_len) + usize::from(addr & 0x07FF)
                }
                _ => {
                    let slot = usize::from((addr >> 10) & 7);
                    bank_offset(usize::from(self.chr_regs[slot]), 1024, chr_len)
                        + usize::from(addr & 0x03FF)
                }
            }
        }
    }

    /// Resolves a 4 KiB CHR bank directly (used by ExRAM Mode 1 Extended Attributes & Split Screen).
    #[inline]
    pub fn chr_offset_4k_bank(&self, bank_4k: u16, addr_in_4k: u16, chr_len: usize) -> usize {
        bank_offset(usize::from(bank_4k), 4 * 1024, chr_len) + usize::from(addr_in_4k & 0x0FFF)
    }

    /// Reads an MMC5 Extended Attribute entry for tile offset `nt_offset` (`0..960`).
    /// Returns `(bank_4k_10bit, palette_2bit)`.
    #[inline]
    pub fn read_extended_attr(&self, nt_offset: usize) -> (u16, u8) {
        let entry = self.exram[nt_offset & 0x03FF];
        let bank_4k = u16::from(entry & 0x3F) | (u16::from(self.chr_upper_bits & 0x03) << 6);
        let palette = (entry >> 6) & 0x03;
        (bank_4k, palette)
    }

    /// Reads a nametable or attribute byte according to `$5105` (CIRAM A, CIRAM B, ExRAM, or Fill Mode).
    pub fn read_nametable(&self, addr: u16, ciram: &[u8]) -> u8 {
        let quad = usize::from((addr >> 10) & 3);
        let mode = (self.nt_mapping >> (quad * 2)) & 0x03;
        let inner = usize::from(addr & 0x03FF);
        match mode {
            0 => ciram[inner],
            1 => ciram[0x0400 | inner],
            2 => {
                if self.exram_mode <= 1 {
                    self.exram[inner]
                } else {
                    0
                }
            }
            _ => {
                // Mode 3: Fill mode
                if inner < 960 {
                    self.fill_tile
                } else {
                    let a = self.fill_attr & 0x03;
                    a | (a << 2) | (a << 4) | (a << 6)
                }
            }
        }
    }

    /// Writes a nametable or attribute byte according to `$5105`.
    pub fn write_nametable(&mut self, addr: u16, val: u8, ciram: &mut [u8]) {
        let quad = usize::from((addr >> 10) & 3);
        let mode = (self.nt_mapping >> (quad * 2)) & 0x03;
        let inner = usize::from(addr & 0x03FF);
        match mode {
            0 => ciram[inner] = val,
            1 => ciram[0x0400 | inner] = val,
            2 if self.exram_mode <= 1 => {
                self.exram[inner] = val;
            }
            _ => {} // Fill mode or CPU-only ExRAM ignores nametable writes.
        }
    }

    /// Called by the PPU at the start of each scanline when rendering is enabled or disabled.
    pub fn notify_scanline(&mut self, scanline: u16, rendering_enabled: bool) {
        if !rendering_enabled || scanline >= 240 {
            self.in_frame = false;
            self.scanline_counter = 0;
            return;
        }
        if !self.in_frame {
            self.in_frame = true;
            self.scanline_counter = 0;
            self.irq_pending = false;
        } else {
            self.scanline_counter = self.scanline_counter.wrapping_add(1);
            if self.irq_target_scanline != 0 && self.scanline_counter == self.irq_target_scanline {
                self.irq_pending = true;
            }
        }
    }

    /// Clocks MMC5 expansion audio by `cpu_cycles` cycles.
    pub fn step_audio(&mut self, cpu_cycles: u32) {
        for _ in 0..cpu_cycles {
            self.audio_half_cycle = !self.audio_half_cycle;
            if self.audio_half_cycle {
                self.pulse1.clock_timer();
                self.pulse2.clock_timer();
            }
            self.audio_frame_accum += 1;
            if self.audio_frame_accum >= 7457 {
                self.audio_frame_accum = 0;
                self.pulse1.clock_quarter_frame();
                self.pulse2.clock_quarter_frame();
                self.audio_frame_half = !self.audio_frame_half;
                if self.audio_frame_half {
                    self.pulse1.clock_length();
                    self.pulse2.clock_length();
                }
            }
        }
    }

    /// Returns mixed normalized MMC5 expansion audio output.
    #[inline]
    pub fn audio_sample(&self) -> f32 {
        let p_sum = self.pulse1.output() + self.pulse2.output();
        let pulse_out = if p_sum == 0 {
            0.0
        } else {
            95.52 / (8128.0 / f32::from(p_sum) + 100.0)
        };
        let pcm_out = (f32::from(self.pcm_dac) / 255.0) * 0.25;
        pulse_out + pcm_out
    }

    #[inline]
    pub fn last_chr_write_b(&self) -> bool {
        self.last_chr_write_b
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        match self.nt_mapping {
            0x44 => Mirroring::Vertical,
            0x50 => Mirroring::Horizontal,
            0x00 => Mirroring::SingleScreenLower,
            0x55 => Mirroring::SingleScreenUpper,
            _ => Mirroring::FourScreen,
        }
    }
}
