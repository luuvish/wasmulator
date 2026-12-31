// SPDX-License-Identifier: MIT
//! Capcom CPS-1 / CPS-2 24-bit Motorola 68000 Main Bus and 16-bit Zilog Z80 Sound Sub-Bus.
//!
//! Memory Maps:
//! - **68000**:
//!   - `$000000..$3FFFFF`: Unencrypted 68000 P-ROM (with zero-overhead CoW ROM cheat overlay)
//!   - `$400000..$40000F`: CPS-2 FRG registers (Object bank, offsets, dual Raster IRQs, layer priorities)
//!   - `$618000..$619FFF`: QSound Shared RAM (`4 KiB`, odd bytes)
//!   - `$660000..$661FFF`: Board NVRAM (`8 KiB` persistent)
//!   - `$708000..$70BFFF`: CPS-2 Banked Object RAM (`2×8 KiB` banks)
//!   - `$800000..$80001F`: CPS-1 Inputs (`P1/P2/System`) & DIP Switches `A/B/C`
//!   - `$800030..$80003F`: CPS-1 Coin control & 93C46 EEPROM bit-bang (`$800030` / `$800032`)
//!   - `$800100..$80013F`: CPS-A PPU registers
//!   - `$800140..$800175`: CPS-B PPU registers
//!   - `$800176..$80017F`: CPS-1 Kick harness (`LK/MK/HK`) + 3P/4P arcade inputs
//!   - `$800180..$80018F`: 68k↔Z80 Sound command latch (`$800180` cmd, `$800188` fade)
//!   - `$804000..$80404F`: CPS-2 Inputs (`P1/P2/Kick/P3/System+EEPROM DO/P4`), `$804040` EEPROM `CS/CLK/DI`
//!   - `$900000..$92FFFF`: `192 KiB` GFX RAM
//!   - `$F1C000..$F1C00F`: CPS-1 QSound EEPROM / auxiliary I/O mirror
//!   - `$FF0000..$FFFFFF`: `64 KiB` 68000 Work RAM
//! - **Z80**:
//!   - `$0000..$7FFF`: `32 KiB` fixed Z80 Sound ROM
//!   - `$8000..$BFFF`: `16 KiB` banked Z80 Sound ROM window
//!   - **CPS-1**: `$D000..$D7FF` `2 KiB` RAM, `$F000/$F001` YM2151, `$F002` OKI6295, `$F004` Z80 bank, `$F006` OKI bank, `$F008/$F00A` Sound latch
//!   - **CPS-1 QSound & CPS-2**: `$C000..$CFFF` `4 KiB` QSound Shared RAM, `$D000/$D001/$D002/$D003/$D007` QSound DSP & Z80 bank, `$F000..$FFFF` `4 KiB` Z80 RAM.

use alloc::boxed::Box;
use alloc::vec::Vec;
use wasmulator_core_api::{CheatEntry, CheatKind, CheatWidth};
use wasmulator_cpu_m68k::BusM68k;
use wasmulator_cpu_z80::BusZ80;
use wasmulator_runtime::{
    DirtyPageBitset, CPS_CHEAT_REGION_M68K_WRAM, CPS_CHEAT_REGION_Z80_RAM, PAGE_SHIFT, PAGE_SIZE,
};

use crate::audio::{CpsAudio, WrappingOkiRom};
use crate::eeprom::{CpsEeprom93C46, CPS_BOARD_NVRAM_BYTES};
use crate::input::CpsInput;
use crate::media::CpsRomSet;
use crate::ppu::{CpsPpu, CPS2_OBJ_BANK_BYTES, CPS2_OBJ_RAM_TOTAL_BYTES, CPS_GFX_RAM_BYTES};
use crate::profile::{CpsConfig, CpsEffectiveBoard};

/// Size of 68000 Work RAM (`64 KiB` at `$FF0000..$FFFFFF`).
pub const CPS_WRAM_BYTES: usize = 64 * 1024;
/// Size of Z80 Sound RAM (`4 KiB`: `$D000..$D7FF` 2 KiB on CPS-1, `$F000..$FFFF` 4 KiB on QSound/CPS-2).
pub const CPS_Z80_RAM_BYTES: usize = 4 * 1024;
/// Size of 68k↔Z80 QSound Shared RAM (`4 KiB`).
pub const CPS_QSOUND_RAM_BYTES: usize = 4 * 1024;

/// Total dirty-tracked `MAIN_RAM` byte span (`64 KiB WRAM + 192 KiB GFX + 16 KiB CPS-2 Obj = 272 KiB`).
pub const CPS_MAIN_RAM_TRACKED_BYTES: usize =
    CPS_WRAM_BYTES + CPS_GFX_RAM_BYTES + CPS2_OBJ_RAM_TOTAL_BYTES;
/// Total 4 KiB pages in `MAIN_RAM` (`68` pages).
pub const CPS_MAIN_RAM_PAGES: usize = CPS_MAIN_RAM_TRACKED_BYTES / PAGE_SIZE;

/// Base 4 KiB dirty-page index of 68k WRAM (`0..16`).
pub const DIRTY_PAGE_WRAM_BASE: usize = 0;
/// Base 4 KiB dirty-page index of GFX RAM (`16..64`).
pub const DIRTY_PAGE_GFX_BASE: usize = CPS_WRAM_BYTES / PAGE_SIZE;
/// Base 4 KiB dirty-page index of CPS-2 Object RAM (`64..68`).
pub const DIRTY_PAGE_OBJ_BASE: usize = DIRTY_PAGE_GFX_BASE + CPS_GFX_RAM_BYTES / PAGE_SIZE;

/// Concrete CPS-1 / CPS-2 memory & peripheral bus shared by Motorola 68000 and Zilog Z80.
pub struct CpsBus {
    pub board: CpsEffectiveBoard,
    pub rom: CpsRomSet,
    pub wram: Box<[u8; CPS_WRAM_BYTES]>,
    pub z80_ram: Box<[u8; CPS_Z80_RAM_BYTES]>,
    pub qsound_ram: Box<[u8; CPS_QSOUND_RAM_BYTES]>,
    pub ppu: CpsPpu,
    pub audio: CpsAudio,
    pub input: CpsInput,
    pub eeprom: CpsEeprom93C46,

    /// 68k→Z80 sound command latch (`$800180`/`$800181` -> Z80 `$F008`).
    pub sound_cmd: u8,
    /// 68k→Z80 secondary/fade latch (`$800188`/`$800189` -> Z80 `$F00A`).
    pub sound_fade: u8,
    /// Active 16 KiB Z80 ROM bank mapped at `$8000..$BFFF`.
    pub z80_rom_bank: u8,
    /// Z80 reset held flag (controlled by CPS-2/QSound register when toggled).
    pub z80_reset_held: bool,
    /// Pending one-shot Z80 reset strobe observed by [`crate::CpsMachine`].
    pub z80_reset_strobe: bool,
    /// Set by [`Z80BusView::read_irq_data`] when the Z80 acknowledges an INT cycle.
    pub z80_irq_acked: bool,

    /// 4 KiB Dirty-Page tracker over `MAIN_RAM` (`WRAM + GFX RAM + CPS-2 Obj RAM`).
    pub dirty_pages: DirtyPageBitset,

    /// Optional debugger memory access watch log (zero cost when `false`).
    pub track_mem_access: bool,
    pub step_mem_accesses: Vec<(u8, u32, u32, bool)>,
}

impl CpsBus {
    pub fn new(board: CpsEffectiveBoard, cfg: CpsConfig, rom: CpsRomSet) -> Self {
        let mut ppu = CpsPpu::new(board);
        ppu.cpsb_id = rom.meta.cpsb_id;
        let mut eeprom = CpsEeprom93C46::new();
        if let Some(init_eep) = rom.initial_eeprom.as_deref() {
            eeprom.load_persistent_bytes(init_eep);
        }
        Self {
            board,
            rom,
            wram: Box::new([0u8; CPS_WRAM_BYTES]),
            z80_ram: Box::new([0u8; CPS_Z80_RAM_BYTES]),
            qsound_ram: Box::new([0u8; CPS_QSOUND_RAM_BYTES]),
            ppu,
            audio: CpsAudio::new(board, cfg.qsound_echo),
            input: CpsInput::new(cfg),
            eeprom,
            sound_cmd: 0,
            sound_fade: 0,
            z80_rom_bank: 0,
            z80_reset_held: false,
            z80_reset_strobe: false,
            z80_irq_acked: false,
            dirty_pages: DirtyPageBitset::new(CPS_MAIN_RAM_PAGES),
            track_mem_access: false,
            step_mem_accesses: Vec::new(),
        }
    }

    pub fn reconfigure_board(&mut self, board: CpsEffectiveBoard) {
        self.board = board;
        self.ppu.board = board;
        self.audio.reconfigure_board(board);
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.wram.fill(0);
            self.z80_ram.fill(0);
            self.qsound_ram.fill(0);
        }
        self.ppu.reset(hard);
        self.ppu.cpsb_id = self.rom.meta.cpsb_id;
        self.audio.reset();
        self.input.reset();
        self.eeprom.reset_interface();
        self.sound_cmd = 0;
        self.sound_fade = 0;
        self.z80_rom_bank = 0;
        self.z80_reset_held = false;
        self.z80_reset_strobe = false;
        self.z80_irq_acked = false;
        self.dirty_pages.mark_all_dirty();
        self.step_mem_accesses.clear();
    }

    #[inline(always)]
    fn record_access(&mut self, cpu_id: u8, addr: u32, val: u32, is_write: bool) {
        if self.track_mem_access && self.step_mem_accesses.len() < 64 {
            self.step_mem_accesses.push((cpu_id, addr, val, is_write));
        }
    }

    /// Updates 68k->Z80 reset control line, pulsing `z80_reset_strobe` on any state edge.
    #[inline]
    pub fn set_z80_reset(&mut self, held: bool) {
        if held != self.z80_reset_held {
            self.z80_reset_held = held;
            self.z80_reset_strobe = true;
        }
    }

    /// Writes CPS-2 93C46 EEPROM control byte on EVEN `$804040` (high byte of word `$804040`):
    /// - bit 4 (`0x10`, word bit 12): `DI` (Data In)
    /// - bit 5 (`0x20`, word bit 13): `CLK` (Serial Clock)
    /// - bit 6 (`0x40`, word bit 14): `CS` (Chip Select)
    /// - bit 7 (`0x80`, word bit 15): Z80 reset control (active-HIGH: `1` = hold reset)
    #[inline]
    fn write_cps2_eeprom_ctrl(&mut self, val: u8) {
        let di = (val & 0x10) != 0;
        let clk = (val & 0x20) != 0;
        let cs = (val & 0x40) != 0;
        self.eeprom.write_pins(cs, clk, di);
        self.set_z80_reset((val & 0x80) != 0);
    }

    /// Writes CPS-1 QSound 93C46 EEPROM control byte on `$F1C006`/`$F1C007` (and `$800032`):
    /// - bit 0 (`0x01`): `DI` (Data In)
    /// - bit 1 (`0x02`): Z80 reset control (active-HIGH: `1` = hold reset)
    /// - bit 6 (`0x40`): `CLK` (Serial Clock)
    /// - bit 7 (`0x80`): `CS` (Chip Select)
    #[inline]
    fn write_qsound_eeprom_ctrl(&mut self, val: u8) {
        let di = (val & 0x01) != 0;
        let clk = (val & 0x40) != 0;
        let cs = (val & 0x80) != 0;
        self.eeprom.write_pins(cs, clk, di);
        self.set_z80_reset((val & 0x02) != 0);
    }

    /// Applies a single `CheatKind::RamWrite` entry decoded by `CpsCheatDecoder`
    /// (`region 0` = 68000 WRAM big-endian, `region 1` = Z80 Sound RAM).
    pub fn apply_ram_cheat_entry(&mut self, entry: &CheatEntry) {
        let CheatKind::RamWrite {
            region_id,
            addr,
            value,
            width,
            compare,
        } = entry.kind
        else {
            return;
        };

        match region_id {
            CPS_CHEAT_REGION_M68K_WRAM => {
                let off = (addr as usize) & (CPS_WRAM_BYTES - 1);
                let byte_len = width.byte_len();
                if off + byte_len > CPS_WRAM_BYTES {
                    return;
                }
                if let Some(expected) = compare {
                    let cur = match width {
                        CheatWidth::U8 => u32::from(self.wram[off]),
                        CheatWidth::U16 => {
                            u32::from(u16::from_be_bytes([self.wram[off], self.wram[off + 1]]))
                        }
                        CheatWidth::U32 => u32::from_be_bytes([
                            self.wram[off],
                            self.wram[off + 1],
                            self.wram[off + 2],
                            self.wram[off + 3],
                        ]),
                    };
                    if cur != expected {
                        return;
                    }
                }
                match width {
                    CheatWidth::U8 => {
                        self.wram[off] = value as u8;
                        self.dirty_pages
                            .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> PAGE_SHIFT));
                    }
                    CheatWidth::U16 => {
                        let [b0, b1] = (value as u16).to_be_bytes();
                        self.wram[off] = b0;
                        self.wram[off + 1] = b1;
                        self.dirty_pages
                            .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> PAGE_SHIFT));
                        self.dirty_pages
                            .mark_dirty(DIRTY_PAGE_WRAM_BASE + ((off + 1) >> PAGE_SHIFT));
                    }
                    CheatWidth::U32 => {
                        let bytes = value.to_be_bytes();
                        self.wram[off..off + 4].copy_from_slice(&bytes);
                        self.dirty_pages
                            .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> PAGE_SHIFT));
                        self.dirty_pages
                            .mark_dirty(DIRTY_PAGE_WRAM_BASE + ((off + 3) >> PAGE_SHIFT));
                    }
                }
            }
            CPS_CHEAT_REGION_Z80_RAM => {
                let off = (addr as usize) & (CPS_Z80_RAM_BYTES - 1);
                if let Some(expected) = compare {
                    if u32::from(self.z80_ram[off]) != (expected & 0xFF) {
                        return;
                    }
                }
                self.z80_ram[off] = value as u8;
            }
            _ => {}
        }
    }

    // ---- Internal 68000 MMIO helpers ----

    fn read_io_u8(&self, addr: u32) -> u8 {
        match addr {
            // CPS-1 standard inputs & DIP switches (`$800000..$80001F`)
            // Big-endian 68000 word `$800000` (`IN1`): EVEN `$800000` = P2, ODD `$800001` = P1.
            0x0080_0000 => self.input.read_p2_byte(),
            0x0080_0001 => self.input.read_p1_byte(),
            0x0080_0018 | 0x0080_0019 => self.input.read_system_byte(),
            0x0080_001A | 0x0080_001B => self.input.dip_a,
            0x0080_001C | 0x0080_001D => self.input.dip_b,
            0x0080_001E | 0x0080_001F => self.input.dip_c,
            0x0080_0030 | 0x0080_0031 => {
                if self.eeprom.read_do() {
                    0xFF
                } else {
                    0xFE
                }
            }

            // CPS-A PPU registers (`$800100..$80013F`)
            0x0080_0100..=0x0080_013F => {
                let w = self.ppu.read_cpsa_u16(addr - 0x0080_0100);
                if (addr & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }

            // CPS-B PPU registers (`$800140..$800175`)
            0x0080_0140..=0x0080_0175 => {
                let w = self.ppu.read_cpsb_u16(addr - 0x0080_0140);
                if (addr & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }

            // CPS-1 Kick harness & 3P/4P arcade inputs (`$800176..$80017F`)
            0x0080_0176 | 0x0080_0177 => self.input.read_kick_p1_p2_byte(),
            0x0080_0178 | 0x0080_0179 => self.input.read_p3_byte(),
            0x0080_017A | 0x0080_017B => self.input.read_p4_byte(),
            0x0080_017C | 0x0080_017D => self.input.read_kick_p3_p4_byte(),
            0x0080_017E | 0x0080_017F => self.input.read_cps2_aux_byte(self.eeprom.read_do()),

            // 68k↔Z80 sound command latch readback (`$800180..$80018F`)
            0x0080_0180..=0x0080_0187 => self.sound_cmd,
            0x0080_0188..=0x0080_018F => self.sound_fade,

            // CPS-2 inputs & EEPROM DO (`$804000..$80403F`):
            // - `$804000` (`IN0`): EVEN `$804000` = P2, ODD `$804001` = P1
            // - `$804010` (`IN1`): EVEN `$804010` = P2 kicks (or P4 in 4P), ODD `$804011` = P1 kicks (or P3 in 4P)
            // - `$804020` (`IN2`): EVEN `$804020` = EEPROM DO / Volume / Diag, ODD `$804021` = System (Coins/Starts)
            // - `$804030`: CPS-2 QSound digital volume / board config (`0xE021`)
            0x0080_4000 => self.input.read_p2_byte(),
            0x0080_4001 => self.input.read_p1_byte(),
            0x0080_4010 => self.input.read_cps2_in1_hi_byte(),
            0x0080_4011 => self.input.read_cps2_in1_lo_byte(),
            0x0080_4020 => self.input.read_cps2_aux_byte(self.eeprom.read_do()),
            0x0080_4021 => self.input.read_system_byte(),
            0x0080_4030 => 0xE0,
            0x0080_4031 => 0x21,
            0x0080_4032 | 0x0080_4033 => self.input.region.hardware_code(),

            // QSound EEPROM auxiliary readback (`$F1C000..$F1C00F`)
            0x00F1_C000..=0x00F1_C00F => self.input.read_cps2_aux_byte(self.eeprom.read_do()),

            _ => 0xFF,
        }
    }

    fn write_io_u8(&mut self, addr: u32, val: u8) {
        match addr {
            0x0080_0030 | 0x0080_0031 => {
                self.input.write_coin_control(val);
            }
            0x0080_0032 | 0x0080_0033 => {
                self.write_qsound_eeprom_ctrl(val);
            }
            0x0080_0100..=0x0080_013F => {
                let off = (addr - 0x0080_0100) & !1;
                let cur = self.ppu.read_cpsa_u16(off);
                let next = if (addr & 1) == 0 {
                    (u16::from(val) << 8) | (cur & 0x00FF)
                } else {
                    (cur & 0xFF00) | u16::from(val)
                };
                self.ppu.write_cpsa_u16(off, next);
            }
            0x0080_0140..=0x0080_0175 => {
                let off = (addr - 0x0080_0140) & !1;
                let cur = self.ppu.read_cpsb_u16(off);
                let next = if (addr & 1) == 0 {
                    (u16::from(val) << 8) | (cur & 0x00FF)
                } else {
                    (cur & 0xFF00) | u16::from(val)
                };
                self.ppu.write_cpsb_u16(off, next);
            }
            0x0080_0180..=0x0080_0187 => {
                self.sound_cmd = val;
            }
            0x0080_0188..=0x0080_018F => {
                self.sound_fade = val;
            }
            // CPS-2 EEPROM control on EVEN `$804040` ONLY!
            0x0080_4040 => {
                self.write_cps2_eeprom_ctrl(val);
            }
            // CPS-2 Coin counter / lockout on ODD `$804041` ONLY (never clobbers EEPROM!).
            0x0080_4041 => {
                self.input.write_coin_control(val);
            }
            // CPS-1.5 QSound EEPROM & Z80 reset (`$F1C006`/`$F1C007`).
            0x00F1_C006 | 0x00F1_C007 => {
                self.write_qsound_eeprom_ctrl(val);
            }
            _ => {}
        }
    }

    // ---- Z80 Bus Implementation Helpers ----

    #[inline]
    pub fn z80_read_mem(&mut self, addr: u16) -> u8 {
        let a = usize::from(addr);
        let val = match a {
            // `32 KiB` fixed Z80 Sound ROM (`$0000..$7FFF`)
            0x0000..=0x7FFF => {
                if self.rom.z80_rom.is_empty() {
                    0x76 // HALT if no sound ROM mounted
                } else {
                    self.rom.z80_rom[a % self.rom.z80_rom.len()]
                }
            }
            // `16 KiB` banked Z80 Sound ROM window (`$8000..$BFFF`):
            // On real CPS-1 / QSound / CPS-2 hardware, Bank 0 starts at ROM offset `0x8000`.
            0x8000..=0xBFFF => {
                if self.rom.z80_rom.is_empty() {
                    0x76
                } else {
                    let len = self.rom.z80_rom.len();
                    let bank_base = if len > 0x8000 {
                        0x8000 + usize::from(self.z80_rom_bank) * 0x4000
                    } else {
                        usize::from(self.z80_rom_bank) * 0x4000
                    };
                    self.rom.z80_rom[(bank_base + (a - 0x8000)) % len]
                }
            }
            _ if self.board.uses_qsound() => match a {
                // `4 KiB` QSound Shared RAM (`$C000..$CFFF`)
                0xC000..=0xCFFF => self.qsound_ram[a - 0xC000],
                // QSound DSP status (`$D007` -> `0x80` ready)
                0xD007 => self.audio.qsound.read_status(),
                // `4 KiB` Z80 Work RAM (`$F000..$FFFF`)
                0xF000..=0xFFFF => self.z80_ram[a - 0xF000],
                _ => 0xFF,
            },
            // CPS-1 Z80 address map
            _ => match a {
                // `2 KiB` Z80 Sound RAM (`$D000..$D7FF`, hardware mirrored at `$D800..$DFFF`)
                0xD000..=0xDFFF => self.z80_ram[(a - 0xD000) & 0x07FF],
                // YM2151 OPM status (`$F001`)
                0xF001 => self.audio.opm.read_status(),
                // OKI MSM6295 status (`$F002`: `0xF0 | active_mask`)
                0xF002 => self.audio.oki.read_status(),
                // 68k→Z80 sound command latch (`$F008`) & fade latch (`$F00A`)
                0xF008 => self.sound_cmd,
                0xF00A => self.sound_fade,
                _ => 0xFF,
            },
        };
        self.record_access(1, u32::from(addr), u32::from(val), false);
        val
    }

    #[inline]
    pub fn z80_write_mem(&mut self, addr: u16, val: u8) {
        self.record_access(1, u32::from(addr), u32::from(val), true);
        let a = usize::from(addr);
        if self.board.uses_qsound() {
            match a {
                0xC000..=0xCFFF => {
                    self.qsound_ram[a - 0xC000] = val;
                }
                0xD000 => self.audio.qsound.write_data_hi(val),
                0xD001 => self.audio.qsound.write_data_lo(val),
                0xD002 => self.audio.qsound.write_command(val),
                0xD003 => self.z80_rom_bank = val & 0x3F,
                0xF000..=0xFFFF => {
                    self.z80_ram[a - 0xF000] = val;
                }
                _ => {}
            }
        } else {
            match a {
                0xD000..=0xDFFF => {
                    self.z80_ram[(a - 0xD000) & 0x07FF] = val;
                }
                0xF000 => self.audio.opm.write_address(val),
                0xF001 => self.audio.opm.write_data(val),
                0xF002 => {
                    let mut rom_view = WrappingOkiRom(&self.rom.sample_rom);
                    self.audio.oki.write_command(val, &mut rom_view);
                }
                0xF004 => self.z80_rom_bank = val & 0x3F,
                0xF006 => self.audio.oki.set_bank(u32::from(val & 0x0F)),
                _ => {}
            }
        }
    }

    #[inline]
    pub fn z80_peek_mem(&self, addr: u16) -> u8 {
        let a = usize::from(addr);
        match a {
            0x0000..=0x7FFF => {
                if self.rom.z80_rom.is_empty() {
                    0x76
                } else {
                    self.rom.z80_rom[a % self.rom.z80_rom.len()]
                }
            }
            0x8000..=0xBFFF => {
                if self.rom.z80_rom.is_empty() {
                    0x76
                } else {
                    let len = self.rom.z80_rom.len();
                    let bank_base = if len > 0x8000 {
                        0x8000 + usize::from(self.z80_rom_bank) * 0x4000
                    } else {
                        usize::from(self.z80_rom_bank) * 0x4000
                    };
                    self.rom.z80_rom[(bank_base + (a - 0x8000)) % len]
                }
            }
            _ if self.board.uses_qsound() => match a {
                0xC000..=0xCFFF => self.qsound_ram[a - 0xC000],
                0xD007 => self.audio.qsound.read_status(),
                0xF000..=0xFFFF => self.z80_ram[a - 0xF000],
                _ => 0xFF,
            },
            _ => match a {
                0xD000..=0xDFFF => self.z80_ram[(a - 0xD000) & 0x07FF],
                0xF001 => self.audio.opm.read_status(),
                0xF002 => self.audio.oki.read_status(),
                0xF008 => self.sound_cmd,
                0xF00A => self.sound_fade,
                _ => 0xFF,
            },
        }
    }
}

impl BusM68k for CpsBus {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let val = match a {
            0x0000_0000..=0x003F_FFFF => self.rom.read_prog_u8(a),
            0x0040_0000..=0x0040_000F => {
                let w = self.ppu.read_frg_u16(a - 0x0040_0000);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x0061_8000..=0x0061_9FFF => {
                if (a & 1) == 0 {
                    0xFF
                } else {
                    let idx = ((a - 0x0061_8000) >> 1) as usize;
                    self.qsound_ram[idx & (CPS_QSOUND_RAM_BYTES - 1)]
                }
            }
            0x00F1_8000..=0x00F1_9FFF => {
                if (a & 1) == 0 {
                    0xFF
                } else {
                    let idx = ((a - 0x00F1_8000) >> 1) as usize;
                    self.qsound_ram[idx & (CPS_QSOUND_RAM_BYTES - 1)]
                }
            }
            0x0066_0000..=0x0066_1FFF => self
                .eeprom
                .read_nvram(((a - 0x0066_0000) as usize) & (CPS_BOARD_NVRAM_BYTES - 1)),
            0x0070_8000..=0x0070_BFFF => self.ppu.read_cps2_obj_u8((a - 0x0070_8000) as usize),
            0x0080_0000..=0x0080_404F | 0x00F1_C000..=0x00F1_C00F => self.read_io_u8(a),
            0x0090_0000..=0x0092_FFFF => self.ppu.read_gfx_u8((a - 0x0090_0000) as usize),
            0x00FF_0000..=0x00FF_FFFF => self.wram[(a as usize) & (CPS_WRAM_BYTES - 1)],
            _ => 0xFF,
        };
        self.record_access(0, a, u32::from(val), false);
        val
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFE;
        let val = match a {
            0x0000_0000..=0x003F_FFFF => self.rom.read_prog_u16(a),
            0x0040_0000..=0x0040_000E => self.ppu.read_frg_u16(a - 0x0040_0000),
            0x0061_8000..=0x0061_9FFE => {
                let idx = ((a - 0x0061_8000) >> 1) as usize;
                let lo = self.qsound_ram[idx & (CPS_QSOUND_RAM_BYTES - 1)];
                0xFF00 | u16::from(lo)
            }
            0x00F1_8000..=0x00F1_9FFE => {
                let idx = ((a - 0x00F1_8000) >> 1) as usize;
                let lo = self.qsound_ram[idx & (CPS_QSOUND_RAM_BYTES - 1)];
                0xFF00 | u16::from(lo)
            }
            0x0066_0000..=0x0066_1FFE => {
                let off = ((a - 0x0066_0000) as usize) & (CPS_BOARD_NVRAM_BYTES - 1);
                u16::from_be_bytes([self.eeprom.read_nvram(off), self.eeprom.read_nvram(off + 1)])
            }
            0x0070_8000..=0x0070_BFFE => {
                let off = (a - 0x0070_8000) as usize;
                u16::from_be_bytes([
                    self.ppu.read_cps2_obj_u8(off),
                    self.ppu.read_cps2_obj_u8(off + 1),
                ])
            }
            0x0080_0100..=0x0080_013E => self.ppu.read_cpsa_u16(a - 0x0080_0100),
            0x0080_0140..=0x0080_0174 => self.ppu.read_cpsb_u16(a - 0x0080_0140),
            0x0090_0000..=0x0092_FFFE => self.ppu.read_gfx_u16((a - 0x0090_0000) as usize),
            0x00FF_0000..=0x00FF_FFFE => {
                let off = (a as usize) & (CPS_WRAM_BYTES - 1);
                u16::from_be_bytes([self.wram[off], self.wram[off + 1]])
            }
            _ => {
                let hi = self.read_io_u8(a);
                let lo = self.read_io_u8(a.wrapping_add(1));
                u16::from_be_bytes([hi, lo])
            }
        };
        self.record_access(0, a, u32::from(val), false);
        val
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        self.record_access(0, a, u32::from(val), true);
        match a {
            0x0040_0000..=0x0040_000F => {
                let off = (a - 0x0040_0000) & !1;
                let cur = self.ppu.read_frg_u16(off);
                let next = if (a & 1) == 0 {
                    (u16::from(val) << 8) | (cur & 0x00FF)
                } else {
                    (cur & 0xFF00) | u16::from(val)
                };
                self.ppu.write_frg_u16(off, next);
            }
            // CPS-2 & CPS-1.5 QSound Shared RAM (`$618000..$619FFF`, `$F18000..$F19FFF`, odd bytes only;
            // even `$619FFE`/`$F19FFE` drives 68k->Z80 reset control).
            0x0061_9FFE | 0x00F1_9FFE => {
                self.set_z80_reset(val != 0);
            }
            0x0061_8000..=0x0061_9FFF => {
                if (a & 1) != 0 {
                    let idx = ((a - 0x0061_8000) >> 1) as usize;
                    self.qsound_ram[idx & (CPS_QSOUND_RAM_BYTES - 1)] = val;
                }
            }
            0x00F1_8000..=0x00F1_9FFF => {
                if (a & 1) != 0 {
                    let idx = ((a - 0x00F1_8000) >> 1) as usize;
                    self.qsound_ram[idx & (CPS_QSOUND_RAM_BYTES - 1)] = val;
                }
            }
            0x0066_0000..=0x0066_1FFF => {
                self.eeprom.write_nvram(
                    ((a - 0x0066_0000) as usize) & (CPS_BOARD_NVRAM_BYTES - 1),
                    val,
                );
            }
            0x0070_8000..=0x0070_BFFF => {
                let raw_off = (a - 0x0070_8000) as usize;
                let (bank, in_bank) = self.ppu.cps2_obj_bank_and_offset(raw_off);
                self.ppu.write_cps2_obj_u8(raw_off, val);
                let obj_page = (bank * CPS2_OBJ_BANK_BYTES + in_bank) >> PAGE_SHIFT;
                self.dirty_pages.mark_dirty(DIRTY_PAGE_OBJ_BASE + obj_page);
            }
            0x0080_0000..=0x0080_404F | 0x00F1_C000..=0x00F1_C00F => {
                self.write_io_u8(a, val);
            }
            0x0090_0000..=0x0092_FFFF => {
                let off = (a - 0x0090_0000) as usize;
                self.ppu.write_gfx_u8(off, val);
                self.dirty_pages
                    .mark_dirty(DIRTY_PAGE_GFX_BASE + (off >> PAGE_SHIFT));
            }
            0x00FF_0000..=0x00FF_FFFF => {
                let off = (a as usize) & (CPS_WRAM_BYTES - 1);
                self.wram[off] = val;
                self.dirty_pages
                    .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> PAGE_SHIFT));
            }
            _ => {}
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        let a = addr & 0x00FF_FFFE;
        self.record_access(0, a, u32::from(val), true);
        match a {
            0x0040_0000..=0x0040_000E => {
                self.ppu.write_frg_u16(a - 0x0040_0000, val);
            }
            0x0061_9FFE => {
                self.set_z80_reset((val >> 8) != 0);
                self.qsound_ram[CPS_QSOUND_RAM_BYTES - 1] = val as u8;
            }
            0x00F1_9FFE => {
                self.set_z80_reset((val >> 8) != 0);
                self.qsound_ram[CPS_QSOUND_RAM_BYTES - 1] = val as u8;
            }
            0x0061_8000..=0x0061_9FFC => {
                let idx = ((a - 0x0061_8000) >> 1) as usize;
                self.qsound_ram[idx & (CPS_QSOUND_RAM_BYTES - 1)] = val as u8;
            }
            0x00F1_8000..=0x00F1_9FFC => {
                let idx = ((a - 0x00F1_8000) >> 1) as usize;
                self.qsound_ram[idx & (CPS_QSOUND_RAM_BYTES - 1)] = val as u8;
            }
            0x0066_0000..=0x0066_1FFE => {
                let off = ((a - 0x0066_0000) as usize) & (CPS_BOARD_NVRAM_BYTES - 1);
                let [hi, lo] = val.to_be_bytes();
                self.eeprom.write_nvram(off, hi);
                self.eeprom.write_nvram(off + 1, lo);
            }
            0x0070_8000..=0x0070_BFFE => {
                let raw_off = (a - 0x0070_8000) as usize;
                let (bank, in_bank) = self.ppu.cps2_obj_bank_and_offset(raw_off);
                let [hi, lo] = val.to_be_bytes();
                self.ppu.write_cps2_obj_u8(raw_off, hi);
                self.ppu.write_cps2_obj_u8(raw_off + 1, lo);
                let obj_page = (bank * CPS2_OBJ_BANK_BYTES + in_bank) >> PAGE_SHIFT;
                self.dirty_pages.mark_dirty(DIRTY_PAGE_OBJ_BASE + obj_page);
            }
            0x0080_0100..=0x0080_013E => {
                self.ppu.write_cpsa_u16(a - 0x0080_0100, val);
            }
            0x0080_0140..=0x0080_0174 => {
                self.ppu.write_cpsb_u16(a - 0x0080_0140, val);
            }
            0x0080_0180..=0x0080_0186 => {
                self.sound_cmd = val as u8;
            }
            0x0080_0188..=0x0080_018E => {
                self.sound_fade = val as u8;
            }
            0x0080_4040 => {
                self.write_cps2_eeprom_ctrl((val >> 8) as u8);
                self.input.write_coin_control(val as u8);
            }
            0x0080_0032 | 0x00F1_C006 => {
                self.write_qsound_eeprom_ctrl(val as u8);
            }
            0x0090_0000..=0x0092_FFFE => {
                let off = (a - 0x0090_0000) as usize;
                self.ppu.write_gfx_u16(off, val);
                self.dirty_pages
                    .mark_dirty(DIRTY_PAGE_GFX_BASE + (off >> PAGE_SHIFT));
            }
            0x00FF_0000..=0x00FF_FFFE => {
                let off = (a as usize) & (CPS_WRAM_BYTES - 1);
                let [hi, lo] = val.to_be_bytes();
                self.wram[off] = hi;
                self.wram[off + 1] = lo;
                self.dirty_pages
                    .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> PAGE_SHIFT));
            }
            0x0080_0000..=0x0080_404E | 0x00F1_C000..=0x00F1_C00E => {
                let [hi, lo] = val.to_be_bytes();
                self.write_io_u8(a, hi);
                self.write_io_u8(a.wrapping_add(1), lo);
            }
            _ => {}
        }
    }

    #[inline]
    fn peek8(&self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        match a {
            0x0000_0000..=0x003F_FFFF => self.rom.read_prog_u8(a),
            0x0040_0000..=0x0040_000F => {
                let w = self.ppu.read_frg_u16(a - 0x0040_0000);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x0061_8000..=0x0061_9FFF => {
                if (a & 1) == 0 {
                    0xFF
                } else {
                    let idx = ((a - 0x0061_8000) >> 1) as usize;
                    self.qsound_ram[idx & (CPS_QSOUND_RAM_BYTES - 1)]
                }
            }
            0x00F1_8000..=0x00F1_9FFF => {
                if (a & 1) == 0 {
                    0xFF
                } else {
                    let idx = ((a - 0x00F1_8000) >> 1) as usize;
                    self.qsound_ram[idx & (CPS_QSOUND_RAM_BYTES - 1)]
                }
            }
            0x0066_0000..=0x0066_1FFF => self
                .eeprom
                .read_nvram(((a - 0x0066_0000) as usize) & (CPS_BOARD_NVRAM_BYTES - 1)),
            0x0070_8000..=0x0070_BFFF => self.ppu.read_cps2_obj_u8((a - 0x0070_8000) as usize),
            0x0080_0000..=0x0080_404F | 0x00F1_C000..=0x00F1_C00F => self.read_io_u8(a),
            0x0090_0000..=0x0092_FFFF => self.ppu.read_gfx_u8((a - 0x0090_0000) as usize),
            0x00FF_0000..=0x00FF_FFFF => self.wram[(a as usize) & (CPS_WRAM_BYTES - 1)],
            _ => 0xFF,
        }
    }

    #[inline]
    fn irq_level(&self) -> u8 {
        self.ppu.irq_level()
    }

    #[inline]
    fn ack_irq(&mut self, level: u8) -> Option<u8> {
        self.ppu.ack_irq(level);
        None // Autovectored (Level 2 = VBlank vector 26, Level 4 = CPS-2 Raster IRQ vector 28)
    }
}

/// Zero-overhead mutable Z80 sub-bus view over [`CpsBus`].
pub struct Z80BusView<'a> {
    pub bus: &'a mut CpsBus,
}

impl BusZ80 for Z80BusView<'_> {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        self.bus.z80_read_mem(addr)
    }

    #[inline]
    fn write_mem(&mut self, addr: u16, val: u8) {
        self.bus.z80_write_mem(addr, val);
    }

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        self.bus.z80_peek_mem(addr)
    }

    #[inline]
    fn read_io(&mut self, _port: u16) -> u8 {
        0xFF
    }

    #[inline]
    fn write_io(&mut self, _port: u16, _val: u8) {}

    #[inline]
    fn read_irq_data(&mut self) -> u8 {
        self.bus.z80_irq_acked = true;
        0xFF
    }
}

/// Zero-overhead read-only Z80 peek view for `DebugInspector::disassemble`.
pub struct Z80PeekBus<'a> {
    pub bus: &'a CpsBus,
}

impl BusZ80 for Z80PeekBus<'_> {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        self.bus.z80_peek_mem(addr)
    }

    #[inline]
    fn write_mem(&mut self, _addr: u16, _val: u8) {}

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        self.bus.z80_peek_mem(addr)
    }

    #[inline]
    fn read_io(&mut self, _port: u16) -> u8 {
        0xFF
    }

    #[inline]
    fn write_io(&mut self, _port: u16, _val: u8) {}
}
