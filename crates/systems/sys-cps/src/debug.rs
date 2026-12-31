// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`CpsMachine`]:
//! - Dual-CPU inspection: `cpu_id = 0` Motorola 68000 (`D0..D7`, `A0..A7`, `USP`, `SSP`, `PC`,
//!   `SR`, `IRD`, `IRC`) + `cpu_id = 1` Zilog Z80 Sound Sub-CPU
//! - Disassembly via `wasmulator_cpu_m68k::disassemble_at` and `wasmulator_cpu_z80::disassemble_at`
//! - 8 inspectable memory regions (`region_id = 0` `WRAM_68K` & `region_id = 1` `Z80_RAM`
//!   aligned 1:1 with `CpsCheatDecoder` & Web RAM Search)
//! - Structured [`VideoDebugSnapshot`] exposing palette pages, GFX tile atlas, active hardware
//!   sprite OAM summary, Scroll 1/2/3/Objects/Starfield layers, and PPU/YM2151/OKI6295/QSound/EEPROM telemetry
//! - Execute & memory read/write breakpoints for both 68000 and Z80.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_m68k::{disassemble_at as disassemble_m68k, BusM68k, CpuM68k};
use wasmulator_cpu_z80::{disassemble_at as disassemble_z80, CpuZ80, InterruptMode};
use wasmulator_runtime::PAGE_SHIFT;

use crate::bus::{
    Z80PeekBus, CPS_QSOUND_RAM_BYTES, CPS_WRAM_BYTES, CPS_Z80_RAM_BYTES, DIRTY_PAGE_GFX_BASE,
    DIRTY_PAGE_OBJ_BASE, DIRTY_PAGE_WRAM_BASE,
};
use crate::eeprom::{CPS_BOARD_NVRAM_BYTES, CPS_EEPROM_BYTES};
use crate::machine::CpsMachine;
use crate::ppu::{CPS2_OBJ_BANK_BYTES, CPS2_OBJ_RAM_TOTAL_BYTES, CPS_GFX_RAM_BYTES};
use crate::profile::CpsEffectiveBoard;

/// Static inspectable Capcom CPS-1 memory regions (`Z80_RAM` at hardware `$D000`).
///
/// `region_id = 0` (`WRAM_68K`) and `region_id = 1` (`Z80_RAM`) match
/// `wasmulator_runtime::CPS_CHEAT_REGION_M68K_WRAM` / `CPS_CHEAT_REGION_Z80_RAM` 1:1.
pub static CPS_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM_68K",
        base_addr: 0x00FF_0000,
        size: CPS_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "Z80_RAM",
        base_addr: 0x0000_D000,
        size: CPS_Z80_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "GFX_RAM",
        base_addr: 0x0090_0000,
        size: CPS_GFX_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "CPS2_OBJ_RAM",
        base_addr: 0x0070_8000,
        size: CPS2_OBJ_RAM_TOTAL_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "QSOUND_RAM",
        base_addr: 0x0061_8000,
        size: CPS_QSOUND_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "EEPROM_93C46",
        base_addr: 0x0000_0000,
        size: CPS_EEPROM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "BOARD_NVRAM",
        base_addr: 0x0066_0000,
        size: CPS_BOARD_NVRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "BUS_68K",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
        writable: true,
    },
];

/// Static inspectable CPS-1.5 QSound memory regions (`Z80_RAM` at `$F000`, `QSOUND_RAM` at `$F18000`).
static CPS1_QSOUND_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM_68K",
        base_addr: 0x00FF_0000,
        size: CPS_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "Z80_RAM",
        base_addr: 0x0000_F000,
        size: CPS_Z80_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "GFX_RAM",
        base_addr: 0x0090_0000,
        size: CPS_GFX_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "CPS2_OBJ_RAM",
        base_addr: 0x0070_8000,
        size: CPS2_OBJ_RAM_TOTAL_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "QSOUND_RAM",
        base_addr: 0x00F1_8000,
        size: CPS_QSOUND_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "EEPROM_93C46",
        base_addr: 0x0000_0000,
        size: CPS_EEPROM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "BOARD_NVRAM",
        base_addr: 0x0066_0000,
        size: CPS_BOARD_NVRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "BUS_68K",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
        writable: true,
    },
];

/// Static inspectable CPS-2 memory regions (`Z80_RAM` at `$F000`, `QSOUND_RAM` at `$618000`).
static CPS2_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM_68K",
        base_addr: 0x00FF_0000,
        size: CPS_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "Z80_RAM",
        base_addr: 0x0000_F000,
        size: CPS_Z80_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "GFX_RAM",
        base_addr: 0x0090_0000,
        size: CPS_GFX_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "CPS2_OBJ_RAM",
        base_addr: 0x0070_8000,
        size: CPS2_OBJ_RAM_TOTAL_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "QSOUND_RAM",
        base_addr: 0x0061_8000,
        size: CPS_QSOUND_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "EEPROM_93C46",
        base_addr: 0x0000_0000,
        size: CPS_EEPROM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "BOARD_NVRAM",
        base_addr: 0x0066_0000,
        size: CPS_BOARD_NVRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "BUS_68K",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
        writable: true,
    },
];

fn read_m68k_regs(cpu: &CpuM68k) -> Vec<RegisterEntry> {
    vec![
        RegisterEntry::new("D0", cpu.d[0], 32),
        RegisterEntry::new("D1", cpu.d[1], 32),
        RegisterEntry::new("D2", cpu.d[2], 32),
        RegisterEntry::new("D3", cpu.d[3], 32),
        RegisterEntry::new("D4", cpu.d[4], 32),
        RegisterEntry::new("D5", cpu.d[5], 32),
        RegisterEntry::new("D6", cpu.d[6], 32),
        RegisterEntry::new("D7", cpu.d[7], 32),
        RegisterEntry::new("A0", cpu.a[0], 32),
        RegisterEntry::new("A1", cpu.a[1], 32),
        RegisterEntry::new("A2", cpu.a[2], 32),
        RegisterEntry::new("A3", cpu.a[3], 32),
        RegisterEntry::new("A4", cpu.a[4], 32),
        RegisterEntry::new("A5", cpu.a[5], 32),
        RegisterEntry::new("A6", cpu.a[6], 32),
        RegisterEntry::new("A7", cpu.a[7], 32),
        RegisterEntry::new("USP", cpu.usp(), 32),
        RegisterEntry::new("SSP", cpu.ssp(), 32),
        RegisterEntry::new("PC", cpu.pc, 32),
        RegisterEntry::new("SR", u32::from(cpu.sr), 16),
        RegisterEntry::new("IRD", u32::from(cpu.ird), 16),
        RegisterEntry::new("IRC", u32::from(cpu.irc), 16),
        RegisterEntry::new("CYC", (cpu.total_cycles & 0xFFFF_FFFF) as u32, 32),
    ]
}

fn read_z80_regs(cpu: &CpuZ80) -> Vec<RegisterEntry> {
    vec![
        RegisterEntry::new("AF", u32::from(cpu.af()), 16),
        RegisterEntry::new("BC", u32::from(cpu.bc()), 16),
        RegisterEntry::new("DE", u32::from(cpu.de()), 16),
        RegisterEntry::new("HL", u32::from(cpu.hl()), 16),
        RegisterEntry::new("IX", u32::from(cpu.ix), 16),
        RegisterEntry::new("IY", u32::from(cpu.iy), 16),
        RegisterEntry::new("SP", u32::from(cpu.sp), 16),
        RegisterEntry::new("PC", u32::from(cpu.pc), 16),
        RegisterEntry::new("AF'", u32::from(cpu.af_), 16),
        RegisterEntry::new("BC'", u32::from(cpu.bc_), 16),
        RegisterEntry::new("DE'", u32::from(cpu.de_), 16),
        RegisterEntry::new("HL'", u32::from(cpu.hl_), 16),
        RegisterEntry::new("I", u32::from(cpu.i), 8),
        RegisterEntry::new("R", u32::from(cpu.r), 8),
        RegisterEntry::new("IM", u32::from(cpu.im.as_u8()), 8),
        RegisterEntry::new("IFF1", u32::from(cpu.iff1), 8),
        RegisterEntry::new("IFF2", u32::from(cpu.iff2), 8),
        RegisterEntry::new("WZ", u32::from(cpu.wz), 16),
        RegisterEntry::new("CYC", (cpu.cycles & 0xFFFF_FFFF) as u32, 32),
    ]
}

fn write_z80_reg(cpu: &mut CpuZ80, name: &str, value: u32) -> bool {
    let v16 = (value & 0xFFFF) as u16;
    let v8 = (value & 0xFF) as u8;
    if name.eq_ignore_ascii_case("AF") {
        cpu.set_af(v16);
    } else if name.eq_ignore_ascii_case("BC") {
        cpu.set_bc(v16);
    } else if name.eq_ignore_ascii_case("DE") {
        cpu.set_de(v16);
    } else if name.eq_ignore_ascii_case("HL") {
        cpu.set_hl(v16);
    } else if name.eq_ignore_ascii_case("IX") {
        cpu.ix = v16;
    } else if name.eq_ignore_ascii_case("IY") {
        cpu.iy = v16;
    } else if name.eq_ignore_ascii_case("SP") {
        cpu.sp = v16;
    } else if name.eq_ignore_ascii_case("PC") {
        cpu.pc = v16;
    } else if name.eq_ignore_ascii_case("I") {
        cpu.i = v8;
    } else if name.eq_ignore_ascii_case("R") {
        cpu.r = v8;
    } else if name.eq_ignore_ascii_case("IM") {
        cpu.im = InterruptMode::from_u8(v8);
    } else if name.eq_ignore_ascii_case("IFF1") {
        cpu.iff1 = v8 != 0;
    } else if name.eq_ignore_ascii_case("IFF2") {
        cpu.iff2 = v8 != 0;
    } else {
        return false;
    }
    true
}

impl DebugInspector for CpsMachine {
    fn cpu_count(&self) -> u8 {
        2
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            0 => read_m68k_regs(&self.m68k),
            1 => read_z80_regs(&self.z80),
            _ => Vec::new(),
        }
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        match cpu_id {
            0 => {
                if name.len() == 2 {
                    let b = name.as_bytes();
                    let kind = b[0].to_ascii_uppercase();
                    if b[1].is_ascii_digit() {
                        let idx = usize::from(b[1] - b'0');
                        if idx < 8 {
                            if kind == b'D' {
                                self.m68k.d[idx] = value;
                                return true;
                            } else if kind == b'A' {
                                self.m68k.a[idx] = value;
                                self.m68k.sync_stack_pointers();
                                return true;
                            }
                        }
                    }
                }
                if name.eq_ignore_ascii_case("PC") {
                    let _ = self.m68k.set_pc_and_prefetch(&mut self.bus, value);
                    true
                } else if name.eq_ignore_ascii_case("SR") {
                    self.m68k.set_sr(value as u16);
                    true
                } else if name.eq_ignore_ascii_case("USP") {
                    self.m68k.set_usp(value);
                    true
                } else if name.eq_ignore_ascii_case("SSP") {
                    self.m68k.set_ssp(value);
                    true
                } else {
                    false
                }
            }
            1 => write_z80_reg(&mut self.z80, name, value),
            _ => false,
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        let mut out = Vec::with_capacity(count);
        match cpu_id {
            0 => {
                let mut cur = addr & 0x00FF_FFFE;
                for _ in 0..count {
                    let ins = disassemble_m68k(&self.bus, cur);
                    let mut bytes = [0u8; 8];
                    let copy_len = usize::from(ins.len).min(8);
                    for i in 0..(copy_len / 2) {
                        let [hi, lo] = ins.words[i].to_be_bytes();
                        bytes[i * 2] = hi;
                        bytes[i * 2 + 1] = lo;
                    }
                    out.push(DisasmLine {
                        addr: cur,
                        bytes,
                        byte_len: copy_len as u8,
                        text: ins.format_text(),
                    });
                    cur = cur.wrapping_add(u32::from(ins.len.max(2))) & 0x00FF_FFFF;
                }
            }
            1 => {
                let peek = Z80PeekBus { bus: &self.bus };
                let mut cur = (addr & 0xFFFF) as u16;
                for _ in 0..count {
                    let ins = disassemble_z80(&peek, cur);
                    let mut bytes = [0u8; 8];
                    bytes[0..4].copy_from_slice(&ins.bytes);
                    out.push(DisasmLine {
                        addr: u32::from(cur),
                        bytes,
                        byte_len: ins.len,
                        text: ins.format_text(),
                    });
                    cur = cur.wrapping_add(u16::from(ins.len.max(1)));
                }
            }
            _ => {}
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        match self.bus.board {
            CpsEffectiveBoard::Cps1 => CPS_MEMORY_REGIONS,
            CpsEffectiveBoard::Cps1Qsound => CPS1_QSOUND_MEMORY_REGIONS,
            CpsEffectiveBoard::Cps2 => CPS2_MEMORY_REGIONS,
        }
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let start = offset as usize;
        match region_id {
            0 => {
                if start >= CPS_WRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(CPS_WRAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.wram[start..start + n]);
                n
            }
            1 => {
                if start >= CPS_Z80_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(CPS_Z80_RAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.z80_ram[start..start + n]);
                n
            }
            2 => {
                if start >= CPS_GFX_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(CPS_GFX_RAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.ppu.gfx_ram[start..start + n]);
                n
            }
            3 => {
                if start >= CPS2_OBJ_RAM_TOTAL_BYTES {
                    return 0;
                }
                let n = out.len().min(CPS2_OBJ_RAM_TOTAL_BYTES - start);
                for (i, slot) in out[..n].iter_mut().enumerate() {
                    let pos = start + i;
                    let bank = pos / CPS2_OBJ_BANK_BYTES;
                    let off = pos % CPS2_OBJ_BANK_BYTES;
                    *slot = self.bus.ppu.cps2_obj_ram[bank][off];
                }
                n
            }
            4 => {
                if start >= CPS_QSOUND_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(CPS_QSOUND_RAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.qsound_ram[start..start + n]);
                n
            }
            5 => {
                if start >= CPS_EEPROM_BYTES {
                    return 0;
                }
                let n = out.len().min(CPS_EEPROM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.eeprom.data[start..start + n]);
                n
            }
            6 => {
                if start >= CPS_BOARD_NVRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(CPS_BOARD_NVRAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.eeprom.nvram[start..start + n]);
                n
            }
            7 => {
                let mut read = 0usize;
                for (i, slot) in out.iter_mut().enumerate() {
                    let a = offset.wrapping_add(i as u32);
                    if a > 0x00FF_FFFF {
                        break;
                    }
                    *slot = self.bus.peek8(a);
                    read += 1;
                }
                read
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        let start = offset as usize;
        match region_id {
            0 => {
                if start >= CPS_WRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(CPS_WRAM_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    self.bus.wram[pos] = b;
                    self.bus
                        .dirty_pages
                        .mark_dirty(DIRTY_PAGE_WRAM_BASE + (pos >> PAGE_SHIFT));
                }
                n
            }
            1 => {
                if start >= CPS_Z80_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(CPS_Z80_RAM_BYTES - start);
                self.bus.z80_ram[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            2 => {
                if start >= CPS_GFX_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(CPS_GFX_RAM_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    self.bus.ppu.write_gfx_u8(pos, b);
                    self.bus
                        .dirty_pages
                        .mark_dirty(DIRTY_PAGE_GFX_BASE + (pos >> PAGE_SHIFT));
                }
                n
            }
            3 => {
                if start >= CPS2_OBJ_RAM_TOTAL_BYTES {
                    return 0;
                }
                let n = data.len().min(CPS2_OBJ_RAM_TOTAL_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    let bank = pos / CPS2_OBJ_BANK_BYTES;
                    let off = pos % CPS2_OBJ_BANK_BYTES;
                    self.bus.ppu.cps2_obj_ram[bank][off] = b;
                    self.bus
                        .dirty_pages
                        .mark_dirty(DIRTY_PAGE_OBJ_BASE + (pos >> PAGE_SHIFT));
                }
                n
            }
            4 => {
                if start >= CPS_QSOUND_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(CPS_QSOUND_RAM_BYTES - start);
                self.bus.qsound_ram[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            5 => {
                if start >= CPS_EEPROM_BYTES {
                    return 0;
                }
                let n = data.len().min(CPS_EEPROM_BYTES - start);
                self.bus.eeprom.data[start..start + n].copy_from_slice(&data[..n]);
                self.bus.eeprom.dirty = true;
                n
            }
            6 => {
                if start >= CPS_BOARD_NVRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(CPS_BOARD_NVRAM_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    self.bus.eeprom.write_nvram(start + i, b);
                }
                n
            }
            7 => {
                let mut written = 0usize;
                for (i, &b) in data.iter().enumerate() {
                    let a = offset.wrapping_add(i as u32);
                    if a > 0x00FF_FFFF {
                        break;
                    }
                    self.bus.write8(a, b);
                    written += 1;
                }
                written
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let ppu = &self.bus.ppu;
        let (out_w, out_h) = self.config.rotation.output_dimensions();
        let palettes = ppu.palette_rgba_snapshot();

        // Render first 64 16×16 GFX tiles as an 8×8 tile atlas (128×128 RGBA) using Object Palette 0.
        const ATLAS_TILES_W: usize = 8;
        const ATLAS_TILES_H: usize = 8;
        const ATLAS_W: usize = ATLAS_TILES_W * 16;
        const ATLAS_H: usize = ATLAS_TILES_H * 16;
        let mut atlas = vec![0u8; ATLAS_W * ATLAS_H * 4];
        let gfx = &self.bus.rom.gfx_rom;
        let avail_tiles = gfx.len() / 128;
        for tile in 0..(ATLAS_TILES_W * ATLAS_TILES_H).min(avail_tiles) {
            let tx = (tile % ATLAS_TILES_W) * 16;
            let ty = (tile / ATLAS_TILES_W) * 16;
            for row in 0..16usize {
                let row_off = tile * 128 + row * 8;
                for col in 0..16usize {
                    let b = gfx[row_off + (col >> 1)];
                    let color = if (col & 1) == 0 { b >> 4 } else { b & 0x0F };
                    let rgba = if color == 0x0F {
                        [0, 0, 0, 0]
                    } else {
                        palettes[usize::from(color)].to_le_bytes()
                    };
                    let off = ((ty + row) * ATLAS_W + (tx + col)) * 4;
                    atlas[off..off + 4].copy_from_slice(&rgba);
                }
            }
        }

        // Summarize up to 16 active sprites from CPS-1 or CPS-2 VBlank-buffered Object snapshot.
        let mut oam_summary = Vec::with_capacity(16);
        let is_cps2 = self.bus.board.is_cps2();
        let obj_slice: &[u8] = if is_cps2 {
            ppu.cps2_obj_snapshot.as_slice()
        } else {
            ppu.cps1_obj_snapshot.as_slice()
        };
        for i in 0..16usize {
            let off = i * 8;
            let x = u16::from_be_bytes([obj_slice[off], obj_slice[off + 1]]);
            let y = u16::from_be_bytes([obj_slice[off + 2], obj_slice[off + 3]]);
            let code_lo = u16::from_be_bytes([obj_slice[off + 4], obj_slice[off + 5]]);
            let attr = u16::from_be_bytes([obj_slice[off + 6], obj_slice[off + 7]]);
            if (is_cps2 && (y & 0x8000) != 0) || (attr & 0xFF00) == 0xFF00 {
                break;
            }
            let w_t = ((attr >> 8) & 0x0F) + 1;
            let h_t = ((attr >> 12) & 0x0F) + 1;
            if is_cps2 {
                let full_code = (u32::from(y & 0x6000) << 3) | u32::from(code_lo);
                oam_summary.push(format!(
                    "OBJ#{i:02} ({},{}) code={full_code:05X} {w_t}x{h_t} pal={} pri={}",
                    x & 0x3FF,
                    y & 0x3FF,
                    attr & 0x1F,
                    (x >> 13) & 7
                ));
            } else {
                oam_summary.push(format!(
                    "OBJ#{i:02} ({},{}) code={code_lo:04X} {w_t}x{h_t} pal={}",
                    x & 0x1FF,
                    y & 0x1FF,
                    attr & 0x1F
                ));
            }
        }

        let extra_registers = vec![
            RegisterEntry::new("BOARD", self.bus.board as u32, 8),
            RegisterEntry::new("ROTATION", self.config.rotation as u32, 8),
            RegisterEntry::new("LAYER_CTRL", u32::from(ppu.layer_ctrl), 16),
            RegisterEntry::new("PRI_MASK0", u32::from(ppu.priority_mask[0]), 16),
            RegisterEntry::new("PRI_MASK1", u32::from(ppu.priority_mask[1]), 16),
            RegisterEntry::new("PRI_MASK2", u32::from(ppu.priority_mask[2]), 16),
            RegisterEntry::new("PRI_MASK3", u32::from(ppu.priority_mask[3]), 16),
            RegisterEntry::new("PAL_CTRL", u32::from(ppu.palette_ctrl), 16),
            RegisterEntry::new("SCR1_X", u32::from(ppu.cpsa[6]), 16),
            RegisterEntry::new("SCR2_X", u32::from(ppu.cpsa[8]), 16),
            RegisterEntry::new("SCR3_X", u32::from(ppu.cpsa[10]), 16),
            RegisterEntry::new("VID_CTRL", u32::from(ppu.cpsa[17]), 16),
            RegisterEntry::new("OBJ_BANK", u32::from(ppu.obj_bank), 8),
            RegisterEntry::new("CPS2_PRI", u32::from(ppu.cps2_layer_pri), 16),
            RegisterEntry::new("IRQ0_LINE", u32::from(ppu.irq0_line), 16),
            RegisterEntry::new("IRQ1_LINE", u32::from(ppu.irq1_line), 16),
            RegisterEntry::new("IRQ_STAT", u32::from(ppu.irq_status), 16),
            RegisterEntry::new("SND_CMD", u32::from(self.bus.sound_cmd), 8),
            RegisterEntry::new("Z80_BANK", u32::from(self.bus.z80_rom_bank), 8),
            RegisterEntry::new(
                "YM2151_STAT",
                u32::from(self.bus.audio.opm.read_status()),
                8,
            ),
            RegisterEntry::new("OKI_STAT", u32::from(self.bus.audio.oki.read_status()), 8),
            RegisterEntry::new("OKI_BANK", self.bus.audio.oki.bank_base(), 32),
            RegisterEntry::new(
                "QSOUND_ACT",
                self.bus.audio.qsound.active_channel_mask(),
                32,
            ),
            RegisterEntry::new(
                "QSOUND_ECHO",
                u32::from(self.bus.audio.qsound.echo_enabled),
                8,
            ),
            RegisterEntry::new("EEPROM_WE", u32::from(self.bus.eeprom.write_enabled), 8),
            RegisterEntry::new("EEPROM_DO", u32::from(self.bus.eeprom.read_do()), 8),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: self.current_scanline,
            dot: 0,
            palettes_rgba: palettes,
            tile_atlas_width: ATLAS_W as u16,
            tile_atlas_height: ATLAS_H as u16,
            tile_atlas_rgba: atlas,
            oam_summary,
            layers: vec![
                VideoLayerInfo {
                    id: 0,
                    name: String::from("Scroll 1 (8x8)"),
                    enabled: ppu.layer_mask.scroll1 && (ppu.layer_ctrl & 0x0002) != 0,
                    width: out_w,
                    height: out_h,
                },
                VideoLayerInfo {
                    id: 1,
                    name: String::from("Scroll 2 (16x16 + Rowscroll)"),
                    enabled: ppu.layer_mask.scroll2 && (ppu.layer_ctrl & 0x0004) != 0,
                    width: out_w,
                    height: out_h,
                },
                VideoLayerInfo {
                    id: 2,
                    name: String::from("Scroll 3 (32x32)"),
                    enabled: ppu.layer_mask.scroll3 && (ppu.layer_ctrl & 0x0008) != 0,
                    width: out_w,
                    height: out_h,
                },
                VideoLayerInfo {
                    id: 3,
                    name: String::from("Objects (Sprites)"),
                    enabled: ppu.layer_mask.objects,
                    width: out_w,
                    height: out_h,
                },
                VideoLayerInfo {
                    id: 4,
                    name: String::from("Starfield 1 & 2"),
                    enabled: ppu.layer_mask.starfield && (ppu.layer_ctrl & 0x0030) != 0,
                    width: out_w,
                    height: out_h,
                },
            ],
            extra_registers,
        }
    }

    fn set_breakpoint(&mut self, cpu_id: u8, addr: u32, kind: BreakpointKind) -> u32 {
        let id = self.next_bp_id;
        self.next_bp_id = self.next_bp_id.wrapping_add(1).max(1);
        self.breakpoints.push(Breakpoint {
            id,
            cpu_id,
            addr,
            kind,
            enabled: true,
        });
        id
    }

    fn clear_breakpoint(&mut self, id: u32) {
        self.breakpoints.retain(|bp| bp.id != id);
    }

    fn list_breakpoints(&self) -> Vec<Breakpoint> {
        self.breakpoints.clone()
    }
}
