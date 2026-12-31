// SPDX-License-Identifier: MIT
//! Quad-CPU [`DebugInspector`] implementation for [`Sega32xMachine`]:
//! - `cpu_id = 0`: Motorola 68000 (`D0..D7`, `A0..A7`, `USP`, `SSP`, `PC`, `SR`, `IRD`, `IRC`)
//! - `cpu_id = 1`: Zilog Z80 Sound Sub-CPU (`AF`, `BC`, `DE`, `HL`, `IX`, `IY`, `SP`, `PC`, ...)
//! - `cpu_id = 2`: Master Hitachi SH-2 (`R0..R15`, `PC`, `SR`, `PR`, `GBR`, `VBR`, `MACH`, `MACL`, `CCR`)
//! - `cpu_id = 3`: Slave Hitachi SH-2 (`R0..R15`, `PC`, `SR`, `PR`, `GBR`, `VBR`, `MACH`, `MACL`, `CCR`)
//! - 11 inspectable memory regions (`region_id = 0` = 64 KiB `WRAM_68K` and `region_id = 1` =
//!   256 KiB `SDRAM_32X` matching `Sega32xActionReplayDecoder` & Web RAM Search!).
//! - Structured [`VideoDebugSnapshot`] exposing 32X CRAM + MD CRAM palettes, MD tile atlas,
//!   SuperVDP + MD layer status, `COMM0..7`, DREQ FIFO, 32X VDP, and PWM + YM2612 + PSG telemetry.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_m68k::{disassemble_at as disassemble_m68k, BusM68k, CpuM68k};
use wasmulator_cpu_sh2::{disassemble_at as disassemble_sh2, Sh2Cpu};
use wasmulator_cpu_z80::{disassemble_at as disassemble_z80, CpuZ80, InterruptMode};
use wasmulator_md::{MdVdp, MD_WRAM_BYTES, MD_Z80_RAM_BYTES, VDP_CRAM_ENTRIES, VDP_VRAM_BYTES};

use crate::bus::{Sega32xSh2PeekBus, Sega32xZ80PeekBus};
use crate::machine::Sega32xMachine;
use crate::profile::{SEGA32X_DRAM_BANK_BYTES, SEGA32X_SDRAM_BYTES};
use crate::vdp::{BitmapMode, VDP32X_CRAM_BYTES};

/// Static inspectable Sega 32X memory regions (`region_id = 0` is 64 KiB 68k WRAM and
/// `region_id = 1` is 256 KiB SH-2 SDRAM, matching `Sega32xActionReplayDecoder` & `CheatEngine`).
pub static SEGA32X_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM_68K",
        base_addr: 0x00FF_0000,
        size: MD_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "SDRAM_32X",
        base_addr: 0x0600_0000,
        size: SEGA32X_SDRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "DRAM_FB0",
        base_addr: 0x0400_0000,
        size: SEGA32X_DRAM_BANK_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "DRAM_FB1",
        base_addr: 0x0400_0000,
        size: SEGA32X_DRAM_BANK_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "CRAM_32X",
        base_addr: 0x0000_4200,
        size: VDP32X_CRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "MD_VRAM",
        base_addr: 0x0000_0000,
        size: VDP_VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "MD_CRAM",
        base_addr: 0x0000_0000,
        size: (VDP_CRAM_ENTRIES * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "Z80_RAM",
        base_addr: 0x0000_0000,
        size: MD_Z80_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 8,
        name: "SRAM",
        base_addr: 0x0020_0000,
        size: 65_536,
        writable: true,
    },
    MemoryRegionDesc {
        id: 9,
        name: "BUS_68K",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 10,
        name: "BUS_SH2",
        base_addr: 0x0000_0000,
        size: 0x0800_0000,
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

fn read_sh2_regs(cpu: &Sh2Cpu) -> Vec<RegisterEntry> {
    let mut out = Vec::with_capacity(25);
    let names = [
        "R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "R13",
        "R14", "R15",
    ];
    for (i, &name) in names.iter().enumerate() {
        out.push(RegisterEntry::new(name, cpu.gpr(i), 32));
    }
    out.push(RegisterEntry::new("PC", cpu.pc(), 32));
    out.push(RegisterEntry::new("SR", cpu.sr(), 32));
    out.push(RegisterEntry::new("PR", cpu.pr(), 32));
    out.push(RegisterEntry::new("GBR", cpu.gbr(), 32));
    out.push(RegisterEntry::new("VBR", cpu.vbr(), 32));
    out.push(RegisterEntry::new("MACH", cpu.mach(), 32));
    out.push(RegisterEntry::new("MACL", cpu.macl(), 32));
    out.push(RegisterEntry::new("CCR", u32::from(cpu.cache().ccr), 8));
    out.push(RegisterEntry::new(
        "CYC",
        (cpu.cycles() & 0xFFFF_FFFF) as u32,
        32,
    ));
    out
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

fn write_sh2_reg(cpu: &mut Sh2Cpu, name: &str, value: u32) -> bool {
    if let Some(rest) = name.strip_prefix('R').or_else(|| name.strip_prefix('r')) {
        if let Ok(idx) = rest.parse::<usize>() {
            if idx < 16 {
                cpu.set_gpr(idx, value);
                return true;
            }
        }
    }
    if name.eq_ignore_ascii_case("SP") {
        cpu.set_gpr(15, value);
    } else if name.eq_ignore_ascii_case("PC") {
        cpu.set_pc(value);
    } else if name.eq_ignore_ascii_case("SR") {
        cpu.set_sr(value);
    } else if name.eq_ignore_ascii_case("PR") {
        cpu.set_pr(value);
    } else if name.eq_ignore_ascii_case("GBR") {
        cpu.set_gbr(value);
    } else if name.eq_ignore_ascii_case("VBR") {
        cpu.set_vbr(value);
    } else if name.eq_ignore_ascii_case("MACH") {
        cpu.set_mach(value);
    } else if name.eq_ignore_ascii_case("MACL") {
        cpu.set_macl(value);
    } else {
        return false;
    }
    true
}

impl DebugInspector for Sega32xMachine {
    fn cpu_count(&self) -> u8 {
        4
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            0 => read_m68k_regs(&self.m68k),
            1 => read_z80_regs(&self.z80),
            2 => read_sh2_regs(&self.master_sh2),
            3 => read_sh2_regs(&self.slave_sh2),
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
            2 => write_sh2_reg(&mut self.master_sh2, name, value),
            3 => write_sh2_reg(&mut self.slave_sh2, name, value),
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
                let peek = Sega32xZ80PeekBus { bus: &self.bus };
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
            2 | 3 => {
                let peek = Sega32xSh2PeekBus {
                    bus: &self.bus,
                    is_slave: cpu_id == 3,
                };
                let mut cur = addr & !1;
                for _ in 0..count {
                    let ins = disassemble_sh2(&peek, cur);
                    let mut bytes = [0u8; 8];
                    let [hi, lo] = ins.opcode.to_be_bytes();
                    bytes[0] = hi;
                    bytes[1] = lo;
                    out.push(DisasmLine {
                        addr: cur,
                        bytes,
                        byte_len: 2,
                        text: ins.as_str().to_owned(),
                    });
                    cur = cur.wrapping_add(2);
                }
            }
            _ => {}
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        SEGA32X_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        match region_id {
            0 => {
                // 64 KiB 68k WRAM (SEGA32X_CHEAT_REGION_M68K_WRAM)
                let start = offset as usize;
                if start >= MD_WRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(MD_WRAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.md.wram[start..start + n]);
                n
            }
            1 => {
                // 256 KiB SH-2 SDRAM (SEGA32X_CHEAT_REGION_SDRAM)
                let start = offset as usize;
                if start >= SEGA32X_SDRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(SEGA32X_SDRAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.sdram[start..start + n]);
                n
            }
            2 => {
                // 128 KiB 32X SuperVDP DRAM Bank 0
                let start = offset as usize;
                if start >= SEGA32X_DRAM_BANK_BYTES {
                    return 0;
                }
                let n = out.len().min(SEGA32X_DRAM_BANK_BYTES - start);
                out[..n].copy_from_slice(&self.bus.vdp32x.dram[0][start..start + n]);
                n
            }
            3 => {
                // 128 KiB 32X SuperVDP DRAM Bank 1
                let start = offset as usize;
                if start >= SEGA32X_DRAM_BANK_BYTES {
                    return 0;
                }
                let n = out.len().min(SEGA32X_DRAM_BANK_BYTES - start);
                out[..n].copy_from_slice(&self.bus.vdp32x.dram[1][start..start + n]);
                n
            }
            4 => {
                // 512 B 32X SuperVDP CRAM (Big-Endian 16-bit RGB555 words)
                let start = offset as usize;
                if start >= VDP32X_CRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(VDP32X_CRAM_BYTES - start);
                for (i, slot) in out[..n].iter_mut().enumerate() {
                    *slot = self.bus.vdp32x.read_cram8((start + i) as u32);
                }
                n
            }
            5 => {
                // 64 KiB MD VDP VRAM
                let start = offset as usize;
                if start >= VDP_VRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(VDP_VRAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.md.vdp.vram[start..start + n]);
                n
            }
            6 => {
                // 128 B MD VDP CRAM
                let total = VDP_CRAM_ENTRIES * 2;
                let start = offset as usize;
                if start >= total {
                    return 0;
                }
                let n = out.len().min(total - start);
                for (i, slot) in out[..n].iter_mut().enumerate() {
                    let pos = start + i;
                    let w = self.bus.md.vdp.cram[pos / 2];
                    *slot = if (pos & 1) == 0 {
                        (w >> 8) as u8
                    } else {
                        w as u8
                    };
                }
                n
            }
            7 => {
                // 8 KiB Z80 RAM
                let start = offset as usize;
                if start >= MD_Z80_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(MD_Z80_RAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.md.z80_ram[start..start + n]);
                n
            }
            8 => {
                // Battery SRAM / Serial EEPROM
                let Some(cart) = self.bus.md.cart.as_ref() else {
                    return 0;
                };
                let src: &[u8] = if let Some(ep) = cart.eeprom.as_ref() {
                    &ep.data
                } else {
                    &cart.sram
                };
                let start = offset as usize;
                if start >= src.len() {
                    return 0;
                }
                let n = out.len().min(src.len() - start);
                out[..n].copy_from_slice(&src[start..start + n]);
                n
            }
            9 => {
                // Full 24-bit 68000 bus peek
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
            10 => {
                // Master SH-2 physical bus peek (`0x0000_0000..=0x07FF_FFFF`)
                let mut read = 0usize;
                for (i, slot) in out.iter_mut().enumerate() {
                    let a = offset.wrapping_add(i as u32);
                    if a > 0x07FF_FFFF {
                        break;
                    }
                    *slot = self.bus.sh2_peek8(a, false);
                    read += 1;
                }
                read
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        match region_id {
            0 => {
                let start = offset as usize;
                if start >= MD_WRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(MD_WRAM_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    self.bus.md.wram[pos] = b;
                    self.bus.md.dirty_pages.mark_addr_dirty(pos as u32);
                }
                n
            }
            1 => {
                let start = offset as usize;
                if start >= SEGA32X_SDRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(SEGA32X_SDRAM_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    self.bus.sdram[pos] = b;
                    self.bus.mark_sdram_dirty(pos);
                }
                n
            }
            2 | 3 => {
                let bank = usize::from(region_id - 2);
                let start = offset as usize;
                if start >= SEGA32X_DRAM_BANK_BYTES {
                    return 0;
                }
                let n = data.len().min(SEGA32X_DRAM_BANK_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    self.bus.vdp32x.dram[bank][pos] = b;
                    self.bus.vdp32x.mark_dram_dirty(bank, pos);
                }
                n
            }
            4 => {
                let start = offset as usize;
                if start >= VDP32X_CRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(VDP32X_CRAM_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    self.bus.vdp32x.write_cram8((start + i) as u32, b);
                }
                n
            }
            5 => {
                let start = offset as usize;
                if start >= VDP_VRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(VDP_VRAM_BYTES - start);
                self.bus.md.vdp.vram[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            6 => {
                let total = VDP_CRAM_ENTRIES * 2;
                let start = offset as usize;
                if start >= total {
                    return 0;
                }
                let n = data.len().min(total - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    let idx = pos / 2;
                    let cur = self.bus.md.vdp.cram[idx];
                    let next = if (pos & 1) == 0 {
                        (u16::from(b) << 8) | (cur & 0x00FF)
                    } else {
                        (cur & 0xFF00) | u16::from(b)
                    };
                    self.bus.md.vdp.cram[idx] = next & 0x0EEE;
                }
                self.bus.md.vdp.rebuild_cram_luts();
                n
            }
            7 => {
                let start = offset as usize;
                if start >= MD_Z80_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(MD_Z80_RAM_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    self.bus.md.z80_ram[pos] = b;
                    self.bus.z80_dirty_pages |= 1u8 << (pos >> 12);
                }
                n
            }
            8 => {
                let Some(cart) = self.bus.md.cart.as_mut() else {
                    return 0;
                };
                if let Some(ep) = cart.eeprom.as_mut() {
                    let start = offset as usize;
                    if start >= ep.data.len() {
                        return 0;
                    }
                    let n = data.len().min(ep.data.len() - start);
                    ep.data[start..start + n].copy_from_slice(&data[..n]);
                    ep.dirty = true;
                    n
                } else {
                    let start = offset as usize;
                    if start >= cart.sram.len() {
                        return 0;
                    }
                    let n = data.len().min(cart.sram.len() - start);
                    cart.sram[start..start + n].copy_from_slice(&data[..n]);
                    cart.sram_dirty = true;
                    n
                }
            }
            9 => {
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
            10 => {
                let mut written = 0usize;
                for (i, &b) in data.iter().enumerate() {
                    let a = offset.wrapping_add(i as u32);
                    if a > 0x07FF_FFFF {
                        break;
                    }
                    self.bus.sh2_write8(a, b, false);
                    written += 1;
                }
                written
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let md_vdp = &self.bus.md.vdp;
        let v32 = &self.bus.vdp32x;
        let mars = &self.bus.mars;
        let pwm = &self.bus.pwm;
        let w = v32.frame_width;
        let h = v32.frame_height;

        // Combine 256-entry 32X SuperVDP CRAM + 64-entry MD VDP CRAM palettes.
        let mut palettes_rgba = v32.palette_rgba_u32();
        palettes_rgba.extend_from_slice(&md_vdp.palette_rgba_u32());

        // Render first 256 MD VRAM tiles as 128×128 atlas.
        const ATLAS_W: usize = 128;
        const ATLAS_H: usize = 128;
        let mut atlas = vec![0u8; ATLAS_W * ATLAS_H * 4];
        for tile in 0..256usize {
            let tx = (tile % 16) * 8;
            let ty = (tile / 16) * 8;
            for row in 0..8usize {
                let addr = tile * 32 + row * 4;
                let row_px = u32::from_be_bytes([
                    md_vdp.vram[addr],
                    md_vdp.vram[addr + 1],
                    md_vdp.vram[addr + 2],
                    md_vdp.vram[addr + 3],
                ]);
                for col in 0..8usize {
                    let nib = ((row_px >> ((7 - col) * 4)) & 0x0F) as usize;
                    let rgba = MdVdp::cram_word_to_rgba(md_vdp.cram[nib], 1);
                    let off = ((ty + row) * ATLAS_W + (tx + col)) * 4;
                    atlas[off..off + 4].copy_from_slice(&rgba);
                }
            }
        }

        let mut extra_registers = vec![
            // MARS System Control & Bank/IRQ state
            RegisterEntry::new("MARS_SYS", u32::from(mars.read_m68k16(0x00)), 16),
            RegisterEntry::new("MARS_IRQ", u32::from(mars.read_m68k16(0x02)), 16),
            RegisterEntry::new("MARS_BANK", u32::from(mars.rom_bank), 8),
            RegisterEntry::new("MARS_HCNT", u32::from(mars.hcount_reload), 8),
            // DREQ FIFO telemetry
            RegisterEntry::new("DREQ_CTL", u32::from(mars.read_m68k16(0x06)), 16),
            RegisterEntry::new("DREQ_LEN", u32::from(mars.dreq_len), 16),
            RegisterEntry::new("FIFO_LEN", mars.dreq_fifo.len() as u32, 8),
            // 32X SuperVDP registers
            RegisterEntry::new("VDP32X_BMR", u32::from(v32.read_reg16(0x00)), 16),
            RegisterEntry::new("VDP32X_SFT", u32::from(v32.sft), 8),
            RegisterEntry::new("VDP32X_FBCR", u32::from(v32.read_reg16(0x0A)), 16),
            RegisterEntry::new("VDP32X_AFLR", u32::from(v32.aflr), 8),
            RegisterEntry::new("VDP32X_AFSAR", u32::from(v32.afsar), 16),
            // Dual-Channel 32X PWM audio telemetry
            RegisterEntry::new("PWM_CTRL", u32::from(pwm.ctrl), 16),
            RegisterEntry::new("PWM_CYC", u32::from(pwm.cycle), 16),
            RegisterEntry::new("PWM_LFIFO", pwm.left_fifo.len() as u32, 8),
            RegisterEntry::new("PWM_RFIFO", pwm.right_fifo.len() as u32, 8),
            // MD VDP / YM2612 / PSG telemetry
            RegisterEntry::new("MD_VDP_STAT", u32::from(md_vdp.peek_control()), 16),
            RegisterEntry::new("MD_VDP_HV", u32::from(md_vdp.read_hv_counter()), 16),
            RegisterEntry::new(
                "YM_STAT",
                u32::from(self.bus.md.audio.read_ym2612_status()),
                8,
            ),
            RegisterEntry::new(
                "PSG_T0",
                u32::from(self.bus.md.audio.psg.tone_period(0)),
                16,
            ),
            RegisterEntry::new("Z80_BANK", u32::from(self.bus.md.z80_bank), 16),
        ];

        // Append COMM0..COMM7 lockstep registers
        let comm_names = [
            "COMM0", "COMM1", "COMM2", "COMM3", "COMM4", "COMM5", "COMM6", "COMM7",
        ];
        for (i, &name) in comm_names.iter().enumerate() {
            extra_registers.push(RegisterEntry::new(name, u32::from(mars.comm[i]), 16));
        }

        let oam_summary = vec![
            format!(
                "32X Mode={} PRI={} FS={} SFT={}",
                v32.mode.label(),
                u8::from(v32.pri),
                v32.front_fb,
                u8::from(v32.sft)
            ),
            format!(
                "MARS ADEN={} FM={} RV={} BANK={} FIFO={}/8",
                u8::from(mars.aden),
                u8::from(mars.fm),
                u8::from(mars.rv),
                mars.rom_bank,
                mars.dreq_fifo.len()
            ),
            format!(
                "PWM CTRL={:04X} CYC={} L={} R={}",
                pwm.ctrl,
                pwm.cycle,
                pwm.left_fifo.len(),
                pwm.right_fifo.len()
            ),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: md_vdp.current_line,
            dot: md_vdp.line_master_pos,
            palettes_rgba,
            tile_atlas_width: ATLAS_W as u16,
            tile_atlas_height: ATLAS_H as u16,
            tile_atlas_rgba: atlas,
            oam_summary,
            layers: vec![
                VideoLayerInfo {
                    id: 0,
                    name: format!("32X SuperVDP ({})", v32.mode.label()),
                    enabled: v32.mode != BitmapMode::Blank,
                    width: w,
                    height: h,
                },
                VideoLayerInfo {
                    id: 1,
                    name: String::from("MD Plane A"),
                    enabled: md_vdp.display_enabled(),
                    width: md_vdp.active_width(),
                    height: md_vdp.active_height(),
                },
                VideoLayerInfo {
                    id: 2,
                    name: String::from("MD Plane B"),
                    enabled: md_vdp.display_enabled(),
                    width: md_vdp.active_width(),
                    height: md_vdp.active_height(),
                },
                VideoLayerInfo {
                    id: 3,
                    name: String::from("MD Window"),
                    enabled: md_vdp.display_enabled(),
                    width: md_vdp.active_width(),
                    height: md_vdp.active_height(),
                },
                VideoLayerInfo {
                    id: 4,
                    name: String::from("MD Sprites"),
                    enabled: md_vdp.display_enabled(),
                    width: md_vdp.active_width(),
                    height: md_vdp.active_height(),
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
