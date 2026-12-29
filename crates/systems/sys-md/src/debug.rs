// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`MdMachine`]:
//! - Dual CPU inspection: `cpu_id = 0` Motorola 68000 (`D0..D7`, `A0..A7`, `USP`, `SSP`, `PC`,
//!   `SR`, `IRD`, `IRC`) + `cpu_id = 1` Zilog Z80 Sound Sub-CPU
//! - Disassembly via `wasmulator_cpu_m68k::disassemble_at` and `wasmulator_cpu_z80::disassemble_at`
//! - 7 inspectable memory regions (`WRAM_68K` as region 0 matching `MdParDecoder` & Web RAM Search,
//!   `BUS_68K`, `VRAM`, `CRAM`, `VSRAM`, `Z80_RAM`, `SRAM`)
//! - Structured [`VideoDebugSnapshot`] exposing CRAM palette, VRAM tile atlas, sprite SAT summary,
//!   layer status, VDP registers, and YM2612/PSG audio telemetry
//! - Execute and memory read/write breakpoints for both 68000 and Z80.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_m68k::{disassemble_at as disassemble_m68k, BusM68k, CpuM68k};
use wasmulator_cpu_z80::{disassemble_at as disassemble_z80, CpuZ80, InterruptMode};

use crate::bus::{Z80PeekBus, MD_WRAM_BYTES, MD_Z80_RAM_BYTES};
use crate::machine::MdMachine;
use crate::vdp::{VDP_CRAM_ENTRIES, VDP_VRAM_BYTES, VDP_VSRAM_ENTRIES};

/// Static inspectable Mega Drive memory regions (`region_id = 0` is 64 KiB 68k Work RAM,
/// matching `MdParDecoder`, `CheatEngine`, TUI, Web RAM Search, and M68k GDB stub).
pub static MD_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM_68K",
        base_addr: 0x00FF_0000,
        size: MD_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "BUS_68K",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "VRAM",
        base_addr: 0x0000_0000,
        size: VDP_VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "CRAM",
        base_addr: 0x0000_0000,
        size: (VDP_CRAM_ENTRIES * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "VSRAM",
        base_addr: 0x0000_0000,
        size: (VDP_VSRAM_ENTRIES * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "Z80_RAM",
        base_addr: 0x0000_0000,
        size: MD_Z80_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "SRAM",
        base_addr: 0x0020_0000,
        size: 65_536,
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

impl DebugInspector for MdMachine {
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
        MD_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        match region_id {
            0 => {
                // 64 KiB 68000 Work RAM
                let start = offset as usize;
                if start >= MD_WRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(MD_WRAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.wram[start..start + n]);
                n
            }
            1 => {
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
            2 => {
                // 64 KiB VDP VRAM
                let start = offset as usize;
                if start >= VDP_VRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(VDP_VRAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.vdp.vram[start..start + n]);
                n
            }
            3 => {
                // 128-byte CRAM (64 big-endian words)
                let total = VDP_CRAM_ENTRIES * 2;
                let start = offset as usize;
                if start >= total {
                    return 0;
                }
                let n = out.len().min(total - start);
                for (i, slot) in out[..n].iter_mut().enumerate() {
                    let idx = (start + i) / 2;
                    let w = self.bus.vdp.cram[idx];
                    *slot = if ((start + i) & 1) == 0 {
                        (w >> 8) as u8
                    } else {
                        w as u8
                    };
                }
                n
            }
            4 => {
                // 80-byte VSRAM (40 big-endian words)
                let total = VDP_VSRAM_ENTRIES * 2;
                let start = offset as usize;
                if start >= total {
                    return 0;
                }
                let n = out.len().min(total - start);
                for (i, slot) in out[..n].iter_mut().enumerate() {
                    let idx = (start + i) / 2;
                    let w = self.bus.vdp.vsram[idx];
                    *slot = if ((start + i) & 1) == 0 {
                        (w >> 8) as u8
                    } else {
                        w as u8
                    };
                }
                n
            }
            5 => {
                // 8 KiB Z80 RAM
                let start = offset as usize;
                if start >= MD_Z80_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(MD_Z80_RAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.z80_ram[start..start + n]);
                n
            }
            6 => {
                // Cartridge SRAM / EEPROM
                let Some(cart) = self.bus.cart.as_ref() else {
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
                    self.bus.wram[pos] = b;
                    self.bus.dirty_pages.mark_addr_dirty(pos as u32);
                }
                n
            }
            1 => {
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
            2 => {
                let start = offset as usize;
                if start >= VDP_VRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(VDP_VRAM_BYTES - start);
                self.bus.vdp.vram[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            3 => {
                let total = VDP_CRAM_ENTRIES * 2;
                let start = offset as usize;
                if start >= total {
                    return 0;
                }
                let n = data.len().min(total - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    let idx = pos / 2;
                    let cur = self.bus.vdp.cram[idx];
                    let next = if (pos & 1) == 0 {
                        (u16::from(b) << 8) | (cur & 0x00FF)
                    } else {
                        (cur & 0xFF00) | u16::from(b)
                    };
                    self.bus.vdp.cram[idx] = next & 0x0EEE;
                }
                self.bus.vdp.rebuild_cram_luts();
                n
            }
            4 => {
                let total = VDP_VSRAM_ENTRIES * 2;
                let start = offset as usize;
                if start >= total {
                    return 0;
                }
                let n = data.len().min(total - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    let idx = pos / 2;
                    let cur = self.bus.vdp.vsram[idx];
                    let next = if (pos & 1) == 0 {
                        (u16::from(b) << 8) | (cur & 0x00FF)
                    } else {
                        (cur & 0xFF00) | u16::from(b)
                    };
                    self.bus.vdp.vsram[idx] = next & 0x03FF;
                }
                n
            }
            5 => {
                let start = offset as usize;
                if start >= MD_Z80_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(MD_Z80_RAM_BYTES - start);
                self.bus.z80_ram[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            6 => {
                let Some(cart) = self.bus.cart.as_mut() else {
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
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let vdp = &self.bus.vdp;
        let w = vdp.active_width();
        let h = if vdp.is_interlace_mode2() {
            vdp.active_height() * 2
        } else {
            vdp.active_height()
        };

        // Render first 256 VRAM tiles as a 16×16 tile atlas (128×128 RGBA) using Palette 0.
        const ATLAS_TILES_W: usize = 16;
        const ATLAS_TILES_H: usize = 16;
        const ATLAS_W: usize = ATLAS_TILES_W * 8;
        const ATLAS_H: usize = ATLAS_TILES_H * 8;
        let mut atlas = vec![0u8; ATLAS_W * ATLAS_H * 4];
        for tile in 0..(ATLAS_TILES_W * ATLAS_TILES_H) {
            let tx = (tile % ATLAS_TILES_W) * 8;
            let ty = (tile / ATLAS_TILES_W) * 8;
            for row in 0..8usize {
                let addr = tile * 32 + row * 4;
                let row_px = u32::from_be_bytes([
                    vdp.vram[addr],
                    vdp.vram[addr + 1],
                    vdp.vram[addr + 2],
                    vdp.vram[addr + 3],
                ]);
                for col in 0..8usize {
                    let nib = ((row_px >> ((7 - col) * 4)) & 0x0F) as usize;
                    let rgba = crate::vdp::MdVdp::cram_word_to_rgba(vdp.cram[nib], 1);
                    let off = ((ty + row) * ATLAS_W + (tx + col)) * 4;
                    atlas[off..off + 4].copy_from_slice(&rgba);
                }
            }
        }

        // Summarize first 16 sprites in the active SAT
        let sat_base = if vdp.is_h40() {
            usize::from(vdp.regs[5] & 0x7E) << 9
        } else {
            usize::from(vdp.regs[5] & 0x7F) << 9
        };
        let mut oam_summary = Vec::with_capacity(16);
        for i in 0..16usize {
            let ea = (sat_base + i * 8) & 0xFFF8;
            let y = i32::from(u16::from_be_bytes([vdp.vram[ea], vdp.vram[ea + 1]]) & 0x01FF) - 128;
            let sz_link = u16::from_be_bytes([vdp.vram[ea + 2], vdp.vram[ea + 3]]);
            let attr = u16::from_be_bytes([vdp.vram[ea + 4], vdp.vram[ea + 5]]);
            let x =
                i32::from(u16::from_be_bytes([vdp.vram[ea + 6], vdp.vram[ea + 7]]) & 0x01FF) - 128;
            oam_summary.push(format!(
                "SPR#{i:02} ({x},{y}) tile={:03X} pal={} link={}",
                attr & 0x07FF,
                (attr >> 13) & 3,
                sz_link & 0x7F
            ));
        }

        let extra_registers = vec![
            RegisterEntry::new("VDP_R0", u32::from(vdp.regs[0]), 8),
            RegisterEntry::new("VDP_R1", u32::from(vdp.regs[1]), 8),
            RegisterEntry::new("VDP_R7", u32::from(vdp.regs[7]), 8),
            RegisterEntry::new("VDP_R10", u32::from(vdp.regs[10]), 8),
            RegisterEntry::new("VDP_R11", u32::from(vdp.regs[11]), 8),
            RegisterEntry::new("VDP_R12", u32::from(vdp.regs[12]), 8),
            RegisterEntry::new("VDP_R15", u32::from(vdp.regs[15]), 8),
            RegisterEntry::new("VDP_R16", u32::from(vdp.regs[16]), 8),
            RegisterEntry::new("VDP_STAT", u32::from(vdp.peek_control()), 16),
            RegisterEntry::new("VDP_HV", u32::from(vdp.read_hv_counter()), 16),
            RegisterEntry::new("Z80_BANK", u32::from(self.bus.z80_bank), 16),
            RegisterEntry::new("YM_STAT", u32::from(self.bus.audio.read_ym2612_status()), 8),
            RegisterEntry::new("PSG_T0", u32::from(self.bus.audio.psg.tone_period(0)), 16),
            RegisterEntry::new("PSG_V0", u32::from(self.bus.audio.psg.volume(0)), 8),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: vdp.current_line,
            dot: vdp.line_master_pos,
            palettes_rgba: vdp.palette_rgba_u32(),
            tile_atlas_width: ATLAS_W as u16,
            tile_atlas_height: ATLAS_H as u16,
            tile_atlas_rgba: atlas,
            oam_summary,
            layers: vec![
                VideoLayerInfo {
                    id: 0,
                    name: String::from("Plane A"),
                    enabled: vdp.display_enabled(),
                    width: w,
                    height: h,
                },
                VideoLayerInfo {
                    id: 1,
                    name: String::from("Plane B"),
                    enabled: vdp.display_enabled(),
                    width: w,
                    height: h,
                },
                VideoLayerInfo {
                    id: 2,
                    name: String::from("Window"),
                    enabled: vdp.display_enabled(),
                    width: w,
                    height: h,
                },
                VideoLayerInfo {
                    id: 3,
                    name: String::from("Sprites"),
                    enabled: vdp.display_enabled(),
                    width: w,
                    height: h,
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
