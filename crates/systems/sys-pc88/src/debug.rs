// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`Pc88Machine`]:
//! - Dual Z80 inspection (`cpu_id = 0` Main Z80A/Z80H, `cpu_id = 1` Sub Z80A FDD)
//! - Disassembly via `wasmulator_cpu_z80::disassemble_at` on both CPUs
//! - 8 inspectable memory regions (`MAIN_RAM`, `BUS_MAIN`, `GVRAM`, `TVRAM`, `EX_RAM`, `SUB_RAM`, `PALETTE`, `IO`)
//! - Execution & memory watchpoint breakpoints for both Main & Sub CPUs
//! - [`VideoDebugSnapshot`] exposing CRTC, Hardware ALU, OPN/OPNA, FDD, and banking telemetry.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_z80::{disassemble_at, BusZ80, CpuZ80, InterruptMode};

use crate::bus::{EXRAM_BANK_SIZE, EXRAM_MAX_SIZE, MAIN_RAM_SIZE};
use crate::machine::Pc88Machine;
use crate::profile::{PC88_DISPLAY_HEIGHT, PC88_DISPLAY_WIDTH};
use crate::sub_cpu::SUB_RAM_SIZE;
use crate::video::{GVRAM_TOTAL_SIZE, TVRAM_SIZE};

/// Static inspectable NEC PC-8801 memory regions aligned with CheatEngine, TUI, Web RAM Search, and GDB.
pub static PC88_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "MAIN_RAM",
        base_addr: 0x0000,
        size: MAIN_RAM_SIZE as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "BUS_MAIN",
        base_addr: 0x0000,
        size: 0x10000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "GVRAM",
        base_addr: 0x0000,
        size: GVRAM_TOTAL_SIZE as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "TVRAM",
        base_addr: 0xF000,
        size: TVRAM_SIZE as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "EX_RAM",
        base_addr: 0x0000,
        size: EXRAM_MAX_SIZE as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "SUB_RAM",
        base_addr: 0x4000,
        size: SUB_RAM_SIZE as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "PALETTE",
        base_addr: 0x0000,
        size: 24, // 8 x [R, G, B] 3-bit values
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "IO",
        base_addr: 0x0000,
        size: 256,
        writable: false,
    },
];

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
    } else if name.eq_ignore_ascii_case("AF'") {
        cpu.af_ = v16;
    } else if name.eq_ignore_ascii_case("BC'") {
        cpu.bc_ = v16;
    } else if name.eq_ignore_ascii_case("DE'") {
        cpu.de_ = v16;
    } else if name.eq_ignore_ascii_case("HL'") {
        cpu.hl_ = v16;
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
    } else if name.eq_ignore_ascii_case("WZ") {
        cpu.wz = v16;
    } else {
        return false;
    }
    true
}

impl DebugInspector for Pc88Machine {
    fn cpu_count(&self) -> u8 {
        2
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            0 => read_z80_regs(&self.main_cpu),
            1 => read_z80_regs(&self.sub_cpu),
            _ => Vec::new(),
        }
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        match cpu_id {
            0 => write_z80_reg(&mut self.main_cpu, name, value),
            1 => write_z80_reg(&mut self.sub_cpu, name, value),
            _ => false,
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        let mut out = Vec::with_capacity(count);
        let mut cur = (addr & 0xFFFF) as u16;
        match cpu_id {
            0 => {
                for _ in 0..count {
                    let ins = disassemble_at(&self.bus, cur);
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
            1 => {
                for _ in 0..count {
                    let ins = disassemble_at(&self.bus.sub, cur);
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
        PC88_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                if off >= self.bus.main_ram.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.main_ram.len() - off);
                out[..n].copy_from_slice(&self.bus.main_ram[off..off + n]);
                n
            }
            1 => {
                if off >= 0x10000 {
                    return 0;
                }
                let n = out.len().min(0x10000 - off);
                for (i, cell) in out.iter_mut().take(n).enumerate() {
                    *cell = self.bus.peek_mem((off + i) as u16);
                }
                n
            }
            2 => {
                if off >= self.bus.video.gvram.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.video.gvram.len() - off);
                out[..n].copy_from_slice(&self.bus.video.gvram[off..off + n]);
                n
            }
            3 => {
                if off >= self.bus.video.tvram.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.video.tvram.len() - off);
                out[..n].copy_from_slice(&self.bus.video.tvram[off..off + n]);
                n
            }
            4 => {
                if off >= self.bus.exram.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.exram.len() - off);
                out[..n].copy_from_slice(&self.bus.exram[off..off + n]);
                n
            }
            5 => {
                if off >= self.bus.sub.ram.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.sub.ram.len() - off);
                out[..n].copy_from_slice(&self.bus.sub.ram[off..off + n]);
                n
            }
            6 => {
                if off >= 24 {
                    return 0;
                }
                let mut raw = [0u8; 24];
                for (i, rgb) in self.bus.video.palette_rgb333.iter().enumerate() {
                    raw[i * 3] = rgb[0];
                    raw[i * 3 + 1] = rgb[1];
                    raw[i * 3 + 2] = rgb[2];
                }
                let n = out.len().min(24 - off);
                out[..n].copy_from_slice(&raw[off..off + n]);
                n
            }
            7 => {
                if off >= 256 {
                    return 0;
                }
                let n = out.len().min(256 - off);
                for (i, cell) in out.iter_mut().take(n).enumerate() {
                    *cell = self.bus.peek_io_port((off + i) as u8);
                }
                n
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                if off >= self.bus.main_ram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.main_ram.len() - off);
                self.bus.main_ram[off..off + n].copy_from_slice(&data[..n]);
                for addr in (off..off + n).step_by(4096) {
                    self.bus.mark_main_ram_dirty(addr);
                }
                if n > 0 {
                    self.bus.mark_main_ram_dirty(off + n - 1);
                }
                n
            }
            1 => {
                if off >= 0x10000 {
                    return 0;
                }
                let n = data.len().min(0x10000 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write_mem((off + i) as u16, b);
                }
                n
            }
            2 => {
                if off >= self.bus.video.gvram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.video.gvram.len() - off);
                self.bus.video.gvram[off..off + n].copy_from_slice(&data[..n]);
                for addr in (off..off + n).step_by(4096) {
                    self.bus.mark_gvram_dirty(addr);
                }
                if n > 0 {
                    self.bus.mark_gvram_dirty(off + n - 1);
                }
                n
            }
            3 => {
                if off >= self.bus.video.tvram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.video.tvram.len() - off);
                self.bus.video.tvram[off..off + n].copy_from_slice(&data[..n]);
                self.bus.mark_tvram_dirty();
                n
            }
            4 => {
                if off >= self.bus.exram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.exram.len() - off);
                self.bus.exram[off..off + n].copy_from_slice(&data[..n]);
                for addr in (off..off + n).step_by(4096) {
                    let bank = addr / EXRAM_BANK_SIZE;
                    if bank < 16 {
                        self.bus.exram_touched_mask |= 1u16 << bank;
                    }
                    self.bus.mark_exram_dirty(addr);
                }
                if n > 0 {
                    let last = off + n - 1;
                    let bank = last / EXRAM_BANK_SIZE;
                    if bank < 16 {
                        self.bus.exram_touched_mask |= 1u16 << bank;
                    }
                    self.bus.mark_exram_dirty(last);
                }
                n
            }
            5 => {
                if off >= self.bus.sub.ram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.sub.ram.len() - off);
                self.bus.sub.ram[off..off + n].copy_from_slice(&data[..n]);
                self.bus.sub.dirty_ram_pages = 0x0F;
                n
            }
            6 => {
                if off >= 24 {
                    return 0;
                }
                let mut raw = [0u8; 24];
                for (i, rgb) in self.bus.video.palette_rgb333.iter().enumerate() {
                    raw[i * 3] = rgb[0];
                    raw[i * 3 + 1] = rgb[1];
                    raw[i * 3 + 2] = rgb[2];
                }
                let n = data.len().min(24 - off);
                raw[off..off + n].copy_from_slice(&data[..n]);
                for i in 0..8usize {
                    self.bus.video.palette_rgb333[i] =
                        [raw[i * 3] & 7, raw[i * 3 + 1] & 7, raw[i * 3 + 2] & 7];
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let vid = &self.bus.video;
        let palettes_rgba: Vec<u32> = (0..8)
            .map(|i| u32::from_be_bytes(vid.palette_rgba(i)))
            .collect();

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from(if vid.analog_palette {
                    "GVRAM (512-Color Analog)"
                } else {
                    "GVRAM (8-Color Digital)"
                }),
                enabled: (vid.port_31 & 0x08) != 0,
                width: PC88_DISPLAY_WIDTH,
                height: PC88_DISPLAY_HEIGHT,
            },
            VideoLayerInfo {
                id: 1,
                name: format!("CRTC Text ({}x{})", vid.crtc.cols, vid.crtc.rows),
                enabled: vid.crtc.display_enabled && (vid.port_53 & 0x01) == 0,
                width: PC88_DISPLAY_WIDTH,
                height: PC88_DISPLAY_HEIGHT,
            },
        ];

        let extra_registers = vec![
            RegisterEntry::new("PORT_30", u32::from(vid.port_30), 8),
            RegisterEntry::new("PORT_31", u32::from(vid.port_31), 8),
            RegisterEntry::new("PORT_32", u32::from(vid.port_32), 8),
            RegisterEntry::new("ALU1_34", u32::from(vid.alu.alu1), 8),
            RegisterEntry::new("ALU2_35", u32::from(vid.alu.alu2), 8),
            RegisterEntry::new("GVRAM_BK", u32::from(vid.gvram_bank), 8),
            RegisterEntry::new("DMAC_CH2", u32::from(vid.dmac.text_dma_addr()), 16),
            RegisterEntry::new("CRTC_ST", u32::from(vid.crtc.status), 8),
            RegisterEntry::new("IRQ_E4", u32::from(self.bus.irq.level_reg), 8),
            RegisterEntry::new("IRQ_E6", u32::from(self.bus.irq.mask_reg), 8),
            RegisterEntry::new("OPN_ST0", u32::from(self.bus.audio.read_port0_status()), 8),
            RegisterEntry::new("OPN_ST1", u32::from(self.bus.audio.read_port1_status()), 8),
            RegisterEntry::new("FDC_MSR", u32::from(self.bus.sub.fdc.read_msr()), 8),
            RegisterEntry::new(
                "FDD_D0_TRK",
                u32::from(self.bus.sub.fdc.physical_track(0).unwrap_or(0)),
                8,
            ),
            RegisterEntry::new(
                "FDD_D1_TRK",
                u32::from(self.bus.sub.fdc.physical_track(1).unwrap_or(0)),
                8,
            ),
            RegisterEntry::new("EXRAM_E2", u32::from(self.bus.exram_ctrl_e2), 8),
            RegisterEntry::new("EXRAM_E3", u32::from(self.bus.exram_bank_e3), 8),
            RegisterEntry::new("KANJI_L1", u32::from(self.bus.kanji_l1_addr), 16),
            RegisterEntry::new("KANJI_L2", u32::from(self.bus.kanji_l2_addr), 16),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: vid.scanline,
            dot: (vid.line_cycles & 0xFFFF) as u16,
            palettes_rgba,
            tile_atlas_width: 0,
            tile_atlas_height: 0,
            tile_atlas_rgba: Vec::new(),
            oam_summary: Vec::new(),
            layers,
            extra_registers,
        }
    }

    fn set_breakpoint(&mut self, cpu_id: u8, addr: u32, kind: BreakpointKind) -> u32 {
        let id = self.next_bp_id;
        self.next_bp_id = self.next_bp_id.saturating_add(1);
        self.breakpoints.push(Breakpoint {
            id,
            cpu_id: cpu_id.min(1),
            addr: addr & 0xFFFF,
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
