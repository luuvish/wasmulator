// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`SnesMachine`]:
//! - `cpu_id == 0`: Main 5A22 WDC 65C816 registers & 24-bit disassembly.
//! - `cpu_id == 1`: Sony SPC700 audio CPU registers & 16-bit disassembly.
//! - `cpu_id == 2`: Active coprocessor registers (DSP-1..4, SuperFX, SA-1, Cx4, S-DD1, OBC1)
//!   and SA-1 65C816 disassembly when SA-1 is active.
//! - Inspectable memory regions: `WRAM`, `VRAM`, `CGRAM`, `OAM`, `ARAM`, `SRAM`, `BUS24`.
//! - Execution & memory breakpoints, BG1..BG4/OBJ debug layer visibility, and [`VideoDebugSnapshot`].

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_65816::disassemble_at as disasm_65816;

use crate::bus::{ActiveCoprocessor, WRAM_BYTES, WRAM_PAGES};
use crate::machine::SnesMachine;
use crate::ppu::{layer_mask, tile_cache::bgr555_to_rgba, CGRAM_BYTES, OAM_BYTES, VRAM_BYTES};

/// Static inspectable SNES memory regions aligned with `CheatEngine`, TUI, Web RAM Search, and GDB.
pub static SNES_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM",
        base_addr: 0x7E_0000,
        size: WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "VRAM",
        base_addr: 0x0000,
        size: VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "CGRAM",
        base_addr: 0x0000,
        size: CGRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "OAM",
        base_addr: 0x0000,
        size: OAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "ARAM",
        base_addr: 0x0000,
        size: 0x1_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "SRAM",
        base_addr: 0x0000,
        size: 0x4_0000, // Up to 256 KiB (clamped dynamically to active SRAM / BW-RAM / GSU-RAM)
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "BUS24",
        base_addr: 0x00_0000,
        size: 0x0100_0000, // Full 16 MiB 24-bit SNES address space
        writable: true,
    },
];

impl DebugInspector for SnesMachine {
    fn cpu_count(&self) -> u8 {
        if self.bus.coproc.is_present() {
            3
        } else {
            2
        }
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            // 5A22 WDC 65C816 Main CPU
            0 => vec![
                RegisterEntry::new("A", u32::from(self.cpu.a()), 16),
                RegisterEntry::new("X", u32::from(self.cpu.x()), 16),
                RegisterEntry::new("Y", u32::from(self.cpu.y()), 16),
                RegisterEntry::new("S", u32::from(self.cpu.s()), 16),
                RegisterEntry::new("D", u32::from(self.cpu.d()), 16),
                RegisterEntry::new("PC", u32::from(self.cpu.pc()), 16),
                RegisterEntry::new("PBR", u32::from(self.cpu.pbr()), 8),
                RegisterEntry::new("DBR", u32::from(self.cpu.dbr()), 8),
                RegisterEntry::new("P", u32::from(self.cpu.p()), 8),
                RegisterEntry::new("E", u32::from(self.cpu.emulation()), 1),
                RegisterEntry::new("WAI", u32::from(self.cpu.waiting()), 1),
                RegisterEntry::new("STP", u32::from(self.cpu.stopped()), 1),
                RegisterEntry::new("CYC", (self.bus.master_cycles & 0xFFFF_FFFF) as u32, 32),
            ],
            // Sony SPC700 Audio CPU
            1 => {
                let spc = &self.bus.apu.cpu;
                let cpu_in = self.bus.apu.cpu_to_apu_ports();
                let apu_out = self.bus.apu.apu_to_cpu_ports();
                vec![
                    RegisterEntry::new("A", u32::from(spc.a), 8),
                    RegisterEntry::new("X", u32::from(spc.x), 8),
                    RegisterEntry::new("Y", u32::from(spc.y), 8),
                    RegisterEntry::new("SP", u32::from(spc.sp), 8),
                    RegisterEntry::new("PC", u32::from(spc.pc), 16),
                    RegisterEntry::new("PSW", u32::from(spc.psw), 8),
                    RegisterEntry::new("IPL", u32::from(self.bus.apu.ipl_enabled()), 1),
                    RegisterEntry::new("PORT_IN", u32::from_le_bytes(cpu_in), 32),
                    RegisterEntry::new("PORT_OUT", u32::from_le_bytes(apu_out), 32),
                    RegisterEntry::new(
                        "CYC",
                        (self.bus.apu.total_cycles() & 0xFFFF_FFFF) as u32,
                        32,
                    ),
                ]
            }
            // Active cartridge enhancement coprocessor
            2 => self.bus.coproc.debug_registers(),
            _ => Vec::new(),
        }
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        let v16 = (value & 0xFFFF) as u16;
        let v8 = (value & 0xFF) as u8;
        match cpu_id {
            0 => {
                if name.eq_ignore_ascii_case("A") || name.eq_ignore_ascii_case("C") {
                    self.cpu.set_a(v16);
                } else if name.eq_ignore_ascii_case("X") {
                    self.cpu.set_x(v16);
                } else if name.eq_ignore_ascii_case("Y") {
                    self.cpu.set_y(v16);
                } else if name.eq_ignore_ascii_case("S") || name.eq_ignore_ascii_case("SP") {
                    self.cpu.set_s(v16);
                } else if name.eq_ignore_ascii_case("D") {
                    self.cpu.set_d(v16);
                } else if name.eq_ignore_ascii_case("PC") {
                    self.cpu.set_pc(v16);
                } else if name.eq_ignore_ascii_case("PBR") || name.eq_ignore_ascii_case("K") {
                    self.cpu.set_pbr(v8);
                } else if name.eq_ignore_ascii_case("DBR") || name.eq_ignore_ascii_case("B") {
                    self.cpu.set_dbr(v8);
                } else if name.eq_ignore_ascii_case("P") {
                    self.cpu.set_p(v8);
                } else if name.eq_ignore_ascii_case("E") {
                    self.cpu.set_emulation(v8 != 0);
                } else {
                    return false;
                }
                true
            }
            1 => {
                let spc = &mut self.bus.apu.cpu;
                if name.eq_ignore_ascii_case("A") {
                    spc.a = v8;
                } else if name.eq_ignore_ascii_case("X") {
                    spc.x = v8;
                } else if name.eq_ignore_ascii_case("Y") {
                    spc.y = v8;
                } else if name.eq_ignore_ascii_case("SP") {
                    spc.sp = v8;
                } else if name.eq_ignore_ascii_case("PC") {
                    spc.pc = v16;
                } else if name.eq_ignore_ascii_case("PSW") {
                    spc.psw = v8;
                } else {
                    return false;
                }
                true
            }
            _ => false,
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        let mut out = Vec::with_capacity(count);
        match cpu_id {
            0 => {
                let pbr = ((addr >> 16) & 0xFF) as u8;
                let mut pc = (addr & 0xFFFF) as u16;
                let fm = self.cpu.flag_m();
                let fx = self.cpu.flag_x();
                for _ in 0..count {
                    let ins = disasm_65816(&self.bus, pbr, pc, fm, fx);
                    let mut bytes = [0u8; 8];
                    bytes[0..4].copy_from_slice(&ins.bytes);
                    out.push(DisasmLine {
                        addr: (u32::from(pbr) << 16) | u32::from(pc),
                        bytes,
                        byte_len: ins.len,
                        text: ins.format_text(),
                    });
                    pc = pc.wrapping_add(u16::from(ins.len.max(1)));
                }
            }
            1 => {
                let mut pc = (addr & 0xFFFF) as u16;
                for _ in 0..count {
                    let ins = self.bus.apu.disassemble_at(pc);
                    let mut bytes = [0u8; 8];
                    bytes[0..3].copy_from_slice(&ins.bytes);
                    out.push(DisasmLine {
                        addr: u32::from(pc),
                        bytes,
                        byte_len: ins.len,
                        text: ins.format_text(),
                    });
                    pc = pc.wrapping_add(u16::from(ins.len.max(1)));
                }
            }
            2 => {
                if let ActiveCoprocessor::Sa1(sa1) = &self.bus.coproc {
                    let rom = self
                        .bus
                        .cart
                        .as_ref()
                        .map_or(&[][..], crate::cartridge::Cartridge::rom);
                    let pbr = ((addr >> 16) & 0xFF) as u8;
                    let mut pc = (addr & 0xFFFF) as u16;
                    for _ in 0..count {
                        let ins = sa1.disassemble_at(pbr, pc, rom);
                        let mut bytes = [0u8; 8];
                        bytes[0..4].copy_from_slice(&ins.bytes);
                        out.push(DisasmLine {
                            addr: (u32::from(pbr) << 16) | u32::from(pc),
                            bytes,
                            byte_len: ins.len,
                            text: ins.format_text(),
                        });
                        pc = pc.wrapping_add(u16::from(ins.len.max(1)));
                    }
                }
            }
            _ => {}
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        SNES_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            // 0: WRAM (128 KiB)
            0 => {
                if off >= WRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(WRAM_BYTES - off);
                out[..n].copy_from_slice(&self.bus.wram[off..off + n]);
                n
            }
            // 1: VRAM (64 KiB)
            1 => {
                let vram = self.bus.ppu.vram_bytes();
                if off >= vram.len() {
                    return 0;
                }
                let n = out.len().min(vram.len() - off);
                out[..n].copy_from_slice(&vram[off..off + n]);
                n
            }
            // 2: CGRAM (512 B)
            2 => {
                let cgram = self.bus.ppu.cgram_bytes();
                if off >= cgram.len() {
                    return 0;
                }
                let n = out.len().min(cgram.len() - off);
                out[..n].copy_from_slice(&cgram[off..off + n]);
                n
            }
            // 3: OAM (544 B)
            3 => {
                let oam = self.bus.ppu.oam_bytes();
                if off >= oam.len() {
                    return 0;
                }
                let n = out.len().min(oam.len() - off);
                out[..n].copy_from_slice(&oam[off..off + n]);
                n
            }
            // 4: ARAM (64 KiB)
            4 => {
                let aram = self.bus.apu.aram();
                if off >= aram.len() {
                    return 0;
                }
                let n = out.len().min(aram.len() - off);
                out[..n].copy_from_slice(&aram[off..off + n]);
                n
            }
            // 5: SRAM / BW-RAM / SuperFX RAM / OBC1 SRAM
            5 => {
                let slice: &[u8] = match &self.bus.coproc {
                    ActiveCoprocessor::Sa1(sa1) => sa1.bwram(),
                    ActiveCoprocessor::SuperFx(sfx) => sfx.ram(),
                    ActiveCoprocessor::Obc1(obc1) => obc1.sram(),
                    _ => self
                        .bus
                        .cart
                        .as_ref()
                        .map_or(&[][..], crate::cartridge::Cartridge::sram),
                };
                if off >= slice.len() {
                    return 0;
                }
                let n = out.len().min(slice.len() - off);
                out[..n].copy_from_slice(&slice[off..off + n]);
                n
            }
            // 6: BUS24 (full 16 MiB 24-bit SNES address space, side-effect-free peek)
            6 => {
                if off >= 0x0100_0000 {
                    return 0;
                }
                let n = out.len().min(0x0100_0000 - off);
                for (i, cell) in out.iter_mut().take(n).enumerate() {
                    *cell = self.bus.peek_24((off + i) as u32);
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
                if off >= WRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(WRAM_BYTES - off);
                self.bus.wram[off..off + n].copy_from_slice(&data[..n]);
                for byte_off in (off..off + n).step_by(4096) {
                    self.bus
                        .fastmem
                        .dirty_bitset_mut()
                        .mark_dirty(byte_off >> 12);
                }
                if n > 0 {
                    self.bus
                        .fastmem
                        .dirty_bitset_mut()
                        .mark_dirty((off + n - 1) >> 12);
                }
                n
            }
            1 => self.bus.ppu.write_vram_debug(off, data),
            2 => self.bus.ppu.write_cgram_debug(off, data),
            3 => self.bus.ppu.write_oam_debug(off, data),
            4 => {
                let aram = self.bus.apu.aram_mut();
                if off >= aram.len() {
                    return 0;
                }
                let n = data.len().min(aram.len() - off);
                aram[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            5 => {
                let written = match &mut self.bus.coproc {
                    ActiveCoprocessor::Sa1(sa1) => {
                        let ram = sa1.bwram_mut();
                        if off >= ram.len() {
                            0
                        } else {
                            let n = data.len().min(ram.len() - off);
                            ram[off..off + n].copy_from_slice(&data[..n]);
                            n
                        }
                    }
                    ActiveCoprocessor::SuperFx(sfx) => {
                        let ram = sfx.ram_mut();
                        if off >= ram.len() {
                            0
                        } else {
                            let n = data.len().min(ram.len() - off);
                            ram[off..off + n].copy_from_slice(&data[..n]);
                            self.bus.coproc_sram_dirty = true;
                            n
                        }
                    }
                    ActiveCoprocessor::Obc1(obc1) => {
                        let ram = obc1.sram_mut();
                        if off >= ram.len() {
                            0
                        } else {
                            let n = data.len().min(ram.len() - off);
                            ram[off..off + n].copy_from_slice(&data[..n]);
                            self.bus.coproc_sram_dirty = true;
                            n
                        }
                    }
                    _ => {
                        if let Some(cart) = self.bus.cart.as_mut() {
                            let sram = cart.sram_mut();
                            if off >= sram.len() {
                                0
                            } else {
                                let n = data.len().min(sram.len() - off);
                                sram[off..off + n].copy_from_slice(&data[..n]);
                                n
                            }
                        } else {
                            0
                        }
                    }
                };
                if written > 0 {
                    for byte_off in (off..off + written).step_by(4096) {
                        self.bus
                            .fastmem
                            .dirty_bitset_mut()
                            .mark_dirty(WRAM_PAGES + (byte_off >> 12).min(63));
                    }
                }
                written
            }
            6 => {
                if off >= 0x0100_0000 {
                    return 0;
                }
                let n = data.len().min(0x0100_0000 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    let addr = (off + i) as u32;
                    let _ = self.bus.fastmem.write_u8(addr, b, &mut self.bus.wram);
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let ppu = &self.bus.ppu;
        let regs = &ppu.regs;
        let (w, h) = ppu.presented_dimensions();

        let palettes_rgba: Vec<u32> = ppu
            .cgram_u16()
            .iter()
            .map(|&bgr555| {
                let [r, g, b, a] = bgr555_to_rgba(bgr555, 15);
                u32::from_be_bytes([r, g, b, a])
            })
            .collect();

        let tile_atlas_rgba = ppu.render_tile_atlas_rgba();

        // Summarize all 128 OAM sprites.
        let oam = ppu.oam_bytes();
        let mut oam_summary = Vec::with_capacity(128);
        for i in 0..128usize {
            let x_lo = oam[i * 4];
            let y = oam[i * 4 + 1];
            let tile = oam[i * 4 + 2];
            let attr = oam[i * 4 + 3];
            let hi = (oam[512 + (i >> 2)] >> ((i & 3) * 2)) & 0x03;
            let x = i16::from(x_lo) | if (hi & 1) != 0 { -256 } else { 0 };
            let sz = if (hi & 2) != 0 { 'L' } else { 'S' };
            oam_summary.push(format!(
                "#{i:03} X:{x:04} Y:{y:03} T:${tile:02X} A:${attr:02X} {sz}"
            ));
        }

        let dmask = ppu.debug_layer_mask();
        let active_screens = regs.tm | regs.ts;
        let bg_mode = regs.bg_mode();
        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: format!("BG1 (Mode {bg_mode})"),
                enabled: (active_screens & 0x01) != 0 && (dmask & layer_mask::BG1) != 0,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("BG2"),
                enabled: (active_screens & 0x02) != 0 && (dmask & layer_mask::BG2) != 0,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 2,
                name: String::from("BG3"),
                enabled: (active_screens & 0x04) != 0 && (dmask & layer_mask::BG3) != 0,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 3,
                name: String::from("BG4"),
                enabled: (active_screens & 0x08) != 0 && (dmask & layer_mask::BG4) != 0,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 4,
                name: String::from("OBJ (Sprites)"),
                enabled: (active_screens & 0x10) != 0 && (dmask & layer_mask::OBJ) != 0,
                width: w,
                height: h,
            },
        ];

        let mut extra_registers = vec![
            RegisterEntry::new("INIDISP", u32::from(regs.inidisp), 8),
            RegisterEntry::new("OBSEL", u32::from(regs.obsel), 8),
            RegisterEntry::new("BGMODE", u32::from(regs.bgmode), 8),
            RegisterEntry::new("MOSAIC", u32::from(regs.mosaic), 8),
            RegisterEntry::new("TM", u32::from(regs.tm), 8),
            RegisterEntry::new("TS", u32::from(regs.ts), 8),
            RegisterEntry::new("CGWSEL", u32::from(regs.cgwsel), 8),
            RegisterEntry::new("CGADSUB", u32::from(regs.cgadsub), 8),
            RegisterEntry::new("SETINI", u32::from(regs.setini), 8),
            RegisterEntry::new("NMITIMEN", u32::from(self.bus.nmitimen), 8),
            RegisterEntry::new("HDMAEN", u32::from(self.bus.dma.hdma_enable), 8),
            RegisterEntry::new("MEMSEL", u32::from(self.bus.memsel), 8),
            RegisterEntry::new("LAYER_MASK", u32::from(dmask), 5),
        ];
        if self.bus.coproc.is_present() {
            extra_registers.extend(self.bus.coproc.debug_registers());
        }

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: self.bus.scanline,
            dot: (self.bus.line_cycle >> 2) as u16,
            palettes_rgba,
            tile_atlas_width: 128,
            tile_atlas_height: 128,
            tile_atlas_rgba,
            oam_summary,
            layers,
            extra_registers,
        }
    }

    fn set_breakpoint(&mut self, cpu_id: u8, addr: u32, kind: BreakpointKind) -> u32 {
        let id = self.next_bp_id;
        self.next_bp_id = self.next_bp_id.saturating_add(1);
        self.breakpoints.push(Breakpoint {
            id,
            cpu_id,
            addr: addr & 0x00FF_FFFF,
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
