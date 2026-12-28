// SPDX-License-Identifier: MIT
//! Full `DebugInspector` implementation for `NesMachine` (6502 regs, disassembly, memory regions,
//! `VideoDebugSnapshot` with pattern tables/nametables/OAM/palettes, and software breakpoints).

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_6502::{disassemble_at, Bus6502};

use crate::NesMachine;

/// Static inspectable NES memory regions aligned with `apps/cli` (`test-suite`, TUI, GDB) and
/// `CheatEngine` (region 0 = WRAM).
pub static NES_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM",
        base_addr: 0x0000,
        size: 0x0800,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "PRG_RAM",
        base_addr: 0x6000,
        size: 0x2000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "CPU_BUS",
        base_addr: 0x0000,
        size: 0x10000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "VRAM",
        base_addr: 0x2000,
        size: 0x1000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "OAM",
        base_addr: 0x0000,
        size: 0x0100,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "PALETTE",
        base_addr: 0x3F00,
        size: 0x0020,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "PRG_ROM",
        base_addr: 0x8000,
        size: 0x8000,
        writable: false,
    },
    MemoryRegionDesc {
        id: 7,
        name: "CHR",
        base_addr: 0x0000,
        size: 0x2000,
        writable: true,
    },
];

impl DebugInspector for NesMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        vec![
            RegisterEntry::new("PC", u32::from(self.cpu.pc), 16),
            RegisterEntry::new("A", u32::from(self.cpu.a), 8),
            RegisterEntry::new("X", u32::from(self.cpu.x), 8),
            RegisterEntry::new("Y", u32::from(self.cpu.y), 8),
            RegisterEntry::new("SP", u32::from(self.cpu.sp), 8),
            RegisterEntry::new("P", u32::from(self.cpu.p), 8),
            RegisterEntry::new("CYC", (self.cpu.cycles & 0xFFFF_FFFF) as u32, 32),
        ]
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        if name.eq_ignore_ascii_case("PC") {
            self.cpu.pc = (value & 0xFFFF) as u16;
            true
        } else if name.eq_ignore_ascii_case("A") {
            self.cpu.a = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("X") {
            self.cpu.x = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("Y") {
            self.cpu.y = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("SP") || name.eq_ignore_ascii_case("S") {
            self.cpu.sp = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("P") || name.eq_ignore_ascii_case("FLAGS") {
            self.cpu.set_p((value & 0xFF) as u8);
            true
        } else {
            false
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        let mut cur = (addr & 0xFFFF) as u16;
        for _ in 0..count {
            let ins = disassemble_at(&self.bus, cur);
            let mut bytes = [0u8; 8];
            bytes[0..3].copy_from_slice(&ins.bytes);
            out.push(DisasmLine {
                addr: u32::from(cur),
                bytes,
                byte_len: ins.len,
                text: ins.format_text(),
            });
            cur = cur.wrapping_add(u16::from(ins.len.max(1)));
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        NES_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                // WRAM (2 KiB)
                if off >= self.bus.wram.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.wram.len() - off);
                out[..n].copy_from_slice(&self.bus.wram[off..off + n]);
                n
            }
            1 => {
                // PRG_RAM ($6000..$7FFF+)
                let Some(cart) = self.bus.cart.as_ref() else {
                    return 0;
                };
                if off >= cart.prg_ram.len() {
                    return 0;
                }
                let n = out.len().min(cart.prg_ram.len() - off);
                out[..n].copy_from_slice(&cart.prg_ram[off..off + n]);
                n
            }
            2 => {
                // Full 64 KiB CPU_BUS (side-effect-free peek)
                if off >= 0x10000 {
                    return 0;
                }
                let n = out.len().min(0x10000 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek((off + i) as u16);
                }
                n
            }
            3 => {
                // VRAM / Nametables (CIRAM)
                if off >= self.bus.ppu.ciram.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.ppu.ciram.len() - off);
                out[..n].copy_from_slice(&self.bus.ppu.ciram[off..off + n]);
                n
            }
            4 => {
                // OAM (256 bytes)
                if off >= self.bus.ppu.oam.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.ppu.oam.len() - off);
                out[..n].copy_from_slice(&self.bus.ppu.oam[off..off + n]);
                n
            }
            5 => {
                // Palette RAM (32 bytes)
                if off >= self.bus.ppu.palette_ram.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.ppu.palette_ram.len() - off);
                out[..n].copy_from_slice(&self.bus.ppu.palette_ram[off..off + n]);
                n
            }
            6 => {
                // Mapped PRG_ROM ($8000..=$FFFF)
                if off >= 0x8000 {
                    return 0;
                }
                let n = out.len().min(0x8000 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek((0x8000 + off + i) as u16);
                }
                n
            }
            7 => {
                // Mapped CHR pattern space ($0000..=$1FFF)
                if off >= 0x2000 {
                    return 0;
                }
                let n = out.len().min(0x2000 - off);
                let cart = self.bus.cart.as_ref();
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = cart.map_or(0, |c| {
                        c.peek_chr((off + i) as u16, &self.bus.ppu.ciram, false)
                    });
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
                if off >= self.bus.wram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.wram.len() - off);
                self.bus.wram[off..off + n].copy_from_slice(&data[..n]);
                self.bus.fastmem.dirty_bitset_mut().mark_dirty(0);
                n
            }
            1 => {
                let Some(cart) = self.bus.cart.as_mut() else {
                    return 0;
                };
                if off >= cart.prg_ram.len() {
                    return 0;
                }
                let n = data.len().min(cart.prg_ram.len() - off);
                cart.prg_ram[off..off + n].copy_from_slice(&data[..n]);
                cart.prg_ram_dirty = true;
                self.bus
                    .fastmem
                    .dirty_bitset_mut()
                    .mark_dirty(1 + ((off >> 12) & 0x0F));
                n
            }
            2 => {
                if off >= 0x10000 {
                    return 0;
                }
                let n = data.len().min(0x10000 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    let addr = (off + i) as u16;
                    if addr < 0x2000 {
                        self.bus.wram[usize::from(addr & 0x07FF)] = b;
                        self.bus.fastmem.dirty_bitset_mut().mark_dirty(0);
                    } else if (0x6000..=0x7FFF).contains(&addr) {
                        if let Some(cart) = self.bus.cart.as_mut() {
                            let idx = usize::from(addr & 0x1FFF) % cart.prg_ram.len().max(1);
                            if let Some(cell) = cart.prg_ram.get_mut(idx) {
                                *cell = b;
                                cart.prg_ram_dirty = true;
                            }
                        }
                    }
                }
                n
            }
            3 => {
                if off >= self.bus.ppu.ciram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.ppu.ciram.len() - off);
                self.bus.ppu.ciram[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            4 => {
                if off >= self.bus.ppu.oam.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.ppu.oam.len() - off);
                self.bus.ppu.oam[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            5 => {
                if off >= self.bus.ppu.palette_ram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.ppu.palette_ram.len() - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.ppu.palette_ram[off + i] = b & 0x3F;
                }
                n
            }
            7 => {
                if off >= 0x2000 {
                    return 0;
                }
                let n = data.len().min(0x2000 - off);
                if let Some(cart) = self.bus.cart.as_mut() {
                    for (i, &b) in data.iter().take(n).enumerate() {
                        cart.write_chr((off + i) as u16, b, &mut self.bus.ppu.ciram);
                    }
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let ppu = &self.bus.ppu;
        let emp = (ppu.mask >> 5) & 0x07;
        let palettes_rgba: Vec<u32> = ppu
            .palette_ram
            .iter()
            .map(|&c| self.bus.palette.lookup_packed_rgba(c, emp))
            .collect();

        let tile_atlas_rgba = ppu.render_pattern_atlas(self.bus.cart.as_ref(), &self.bus.palette);

        let mut oam_summary = Vec::with_capacity(64);
        for i in 0..64usize {
            let base = i * 4;
            let y = ppu.oam[base];
            let tile = ppu.oam[base + 1];
            let attr = ppu.oam[base + 2];
            let x = ppu.oam[base + 3];
            oam_summary.push(format!(
                "#{i:02} X:{x:03} Y:{y:03} T:${tile:02X} P:{} {}",
                attr & 3,
                if (attr & 0x20) != 0 { "BG" } else { "FG" }
            ));
        }

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from("Background"),
                enabled: (ppu.mask & 0x08) != 0,
                width: 256,
                height: 240,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("Sprites"),
                enabled: (ppu.mask & 0x10) != 0,
                width: 256,
                height: 240,
            },
        ];

        let extra_registers = vec![
            RegisterEntry::new("PPUCTRL", u32::from(ppu.ctrl), 8),
            RegisterEntry::new("PPUMASK", u32::from(ppu.mask), 8),
            RegisterEntry::new("PPUSTATUS", u32::from(ppu.cpu_peek(2)), 8),
            RegisterEntry::new("OAMADDR", u32::from(ppu.oam_addr), 8),
            RegisterEntry::new("VRAM_V", u32::from(ppu.v), 16),
            RegisterEntry::new("VRAM_T", u32::from(ppu.t), 16),
            RegisterEntry::new("FINE_X", u32::from(ppu.fine_x), 8),
        ];

        VideoDebugSnapshot {
            frame: ppu.frame,
            scanline: ppu.scanline,
            dot: ppu.dot,
            palettes_rgba,
            tile_atlas_width: 256,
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
