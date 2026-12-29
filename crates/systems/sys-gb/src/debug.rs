// SPDX-License-Identifier: MIT
//! Full [`wasmulator_core_api::DebugInspector`] implementation for [`crate::GbMachine`]:
//! SM83 register inspection & editing, side-effect-free SM83 disassembly, inspectable memory
//! regions (`WRAM`, `SRAM`, `CPU_BUS`, `VRAM`, `OAM`, `HRAM`, `IO`, `ROM`), PPU tile/OAM/palette
//! video snapshot, and software breakpoints.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_sm83::{disassemble_at, BusSm83};

use crate::bus::{HRAM_BYTES, WRAM_BYTES};
use crate::machine::GbMachine;
use crate::profile::{GB_DISPLAY_HEIGHT, GB_DISPLAY_WIDTH};

/// Static inspectable GB / GBC memory regions aligned with `apps/cli` (`test-suite`, TUI, GDB),
/// `apps/web` RAM Search (`region 0 = WRAM`), and `GbGameSharkDecoder`.
pub static GB_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM",
        base_addr: 0xC000,
        size: WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "SRAM",
        base_addr: 0xA000,
        size: 0x20000,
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
        base_addr: 0x8000,
        size: 0x4000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "OAM",
        base_addr: 0xFE00,
        size: 0x00A0,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "HRAM",
        base_addr: 0xFF80,
        size: HRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "IO",
        base_addr: 0xFF00,
        size: 0x0080,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "ROM",
        base_addr: 0x0000,
        size: 0x8000,
        writable: false,
    },
];

impl DebugInspector for GbMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        vec![
            RegisterEntry::new("PC", u32::from(self.cpu.pc), 16),
            RegisterEntry::new("SP", u32::from(self.cpu.sp), 16),
            RegisterEntry::new("AF", u32::from(self.cpu.af()), 16),
            RegisterEntry::new("BC", u32::from(self.cpu.bc()), 16),
            RegisterEntry::new("DE", u32::from(self.cpu.de()), 16),
            RegisterEntry::new("HL", u32::from(self.cpu.hl()), 16),
            RegisterEntry::new("A", u32::from(self.cpu.a), 8),
            RegisterEntry::new("F", u32::from(self.cpu.f), 8),
            RegisterEntry::new("B", u32::from(self.cpu.b), 8),
            RegisterEntry::new("C", u32::from(self.cpu.c), 8),
            RegisterEntry::new("D", u32::from(self.cpu.d), 8),
            RegisterEntry::new("E", u32::from(self.cpu.e), 8),
            RegisterEntry::new("H", u32::from(self.cpu.h), 8),
            RegisterEntry::new("L", u32::from(self.cpu.l), 8),
            RegisterEntry::new("IME", u32::from(self.cpu.ime), 8),
            RegisterEntry::new("IE", u32::from(self.bus.ie_reg), 8),
            RegisterEntry::new("IF", u32::from(self.bus.if_reg), 8),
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
        } else if name.eq_ignore_ascii_case("SP") {
            self.cpu.sp = (value & 0xFFFF) as u16;
            true
        } else if name.eq_ignore_ascii_case("AF") {
            self.cpu.set_af((value & 0xFFFF) as u16);
            true
        } else if name.eq_ignore_ascii_case("BC") {
            self.cpu.set_bc((value & 0xFFFF) as u16);
            true
        } else if name.eq_ignore_ascii_case("DE") {
            self.cpu.set_de((value & 0xFFFF) as u16);
            true
        } else if name.eq_ignore_ascii_case("HL") {
            self.cpu.set_hl((value & 0xFFFF) as u16);
            true
        } else if name.eq_ignore_ascii_case("A") {
            self.cpu.a = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("F") {
            self.cpu.set_f((value & 0xFF) as u8);
            true
        } else if name.eq_ignore_ascii_case("B") {
            self.cpu.b = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("C") {
            self.cpu.c = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("D") {
            self.cpu.d = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("E") {
            self.cpu.e = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("H") {
            self.cpu.h = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("L") {
            self.cpu.l = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("IME") {
            self.cpu.ime = (value & 1) != 0;
            true
        } else if name.eq_ignore_ascii_case("IE") {
            self.bus.ie_reg = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("IF") {
            self.bus.if_reg = (value & 0x1F) as u8;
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
            bytes[..3].copy_from_slice(&ins.bytes);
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
        GB_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                // WRAM (8 banks × 4 KiB = 32 KiB)
                if off >= self.bus.wram.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.wram.len() - off);
                out[..n].copy_from_slice(&self.bus.wram[off..off + n]);
                n
            }
            1 => {
                // Cartridge SRAM
                let Some(cart) = self.bus.cart.as_ref() else {
                    return 0;
                };
                if off >= cart.ram.len() {
                    return 0;
                }
                let n = out.len().min(cart.ram.len() - off);
                out[..n].copy_from_slice(&cart.ram[off..off + n]);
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
                // VRAM (Bank 0 = 0x0000..0x1FFF, Bank 1 = 0x2000..0x3FFF)
                if off >= self.bus.ppu.vram.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.ppu.vram.len() - off);
                out[..n].copy_from_slice(&self.bus.ppu.vram[off..off + n]);
                n
            }
            4 => {
                // OAM (160 bytes)
                if off >= self.bus.ppu.oam.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.ppu.oam.len() - off);
                out[..n].copy_from_slice(&self.bus.ppu.oam[off..off + n]);
                n
            }
            5 => {
                // HRAM (127 bytes)
                if off >= self.bus.hram.len() {
                    return 0;
                }
                let n = out.len().min(self.bus.hram.len() - off);
                out[..n].copy_from_slice(&self.bus.hram[off..off + n]);
                n
            }
            6 => {
                // IO registers ($FF00..=$FF7F)
                if off >= 0x80 {
                    return 0;
                }
                let n = out.len().min(0x80 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek((0xFF00 + off + i) as u16);
                }
                n
            }
            7 => {
                // Mapped Cartridge ROM ($0000..=$7FFF)
                if off >= 0x8000 {
                    return 0;
                }
                let n = out.len().min(0x8000 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek((off + i) as u16);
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
                for page in (off >> 12)..=((off + n.saturating_sub(1)) >> 12) {
                    self.bus.fastmem.dirty_bitset_mut().mark_dirty(page);
                }
                n
            }
            1 => {
                let Some(cart) = self.bus.cart.as_mut() else {
                    return 0;
                };
                if off >= cart.ram.len() {
                    return 0;
                }
                let n = data.len().min(cart.ram.len() - off);
                cart.ram[off..off + n].copy_from_slice(&data[..n]);
                cart.ram_dirty = true;
                for page in (off >> 12)..=((off + n.saturating_sub(1)) >> 12) {
                    self.bus
                        .fastmem
                        .dirty_bitset_mut()
                        .mark_dirty(12 + (page & 31));
                }
                n
            }
            2 => {
                if off >= 0x10000 {
                    return 0;
                }
                let n = data.len().min(0x10000 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.poke_ram_bus((off + i) as u16, b);
                }
                n
            }
            3 => {
                if off >= self.bus.ppu.vram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.ppu.vram.len() - off);
                self.bus.ppu.vram[off..off + n].copy_from_slice(&data[..n]);
                for page in (off >> 12)..=((off + n.saturating_sub(1)) >> 12) {
                    self.bus.fastmem.dirty_bitset_mut().mark_dirty(8 + page);
                }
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
                if off >= self.bus.hram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.hram.len() - off);
                self.bus.hram[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            6 => {
                if off >= 0x80 {
                    return 0;
                }
                let n = data.len().min(0x80 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write((0xFF00 + off + i) as u16, b);
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let ppu = &self.bus.ppu;
        let mut palettes_rgba = Vec::with_capacity(64);
        if ppu.mode_kind.is_cgb_hardware() {
            for cram in [&ppu.bg_cram, &ppu.obj_cram] {
                for pair in cram.chunks_exact(2) {
                    let rgb555 = u16::from_le_bytes([pair[0], pair[1]]);
                    let rgba = ppu.color_lut.lookup(rgb555, ppu.color_correction);
                    palettes_rgba.push(u32::from_le_bytes(rgba));
                }
            }
        } else {
            for &reg in &[ppu.bgp, ppu.obp0, ppu.obp1] {
                for i in 0..4u8 {
                    let shade = (reg >> (i * 2)) & 3;
                    let c = ppu.dmg_palette[usize::from(shade)];
                    palettes_rgba.push(u32::from_le_bytes([c[0], c[1], c[2], 0xFF]));
                }
            }
        }

        let tile_atlas_rgba = ppu.render_tile_atlas();

        let mut oam_summary = Vec::with_capacity(40);
        for i in 0..40usize {
            let base = i * 4;
            let y = ppu.oam[base];
            let x = ppu.oam[base + 1];
            let tile = ppu.oam[base + 2];
            let attr = ppu.oam[base + 3];
            oam_summary.push(format!(
                "#{i:02} X:{x:03} Y:{y:03} T:${tile:02X} P:{} {}",
                if ppu.mode_kind.is_cgb_native() {
                    attr & 7
                } else {
                    (attr >> 4) & 1
                },
                if (attr & 0x80) != 0 { "BG" } else { "FG" }
            ));
        }

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from("Background"),
                enabled: ppu.mode_kind.is_cgb_native() || (ppu.lcdc & 0x01) != 0,
                width: GB_DISPLAY_WIDTH as u16,
                height: GB_DISPLAY_HEIGHT as u16,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("Window"),
                enabled: (ppu.lcdc & 0x20) != 0,
                width: GB_DISPLAY_WIDTH as u16,
                height: GB_DISPLAY_HEIGHT as u16,
            },
            VideoLayerInfo {
                id: 2,
                name: String::from("Objects"),
                enabled: (ppu.lcdc & 0x02) != 0,
                width: GB_DISPLAY_WIDTH as u16,
                height: GB_DISPLAY_HEIGHT as u16,
            },
        ];

        let (rom_bank_0, rom_bank_1) = self
            .bus
            .cart
            .as_ref()
            .map_or((0, 0), |c| c.active_rom_banks());
        let extra_registers = vec![
            RegisterEntry::new("LCDC", u32::from(ppu.lcdc), 8),
            RegisterEntry::new("STAT", u32::from(ppu.read_reg(0xFF41)), 8),
            RegisterEntry::new("SCX", u32::from(ppu.scx), 8),
            RegisterEntry::new("SCY", u32::from(ppu.scy), 8),
            RegisterEntry::new("LY", u32::from(ppu.ly), 8),
            RegisterEntry::new("LYC", u32::from(ppu.lyc), 8),
            RegisterEntry::new("WX", u32::from(ppu.wx), 8),
            RegisterEntry::new("WY", u32::from(ppu.wy), 8),
            RegisterEntry::new("BGP", u32::from(ppu.bgp), 8),
            RegisterEntry::new("VBK", u32::from(ppu.vbk), 8),
            RegisterEntry::new("SVBK", u32::from(self.bus.svbk), 8),
            RegisterEntry::new("ROM0", rom_bank_0 as u32, 16),
            RegisterEntry::new("ROM1", rom_bank_1 as u32, 16),
        ];

        VideoDebugSnapshot {
            frame: ppu.frame_count,
            scanline: u16::from(ppu.ly),
            dot: ppu.dot,
            palettes_rgba,
            tile_atlas_width: 128,
            tile_atlas_height: 192,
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
