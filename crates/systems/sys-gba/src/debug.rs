// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`GbaMachine`]:
//! - `cpu_id == 0`: ARM7TDMI (ARMv4T) registers, status flags, and ARM/Thumb disassembly.
//! - 7 inspectable memory regions: `EWRAM`, `IWRAM`, `PALETTE`, `VRAM`, `OAM`, `SRAM`, `BUS`.
//! - Execution & memory breakpoints, PPU layer mask inspection, and [`VideoDebugSnapshot`].

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_arm::disassemble_at as disasm_arm_at;
use wasmulator_runtime_common::PAGE_SHIFT;

use crate::bus::{GbaPeekBus, EWRAM_BYTES, IWRAM_BYTES};
use crate::cartridge::FLASH_128K_BYTES;
use crate::machine::GbaMachine;
use crate::ppu::{layer_mask, rgb555_to_rgba8888, OAM_BYTES, PALETTE_RAM_BYTES, VRAM_BYTES};
use crate::profile::{GBA_SCREEN_HEIGHT, GBA_SCREEN_WIDTH};

/// Static inspectable GBA memory regions aligned with `CheatEngine`, TUI, Web RAM Search, and GDB.
pub static GBA_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "EWRAM",
        base_addr: 0x0200_0000,
        size: EWRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "IWRAM",
        base_addr: 0x0300_0000,
        size: IWRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "PALETTE",
        base_addr: 0x0500_0000,
        size: PALETTE_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "VRAM",
        base_addr: 0x0600_0000,
        size: VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "OAM",
        base_addr: 0x0700_0000,
        size: OAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "SRAM",
        base_addr: 0x0E00_0000,
        size: FLASH_128K_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "BUS",
        base_addr: 0x0000_0000,
        size: 0x1000_0000,
        writable: true,
    },
];

const ARM_REG_NAMES: [&str; 16] = [
    "R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "SP", "LR",
    "PC",
];

fn parse_arm_reg_index(name: &str) -> Option<usize> {
    if name.eq_ignore_ascii_case("SP") || name.eq_ignore_ascii_case("R13") {
        return Some(13);
    }
    if name.eq_ignore_ascii_case("LR") || name.eq_ignore_ascii_case("R14") {
        return Some(14);
    }
    if name.eq_ignore_ascii_case("PC") || name.eq_ignore_ascii_case("R15") {
        return Some(15);
    }
    let rest = name.strip_prefix('R').or_else(|| name.strip_prefix('r'))?;
    let idx: usize = rest.parse().ok()?;
    (idx < 16).then_some(idx)
}

impl DebugInspector for GbaMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(25);
        for (i, &name) in ARM_REG_NAMES.iter().enumerate() {
            out.push(RegisterEntry::new(name, self.cpu.reg(i), 32));
        }
        out.push(RegisterEntry::new("CPSR", self.cpu.cpsr(), 32));
        out.push(RegisterEntry::new("SPSR", self.cpu.spsr().unwrap_or(0), 32));
        out.push(RegisterEntry::new("THUMB", u32::from(self.cpu.thumb()), 1));
        out.push(RegisterEntry::new("HALT", u32::from(self.cpu.halted()), 1));
        out.push(RegisterEntry::new("IME", u32::from(self.bus.ime & 1), 1));
        out.push(RegisterEntry::new("IE", u32::from(self.bus.ie), 16));
        out.push(RegisterEntry::new("IF", u32::from(self.bus.if_reg), 16));
        out.push(RegisterEntry::new(
            "WAITCNT",
            u32::from(self.bus.waitcnt),
            16,
        ));
        out.push(RegisterEntry::new(
            "CYC",
            (self.cpu.cycles() & 0xFFFF_FFFF) as u32,
            32,
        ));
        out
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        if let Some(idx) = parse_arm_reg_index(name) {
            self.cpu.set_reg(idx, value);
            true
        } else if name.eq_ignore_ascii_case("CPSR") {
            self.cpu.set_cpsr(value);
            true
        } else if name.eq_ignore_ascii_case("SPSR") {
            self.cpu.set_spsr(value);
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
        let thumb = (addr & 1) != 0 || self.cpu.thumb();
        let mut pc = if thumb { addr & !1 } else { addr & !3 };
        let view = GbaPeekBus { bus: &self.bus };
        for _ in 0..count {
            let ins = disasm_arm_at(&view, pc, thumb, false);
            let mut bytes = [0u8; 8];
            if ins.thumb {
                bytes[0..2].copy_from_slice(&(ins.raw as u16).to_le_bytes());
            } else {
                bytes[0..4].copy_from_slice(&ins.raw.to_le_bytes());
            }
            out.push(DisasmLine {
                addr: ins.addr,
                bytes,
                byte_len: ins.len,
                text: ins.format_text(),
            });
            pc = pc.wrapping_add(u32::from(ins.len.max(2)));
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        GBA_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        match region_id {
            // 0: EWRAM (256 KiB; also accepts full GBA EWRAM `0x02xx_xxxx` & IWRAM `0x03xx_xxxx`
            //    addresses transparently for `GbaCheatDecoder` & `CheatEngine`!).
            0 => {
                if (offset as usize) < EWRAM_BYTES {
                    read_slice(&self.bus.ewram, offset as usize, out)
                } else if (0x0200_0000..0x0300_0000).contains(&offset) {
                    read_slice(&self.bus.ewram, (offset as usize) & (EWRAM_BYTES - 1), out)
                } else if (0x0300_0000..0x0400_0000).contains(&offset) {
                    read_slice(&self.bus.iwram, (offset as usize) & (IWRAM_BYTES - 1), out)
                } else {
                    0
                }
            }
            // 1: IWRAM (32 KiB)
            1 => {
                let off = if (offset as usize) < IWRAM_BYTES {
                    offset as usize
                } else if (0x0300_0000..0x0400_0000).contains(&offset) {
                    (offset as usize) & (IWRAM_BYTES - 1)
                } else {
                    return 0;
                };
                read_slice(&self.bus.iwram, off, out)
            }
            // 2: PALETTE (1 KiB)
            2 => read_slice(&self.bus.ppu.palette, offset as usize, out),
            // 3: VRAM (96 KiB)
            3 => read_slice(&self.bus.ppu.vram, offset as usize, out),
            // 4: OAM (1 KiB)
            4 => read_slice(&self.bus.ppu.oam, offset as usize, out),
            // 5: SRAM / Flash / EEPROM save buffer
            5 => self
                .bus
                .cart
                .as_ref()
                .map_or(0, |c| read_slice(c.save_data(), offset as usize, out)),
            // 6: Full GBA 28-bit Bus peek
            6 => {
                if offset >= 0x1000_0000 {
                    return 0;
                }
                let n = out.len().min((0x1000_0000 - offset) as usize);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    *dst = self.bus.peek8(offset.wrapping_add(i as u32));
                }
                n
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        match region_id {
            0 => {
                if (offset as usize) < EWRAM_BYTES {
                    let off = offset as usize;
                    let n = write_slice(&mut self.bus.ewram, off, data);
                    if n > 0 {
                        for p in (off >> PAGE_SHIFT)..=((off + n - 1) >> PAGE_SHIFT) {
                            self.bus.mark_ewram_dirty(p);
                        }
                    }
                    n
                } else if (0x0200_0000..0x0300_0000).contains(&offset) {
                    let off = (offset as usize) & (EWRAM_BYTES - 1);
                    let n = write_slice(&mut self.bus.ewram, off, data);
                    if n > 0 {
                        for p in (off >> PAGE_SHIFT)..=((off + n - 1) >> PAGE_SHIFT) {
                            self.bus.mark_ewram_dirty(p);
                        }
                    }
                    n
                } else if (0x0300_0000..0x0400_0000).contains(&offset) {
                    let off = (offset as usize) & (IWRAM_BYTES - 1);
                    let n = write_slice(&mut self.bus.iwram, off, data);
                    if n > 0 {
                        for p in (off >> PAGE_SHIFT)..=((off + n - 1) >> PAGE_SHIFT) {
                            self.bus.mark_iwram_dirty(p);
                        }
                    }
                    n
                } else {
                    0
                }
            }
            1 => {
                let off = if (offset as usize) < IWRAM_BYTES {
                    offset as usize
                } else if (0x0300_0000..0x0400_0000).contains(&offset) {
                    (offset as usize) & (IWRAM_BYTES - 1)
                } else {
                    return 0;
                };
                let n = write_slice(&mut self.bus.iwram, off, data);
                if n > 0 {
                    for p in (off >> PAGE_SHIFT)..=((off + n - 1) >> PAGE_SHIFT) {
                        self.bus.mark_iwram_dirty(p);
                    }
                }
                n
            }
            2 => write_slice(&mut self.bus.ppu.palette, offset as usize, data),
            3 => write_slice(&mut self.bus.ppu.vram, offset as usize, data),
            4 => write_slice(&mut self.bus.ppu.oam, offset as usize, data),
            5 => self
                .bus
                .cart
                .as_mut()
                .map_or(0, |c| write_slice(c.save_data_mut(), offset as usize, data)),
            6 => {
                if offset >= 0x1000_0000 {
                    return 0;
                }
                let n = data.len().min((0x1000_0000 - offset) as usize);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write8_internal(offset.wrapping_add(i as u32), b);
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let mut palettes_rgba = Vec::with_capacity(PALETTE_RAM_BYTES / 2);
        for chunk in self.bus.ppu.palette.chunks_exact(2) {
            let c = u16::from_le_bytes([chunk[0], chunk[1]]);
            let [r, g, b, a] = rgb555_to_rgba8888(c, self.config.video.lcd_color_correction);
            palettes_rgba.push(u32::from_be_bytes([r, g, b, a]));
        }

        let tile_atlas_rgba = self.bus.ppu.render_tile_atlas_rgba();

        let mut oam_summary = Vec::new();
        for idx in 0..128usize {
            let base = (idx * 8) as u32;
            let attr0 = self.bus.ppu.read_oam_u16(base);
            let rot = (attr0 & (1 << 8)) != 0;
            let disabled = !rot && (attr0 & (1 << 9)) != 0;
            if disabled {
                continue;
            }
            let y = attr0 & 0xFF;
            let attr1 = self.bus.ppu.read_oam_u16(base + 2);
            let x = attr1 & 0x1FF;
            let attr2 = self.bus.ppu.read_oam_u16(base + 4);
            let tile = attr2 & 0x3FF;
            let prio = (attr2 >> 10) & 3;
            oam_summary.push(format!(
                "OBJ#{idx:03} X:{x:03} Y:{y:03} T:${tile:03X} P:{prio}"
            ));
        }

        let mask = self.bus.ppu.debug_layer_mask();
        let dispcnt = self.bus.ppu.regs.dispcnt;
        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from("BG0"),
                enabled: (dispcnt & (1 << 8)) != 0 && (mask & layer_mask::BG0) != 0,
                width: GBA_SCREEN_WIDTH,
                height: GBA_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("BG1"),
                enabled: (dispcnt & (1 << 9)) != 0 && (mask & layer_mask::BG1) != 0,
                width: GBA_SCREEN_WIDTH,
                height: GBA_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 2,
                name: String::from("BG2"),
                enabled: (dispcnt & (1 << 10)) != 0 && (mask & layer_mask::BG2) != 0,
                width: GBA_SCREEN_WIDTH,
                height: GBA_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 3,
                name: String::from("BG3"),
                enabled: (dispcnt & (1 << 11)) != 0 && (mask & layer_mask::BG3) != 0,
                width: GBA_SCREEN_WIDTH,
                height: GBA_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 4,
                name: String::from("OBJ"),
                enabled: (dispcnt & (1 << 12)) != 0 && (mask & layer_mask::OBJ) != 0,
                width: GBA_SCREEN_WIDTH,
                height: GBA_SCREEN_HEIGHT,
            },
        ];

        let dispstat = self
            .bus
            .ppu
            .read_io16(0x04, self.bus.scanline, self.bus.in_hblank)
            .unwrap_or(0);
        let extra_registers = vec![
            RegisterEntry::new("DISPCNT", u32::from(dispcnt), 16),
            RegisterEntry::new("DISPSTAT", u32::from(dispstat), 16),
            RegisterEntry::new("VCOUNT", u32::from(self.bus.scanline), 16),
            RegisterEntry::new("BG0CNT", u32::from(self.bus.ppu.regs.bgcnt[0]), 16),
            RegisterEntry::new("BG1CNT", u32::from(self.bus.ppu.regs.bgcnt[1]), 16),
            RegisterEntry::new("BG2CNT", u32::from(self.bus.ppu.regs.bgcnt[2]), 16),
            RegisterEntry::new("BG3CNT", u32::from(self.bus.ppu.regs.bgcnt[3]), 16),
            RegisterEntry::new("BLDCNT", u32::from(self.bus.ppu.regs.bldcnt), 16),
            RegisterEntry::new("SOUNDCNT_H", u32::from(self.bus.audio.soundcnt_h), 16),
            RegisterEntry::new("SOUNDBIAS", u32::from(self.bus.audio.soundbias), 16),
            RegisterEntry::new("WAITCNT", u32::from(self.bus.waitcnt), 16),
            RegisterEntry::new(
                "LCD_CORRECTION",
                u32::from(self.config.video.lcd_color_correction),
                1,
            ),
            RegisterEntry::new("LAYER_MASK", u32::from(mask), 5),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: self.bus.scanline,
            dot: self.bus.current_dot(),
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

#[inline]
fn read_slice(src: &[u8], off: usize, out: &mut [u8]) -> usize {
    if off >= src.len() {
        return 0;
    }
    let n = out.len().min(src.len() - off);
    out[..n].copy_from_slice(&src[off..off + n]);
    n
}

#[inline]
fn write_slice(dst: &mut [u8], off: usize, data: &[u8]) -> usize {
    if off >= dst.len() {
        return 0;
    }
    let n = data.len().min(dst.len() - off);
    dst[off..off + n].copy_from_slice(&data[..n]);
    n
}
