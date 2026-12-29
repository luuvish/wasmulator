// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`NdsMachine`]:
//! - `cpu_id == 0`: ARM946E-S (ARMv5TE) registers, CP15 status, and ARM/Thumb disassembly.
//! - `cpu_id == 1`: ARM7TDMI (ARMv4T) registers and ARM/Thumb disassembly.
//! - 10 inspectable memory regions: `MAIN_RAM`, `ITCM`, `DTCM`, `SH_WRAM`, `ARM7_WRAM`,
//!   `VRAM`, `PALETTE`, `OAM`, `ARM9_BUS`, `ARM7_BUS`.
//! - Dual-CPU execution & memory breakpoints, 2D Engine A/B debug layer visibility toggles,
//!   and [`VideoDebugSnapshot`] with 3D polygon/vertex/WGP1 command telemetry.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_arm::disassemble_at as disasm_arm_at;
use wasmulator_runtime_common::PAGE_SHIFT;

use crate::bus::{
    Arm7PeekBus, Arm9PeekBus, ARM7_WRAM_BYTES, DTCM_BYTES, ITCM_BYTES, MAIN_RAM_BYTES,
    SH_WRAM_BYTES,
};
use crate::machine::NdsMachine;
use crate::ppu2d::{layer_mask, rgb555_to_rgb666, rgb666_to_rgba8888};
use crate::profile::{NDS_SCREEN_HEIGHT, NDS_SCREEN_WIDTH};
use crate::vram::{OAM_BYTES, PALETTE_RAM_BYTES, VRAM_TOTAL_BYTES};

/// Static inspectable NDS memory regions aligned with `CheatEngine`, TUI, Web RAM Search, and GDB.
pub static NDS_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "MAIN_RAM",
        base_addr: 0x0200_0000,
        size: MAIN_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "ITCM",
        base_addr: 0x0000_0000,
        size: ITCM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "DTCM",
        base_addr: 0x027C_0000,
        size: DTCM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "SH_WRAM",
        base_addr: 0x0300_0000,
        size: SH_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "ARM7_WRAM",
        base_addr: 0x0380_0000,
        size: ARM7_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "VRAM",
        base_addr: 0x0680_0000,
        size: VRAM_TOTAL_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "PALETTE",
        base_addr: 0x0500_0000,
        size: PALETTE_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "OAM",
        base_addr: 0x0700_0000,
        size: OAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 8,
        name: "ARM9_BUS",
        base_addr: 0x0000_0000,
        size: 0x1000_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 9,
        name: "ARM7_BUS",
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

impl DebugInspector for NdsMachine {
    fn cpu_count(&self) -> u8 {
        2
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            // ARM946E-S (ARMv5TE)
            0 => {
                let mut out = Vec::with_capacity(28);
                for (i, &name) in ARM_REG_NAMES.iter().enumerate() {
                    out.push(RegisterEntry::new(name, self.arm9.reg(i), 32));
                }
                out.push(RegisterEntry::new("CPSR", self.arm9.cpsr(), 32));
                out.push(RegisterEntry::new(
                    "SPSR",
                    self.arm9.spsr().unwrap_or(0),
                    32,
                ));
                out.push(RegisterEntry::new("THUMB", u32::from(self.arm9.thumb()), 1));
                out.push(RegisterEntry::new("HALT", u32::from(self.arm9.halted()), 1));
                out.push(RegisterEntry::new("IME", self.bus.ime9 & 1, 1));
                out.push(RegisterEntry::new("IE", self.bus.ie9, 32));
                out.push(RegisterEntry::new("IF", self.bus.if9, 32));
                out.push(RegisterEntry::new(
                    "CP15_CTRL",
                    self.arm9.cp15().control(),
                    32,
                ));
                out.push(RegisterEntry::new(
                    "DTCM_REG",
                    self.arm9.cp15().dtcm_reg(),
                    32,
                ));
                out.push(RegisterEntry::new(
                    "ITCM_REG",
                    self.arm9.cp15().itcm_reg(),
                    32,
                ));
                out.push(RegisterEntry::new(
                    "CYC",
                    (self.arm9.cycles() & 0xFFFF_FFFF) as u32,
                    32,
                ));
                out
            }
            // ARM7TDMI (ARMv4T)
            1 => {
                let mut out = Vec::with_capacity(24);
                for (i, &name) in ARM_REG_NAMES.iter().enumerate() {
                    out.push(RegisterEntry::new(name, self.arm7.reg(i), 32));
                }
                out.push(RegisterEntry::new("CPSR", self.arm7.cpsr(), 32));
                out.push(RegisterEntry::new(
                    "SPSR",
                    self.arm7.spsr().unwrap_or(0),
                    32,
                ));
                out.push(RegisterEntry::new("THUMB", u32::from(self.arm7.thumb()), 1));
                out.push(RegisterEntry::new("HALT", u32::from(self.arm7.halted()), 1));
                out.push(RegisterEntry::new("IME", self.bus.ime7 & 1, 1));
                out.push(RegisterEntry::new("IE", self.bus.ie7, 32));
                out.push(RegisterEntry::new("IF", self.bus.if7, 32));
                out.push(RegisterEntry::new(
                    "CYC",
                    (self.arm7.cycles() & 0xFFFF_FFFF) as u32,
                    32,
                ));
                out
            }
            _ => Vec::new(),
        }
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        match cpu_id {
            0 => {
                if let Some(idx) = parse_arm_reg_index(name) {
                    self.arm9.set_reg(idx, value);
                    true
                } else if name.eq_ignore_ascii_case("CPSR") {
                    self.arm9.set_cpsr(value);
                    true
                } else if name.eq_ignore_ascii_case("SPSR") {
                    self.arm9.set_spsr(value);
                    true
                } else {
                    false
                }
            }
            1 => {
                if let Some(idx) = parse_arm_reg_index(name) {
                    self.arm7.set_reg(idx, value);
                    true
                } else if name.eq_ignore_ascii_case("CPSR") {
                    self.arm7.set_cpsr(value);
                    true
                } else if name.eq_ignore_ascii_case("SPSR") {
                    self.arm7.set_spsr(value);
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        let mut out = Vec::with_capacity(count);
        match cpu_id {
            0 => {
                let thumb = (addr & 1) != 0 || self.arm9.thumb();
                let mut pc = if thumb { addr & !1 } else { addr & !3 };
                let view = Arm9PeekBus { bus: &self.bus };
                for _ in 0..count {
                    let ins = disasm_arm_at(&view, pc, thumb, true);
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
            }
            1 => {
                let thumb = (addr & 1) != 0 || self.arm7.thumb();
                let mut pc = if thumb { addr & !1 } else { addr & !3 };
                let view = Arm7PeekBus { bus: &self.bus };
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
            }
            _ => {}
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        NDS_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        match region_id {
            // 0: MAIN_RAM (4 MiB; also accepts ARDS 0x0200_0000..0x023F_FFFF addresses directly)
            0 => {
                let off = if (offset as usize) < MAIN_RAM_BYTES {
                    offset as usize
                } else if (0x0200_0000..0x0240_0000).contains(&offset) {
                    (offset - 0x0200_0000) as usize
                } else {
                    return 0;
                };
                let n = out.len().min(MAIN_RAM_BYTES - off);
                out[..n].copy_from_slice(&self.bus.main_ram[off..off + n]);
                n
            }
            // 1: ITCM (32 KiB)
            1 => read_slice(&self.bus.itcm, offset as usize, out),
            // 2: DTCM (16 KiB)
            2 => read_slice(&self.bus.dtcm, offset as usize, out),
            // 3: SH_WRAM (32 KiB)
            3 => read_slice(&self.bus.sh_wram, offset as usize, out),
            // 4: ARM7_WRAM (64 KiB)
            4 => read_slice(&self.bus.arm7_wram, offset as usize, out),
            // 5: VRAM (656 KiB)
            5 => read_slice(self.bus.vram.vram_bytes(), offset as usize, out),
            // 6: PALETTE (2 KiB)
            6 => read_slice(self.bus.vram.palette_bytes(), offset as usize, out),
            // 7: OAM (2 KiB)
            7 => read_slice(self.bus.vram.oam_bytes(), offset as usize, out),
            // 8: ARM9_BUS (side-effect-free peek)
            8 => {
                if offset >= 0x1000_0000 {
                    return 0;
                }
                let n = out.len().min((0x1000_0000 - offset) as usize);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    *dst = self.bus.arm9_peek8_data(offset.wrapping_add(i as u32));
                }
                n
            }
            // 9: ARM7_BUS (side-effect-free peek)
            9 => {
                if offset >= 0x1000_0000 {
                    return 0;
                }
                let n = out.len().min((0x1000_0000 - offset) as usize);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    *dst = self.bus.arm7_peek8(offset.wrapping_add(i as u32));
                }
                n
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        match region_id {
            // 0: MAIN_RAM (4 MiB; also accepts ARDS 0x0200_0000..0x023F_FFFF addresses directly)
            0 => {
                let off = if (offset as usize) < MAIN_RAM_BYTES {
                    offset as usize
                } else if (0x0200_0000..0x0240_0000).contains(&offset) {
                    (offset - 0x0200_0000) as usize
                } else {
                    return 0;
                };
                let n = data.len().min(MAIN_RAM_BYTES - off);
                self.bus.main_ram[off..off + n].copy_from_slice(&data[..n]);
                if n > 0 {
                    let first_page = off >> PAGE_SHIFT;
                    let last_page = (off + n - 1) >> PAGE_SHIFT;
                    for p in first_page..=last_page {
                        self.bus.mark_main_ram_dirty(p, true, true);
                    }
                }
                n
            }
            // 1: ITCM (32 KiB)
            1 => {
                let n = write_slice(&mut self.bus.itcm, offset as usize, data);
                if n > 0 {
                    self.bus.arm9_full_icache_dirty = true;
                }
                n
            }
            // 2: DTCM (16 KiB)
            2 => write_slice(&mut self.bus.dtcm, offset as usize, data),
            // 3: SH_WRAM (32 KiB)
            3 => {
                let n = write_slice(&mut self.bus.sh_wram, offset as usize, data);
                if n > 0 {
                    self.bus.arm9_full_icache_dirty = true;
                    self.bus.arm7_full_icache_dirty = true;
                }
                n
            }
            // 4: ARM7_WRAM (64 KiB)
            4 => {
                let n = write_slice(&mut self.bus.arm7_wram, offset as usize, data);
                if n > 0 {
                    self.bus.arm7_full_icache_dirty = true;
                }
                n
            }
            // 5: VRAM (656 KiB)
            5 => write_slice(self.bus.vram.vram_bytes_mut(), offset as usize, data),
            // 6: PALETTE (2 KiB)
            6 => write_slice(self.bus.vram.palette_bytes_mut(), offset as usize, data),
            // 7: OAM (2 KiB)
            7 => write_slice(self.bus.vram.oam_bytes_mut(), offset as usize, data),
            // 8: ARM9_BUS
            8 => {
                if offset >= 0x1000_0000 {
                    return 0;
                }
                let n = data.len().min((0x1000_0000 - offset) as usize);
                for (i, &b) in data.iter().take(n).enumerate() {
                    let addr = offset.wrapping_add(i as u32);
                    let _ = self.bus.arm9_write8(addr, b);
                    if (addr >> 24) == 0x02 {
                        self.bus.mark_main_ram_dirty(
                            ((addr as usize) & (MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT,
                            true,
                            true,
                        );
                    }
                }
                n
            }
            // 9: ARM7_BUS
            9 => {
                if offset >= 0x1000_0000 {
                    return 0;
                }
                let n = data.len().min((0x1000_0000 - offset) as usize);
                for (i, &b) in data.iter().take(n).enumerate() {
                    let addr = offset.wrapping_add(i as u32);
                    let _ = self.bus.arm7_write8(addr, b);
                    if (addr >> 24) == 0x02 {
                        self.bus.mark_main_ram_dirty(
                            ((addr as usize) & (MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT,
                            true,
                            true,
                        );
                    }
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        // Export all 1024 entries from 2 KiB Palette RAM (Engine A BG/OBJ + Engine B BG/OBJ).
        let pal_bytes = self.bus.vram.palette_bytes();
        let mut palettes_rgba = Vec::with_capacity(PALETTE_RAM_BYTES / 2);
        for chunk in pal_bytes.chunks_exact(2) {
            let rgb555 = u16::from_le_bytes([chunk[0], chunk[1]]);
            let (r6, g6, b6) = rgb555_to_rgb666(rgb555);
            let [r, g, b, a] = rgb666_to_rgba8888(r6, g6, b6, false);
            palettes_rgba.push(u32::from_be_bytes([r, g, b, a]));
        }

        let tile_atlas_rgba = self.bus.ppu2d.render_tile_atlas_rgba(&self.bus.vram);

        // Summarize active sprites across Engine A (0..128) and Engine B (128..256).
        let mut oam_summary = Vec::new();
        for (eng_tag, oam_base) in [('A', 0usize), ('B', 0x400usize)] {
            for idx in 0..128usize {
                let base = oam_base + idx * 8;
                let attr0 = self.bus.vram.read_oam_u16(base);
                let rot_scale = (attr0 & (1 << 8)) != 0;
                let disabled = !rot_scale && (attr0 & (1 << 9)) != 0;
                if disabled {
                    continue;
                }
                let y = attr0 & 0xFF;
                let attr1 = self.bus.vram.read_oam_u16(base + 2);
                let x = attr1 & 0x1FF;
                let attr2 = self.bus.vram.read_oam_u16(base + 4);
                let tile = attr2 & 0x3FF;
                let prio = (attr2 >> 10) & 3;
                oam_summary.push(format!(
                    "{eng_tag}#{idx:03} X:{x:03} Y:{y:03} T:${tile:03X} P:{prio}"
                ));
            }
        }

        let ea = &self.bus.ppu2d.engine_a;
        let eb = &self.bus.ppu2d.engine_b;
        let mask_a = ea.debug_layer_mask();
        let mask_b = eb.debug_layer_mask();
        let bg0_3d = (ea.dispcnt & (1 << 3)) != 0;

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from(if bg0_3d { "Main BG0 (3D)" } else { "Main BG0" }),
                enabled: (ea.dispcnt & (1 << 8)) != 0 && (mask_a & layer_mask::BG0) != 0,
                width: NDS_SCREEN_WIDTH,
                height: NDS_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("Main BG1"),
                enabled: (ea.dispcnt & (1 << 9)) != 0 && (mask_a & layer_mask::BG1) != 0,
                width: NDS_SCREEN_WIDTH,
                height: NDS_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 2,
                name: String::from("Main BG2"),
                enabled: (ea.dispcnt & (1 << 10)) != 0 && (mask_a & layer_mask::BG2) != 0,
                width: NDS_SCREEN_WIDTH,
                height: NDS_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 3,
                name: String::from("Main BG3"),
                enabled: (ea.dispcnt & (1 << 11)) != 0 && (mask_a & layer_mask::BG3) != 0,
                width: NDS_SCREEN_WIDTH,
                height: NDS_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 4,
                name: String::from("Main OBJ"),
                enabled: (ea.dispcnt & (1 << 12)) != 0 && (mask_a & layer_mask::OBJ) != 0,
                width: NDS_SCREEN_WIDTH,
                height: NDS_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 5,
                name: String::from("Sub BG0"),
                enabled: (eb.dispcnt & (1 << 8)) != 0 && (mask_b & layer_mask::BG0) != 0,
                width: NDS_SCREEN_WIDTH,
                height: NDS_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 6,
                name: String::from("Sub BG1"),
                enabled: (eb.dispcnt & (1 << 9)) != 0 && (mask_b & layer_mask::BG1) != 0,
                width: NDS_SCREEN_WIDTH,
                height: NDS_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 7,
                name: String::from("Sub BG2"),
                enabled: (eb.dispcnt & (1 << 10)) != 0 && (mask_b & layer_mask::BG2) != 0,
                width: NDS_SCREEN_WIDTH,
                height: NDS_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 8,
                name: String::from("Sub BG3"),
                enabled: (eb.dispcnt & (1 << 11)) != 0 && (mask_b & layer_mask::BG3) != 0,
                width: NDS_SCREEN_WIDTH,
                height: NDS_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 9,
                name: String::from("Sub OBJ"),
                enabled: (eb.dispcnt & (1 << 12)) != 0 && (mask_b & layer_mask::OBJ) != 0,
                width: NDS_SCREEN_WIDTH,
                height: NDS_SCREEN_HEIGHT,
            },
        ];

        let gx = &self.bus.gx3d;
        let extra_registers = vec![
            RegisterEntry::new("DISPCNT_A", ea.dispcnt, 32),
            RegisterEntry::new("DISPCNT_B", eb.dispcnt, 32),
            RegisterEntry::new("POWCNT1", u32::from(self.bus.ppu2d.powcnt1), 16),
            RegisterEntry::new("DISPCAPCNT", self.bus.ppu2d.dispcapcnt, 32),
            RegisterEntry::new("DISP3DCNT", u32::from(gx.disp3dcnt), 16),
            RegisterEntry::new("GXSTAT", gx.read_gxstat(), 32),
            RegisterEntry::new("GX_ACTIVE_VERTS", gx.active_vertex_count() as u32, 16),
            RegisterEntry::new("GX_ACTIVE_TRIS", gx.active_triangle_count() as u32, 16),
            RegisterEntry::new("GX_STAGING_VERTS", gx.staging_vertex_count() as u32, 16),
            RegisterEntry::new("GX_STAGING_TRIS", gx.staging_triangle_count() as u32, 16),
            RegisterEntry::new("GX_WGP1_CMDS", self.last_gpu_cmd_count, 32),
            RegisterEntry::new("GX_WGP1_BYTES", self.last_gpu_cmd_bytes, 32),
            RegisterEntry::new("GX_3D_SCALE", u32::from(self.config.clamped_3d_scale()), 4),
            RegisterEntry::new("GX_W_BUFFER", u32::from(gx.active_w_buffer), 1),
            RegisterEntry::new("LAYER_MASK_A", u32::from(mask_a), 5),
            RegisterEntry::new("LAYER_MASK_B", u32::from(mask_b), 5),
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
