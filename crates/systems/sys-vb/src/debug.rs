// SPDX-License-Identifier: MIT
//! Complete [`DebugInspector`] implementation for [`VbMachine`]:
//! - NEC V810 GPRs (`R0..R31`), `PC`, `PSW`, `EIPC`, `EIPSW`, `FEPC`, `FEPSW`, `ECR`, `PIR`,
//!   `TKCW`, `CHCW`, `ADTRE`, FPU sticky flags, and elapsed cycle telemetry
//! - Disassembly via `wasmulator_cpu_v810::disassemble_at`
//! - 6 inspectable memory regions (`region_id = 0` `WRAM` and `region_id = 1` `SRAM` aligned
//!   1:1 with `VbCheatDecoder` & Web RAM Search)
//! - Structured [`VideoDebugSnapshot`] with Character RAM tile atlas, `BRT1..3` + `GPLT/JPLT`
//!   palettes, active OAM sprite summary, 32-World layer descriptors, and VIP/VSU/Timer/Gamepad regs
//! - Execute, Read, Write, and ReadWrite breakpoints.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_v810::{disassemble_at, psw_bit, sys_reg, V810Bus};

use crate::bus::{
    DIRTY_PAGE_VIP_DRAM_BASE, DIRTY_PAGE_VIP_VRAM_BASE, DIRTY_PAGE_WRAM_BASE, VB_BUS_ADDR_MASK,
    VB_WRAM_BYTES,
};
use crate::machine::VbMachine;
use crate::sram::VB_SRAM_MAX_BYTES;
use crate::vip::{VIP_DRAM_BYTES, VIP_VRAM_BYTES, VRAM_OAM_OFFSET, VRAM_WORLDS_OFFSET};
use crate::vsu::VSU_CHANNEL_COUNT;

/// Static inspectable Nintendo Virtual Boy memory regions.
///
/// `region_id = 0` (`WRAM`) and `region_id = 1` (`SRAM`) match
/// `wasmulator_runtime::VB_CHEAT_REGION_WRAM` / `VB_CHEAT_REGION_SRAM` 1:1.
pub static VB_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM",
        base_addr: 0x0500_0000,
        size: VB_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "SRAM",
        base_addr: 0x0600_0000,
        size: VB_SRAM_MAX_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "VIP_DRAM",
        base_addr: 0x0000_0000,
        size: VIP_DRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "VIP_VRAM",
        base_addr: 0x0002_0000,
        size: VIP_VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "VSU_REGS",
        base_addr: 0x0100_0000,
        size: 0x0600,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "BUS_V810",
        base_addr: 0x0000_0000,
        size: 0x0800_0000,
        writable: true,
    },
];

static GPR_REG_LABELS: [&str; 32] = [
    "R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "R13", "R14",
    "R15", "R16", "R17", "R18", "R19", "R20", "R21", "R22", "R23", "R24", "R25", "R26", "R27",
    "R28", "R29", "R30", "R31",
];

fn parse_gpr_index(name: &str) -> Option<usize> {
    if name.eq_ignore_ascii_case("HP") {
        return Some(2);
    }
    if name.eq_ignore_ascii_case("SP") {
        return Some(3);
    }
    if name.eq_ignore_ascii_case("GP") {
        return Some(4);
    }
    if name.eq_ignore_ascii_case("TP") {
        return Some(5);
    }
    if name.eq_ignore_ascii_case("LP") {
        return Some(31);
    }
    let rest = name.strip_prefix('R').or_else(|| name.strip_prefix('r'))?;
    let idx: usize = rest.parse().ok()?;
    if idx < 32 {
        Some(idx)
    } else {
        None
    }
}

impl DebugInspector for VbMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let st = self.cpu.state();
        let mut regs = Vec::with_capacity(46);
        for (i, &label) in GPR_REG_LABELS.iter().enumerate() {
            regs.push(RegisterEntry::new(label, st.gpr[i], 32));
        }
        regs.push(RegisterEntry::new("PC", st.pc, 32));
        regs.push(RegisterEntry::new("PSW", st.psw, 32));
        regs.push(RegisterEntry::new(
            "FPU_FLAGS",
            (st.psw & psw_bit::FP_FLAGS_MASK) >> 4,
            8,
        ));
        regs.push(RegisterEntry::new("EIPC", st.eipc, 32));
        regs.push(RegisterEntry::new("EIPSW", st.eipsw, 32));
        regs.push(RegisterEntry::new("FEPC", st.fepc, 32));
        regs.push(RegisterEntry::new("FEPSW", st.fepsw, 32));
        regs.push(RegisterEntry::new("ECR", st.ecr, 32));
        regs.push(RegisterEntry::new("PIR", st.pir, 32));
        regs.push(RegisterEntry::new("TKCW", st.tkcw, 32));
        regs.push(RegisterEntry::new("CHCW", st.chcw, 32));
        regs.push(RegisterEntry::new("ADTRE", st.adtre, 32));
        regs.push(RegisterEntry::new("HALTED", u32::from(st.halted), 8));
        regs.push(RegisterEntry::new(
            "CYC",
            (st.cycles & 0xFFFF_FFFF) as u32,
            32,
        ));
        regs
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        if let Some(idx) = parse_gpr_index(name) {
            if idx == 0 {
                return false;
            }
            self.cpu.set_gpr(idx, value);
            return true;
        }
        if name.eq_ignore_ascii_case("PC") {
            self.cpu.set_pc(value);
            return true;
        }
        if name.eq_ignore_ascii_case("PSW") {
            self.cpu.set_psw(value);
            return true;
        }
        if name.eq_ignore_ascii_case("EIPC") {
            self.cpu.set_sys_reg(sys_reg::EIPC, value);
            return true;
        }
        if name.eq_ignore_ascii_case("EIPSW") {
            self.cpu.set_sys_reg(sys_reg::EIPSW, value);
            return true;
        }
        if name.eq_ignore_ascii_case("FEPC") {
            self.cpu.set_sys_reg(sys_reg::FEPC, value);
            return true;
        }
        if name.eq_ignore_ascii_case("FEPSW") {
            self.cpu.set_sys_reg(sys_reg::FEPSW, value);
            return true;
        }
        if name.eq_ignore_ascii_case("CHCW") {
            self.cpu.set_sys_reg(sys_reg::CHCW, value);
            return true;
        }
        if name.eq_ignore_ascii_case("ADTRE") {
            self.cpu.set_sys_reg(sys_reg::ADTRE, value);
            return true;
        }
        false
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        if cpu_id != 0 || count == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count.min(256));
        let mut cursor = addr & !1;
        for _ in 0..count {
            let ins = disassemble_at(&self.bus, cursor);
            let mut bytes = [0u8; 8];
            let hw0 = ins.hw0.to_le_bytes();
            bytes[0] = hw0[0];
            bytes[1] = hw0[1];
            if ins.len >= 4 {
                let hw1 = ins.hw1.to_le_bytes();
                bytes[2] = hw1[0];
                bytes[3] = hw1[1];
            }
            out.push(DisasmLine {
                addr: cursor,
                bytes,
                byte_len: ins.len,
                text: ins.format_text(),
            });
            cursor = cursor.wrapping_add(u32::from(ins.len));
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        VB_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                // WRAM
                if off >= VB_WRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(VB_WRAM_BYTES - off);
                out[..n].copy_from_slice(&self.bus.wram[off..off + n]);
                n
            }
            1 => {
                // SRAM
                if off >= VB_SRAM_MAX_BYTES {
                    return 0;
                }
                let n = out.len().min(VB_SRAM_MAX_BYTES - off);
                out[..n].copy_from_slice(&self.bus.sram.data[off..off + n]);
                n
            }
            2 => {
                // VIP DRAM
                if off >= VIP_DRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(VIP_DRAM_BYTES - off);
                out[..n].copy_from_slice(&self.bus.vip.dram[off..off + n]);
                n
            }
            3 => {
                // VIP VRAM
                if off >= VIP_VRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(VIP_VRAM_BYTES - off);
                out[..n].copy_from_slice(&self.bus.vip.vram[off..off + n]);
                n
            }
            4 => {
                // VSU Registers/RAM (`$0000..$05FF`)
                if off >= 0x0600 {
                    return 0;
                }
                let n = out.len().min(0x0600 - off);
                for (i, dst) in out[..n].iter_mut().enumerate() {
                    *dst = self.bus.vsu.read8((off + i) as u32);
                }
                n
            }
            5 => {
                // Full 27-bit V810 linear bus
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = self.bus.peek8(offset.wrapping_add(i as u32));
                }
                out.len()
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                if off >= VB_WRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(VB_WRAM_BYTES - off);
                self.bus.wram[off..off + n].copy_from_slice(&data[..n]);
                for b in 0..n {
                    self.bus
                        .dirty_pages
                        .mark_dirty(DIRTY_PAGE_WRAM_BASE + ((off + b) >> 12));
                }
                self.cpu.invalidate_all();
                n
            }
            1 => {
                if off >= VB_SRAM_MAX_BYTES {
                    return 0;
                }
                let n = data.len().min(VB_SRAM_MAX_BYTES - off);
                for (i, &b) in data[..n].iter().enumerate() {
                    self.bus.sram.write8(off + i, b);
                }
                n
            }
            2 => {
                if off >= VIP_DRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(VIP_DRAM_BYTES - off);
                self.bus.vip.dram[off..off + n].copy_from_slice(&data[..n]);
                for b in 0..n {
                    self.bus
                        .dirty_pages
                        .mark_dirty(DIRTY_PAGE_VIP_DRAM_BASE + ((off + b) >> 12));
                }
                n
            }
            3 => {
                if off >= VIP_VRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(VIP_VRAM_BYTES - off);
                self.bus.vip.vram[off..off + n].copy_from_slice(&data[..n]);
                for b in 0..n {
                    self.bus
                        .dirty_pages
                        .mark_dirty(DIRTY_PAGE_VIP_VRAM_BASE + ((off + b) >> 12));
                }
                n
            }
            4 => {
                if off >= 0x0600 {
                    return 0;
                }
                let n = data.len().min(0x0600 - off);
                for (i, &b) in data[..n].iter().enumerate() {
                    self.bus.vsu.write8((off + i) as u32, b);
                }
                n
            }
            5 => {
                for (i, &b) in data.iter().enumerate() {
                    self.bus.write8(offset.wrapping_add(i as u32), b);
                }
                self.cpu.invalidate_all();
                data.len()
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let vip = &self.bus.vip;
        let brt = vip.base_brightness_levels();

        // Palettes preview: 4 base LED brightness shades + 4×4 GPLT + 4×4 JPLT entries.
        let mut palettes_rgba = Vec::with_capacity(36);
        for &lv in &brt {
            palettes_rgba.push(u32::from_be_bytes([lv, 0, 0, 255]));
        }
        for &plt in vip.gplt.iter().chain(vip.jplt.iter()) {
            for px in 0..4u8 {
                let shade = if px == 0 {
                    0
                } else {
                    ((plt >> (px * 2)) & 3) as usize
                };
                let lv = brt[shade];
                palettes_rgba.push(u32::from_be_bytes([lv, 0, 0, 255]));
            }
        }

        // Character RAM tile atlas: first 256 tiles arranged in 16×16 grid (`128×128` RGBA8888).
        const ATLAS_W: u16 = 128;
        const ATLAS_H: u16 = 128;
        let mut tile_atlas_rgba = vec![0u8; (ATLAS_W as usize) * (ATLAS_H as usize) * 4];
        for tile_idx in 0..256u16 {
            let tx_cell = (tile_idx & 15) as usize * 8;
            let ty_cell = (tile_idx >> 4) as usize * 8;
            for ty in 0..8usize {
                for tx in 0..8usize {
                    let shade = vip.read_char_pixel(tile_idx, tx, ty) as usize;
                    let lv = brt[shade];
                    let off = ((ty_cell + ty) * (ATLAS_W as usize) + (tx_cell + tx)) * 4;
                    tile_atlas_rgba[off..off + 4].copy_from_slice(&[lv, 0, 0, 255]);
                }
            }
        }

        // Active Worlds & Layers summary (Worlds 31 down to 0).
        let (out_w, out_h) = self.config.stereo_mode.output_dimensions();
        let mut layers = Vec::with_capacity(8);
        layers.push(VideoLayerInfo {
            id: 0,
            name: format!("VIP Stereo ({})", self.config.stereo_mode.as_str()),
            enabled: (vip.dpctrl & 0x0102) == 0x0102,
            width: out_w,
            height: out_h,
        });
        for w in (0..32usize).rev() {
            let base = VRAM_WORLDS_OFFSET + (w << 5);
            let hdr = u16::from_le_bytes([vip.vram[base], vip.vram[base + 1]]);
            if (hdr & 0x0040) != 0 {
                break;
            }
            let lon = (hdr & 0x8000) != 0;
            let ron = (hdr & 0x4000) != 0;
            if !lon && !ron {
                continue;
            }
            let bgm = (hdr >> 12) & 3;
            let kind_str = match bgm {
                0 => "Normal BG",
                1 => "H-Bias BG",
                2 => "Affine BG",
                _ => "OBJ",
            };
            let raw_w = u16::from_le_bytes([vip.vram[base + 14], vip.vram[base + 15]]);
            let raw_h = u16::from_le_bytes([vip.vram[base + 16], vip.vram[base + 17]]);
            let w_span = if bgm == 2 {
                i32::from(raw_w & 0x03FF) + 1
            } else {
                i32::from(((raw_w << 3) as i16) >> 3) + 1
            };
            let h_span = i32::from(((raw_h << 4) as i16) >> 4) + 1;
            let w_px = w_span.clamp(0, 4096) as u16;
            let h_px = h_span.clamp(0, 2048) as u16;
            layers.push(VideoLayerInfo {
                id: (w as u8) + 1,
                name: format!("W{w:02} {kind_str}"),
                enabled: bgm == 3 || (w_span > 0 && h_span > 0),
                width: if bgm == 3 { 384 } else { w_px },
                height: if bgm == 3 { 224 } else { h_px },
            });
            if layers.len() >= 16 {
                break;
            }
        }

        // OAM summary: first 16 active objects with JLON or JRON enabled.
        let mut oam_summary = Vec::new();
        for idx in 0..1024usize {
            let obase = VRAM_OAM_OFFSET + (idx << 3);
            let jx = u16::from_le_bytes([vip.vram[obase], vip.vram[obase + 1]]);
            let jp = u16::from_le_bytes([vip.vram[obase + 2], vip.vram[obase + 3]]);
            let jy = u16::from_le_bytes([vip.vram[obase + 4], vip.vram[obase + 5]]);
            let jca = u16::from_le_bytes([vip.vram[obase + 6], vip.vram[obase + 7]]);
            if (jp & 0xC000) != 0 {
                let s_jx = (((jx << 6) as i16) >> 6) as i32;
                let s_jp = (((jp << 6) as i16) >> 6) as i32;
                oam_summary.push(format!(
                    "OBJ#{idx:04} JX={s_jx} JY={} JP={s_jp} CHR=0x{:03X} E={}{}",
                    jy & 0xFF,
                    jca & 0x7FF,
                    if (jp & 0x8000) != 0 { "L" } else { "-" },
                    if (jp & 0x4000) != 0 { "R" } else { "-" }
                ));
                if oam_summary.len() >= 16 {
                    break;
                }
            }
        }

        // VIP + Timer + Gamepad + VSU 6-ch telemetry registers.
        let mut extra_registers = vec![
            RegisterEntry::new("VIP_INTPND", u32::from(vip.intpnd), 16),
            RegisterEntry::new("VIP_INTENB", u32::from(vip.intenb), 16),
            RegisterEntry::new("VIP_DPSTTS", u32::from(vip.read_dpstts()), 16),
            RegisterEntry::new("VIP_DPCTRL", u32::from(vip.dpctrl), 16),
            RegisterEntry::new("VIP_XPSTTS", u32::from(vip.read_xpstts()), 16),
            RegisterEntry::new("VIP_XPCTRL", u32::from(vip.xpctrl), 16),
            RegisterEntry::new("VIP_BRT1", u32::from(vip.brt1), 8),
            RegisterEntry::new("VIP_BRT2", u32::from(vip.brt2), 8),
            RegisterEntry::new("VIP_BRT3", u32::from(vip.brt3), 8),
            RegisterEntry::new("VIP_BKCOL", u32::from(vip.bkcol), 8),
            RegisterEntry::new("VIP_FRMCYC", u32::from(vip.frmcyc), 8),
            RegisterEntry::new("VIP_DISP_FB", u32::from(vip.disp_fb), 8),
            RegisterEntry::new("VIP_SPT0", u32::from(vip.spt[0]), 16),
            RegisterEntry::new("VIP_SPT1", u32::from(vip.spt[1]), 16),
            RegisterEntry::new("VIP_SPT2", u32::from(vip.spt[2]), 16),
            RegisterEntry::new("VIP_SPT3", u32::from(vip.spt[3]), 16),
            RegisterEntry::new("TMR_CNT", u32::from(self.bus.timer.counter), 16),
            RegisterEntry::new("TMR_RELOAD", u32::from(self.bus.timer.reload), 16),
            RegisterEntry::new("TMR_TCR", u32::from(self.bus.timer.read_tcr()), 8),
            RegisterEntry::new("PAD_DATA", u32::from(self.bus.gamepad.latched_data), 16),
            RegisterEntry::new("PAD_SCR", u32::from(self.bus.gamepad.read_scr()), 8),
        ];

        static VSU_CH_NAMES: [&str; VSU_CHANNEL_COUNT] = [
            "VSU_CH1", "VSU_CH2", "VSU_CH3", "VSU_CH4", "VSU_CH5", "VSU_CH6",
        ];
        for (idx, &name) in VSU_CH_NAMES.iter().enumerate() {
            let ch = &self.bus.vsu.channels[idx];
            // Packed telemetry: [enabled(31) | env(27..24) | lrv(23..16) | current_freq(10..0)]
            let packed = (u32::from(ch.enabled) << 31)
                | (u32::from(ch.env_level & 0xF) << 24)
                | (u32::from(ch.lrv) << 16)
                | u32::from(ch.current_freq & 0x7FF);
            extra_registers.push(RegisterEntry::new(name, packed, 32));
        }

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: u16::from(vip.xp_sb) * 8,
            dot: (self.frame_cycle & 0xFFFF) as u16,
            palettes_rgba,
            tile_atlas_width: ATLAS_W,
            tile_atlas_height: ATLAS_H,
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
            addr: addr & VB_BUS_ADDR_MASK,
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
