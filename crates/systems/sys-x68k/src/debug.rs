// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`X68kMachine`]:
//! - MC68000 / MC68030 + On-Chip PMMU (`VBR`, `CACR`, `CAAR`, `MSP`, `CRP`, `SRP`, `TC`, `TT0`,
//!   `TT1`, `MMUSR`) + MC68881/68882 FPU (`FPCR`, `FPSR`, `FPIAR`, `FP0..FP7`) register inspection
//! - Model-aware disassembly via `wasmulator_cpu_m68k::disassemble_at_model`
//! - 10 inspectable memory regions (`MAIN_RAM` id 0, `HIGH_RAM` id 1, `GVRAM`, `TVRAM`, `SRAM`,
//!   `CYNTHIA_SPRITES`, `CYNTHIA_PCG_BG`, `CGROM`, `IPL_ROM`, `BUS`)
//! - Structured [`VideoDebugSnapshot`] exposing CRTC/Vicon/Cynthia/OPM/ADPCM telemetry
//! - Execute and memory read/write breakpoints.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_m68k::{disassemble_at_model, CpuM68kCore};

use crate::machine::X68kMachine;
use crate::profile::{
    X68030_HIGH_RAM_BASE, X68030_HIGH_RAM_BYTES, X68K_CGROM_BYTES, X68K_IPL_ROM_BYTES,
    X68K_SRAM_BYTES,
};
use crate::video::{CYNTHIA_RAM_BYTES, GVRAM_BYTES, TVRAM_BYTES};

/// Static inspectable Sharp X68000 / X68030 memory regions (`region_id = 0` is Main RAM and
/// `region_id = 1` is 32-bit MC68030 High RAM, matching `CheatEngine` & Web RAM Search).
pub static X68K_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "MAIN_RAM",
        base_addr: 0x0000_0000,
        size: 12 * 1024 * 1024,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "HIGH_RAM",
        base_addr: X68030_HIGH_RAM_BASE,
        size: X68030_HIGH_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "GVRAM",
        base_addr: 0x00C0_0000,
        size: GVRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "TVRAM",
        base_addr: 0x00E0_0000,
        size: TVRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "SRAM",
        base_addr: 0x00ED_0000,
        size: X68K_SRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "CYNTHIA_SPRITES",
        base_addr: 0x00EB_0000,
        size: 0x0400,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "CYNTHIA_PCG_BG",
        base_addr: 0x00EB_8000,
        size: CYNTHIA_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "CGROM",
        base_addr: 0x00F0_0000,
        size: X68K_CGROM_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 8,
        name: "IPL_ROM",
        base_addr: 0x00FE_0000,
        size: X68K_IPL_ROM_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 9,
        name: "BUS",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
        writable: true,
    },
];

impl DebugInspector for X68kMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let d = self.cpu.d();
        let a = self.cpu.a();
        let mut regs = vec![
            RegisterEntry::new("D0", d[0], 32),
            RegisterEntry::new("D1", d[1], 32),
            RegisterEntry::new("D2", d[2], 32),
            RegisterEntry::new("D3", d[3], 32),
            RegisterEntry::new("D4", d[4], 32),
            RegisterEntry::new("D5", d[5], 32),
            RegisterEntry::new("D6", d[6], 32),
            RegisterEntry::new("D7", d[7], 32),
            RegisterEntry::new("A0", a[0], 32),
            RegisterEntry::new("A1", a[1], 32),
            RegisterEntry::new("A2", a[2], 32),
            RegisterEntry::new("A3", a[3], 32),
            RegisterEntry::new("A4", a[4], 32),
            RegisterEntry::new("A5", a[5], 32),
            RegisterEntry::new("A6", a[6], 32),
            RegisterEntry::new("A7", a[7], 32),
            RegisterEntry::new("PC", self.cpu.pc(), 32),
            RegisterEntry::new("SR", u32::from(self.cpu.sr()), 16),
        ];

        match &self.cpu {
            CpuM68kCore::Mc68000(c) => {
                regs.push(RegisterEntry::new("USP", c.usp(), 32));
                regs.push(RegisterEntry::new("SSP", c.ssp(), 32));
                regs.push(RegisterEntry::new("IRD", u32::from(c.ird), 16));
                regs.push(RegisterEntry::new("IRC", u32::from(c.irc), 16));
            }
            CpuM68kCore::Mc68030(c) => {
                regs.push(RegisterEntry::new("USP", c.usp(), 32));
                regs.push(RegisterEntry::new("ISP", c.ssp(), 32));
                regs.push(RegisterEntry::new("MSP", c.msp(), 32));
                regs.push(RegisterEntry::new("VBR", c.vbr, 32));
                regs.push(RegisterEntry::new("CACR", c.cacr, 32));
                regs.push(RegisterEntry::new("CAAR", c.caar, 32));
                regs.push(RegisterEntry::new("TC", c.mmu.tc, 32));
                regs.push(RegisterEntry::new("CRP_HI", (c.mmu.crp >> 32) as u32, 32));
                regs.push(RegisterEntry::new("CRP_LO", c.mmu.crp as u32, 32));
                regs.push(RegisterEntry::new("SRP_HI", (c.mmu.srp >> 32) as u32, 32));
                regs.push(RegisterEntry::new("SRP_LO", c.mmu.srp as u32, 32));
                regs.push(RegisterEntry::new("TT0", c.mmu.tt0, 32));
                regs.push(RegisterEntry::new("TT1", c.mmu.tt1, 32));
                regs.push(RegisterEntry::new("MMUSR", u32::from(c.mmu.mmusr), 16));
                regs.push(RegisterEntry::new("FPCR", c.fpu.fpcr, 32));
                regs.push(RegisterEntry::new("FPSR", c.fpu.fpsr, 32));
                regs.push(RegisterEntry::new("FPIAR", c.fpu.fpiar, 32));
                for (i, fp) in c.fpu.fp.iter().enumerate() {
                    regs.push(RegisterEntry::new(
                        match i {
                            0 => "FP0_SE",
                            1 => "FP1_SE",
                            2 => "FP2_SE",
                            3 => "FP3_SE",
                            4 => "FP4_SE",
                            5 => "FP5_SE",
                            6 => "FP6_SE",
                            _ => "FP7_SE",
                        },
                        u32::from(fp.sign_exp),
                        16,
                    ));
                }
            }
        }
        regs.push(RegisterEntry::new(
            "CYC",
            (self.cpu.total_cycles() & 0xFFFF_FFFF) as u32,
            32,
        ));
        regs
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        if name.len() == 2 {
            let b = name.as_bytes();
            let kind = b[0].to_ascii_uppercase();
            if b[1].is_ascii_digit() {
                let idx = usize::from(b[1] - b'0');
                if idx < 8 {
                    match &mut self.cpu {
                        CpuM68kCore::Mc68000(c) => {
                            if kind == b'D' {
                                c.d[idx] = value;
                                return true;
                            } else if kind == b'A' {
                                c.a[idx] = value;
                                c.sync_stack_pointers();
                                return true;
                            }
                        }
                        CpuM68kCore::Mc68030(c) => {
                            if kind == b'D' {
                                c.d[idx] = value;
                                return true;
                            } else if kind == b'A' {
                                c.a[idx] = value;
                                c.sync_stack_pointers();
                                return true;
                            }
                        }
                    }
                }
            }
        }
        if name.eq_ignore_ascii_case("PC") {
            match &mut self.cpu {
                CpuM68kCore::Mc68000(c) => {
                    let _ = c.set_pc_and_prefetch(&mut self.bus, value);
                }
                CpuM68kCore::Mc68030(c) => {
                    let _ = c.set_pc_and_prefetch(&mut self.bus, value);
                }
            }
            return true;
        }
        if name.eq_ignore_ascii_case("SR") {
            match &mut self.cpu {
                CpuM68kCore::Mc68000(c) => c.set_sr(value as u16),
                CpuM68kCore::Mc68030(c) => c.set_sr(value as u16),
            }
            return true;
        }
        if name.eq_ignore_ascii_case("VBR") {
            if let CpuM68kCore::Mc68030(c) = &mut self.cpu {
                c.vbr = value;
                return true;
            }
        }
        false
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let model = self.cpu.model();
        let addr_mask = match self.cpu {
            CpuM68kCore::Mc68000(_) => 0x00FF_FFFF,
            CpuM68kCore::Mc68030(_) => 0xFFFF_FFFF,
        };
        let mut out = Vec::with_capacity(count);
        let mut cur = addr & addr_mask & !1;
        for _ in 0..count {
            let ins = disassemble_at_model(&self.bus, cur, model);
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
            cur = cur.wrapping_add(u32::from(ins.len.max(2))) & addr_mask;
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        X68K_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => copy_slice(&self.bus.main_ram, off, out),
            1 => copy_slice(&self.bus.high_ram, off, out),
            2 => {
                let avail = GVRAM_BYTES.saturating_sub(off).min(out.len());
                for (i, dst) in out[..avail].iter_mut().enumerate() {
                    let byte_off = off + i;
                    let w = self.bus.video.gvram[byte_off >> 1];
                    *dst = if (byte_off & 1) == 0 {
                        (w >> 8) as u8
                    } else {
                        w as u8
                    };
                }
                avail
            }
            3 => copy_slice(&self.bus.video.tvram, off, out),
            4 => copy_slice(&self.bus.sram, off, out),
            5 => {
                let avail = 0x0400usize.saturating_sub(off).min(out.len());
                for (i, dst) in out[..avail].iter_mut().enumerate() {
                    *dst = self.bus.video.read_cynthia8(off + i);
                }
                avail
            }
            6 => copy_slice(&self.bus.video.cynthia_ram, off, out),
            7 => {
                let avail = X68K_CGROM_BYTES.saturating_sub(off).min(out.len());
                for (i, dst) in out[..avail].iter_mut().enumerate() {
                    *dst = self.bus.cgrom.read8(off + i);
                }
                avail
            }
            8 => copy_slice(&self.bus.ipl_rom, off, out),
            9 => {
                let avail = (0x0100_0000usize).saturating_sub(off).min(out.len());
                for (i, dst) in out[..avail].iter_mut().enumerate() {
                    *dst = self.bus.peek_bus8((off + i) as u32);
                }
                avail
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                let n = self.bus.main_ram.len().saturating_sub(off).min(data.len());
                self.bus.main_ram[off..off + n].copy_from_slice(&data[..n]);
                for byte_off in (off..off + n).step_by(4096) {
                    self.bus
                        .fastmem
                        .dirty_bitset_mut()
                        .mark_addr_dirty(byte_off as u32);
                }
                if n > 0 {
                    self.bus
                        .fastmem
                        .dirty_bitset_mut()
                        .mark_addr_dirty((off + n - 1) as u32);
                }
                n
            }
            1 => {
                let n = self.bus.high_ram.len().saturating_sub(off).min(data.len());
                self.bus.high_ram[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            2 => {
                let n = GVRAM_BYTES.saturating_sub(off).min(data.len());
                for (i, &b) in data[..n].iter().enumerate() {
                    let byte_off = off + i;
                    let idx = byte_off >> 1;
                    let cur = self.bus.video.gvram[idx];
                    self.bus.video.gvram[idx] = if (byte_off & 1) == 0 {
                        (cur & 0x00FF) | (u16::from(b) << 8)
                    } else {
                        (cur & 0xFF00) | u16::from(b)
                    };
                }
                n
            }
            3 => {
                let n = TVRAM_BYTES.saturating_sub(off).min(data.len());
                self.bus.video.tvram[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            4 => {
                let n = self.bus.sram.len().saturating_sub(off).min(data.len());
                self.bus.sram[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            5 => {
                let n = 0x0400usize.saturating_sub(off).min(data.len());
                for (i, &b) in data[..n].iter().enumerate() {
                    self.bus.video.write_cynthia8(off + i, b);
                }
                n
            }
            6 => {
                let n = CYNTHIA_RAM_BYTES.saturating_sub(off).min(data.len());
                self.bus.video.cynthia_ram[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            9 => {
                let n = (0x0100_0000usize).saturating_sub(off).min(data.len());
                for (i, &b) in data[..n].iter().enumerate() {
                    use wasmulator_cpu_m68k::BusM68k;
                    self.bus.write8((off + i) as u32, b);
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let mut palettes_rgba = Vec::with_capacity(512);
        for &w in self.bus.video.gpal.iter().chain(self.bus.video.tpal.iter()) {
            palettes_rgba.push(crate::video::grb555i_to_rgba_u32(w));
        }
        let r2 = self.bus.video.vicon_r2;
        let w = self.bus.video.active_width;
        let h = self.bus.video.active_height;
        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from("Text Plane (TVRAM)"),
                enabled: self.bus.video.options.text_enabled && (r2 & 0x0020) != 0,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("Graphics Plane (GVRAM)"),
                enabled: self.bus.video.options.gvram_enabled && (r2 & 0x001F) != 0,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 2,
                name: String::from("Cynthia BG0"),
                enabled: self.bus.video.options.bg_enabled
                    && (r2 & 0x0040) != 0
                    && (self.bus.video.bg_ctrl & 0x0201) == 0x0201,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 3,
                name: String::from("Cynthia BG1"),
                enabled: self.bus.video.options.bg_enabled
                    && (r2 & 0x0040) != 0
                    && (self.bus.video.bg_ctrl & 0x0208) == 0x0208,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 4,
                name: String::from("Cynthia Sprites (128)"),
                enabled: self.bus.video.options.sprites_enabled
                    && (r2 & 0x0040) != 0
                    && (self.bus.video.bg_ctrl & 0x0200) != 0,
                width: w,
                height: h,
            },
        ];

        let mut oam_summary = Vec::new();
        for (idx, s) in self.bus.video.sprites.iter().enumerate() {
            if (s.prio & 0x03) != 0 && oam_summary.len() < 32 {
                oam_summary.push(format!(
                    "SP#{idx:03} ({},{}) pcg={:02X} pal={} prio={}",
                    i32::from(s.x & 0x3FF) - 16,
                    i32::from(s.y & 0x3FF) - 16,
                    s.attr & 0xFF,
                    (s.attr >> 8) & 0x0F,
                    s.prio & 0x03,
                ));
            }
        }

        let extra_registers = vec![
            RegisterEntry::new("CRTC_R09", u32::from(self.bus.video.crtc_regs[9]), 16),
            RegisterEntry::new("CRTC_R20", u32::from(self.bus.video.crtc_regs[20]), 16),
            RegisterEntry::new("VICON_R0", u32::from(self.bus.video.vicon_r0), 16),
            RegisterEntry::new("VICON_R1", u32::from(self.bus.video.vicon_r1), 16),
            RegisterEntry::new("VICON_R2", u32::from(self.bus.video.vicon_r2), 16),
            RegisterEntry::new("BG_CTRL", u32::from(self.bus.video.bg_ctrl), 16),
            RegisterEntry::new(
                "PMMU_INV",
                (self.bus.mmu_invalidations & 0xFFFF_FFFF) as u32,
                32,
            ),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: self.current_scanline(),
            dot: 0,
            palettes_rgba,
            tile_atlas_width: 0,
            tile_atlas_height: 0,
            tile_atlas_rgba: Vec::new(),
            oam_summary,
            layers,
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

#[inline]
fn copy_slice(src: &[u8], off: usize, out: &mut [u8]) -> usize {
    let n = src.len().saturating_sub(off).min(out.len());
    out[..n].copy_from_slice(&src[off..off + n]);
    n
}
