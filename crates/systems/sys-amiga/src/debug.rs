// SPDX-License-Identifier: MIT
//! Complete [`DebugInspector`] implementation for [`AmigaMachine`]:
//! - MC68000 / MC68020 (`D0..D7`, `A0..A7`, `PC`, `SR`, `USP`, `SSP`/`ISP`, `MSP`, `VBR`, `CACR`,
//!   `CAAR`, `CYC`) register read & write hooks
//! - Model-aware M68k disassembly via [`CpuM68k020Core::disassemble`]
//! - 6 inspectable memory regions aligned 1:1 with `AmigaCheatDecoder` (`0=CHIP_RAM`, `1=FAST_RAM`,
//!   `2=SLOW_RAM`, `3=KICKSTART_ROM`, `4=CUSTOM_REGS`, `5=BUS`)
//! - Structured [`VideoDebugSnapshot`] exposing active 32/256-entry palette, Copper list
//!   disassembly (`COP1LC`/`COP2LC`), Blitter/Denise/Lisa/Paula/CIA/Floppy/CoW telemetry,
//!   and sprite summary
//! - Execute and memory breakpoints.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_m68k::{disassemble_at, disassemble_at_68020, BusM68k, CpuM68k020Core};

use crate::copper::AmigaCopper;
use crate::machine::AmigaMachine;
use crate::profile::{
    AMIGA_CHIP_RAM_BASE, AMIGA_FAST_RAM_BASE, AMIGA_KICKSTART_512K, AMIGA_KICKSTART_BASE,
    AMIGA_MAX_CHIP_RAM_BYTES, AMIGA_MAX_FAST_RAM_BYTES, AMIGA_MAX_SLOW_RAM_BYTES,
    AMIGA_SLOW_RAM_BASE,
};

/// Static inspectable Commodore Amiga memory regions (`0=CHIP_RAM`, `1=FAST_RAM`, `2=SLOW_RAM`
/// matching `AmigaCheatDecoder` in `crates/core/runtime/src/cheat_p20.rs` 1:1).
pub static AMIGA_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "CHIP_RAM",
        base_addr: AMIGA_CHIP_RAM_BASE,
        size: AMIGA_MAX_CHIP_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "FAST_RAM",
        base_addr: AMIGA_FAST_RAM_BASE,
        size: AMIGA_MAX_FAST_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "SLOW_RAM",
        base_addr: AMIGA_SLOW_RAM_BASE,
        size: AMIGA_MAX_SLOW_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "KICKSTART_ROM",
        base_addr: AMIGA_KICKSTART_BASE,
        size: AMIGA_KICKSTART_512K as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 4,
        name: "CUSTOM_REGS",
        base_addr: 0x00DF_F000,
        size: 0x0200,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "BUS",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
        writable: true,
    },
];

#[inline]
fn copy_slice(src: &[u8], off: usize, out: &mut [u8]) -> usize {
    let avail = src.len().saturating_sub(off).min(out.len());
    if avail > 0 {
        out[..avail].copy_from_slice(&src[off..off + avail]);
    }
    avail
}

impl DebugInspector for AmigaMachine {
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
            RegisterEntry::new("USP", self.cpu.usp(), 32),
            RegisterEntry::new("SSP", self.cpu.ssp(), 32),
        ];
        match &self.cpu {
            CpuM68k020Core::Mc68000(c) => {
                regs.push(RegisterEntry::new("IRD", u32::from(c.ird), 16));
                regs.push(RegisterEntry::new("IRC", u32::from(c.irc), 16));
            }
            CpuM68k020Core::Mc68020(c) => {
                regs.push(RegisterEntry::new("MSP", c.msp(), 32));
                regs.push(RegisterEntry::new("VBR", c.vbr, 32));
                regs.push(RegisterEntry::new("CACR", c.cacr, 32));
                regs.push(RegisterEntry::new("CAAR", c.caar, 32));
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
                        CpuM68k020Core::Mc68000(c) => {
                            if kind == b'D' {
                                c.d[idx] = value;
                                return true;
                            } else if kind == b'A' {
                                c.a[idx] = value;
                                c.sync_stack_pointers();
                                return true;
                            }
                        }
                        CpuM68k020Core::Mc68020(c) => {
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
                CpuM68k020Core::Mc68000(c) => c.stopped = false,
                CpuM68k020Core::Mc68020(c) => c.stopped = false,
            }
            let _ = self.cpu.set_pc_and_prefetch(&mut self.bus, value);
            return true;
        }
        if name.eq_ignore_ascii_case("SR") {
            self.cpu.set_sr(value as u16);
            return true;
        }
        if name.eq_ignore_ascii_case("VBR") {
            if let CpuM68k020Core::Mc68020(c) = &mut self.cpu {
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
        let addr_mask = if self.cpu.is_68020() {
            0xFFFF_FFFF
        } else {
            0x00FF_FFFF
        };
        let mut out = Vec::with_capacity(count);
        let mut cur = addr & addr_mask & !1;
        for _ in 0..count {
            let ins = if self.cpu.is_68020() {
                disassemble_at_68020(&self.bus, cur)
            } else {
                disassemble_at(&self.bus, cur)
            };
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
        AMIGA_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => copy_slice(&self.bus.chip_ram, off, out),
            1 => copy_slice(&self.bus.fast_ram, off, out),
            2 => copy_slice(&self.bus.slow_ram, off, out),
            3 => copy_slice(&self.bus.kickstart_rom, off, out),
            4 => {
                let avail = 0x0200usize.saturating_sub(off).min(out.len());
                for (i, dst) in out[..avail].iter_mut().enumerate() {
                    let a = (off + i) as u16;
                    let w = self.bus.peek_custom_reg(a & 0x01FE);
                    *dst = if (a & 1) == 0 {
                        (w >> 8) as u8
                    } else {
                        (w & 0xFF) as u8
                    };
                }
                avail
            }
            5 => {
                let avail = 0x0100_0000usize.saturating_sub(off).min(out.len());
                for (i, dst) in out[..avail].iter_mut().enumerate() {
                    *dst = self.bus.peek8(offset.wrapping_add(i as u32));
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
                let avail = self.bus.chip_ram.len().saturating_sub(off).min(data.len());
                if avail > 0 {
                    self.bus.chip_ram[off..off + avail].copy_from_slice(&data[..avail]);
                    self.bus.mark_chip_range_dirty(offset, avail);
                }
                avail
            }
            1 => {
                let avail = self.bus.fast_ram.len().saturating_sub(off).min(data.len());
                if avail > 0 {
                    self.bus.fast_ram[off..off + avail].copy_from_slice(&data[..avail]);
                    self.bus.mark_fast_range_dirty(offset, avail);
                }
                avail
            }
            2 => {
                let avail = self.bus.slow_ram.len().saturating_sub(off).min(data.len());
                if avail > 0 {
                    self.bus.slow_ram[off..off + avail].copy_from_slice(&data[..avail]);
                    self.bus.mark_slow_range_dirty(offset, avail);
                }
                avail
            }
            4 => {
                let avail = 0x0200usize.saturating_sub(off).min(data.len());
                let mut i = 0;
                while i + 1 < avail {
                    let a = (off + i) as u16;
                    if (a & 1) == 0 {
                        let w = u16::from_be_bytes([data[i], data[i + 1]]);
                        self.bus.write_custom_reg(a, w);
                    }
                    i += 2;
                }
                avail
            }
            5 => {
                let avail = 0x0100_0000usize.saturating_sub(off).min(data.len());
                for (i, &b) in data[..avail].iter().enumerate() {
                    self.bus.write8(offset.wrapping_add(i as u32), b);
                }
                avail
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let pal_count = if self.bus.video.is_aga { 256 } else { 32 };
        let mut palettes_rgba = Vec::with_capacity(pal_count);
        for i in 0..pal_count {
            let r = u32::from(self.bus.video.palette_r[i]);
            let g = u32::from(self.bus.video.palette_g[i]);
            let b = u32::from(self.bus.video.palette_b[i]);
            palettes_rgba.push((r << 24) | (g << 16) | (b << 8) | 0xFF);
        }

        // Combine sprite summary + Copper list disassembly into `oam_summary` for TUI/Web views.
        let mut oam_summary = Vec::with_capacity(24);
        let ecs_or_aga = self.bus.video.is_ecs_or_aga();
        for (i, spr) in self.bus.video.sprites.iter().enumerate() {
            oam_summary.push(format!(
                "SPR{i}: PT=${:06X} H={} V={}..{} {}",
                spr.pt,
                spr.hstart_lores(),
                spr.vstart_for(ecs_or_aga),
                spr.vstop_for(ecs_or_aga),
                if spr.attached() { "ATTACH" } else { "STD" }
            ));
        }
        let cop_lines =
            AmigaCopper::disassemble_list(&self.bus.chip_ram, self.bus.copper.cop1lc, 12);
        for line in cop_lines {
            oam_summary.push(format!("COP1 {line}"));
        }

        let w = self.bus.video.active_width;
        let h = self.bus.video.active_height;
        let bpu = self.bus.video.active_bitplanes();
        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: format!("Playfield 1 ({bpu} BPL)"),
                enabled: (self.bus.dmacon & 0x0300) == 0x0300 && bpu > 0,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("Playfield 2 (DPF)"),
                enabled: self.bus.video.is_dpf(),
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 2,
                name: String::from("Sprites (SPR0..SPR7)"),
                enabled: (self.bus.dmacon & 0x0220) == 0x0220,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 3,
                name: String::from("Copper (COP1LC/COP2LC)"),
                enabled: (self.bus.dmacon & 0x0280) == 0x0280 && !self.bus.copper.halted,
                width: w,
                height: h,
            },
        ];

        let cow = self.bus.ide.cow_stats();
        let extra_registers = vec![
            RegisterEntry::new("DMACON", u32::from(self.bus.dmacon), 16),
            RegisterEntry::new("INTENA", u32::from(self.bus.intena), 16),
            RegisterEntry::new("INTREQ", u32::from(self.bus.intreq), 16),
            RegisterEntry::new("ADKCON", u32::from(self.bus.adkcon), 16),
            RegisterEntry::new("BPLCON0", u32::from(self.bus.video.bplcon0), 16),
            RegisterEntry::new("BPLCON1", u32::from(self.bus.video.bplcon1), 16),
            RegisterEntry::new("BPLCON2", u32::from(self.bus.video.bplcon2), 16),
            RegisterEntry::new("BPLCON3", u32::from(self.bus.video.bplcon3), 16),
            RegisterEntry::new("FMODE", u32::from(self.bus.video.fmode), 16),
            RegisterEntry::new("COP1LC", self.bus.copper.cop1lc, 32),
            RegisterEntry::new("COP2LC", self.bus.copper.cop2lc, 32),
            RegisterEntry::new("COPPC", self.bus.copper.pc, 32),
            RegisterEntry::new("BLTCON0", u32::from(self.bus.blitter.bltcon0), 16),
            RegisterEntry::new("BLTCON1", u32::from(self.bus.blitter.bltcon1), 16),
            RegisterEntry::new("BLT_DONE", self.bus.blitter.blits_completed, 32),
            RegisterEntry::new("AUD0_VOL", u32::from(self.bus.audio.channels[0].vol), 8),
            RegisterEntry::new("AUD1_VOL", u32::from(self.bus.audio.channels[1].vol), 8),
            RegisterEntry::new("AUD2_PER", u32::from(self.bus.audio.channels[2].per), 16),
            RegisterEntry::new("AUD3_PER", u32::from(self.bus.audio.channels[3].per), 16),
            RegisterEntry::new("CIAA_PRA", u32::from(self.bus.ciaa.pra), 8),
            RegisterEntry::new("CIAA_TOD", self.bus.ciaa.tod, 24),
            RegisterEntry::new("CIAB_PRB", u32::from(self.bus.ciab.prb), 8),
            RegisterEntry::new("CIAB_TOD", self.bus.ciab.tod, 24),
            RegisterEntry::new("DF0_CYL", u32::from(self.bus.floppy.drives[0].cylinder), 8),
            RegisterEntry::new("HDF_COW_DIRTY", cow.dirty_blocks, 32),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: self.current_scanline(),
            dot: self.bus.beam_hpos,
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
