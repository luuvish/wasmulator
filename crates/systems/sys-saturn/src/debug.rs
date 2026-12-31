// SPDX-License-Identifier: MIT
//! Complete Quad-CPU [`DebugInspector`] implementation for [`SaturnMachine`]:
//! - `cpu_id == 0`: **Master SH-2** (`R0..R15`, `PC`, `PR`, `SR`, `GBR`, `VBR`, `MACH`, `MACL`,
//!   `CCR`, `FRC`, `ICR`, `SCU_IMS`, `SCU_IST`, `CYC`) + SH-2 disassembly.
//! - `cpu_id == 1`: **Slave SH-2** (`R0..R15`, `PC`, `PR`, `SR`, `GBR`, `VBR`, `MACH`, `MACL`,
//!   `CCR`, `FRC`, `ICR`, `SLAVE_ON`, `CYC`) + SH-2 disassembly.
//! - `cpu_id == 2`: **`14.3 MHz` SCU DSP** (`PC`, `TOP`, `LOP`, `CT0..CT3`, `RX`, `RY`, `AC_HI`,
//!   `AC_LO`, `P_HI`, `P_LO`, `RA0`, `WA0`, `PPAF`, `CYC`) + SCU DSP disassembly.
//! - `cpu_id == 3`: **Motorola 68EC000 Sound CPU** (`D0..D7`, `A0..A7`, `PC`, `SR`, `USP`, `SSP`,
//!   `M68K_ON`, `SCSP_MVOL`, `SCIPD`, `MCIPD`, `ACTIVE_SLOTS`) + M68k disassembly over `512 KiB`
//!   SCSP Sound RAM.
//! - 9 inspectable memory regions aligned with `SaturnActionReplayDecoder` (`0=WRAM_H`, `1=WRAM_L`,
//!   `2=VDP1_VRAM`, `3=VDP2_VRAM`, `4=VDP2_CRAM`, `5=SCSP_RAM`, `6=BIOS_ROM`, `7=BUP_INT`,
//!   `8=CART_RAM`).
//! - Full VDP1 / VDP2 (`NBG0`–`NBG3` & `RBG0`/`RBG1`) / SCSP / CD Block telemetry via
//!   [`DebugInspector::inspect_video_state`].

use std::borrow::Cow;

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_m68k::disassemble_at as disassemble_m68k_at;
use wasmulator_cpu_sh2::disassemble_word as disassemble_sh2_word;
use wasmulator_saturn_vdp::{vdp2_reg, VDP1_VRAM_BYTES, VDP2_CRAM_BYTES, VDP2_VRAM_BYTES};
use wasmulator_sound_scsp::SCSP_RAM_BYTES;

use crate::bus::ScspM68kPeekBus;
use crate::machine::SaturnMachine;
use crate::profile::{
    SATURN_BIOS_BYTES, SATURN_BUP_INT_BYTES, SATURN_CART_RAM_4M_BYTES, SATURN_WRAM_H_BYTES,
    SATURN_WRAM_L_BYTES,
};
use crate::scu::disasm_scu_dsp;

/// Static inspectable Sega Saturn memory regions aligned with `SaturnActionReplayDecoder`, TUI,
/// Web RAM Search, and SH-2 / M68k GDB-stub.
pub static SATURN_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM_H",
        base_addr: 0x0600_0000,
        size: SATURN_WRAM_H_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "WRAM_L",
        base_addr: 0x0020_0000,
        size: SATURN_WRAM_L_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "VDP1_VRAM",
        base_addr: 0x05C0_0000,
        size: VDP1_VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "VDP2_VRAM",
        base_addr: 0x05E0_0000,
        size: VDP2_VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "VDP2_CRAM",
        base_addr: 0x05F0_0000,
        size: VDP2_CRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "SCSP_RAM",
        base_addr: 0x05A0_0000,
        size: SCSP_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "BIOS_ROM",
        base_addr: 0x0000_0000,
        size: SATURN_BIOS_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 7,
        name: "BUP_INT",
        base_addr: 0x0018_0000,
        size: SATURN_BUP_INT_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 8,
        name: "CART_RAM",
        base_addr: 0x0240_0000,
        size: SATURN_CART_RAM_4M_BYTES as u32,
        writable: true,
    },
];

fn parse_reg_idx(name: &str, prefix: &str, limit: usize) -> Option<usize> {
    let t = name.trim();
    if t.len() <= prefix.len() || !t[..prefix.len()].eq_ignore_ascii_case(prefix) {
        return None;
    }
    let idx: usize = t[prefix.len()..].parse().ok()?;
    (idx < limit).then_some(idx)
}

impl DebugInspector for SaturnMachine {
    fn cpu_count(&self) -> u8 {
        4
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            0 => {
                let mut out = Vec::with_capacity(32);
                for i in 0..16usize {
                    out.push(RegisterEntry {
                        name: Cow::Owned(format!("R{i}")),
                        value: self.master_cpu.gpr(i),
                        bits: 32,
                    });
                }
                out.push(RegisterEntry::new("PC", self.master_cpu.pc(), 32));
                out.push(RegisterEntry::new("PR", self.master_cpu.pr(), 32));
                out.push(RegisterEntry::new("SR", self.master_cpu.sr(), 32));
                out.push(RegisterEntry::new("GBR", self.master_cpu.gbr(), 32));
                out.push(RegisterEntry::new("VBR", self.master_cpu.vbr(), 32));
                out.push(RegisterEntry::new("MACH", self.master_cpu.mach(), 32));
                out.push(RegisterEntry::new("MACL", self.master_cpu.macl(), 32));
                out.push(RegisterEntry::new(
                    "CCR",
                    u32::from(self.master_cpu.cache().ccr),
                    8,
                ));
                out.push(RegisterEntry::new(
                    "FRC",
                    u32::from(self.master_cpu.periph().frt.frc),
                    16,
                ));
                out.push(RegisterEntry::new(
                    "ICR",
                    u32::from(self.master_cpu.periph().frt.icr),
                    16,
                ));
                out.push(RegisterEntry::new("SCU_IMS", self.bus.scu.ims, 32));
                out.push(RegisterEntry::new("SCU_IST", self.bus.scu.ist, 32));
                out.push(RegisterEntry::new(
                    "CYC",
                    (self.master_cpu.cycles() & 0xFFFF_FFFF) as u32,
                    32,
                ));
                out
            }
            1 => {
                let mut out = Vec::with_capacity(30);
                for i in 0..16usize {
                    out.push(RegisterEntry {
                        name: Cow::Owned(format!("R{i}")),
                        value: self.slave_cpu.gpr(i),
                        bits: 32,
                    });
                }
                out.push(RegisterEntry::new("PC", self.slave_cpu.pc(), 32));
                out.push(RegisterEntry::new("PR", self.slave_cpu.pr(), 32));
                out.push(RegisterEntry::new("SR", self.slave_cpu.sr(), 32));
                out.push(RegisterEntry::new("GBR", self.slave_cpu.gbr(), 32));
                out.push(RegisterEntry::new("VBR", self.slave_cpu.vbr(), 32));
                out.push(RegisterEntry::new("MACH", self.slave_cpu.mach(), 32));
                out.push(RegisterEntry::new("MACL", self.slave_cpu.macl(), 32));
                out.push(RegisterEntry::new(
                    "CCR",
                    u32::from(self.slave_cpu.cache().ccr),
                    8,
                ));
                out.push(RegisterEntry::new(
                    "FRC",
                    u32::from(self.slave_cpu.periph().frt.frc),
                    16,
                ));
                out.push(RegisterEntry::new(
                    "ICR",
                    u32::from(self.slave_cpu.periph().frt.icr),
                    16,
                ));
                out.push(RegisterEntry::new(
                    "SLAVE_ON",
                    u32::from(self.slave_enabled),
                    1,
                ));
                out.push(RegisterEntry::new(
                    "CYC",
                    (self.slave_cpu.cycles() & 0xFFFF_FFFF) as u32,
                    32,
                ));
                out
            }
            2 => {
                let dsp = &self.bus.scu.dsp;
                vec![
                    RegisterEntry::new("PC", u32::from(dsp.pc), 8),
                    RegisterEntry::new("TOP", u32::from(dsp.top), 8),
                    RegisterEntry::new("LOP", u32::from(dsp.lop), 12),
                    RegisterEntry::new("CT0", u32::from(dsp.ct[0]), 6),
                    RegisterEntry::new("CT1", u32::from(dsp.ct[1]), 6),
                    RegisterEntry::new("CT2", u32::from(dsp.ct[2]), 6),
                    RegisterEntry::new("CT3", u32::from(dsp.ct[3]), 6),
                    RegisterEntry::new("RX", dsp.rx as u32, 32),
                    RegisterEntry::new("RY", dsp.ry as u32, 32),
                    RegisterEntry::new("AC_HI", ((dsp.ac >> 32) & 0xFFFF) as u32, 16),
                    RegisterEntry::new("AC_LO", (dsp.ac & 0xFFFF_FFFF) as u32, 32),
                    RegisterEntry::new("P_HI", ((dsp.p >> 32) & 0xFFFF) as u32, 16),
                    RegisterEntry::new("P_LO", (dsp.p & 0xFFFF_FFFF) as u32, 32),
                    RegisterEntry::new("RA0", dsp.ra0, 25),
                    RegisterEntry::new("WA0", dsp.wa0, 25),
                    RegisterEntry::new("PPAF", dsp.peek_ppaf(), 32),
                    RegisterEntry::new("CYC", (dsp.cycles & 0xFFFF_FFFF) as u32, 32),
                ]
            }
            3 => {
                let mut out = Vec::with_capacity(26);
                let s = self.m68k.save_state();
                for i in 0..8usize {
                    out.push(RegisterEntry {
                        name: Cow::Owned(format!("D{i}")),
                        value: s.d[i],
                        bits: 32,
                    });
                }
                for i in 0..8usize {
                    out.push(RegisterEntry {
                        name: Cow::Owned(format!("A{i}")),
                        value: s.a[i],
                        bits: 32,
                    });
                }
                out.push(RegisterEntry::new("PC", s.pc, 32));
                out.push(RegisterEntry::new("SR", u32::from(s.sr), 16));
                out.push(RegisterEntry::new("USP", s.usp, 32));
                out.push(RegisterEntry::new("SSP", s.ssp, 32));
                out.push(RegisterEntry::new(
                    "M68K_ON",
                    u32::from(self.m68k_enabled),
                    1,
                ));
                out.push(RegisterEntry::new(
                    "SCSP_MVOL",
                    u32::from(self.bus.scsp.mvol),
                    4,
                ));
                out.push(RegisterEntry::new(
                    "SCIPD",
                    u32::from(self.bus.scsp.intc.scipd),
                    16,
                ));
                out.push(RegisterEntry::new(
                    "MCIPD",
                    u32::from(self.bus.scsp.intc.mcipd),
                    16,
                ));
                let active_slots = self
                    .bus
                    .scsp
                    .slots
                    .iter()
                    .filter(|sl| sl.active)
                    .count() as u32;
                out.push(RegisterEntry::new("ACTIVE_SLOTS", active_slots, 8));
                out
            }
            _ => Vec::new(),
        }
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        match cpu_id {
            0 | 1 => {
                let cpu = if cpu_id == 0 {
                    &mut self.master_cpu
                } else {
                    &mut self.slave_cpu
                };
                if name.eq_ignore_ascii_case("PC") {
                    cpu.set_pc(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("PR") {
                    cpu.set_pr(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("SR") {
                    cpu.set_sr(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("GBR") {
                    cpu.set_gbr(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("VBR") {
                    cpu.set_vbr(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("MACH") {
                    cpu.set_mach(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("MACL") {
                    cpu.set_macl(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("SP") {
                    cpu.set_gpr(15, value);
                    return true;
                }
                if let Some(idx) = parse_reg_idx(name, "R", 16) {
                    cpu.set_gpr(idx, value);
                    return true;
                }
                false
            }
            2 => {
                let dsp = &mut self.bus.scu.dsp;
                if name.eq_ignore_ascii_case("PC") {
                    dsp.pc = value as u8;
                    return true;
                }
                if name.eq_ignore_ascii_case("TOP") {
                    dsp.top = value as u8;
                    return true;
                }
                if name.eq_ignore_ascii_case("LOP") {
                    dsp.lop = (value & 0x0FFF) as u16;
                    return true;
                }
                if name.eq_ignore_ascii_case("RX") {
                    dsp.rx = value as i32;
                    return true;
                }
                if name.eq_ignore_ascii_case("RY") {
                    dsp.ry = value as i32;
                    return true;
                }
                if name.eq_ignore_ascii_case("RA0") {
                    dsp.ra0 = value & 0x01FF_FFFF;
                    return true;
                }
                if name.eq_ignore_ascii_case("WA0") {
                    dsp.wa0 = value & 0x01FF_FFFF;
                    return true;
                }
                if let Some(idx) = parse_reg_idx(name, "CT", 4) {
                    dsp.ct[idx] = (value & 0x3F) as u8;
                    return true;
                }
                false
            }
            3 => {
                let mut s = self.m68k.save_state();
                let mut changed = true;
                if name.eq_ignore_ascii_case("PC") {
                    s.pc = value & 0x00FF_FFFE;
                } else if name.eq_ignore_ascii_case("SR") {
                    s.sr = (value as u16) & 0xA71F;
                } else if name.eq_ignore_ascii_case("USP") {
                    s.usp = value;
                } else if name.eq_ignore_ascii_case("SSP") {
                    s.ssp = value;
                } else if let Some(idx) = parse_reg_idx(name, "D", 8) {
                    s.d[idx] = value;
                } else if let Some(idx) = parse_reg_idx(name, "A", 8) {
                    s.a[idx] = value;
                } else {
                    changed = false;
                }
                if changed {
                    self.m68k.load_state(&s);
                }
                changed
            }
            _ => false,
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        let mut out = Vec::with_capacity(count);
        match cpu_id {
            0 | 1 => {
                let mut cur = addr & !1;
                for _ in 0..count {
                    let raw = self.bus.peek_code16_phys(cur);
                    let d = disassemble_sh2_word(cur, raw);
                    let mut bytes = [0u8; 8];
                    let be = raw.to_be_bytes();
                    bytes[0] = be[0];
                    bytes[1] = be[1];
                    out.push(DisasmLine {
                        addr: cur,
                        bytes,
                        byte_len: 2,
                        text: d.as_str().to_string(),
                    });
                    cur = cur.wrapping_add(2);
                }
            }
            2 => {
                let mut cur = (addr & 0xFF) as u8;
                for _ in 0..count {
                    let word = self.bus.scu.dsp.program_ram[usize::from(cur)];
                    let mut bytes = [0u8; 8];
                    bytes[..4].copy_from_slice(&word.to_be_bytes());
                    out.push(DisasmLine {
                        addr: u32::from(cur),
                        bytes,
                        byte_len: 4,
                        text: disasm_scu_dsp(word),
                    });
                    cur = cur.wrapping_add(1);
                }
            }
            3 => {
                let peek_bus = ScspM68kPeekBus(&self.bus.scsp);
                let mut cur = addr & 0x001F_FFFE;
                for _ in 0..count {
                    let d = disassemble_m68k_at(&peek_bus, cur);
                    let step = d.len.clamp(2, 8);
                    let mut bytes = [0u8; 8];
                    for (i, slot) in bytes.iter_mut().take(step as usize).enumerate() {
                        *slot = self.bus.scsp.peek_u8(cur.wrapping_add(i as u32));
                    }
                    out.push(DisasmLine {
                        addr: cur,
                        bytes,
                        byte_len: step,
                        text: d.format_text(),
                    });
                    cur = cur.wrapping_add(u32::from(step));
                }
            }
            _ => {}
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        SATURN_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        if out.is_empty() {
            return 0;
        }
        match region_id {
            0 => {
                let start = (offset & 0x000F_FFFF) as usize;
                let n = out.len().min(self.bus.wram_h.len().saturating_sub(start));
                out[..n].copy_from_slice(&self.bus.wram_h[start..start + n]);
                n
            }
            1 => {
                let start = (offset & 0x000F_FFFF) as usize;
                let n = out.len().min(self.bus.wram_l.len().saturating_sub(start));
                out[..n].copy_from_slice(&self.bus.wram_l[start..start + n]);
                n
            }
            2 => {
                let start = (offset & 0x0007_FFFF) as usize;
                let vram = &self.bus.vdp.vdp1.vram;
                let n = out.len().min(vram.len().saturating_sub(start));
                out[..n].copy_from_slice(&vram[start..start + n]);
                n
            }
            3 => {
                let start = (offset & 0x0007_FFFF) as usize;
                let vram = &self.bus.vdp.vdp2.vram;
                let n = out.len().min(vram.len().saturating_sub(start));
                out[..n].copy_from_slice(&vram[start..start + n]);
                n
            }
            4 => {
                let start = (offset & 0x0000_0FFF) as usize;
                let cram = &self.bus.vdp.vdp2.cram;
                let n = out.len().min(cram.len().saturating_sub(start));
                out[..n].copy_from_slice(&cram[start..start + n]);
                n
            }
            5 => {
                let start = (offset & 0x0007_FFFF) as usize;
                let ram = &self.bus.scsp.sound_ram;
                let n = out.len().min(ram.len().saturating_sub(start));
                out[..n].copy_from_slice(&ram[start..start + n]);
                n
            }
            6 => {
                let start = (offset as usize).min(self.bus.bios_rom.len());
                let n = out.len().min(self.bus.bios_rom.len().saturating_sub(start));
                out[..n].copy_from_slice(&self.bus.bios_rom[start..start + n]);
                n
            }
            7 => {
                let bup = &self.bus.backup_cart.internal_bup;
                let start = (offset as usize).min(bup.len());
                let n = out.len().min(bup.len().saturating_sub(start));
                out[..n].copy_from_slice(&bup[start..start + n]);
                n
            }
            8 => {
                let ram = &self.bus.backup_cart.ext_ram;
                let start = (offset as usize).min(ram.len());
                let n = out.len().min(ram.len().saturating_sub(start));
                out[..n].copy_from_slice(&ram[start..start + n]);
                n
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        if data.is_empty() {
            return 0;
        }
        match region_id {
            0 => {
                let start = (offset & 0x000F_FFFF) as usize;
                let n = data.len().min(self.bus.wram_h.len().saturating_sub(start));
                self.bus.wram_h[start..start + n].copy_from_slice(&data[..n]);
                self.bus.mark_wram_h_range(start, n);
                n
            }
            1 => {
                let start = (offset & 0x000F_FFFF) as usize;
                let n = data.len().min(self.bus.wram_l.len().saturating_sub(start));
                self.bus.wram_l[start..start + n].copy_from_slice(&data[..n]);
                self.bus.mark_wram_l_range(start, n);
                n
            }
            2 => {
                let start = (offset & 0x0007_FFFF) as usize;
                let n = data
                    .len()
                    .min(self.bus.vdp.vdp1.vram.len().saturating_sub(start));
                self.bus.vdp.vdp1.vram[start..start + n].copy_from_slice(&data[..n]);
                self.bus.dirty_vdp1_vram.mark_all_dirty();
                n
            }
            3 => {
                let start = (offset & 0x0007_FFFF) as usize;
                let n = data
                    .len()
                    .min(self.bus.vdp.vdp2.vram.len().saturating_sub(start));
                self.bus.vdp.vdp2.vram[start..start + n].copy_from_slice(&data[..n]);
                self.bus.dirty_vdp2_vram.mark_all_dirty();
                n
            }
            4 => {
                let start = (offset & 0x0000_0FFF) as usize;
                let n = data
                    .len()
                    .min(self.bus.vdp.vdp2.cram.len().saturating_sub(start));
                self.bus.vdp.vdp2.cram[start..start + n].copy_from_slice(&data[..n]);
                self.bus.vdp.vdp2.cram_epoch =
                    self.bus.vdp.vdp2.cram_epoch.wrapping_add(1).max(1);
                n
            }
            5 => {
                let start = (offset & 0x0007_FFFF) as usize;
                let n = data
                    .len()
                    .min(self.bus.scsp.sound_ram.len().saturating_sub(start));
                self.bus.scsp.sound_ram[start..start + n].copy_from_slice(&data[..n]);
                self.bus.dirty_scsp_ram.mark_all_dirty();
                n
            }
            7 => {
                let bup = &mut self.bus.backup_cart.internal_bup;
                let start = (offset as usize).min(bup.len());
                let n = data.len().min(bup.len().saturating_sub(start));
                bup[start..start + n].copy_from_slice(&data[..n]);
                self.bus.backup_cart.internal_dirty = true;
                n
            }
            8 => {
                let ram = &mut self.bus.backup_cart.ext_ram;
                let start = (offset as usize).min(ram.len());
                let n = data.len().min(ram.len().saturating_sub(start));
                ram[start..start + n].copy_from_slice(&data[..n]);
                self.bus.dirty_cart_ram.mark_all_dirty();
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let (dw, dh) = self.bus.vdp.vdp2.display_dimensions();
        let bgon = self.bus.vdp.vdp2.reg(vdp2_reg::BGON);
        let vdp1_prims = self.bus.vdp.vdp1.active_captured_frame().primitives.len();
        let active_scsp_slots = self
            .bus
            .scsp
            .slots
            .iter()
            .filter(|s| s.active)
            .count();
        let disc_tracks = self
            .bus
            .cdblock
            .tray
            .active_disc()
            .map(|d| d.toc().tracks.len())
            .unwrap_or(0);

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: format!(
                    "VDP1 Sprites/Quads ({vdp1_prims} prims, {}x)",
                    self.config.video.internal_scale
                ),
                enabled: vdp1_prims > 0,
                width: dw,
                height: dh,
            },
            VideoLayerInfo {
                id: 1,
                name: format!("VDP2 NBG0 (prio={})", self.bus.vdp.vdp2.bg_priority(0)),
                enabled: (bgon & (1 << 0)) != 0,
                width: dw,
                height: dh,
            },
            VideoLayerInfo {
                id: 2,
                name: format!("VDP2 NBG1 (prio={})", self.bus.vdp.vdp2.bg_priority(1)),
                enabled: (bgon & (1 << 1)) != 0,
                width: dw,
                height: dh,
            },
            VideoLayerInfo {
                id: 3,
                name: format!("VDP2 NBG2 (prio={})", self.bus.vdp.vdp2.bg_priority(2)),
                enabled: (bgon & (1 << 2)) != 0,
                width: dw,
                height: dh,
            },
            VideoLayerInfo {
                id: 4,
                name: format!("VDP2 NBG3 (prio={})", self.bus.vdp.vdp2.bg_priority(3)),
                enabled: (bgon & (1 << 3)) != 0,
                width: dw,
                height: dh,
            },
            VideoLayerInfo {
                id: 5,
                name: format!("VDP2 RBG0 (prio={})", self.bus.vdp.vdp2.bg_priority(4)),
                enabled: (bgon & (1 << 4)) != 0,
                width: dw,
                height: dh,
            },
            VideoLayerInfo {
                id: 6,
                name: String::from("VDP2 RBG1"),
                enabled: (bgon & (1 << 5)) != 0,
                width: dw,
                height: dh,
            },
        ];

        let oam_summary = vec![
            format!(
                "VDP1: prims={vdp1_prims} draws={} TVMR={:#06X} PTMR={:#06X}",
                self.bus.vdp.vdp1.frames_drawn,
                self.bus.vdp.vdp1.regs.tvmr,
                self.bus.vdp.vdp1.regs.ptmr
            ),
            format!(
                "SCSP: active_slots={active_scsp_slots}/32 m68k_on={} mvol={}",
                self.m68k_enabled, self.bus.scsp.mvol
            ),
            format!(
                "CD Block: disc={} tracks={} sectors_read={} used_buf={}/200",
                self.bus.cdblock.has_disc(),
                disc_tracks,
                self.bus.cdblock.sectors_read,
                self.bus.cdblock.used_sectors()
            ),
            format!(
                "SCU: dmas={} dsp_cycles={} minit={} sinit={} cart={}",
                self.bus.scu.dma_transfers,
                self.bus.scu.dsp.cycles,
                self.bus.minit_pulses,
                self.bus.sinit_pulses,
                self.bus.backup_cart.active_cart.as_str()
            ),
        ];

        let extra_registers = vec![
            RegisterEntry::new("TVMD", u32::from(self.bus.vdp.vdp2.reg(vdp2_reg::TVMD)), 16),
            RegisterEntry::new("BGON", u32::from(bgon), 16),
            RegisterEntry::new("VDP1_TVMR", u32::from(self.bus.vdp.vdp1.regs.tvmr), 16),
            RegisterEntry::new("VDP1_EDSR", u32::from(self.bus.vdp.vdp1.regs.edsr), 16),
            RegisterEntry::new("WGP1_CMDS", self.last_gpu_cmd_count, 32),
            RegisterEntry::new("WGP1_BYTES", self.last_gpu_cmd_bytes, 32),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: self.bus.vdp.vdp2.vcnt,
            dot: self.bus.vdp.vdp2.hcnt,
            palettes_rgba: Vec::new(),
            tile_atlas_width: dw,
            tile_atlas_height: dh,
            tile_atlas_rgba: Vec::new(),
            oam_summary,
            layers,
            extra_registers,
        }
    }

    fn set_breakpoint(&mut self, cpu_id: u8, addr: u32, kind: BreakpointKind) -> u32 {
        let id = self.next_bp_id;
        self.next_bp_id = self.next_bp_id.wrapping_add(1);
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
