// SPDX-License-Identifier: MIT
//! Complete dual-CPU [`DebugInspector`] implementation for [`DcMachine`]:
//! - `cpu_id == 0`: **Hitachi SH-4** (`R0..R15`, `R0_BANK..R7_BANK`, `PC`, `PR`, `SR`, `GBR`,
//!   `VBR`, `SSR`, `SPC`, `SGR`, `DBR`, `MACH`, `MACL`, `FPSCR`, `FPUL`, `FR0..FR15`,
//!   `XF0..XF15`, `MMUCR`, `PTEH`, `PTEL`, `TTB`, `TEA`, `EXPEVT`, `INTEVT`, `QACR0/1`, Holly
//!   `SB_ISTNRM`/`SB_ISTEXT`/`SB_IML6NRM`/`SB_IML4NRM`/`SB_IML2NRM`, `CYC`) + full SH-4
//!   disassembly via `wasmulator-cpu-sh4::disassemble_word`.
//! - `cpu_id == 1`: **Yamaha AICA ARM7DI** (`R0..R15`/`PC`, `CPSR`, `SPSR`, `ARM_RESET`,
//!   `AICA_MVOL`, `SCIPD`, `MCIPD`, `ACTIVE_CH`) + ARM/Thumb disassembly over `2 MiB` Wave RAM.
//! - 6 inspectable memory regions: `MAIN_RAM` (`16 MiB`), `PVR2_VRAM` (`8 MiB`), `AICA_RAM`
//!   (`2 MiB`), `BIOS_ROM` (`2 MiB`), `FLASH_ROM` (`128 KiB`), `VMU_A1` (`128 KiB`).
//! - PVR2 / TA / VMU LCD / GD-ROM telemetry via [`DebugInspector::inspect_video_state`].

use std::borrow::Cow;

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_sh4::{disassemble_word, BusSh4};
use wasmulator_dc_pvr2::PVR2_VRAM_BYTES;
use wasmulator_sound_aica::AICA_RAM_BYTES;

use crate::machine::DcMachine;
use crate::profile::{
    DC_BIOS_BYTES, DC_FLASH_BYTES, DC_MAIN_RAM_BYTES, DC_VMU_BYTES, DC_VMU_LCD_HEIGHT,
    DC_VMU_LCD_WIDTH,
};

/// Static inspectable Sega Dreamcast memory regions aligned with `CheatEngine`, TUI, Web RAM
/// Search, and SH-4/ARM7 GDB-stub.
pub static DC_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "MAIN_RAM",
        base_addr: 0x8C00_0000,
        size: DC_MAIN_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "PVR2_VRAM",
        base_addr: 0x0400_0000,
        size: PVR2_VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "AICA_RAM",
        base_addr: 0x0080_0000,
        size: AICA_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "BIOS_ROM",
        base_addr: 0x0000_0000,
        size: DC_BIOS_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 4,
        name: "FLASH_ROM",
        base_addr: 0x0020_0000,
        size: DC_FLASH_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "VMU_A1",
        base_addr: 0x0000_0000,
        size: DC_VMU_BYTES as u32,
        writable: true,
    },
];

fn parse_sh4_reg_idx(name: &str, prefix: &str, limit: usize) -> Option<usize> {
    let trimmed = name.trim();
    if trimmed.len() <= prefix.len() {
        return None;
    }
    if !trimmed[..prefix.len()].eq_ignore_ascii_case(prefix) {
        return None;
    }
    let idx: usize = trimmed[prefix.len()..].parse().ok()?;
    (idx < limit).then_some(idx)
}

impl DebugInspector for DcMachine {
    fn cpu_count(&self) -> u8 {
        2
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            0 => {
                let mut out = Vec::with_capacity(80);
                for i in 0..16usize {
                    out.push(RegisterEntry {
                        name: Cow::Owned(format!("R{i}")),
                        value: self.cpu.gpr(i),
                        bits: 32,
                    });
                }
                for i in 0..8usize {
                    out.push(RegisterEntry {
                        name: Cow::Owned(format!("R{i}_BANK")),
                        value: self.cpu.gpr_bank(i),
                        bits: 32,
                    });
                }
                out.push(RegisterEntry::new("PC", self.cpu.pc(), 32));
                out.push(RegisterEntry::new("PR", self.cpu.pr(), 32));
                out.push(RegisterEntry::new("SR", self.cpu.sr(), 32));
                out.push(RegisterEntry::new("GBR", self.cpu.gbr(), 32));
                out.push(RegisterEntry::new("VBR", self.cpu.vbr(), 32));
                out.push(RegisterEntry::new("SSR", self.cpu.ssr(), 32));
                out.push(RegisterEntry::new("SPC", self.cpu.spc(), 32));
                out.push(RegisterEntry::new("SGR", self.cpu.sgr(), 32));
                out.push(RegisterEntry::new("DBR", self.cpu.dbr(), 32));
                out.push(RegisterEntry::new("MACH", self.cpu.mach(), 32));
                out.push(RegisterEntry::new("MACL", self.cpu.macl(), 32));

                let fpu = self.cpu.fpu();
                out.push(RegisterEntry::new("FPSCR", fpu.fpscr, 32));
                out.push(RegisterEntry::new("FPUL", fpu.fpul, 32));
                for i in 0..16usize {
                    out.push(RegisterEntry {
                        name: Cow::Owned(format!("FR{i}")),
                        value: fpu.fr[i],
                        bits: 32,
                    });
                }
                for i in 0..16usize {
                    out.push(RegisterEntry {
                        name: Cow::Owned(format!("XF{i}")),
                        value: fpu.xf[i],
                        bits: 32,
                    });
                }

                let mmu = self.cpu.mmu();
                out.push(RegisterEntry::new("MMUCR", mmu.mmucr, 32));
                out.push(RegisterEntry::new("PTEH", mmu.pteh, 32));
                out.push(RegisterEntry::new("PTEL", mmu.ptel, 32));
                out.push(RegisterEntry::new("TTB", mmu.ttb, 32));
                out.push(RegisterEntry::new("TEA", mmu.tea, 32));
                out.push(RegisterEntry::new("EXPEVT", mmu.expevt, 32));
                out.push(RegisterEntry::new("INTEVT", mmu.intevt, 32));
                out.push(RegisterEntry::new("QACR0", mmu.qacr[0], 32));
                out.push(RegisterEntry::new("QACR1", mmu.qacr[1], 32));

                out.push(RegisterEntry::new("SB_ISTNRM", self.bus.holly.istnrm, 32));
                out.push(RegisterEntry::new("SB_ISTEXT", self.bus.holly.istext, 32));
                out.push(RegisterEntry::new("SB_IML6NRM", self.bus.holly.iml6nrm, 32));
                out.push(RegisterEntry::new("SB_IML4NRM", self.bus.holly.iml4nrm, 32));
                out.push(RegisterEntry::new("SB_IML2NRM", self.bus.holly.iml2nrm, 32));
                out.push(RegisterEntry::new(
                    "CYC",
                    (self.cpu.cycles() & 0xFFFF_FFFF) as u32,
                    32,
                ));
                out
            }
            1 => {
                let mut out = Vec::with_capacity(28);
                let arm = self.bus.aica.arm();
                for i in 0..16usize {
                    let name: Cow<'static, str> = match i {
                        13 => Cow::Borrowed("SP"),
                        14 => Cow::Borrowed("LR"),
                        15 => Cow::Borrowed("PC"),
                        _ => Cow::Owned(format!("R{i}")),
                    };
                    out.push(RegisterEntry {
                        name,
                        value: arm.reg(i),
                        bits: 32,
                    });
                }
                out.push(RegisterEntry::new("CPSR", arm.cpsr(), 32));
                out.push(RegisterEntry::new("SPSR", arm.spsr().unwrap_or(0), 32));
                out.push(RegisterEntry::new(
                    "ARM_RESET",
                    u32::from(self.bus.aica.arm_in_reset()),
                    1,
                ));
                out.push(RegisterEntry::new(
                    "AICA_MVOL",
                    u32::from(self.bus.aica.core.mvol),
                    4,
                ));
                out.push(RegisterEntry::new(
                    "SCIPD",
                    u32::from(self.bus.aica.core.intc.scipd),
                    16,
                ));
                out.push(RegisterEntry::new(
                    "MCIPD",
                    u32::from(self.bus.aica.core.intc.mcipd),
                    16,
                ));
                let active_ch = self
                    .bus
                    .aica
                    .core
                    .channels
                    .iter()
                    .filter(|c| c.active)
                    .count() as u32;
                out.push(RegisterEntry::new("ACTIVE_CH", active_ch, 8));
                out
            }
            _ => Vec::new(),
        }
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        match cpu_id {
            0 => {
                if name.eq_ignore_ascii_case("PC") {
                    self.cpu.set_pc(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("PR") {
                    self.cpu.set_pr(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("SR") {
                    self.cpu.set_sr(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("GBR") {
                    self.cpu.set_gbr(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("VBR") {
                    self.cpu.set_vbr(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("MACH") {
                    self.cpu.state_mut().mach = value;
                    return true;
                }
                if name.eq_ignore_ascii_case("MACL") {
                    self.cpu.state_mut().macl = value;
                    return true;
                }
                if name.eq_ignore_ascii_case("FPSCR") {
                    self.cpu.fpu_mut().set_fpscr(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("FPUL") {
                    self.cpu.fpu_mut().fpul = value;
                    return true;
                }
                if name.eq_ignore_ascii_case("SP") {
                    self.cpu.set_gpr(15, value);
                    return true;
                }
                if let Some(idx) = parse_sh4_reg_idx(name, "R", 16) {
                    self.cpu.set_gpr(idx, value);
                    return true;
                }
                if let Some(idx) = parse_sh4_reg_idx(name, "FR", 16) {
                    self.cpu.fpu_mut().fr[idx] = value;
                    return true;
                }
                false
            }
            1 => {
                let arm = self.bus.aica.arm_mut();
                if name.eq_ignore_ascii_case("PC") {
                    arm.set_pc(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("SP") {
                    arm.set_sp(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("LR") {
                    arm.set_lr(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("CPSR") {
                    arm.set_cpsr(value);
                    return true;
                }
                if let Some(idx) = parse_sh4_reg_idx(name, "R", 16) {
                    arm.set_reg(idx, value);
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        let mut out = Vec::with_capacity(count);
        match cpu_id {
            0 => {
                let mut cur = addr & !1;
                for _ in 0..count {
                    let paddr = self
                        .cpu
                        .mmu()
                        .translate_fetch_peek(cur, self.cpu.state().is_privileged())
                        .unwrap_or(cur & 0x1FFF_FFFF);
                    let raw = self.bus.peek16(paddr);
                    let d = disassemble_word(cur, raw, self.cpu.fpu().fpscr);
                    let mut bytes = [0u8; 8];
                    let le = raw.to_le_bytes();
                    bytes[0] = le[0];
                    bytes[1] = le[1];
                    out.push(DisasmLine {
                        addr: cur,
                        bytes,
                        byte_len: 2,
                        text: d.as_str().to_string(),
                    });
                    cur = cur.wrapping_add(2);
                }
            }
            1 => {
                let thumb = self.bus.aica.arm().thumb();
                let step = if thumb { 2u32 } else { 4u32 };
                let mut cur = if thumb { addr & !1 } else { addr & !3 };
                for _ in 0..count {
                    let insn = wasmulator_sound_aica::BusArm::peek32(&self.bus.aica.core, cur);
                    let dis = wasmulator_cpu_arm::disasm::disassemble_at(
                        &self.bus.aica.core,
                        cur,
                        thumb,
                        false,
                    );
                    let mut bytes = [0u8; 8];
                    let raw_bytes = insn.to_le_bytes();
                    let n = step as usize;
                    bytes[..n].copy_from_slice(&raw_bytes[..n]);
                    out.push(DisasmLine {
                        addr: cur,
                        bytes,
                        byte_len: step as u8,
                        text: dis.format_text(),
                    });
                    cur = cur.wrapping_add(step);
                }
            }
            _ => {}
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        DC_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        if out.is_empty() {
            return 0;
        }
        match region_id {
            0 => {
                // Accept both 0x0000_0000+ raw offsets and 0x0C/0x8C/0xAC SH-4 addresses.
                let start = (offset & 0x00FF_FFFF) as usize;
                let n = out.len().min(self.bus.main_ram.len().saturating_sub(start));
                out[..n].copy_from_slice(&self.bus.main_ram[start..start + n]);
                n
            }
            1 => {
                let start = (offset & 0x007F_FFFF) as usize;
                let n = out
                    .len()
                    .min(self.bus.pvr2.vram.data.len().saturating_sub(start));
                out[..n].copy_from_slice(&self.bus.pvr2.vram.data[start..start + n]);
                n
            }
            2 => {
                let start = (offset & 0x001F_FFFF) as usize;
                let n = out
                    .len()
                    .min(self.bus.aica.core.wave_ram.len().saturating_sub(start));
                out[..n].copy_from_slice(&self.bus.aica.core.wave_ram[start..start + n]);
                n
            }
            3 => {
                let start = (offset as usize).min(self.bus.bios_rom.len());
                let n = out.len().min(self.bus.bios_rom.len().saturating_sub(start));
                out[..n].copy_from_slice(&self.bus.bios_rom[start..start + n]);
                n
            }
            4 => {
                let start = (offset as usize).min(self.bus.flash_rom.len());
                let n = out.len().min(self.bus.flash_rom.len().saturating_sub(start));
                out[..n].copy_from_slice(&self.bus.flash_rom[start..start + n]);
                n
            }
            5 => {
                let flash = &self.bus.maple.vmus[0].flash;
                let start = (offset as usize).min(flash.len());
                let n = out.len().min(flash.len().saturating_sub(start));
                out[..n].copy_from_slice(&flash[start..start + n]);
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
                let start = (offset & 0x00FF_FFFF) as usize;
                let n = data.len().min(self.bus.main_ram.len().saturating_sub(start));
                self.bus.main_ram[start..start + n].copy_from_slice(&data[..n]);
                self.bus.mark_main_ram_range(start, n);
                n
            }
            1 => {
                let start = (offset & 0x007F_FFFF) as usize;
                let n = data
                    .len()
                    .min(self.bus.pvr2.vram.data.len().saturating_sub(start));
                self.bus.pvr2.vram.write64_slice(start as u32, &data[..n]);
                n
            }
            2 => {
                let start = (offset & 0x001F_FFFF) as usize;
                let n = data
                    .len()
                    .min(self.bus.aica.core.wave_ram.len().saturating_sub(start));
                self.bus.aica.sh4_write_ram_slice(start as u32, &data[..n]);
                self.bus.mark_aica_ram_range(start, n);
                n
            }
            4 => {
                let start = (offset as usize).min(self.bus.flash_rom.len());
                let n = data
                    .len()
                    .min(self.bus.flash_rom.len().saturating_sub(start));
                self.bus.flash_rom[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            5 => {
                let vmu = &mut self.bus.maple.vmus[0];
                let start = (offset as usize).min(vmu.flash.len());
                let n = data.len().min(vmu.flash.len().saturating_sub(start));
                vmu.flash[start..start + n].copy_from_slice(&data[..n]);
                vmu.dirty = true;
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let (dw, dh) = self.bus.pvr2.regs.display_dimensions();
        let ta = &self.bus.pvr2.ta;
        let vmu_lcd_lit = (0..DC_VMU_LCD_HEIGHT)
            .flat_map(|y| (0..DC_VMU_LCD_WIDTH).map(move |x| (x, y)))
            .filter(|&(x, y)| self.bus.maple.vmus[0].lcd_pixel(x, y))
            .count();
        let disc_tracks = self
            .bus
            .gdrom
            .tray
            .active_disc()
            .map(|d| d.toc().tracks.len())
            .unwrap_or(0);
        let active_aica_ch = self
            .bus
            .aica
            .core
            .channels
            .iter()
            .filter(|c| c.active)
            .count();

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: format!(
                    "PVR2 Opaque ({} tris, {}x)",
                    ta.opaque.len(),
                    self.config.video.internal_scale
                ),
                enabled: !ta.opaque.is_empty(),
                width: dw,
                height: dh,
            },
            VideoLayerInfo {
                id: 1,
                name: format!(
                    "PVR2 Translucent OIT ({} tris)",
                    ta.translucent.len()
                ),
                enabled: self.config.video.oit_enabled && !ta.translucent.is_empty(),
                width: dw,
                height: dh,
            },
            VideoLayerInfo {
                id: 2,
                name: format!(
                    "PVR2 Modifier Volumes (op={} tr={} pt={})",
                    ta.opaque_mv.len(),
                    ta.translucent_mv.len(),
                    ta.punch_through.len()
                ),
                enabled: self.config.video.modifier_volumes
                    && (!ta.opaque_mv.is_empty() || !ta.translucent_mv.is_empty()),
                width: dw,
                height: dh,
            },
            VideoLayerInfo {
                id: 3,
                name: format!(
                    "VMU LCD (display_id=1, lit={}, writes={})",
                    vmu_lcd_lit,
                    self.bus.maple.vmus[0].lcd_write_count
                ),
                enabled: self.config.video.show_vmu_lcd && self.config.maple_ports[0].has_vmu(),
                width: DC_VMU_LCD_WIDTH,
                height: DC_VMU_LCD_HEIGHT,
            },
        ];

        let oam_summary = vec![
            format!(
                "TA: opaque={} omv={} trans={} tmv={} pt={}",
                ta.opaque.len(),
                ta.opaque_mv.len(),
                ta.translucent.len(),
                ta.translucent_mv.len(),
                ta.punch_through.len()
            ),
            format!(
                "GD-ROM: disc={} tracks={} sectors_read={}",
                self.bus.gdrom.has_disc(),
                disc_tracks,
                self.bus.gdrom.sectors_read
            ),
            format!(
                "AICA: active_ch={} arm_reset={} WGP1_cmds={}",
                active_aica_ch,
                self.bus.aica.arm_in_reset(),
                self.last_gpu_cmd_count
            ),
        ];

        let extra_registers = vec![
            RegisterEntry::new("FB_R_CTRL", self.bus.pvr2.regs.fb_r_ctrl, 32),
            RegisterEntry::new("FB_R_SIZE", self.bus.pvr2.regs.fb_r_size, 32),
            RegisterEntry::new("FB_W_CTRL", self.bus.pvr2.regs.fb_w_ctrl, 32),
            RegisterEntry::new("PT_ALPHA_REF", self.bus.pvr2.regs.pt_alpha_ref, 32),
            RegisterEntry::new("WGP1_CMDS", self.last_gpu_cmd_count, 32),
            RegisterEntry::new("WGP1_BYTES", self.last_gpu_cmd_bytes, 32),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: self.bus.pvr2.regs.spg_scanline,
            dot: 0,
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
