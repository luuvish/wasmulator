// SPDX-License-Identifier: MIT
//! Full [`wasmulator_core_api::DebugInspector`] implementation for [`crate::PceMachine`]:
//! - HuC6280 CPU registers (`PC`, `A`, `X`, `Y`, `SP`, `P`, `MPR0..MPR7`, clock speed, timer, IRQ)
//! - Side-effect-free HuC6280 disassembly
//! - Inspectable memory regions (`WRAM`, `BRAM`, `ARCADE_DRAM`, `CD_RAM`, `SUPER_CD_RAM`,
//!   `ADPCM_RAM`, `VDC1_VRAM`, `VDC2_VRAM`, `VDC1_SATB`, `VDC2_SATB`, `VCE_CRAM`, `CPU_BUS`, `ROM`)
//!   aligned with `apps/web` RAM Search and `crates/runtime-common/src/cheat.rs`
//! - Video debug snapshot (VDC1/VDC2/VPC/VCE state & palettes) and breakpoints.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_huc6280::{disassemble_at, BusHuC6280};
use wasmulator_runtime_common::PAGE_SHIFT;

use crate::adpcm::ADPCM_RAM_BYTES;
use crate::bus::SGX_WRAM_BYTES;
use crate::cdrom::{ARCADE_DRAM_BYTES, CD_RAM_BYTES, SUPER_CD_RAM_BYTES};
use crate::machine::PceMachine;
use crate::profile::PCE_BRAM_SIZE_BYTES;
use crate::vce::VCE_CRAM_ENTRIES;
use crate::vdc::{cr_bits, VDC_SATB_WORDS, VDC_VRAM_WORDS};

/// Inspectable PC Engine / SuperGrafx / CD-ROM² / Arcade Card memory regions.
///
/// Region IDs align with `crates/runtime-common/src/cheat.rs` and `crates/wasm-bridge`:
/// - `0`: `WRAM` (8 KiB PCE / 32 KiB SuperGrafx + 21-bit physical aliases)
/// - `1`: `BRAM` (2 KiB `HUBM` Backup RAM)
/// - `2`: `ARCADE_DRAM` (2 MiB Arcade Card DRAM)
pub static PCE_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM",
        base_addr: 0x2000,
        size: SGX_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "BRAM",
        base_addr: 0x0000,
        size: PCE_BRAM_SIZE_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "ARCADE_DRAM",
        base_addr: 0x0000,
        size: ARCADE_DRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "CD_RAM",
        base_addr: 0x0000,
        size: CD_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "SUPER_CD_RAM",
        base_addr: 0x0000,
        size: SUPER_CD_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "ADPCM_RAM",
        base_addr: 0x0000,
        size: ADPCM_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "VDC1_VRAM",
        base_addr: 0x0000,
        size: (VDC_VRAM_WORDS * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "VDC2_VRAM",
        base_addr: 0x0000,
        size: (VDC_VRAM_WORDS * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 8,
        name: "VDC1_SATB",
        base_addr: 0x0000,
        size: (VDC_SATB_WORDS * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 9,
        name: "VDC2_SATB",
        base_addr: 0x0000,
        size: (VDC_SATB_WORDS * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 10,
        name: "VCE_CRAM",
        base_addr: 0x0000,
        size: (VCE_CRAM_ENTRIES * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 11,
        name: "CPU_BUS",
        base_addr: 0x0000,
        size: 0x1_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 12,
        name: "ROM",
        base_addr: 0x0000,
        size: 0x10_0000,
        writable: false,
    },
];

impl DebugInspector for PceMachine {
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
            RegisterEntry::new("MPR0", u32::from(self.cpu.mpr[0]), 8),
            RegisterEntry::new("MPR1", u32::from(self.cpu.mpr[1]), 8),
            RegisterEntry::new("MPR2", u32::from(self.cpu.mpr[2]), 8),
            RegisterEntry::new("MPR3", u32::from(self.cpu.mpr[3]), 8),
            RegisterEntry::new("MPR4", u32::from(self.cpu.mpr[4]), 8),
            RegisterEntry::new("MPR5", u32::from(self.cpu.mpr[5]), 8),
            RegisterEntry::new("MPR6", u32::from(self.cpu.mpr[6]), 8),
            RegisterEntry::new("MPR7", u32::from(self.cpu.mpr[7]), 8),
            RegisterEntry::new("SPD", u32::from(self.cpu.high_speed), 8),
            RegisterEntry::new("TMR_CNT", u32::from(self.cpu.timer.counter), 8),
            RegisterEntry::new("TMR_RLD", u32::from(self.cpu.timer.reload), 8),
            RegisterEntry::new("IRQ_DIS", u32::from(self.cpu.irq_disable()), 8),
            RegisterEntry::new(
                "IRQ_REQ",
                u32::from(self.cpu.irq_pending_status(&self.bus)),
                8,
            ),
            RegisterEntry::new("CYC", (self.cpu.cycles & 0xFFFF_FFFF) as u32, 32),
        ]
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        let u8v = (value & 0xFF) as u8;
        if name.eq_ignore_ascii_case("PC") {
            self.cpu.pc = (value & 0xFFFF) as u16;
            true
        } else if name.eq_ignore_ascii_case("A") {
            self.cpu.a = u8v;
            true
        } else if name.eq_ignore_ascii_case("X") {
            self.cpu.x = u8v;
            true
        } else if name.eq_ignore_ascii_case("Y") {
            self.cpu.y = u8v;
            true
        } else if name.eq_ignore_ascii_case("SP") {
            self.cpu.sp = u8v;
            true
        } else if name.eq_ignore_ascii_case("P") {
            self.cpu.set_p(u8v);
            true
        } else if let Some(rest) = name
            .strip_prefix("MPR")
            .or_else(|| name.strip_prefix("mpr"))
        {
            if let Ok(slot) = rest.parse::<u8>() {
                if slot < 8 {
                    self.cpu.set_mpr(&mut self.bus, slot, u8v);
                    return true;
                }
            }
            false
        } else if name.eq_ignore_ascii_case("IRQ_DIS") {
            self.cpu.set_irq_disable(u8v);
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
        let mut pc = (addr & 0xFFFF) as u16;
        for _ in 0..count {
            let dis = disassemble_at(&self.cpu, &self.bus, pc);
            let mut bytes = [0u8; 8];
            bytes[..7].copy_from_slice(&dis.bytes);
            out.push(DisasmLine {
                addr: u32::from(pc),
                bytes,
                byte_len: dis.len,
                text: dis.format_text(),
            });
            pc = pc.wrapping_add(u16::from(dis.len.max(1)));
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        PCE_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            // Region 0: WRAM (also handles logical `$2000..=$3FFF` and 21-bit physical RAM addresses
            // used by `CheatEngine::apply_ram_cheats` and `apps/web` RAM Search).
            0 => {
                if (0x2000..0x4000).contains(&offset) {
                    let base = (offset - 0x2000) as usize;
                    copy_slice(&self.bus.wram[..0x2000], base, out)
                } else if (0x1F_0000..0x1F_8000).contains(&offset) {
                    let base = (offset - 0x1F_0000) as usize;
                    let limit = self.bus.mode.wram_bytes();
                    copy_slice(&self.bus.wram[..limit], base % limit, out)
                } else if (0x1E_E000..0x1F_0000).contains(&offset) {
                    let base = ((offset - 0x1E_E000) as usize) & (PCE_BRAM_SIZE_BYTES - 1);
                    copy_slice(&self.bus.cdrom.bram, base, out)
                } else if (0x0D_0000..0x10_0000).contains(&offset) {
                    copy_slice(
                        &self.bus.cdrom.super_cd_ram,
                        (offset - 0x0D_0000) as usize,
                        out,
                    )
                } else if (0x10_0000..0x11_0000).contains(&offset) {
                    copy_slice(&self.bus.cdrom.cd_ram, (offset - 0x10_0000) as usize, out)
                } else {
                    let limit = self.bus.mode.wram_bytes();
                    copy_slice(&self.bus.wram[..limit], off, out)
                }
            }
            1 => copy_slice(&self.bus.cdrom.bram, off, out),
            2 => copy_slice(&self.bus.cdrom.arcade_dram, off, out),
            3 => copy_slice(&self.bus.cdrom.cd_ram, off, out),
            4 => copy_slice(&self.bus.cdrom.super_cd_ram, off, out),
            5 => copy_slice(&self.bus.cdrom.adpcm.ram, off, out),
            6 => self.bus.vdc1.read_vram_bytes(off, out),
            7 => self.bus.vdc2.read_vram_bytes(off, out),
            8 => self.bus.vdc1.read_satb_bytes(off, out),
            9 => self.bus.vdc2.read_satb_bytes(off, out),
            10 => self.bus.vce.cram_as_le_bytes(off, out),
            11 => {
                let mut written = 0usize;
                for (i, slot) in out.iter_mut().enumerate() {
                    let logical = offset.wrapping_add(i as u32);
                    if logical >= 0x1_0000 {
                        break;
                    }
                    *slot = self.cpu.peek_logical(&self.bus, logical as u16);
                    written += 1;
                }
                written
            }
            12 => {
                if let Some(hc) = self.bus.hucard.as_ref() {
                    copy_slice(&hc.rom, off, out)
                } else if let Some(sys) = self.bus.syscard_rom.as_ref() {
                    copy_slice(sys, off, out)
                } else {
                    copy_slice(&self.bus.hle_bios_rom, off, out)
                }
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                if (0x2000..0x4000).contains(&offset) {
                    let base = (offset - 0x2000) as usize;
                    let n = write_slice(&mut self.bus.wram[..0x2000], base, data);
                    if !self.bus.mode.has_arcade_card() {
                        for i in 0..n {
                            self.bus.dirty_pages.mark_dirty((base + i) >> PAGE_SHIFT);
                        }
                    }
                    n
                } else if (0x1F_0000..0x1F_8000).contains(&offset) {
                    let base = (offset - 0x1F_0000) as usize;
                    let limit = self.bus.mode.wram_bytes();
                    let n = write_slice(&mut self.bus.wram[..limit], base % limit, data);
                    if !self.bus.mode.has_arcade_card() {
                        for i in 0..n {
                            self.bus
                                .dirty_pages
                                .mark_dirty(((base % limit) + i) >> PAGE_SHIFT);
                        }
                    }
                    n
                } else if (0x1E_E000..0x1F_0000).contains(&offset) {
                    let base = ((offset - 0x1E_E000) as usize) & (PCE_BRAM_SIZE_BYTES - 1);
                    let n = write_slice(&mut self.bus.cdrom.bram, base, data);
                    if n > 0 {
                        self.bus.cdrom.bram_dirty = true;
                    }
                    n
                } else if (0x0D_0000..0x10_0000).contains(&offset) {
                    write_slice(
                        &mut self.bus.cdrom.super_cd_ram,
                        (offset - 0x0D_0000) as usize,
                        data,
                    )
                } else if (0x10_0000..0x11_0000).contains(&offset) {
                    write_slice(
                        &mut self.bus.cdrom.cd_ram,
                        (offset - 0x10_0000) as usize,
                        data,
                    )
                } else {
                    let limit = self.bus.mode.wram_bytes();
                    let n = write_slice(&mut self.bus.wram[..limit], off, data);
                    if !self.bus.mode.has_arcade_card() {
                        for i in 0..n {
                            self.bus.dirty_pages.mark_dirty((off + i) >> PAGE_SHIFT);
                        }
                    }
                    n
                }
            }
            1 => {
                let n = write_slice(&mut self.bus.cdrom.bram, off, data);
                if n > 0 {
                    self.bus.cdrom.bram_dirty = true;
                }
                n
            }
            2 => {
                let n = write_slice(&mut self.bus.cdrom.arcade_dram, off, data);
                if self.bus.mode.has_arcade_card() {
                    for i in 0..n {
                        self.bus.dirty_pages.mark_dirty((off + i) >> PAGE_SHIFT);
                    }
                }
                n
            }
            3 => write_slice(&mut self.bus.cdrom.cd_ram, off, data),
            4 => write_slice(&mut self.bus.cdrom.super_cd_ram, off, data),
            5 => write_slice(&mut self.bus.cdrom.adpcm.ram, off, data),
            6 => self.bus.vdc1.write_vram_bytes(off, data),
            7 => self.bus.vdc2.write_vram_bytes(off, data),
            8 => self.bus.vdc1.write_satb_bytes(off, data),
            9 => self.bus.vdc2.write_satb_bytes(off, data),
            10 => self.bus.vce.write_cram_le_bytes(off, data),
            11 => {
                let mut written = 0usize;
                for (i, &b) in data.iter().enumerate() {
                    let logical = offset.wrapping_add(i as u32);
                    if logical >= 0x1_0000 {
                        break;
                    }
                    let phys = self.cpu.translate(logical as u16);
                    self.bus.write(phys, b);
                    written += 1;
                }
                written
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let cr1 = self.bus.vdc1.regs[0x05];
        let mut layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from("VDC1 BG"),
                enabled: (cr1 & cr_bits::BG_ENABLE) != 0,
                width: self.active_width,
                height: self.active_height,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("VDC1 SPR"),
                enabled: (cr1 & cr_bits::SPR_ENABLE) != 0,
                width: self.active_width,
                height: self.active_height,
            },
        ];

        if self.bus.mode.is_supergrafx() {
            let cr2 = self.bus.vdc2.regs[0x05];
            layers.push(VideoLayerInfo {
                id: 2,
                name: String::from("VDC2 BG (SGX)"),
                enabled: (cr2 & cr_bits::BG_ENABLE) != 0,
                width: self.active_width,
                height: self.active_height,
            });
            layers.push(VideoLayerInfo {
                id: 3,
                name: String::from("VDC2 SPR (SGX)"),
                enabled: (cr2 & cr_bits::SPR_ENABLE) != 0,
                width: self.active_width,
                height: self.active_height,
            });
        }

        let mut palettes_rgba = Vec::with_capacity(512);
        for idx in 0..512u16 {
            let [r, g, b, a] = self.bus.vce.lookup_rgba(idx);
            palettes_rgba.push(u32::from_le_bytes([r, g, b, a]));
        }

        let extra_registers = vec![
            RegisterEntry::new("VCE_CR", u32::from(self.bus.vce.cr), 8),
            RegisterEntry::new("VDC1_CR", u32::from(cr1), 16),
            RegisterEntry::new("VDC1_RCR", u32::from(self.bus.vdc1.regs[0x06] & 0x03FF), 16),
            RegisterEntry::new("VDC1_BXR", u32::from(self.bus.vdc1.regs[0x07] & 0x03FF), 16),
            RegisterEntry::new("VDC1_BYR", u32::from(self.bus.vdc1.regs[0x08] & 0x01FF), 16),
            RegisterEntry::new("VPC_PR0", u32::from(self.bus.vpc.priority[0]), 8),
            RegisterEntry::new("VPC_PR1", u32::from(self.bus.vpc.priority[1]), 8),
            RegisterEntry::new("VPC_W1", u32::from(self.bus.vpc.window1), 16),
            RegisterEntry::new("VPC_W2", u32::from(self.bus.vpc.window2), 16),
        ];

        let mut oam_summary = Vec::new();
        for idx in 0..64usize {
            let base = idx * 4;
            let y = i32::from(self.bus.vdc1.satb[base] & 0x03FF) - 64;
            let x = i32::from(self.bus.vdc1.satb[base + 1] & 0x03FF) - 32;
            let pat = self.bus.vdc1.satb[base + 2];
            let attr = self.bus.vdc1.satb[base + 3];
            if y > -64 && y < 256 && (pat != 0 || attr != 0) {
                oam_summary.push(format!(
                    "S{idx:02}: ({x},{y}) pat=${pat:03X} attr=${attr:04X}"
                ));
            }
        }

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: self.bus.vdc1.active_line,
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

#[inline]
fn copy_slice(src: &[u8], offset: usize, out: &mut [u8]) -> usize {
    if offset >= src.len() {
        return 0;
    }
    let n = out.len().min(src.len() - offset);
    out[..n].copy_from_slice(&src[offset..offset + n]);
    n
}

#[inline]
fn write_slice(dst: &mut [u8], offset: usize, data: &[u8]) -> usize {
    if offset >= dst.len() {
        return 0;
    }
    let n = data.len().min(dst.len() - offset);
    dst[offset..offset + n].copy_from_slice(&data[..n]);
    n
}
