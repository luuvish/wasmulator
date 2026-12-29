// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`PsxMachine`]:
//! - `cpu_id == 0`: MIPS I R3000A GPRs (`$zero..$ra`), `PC`/`HI`/`LO`, COP0 (`SR`/`CAUSE`/`EPC`/
//!   `BadVAddr`/`PRId`), `I_STAT`/`I_MASK`, `GPUSTAT`, COP2 GTE registers (`SXY0..2`/`SZ0..3`/
//!   `OTZ`/`FLAG`/`MAC0..3`), and full MIPS I / COP2 disassembly.
//! - 6 inspectable memory regions: `MAIN_RAM` (`2 MiB`, accepting both `0x0000_0000+` physical
//!   GameShark offsets and `0x8000_0000+`/`0xA000_0000+` KSEG0/KSEG1 virtual addresses),
//!   `SCRATCHPAD` (`1 KiB`), `VRAM` (`1 MiB`), `SPU_RAM` (`512 KiB`), `BIOS` (`512 KiB`), and
//!   `PSX_BUS`.
//! - Execution & memory breakpoints and [`VideoDebugSnapshot`] with GPU/PGXP/Virtual RTT/CD-ROM/SPU
//!   telemetry.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_mips_r3000a::{disassemble_at, BusR3000a, GPR_NAMES};
use wasmulator_runtime_common::PAGE_SHIFT;
use wasmulator_sound_psx_spu::SPU_RAM_BYTES;

use crate::gpu::VRAM_BYTES;
use crate::machine::PsxMachine;
use crate::profile::{PSX_BIOS_BYTES, PSX_MAIN_RAM_BYTES, PSX_SCRATCHPAD_BYTES};

/// Static inspectable PSX memory regions aligned with `CheatEngine`, TUI, Web RAM Search, and GDB.
pub static PSX_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "MAIN_RAM",
        base_addr: 0x8000_0000,
        size: PSX_MAIN_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "SCRATCHPAD",
        base_addr: 0x1F80_0000,
        size: PSX_SCRATCHPAD_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "VRAM",
        base_addr: 0x0000_0000,
        size: VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "SPU_RAM",
        base_addr: 0x0000_0000,
        size: SPU_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "BIOS",
        base_addr: 0xBFC0_0000,
        size: PSX_BIOS_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 5,
        name: "PSX_BUS",
        base_addr: 0x0000_0000,
        size: 0x2000_0000,
        writable: true,
    },
];

fn parse_gpr_name(name: &str) -> Option<usize> {
    let trimmed = name.trim();
    for (i, &canon) in GPR_NAMES.iter().enumerate() {
        if trimmed.eq_ignore_ascii_case(canon)
            || trimmed.eq_ignore_ascii_case(canon.trim_start_matches('$'))
        {
            return Some(i);
        }
    }
    let digits = trimmed
        .strip_prefix('$')
        .or_else(|| trimmed.strip_prefix('r'))
        .or_else(|| trimmed.strip_prefix('R'))?;
    let idx: usize = digits.parse().ok()?;
    (idx < 32).then_some(idx)
}

impl DebugInspector for PsxMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(60);

        for (i, &name) in GPR_NAMES.iter().enumerate() {
            out.push(RegisterEntry::new(name, self.cpu.gpr(i), 32));
        }
        out.push(RegisterEntry::new("PC", self.cpu.pc(), 32));
        out.push(RegisterEntry::new("HI", self.cpu.hi(), 32));
        out.push(RegisterEntry::new("LO", self.cpu.lo(), 32));

        let c0 = self.cpu.cop0();
        out.push(RegisterEntry::new("COP0_SR", c0.sr, 32));
        out.push(RegisterEntry::new("COP0_CAUSE", c0.cause, 32));
        out.push(RegisterEntry::new("COP0_EPC", c0.epc, 32));
        out.push(RegisterEntry::new("COP0_BADVADDR", c0.bad_vaddr, 32));
        out.push(RegisterEntry::new("COP0_PRID", c0.prid, 32));

        out.push(RegisterEntry::new("I_STAT", self.bus.i_stat, 16));
        out.push(RegisterEntry::new("I_MASK", self.bus.i_mask, 16));
        out.push(RegisterEntry::new(
            "GPUSTAT",
            self.bus.gpu.read_gpustat(),
            32,
        ));

        let gte = self.cpu.gte();
        out.push(RegisterEntry::new("GTE_SXY0", gte.read_data(12), 32));
        out.push(RegisterEntry::new("GTE_SXY1", gte.read_data(13), 32));
        out.push(RegisterEntry::new("GTE_SXY2", gte.read_data(14), 32));
        out.push(RegisterEntry::new("GTE_SZ3", u32::from(gte.sz[3]), 16));
        out.push(RegisterEntry::new("GTE_OTZ", u32::from(gte.otz), 16));
        out.push(RegisterEntry::new("GTE_MAC0", gte.mac[0] as u32, 32));
        out.push(RegisterEntry::new("GTE_FLAG", gte.flag, 32));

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
        if name.eq_ignore_ascii_case("PC") {
            self.cpu.set_pc(value);
            return true;
        }
        if name.eq_ignore_ascii_case("HI") {
            self.cpu.set_hi(value);
            return true;
        }
        if name.eq_ignore_ascii_case("LO") {
            self.cpu.set_lo(value);
            return true;
        }
        if name.eq_ignore_ascii_case("COP0_SR") || name.eq_ignore_ascii_case("SR") {
            self.cpu.cop0_mut().sr = value;
            return true;
        }
        if name.eq_ignore_ascii_case("I_STAT") {
            self.bus.i_stat = value & 0x07FF;
            return true;
        }
        if name.eq_ignore_ascii_case("I_MASK") {
            self.bus.i_mask = value & 0x07FF;
            return true;
        }
        if let Some(idx) = parse_gpr_name(name) {
            self.cpu.set_gpr(idx, value);
            return true;
        }
        false
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        let mut pc = addr & !3;
        for _ in 0..count {
            let ins = disassemble_at(&self.bus, pc);
            let mut bytes = [0u8; 8];
            bytes[0..4].copy_from_slice(&ins.raw.to_le_bytes());
            out.push(DisasmLine {
                addr: ins.addr,
                bytes,
                byte_len: 4,
                text: ins.format_text(),
            });
            pc = pc.wrapping_add(4);
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        PSX_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        match region_id {
            // MAIN_RAM (2 MiB): accept both 0-based physical GameShark offsets & KSEG0/KSEG1 addrs
            0 => {
                let start = (offset & 0x001F_FFFF) as usize;
                let avail = PSX_MAIN_RAM_BYTES.saturating_sub(start);
                let n = out.len().min(avail);
                out[..n].copy_from_slice(&self.bus.ram[start..start + n]);
                n
            }
            // SCRATCHPAD (1 KiB)
            1 => {
                let start = (offset & 0x3FF) as usize;
                let avail = PSX_SCRATCHPAD_BYTES.saturating_sub(start);
                let n = out.len().min(avail);
                out[..n].copy_from_slice(&self.bus.scratchpad[start..start + n]);
                n
            }
            // VRAM (1 MiB, little-endian u16 array)
            2 => {
                let start = offset as usize;
                if start >= VRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(VRAM_BYTES - start);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    let b_idx = start + i;
                    let half = self.bus.gpu.vram[b_idx >> 1];
                    *dst = if (b_idx & 1) == 0 {
                        (half & 0xFF) as u8
                    } else {
                        (half >> 8) as u8
                    };
                }
                n
            }
            // SPU_RAM (512 KiB)
            3 => {
                let start = offset as usize;
                let ram = self.bus.spu.ram();
                let avail = ram.len().saturating_sub(start);
                let n = out.len().min(avail);
                out[..n].copy_from_slice(&ram[start..start + n]);
                n
            }
            // BIOS (512 KiB BYO or virtual HLE stub)
            4 => {
                let start = (offset & 0x0007_FFFF) as usize;
                let avail = PSX_BIOS_BYTES.saturating_sub(start);
                let n = out.len().min(avail);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    let idx = start + i;
                    *dst = if let Some(ref bios) = self.bus.byo_bios {
                        bios.get(idx).copied().unwrap_or(0)
                    } else {
                        self.bus
                            .hle_rom_stub
                            .get(idx % self.bus.hle_rom_stub.len())
                            .copied()
                            .unwrap_or(0)
                    };
                }
                n
            }
            // PSX_BUS
            5 => {
                for (i, dst) in out.iter_mut().enumerate() {
                    let a = offset.wrapping_add(i as u32);
                    let w = self.bus.peek32(a & !3);
                    let shift = (a & 3) * 8;
                    *dst = ((w >> shift) & 0xFF) as u8;
                }
                out.len()
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        match region_id {
            0 => {
                let start = (offset & 0x001F_FFFF) as usize;
                let avail = PSX_MAIN_RAM_BYTES.saturating_sub(start);
                let n = data.len().min(avail);
                if n > 0 {
                    self.bus.write_ram_block(start, &data[..n]);
                    let p0 = start >> PAGE_SHIFT;
                    let p1 = (start + n - 1) >> PAGE_SHIFT;
                    for p in p0..=p1 {
                        self.cpu.invalidate_page((p as u32) << PAGE_SHIFT);
                    }
                }
                n
            }
            1 => {
                let start = (offset & 0x3FF) as usize;
                let avail = PSX_SCRATCHPAD_BYTES.saturating_sub(start);
                let n = data.len().min(avail);
                self.bus.scratchpad[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            2 => {
                let start = offset as usize;
                if start >= VRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(VRAM_BYTES - start);
                for (i, &b) in data.iter().take(n).enumerate() {
                    let b_idx = start + i;
                    let half = &mut self.bus.gpu.vram[b_idx >> 1];
                    if (b_idx & 1) == 0 {
                        *half = (*half & 0xFF00) | u16::from(b);
                    } else {
                        *half = (*half & 0x00FF) | (u16::from(b) << 8);
                    }
                }
                n
            }
            3 => {
                let start = offset as usize;
                let ram = self.bus.spu.ram_mut();
                let avail = ram.len().saturating_sub(start);
                let n = data.len().min(avail);
                ram[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            5 => {
                for (i, &b) in data.iter().enumerate() {
                    let a = offset.wrapping_add(i as u32);
                    self.bus.write8(a, b);
                }
                data.len()
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let (w, h) = self.bus.gpu.display_dimensions();
        let scale = u16::from(self.config.video.resolution_scale.clamp(1, 4));
        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from("PSX VRAM CRT Display"),
                enabled: !self.bus.gpu.reg.display_disabled,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("GPU SHADER_PSX_3D"),
                enabled: !self.bus.gpu.reg.display_disabled,
                width: w.saturating_mul(scale),
                height: h.saturating_mul(scale),
            },
        ];

        let extra_registers = vec![
            RegisterEntry::new("GPUSTAT", self.bus.gpu.read_gpustat(), 32),
            RegisterEntry::new("GPU_TEXWIN", self.bus.gpu.reg.tex_window, 20),
            RegisterEntry::new("GPU_PRIMS", self.bus.gpu.last_primitives_drawn, 32),
            RegisterEntry::new("GPU_WGP1_CMDS", self.bus.gpu.last_wgp1_commands, 32),
            RegisterEntry::new("GPU_WGP1_BYTES", self.bus.gpu.last_wgp1_bytes, 32),
            RegisterEntry::new("GPU_3D_SCALE", u32::from(scale), 4),
            RegisterEntry::new("GPU_PGXP", u32::from(self.config.video.pgxp_enabled), 1),
            RegisterEntry::new("PSX_PAL", u32::from(self.effective_is_pal()), 1),
            RegisterEntry::new("BIOS_HLE", u32::from(self.bus.is_hle_bios_active()), 1),
            RegisterEntry::new("CD_HAS_DISC", u32::from(self.bus.cdrom.tray.has_disc()), 1),
            RegisterEntry::new("CD_AUDIO_FIFO", self.bus.cdrom.audio_fifo_len() as u32, 16),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: 0,
            dot: 0,
            palettes_rgba: Vec::new(),
            tile_atlas_width: 0,
            tile_atlas_height: 0,
            tile_atlas_rgba: Vec::new(),
            oam_summary: Vec::new(),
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
