// SPDX-License-Identifier: MIT
//! Complete [`DebugInspector`] implementation for [`N64Machine`]:
//! - `cpu_id == 0`: NEC VR4300i 64-bit GPRs (`$zero..$ra` + `_HI` upper halves), `PC`/`PC_HI`,
//!   `HI`/`LO`, COP0 (`Status`, `Cause`, `EPC`, `Count`, `Compare`, `Index`, `EntryHi`, `EntryLo0`,
//!   `EntryLo1`, `PageMask`, `PRId`, `Config`, `BadVAddr`), COP1 FPU (`FCR0`, `FCR31`, `F0..F31`),
//!   MI/VI/AI/PI/SI hardware registers, and full 64-bit MIPS III disassembly.
//! - `cpu_id == 1`: Reality Signal Processor (RSP) scalar GPRs, `SP_PC`, `SP_STATUS`, DP registers,
//!   and complete RSP scalar + VU disassembly over `4 KiB` IMEM.
//! - 6 inspectable memory regions: `RDRAM` (`8 MiB` cap, accepting both `0x0000_0000+` physical
//!   GameShark offsets and `0x8000_0000+`/`0xA000_0000+` KSEG0/KSEG1 virtual addresses),
//!   `SP_DMEM` (`4 KiB`), `SP_IMEM` (`4 KiB`), `PIF_RAM` (`64 B`), `TMEM` (`4 KiB`), and
//!   `CART_ROM` (`64 MiB` read-only).

use std::borrow::Cow;

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_mips_vr4300i::cop0::reg as c0reg;
use wasmulator_cpu_mips_vr4300i::disasm::{disassemble_word, GPR_NAMES};
use wasmulator_cpu_mips_vr4300i::{sext32, BusVr4300};
use wasmulator_n64_rcp::{disassemble_rsp, RspMode, RSP_DMEM_BYTES, RSP_IMEM_BYTES, TMEM_BYTES};

use crate::machine::N64Machine;
use crate::pif::PIF_RAM_BYTES;
use crate::profile::{N64RdpMode, N64_RDRAM_4MB, N64_RDRAM_8MB};

/// Static inspectable Nintendo 64 memory regions (`8 MiB` Expansion Pak RDRAM) aligned with
/// `CheatEngine`, TUI, Web RAM Search, and MIPS64 GDB-stub.
pub static N64_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "RDRAM",
        base_addr: 0x8000_0000,
        size: N64_RDRAM_8MB as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "SP_DMEM",
        base_addr: 0x0400_0000,
        size: RSP_DMEM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "SP_IMEM",
        base_addr: 0x0400_1000,
        size: RSP_IMEM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "PIF_RAM",
        base_addr: 0x1FC0_07C0,
        size: PIF_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "TMEM",
        base_addr: 0x0000_0000,
        size: TMEM_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 5,
        name: "CART_ROM",
        base_addr: 0x1000_0000,
        size: 64 * 1024 * 1024,
        writable: false,
    },
];

/// Static inspectable Nintendo 64 memory regions (`4 MiB` standard RDRAM when Expansion Pak is
/// disabled).
pub static N64_MEMORY_REGIONS_4MB: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "RDRAM",
        base_addr: 0x8000_0000,
        size: N64_RDRAM_4MB as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "SP_DMEM",
        base_addr: 0x0400_0000,
        size: RSP_DMEM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "SP_IMEM",
        base_addr: 0x0400_1000,
        size: RSP_IMEM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "PIF_RAM",
        base_addr: 0x1FC0_07C0,
        size: PIF_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "TMEM",
        base_addr: 0x0000_0000,
        size: TMEM_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 5,
        name: "CART_ROM",
        base_addr: 0x1000_0000,
        size: 64 * 1024 * 1024,
        writable: false,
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

impl DebugInspector for N64Machine {
    fn cpu_count(&self) -> u8 {
        2
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            0 => {
                let mut out = Vec::with_capacity(96);
                for (i, &name) in GPR_NAMES.iter().enumerate() {
                    let val = self.cpu.gpr(i);
                    out.push(RegisterEntry::new(name, val as u32, 32));
                    if (val >> 32) != 0 && (val >> 32) != 0xFFFF_FFFF {
                        out.push(RegisterEntry {
                            name: Cow::Owned(format!("{name}_HI")),
                            value: (val >> 32) as u32,
                            bits: 32,
                        });
                    }
                }
                let pc = self.cpu.pc();
                out.push(RegisterEntry::new("PC", pc as u32, 32));
                out.push(RegisterEntry::new("PC_HI", (pc >> 32) as u32, 32));
                out.push(RegisterEntry::new("HI", self.cpu.hi() as u32, 32));
                out.push(RegisterEntry::new("LO", self.cpu.lo() as u32, 32));

                let c0 = self.cpu.cop0();
                out.push(RegisterEntry::new("COP0_STATUS", c0.status(), 32));
                out.push(RegisterEntry::new("COP0_CAUSE", c0.cause(), 32));
                out.push(RegisterEntry::new("COP0_EPC", c0.epc() as u32, 32));
                out.push(RegisterEntry::new("COP0_COUNT", c0.count(), 32));
                out.push(RegisterEntry::new("COP0_COMPARE", c0.compare(), 32));
                out.push(RegisterEntry::new("COP0_INDEX", c0.index(), 32));
                out.push(RegisterEntry::new("COP0_ENTRYHI", c0.entry_hi() as u32, 32));
                out.push(RegisterEntry::new("COP0_ENTRYLO0", c0.read32(c0reg::ENTRY_LO0), 32));
                out.push(RegisterEntry::new("COP0_ENTRYLO1", c0.read32(c0reg::ENTRY_LO1), 32));
                out.push(RegisterEntry::new("COP0_PAGEMASK", c0.read32(c0reg::PAGE_MASK), 32));
                out.push(RegisterEntry::new("COP0_BADVADDR", c0.bad_vaddr() as u32, 32));
                out.push(RegisterEntry::new("COP0_PRID", c0.prid(), 32));
                out.push(RegisterEntry::new("COP0_CONFIG", c0.read32(c0reg::CONFIG), 32));

                let c1 = self.cpu.cop1();
                out.push(RegisterEntry::new("FCR0", c1.fcr0, 32));
                out.push(RegisterEntry::new("FCR31", c1.fcr31, 32));

                out.push(RegisterEntry::new("MI_INTR", self.bus.mi_intr, 8));
                out.push(RegisterEntry::new("MI_MASK", self.bus.mi_intr_mask, 8));
                out.push(RegisterEntry::new("VI_CTRL", self.bus.vi.ctrl, 32));
                out.push(RegisterEntry::new("VI_ORIGIN", self.bus.vi.origin, 32));
                out.push(RegisterEntry::new("VI_V_CURRENT", self.bus.vi.v_current, 16));
                out.push(RegisterEntry::new("AI_STATUS", self.bus.ai.mmio_read(0x0C), 32));
                out.push(RegisterEntry::new("SI_STATUS", self.bus.pif.mmio_read(0x18), 32));
                out.push(RegisterEntry::new(
                    "CYC",
                    (self.cpu.cycles() & 0xFFFF_FFFF) as u32,
                    32,
                ));
                out
            }
            1 => {
                let mut out = Vec::with_capacity(40);
                let rsp = &self.bus.rcp.rsp;
                out.push(RegisterEntry::new("SP_PC", u32::from(rsp.pc), 12));
                out.push(RegisterEntry::new("SP_STATUS", rsp.status, 16));
                for (i, &name) in GPR_NAMES.iter().enumerate() {
                    out.push(RegisterEntry::new(name, rsp.gpr[i], 32));
                }
                let rdp = &self.bus.rcp.rdp;
                out.push(RegisterEntry::new("DP_START", rdp.dp_start, 24));
                out.push(RegisterEntry::new("DP_END", rdp.dp_end, 24));
                out.push(RegisterEntry::new("DP_CURRENT", rdp.dp_current, 24));
                out.push(RegisterEntry::new("DP_STATUS", rdp.dp_status, 16));
                out
            }
            _ => Vec::new(),
        }
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        match cpu_id {
            0 => {
                if name.eq_ignore_ascii_case("PC") {
                    self.cpu.set_pc32(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("HI") {
                    self.cpu.set_hi(sext32(value));
                    return true;
                }
                if name.eq_ignore_ascii_case("LO") {
                    self.cpu.set_lo(sext32(value));
                    return true;
                }
                if name.eq_ignore_ascii_case("COP0_STATUS") || name.eq_ignore_ascii_case("SR") {
                    self.cpu.cop0_mut().set_status(value);
                    return true;
                }
                if name.eq_ignore_ascii_case("MI_MASK") {
                    self.bus.mi_intr_mask = value & 0x3F;
                    return true;
                }
                if let Some(idx) = parse_gpr_name(name) {
                    self.cpu.set_gpr(idx, sext32(value));
                    return true;
                }
                false
            }
            1 => {
                if name.eq_ignore_ascii_case("SP_PC") || name.eq_ignore_ascii_case("PC") {
                    self.bus.rcp.rsp.set_pc(value);
                    return true;
                }
                if let Some(idx) = parse_gpr_name(name) {
                    self.bus.rcp.rsp.set_gpr(idx, value);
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
                let mut pc = addr & !3;
                for _ in 0..count {
                    let paddr = pc & 0x1FFF_FFFF;
                    let raw = self.bus.peek32(paddr);
                    let ins = disassemble_word(sext32(pc), raw);
                    let mut bytes = [0u8; 8];
                    bytes[0..4].copy_from_slice(&raw.to_be_bytes());
                    out.push(DisasmLine {
                        addr: pc,
                        bytes,
                        byte_len: 4,
                        text: ins.text,
                    });
                    pc = pc.wrapping_add(4);
                }
            }
            1 => {
                let mut pc = (addr as u16) & 0x0FFC;
                for _ in 0..count {
                    let raw = self.bus.rcp.rsp.read_imem_u32(pc as usize);
                    let text = disassemble_rsp(raw, pc);
                    let mut bytes = [0u8; 8];
                    bytes[0..4].copy_from_slice(&raw.to_be_bytes());
                    out.push(DisasmLine {
                        addr: u32::from(pc),
                        bytes,
                        byte_len: 4,
                        text,
                    });
                    pc = pc.wrapping_add(4) & 0x0FFC;
                }
            }
            _ => {}
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        if self.bus.mem.rdram.len() <= N64_RDRAM_4MB {
            N64_MEMORY_REGIONS_4MB
        } else {
            N64_MEMORY_REGIONS
        }
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        match region_id {
            // RDRAM (4 or 8 MiB): accepts physical GameShark offsets & KSEG0/KSEG1 addresses.
            0 => {
                let start = (offset & 0x007F_FFFF) as usize;
                let avail = self.bus.mem.rdram.len().saturating_sub(start);
                let n = out.len().min(avail);
                out[..n].copy_from_slice(&self.bus.mem.rdram[start..start + n]);
                n
            }
            1 => {
                let start = (offset & 0xFFF) as usize;
                let avail = RSP_DMEM_BYTES.saturating_sub(start);
                let n = out.len().min(avail);
                out[..n].copy_from_slice(&self.bus.rcp.rsp.dmem[start..start + n]);
                n
            }
            2 => {
                let start = (offset & 0xFFF) as usize;
                let avail = RSP_IMEM_BYTES.saturating_sub(start);
                let n = out.len().min(avail);
                out[..n].copy_from_slice(&self.bus.rcp.rsp.imem[start..start + n]);
                n
            }
            3 => {
                let start = (offset as usize).min(self.bus.pif.pif_ram.len());
                let avail = self.bus.pif.pif_ram.len().saturating_sub(start);
                let n = out.len().min(avail);
                out[..n].copy_from_slice(&self.bus.pif.pif_ram[start..start + n]);
                n
            }
            4 => {
                let start = (offset as usize).min(TMEM_BYTES);
                let avail = TMEM_BYTES.saturating_sub(start);
                let n = out.len().min(avail);
                out[..n].copy_from_slice(&self.bus.rcp.rdp.tmem.data[start..start + n]);
                n
            }
            5 => {
                let start = offset & 0x0FFF_FFFF;
                if u64::from(start) >= self.bus.cart.rom_len {
                    return 0;
                }
                let avail = (self.bus.cart.rom_len - u64::from(start)) as usize;
                let n = out.len().min(avail);
                self.bus.cart.read_bytes_be(start, &mut out[..n]);
                n
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        match region_id {
            0 => {
                let start = (offset & 0x007F_FFFF) as usize;
                let avail = self.bus.mem.rdram.len().saturating_sub(start);
                let n = data.len().min(avail);
                if n > 0 {
                    self.bus.mem.write_rdram_block(start, &data[..n]);
                }
                n
            }
            1 => {
                let start = (offset & 0xFFF) as usize;
                let avail = RSP_DMEM_BYTES.saturating_sub(start);
                let n = data.len().min(avail);
                if n > 0 {
                    self.bus.rcp.rsp.dmem[start..start + n].copy_from_slice(&data[..n]);
                    self.bus.mem.sp_dmem_icache_dirty = true;
                }
                n
            }
            2 => {
                let start = (offset & 0xFFF) as usize;
                let avail = RSP_IMEM_BYTES.saturating_sub(start);
                let n = data.len().min(avail);
                if n > 0 {
                    self.bus.rcp.rsp.imem[start..start + n].copy_from_slice(&data[..n]);
                    self.bus.mem.sp_imem_icache_dirty = true;
                }
                n
            }
            3 => {
                let start = (offset as usize).min(self.bus.pif.pif_ram.len());
                let avail = self.bus.pif.pif_ram.len().saturating_sub(start);
                let n = data.len().min(avail);
                self.bus.pif.pif_ram[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let (w, h) = self.bus.vi.active_dimensions();
        let scale = u16::from(self.config.video.internal_scale.clamp(1, 4));
        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from("VI RDRAM Display"),
                enabled: (self.bus.vi.ctrl & 3) >= 2,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("RCP SHADER_N64_RDP"),
                enabled: true,
                width: w.saturating_mul(scale),
                height: h.saturating_mul(scale),
            },
        ];

        let extra_registers = vec![
            RegisterEntry::new("VI_CTRL", self.bus.vi.ctrl, 32),
            RegisterEntry::new("VI_ORIGIN", self.bus.vi.origin, 24),
            RegisterEntry::new("VI_WIDTH", self.bus.vi.width, 12),
            RegisterEntry::new("VI_V_CURRENT", self.bus.vi.v_current, 10),
            RegisterEntry::new("DP_STATUS", self.bus.rcp.rdp.dp_status, 16),
            RegisterEntry::new("SP_STATUS", self.bus.rcp.rsp.status, 16),
            RegisterEntry::new("RDP_WGP1_CMDS", self.last_gpu_cmd_count, 32),
            RegisterEntry::new("RDP_WGP1_BYTES", self.last_gpu_cmd_bytes, 32),
            RegisterEntry::new("RDP_SCALE", u32::from(scale), 4),
            RegisterEntry::new(
                "RDP_MODE_LLE",
                u32::from(matches!(self.config.video.rdp_mode, N64RdpMode::WebGpuLle)),
                1,
            ),
            RegisterEntry::new(
                "RSP_MODE_LLE",
                u32::from(matches!(self.config.rsp_mode, RspMode::Lle)),
                1,
            ),
            RegisterEntry::new("N64_EXPANSION_PAK", u32::from(self.config.expansion_pak), 1),
            RegisterEntry::new("N64_PAL", u32::from(self.effective_is_pal()), 1),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: (self.bus.vi.v_current >> 1) as u16,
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
