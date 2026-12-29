// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`PspMachine`]:
//! - `cpu_id == 0`: Allegrex MIPS32 GPRs (`$zero..$ra`), `PC`/`HI`/`LO`, CP0 registers,
//!   32 COP1 FPU registers (`$f0..$f31`, `FCR31`), VFPU control registers (`VCR_*`), all 128
//!   VFPU registers (`S<m><c><r>`), and full MIPS32/FPU/VFPU disassembly.
//! - 5 inspectable memory regions: `MAIN_RAM`, `USER_RAM`, `EDRAM`, `SCRATCHPAD`, `PSP_BUS`
//!   (with `MAIN_RAM` transparently accepting CWCheat virtual addresses `0x0800_0000+` as well
//!   as 0-based RAM offsets!).
//! - Execution & memory breakpoints and [`VideoDebugSnapshot`] with GE/GU, Virtual RTT, HLE
//!   thread/syscall, and Stage 2 WASM-JIT telemetry.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_mips_allegrex::disasm::GPR_NAMES;
use wasmulator_cpu_mips_allegrex::disassemble_at as disasm_mips_at;
use wasmulator_cpu_mips_allegrex::vfpu::vcr;
use wasmulator_runtime_common::PAGE_SHIFT;

use crate::bus::{
    DEFAULT_MAIN_RAM_BYTES, EDRAM_BASE, EDRAM_BYTES, MAIN_RAM_BASE, SCRATCHPAD_BASE,
    SCRATCHPAD_BYTES, USER_RAM_BASE,
};
use crate::machine::PspMachine;
use crate::profile::{PSP_SCREEN_HEIGHT, PSP_SCREEN_WIDTH};

const FPU_REG_NAMES: [&str; 32] = [
    "$f0", "$f1", "$f2", "$f3", "$f4", "$f5", "$f6", "$f7", "$f8", "$f9", "$f10", "$f11", "$f12",
    "$f13", "$f14", "$f15", "$f16", "$f17", "$f18", "$f19", "$f20", "$f21", "$f22", "$f23", "$f24",
    "$f25", "$f26", "$f27", "$f28", "$f29", "$f30", "$f31",
];

const VFPU_REG_NAMES: [&str; 128] = [
    "S000", "S001", "S002", "S003", "S010", "S011", "S012", "S013", "S020", "S021", "S022", "S023",
    "S030", "S031", "S032", "S033", "S100", "S101", "S102", "S103", "S110", "S111", "S112", "S113",
    "S120", "S121", "S122", "S123", "S130", "S131", "S132", "S133", "S200", "S201", "S202", "S203",
    "S210", "S211", "S212", "S213", "S220", "S221", "S222", "S223", "S230", "S231", "S232", "S233",
    "S300", "S301", "S302", "S303", "S310", "S311", "S312", "S313", "S320", "S321", "S322", "S323",
    "S330", "S331", "S332", "S333", "S400", "S401", "S402", "S403", "S410", "S411", "S412", "S413",
    "S420", "S421", "S422", "S423", "S430", "S431", "S432", "S433", "S500", "S501", "S502", "S503",
    "S510", "S511", "S512", "S513", "S520", "S521", "S522", "S523", "S530", "S531", "S532", "S533",
    "S600", "S601", "S602", "S603", "S610", "S611", "S612", "S613", "S620", "S621", "S622", "S623",
    "S630", "S631", "S632", "S633", "S700", "S701", "S702", "S703", "S710", "S711", "S712", "S713",
    "S720", "S721", "S722", "S723", "S730", "S731", "S732", "S733",
];

/// Static inspectable PSP memory regions aligned with `CheatEngine`, TUI, Web RAM Search, and GDB.
pub static PSP_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "MAIN_RAM",
        base_addr: MAIN_RAM_BASE,
        size: DEFAULT_MAIN_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "USER_RAM",
        base_addr: USER_RAM_BASE,
        size: (DEFAULT_MAIN_RAM_BYTES - (USER_RAM_BASE - MAIN_RAM_BASE) as usize) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "EDRAM",
        base_addr: EDRAM_BASE,
        size: EDRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "SCRATCHPAD",
        base_addr: SCRATCHPAD_BASE,
        size: SCRATCHPAD_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "PSP_BUS",
        base_addr: 0x0000_0000,
        size: 0x1000_0000,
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

fn parse_fpr_name(name: &str) -> Option<usize> {
    let s = name.trim().trim_start_matches('$');
    let rest = s.strip_prefix('f').or_else(|| s.strip_prefix('F'))?;
    let idx: usize = rest.parse().ok()?;
    (idx < 32).then_some(idx)
}

fn parse_vfpu_scalar_name(name: &str) -> Option<(usize, usize, usize)> {
    let b = name.trim().as_bytes();
    if b.len() == 4 && (b[0] == b'S' || b[0] == b's') {
        let m = (b[1] as char).to_digit(10)? as usize;
        let c = (b[2] as char).to_digit(10)? as usize;
        let r = (b[3] as char).to_digit(10)? as usize;
        if m < 8 && c < 4 && r < 4 {
            return Some((m, c, r));
        }
    }
    None
}

impl DebugInspector for PspMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(210);

        // 32 MIPS32 GPRs
        for (i, &name) in GPR_NAMES.iter().enumerate() {
            out.push(RegisterEntry::new(name, self.cpu.gpr(i), 32));
        }
        out.push(RegisterEntry::new("PC", self.cpu.pc(), 32));
        out.push(RegisterEntry::new("HI", self.cpu.hi(), 32));
        out.push(RegisterEntry::new("LO", self.cpu.lo(), 32));
        out.push(RegisterEntry::new(
            "CP0_STATUS",
            self.cpu.cp0().read(12, 0),
            32,
        ));
        out.push(RegisterEntry::new(
            "CP0_CAUSE",
            self.cpu.cp0().read(13, 0),
            32,
        ));
        out.push(RegisterEntry::new(
            "CP0_EPC",
            self.cpu.cp0().read(14, 0),
            32,
        ));
        out.push(RegisterEntry::new(
            "CP0_COUNT",
            self.cpu.cp0().read(9, 0),
            32,
        ));
        out.push(RegisterEntry::new("FCR31", self.cpu.fpu().read_fcr(31), 32));
        out.push(RegisterEntry::new("HALT", u32::from(self.cpu.halted()), 1));
        out.push(RegisterEntry::new(
            "CYC",
            (self.cpu.cycles() & 0xFFFF_FFFF) as u32,
            32,
        ));

        // 32 COP1 FPU registers ($f0..$f31 as IEEE 754 u32 bits)
        for (i, &name) in FPU_REG_NAMES.iter().enumerate() {
            out.push(RegisterEntry::new(name, self.cpu.fpu().read_bits(i), 32));
        }

        // VFPU Control Registers
        let vfpu = self.cpu.vfpu();
        out.push(RegisterEntry::new("VCR_PFXS", vfpu.vcr[vcr::PFXS], 32));
        out.push(RegisterEntry::new("VCR_PFXT", vfpu.vcr[vcr::PFXT], 32));
        out.push(RegisterEntry::new("VCR_PFXD", vfpu.vcr[vcr::PFXD], 32));
        out.push(RegisterEntry::new("VCR_CC", vfpu.vcr[vcr::CC], 32));

        // All 128 VFPU scalar registers (8 matrices x 4 cols x 4 rows)
        for m in 0..8usize {
            for c in 0..4usize {
                for r in 0..4usize {
                    out.push(RegisterEntry::new(
                        VFPU_REG_NAMES[m * 16 + c * 4 + r],
                        vfpu.regs[m][c][r],
                        32,
                    ));
                }
            }
        }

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
        if name.eq_ignore_ascii_case("FCR31") {
            self.cpu.fpu_mut().write_fcr(31, value);
            return true;
        }
        if let Some(idx) = parse_gpr_name(name) {
            self.cpu.set_gpr(idx, value);
            return true;
        }
        if let Some(idx) = parse_fpr_name(name) {
            self.cpu.fpu_mut().write_bits(idx, value);
            return true;
        }
        if let Some((m, c, r)) = parse_vfpu_scalar_name(name) {
            self.cpu.vfpu_mut().regs[m][c][r] = value;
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
            let ins = disasm_mips_at(&self.bus, pc);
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
        PSP_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        match region_id {
            // Region 0: MAIN_RAM (accepts both 0-based RAM offsets and virtual 0x0800_0000+ / mirrors)
            0 => {
                let Some(off) = self.resolve_ram_cheat_offset(0, offset) else {
                    return 0;
                };
                let n = out.len().min(self.bus.mem.main_ram.len() - off);
                out[..n].copy_from_slice(&self.bus.mem.main_ram[off..off + n]);
                n
            }
            // Region 1: USER_RAM (0x0880_0000+)
            1 => {
                let Some(off) = self.resolve_ram_cheat_offset(1, offset) else {
                    return 0;
                };
                let n = out.len().min(self.bus.mem.main_ram.len() - off);
                out[..n].copy_from_slice(&self.bus.mem.main_ram[off..off + n]);
                n
            }
            // Region 2: EDRAM (2 MiB)
            2 => {
                let off = if (offset as usize) < EDRAM_BYTES {
                    offset as usize
                } else {
                    let phys = offset & 0x1FFF_FFFF;
                    if (EDRAM_BASE..EDRAM_BASE + EDRAM_BYTES as u32).contains(&phys) {
                        (phys - EDRAM_BASE) as usize
                    } else {
                        return 0;
                    }
                };
                let n = out.len().min(EDRAM_BYTES - off);
                out[..n].copy_from_slice(&self.bus.mem.edram[off..off + n]);
                n
            }
            // Region 3: SCRATCHPAD (16 KiB)
            3 => {
                let off = if (offset as usize) < SCRATCHPAD_BYTES {
                    offset as usize
                } else if (SCRATCHPAD_BASE..SCRATCHPAD_BASE + SCRATCHPAD_BYTES as u32)
                    .contains(&offset)
                {
                    (offset - SCRATCHPAD_BASE) as usize
                } else {
                    return 0;
                };
                let n = out.len().min(SCRATCHPAD_BYTES - off);
                out[..n].copy_from_slice(&self.bus.mem.scratchpad[off..off + n]);
                n
            }
            // Region 4: Full PSP bus side-effect-free peek
            4 => {
                let mut count = 0usize;
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = self.bus.mem.peek8(offset.wrapping_add(i as u32));
                    count += 1;
                }
                count
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        match region_id {
            0 => {
                let Some(off) = self.resolve_ram_cheat_offset(0, offset) else {
                    return 0;
                };
                let n = data.len().min(self.bus.mem.main_ram.len() - off);
                self.bus.mem.main_ram[off..off + n].copy_from_slice(&data[..n]);
                if n > 0 {
                    let first_page = off >> PAGE_SHIFT;
                    let last_page = (off + n - 1) >> PAGE_SHIFT;
                    for p in first_page..=last_page {
                        self.bus.mem.mark_main_ram_dirty(p);
                    }
                }
                n
            }
            1 => {
                let Some(off) = self.resolve_ram_cheat_offset(1, offset) else {
                    return 0;
                };
                let n = data.len().min(self.bus.mem.main_ram.len() - off);
                self.bus.mem.main_ram[off..off + n].copy_from_slice(&data[..n]);
                if n > 0 {
                    let first_page = off >> PAGE_SHIFT;
                    let last_page = (off + n - 1) >> PAGE_SHIFT;
                    for p in first_page..=last_page {
                        self.bus.mem.mark_main_ram_dirty(p);
                    }
                }
                n
            }
            2 => {
                let off = if (offset as usize) < EDRAM_BYTES {
                    offset as usize
                } else {
                    let phys = offset & 0x1FFF_FFFF;
                    if (EDRAM_BASE..EDRAM_BASE + EDRAM_BYTES as u32).contains(&phys) {
                        (phys - EDRAM_BASE) as usize
                    } else {
                        return 0;
                    }
                };
                let n = data.len().min(EDRAM_BYTES - off);
                self.bus.mem.edram[off..off + n].copy_from_slice(&data[..n]);
                self.bus.mem.edram_cpu_written = true;
                n
            }
            3 => {
                let off = if (offset as usize) < SCRATCHPAD_BYTES {
                    offset as usize
                } else if (SCRATCHPAD_BASE..SCRATCHPAD_BASE + SCRATCHPAD_BYTES as u32)
                    .contains(&offset)
                {
                    (offset - SCRATCHPAD_BASE) as usize
                } else {
                    return 0;
                };
                let n = data.len().min(SCRATCHPAD_BYTES - off);
                self.bus.mem.scratchpad[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            4 => {
                self.bus.mem.write_bytes(offset, data);
                data.len()
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let disp = &self.bus.hle.display;
        let ge = &self.bus.ge;
        let active_rtts = ge.rtt_tracker.slots().iter().filter(|s| s.active).count() as u32;

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from("Primary LCD (480x272)"),
                enabled: disp.fb_top_addr != 0,
                width: PSP_SCREEN_WIDTH,
                height: PSP_SCREEN_HEIGHT,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("GE 3D SHADER_PSP_GU"),
                enabled: disp.drew_ge_this_frame || !ge.frame.is_empty(),
                width: PSP_SCREEN_WIDTH * u16::from(self.config.clamped_3d_scale()),
                height: PSP_SCREEN_HEIGHT * u16::from(self.config.clamped_3d_scale()),
            },
            VideoLayerInfo {
                id: 2,
                name: String::from("Virtual EDRAM RTTs"),
                enabled: active_rtts > 0,
                width: PSP_SCREEN_WIDTH,
                height: PSP_SCREEN_HEIGHT,
            },
        ];

        let extra_registers = vec![
            RegisterEntry::new("DISP_FBP", disp.fb_top_addr, 32),
            RegisterEntry::new("DISP_FBW", disp.fb_stride, 16),
            RegisterEntry::new("DISP_PSM", disp.fb_pixel_format, 4),
            RegisterEntry::new("DISP_VCOUNT", (disp.vcount & 0xFFFF_FFFF) as u32, 32),
            RegisterEntry::new("GE_BATCHES", ge.frame.batches.len() as u32, 32),
            RegisterEntry::new("GE_TRIS", ge.frame.triangle_count() as u32, 32),
            RegisterEntry::new("GE_VERTS", ge.frame.vertices.len() as u32, 32),
            RegisterEntry::new("GE_WGP1_CMDS", self.last_gpu_cmd_count, 32),
            RegisterEntry::new("GE_WGP1_BYTES", self.last_gpu_cmd_bytes, 32),
            RegisterEntry::new("GE_3D_SCALE", u32::from(self.config.clamped_3d_scale()), 4),
            RegisterEntry::new("GE_ACTIVE_RTTS", active_rtts, 8),
            RegisterEntry::new("HLE_THREADS", self.bus.hle.threads.threads.len() as u32, 16),
            RegisterEntry::new(
                "HLE_SYSCALLS",
                (self.bus.hle.syscalls_dispatched & 0xFFFF_FFFF) as u32,
                32,
            ),
            RegisterEntry::new("CPU_USE_JIT", u32::from(self.config.use_wasm_jit), 1),
            RegisterEntry::new("CPU_JIT_COMPILED", self.jit.compilations() as u32, 32),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: (disp.vcount % u64::from(PSP_SCREEN_HEIGHT)) as u16,
            dot: 0,
            palettes_rgba: Vec::new(),
            tile_atlas_width: 0,
            tile_atlas_height: 0,
            tile_atlas_rgba: Vec::new(),
            oam_summary: self
                .bus
                .hle
                .threads
                .threads
                .iter()
                .map(|t| {
                    format!(
                        "TID:0x{:X} '{}' P:{} PC:0x{:08X} ST:{:?}",
                        t.uid, t.name, t.priority, t.ctx.pc, t.state
                    )
                })
                .collect(),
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
