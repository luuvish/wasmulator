// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`Pc98Machine`]:
//! - x86 (V30/286/386DX) GPRs, EIP, EFLAGS, Segments, CR0–CR3, GDTR/IDTR/LDTR/TR, and 80387 x87 FPU
//! - 16/32-bit disassembly via `wasmulator_cpu_x86::disassemble_at`
//! - 8 inspectable memory regions (`CONV_RAM`, `TVRAM`, `AVRAM`, `GVRAM`, `PEGC_VRAM`, `EXT_RAM`, `PHYS_BUS`, `IO`)
//! - Video/Text/GDC/PEGC layer telemetry + OPN/86/CS4231 + CoW HDD + Stage 2 `runtime-jit` telemetry.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_x86::{disassemble_at, reg, seg, X86Bus};

use crate::machine::Pc98Machine;
use crate::profile::{PC98_9821_EXT_RAM_BYTES, PC98_CONV_RAM_BYTES, PC98_MAX_WIDTH};
use crate::video::{AVRAM_BYTES, GVRAM_TOTAL_BYTES, PEGC_VRAM_BYTES, TVRAM_BYTES};

/// Static inspectable NEC PC-9801 / PC-9821 memory regions aligned with CheatEngine, TUI, and Web UI.
pub static PC98_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "CONV_RAM",
        base_addr: 0x0000_0000,
        size: PC98_CONV_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "TVRAM",
        base_addr: 0x000A_0000,
        size: TVRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "AVRAM",
        base_addr: 0x000A_2000,
        size: AVRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "GVRAM",
        base_addr: 0x000A_8000,
        size: GVRAM_TOTAL_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "PEGC_VRAM",
        base_addr: 0x00F0_0000,
        size: PEGC_VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "EXT_RAM",
        base_addr: 0x0010_0000,
        size: PC98_9821_EXT_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "PHYS_BUS",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "IO",
        base_addr: 0x0000_0000,
        size: 0x10000,
        writable: false,
    },
];

impl DebugInspector for Pc98Machine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let s = self.cpu.state();
        vec![
            RegisterEntry::new("EAX", s.reg32(reg::EAX), 32),
            RegisterEntry::new("ECX", s.reg32(reg::ECX), 32),
            RegisterEntry::new("EDX", s.reg32(reg::EDX), 32),
            RegisterEntry::new("EBX", s.reg32(reg::EBX), 32),
            RegisterEntry::new("ESP", s.reg32(reg::ESP), 32),
            RegisterEntry::new("EBP", s.reg32(reg::EBP), 32),
            RegisterEntry::new("ESI", s.reg32(reg::ESI), 32),
            RegisterEntry::new("EDI", s.reg32(reg::EDI), 32),
            RegisterEntry::new("EIP", s.eip, 32),
            RegisterEntry::new("EFLAGS", s.eflags, 32),
            RegisterEntry::new("CS", u32::from(s.segs[seg::CS].selector), 16),
            RegisterEntry::new("DS", u32::from(s.segs[seg::DS].selector), 16),
            RegisterEntry::new("ES", u32::from(s.segs[seg::ES].selector), 16),
            RegisterEntry::new("SS", u32::from(s.segs[seg::SS].selector), 16),
            RegisterEntry::new("FS", u32::from(s.segs[seg::FS].selector), 16),
            RegisterEntry::new("GS", u32::from(s.segs[seg::GS].selector), 16),
            RegisterEntry::new("CR0", s.cr0, 32),
            RegisterEntry::new("CR2", s.cr2, 32),
            RegisterEntry::new("CR3", s.cr3, 32),
            RegisterEntry::new("GDTR_BASE", s.gdtr.base, 32),
            RegisterEntry::new("GDTR_LIM", u32::from(s.gdtr.limit), 16),
            RegisterEntry::new("IDTR_BASE", s.idtr.base, 32),
            RegisterEntry::new("IDTR_LIM", u32::from(s.idtr.limit), 16),
            RegisterEntry::new("LDTR", u32::from(s.ldtr.selector), 16),
            RegisterEntry::new("TR", u32::from(s.tr.selector), 16),
            RegisterEntry::new("CPL", u32::from(s.cpl), 8),
            RegisterEntry::new("FPU_CW", u32::from(s.fpu.cw), 16),
            RegisterEntry::new("FPU_SW", u32::from(s.fpu.sw), 16),
            RegisterEntry::new("FPU_TW", u32::from(s.fpu.tw), 16),
            RegisterEntry::new("CYC", (s.cycles & 0xFFFF_FFFF) as u32, 32),
        ]
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        let s = self.cpu.state_mut();
        if name.eq_ignore_ascii_case("EAX") {
            s.set_reg32(reg::EAX, value);
        } else if name.eq_ignore_ascii_case("ECX") {
            s.set_reg32(reg::ECX, value);
        } else if name.eq_ignore_ascii_case("EDX") {
            s.set_reg32(reg::EDX, value);
        } else if name.eq_ignore_ascii_case("EBX") {
            s.set_reg32(reg::EBX, value);
        } else if name.eq_ignore_ascii_case("ESP") {
            s.set_reg32(reg::ESP, value);
        } else if name.eq_ignore_ascii_case("EBP") {
            s.set_reg32(reg::EBP, value);
        } else if name.eq_ignore_ascii_case("ESI") {
            s.set_reg32(reg::ESI, value);
        } else if name.eq_ignore_ascii_case("EDI") {
            s.set_reg32(reg::EDI, value);
        } else if name.eq_ignore_ascii_case("EIP") {
            s.eip = value;
        } else if name.eq_ignore_ascii_case("EFLAGS") {
            s.eflags = s.normalize_eflags(value);
        } else if name.eq_ignore_ascii_case("CR0") {
            s.cr0 = value;
        } else if name.eq_ignore_ascii_case("CR3") {
            s.cr3 = value;
            s.tlb.flush_all();
        } else {
            return false;
        }
        self.cpu.invalidate_all();
        true
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let s = self.cpu.state();
        let is32 = s.cs_is_32();
        let mut cur = if is32 { addr } else { addr & 0xFFFF };
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(ins) = disassemble_at(s, &self.bus, cur) {
                let mut bytes = [0u8; 8];
                let byte_len = ins.len.min(8);
                for (i, slot) in bytes.iter_mut().take(usize::from(byte_len)).enumerate() {
                    let lin = s.segs[seg::CS]
                        .base
                        .wrapping_add(cur.wrapping_add(i as u32));
                    let phys = s.translate_linear_peek(&self.bus, lin).unwrap_or(lin);
                    *slot = self.bus.peek8(phys);
                }
                out.push(DisasmLine {
                    addr: cur,
                    bytes,
                    byte_len,
                    text: ins.format_text(),
                });
                let step = u32::from(ins.len.max(1));
                cur = if is32 {
                    cur.wrapping_add(step)
                } else {
                    cur.wrapping_add(step) & 0xFFFF
                };
            } else {
                let lin = s.segs[seg::CS].base.wrapping_add(cur);
                let phys = s.translate_linear_peek(&self.bus, lin).unwrap_or(lin);
                let b = self.bus.peek8(phys);
                let mut bytes = [0u8; 8];
                bytes[0] = b;
                out.push(DisasmLine {
                    addr: cur,
                    bytes,
                    byte_len: 1,
                    text: format!("db 0x{b:02X}"),
                });
                cur = if is32 {
                    cur.wrapping_add(1)
                } else {
                    cur.wrapping_add(1) & 0xFFFF
                };
            }
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        PC98_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => slice_read(&self.bus.conv_ram, off, out),
            1 => slice_read(&self.bus.video.tvram, off, out),
            2 => slice_read(&self.bus.video.avram, off, out),
            3 => slice_read(&self.bus.video.gvram, off, out),
            4 => slice_read(&self.bus.video.pegc_vram, off, out),
            5 => slice_read(&self.bus.ext_ram, off, out),
            6 => {
                let max_len = 0x0100_0000usize;
                if off >= max_len {
                    return 0;
                }
                let n = out.len().min(max_len - off);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    *dst = self.bus.peek8((off + i) as u32);
                }
                n
            }
            7 => {
                if off >= 0x10000 {
                    return 0;
                }
                let n = out.len().min(0x10000 - off);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    *dst = match (off + i) as u16 {
                        0x00 => self.bus.chipset.pic.master.read_cmd(),
                        0x02 => self.bus.chipset.pic.master.read_data(),
                        0x08 => self.bus.chipset.pic.slave.read_cmd(),
                        0x0A => self.bus.chipset.pic.slave.read_data(),
                        0x31 => self.bus.chipset.ppi_dipsw2,
                        0x33 => self.bus.chipset.read_ppi_port_b(),
                        0x35 => self.bus.chipset.ppi_port_c,
                        0x60 => self.bus.video.master_gdc.read_status(),
                        0xA0 => self.bus.video.slave_gdc.read_status(),
                        0xF2 => u8::from(!self.bus.chipset.a20_enabled),
                        0x188 => self.bus.audio.opn.read_status(),
                        0x9A8 => self.bus.video.read_sync_9a8(),
                        0xA460 if self.bus.audio.has_86() => self.bus.audio.pcm86.read_port(0xA460),
                        _ => 0xFF,
                    };
                }
                n
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        let off = offset as usize;
        let written = match region_id {
            0 => {
                let n = slice_write(&mut self.bus.conv_ram, off, data);
                for a in (off..off + n).step_by(4096) {
                    self.bus.mark_phys_page_dirty(a as u32);
                }
                n
            }
            1 => {
                let n = slice_write(&mut self.bus.video.tvram, off, data);
                self.bus.mark_tvram_dirty();
                n
            }
            2 => {
                let n = slice_write(&mut self.bus.video.avram, off, data);
                self.bus.mark_tvram_dirty();
                n
            }
            3 => slice_write(&mut self.bus.video.gvram, off, data),
            4 => {
                let n = slice_write(&mut self.bus.video.pegc_vram, off, data);
                if n > 0 {
                    self.bus.video.pegc_touched = true;
                }
                n
            }
            5 => {
                let n = slice_write(&mut self.bus.ext_ram, off, data);
                for a in (off..off + n).step_by(4096) {
                    self.bus.mark_phys_page_dirty((0x10_0000 + a) as u32);
                }
                n
            }
            6 => {
                let max_len = 0x0100_0000usize;
                if off >= max_len {
                    return 0;
                }
                let n = data.len().min(max_len - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write8((off + i) as u32, b);
                }
                n
            }
            _ => 0,
        };
        if written > 0 {
            self.cpu.invalidate_all();
        }
        written
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let vid = &self.bus.video;
        let h = vid.active_height();
        let pal_count = if vid.is_pegc_256_active() { 256 } else { 16 };
        let palettes_rgba: Vec<u32> = (0..pal_count)
            .map(|i| {
                let [r, g, b] = vid.palette_rgb[i];
                u32::from_be_bytes([r, g, b, 0xFF])
            })
            .collect();

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from("Master GDC Text (80x25 JIS)"),
                enabled: vid.show_text && vid.master_gdc.display_enabled,
                width: PC98_MAX_WIDTH,
                height: h,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("Slave GDC 4-Plane (GRCG/EGC)"),
                enabled: vid.show_graphics
                    && vid.slave_gdc.display_enabled
                    && !vid.is_pegc_256_active(),
                width: PC98_MAX_WIDTH,
                height: 400,
            },
            VideoLayerInfo {
                id: 2,
                name: String::from("PC-9821 PEGC (256-Color)"),
                enabled: vid.show_pegc && vid.is_pegc_256_active(),
                width: PC98_MAX_WIDTH,
                height: h,
            },
        ];

        let cow = self.bus.storage.hdd_cow_stats();
        let jit = self.cpu.executor().jit_stats();
        let extra_registers = vec![
            RegisterEntry::new("MODE_FF1", u32::from(vid.mode_ff1), 8),
            RegisterEntry::new("ANALOG16", u32::from(vid.analog_16_mode), 8),
            RegisterEntry::new("GRCG_7C", u32::from(vid.grcg_mode), 8),
            RegisterEntry::new("EGC_EN", u32::from(vid.is_egc_active()), 8),
            RegisterEntry::new("EGC_OPE", u32::from(vid.egc.ope), 16),
            RegisterEntry::new("PEGC_256", u32::from(vid.is_pegc_256_active()), 8),
            RegisterEntry::new("SYNC_9A8", u32::from(vid.read_sync_9a8()), 8),
            RegisterEntry::new("A20", u32::from(self.bus.chipset.a20_enabled), 8),
            RegisterEntry::new("PIC_M_IMR", u32::from(self.bus.chipset.pic.master.imr), 8),
            RegisterEntry::new("PIC_S_IMR", u32::from(self.bus.chipset.pic.slave.imr), 8),
            RegisterEntry::new("OPN_ST0", u32::from(self.bus.audio.opn.read_status()), 8),
            RegisterEntry::new("PCM86_CNT", self.bus.audio.pcm86.count as u32, 16),
            RegisterEntry::new("CS4231_ST", u32::from(self.bus.audio.cs4231.status_reg), 8),
            RegisterEntry::new("COW_BLKS", cow.dirty_blocks, 32),
            RegisterEntry::new("JIT_COMP", jit.blocks_compiled as u32, 32),
            RegisterEntry::new("JIT_EXEC", jit.blocks_executed as u32, 32),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: 0,
            dot: 0,
            palettes_rgba,
            tile_atlas_width: 0,
            tile_atlas_height: 0,
            tile_atlas_rgba: Vec::new(),
            oam_summary: Vec::new(),
            layers,
            extra_registers,
        }
    }

    fn set_breakpoint(&mut self, _cpu_id: u8, addr: u32, kind: BreakpointKind) -> u32 {
        let id = self.next_bp_id;
        self.next_bp_id = self.next_bp_id.saturating_add(1);
        self.breakpoints.push(Breakpoint {
            id,
            cpu_id: 0,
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

fn slice_read(src: &[u8], off: usize, out: &mut [u8]) -> usize {
    if off >= src.len() {
        return 0;
    }
    let n = out.len().min(src.len() - off);
    out[..n].copy_from_slice(&src[off..off + n]);
    n
}

fn slice_write(dst: &mut [u8], off: usize, data: &[u8]) -> usize {
    if off >= dst.len() {
        return 0;
    }
    let n = data.len().min(dst.len() - off);
    dst[off..off + n].copy_from_slice(&data[..n]);
    n
}
