// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`DosMachine`]:
//! - 8086/286/386DX + 80387 x87 FPU registers, segments, CR0..CR3, GDTR/IDTR/LDTR/TR
//! - 16/32-bit x86 disassembly via `wasmulator_cpu_x86::disassemble_at`
//! - 6 inspectable memory regions (`MAIN_RAM` Region 0 aligned with `DosCheatDecoder`, `VRAM`,
//!   `CONV_RAM`, `EXT_RAM`, `PHYS_BUS`, `IO`)
//! - Video / VGA / CGA / VBE / OPL3 / SB16 / CoW HDD / Stage 2 JIT telemetry snapshot.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_x86::{disassemble_at, reg, seg, X86Bus};

use crate::machine::DosMachine;
use crate::profile::DOS_CONV_RAM_BYTES;
use crate::video::{vbe_reg, DOS_VRAM_BYTES};

/// Static inspectable IBM PC / MS-DOS memory regions (`id = 0` = Main RAM matching `DosCheatDecoder`).
pub static DOS_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "MAIN_RAM",
        base_addr: 0x0000_0000,
        size: 64 * 1024 * 1024,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "VRAM",
        base_addr: 0x000A_0000,
        size: DOS_VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "CONV_RAM",
        base_addr: 0x0000_0000,
        size: DOS_CONV_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "EXT_RAM",
        base_addr: 0x0010_0000,
        size: 63 * 1024 * 1024,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "PHYS_BUS",
        base_addr: 0x0000_0000,
        size: 64 * 1024 * 1024,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "IO",
        base_addr: 0x0000_0000,
        size: 0x10000,
        writable: false,
    },
];

impl DebugInspector for DosMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let s = &self.cpu_state;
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
        let s = &mut self.cpu_state;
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
        self.invalidate_all_caches();
        true
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let s = &self.cpu_state;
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
        DOS_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 | 4 => {
                // Region 0 (MAIN_RAM) & 4 (PHYS_BUS): physical 0..64 MiB
                let max_len = 0x0400_0000usize;
                if off >= max_len {
                    return 0;
                }
                let n = out.len().min(max_len - off);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    *dst = self.bus.peek8((off + i) as u32);
                }
                n
            }
            1 => slice_read(&self.bus.video.vram, off, out),
            2 => slice_read(&self.bus.conv_ram, off, out),
            3 => slice_read(&self.bus.ext_ram, off, out),
            5 => {
                if off >= 0x10000 {
                    return 0;
                }
                let n = out.len().min(0x10000 - off);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    *dst = match (off + i) as u16 {
                        0x20 => self.bus.chipset.pic.master.read_cmd(),
                        0x21 => self.bus.chipset.pic.master.read_data(),
                        0x64 => self.bus.chipset.kbd.read_status(),
                        0x92 => self.bus.chipset.read_port_92(),
                        0xA0 => self.bus.chipset.pic.slave.read_cmd(),
                        0xA1 => self.bus.chipset.pic.slave.read_data(),
                        0x201 => self.bus.chipset.gameport.read(),
                        0x220 | 0x388 => self.bus.audio.opl.read_status(),
                        0x3C4 => self.bus.video.seq_idx,
                        0x3CE => self.bus.video.gc_idx,
                        0x3D4 => self.bus.video.crtc_idx,
                        0x3D8 => self.bus.video.cga_mode_ctrl,
                        0x3D9 => self.bus.video.cga_color_sel,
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
            0 | 4 => {
                let max_len = 0x0400_0000usize;
                if off >= max_len {
                    return 0;
                }
                let n = data.len().min(max_len - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write8((off + i) as u32, b);
                }
                n
            }
            1 => {
                let n = slice_write(&mut self.bus.video.vram, off, data);
                if n > 0 {
                    self.bus.video.vram_touched = u64::MAX;
                }
                n
            }
            2 => {
                let n = slice_write(&mut self.bus.conv_ram, off, data);
                if n > 0 {
                    let start_page = off & !4095;
                    let end_page = (off + n - 1) & !4095;
                    let mut a = start_page;
                    while a <= end_page {
                        self.bus.mark_phys_page_dirty(a as u32);
                        a += 4096;
                    }
                }
                n
            }
            3 => {
                let n = slice_write(&mut self.bus.ext_ram, off, data);
                if n > 0 {
                    let start_page = off & !4095;
                    let end_page = (off + n - 1) & !4095;
                    let mut a = start_page;
                    while a <= end_page {
                        self.bus.mark_ext_chunk_touched(a);
                        self.bus.mark_phys_page_dirty((0x0010_0000 + a) as u32);
                        a += 4096;
                    }
                }
                n
            }
            _ => 0,
        };
        if written > 0 {
            self.invalidate_all_caches();
        }
        written
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let vid = &self.bus.video;
        let palettes_rgba: Vec<u32> = vid
            .dac_rgba
            .iter()
            .map(|&[r, g, b, a]| u32::from_be_bytes([r, g, b, a]))
            .collect();

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: format!("Active {:?}", vid.resolved_mode()),
                enabled: true,
                width: vid.active_width,
                height: vid.active_height,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("SVGA VESA VBE 2.0 LFB"),
                enabled: vid.is_vbe_enabled(),
                width: vid.vbe_regs[vbe_reg::XRES],
                height: vid.vbe_regs[vbe_reg::YRES],
            },
        ];

        let cow = self.bus.storage.hdd_cow_stats();
        let extra_registers = vec![
            RegisterEntry::new("BIOS_MODE", u32::from(vid.bios_mode), 8),
            RegisterEntry::new("VBE_MODE", u32::from(vid.vbe_mode), 16),
            RegisterEntry::new("CGA_CTRL", u32::from(vid.cga_mode_ctrl), 8),
            RegisterEntry::new("CGA_COMP", u32::from(vid.cga_composite), 8),
            RegisterEntry::new("SR02_MASK", u32::from(vid.seq_regs[2]), 8),
            RegisterEntry::new("SR04_MEM", u32::from(vid.seq_regs[4]), 8),
            RegisterEntry::new("GR05_MODE", u32::from(vid.gc_regs[5]), 8),
            RegisterEntry::new("CR18_SPLIT", u32::from(vid.crtc_regs[0x18]), 8),
            RegisterEntry::new("AR13_PAN", u32::from(vid.attr_regs[0x13]), 8),
            RegisterEntry::new("A20", u32::from(self.bus.chipset.a20_enabled), 8),
            RegisterEntry::new("PIC_M_IMR", u32::from(self.bus.chipset.pic.master.imr), 8),
            RegisterEntry::new("PIC_S_IMR", u32::from(self.bus.chipset.pic.slave.imr), 8),
            RegisterEntry::new("OPL_ST", u32::from(self.bus.audio.opl.read_status()), 8),
            RegisterEntry::new("SB16_RATE", self.bus.audio.sb16.sample_rate_hz, 32),
            RegisterEntry::new("DPMI_ACT", u32::from(self.bus.dos.dpmi_active), 8),
            RegisterEntry::new("COW_BLKS", cow.dirty_blocks, 32),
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
