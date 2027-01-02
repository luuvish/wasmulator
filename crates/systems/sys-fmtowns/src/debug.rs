// SPDX-License-Identifier: MIT
//! Complete [`DebugInspector`] implementation for [`FmTownsMachine`]:
//! - 80386DX GPRs, EIP, EFLAGS, Segments, CR0–CR3, GDTR/IDTR/LDTR/TR, CPL, and 80387 x87 FPU
//! - 16/32-bit x86 disassembly via `wasmulator_cpu_x86::disassemble_at`
//! - 8 inspectable memory regions (`MAIN_RAM` Region 0 aligned 1:1 with `FmTownsCheatDecoder`,
//!   `VRAM`, `SPRITE_RAM`, `RF5C68_WAVE`, `CMOS_RAM`, `KANJI_ROM`, `SYS_BIOS`, `IO_PORTS`)
//! - Dual-Layer CRTC Page 0/Page 1 & 1024-Sprite snapshot + YM2612/RF5C68/CD-DA + CoW + JIT telemetry.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_x86::{disassemble_at, reg, seg, X86Bus};
use wasmulator_sound_rf5c68::RF5C68_WAVE_RAM_SIZE;

use crate::hle_bios::HLE_SYS_ROM_BYTES;
use crate::machine::FmTownsMachine;
use crate::profile::{FMTOWNS_CMOS_BYTES, FMTOWNS_RAM_MAX_MB};
use crate::video::{PageDepth, SPRITE_RAM_BYTES, VRAM_BYTES};

/// Static inspectable Fujitsu FM Towns memory regions aligned with `FmTownsCheatDecoder` (Region 0).
pub static FMTOWNS_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "MAIN_RAM",
        base_addr: 0x0000_0000,
        size: (FMTOWNS_RAM_MAX_MB as u32) * 1024 * 1024,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "VRAM",
        base_addr: 0x8000_0000,
        size: VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "SPRITE_RAM",
        base_addr: 0x8100_0000,
        size: SPRITE_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "RF5C68_WAVE",
        base_addr: 0xC220_0000,
        size: RF5C68_WAVE_RAM_SIZE as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "CMOS_RAM",
        base_addr: 0xC214_0000,
        size: FMTOWNS_CMOS_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "KANJI_ROM",
        base_addr: 0xC210_0000,
        size: 256 * 1024,
        writable: false,
    },
    MemoryRegionDesc {
        id: 6,
        name: "SYS_BIOS",
        base_addr: 0xFFFC_0000,
        size: HLE_SYS_ROM_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 7,
        name: "IO_PORTS",
        base_addr: 0x0000_0000,
        size: 0x10000,
        writable: false,
    },
];

impl DebugInspector for FmTownsMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let s = &self.cpu;
        let v = &self.bus.video;
        let a = &self.bus.audio;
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
            RegisterEntry::new("CRTC_CR0", u32::from(v.crtc_regs[28]), 16),
            RegisterEntry::new("CRTC_ZOOM", u32::from(v.crtc_regs[27]), 16),
            RegisterEntry::new("SPR_DRAWN", u32::from(v.sprites_rendered_last), 16),
            RegisterEntry::new("YM2612_ST", u32::from(a.ym2612.read_status()), 8),
            RegisterEntry::new("RF5C68_ON", u32::from(a.rf5c68.active_channel_mask()), 8),
            RegisterEntry::new("CYC", (s.cycles & 0xFFFF_FFFF) as u32, 32),
        ]
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        let s = &mut self.cpu;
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
        self.invalidate_all_executors();
        true
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let s = &self.cpu;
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
        FMTOWNS_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => slice_read(&self.bus.ram, off, out),
            1 => slice_read(&self.bus.video.vram, off, out),
            2 => slice_read(&self.bus.video.sprite_ram, off, out),
            3 => slice_read(self.bus.audio.rf5c68.wave_ram(), off, out),
            4 => slice_read(&self.bus.chipset.cmos_ram, off, out),
            5 => {
                let max_len = 256 * 1024usize;
                if off >= max_len {
                    return 0;
                }
                let n = out.len().min(max_len - off);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    *dst = self.bus.video.read_font16_rom(off + i);
                }
                n
            }
            6 => {
                let rom: &[u8] = self.bus.byo_sys.as_deref().unwrap_or(&self.bus.hle_sys_rom);
                slice_read(rom, off, out)
            }
            7 => {
                if off >= 0x10000 {
                    return 0;
                }
                let n = out.len().min(0x10000 - off);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    let port = (off + i) as u16;
                    *dst = match port {
                        0x0000 => self.bus.chipset.pic.master.read_cmd(),
                        0x0002 => self.bus.chipset.pic.master.read_data(),
                        0x0010 => self.bus.chipset.pic.slave.read_cmd(),
                        0x0012 => self.bus.chipset.pic.slave.read_data(),
                        0x0030 => (self.config.profile.machine_id_word() & 0xFF) as u8,
                        0x0031 => (self.config.profile.machine_id_word() >> 8) as u8,
                        0x0440..=0x045A | 0xFD90..=0xFD96 => self.bus.video.read_io(port),
                        0x04D0 => self.bus.chipset.gameport.read_port1(),
                        0x04D2 => self.bus.chipset.gameport.read_port2(),
                        0x04D8..=0x04FF => self.bus.audio.read_io(port),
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
        match region_id {
            0 => {
                if off >= self.bus.ram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.ram.len() - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write_ram_byte((off + i) as u32, b);
                }
                if n > 0 {
                    self.invalidate_all_executors();
                }
                n
            }
            1 => {
                let n = slice_write(&mut self.bus.video.vram, off, data);
                if n > 0 {
                    self.bus.vram_touched = true;
                }
                n
            }
            2 => {
                let n = slice_write(&mut self.bus.video.sprite_ram, off, data);
                if n > 0 {
                    self.bus.sprite_ram_touched = true;
                }
                n
            }
            3 => slice_write(self.bus.audio.rf5c68.wave_ram_mut(), off, data),
            4 => {
                let n = slice_write(&mut self.bus.chipset.cmos_ram, off, data);
                if n > 0 {
                    self.bus.chipset.cmos_dirty = true;
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let v = &self.bus.video;
        let a = &self.bus.audio;
        let p0_depth = PageDepth::from_bits(v.crtc_regs[28] >> 2);
        let p1_depth = PageDepth::from_bits(v.crtc_regs[28] >> 4);
        let zoom = v.crtc_regs[27];
        let cow = self.bus.storage.scsi.cow_stats();

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: format!("CRTC Page 0 ({p0_depth:?})"),
                enabled: v.show_page0 && (v.vout_regs[0] & 0x05) != 0,
                width: v.active_width,
                height: v.active_height,
            },
            VideoLayerInfo {
                id: 1,
                name: format!("CRTC Page 1 ({p1_depth:?})"),
                enabled: v.show_page1 && (v.vout_regs[0] & 0x0A) != 0,
                width: v.active_width,
                height: v.active_height,
            },
            VideoLayerInfo {
                id: 2,
                name: format!("1024-Sprites (drawn={})", v.sprites_rendered_last),
                enabled: v.show_sprites && (v.sprite_regs[1] & 0x80) != 0,
                width: 256,
                height: 256,
            },
        ];

        let palettes_rgba: Vec<u32> = v
            .palette_rgb
            .iter()
            .map(|&[r, g, b]| u32::from_be_bytes([r, g, b, 0xFF]))
            .collect();

        let extra_registers = vec![
            RegisterEntry::new("CRTC_W", u32::from(v.active_width), 16),
            RegisterEntry::new("CRTC_H", u32::from(v.active_height), 16),
            RegisterEntry::new("ZOOM_REG", u32::from(zoom), 16),
            RegisterEntry::new("VOUT0", u32::from(v.vout_regs[0]), 8),
            RegisterEntry::new("SPR_BUSY", v.sprite_busy_cycles, 32),
            RegisterEntry::new("RF5C68_CH", u32::from(a.rf5c68.active_channel_mask()), 8),
            RegisterEntry::new("YM2612_IRQ", u32::from(a.ym2612.irq_pending()), 8),
            RegisterEntry::new("CDDA_PLAY", u32::from(self.bus.storage.cdc.cdda_playing), 8),
            RegisterEntry::new("COW_BLKS", cow.dirty_blocks, 32),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: v.scanline,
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
        self.next_bp_id = self.next_bp_id.wrapping_add(1).max(1);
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

#[inline]
fn slice_read(src: &[u8], off: usize, out: &mut [u8]) -> usize {
    if off >= src.len() {
        return 0;
    }
    let n = out.len().min(src.len() - off);
    out[..n].copy_from_slice(&src[off..off + n]);
    n
}

#[inline]
fn slice_write(dst: &mut [u8], off: usize, data: &[u8]) -> usize {
    if off >= dst.len() {
        return 0;
    }
    let n = data.len().min(dst.len() - off);
    dst[off..off + n].copy_from_slice(&data[..n]);
    n
}
