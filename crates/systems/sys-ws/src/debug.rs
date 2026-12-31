// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`WsMachine`]:
//! - NEC V30MZ 16-bit GPRs (`AX..DI`), `IP`, `FLAGS`, segment registers (`CS/DS/ES/SS`), and cycles
//! - Side-effect-free 16-bit disassembly via `wasmulator_cpu_x86::disassemble_at`
//! - 5 inspectable memory regions (`IRAM`, `CART_SRAM`, `PHYS_BUS`, `IEEPROM`, `IO`) aligned with
//!   `WsCheatDecoder` (`0 = IRAM`, `1 = CART_SRAM`)
//! - Live PPU (Screen 1/2, Sprites, Windows, Display Mode, TATE Orientation), Audio (4-ch + Hyper
//!   Voice), SoC DMA/IRQ/Timer, and Bandai 2001/2003 Mapper/RTC telemetry + breakpoints.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_x86::{disassemble_at, reg, seg, SegmentReg, X86Bus};

use crate::machine::WsMachine;
use crate::profile::{
    WS_COLOR_IEEPROM_BYTES, WS_COLOR_IRAM_BYTES, WS_DISPLAY_HEIGHT, WS_DISPLAY_WIDTH,
    WS_TATE_DISPLAY_HEIGHT, WS_TATE_DISPLAY_WIDTH,
};

/// Static inspectable Bandai WonderSwan / Color memory regions aligned with `WsCheatDecoder`
/// (`0 = IRAM`, `1 = CART_SRAM`), TUI, and Web Debugger.
pub static WS_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "IRAM",
        base_addr: 0x0000_0000,
        size: WS_COLOR_IRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "CART_SRAM",
        base_addr: 0x0001_0000,
        size: 0x0001_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "PHYS_BUS",
        base_addr: 0x0000_0000,
        size: 0x0010_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "IEEPROM",
        base_addr: 0x0000_0000,
        size: WS_COLOR_IEEPROM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "IO",
        base_addr: 0x0000_0000,
        size: 0x0100,
        writable: false,
    },
];

#[inline]
fn slice_read(src: &[u8], offset: usize, out: &mut [u8]) -> usize {
    if offset >= src.len() {
        return 0;
    }
    let n = out.len().min(src.len() - offset);
    out[..n].copy_from_slice(&src[offset..offset + n]);
    n
}

impl DebugInspector for WsMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let s = self.cpu.state();
        vec![
            RegisterEntry::new("AX", u32::from(s.reg16(reg::AX)), 16),
            RegisterEntry::new("CX", u32::from(s.reg16(reg::CX)), 16),
            RegisterEntry::new("DX", u32::from(s.reg16(reg::DX)), 16),
            RegisterEntry::new("BX", u32::from(s.reg16(reg::BX)), 16),
            RegisterEntry::new("SP", u32::from(s.reg16(reg::SP)), 16),
            RegisterEntry::new("BP", u32::from(s.reg16(reg::BP)), 16),
            RegisterEntry::new("SI", u32::from(s.reg16(reg::SI)), 16),
            RegisterEntry::new("DI", u32::from(s.reg16(reg::DI)), 16),
            RegisterEntry::new("IP", s.eip & 0xFFFF, 16),
            RegisterEntry::new("FLAGS", s.eflags & 0xFFFF, 16),
            RegisterEntry::new("CS", u32::from(s.segs[seg::CS].selector), 16),
            RegisterEntry::new("DS", u32::from(s.segs[seg::DS].selector), 16),
            RegisterEntry::new("ES", u32::from(s.segs[seg::ES].selector), 16),
            RegisterEntry::new("SS", u32::from(s.segs[seg::SS].selector), 16),
            RegisterEntry::new(
                "LIN_PC",
                (s.segs[seg::CS].base.wrapping_add(s.eip & 0xFFFF)) & 0x000F_FFFF,
                20,
            ),
            RegisterEntry::new("CYC", (s.cycles & 0xFFFF_FFFF) as u32, 32),
        ]
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        let s = self.cpu.state_mut();
        let v16 = value as u16;
        if name.eq_ignore_ascii_case("AX") {
            s.set_reg16(reg::AX, v16);
        } else if name.eq_ignore_ascii_case("CX") {
            s.set_reg16(reg::CX, v16);
        } else if name.eq_ignore_ascii_case("DX") {
            s.set_reg16(reg::DX, v16);
        } else if name.eq_ignore_ascii_case("BX") {
            s.set_reg16(reg::BX, v16);
        } else if name.eq_ignore_ascii_case("SP") {
            s.set_reg16(reg::SP, v16);
        } else if name.eq_ignore_ascii_case("BP") {
            s.set_reg16(reg::BP, v16);
        } else if name.eq_ignore_ascii_case("SI") {
            s.set_reg16(reg::SI, v16);
        } else if name.eq_ignore_ascii_case("DI") {
            s.set_reg16(reg::DI, v16);
        } else if name.eq_ignore_ascii_case("IP") || name.eq_ignore_ascii_case("EIP") {
            s.eip = u32::from(v16);
        } else if name.eq_ignore_ascii_case("FLAGS") || name.eq_ignore_ascii_case("EFLAGS") {
            s.eflags = s.normalize_eflags(u32::from(v16));
        } else if name.eq_ignore_ascii_case("CS") {
            s.segs[seg::CS] = SegmentReg::new_real_code(v16);
        } else if name.eq_ignore_ascii_case("DS") {
            s.segs[seg::DS] = SegmentReg::new_real(v16);
        } else if name.eq_ignore_ascii_case("ES") {
            s.segs[seg::ES] = SegmentReg::new_real(v16);
        } else if name.eq_ignore_ascii_case("SS") {
            s.segs[seg::SS] = SegmentReg::new_real(v16);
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
        let mut cur = addr & 0xFFFF;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(ins) = disassemble_at(s, &self.bus, cur) {
                let mut bytes = [0u8; 8];
                let byte_len = ins.len.min(8);
                for (i, slot) in bytes.iter_mut().take(usize::from(byte_len)).enumerate() {
                    let phys = (s.segs[seg::CS].base.wrapping_add((cur + i as u32) & 0xFFFF))
                        & 0x000F_FFFF;
                    *slot = self.bus.peek8(phys);
                }
                out.push(DisasmLine {
                    addr: cur,
                    bytes,
                    byte_len,
                    text: ins.format_text(),
                });
                cur = cur.wrapping_add(u32::from(ins.len.max(1))) & 0xFFFF;
            } else {
                let phys = (s.segs[seg::CS].base.wrapping_add(cur)) & 0x000F_FFFF;
                let b = self.bus.peek8(phys);
                let mut bytes = [0u8; 8];
                bytes[0] = b;
                out.push(DisasmLine {
                    addr: cur,
                    bytes,
                    byte_len: 1,
                    text: format!("db 0x{b:02X}"),
                });
                cur = cur.wrapping_add(1) & 0xFFFF;
            }
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        WS_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => slice_read(self.bus.iram.as_slice(), off, out),
            1 => slice_read(&self.bus.cart.sram, off, out),
            2 => {
                const BUS_LEN: usize = 0x0010_0000;
                if off >= BUS_LEN {
                    return 0;
                }
                let n = out.len().min(BUS_LEN - off);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    *dst = self.bus.peek8((off + i) as u32);
                }
                n
            }
            3 => slice_read(&self.bus.ieeprom.data, off, out),
            4 => {
                if off >= 0x100 {
                    return 0;
                }
                let n = out.len().min(0x100 - off);
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    let p = (off + i) as u8;
                    *dst = match p {
                        0x00..=0x3F => self.bus.ppu.io_read8(p, self.bus.model.is_color()),
                        0x60 => self.bus.sys_ctrl2,
                        0x64..=0x6B | 0x80..=0x95 => {
                            self.bus.apu.io_read8(p, self.bus.model.is_color())
                        }
                        0xA0 => self.bus.hw_flags,
                        0xA2 => self.bus.timer_ctrl,
                        0xB0 => self.bus.int_base,
                        0xB2 => self.bus.int_enable,
                        0xB4 => self.bus.effective_int_status(),
                        0xB5 => self.bus.read_keypad(),
                        0xBA => self.bus.ieeprom.read_data_lo(),
                        0xBB => self.bus.ieeprom.read_data_hi(),
                        0xBC => self.bus.ieeprom.read_cmd_lo(),
                        0xBD => self.bus.ieeprom.read_cmd_hi(),
                        0xBE => self.bus.ieeprom.read_status(),
                        0xBF | 0xC9 => 0x00,
                        0xC0 | 0xCF => self.bus.cart.rom_bank_linear,
                        0xC1 | 0xD0 => self.bus.cart.sram_bank as u8,
                        0xC2 | 0xD2 => self.bus.cart.rom_bank0 as u8,
                        0xC3 | 0xD4 => self.bus.cart.rom_bank1 as u8,
                        _ => 0x00,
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
                if off >= WS_COLOR_IRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(WS_COLOR_IRAM_BYTES - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write_iram_raw(off + i, b);
                }
                self.cpu.invalidate_all();
                n
            }
            1 => {
                if off >= self.bus.cart.sram.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.cart.sram.len() - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.cart.write_sram_direct(off + i, b);
                }
                n
            }
            2 => {
                const BUS_LEN: usize = 0x0010_0000;
                if off >= BUS_LEN {
                    return 0;
                }
                let n = data.len().min(BUS_LEN - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write8((off + i) as u32, b);
                }
                self.cpu.invalidate_all();
                n
            }
            3 => {
                if off >= self.bus.ieeprom.data.len() {
                    return 0;
                }
                let n = data.len().min(self.bus.ieeprom.data.len() - off);
                self.bus.ieeprom.data[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            _ => 0,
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

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let ppu = &self.bus.ppu;
        let apu = &self.bus.apu;
        let cart = &self.bus.cart;
        let vert = self.effective_vertical();
        let (w, h) = if vert {
            (WS_TATE_DISPLAY_WIDTH, WS_TATE_DISPLAY_HEIGHT)
        } else {
            (WS_DISPLAY_WIDTH, WS_DISPLAY_HEIGHT)
        };
        let color_mode = self.bus.model.is_color() && (self.bus.sys_ctrl2 & 0x80) != 0;

        let palettes_rgba: Vec<u32> = if color_mode {
            (0..256usize)
                .map(|i| {
                    let off = 0xFE00 + i * 2;
                    let rgb444 = u16::from_le_bytes([self.bus.iram[off], self.bus.iram[off + 1]]);
                    let rgba = crate::profile::rgb444_to_raw_rgba(rgb444);
                    u32::from_be_bytes(rgba)
                })
                .collect()
        } else {
            (0..8u8)
                .map(|shade_idx| {
                    let byte = ppu.shade_lut[usize::from(shade_idx >> 1)];
                    let s4 = if (shade_idx & 1) == 0 {
                        byte & 0x0F
                    } else {
                        (byte >> 4) & 0x0F
                    };
                    let rgba = self.config.mono_palette.shade16_rgba(s4);
                    u32::from_be_bytes(rgba)
                })
                .collect()
        };

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: format!(
                    "Screen 1 (scroll={},{}, map=${:04X})",
                    ppu.scr1_x,
                    ppu.scr1_y,
                    usize::from(ppu.map_base & 0x0F) << 11
                ),
                enabled: (ppu.disp_ctrl & 0x01) != 0,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 1,
                name: format!(
                    "Screen 2 (scroll={},{}, map=${:04X})",
                    ppu.scr2_x,
                    ppu.scr2_y,
                    usize::from((ppu.map_base >> 4) & 0x0F) << 11
                ),
                enabled: (ppu.disp_ctrl & 0x02) != 0,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 2,
                name: format!(
                    "Sprites (base=${:04X}, first={}, count={})",
                    usize::from(ppu.spr_base) << 9,
                    ppu.spr_first,
                    ppu.spr_count
                ),
                enabled: (ppu.disp_ctrl & 0x04) != 0,
                width: w,
                height: h,
            },
        ];

        let mut oam_summary = Vec::new();
        let spr_base = usize::from(ppu.spr_base & if color_mode { 0x3F } else { 0x1F }) << 9;
        let iram_mask = if color_mode { 0xFFFF } else { 0x3FFF };
        let show_cnt = usize::from(ppu.spr_count).min(16);
        for i in 0..show_cnt {
            let idx = (usize::from(ppu.spr_first) + i) & 0x7F;
            let addr = (spr_base + idx * 4) & iram_mask;
            let attr =
                u16::from_le_bytes([self.bus.iram[addr], self.bus.iram[(addr + 1) & iram_mask]]);
            let sy = self.bus.iram[(addr + 2) & iram_mask];
            let sx = self.bus.iram[(addr + 3) & iram_mask];
            oam_summary.push(format!(
                "SPR#{idx:02} ({sx:3},{sy:3}) tile={:03X} pal={} prio={}",
                attr & 0x1FF,
                8 + ((attr >> 9) & 7),
                (attr >> 13) & 1
            ));
        }

        let extra_registers = vec![
            RegisterEntry::new("DISP_CTRL", u32::from(ppu.disp_ctrl), 8),
            RegisterEntry::new("BACK_COL", u32::from(ppu.back_color), 8),
            RegisterEntry::new("LINE_CUR", u32::from(ppu.line_cur), 8),
            RegisterEntry::new("LINE_CMP", u32::from(ppu.line_cmp), 8),
            RegisterEntry::new("SYS_CTRL2", u32::from(self.bus.sys_ctrl2), 8),
            RegisterEntry::new("HW_FLAGS", u32::from(self.bus.hw_flags), 8),
            RegisterEntry::new("INT_BASE", u32::from(self.bus.int_base), 8),
            RegisterEntry::new("INT_EN", u32::from(self.bus.int_enable), 8),
            RegisterEntry::new("INT_ST", u32::from(self.bus.effective_int_status()), 8),
            RegisterEntry::new("SND_CTRL", u32::from(apu.snd_ctrl), 8),
            RegisterEntry::new("WAVE_BASE", u32::from(apu.wave_base), 8),
            RegisterEntry::new("NOISE_LFSR", u32::from(apu.noise_lfsr), 16),
            RegisterEntry::new("HYPER_CTRL", u32::from(apu.hyper_ctrl_lo), 8),
            RegisterEntry::new("SDMA_CTRL", u32::from(self.bus.sdma_ctrl), 8),
            RegisterEntry::new("BANK_LIN", u32::from(cart.rom_bank_linear), 8),
            RegisterEntry::new("BANK_ROM0", u32::from(cart.rom_bank0), 16),
            RegisterEntry::new("BANK_ROM1", u32::from(cart.rom_bank1), 16),
            RegisterEntry::new("BANK_SRAM", u32::from(cart.sram_bank), 16),
            RegisterEntry::new("TATE_VERT", u32::from(vert), 8),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: self.current_scanline,
            dot: self.line_cycle_accum as u16,
            palettes_rgba,
            tile_atlas_width: 0,
            tile_atlas_height: 0,
            tile_atlas_rgba: Vec::new(),
            oam_summary,
            layers,
            extra_registers,
        }
    }
}
