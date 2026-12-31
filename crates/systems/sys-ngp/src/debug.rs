// SPDX-License-Identifier: MIT
//! Dual-CPU [`DebugInspector`] implementation for [`NgpMachine`]:
//! - `cpu_id = 0`: Toshiba TLCS-900/H (TMP95C061) registers, 4 banks (`RFP`), `SR`/`IFF`/`INTNEST`,
//!   clock gear, and 24-bit disassembler.
//! - `cpu_id = 1`: Zilog Z80A sound CPU registers, shadows, `IM`/`IFF1`/`IFF2`, and 16-bit disassembler.
//! - 8 inspectable memory regions (`0 = MAIN_RAM` & `1 = Z80_RAM` aligned 1:1 with `NgpCheatDecoder`
//!   and Web RAM Search, plus `BUS_24BIT`, `PPU_VRAM`, `CHAR_RAM`, `PALETTES`, `CART_CS0`, `CART_CS1`).
//! - Structured [`VideoDebugSnapshot`] exposing K1GE/K2GE Plane 1/2/Sprite/Window/Palette state,
//!   512-tile atlas, T6W28 + Dual DAC audio telemetry, and Toshiba/AMD Flash sector telemetry.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_tlcs900h::{
    disassemble_at as disassemble_tlcs900h, CpuTlcs900h, Tlcs900hBus, ADDR_MASK,
};
use wasmulator_cpu_z80::{disassemble_at as disassemble_z80, CpuZ80, InterruptMode};

use crate::bus::Z80PeekBus;
use crate::machine::NgpMachine;
use crate::ppu::{K2GE_CHAR_RAM_BYTES, K2GE_PALETTE_RAM_BYTES};
use crate::profile::{
    NGP_DISPLAY_HEIGHT, NGP_DISPLAY_WIDTH, NGP_MAIN_RAM_BYTES, NGP_MAX_CHIP_BYTES,
    NGP_Z80_RAM_BYTES,
};

/// Static inspectable Neo Geo Pocket / Color memory regions:
/// - `region_id = 0`: `MAIN_RAM` (`12 KiB` at `$004000`, matching `NGP_CHEAT_REGION_MAIN_RAM`)
/// - `region_id = 1`: `Z80_RAM` (`4 KiB` at `$007000`, matching `NGP_CHEAT_REGION_Z80_RAM`)
pub static NGP_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "MAIN_RAM",
        base_addr: 0x0000_4000,
        size: NGP_MAIN_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "Z80_RAM",
        base_addr: 0x0000_7000,
        size: NGP_Z80_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "BUS_24BIT",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "PPU_VRAM",
        base_addr: 0x0000_8000,
        size: 0x4000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "CHAR_RAM",
        base_addr: 0x0000_A000,
        size: K2GE_CHAR_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "PALETTES",
        base_addr: 0x0000_8200,
        size: K2GE_PALETTE_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "CART_CS0",
        base_addr: 0x0020_0000,
        size: NGP_MAX_CHIP_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 7,
        name: "CART_CS1",
        base_addr: 0x0080_0000,
        size: NGP_MAX_CHIP_BYTES as u32,
        writable: false,
    },
];

fn read_tlcs_regs(cpu: &CpuTlcs900h) -> Vec<RegisterEntry> {
    vec![
        RegisterEntry::new("PC", cpu.pc(), 24),
        RegisterEntry::new("SR", u32::from(cpu.sr()), 16),
        RegisterEntry::new("RFP", u32::from(cpu.rfp()), 8),
        RegisterEntry::new("IFF", u32::from(cpu.iff()), 8),
        RegisterEntry::new("F'", u32::from(cpu.f_alt), 8),
        RegisterEntry::new("INTNEST", u32::from(cpu.intnest), 16),
        RegisterEntry::new("CLKGEAR", u32::from(cpu.clock_gear().to_bits()), 8),
        RegisterEntry::new("XWA", cpu.xwa(), 32),
        RegisterEntry::new("XBC", cpu.xbc(), 32),
        RegisterEntry::new("XDE", cpu.xde(), 32),
        RegisterEntry::new("XHL", cpu.xhl(), 32),
        RegisterEntry::new("XIX", cpu.xix(), 32),
        RegisterEntry::new("XIY", cpu.xiy(), 32),
        RegisterEntry::new("XIZ", cpu.xiz(), 32),
        RegisterEntry::new("XSP", cpu.xsp(), 32),
        RegisterEntry::new("XWA0", cpu.regs.banks[0][0], 32),
        RegisterEntry::new("XBC0", cpu.regs.banks[0][1], 32),
        RegisterEntry::new("XDE0", cpu.regs.banks[0][2], 32),
        RegisterEntry::new("XHL0", cpu.regs.banks[0][3], 32),
        RegisterEntry::new("XWA3", cpu.regs.banks[3][0], 32),
        RegisterEntry::new("XBC3", cpu.regs.banks[3][1], 32),
        RegisterEntry::new("XDE3", cpu.regs.banks[3][2], 32),
        RegisterEntry::new("XHL3", cpu.regs.banks[3][3], 32),
        RegisterEntry::new("CYC", (cpu.total_cycles & 0xFFFF_FFFF) as u32, 32),
    ]
}

fn read_z80_regs(cpu: &CpuZ80, enabled: bool) -> Vec<RegisterEntry> {
    vec![
        RegisterEntry::new("AF", u32::from(cpu.af()), 16),
        RegisterEntry::new("BC", u32::from(cpu.bc()), 16),
        RegisterEntry::new("DE", u32::from(cpu.de()), 16),
        RegisterEntry::new("HL", u32::from(cpu.hl()), 16),
        RegisterEntry::new("IX", u32::from(cpu.ix), 16),
        RegisterEntry::new("IY", u32::from(cpu.iy), 16),
        RegisterEntry::new("SP", u32::from(cpu.sp), 16),
        RegisterEntry::new("PC", u32::from(cpu.pc), 16),
        RegisterEntry::new("AF'", u32::from(cpu.af_), 16),
        RegisterEntry::new("BC'", u32::from(cpu.bc_), 16),
        RegisterEntry::new("DE'", u32::from(cpu.de_), 16),
        RegisterEntry::new("HL'", u32::from(cpu.hl_), 16),
        RegisterEntry::new("I", u32::from(cpu.i), 8),
        RegisterEntry::new("R", u32::from(cpu.r), 8),
        RegisterEntry::new("IM", u32::from(cpu.im.as_u8()), 8),
        RegisterEntry::new("IFF1", u32::from(cpu.iff1), 8),
        RegisterEntry::new("IFF2", u32::from(cpu.iff2), 8),
        RegisterEntry::new("WZ", u32::from(cpu.wz), 16),
        RegisterEntry::new("EN", u32::from(enabled), 8),
        RegisterEntry::new("CYC", (cpu.cycles & 0xFFFF_FFFF) as u32, 32),
    ]
}

fn write_tlcs_reg(cpu: &mut CpuTlcs900h, name: &str, value: u32) -> bool {
    if name.eq_ignore_ascii_case("PC") {
        cpu.set_pc(value);
    } else if name.eq_ignore_ascii_case("SR") {
        cpu.set_sr(value as u16);
    } else if name.eq_ignore_ascii_case("RFP") {
        cpu.set_rfp(value as u8);
    } else if name.eq_ignore_ascii_case("IFF") {
        cpu.set_iff(value as u8);
    } else if name.eq_ignore_ascii_case("XWA") {
        cpu.set_xwa(value);
    } else if name.eq_ignore_ascii_case("XBC") {
        cpu.set_xbc(value);
    } else if name.eq_ignore_ascii_case("XDE") {
        cpu.set_xde(value);
    } else if name.eq_ignore_ascii_case("XHL") {
        cpu.set_xhl(value);
    } else if name.eq_ignore_ascii_case("XIX") {
        cpu.set_xix(value);
    } else if name.eq_ignore_ascii_case("XIY") {
        cpu.set_xiy(value);
    } else if name.eq_ignore_ascii_case("XIZ") {
        cpu.set_xiz(value);
    } else if name.eq_ignore_ascii_case("XSP") || name.eq_ignore_ascii_case("SP") {
        cpu.set_xsp(value);
    } else if name.eq_ignore_ascii_case("WA") {
        cpu.set_wa(value as u16);
    } else if name.eq_ignore_ascii_case("BC") {
        cpu.set_bc(value as u16);
    } else if name.eq_ignore_ascii_case("DE") {
        cpu.set_de(value as u16);
    } else if name.eq_ignore_ascii_case("HL") {
        cpu.set_hl(value as u16);
    } else if name.eq_ignore_ascii_case("A") {
        cpu.set_a(value as u8);
    } else if name.eq_ignore_ascii_case("W") {
        cpu.set_w(value as u8);
    } else {
        return false;
    }
    true
}

fn write_z80_reg(cpu: &mut CpuZ80, name: &str, value: u32) -> bool {
    let v16 = (value & 0xFFFF) as u16;
    let v8 = (value & 0xFF) as u8;
    if name.eq_ignore_ascii_case("AF") {
        cpu.set_af(v16);
    } else if name.eq_ignore_ascii_case("BC") {
        cpu.set_bc(v16);
    } else if name.eq_ignore_ascii_case("DE") {
        cpu.set_de(v16);
    } else if name.eq_ignore_ascii_case("HL") {
        cpu.set_hl(v16);
    } else if name.eq_ignore_ascii_case("IX") {
        cpu.ix = v16;
    } else if name.eq_ignore_ascii_case("IY") {
        cpu.iy = v16;
    } else if name.eq_ignore_ascii_case("SP") {
        cpu.sp = v16;
    } else if name.eq_ignore_ascii_case("PC") {
        cpu.pc = v16;
    } else if name.eq_ignore_ascii_case("AF'") {
        cpu.af_ = v16;
    } else if name.eq_ignore_ascii_case("BC'") {
        cpu.bc_ = v16;
    } else if name.eq_ignore_ascii_case("DE'") {
        cpu.de_ = v16;
    } else if name.eq_ignore_ascii_case("HL'") {
        cpu.hl_ = v16;
    } else if name.eq_ignore_ascii_case("WZ") {
        cpu.wz = v16;
    } else if name.eq_ignore_ascii_case("I") {
        cpu.i = v8;
    } else if name.eq_ignore_ascii_case("R") {
        cpu.r = v8;
    } else if name.eq_ignore_ascii_case("IM") {
        cpu.im = InterruptMode::from_u8(v8);
    } else if name.eq_ignore_ascii_case("IFF1") {
        cpu.iff1 = v8 != 0;
    } else if name.eq_ignore_ascii_case("IFF2") {
        cpu.iff2 = v8 != 0;
    } else {
        return false;
    }
    true
}

impl DebugInspector for NgpMachine {
    fn cpu_count(&self) -> u8 {
        2
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            0 => read_tlcs_regs(&self.cpu),
            1 => read_z80_regs(&self.z80, self.bus.z80_enabled),
            _ => Vec::new(),
        }
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        match cpu_id {
            0 => write_tlcs_reg(&mut self.cpu, name, value),
            1 => write_z80_reg(&mut self.z80, name, value),
            _ => false,
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        let mut out = Vec::with_capacity(count);
        match cpu_id {
            0 => {
                let mut cur = addr & ADDR_MASK;
                for _ in 0..count {
                    let ins = disassemble_tlcs900h(&self.bus, cur);
                    let mut bytes = [0u8; 8];
                    let copy_len = usize::from(ins.len).min(8);
                    bytes[..copy_len].copy_from_slice(&ins.bytes[..copy_len]);
                    out.push(DisasmLine {
                        addr: cur,
                        bytes,
                        byte_len: copy_len as u8,
                        text: ins.format_text(),
                    });
                    cur = cur.wrapping_add(u32::from(ins.len.max(1))) & ADDR_MASK;
                }
            }
            1 => {
                let peek = Z80PeekBus { bus: &self.bus };
                let mut cur = (addr & 0xFFFF) as u16;
                for _ in 0..count {
                    let ins = disassemble_z80(&peek, cur);
                    let mut bytes = [0u8; 8];
                    bytes[0..4].copy_from_slice(&ins.bytes);
                    out.push(DisasmLine {
                        addr: u32::from(cur),
                        bytes,
                        byte_len: ins.len,
                        text: ins.format_text(),
                    });
                    cur = cur.wrapping_add(u16::from(ins.len.max(1)));
                }
            }
            _ => {}
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        NGP_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        match region_id {
            0 => {
                let start = offset as usize;
                if start >= NGP_MAIN_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(NGP_MAIN_RAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.main_ram[start..start + n]);
                n
            }
            1 => {
                let start = offset as usize;
                if start >= NGP_Z80_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(NGP_Z80_RAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.z80_ram[start..start + n]);
                n
            }
            2 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = self.bus.peek8(offset.wrapping_add(i as u32) & ADDR_MASK);
                }
                out.len()
            }
            3 => {
                let start = offset as usize;
                if start >= 0x4000 {
                    return 0;
                }
                let n = out.len().min(0x4000 - start);
                for (i, slot) in out[..n].iter_mut().enumerate() {
                    *slot = self.bus.ppu.read8((start + i) as u16);
                }
                n
            }
            4 => {
                let start = offset as usize;
                if start >= K2GE_CHAR_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(K2GE_CHAR_RAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.ppu.char_ram[start..start + n]);
                n
            }
            5 => {
                let start = offset as usize;
                if start >= K2GE_PALETTE_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(K2GE_PALETTE_RAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.ppu.palette_ram[start..start + n]);
                n
            }
            6 => {
                let start = offset as usize;
                if start >= NGP_MAX_CHIP_BYTES {
                    return 0;
                }
                let n = out.len().min(NGP_MAX_CHIP_BYTES - start);
                for (i, slot) in out[..n].iter_mut().enumerate() {
                    *slot = self.bus.cart.peek_cs0((start + i) as u32);
                }
                n
            }
            7 => {
                let start = offset as usize;
                if start >= NGP_MAX_CHIP_BYTES {
                    return 0;
                }
                let n = out.len().min(NGP_MAX_CHIP_BYTES - start);
                for (i, slot) in out[..n].iter_mut().enumerate() {
                    *slot = self.bus.cart.peek_cs1((start + i) as u32);
                }
                n
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        match region_id {
            0 => {
                let start = offset as usize;
                if start >= NGP_MAIN_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(NGP_MAIN_RAM_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    self.bus.main_ram[pos] = b;
                    self.bus.dirty_pages.mark_dirty(pos >> 12);
                }
                n
            }
            1 => {
                let start = offset as usize;
                if start >= NGP_Z80_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(NGP_Z80_RAM_BYTES - start);
                self.bus.z80_ram[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            2 => {
                for (i, &b) in data.iter().enumerate() {
                    self.bus
                        .write8(offset.wrapping_add(i as u32) & ADDR_MASK, b);
                }
                data.len()
            }
            3 => {
                let start = offset as usize;
                if start >= 0x4000 {
                    return 0;
                }
                let n = data.len().min(0x4000 - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    self.bus.ppu.write8((start + i) as u16, b);
                }
                n
            }
            4 => {
                let start = offset as usize;
                if start >= K2GE_CHAR_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(K2GE_CHAR_RAM_BYTES - start);
                self.bus.ppu.char_ram[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            5 => {
                let start = offset as usize;
                if start >= K2GE_PALETTE_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(K2GE_PALETTE_RAM_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    self.bus.ppu.write8(0x0200 + ((start + i) as u16), b);
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let ppu = &self.bus.ppu;
        let psg = &self.bus.audio.t6w28;

        let mut palettes_rgba = Vec::with_capacity(256);
        for idx in 0..256 {
            let rgb444 = ppu.read_palette_rgb444(idx);
            let rgba = if ppu.lcd_color_correction {
                crate::ppu::rgb444_to_corrected_rgba(rgb444)
            } else {
                crate::ppu::rgb444_to_raw_rgba(rgb444)
            };
            palettes_rgba.push(u32::from_be_bytes(rgba));
        }

        let mut oam_summary = Vec::new();
        let mut chain_x = 0u8;
        let mut chain_y = 0u8;
        for i in 0..64usize {
            let base = i * 4;
            let tile_lo = ppu.sprite_ram[base];
            let flags = ppu.sprite_ram[base + 1];
            let rx = ppu.sprite_ram[base + 2];
            let ry = ppu.sprite_ram[base + 3];
            chain_x = if (flags & 0x04) != 0 {
                chain_x.wrapping_add(rx)
            } else {
                rx
            };
            chain_y = if (flags & 0x02) != 0 {
                chain_y.wrapping_add(ry)
            } else {
                ry
            };
            let prio = (flags >> 3) & 0x03;
            if prio != 0 {
                let tile = u16::from(tile_lo) | (u16::from(flags & 1) << 8);
                let pal = ppu.sprite_color_ram[i] & 0x0F;
                oam_summary.push(format!(
                    "#{i:02} tile={tile:03X} x={} y={} pr={prio} pal={pal} chain={}{}",
                    chain_x.wrapping_add(ppu.po_h),
                    chain_y.wrapping_add(ppu.po_v),
                    if (flags & 0x04) != 0 { 'H' } else { '-' },
                    if (flags & 0x02) != 0 { 'V' } else { '-' },
                ));
            }
        }

        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from("Plane 1 (32x32)"),
                enabled: true,
                width: 256,
                height: 256,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("Plane 2 (32x32)"),
                enabled: true,
                width: 256,
                height: 256,
            },
            VideoLayerInfo {
                id: 2,
                name: String::from("Sprites (64 x 8x8)"),
                enabled: true,
                width: NGP_DISPLAY_WIDTH,
                height: NGP_DISPLAY_HEIGHT,
            },
            VideoLayerInfo {
                id: 3,
                name: String::from("Clipping Window"),
                enabled: true,
                width: u16::from(ppu.wsi_h),
                height: u16::from(ppu.wsi_v),
            },
        ];

        let extra_registers = vec![
            RegisterEntry::new("PPU_IRQ", u32::from(ppu.irq_ctrl), 8),
            RegisterEntry::new("PPU_STAT", u32::from(ppu.status), 8),
            RegisterEntry::new("PPU_MODE", u32::from(ppu.k2ge_mode), 8),
            RegisterEntry::new("PPU_PRIO", u32::from(ppu.plane_prio), 8),
            RegisterEntry::new(
                "P1_SCRL",
                (u32::from(ppu.s1_y) << 8) | u32::from(ppu.s1_x),
                16,
            ),
            RegisterEntry::new(
                "P2_SCRL",
                (u32::from(ppu.s2_y) << 8) | u32::from(ppu.s2_x),
                16,
            ),
            RegisterEntry::new(
                "WIN_ORG",
                (u32::from(ppu.wba_v) << 8) | u32::from(ppu.wba_h),
                16,
            ),
            RegisterEntry::new(
                "WIN_SIZ",
                (u32::from(ppu.wsi_v) << 8) | u32::from(ppu.wsi_h),
                16,
            ),
            RegisterEntry::new("T6W_T0", u32::from(psg.tone_period(0)), 16),
            RegisterEntry::new("T6W_T1", u32::from(psg.tone_period(1)), 16),
            RegisterEntry::new("T6W_T2", u32::from(psg.tone_period(2)), 16),
            RegisterEntry::new("T6W_NOISE", u32::from(psg.noise_control()), 8),
            RegisterEntry::new(
                "T6W_VOLL",
                u32::from(psg.volume_left(0))
                    | (u32::from(psg.volume_left(1)) << 4)
                    | (u32::from(psg.volume_left(2)) << 8)
                    | (u32::from(psg.volume_left(3)) << 12),
                16,
            ),
            RegisterEntry::new(
                "T6W_VOLR",
                u32::from(psg.volume_right(0))
                    | (u32::from(psg.volume_right(1)) << 4)
                    | (u32::from(psg.volume_right(2)) << 8)
                    | (u32::from(psg.volume_right(3)) << 12),
                16,
            ),
            RegisterEntry::new(
                "DAC_LR",
                (u32::from(self.bus.audio.dac_left) << 8) | u32::from(self.bus.audio.dac_right),
                16,
            ),
            RegisterEntry::new("Z80_COMM", u32::from(self.bus.comm_byte), 8),
            RegisterEntry::new("FLASH_CS0_ST", u32::from(self.bus.cart.cs0.state as u8), 8),
            RegisterEntry::new(
                "FLASH_MOD_BLK",
                self.bus.cart.modified_block_count() as u32,
                16,
            ),
            RegisterEntry::new(
                "FLASH_PROGS",
                (self.bus.cart.cs0.total_programs + self.bus.cart.cs1.total_programs) as u32,
                32,
            ),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: self.current_line,
            dot: self.line_clocks as u16,
            palettes_rgba,
            tile_atlas_width: 128,
            tile_atlas_height: 256,
            tile_atlas_rgba: ppu.render_tile_atlas_rgba(),
            oam_summary,
            layers,
            extra_registers,
        }
    }

    fn set_breakpoint(&mut self, cpu_id: u8, addr: u32, kind: BreakpointKind) -> u32 {
        let id = self.next_bp_id;
        self.next_bp_id = self.next_bp_id.wrapping_add(1).max(1);
        let masked = if cpu_id == 0 {
            addr & ADDR_MASK
        } else {
            addr & 0xFFFF
        };
        self.breakpoints.push(Breakpoint {
            id,
            cpu_id,
            addr: masked,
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
