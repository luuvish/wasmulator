// SPDX-License-Identifier: MIT
//! Complete [`DebugInspector`] implementation for [`ColecoMachine`]:
//! - Z80A CPU registers (`PC, SP, AF, BC, DE, HL, IX, IY, AF', BC', DE', HL', I, R, IM, IFF1, IFF2, HALT, CYC`)
//! - Live Z80 disassembly via `wasmulator_cpu_z80::disassemble_at`
//! - Static [`COLECO_MEMORY_REGIONS`] (`0=RAM 32 KiB` aligned 1:1 with `ColecoCheatDecoder`,
//!   `1=CPU_BUS`, `2=VRAM`, `3=VDP_REGS`, `4=BIOS_ROM`, `5=CART_ROM`, `6=EEPROM_SRAM`)
//! - Rich [`VideoDebugSnapshot`]: TMS9918A registers, mode, 16-color palette, `128×128` pattern
//!   atlas, 32 SAT sprite entries, SN76489AN + SGM AY-3-8910 audio telemetry, SGM RAM overlay
//!   flags, MegaCart bank registers, and I²C `24C08`/`24C256` EEPROM pin telemetry.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_z80::{disassemble_at, BusZ80, InterruptMode};

use crate::cartridge::COLECO_MAX_ROM_BYTES;
use crate::machine::ColecoMachine;
use crate::profile::{
    packed_tms9918a_palette_u32, COLECO_BIOS_BYTES, COLECO_SGM_RAM_BYTES, COLECO_VRAM_BYTES,
};

/// Authoritative inspectable ColecoVision memory regions (`Region 0 = RAM` matches
/// `ColecoCheatDecoder` / `COLECO_CHEAT_REGION_RAM = 0` 1:1).
pub static COLECO_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "RAM",
        base_addr: 0x0000,
        size: COLECO_SGM_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "CPU_BUS",
        base_addr: 0x0000,
        size: 0x1_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "VRAM",
        base_addr: 0x0000,
        size: COLECO_VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "VDP_REGS",
        base_addr: 0x0000,
        size: 8,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "BIOS_ROM",
        base_addr: 0x0000,
        size: COLECO_BIOS_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 5,
        name: "CART_ROM",
        base_addr: 0x8000,
        size: COLECO_MAX_ROM_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 6,
        name: "EEPROM_SRAM",
        base_addr: 0x0000,
        size: 32 * 1024,
        writable: true,
    },
];

impl DebugInspector for ColecoMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let c = &self.cpu;
        vec![
            RegisterEntry::new("PC", u32::from(c.pc), 16),
            RegisterEntry::new("SP", u32::from(c.sp), 16),
            RegisterEntry::new("AF", u32::from(c.af()), 16),
            RegisterEntry::new("BC", u32::from(c.bc()), 16),
            RegisterEntry::new("DE", u32::from(c.de()), 16),
            RegisterEntry::new("HL", u32::from(c.hl()), 16),
            RegisterEntry::new("IX", u32::from(c.ix), 16),
            RegisterEntry::new("IY", u32::from(c.iy), 16),
            RegisterEntry::new("AF'", u32::from(c.af_), 16),
            RegisterEntry::new("BC'", u32::from(c.bc_), 16),
            RegisterEntry::new("DE'", u32::from(c.de_), 16),
            RegisterEntry::new("HL'", u32::from(c.hl_), 16),
            RegisterEntry::new("I", u32::from(c.i), 8),
            RegisterEntry::new("R", u32::from(c.r), 8),
            RegisterEntry::new("IM", u32::from(c.im.as_u8()), 8),
            RegisterEntry::new("IFF1", u32::from(c.iff1), 1),
            RegisterEntry::new("IFF2", u32::from(c.iff2), 1),
            RegisterEntry::new("WZ", u32::from(c.wz), 16),
            RegisterEntry::new("HALT", u32::from(c.halted), 1),
            RegisterEntry::new("CYC", (c.cycles & 0xFFFF_FFFF) as u32, 32),
        ]
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        let v16 = (value & 0xFFFF) as u16;
        let v8 = (value & 0xFF) as u8;
        if name.eq_ignore_ascii_case("PC") {
            self.cpu.pc = v16;
            true
        } else if name.eq_ignore_ascii_case("SP") {
            self.cpu.sp = v16;
            true
        } else if name.eq_ignore_ascii_case("AF") {
            self.cpu.set_af(v16);
            true
        } else if name.eq_ignore_ascii_case("BC") {
            self.cpu.set_bc(v16);
            true
        } else if name.eq_ignore_ascii_case("DE") {
            self.cpu.set_de(v16);
            true
        } else if name.eq_ignore_ascii_case("HL") {
            self.cpu.set_hl(v16);
            true
        } else if name.eq_ignore_ascii_case("IX") {
            self.cpu.ix = v16;
            true
        } else if name.eq_ignore_ascii_case("IY") {
            self.cpu.iy = v16;
            true
        } else if name.eq_ignore_ascii_case("AF'") {
            self.cpu.af_ = v16;
            true
        } else if name.eq_ignore_ascii_case("BC'") {
            self.cpu.bc_ = v16;
            true
        } else if name.eq_ignore_ascii_case("DE'") {
            self.cpu.de_ = v16;
            true
        } else if name.eq_ignore_ascii_case("HL'") {
            self.cpu.hl_ = v16;
            true
        } else if name.eq_ignore_ascii_case("A") {
            self.cpu.a = v8;
            true
        } else if name.eq_ignore_ascii_case("F") {
            self.cpu.f = v8;
            true
        } else if name.eq_ignore_ascii_case("I") {
            self.cpu.i = v8;
            true
        } else if name.eq_ignore_ascii_case("R") {
            self.cpu.r = v8;
            true
        } else if name.eq_ignore_ascii_case("IM") {
            self.cpu.im = InterruptMode::from_u8(v8);
            true
        } else if name.eq_ignore_ascii_case("IFF1") {
            self.cpu.iff1 = value != 0;
            true
        } else if name.eq_ignore_ascii_case("IFF2") {
            self.cpu.iff2 = value != 0;
            true
        } else if name.eq_ignore_ascii_case("WZ") {
            self.cpu.wz = v16;
            true
        } else if name.eq_ignore_ascii_case("HALT") {
            self.cpu.halted = value != 0;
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
        let mut cur = (addr & 0xFFFF) as u16;
        for _ in 0..count {
            let ins = disassemble_at(&self.bus, cur);
            let mut bytes = [0u8; 8];
            let n = usize::from(ins.len).min(4);
            bytes[..n].copy_from_slice(&ins.bytes[..n]);
            out.push(DisasmLine {
                addr: u32::from(cur),
                bytes,
                byte_len: ins.len,
                text: ins.format_text(),
            });
            cur = cur.wrapping_add(u16::from(ins.len.max(1)));
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        COLECO_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                if off >= COLECO_SGM_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(COLECO_SGM_RAM_BYTES - off);
                out[..n].copy_from_slice(&self.bus.ram[off..off + n]);
                n
            }
            1 => {
                if off >= 0x1_0000 {
                    return 0;
                }
                let n = out.len().min(0x1_0000 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek_mem((off + i) as u16);
                }
                n
            }
            2 => {
                if off >= COLECO_VRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(COLECO_VRAM_BYTES - off);
                out[..n].copy_from_slice(&self.bus.vdp.vram[off..off + n]);
                n
            }
            3 => {
                if off >= 8 {
                    return 0;
                }
                let n = out.len().min(8 - off);
                out[..n].copy_from_slice(&self.bus.vdp.regs[off..off + n]);
                n
            }
            4 => {
                if off >= COLECO_BIOS_BYTES {
                    return 0;
                }
                let n = out.len().min(COLECO_BIOS_BYTES - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.read_bios_byte((off + i) as u16);
                }
                n
            }
            5 => {
                let Some(cart) = self.bus.cart.as_ref() else {
                    return 0;
                };
                if off >= cart.rom.len() {
                    return 0;
                }
                let n = out.len().min(cart.rom.len() - off);
                out[..n].copy_from_slice(&cart.rom[off..off + n]);
                n
            }
            6 => {
                let Some(cart) = self.bus.cart.as_ref() else {
                    return 0;
                };
                let buf: &[u8] = if cart.eeprom_active || cart.eeprom.used {
                    &cart.eeprom.data
                } else {
                    &cart.sram
                };
                if off >= buf.len() {
                    return 0;
                }
                let n = out.len().min(buf.len() - off);
                out[..n].copy_from_slice(&buf[off..off + n]);
                n
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                if off >= COLECO_SGM_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(COLECO_SGM_RAM_BYTES - off);
                self.bus.ram[off..off + n].copy_from_slice(&data[..n]);
                for addr in off..off + n {
                    self.bus.mark_ram_dirty(addr);
                }
                n
            }
            1 => {
                if off >= 0x1_0000 {
                    return 0;
                }
                let n = data.len().min(0x1_0000 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write_mem((off + i) as u16, b);
                }
                n
            }
            2 => {
                if off >= COLECO_VRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(COLECO_VRAM_BYTES - off);
                self.bus.vdp.vram[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            3 => {
                if off >= 8 {
                    return 0;
                }
                let n = data.len().min(8 - off);
                self.bus.vdp.regs[off..off + n].copy_from_slice(&data[..n]);
                self.cpu.set_nmi_line(self.bus.vdp.nmi_line());
                n
            }
            6 => {
                let Some(cart) = self.bus.cart.as_mut() else {
                    return 0;
                };
                if cart.eeprom_active || cart.eeprom.used {
                    if off >= cart.eeprom.data.len() {
                        return 0;
                    }
                    let n = data.len().min(cart.eeprom.data.len() - off);
                    cart.eeprom.data[off..off + n].copy_from_slice(&data[..n]);
                    cart.eeprom.dirty = true;
                    n
                } else {
                    if off >= cart.sram.len() {
                        return 0;
                    }
                    let n = data.len().min(cart.sram.len() - off);
                    cart.sram[off..off + n].copy_from_slice(&data[..n]);
                    cart.sram_used = true;
                    cart.sram_dirty = true;
                    n
                }
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let vdp = &self.bus.vdp;
        let sn = &self.bus.audio.sn76489;
        let ay = &self.bus.audio.ay8910;
        let (w, h) = self.config.display_dimensions();

        // Summarize all 32 TMS9918A SAT sprites (stopping note at $D0 terminator).
        let sat_base = usize::from(vdp.sprite_attr_base());
        let mut oam_summary = Vec::with_capacity(32);
        for i in 0..32usize {
            let e = (sat_base + i * 4) & 0x3FFF;
            let y = vdp.vram[e];
            let x = vdp.vram[(e + 1) & 0x3FFF];
            let pat = vdp.vram[(e + 2) & 0x3FFF];
            let attr = vdp.vram[(e + 3) & 0x3FFF];
            let ec = u8::from((attr & 0x80) != 0);
            let col = attr & 0x0F;
            oam_summary.push(format!(
                "SPR{i:02}: y={y:02X} x={x:02X} pat={pat:02X} col={col:X} ec={ec}"
            ));
            if y == 0xD0 {
                break;
            }
        }

        let mut extra_registers = vec![
            RegisterEntry::new("VDP_R0", u32::from(vdp.regs[0]), 8),
            RegisterEntry::new("VDP_R1", u32::from(vdp.regs[1]), 8),
            RegisterEntry::new("VDP_R2", u32::from(vdp.regs[2]), 8),
            RegisterEntry::new("VDP_R3", u32::from(vdp.regs[3]), 8),
            RegisterEntry::new("VDP_R4", u32::from(vdp.regs[4]), 8),
            RegisterEntry::new("VDP_R5", u32::from(vdp.regs[5]), 8),
            RegisterEntry::new("VDP_R6", u32::from(vdp.regs[6]), 8),
            RegisterEntry::new("VDP_R7", u32::from(vdp.regs[7]), 8),
            RegisterEntry::new("VDP_STATUS", u32::from(vdp.peek_status()), 8),
            RegisterEntry::new("VDP_MODE", u32::from(vdp.mode() as u8), 8),
            RegisterEntry::new("SN_T0", u32::from(sn.tone_period(0)), 16),
            RegisterEntry::new("SN_T1", u32::from(sn.tone_period(1)), 16),
            RegisterEntry::new("SN_T2", u32::from(sn.tone_period(2)), 16),
            RegisterEntry::new("SN_NOISE", u32::from(sn.noise_control()), 8),
            RegisterEntry::new(
                "SN_VOL",
                u32::from(sn.volume(0))
                    | (u32::from(sn.volume(1)) << 4)
                    | (u32::from(sn.volume(2)) << 8)
                    | (u32::from(sn.volume(3)) << 12),
                16,
            ),
            RegisterEntry::new("SGM_EN", u32::from(self.config.sgm), 1),
            RegisterEntry::new("SGM_RAM24K", u32::from(self.bus.sgm_ram_24k_enabled), 1),
            RegisterEntry::new("SGM_BIOS_EN", u32::from(self.bus.sgm_bios_enabled), 1),
            RegisterEntry::new("AY_T0", u32::from(ay.tone_period(0)), 16),
            RegisterEntry::new("AY_T1", u32::from(ay.tone_period(1)), 16),
            RegisterEntry::new("AY_T2", u32::from(ay.tone_period(2)), 16),
            RegisterEntry::new("AY_MIX", u32::from(ay.register(7)), 8),
            RegisterEntry::new("AY_ENV", u32::from(ay.envelope_level()), 8),
            RegisterEntry::new("BYO_BIOS", u32::from(self.bus.byo_bios_active()), 1),
        ];

        if let Some(cart) = self.bus.cart.as_ref() {
            let (scl, sda_in, sda_out) = cart.eeprom.pin_levels();
            let eep_pins = u32::from(scl) | (u32::from(sda_in) << 1) | (u32::from(sda_out) << 2);
            extra_registers.push(RegisterEntry::new("CART_MAPPER", u32::from(cart.mapper as u8), 8));
            extra_registers.push(RegisterEntry::new("CART_FIXED_BANK", u32::from(cart.fixed_bank), 8));
            extra_registers.push(RegisterEntry::new("CART_UPPER_BANK", u32::from(cart.upper_bank), 8));
            extra_registers.push(RegisterEntry::new("EEPROM_ACTIVE", u32::from(cart.eeprom_active), 1));
            extra_registers.push(RegisterEntry::new("EEPROM_PINS", eep_pins, 8));
            extra_registers.push(RegisterEntry::new("CART_SRAM_EN", u32::from(cart.sram_enabled), 1));
        }

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: vdp.scanline,
            dot: (vdp.line_cycle * 3 / 2).min(341) as u16,
            palettes_rgba: packed_tms9918a_palette_u32(),
            tile_atlas_width: 128,
            tile_atlas_height: 128,
            tile_atlas_rgba: vdp.render_pattern_atlas(),
            oam_summary,
            layers: vec![
                VideoLayerInfo {
                    id: 0,
                    name: String::from(vdp.mode().name()),
                    enabled: vdp.display_enabled(),
                    width: w,
                    height: h,
                },
                VideoLayerInfo {
                    id: 1,
                    name: String::from("TMS9918A Sprites (32)"),
                    enabled: vdp.display_enabled() && !matches!(vdp.mode(), crate::vdp::TmsMode::Text),
                    width: w,
                    height: h,
                },
            ],
            extra_registers,
        }
    }

    fn set_breakpoint(&mut self, cpu_id: u8, addr: u32, kind: BreakpointKind) -> u32 {
        let id = self.next_bp_id;
        self.next_bp_id = self.next_bp_id.wrapping_add(1);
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
