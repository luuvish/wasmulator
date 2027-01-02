// SPDX-License-Identifier: MIT
//! Complete [`DebugInspector`] implementation for [`LynxMachine`]:
//! - CPU 0 = WDC 65SC02 (Mikey) registers (`PC, A, X, Y, SP, P, MAPCTL, CYC, HALT_CYC`) &
//!   disassembly via `wasmulator_cpu_6502::disassemble_at_variant(..., Wdc65SC02)`.
//! - Static [`LYNX_MEMORY_REGIONS`] with Region `0 = RAM` (`64 KiB`, `0x0000..=0xFFFF`) aligned
//!   1:1 with `LynxCheatDecoder` (`LYNX_CHEAT_REGION_RAM = 0`), plus `CPU_BUS`, `SUZY_REGS`,
//!   `MIKEY_REGS`, `BOOT_ROM`, `CART_BANK0`, and `EEPROM`.
//! - Rich [`VideoDebugSnapshot`] covering Mikey `160×102` / TATE `102×160` display state, 16-entry
//!   RGB444 palette, Suzy SCB linked-list / collision telemetry, Mikey `TIM0`–`TIM7`, and 4-channel
//!   LFSR/PCM stereo audio registers.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_6502::{disassemble_at_variant, Bus6502, Cpu6502Variant};

use crate::machine::LynxMachine;
use crate::profile::{LYNX_BOOT_ROM_BYTES, LYNX_RAM_BYTES};

/// Authoritative inspectable Atari Lynx memory regions (`Region 0 = 64 KiB Unified RAM` matches
/// `LynxCheatDecoder` / `LYNX_CHEAT_REGION_RAM = 0` 1:1).
pub static LYNX_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "RAM",
        base_addr: 0x0000,
        size: LYNX_RAM_BYTES as u32,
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
        name: "SUZY_REGS",
        base_addr: 0xFC00,
        size: 0x0100,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "MIKEY_REGS",
        base_addr: 0xFD00,
        size: 0x0100,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "BOOT_ROM",
        base_addr: 0xFE00,
        size: LYNX_BOOT_ROM_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 5,
        name: "EEPROM",
        base_addr: 0x0000,
        size: 2048,
        writable: true,
    },
];

impl DebugInspector for LynxMachine {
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
            RegisterEntry::new("MAPCTL", u32::from(self.bus.mapctl), 8),
            RegisterEntry::new("IRQ", u32::from(self.bus.mikey.intr_pending), 8),
            RegisterEntry::new("CYC", (self.cpu.cycles & 0xFFFF_FFFF) as u32, 32),
            RegisterEntry::new(
                "HALT_CYC",
                (self.bus.suzy.total_halt_cycles & 0xFFFF_FFFF) as u32,
                32,
            ),
        ]
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        if name.eq_ignore_ascii_case("PC") {
            self.cpu.pc = (value & 0xFFFF) as u16;
            true
        } else if name.eq_ignore_ascii_case("A") {
            self.cpu.a = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("X") {
            self.cpu.x = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("Y") {
            self.cpu.y = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("SP") || name.eq_ignore_ascii_case("S") {
            self.cpu.sp = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("P") || name.eq_ignore_ascii_case("FLAGS") {
            self.cpu.set_p((value & 0xFF) as u8);
            true
        } else if name.eq_ignore_ascii_case("MAPCTL") {
            self.bus.mapctl = (value & 0x8F) as u8;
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
            let ins = disassemble_at_variant(&self.bus, cur, Cpu6502Variant::Wdc65SC02);
            let mut bytes = [0u8; 8];
            bytes[0..3].copy_from_slice(&ins.bytes);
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
        LYNX_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                if off >= LYNX_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(LYNX_RAM_BYTES - off);
                out[..n].copy_from_slice(&self.bus.ram[off..off + n]);
                n
            }
            1 => {
                if off >= 0x1_0000 {
                    return 0;
                }
                let n = out.len().min(0x1_0000 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek((off + i) as u16);
                }
                n
            }
            2 => {
                if off >= 0x100 {
                    return 0;
                }
                let n = out.len().min(0x100 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    let reg_off = (off + i) as u8;
                    *slot = match reg_off {
                        crate::suzy::reg::RCART0 => self.bus.cart.peek_bank0(),
                        crate::suzy::reg::RCART1 => self.bus.cart.peek_bank1(),
                        _ => self.bus.suzy.read_reg(reg_off),
                    };
                }
                n
            }
            3 => {
                if off >= 0x100 {
                    return 0;
                }
                let n = out.len().min(0x100 - off);
                let eep_do = self.bus.cart.eeprom.output_bit();
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.mikey.peek_reg((off + i) as u8, eep_do);
                }
                n
            }
            4 => {
                if off >= LYNX_BOOT_ROM_BYTES {
                    return 0;
                }
                let rom = if self.bus.byo_boot_active() {
                    self.bus
                        .byo_boot_rom
                        .as_ref()
                        .unwrap_or(&self.bus.hle_boot_rom)
                } else {
                    &self.bus.hle_boot_rom
                };
                let n = out.len().min(LYNX_BOOT_ROM_BYTES - off);
                out[..n].copy_from_slice(&rom[off..off + n]);
                n
            }
            5 => {
                let len = self.bus.cart.eeprom.data.len();
                if off >= len {
                    return 0;
                }
                let n = out.len().min(len - off);
                out[..n].copy_from_slice(&self.bus.cart.eeprom.data[off..off + n]);
                n
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                if off >= LYNX_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(LYNX_RAM_BYTES - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write_ram_byte((off + i) as u16, b);
                }
                n
            }
            1 => {
                if off >= 0x1_0000 {
                    return 0;
                }
                let n = data.len().min(0x1_0000 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write((off + i) as u16, b);
                }
                n
            }
            2 => {
                if off >= 0x100 {
                    return 0;
                }
                let n = data.len().min(0x100 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    let reg_off = (off + i) as u8;
                    match reg_off {
                        crate::suzy::reg::RCART0 => self.bus.cart.write_bank0(b),
                        crate::suzy::reg::RCART1 => self.bus.cart.write_bank1(b),
                        _ => {
                            if reg_off == crate::suzy::reg::SPRGO {
                                self.bus.flush_peripherals();
                            }
                            self.bus.suzy.write_reg(reg_off, b);
                        }
                    }
                }
                n
            }
            3 => {
                if off >= 0x100 {
                    return 0;
                }
                self.bus.flush_peripherals();
                let n = data.len().min(0x100 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write_mikey_reg((off + i) as u8, b);
                }
                n
            }
            5 => {
                let len = self.bus.cart.eeprom.data.len();
                if off >= len {
                    return 0;
                }
                let n = data.len().min(len - off);
                self.bus.cart.eeprom.data[off..off + n].copy_from_slice(&data[..n]);
                self.bus.cart.eeprom.dirty = true;
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let suzy = &self.bus.suzy;
        let mikey = &self.bus.mikey;
        let eff_ori = self.effective_orientation();
        let (w, h) = eff_ori.dimensions();

        let oam_summary = vec![
            format!(
                "SUZY_SCB: count={} px={} dma_cyc={} last_scb=${:04X} coll_hit={}",
                suzy.last_burst.scbs_processed,
                suzy.last_burst.pixels_drawn,
                suzy.last_burst.dma_cycles,
                suzy.last_burst.last_scb_addr,
                suzy.last_burst.last_coll_hit,
            ),
            format!(
                "SUZY_GEO: VIDBAS=${:04X} COLLBAS=${:04X} HOFF={} VOFF={} HSIZ=${:04X} VSIZ=${:04X}",
                suzy.vidbas, suzy.collbas, suzy.hoff, suzy.voff, suzy.sprhsiz, suzy.sprvsiz,
            ),
            format!(
                "TATE: cfg={} effective={} auto_rot={} flip_180={}",
                self.config.orientation.as_str(),
                eff_ori.as_str(),
                self.config.auto_rotate_controls,
                u8::from((mikey.dispctl & 0x02) != 0),
            ),
            format!(
                "AUDIO({}): CH0={} CH1={} CH2={} CH3={} MPAN=${:02X} MSTEREO=${:02X}",
                self.config.model.as_str(),
                mikey.audio.channels[0].output,
                mikey.audio.channels[1].output,
                mikey.audio.channels[2].output,
                mikey.audio.channels[3].output,
                mikey.audio.mpan,
                mikey.audio.mstereo,
            ),
        ];

        let mut extra_registers = vec![
            RegisterEntry::new("MAPCTL", u32::from(self.bus.mapctl), 8),
            RegisterEntry::new("DISPCTL", u32::from(mikey.dispctl), 8),
            RegisterEntry::new("DISPADR", u32::from(mikey.dispadr), 16),
            RegisterEntry::new("VIDBAS", u32::from(suzy.vidbas), 16),
            RegisterEntry::new("COLLBAS", u32::from(suzy.collbas), 16),
            RegisterEntry::new("SCBADR", u32::from(suzy.scbadr), 16),
            RegisterEntry::new("SPRSYS", u32::from(suzy.read_reg(crate::suzy::reg::SPRSYS)), 8),
            RegisterEntry::new("INTSET", u32::from(mikey.intr_pending), 8),
            RegisterEntry::new("MPAN", u32::from(mikey.audio.mpan), 8),
            RegisterEntry::new("MSTEREO", u32::from(mikey.audio.mstereo), 8),
            RegisterEntry::new("TATE_ORI", u32::from(eff_ori as u8), 8),
        ];
        for i in 0..8 {
            extra_registers.push(RegisterEntry::new(
                match i {
                    0 => "TIM0_CNT",
                    1 => "TIM1_CNT",
                    2 => "TIM2_CNT",
                    3 => "TIM3_CNT",
                    4 => "TIM4_CNT",
                    5 => "TIM5_CNT",
                    6 => "TIM6_CNT",
                    _ => "TIM7_CNT",
                },
                u32::from(mikey.timers[i].count),
                8,
            ));
        }

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: mikey.scanline_y,
            dot: 0,
            palettes_rgba: mikey.packed_palette_u32(self.config.lcd_color_correction),
            tile_atlas_width: 0,
            tile_atlas_height: 0,
            tile_atlas_rgba: Vec::new(),
            oam_summary,
            layers: vec![
                VideoLayerInfo {
                    id: 0,
                    name: String::from("Mikey 12-Bit RGB444 LCD"),
                    enabled: (mikey.dispctl & 0x01) != 0,
                    width: w,
                    height: h,
                },
                VideoLayerInfo {
                    id: 1,
                    name: String::from("Suzy Hardware SCB Blitter"),
                    enabled: suzy.suzy_bus_en,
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
