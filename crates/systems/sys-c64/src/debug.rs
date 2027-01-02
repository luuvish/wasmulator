// SPDX-License-Identifier: MIT
//! Complete [`DebugInspector`] implementation for [`C64Machine`]:
//! - CPU 0 = MOS 6510 (+ PLA banking `$00`/`$01` & `EXROM`/`GAME`), CPU 1 = Commodore 1541
//!   6502 (when `true_drive_1541 = true`).
//! - Static [`C64_MEMORY_REGIONS`] with Region `0 = RAM` (`64 KiB`, `0x0000..=0xFFFF`) aligned 1:1
//!   with `C64CheatDecoder` (`C64_CHEAT_REGION_RAM = 0`), plus `CPU_BUS`, `COLOR_RAM`, `VIC_REGS`,
//!   `SID_REGS`, `CIA1`, `CIA2`, `CHARGEN`, and `DRIVE1541_RAM`.
//! - Disassembly via `wasmulator-cpu-6502::disassemble_at`, software breakpoints, and rich
//!   [`VideoDebugSnapshot`] (VIC-II raster/badline/mode/sprites/16-color palette + SID/CIA/IEC regs).

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_6502::{disassemble_at, Bus6502};
use wasmulator_sound_sid::reg as sid_reg;

use crate::bus::{C64_COLOR_RAM_BYTES, C64_RAM_BYTES};
use crate::cia::reg as cia_reg;
use crate::machine::C64Machine;
use crate::petscii_font::CHARGEN_BYTES;
use crate::vic2::{packed_palette_u32, reg as vic_reg};

/// Authoritative inspectable C64 memory regions (`Region 0 = 64 KiB Main RAM` matches
/// `C64CheatDecoder` / `C64_CHEAT_REGION_RAM = 0` 1:1).
pub static C64_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "RAM",
        base_addr: 0x0000,
        size: C64_RAM_BYTES as u32,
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
        name: "COLOR_RAM",
        base_addr: 0xD800,
        size: C64_COLOR_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "VIC_REGS",
        base_addr: 0xD000,
        size: 0x0040,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "SID_REGS",
        base_addr: 0xD400,
        size: 0x0020,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "CIA1",
        base_addr: 0xDC00,
        size: 0x0010,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "CIA2",
        base_addr: 0xDD00,
        size: 0x0010,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "CHARGEN",
        base_addr: 0xD000,
        size: CHARGEN_BYTES as u32,
        writable: false,
    },
    MemoryRegionDesc {
        id: 8,
        name: "DRIVE1541_RAM",
        base_addr: 0x0000,
        size: 0x0800,
        writable: true,
    },
    MemoryRegionDesc {
        id: 9,
        name: "DRIVE1541_BUS",
        base_addr: 0x0000,
        size: 0x1_0000,
        writable: true,
    },
];

/// Read-only peek wrapper for disassembling the 1541's 6502 address space.
struct Peek1541Bus<'a>(&'a crate::storage::Drive1541);

impl Bus6502 for Peek1541Bus<'_> {
    fn read(&mut self, addr: u16) -> u8 {
        self.0.peek_bus(addr)
    }
    fn write(&mut self, _addr: u16, _val: u8) {}
    fn peek(&self, addr: u16) -> u8 {
        self.0.peek_bus(addr)
    }
}

impl DebugInspector for C64Machine {
    fn cpu_count(&self) -> u8 {
        if self.config.true_drive_1541 {
            2
        } else {
            1
        }
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            0 => {
                let port = self.bus.effective_cpu_port();
                let pla_bits = u32::from(port & 0x07)
                    | (u32::from(self.bus.cart.game) << 3)
                    | (u32::from(self.bus.cart.exrom) << 4);
                vec![
                    RegisterEntry::new("PC", u32::from(self.cpu.pc), 16),
                    RegisterEntry::new("A", u32::from(self.cpu.a), 8),
                    RegisterEntry::new("X", u32::from(self.cpu.x), 8),
                    RegisterEntry::new("Y", u32::from(self.cpu.y), 8),
                    RegisterEntry::new("SP", u32::from(self.cpu.sp), 8),
                    RegisterEntry::new("P", u32::from(self.cpu.p), 8),
                    RegisterEntry::new("DDR00", u32::from(self.bus.cpu_port_ddr), 8),
                    RegisterEntry::new("PORT01", u32::from(port), 8),
                    RegisterEntry::new("PLA", pla_bits, 8),
                    RegisterEntry::new("CYC", (self.cpu.cycles & 0xFFFF_FFFF) as u32, 32),
                ]
            }
            1 if self.config.true_drive_1541 => {
                let dcpu = &self.bus.drive1541.cpu;
                vec![
                    RegisterEntry::new("PC", u32::from(dcpu.pc), 16),
                    RegisterEntry::new("A", u32::from(dcpu.a), 8),
                    RegisterEntry::new("X", u32::from(dcpu.x), 8),
                    RegisterEntry::new("Y", u32::from(dcpu.y), 8),
                    RegisterEntry::new("SP", u32::from(dcpu.sp), 8),
                    RegisterEntry::new("P", u32::from(dcpu.p), 8),
                    RegisterEntry::new(
                        "TRACK",
                        u32::from(self.bus.drive1541.half_track / 2 + 1),
                        8,
                    ),
                    RegisterEntry::new("CYC", (dcpu.cycles & 0xFFFF_FFFF) as u32, 32),
                ]
            }
            _ => Vec::new(),
        }
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        let cpu = match cpu_id {
            0 => &mut self.cpu,
            1 if self.config.true_drive_1541 => &mut self.bus.drive1541.cpu,
            _ => return false,
        };
        if name.eq_ignore_ascii_case("PC") {
            cpu.pc = (value & 0xFFFF) as u16;
            true
        } else if name.eq_ignore_ascii_case("A") {
            cpu.a = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("X") {
            cpu.x = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("Y") {
            cpu.y = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("SP") || name.eq_ignore_ascii_case("S") {
            cpu.sp = (value & 0xFF) as u8;
            true
        } else if name.eq_ignore_ascii_case("P") || name.eq_ignore_ascii_case("FLAGS") {
            cpu.set_p((value & 0xFF) as u8);
            true
        } else {
            false
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        let mut out = Vec::with_capacity(count);
        let mut cur = (addr & 0xFFFF) as u16;
        match cpu_id {
            0 => {
                for _ in 0..count {
                    let ins = disassemble_at(&self.bus, cur);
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
            }
            1 if self.config.true_drive_1541 => {
                let peek_bus = Peek1541Bus(&self.bus.drive1541);
                for _ in 0..count {
                    let ins = disassemble_at(&peek_bus, cur);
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
            }
            _ => {}
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        C64_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                if off >= C64_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(C64_RAM_BYTES - off);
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
                if off >= C64_COLOR_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(C64_COLOR_RAM_BYTES - off);
                out[..n].copy_from_slice(&self.bus.color_ram[off..off + n]);
                n
            }
            3 => {
                if off >= 0x40 {
                    return 0;
                }
                let n = out.len().min(0x40 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek_io(0xD000 + (off + i) as u16);
                }
                n
            }
            4 => {
                if off >= 0x20 {
                    return 0;
                }
                let n = out.len().min(0x20 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek_io(0xD400 + (off + i) as u16);
                }
                n
            }
            5 => {
                if off >= 0x10 {
                    return 0;
                }
                let n = out.len().min(0x10 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek_io(0xDC00 + (off + i) as u16);
                }
                n
            }
            6 => {
                if off >= 0x10 {
                    return 0;
                }
                let n = out.len().min(0x10 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek_io(0xDD00 + (off + i) as u16);
                }
                n
            }
            7 => {
                if off >= CHARGEN_BYTES {
                    return 0;
                }
                let n = out.len().min(CHARGEN_BYTES - off);
                out[..n].copy_from_slice(&self.bus.chargen_rom[off..off + n]);
                n
            }
            8 => {
                let len = self.bus.drive1541.ram.len();
                if off >= len {
                    return 0;
                }
                let n = out.len().min(len - off);
                out[..n].copy_from_slice(&self.bus.drive1541.ram[off..off + n]);
                n
            }
            9 => {
                if off >= 0x1_0000 {
                    return 0;
                }
                let n = out.len().min(0x1_0000 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.drive1541.peek_bus((off + i) as u16);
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
                if off >= C64_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(C64_RAM_BYTES - off);
                self.bus.ram[off..off + n].copy_from_slice(&data[..n]);
                for addr in off..off + n {
                    self.bus.dirty_pages[0] |= 1u64 << (addr >> 12);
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
                if off >= C64_COLOR_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(C64_COLOR_RAM_BYTES - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.color_ram[off + i] = b & 0x0F;
                }
                self.bus.dirty_pages[0] |= 1u64 << 16;
                n
            }
            3 => {
                if off >= 0x40 {
                    return 0;
                }
                let n = data.len().min(0x40 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.vic.write((off + i) as u8, b);
                }
                n
            }
            4 => {
                if off >= 0x20 {
                    return 0;
                }
                self.bus.flush_sid();
                let n = data.len().min(0x20 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.audio.sid.write((off + i) as u8, b);
                }
                n
            }
            5 => {
                if off >= 0x10 {
                    return 0;
                }
                self.bus.flush_cias();
                let n = data.len().min(0x10 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.cia1.write((off + i) as u8, b);
                }
                self.bus.rearm_cia_limit();
                n
            }
            6 => {
                if off >= 0x10 {
                    return 0;
                }
                self.bus.flush_cias();
                let n = data.len().min(0x10 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.cia2.write((off + i) as u8, b);
                }
                self.bus.rearm_cia_limit();
                n
            }
            8 => {
                let len = self.bus.drive1541.ram.len();
                if off >= len {
                    return 0;
                }
                let n = data.len().min(len - off);
                self.bus.drive1541.ram[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            9 => {
                if off >= 0x1_0000 {
                    return 0;
                }
                let n = data.len().min(0x1_0000 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.drive1541.write_bus_debug((off + i) as u16, b);
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let vic = &self.bus.vic;
        let (w, h) = self
            .config
            .region
            .display_dimensions(self.config.show_borders);

        let mut oam_summary = Vec::with_capacity(8);
        let spr_en = vic.regs[usize::from(vic_reg::SPR_EN)];
        let spr_mc = vic.regs[usize::from(vic_reg::SPR_MC)];
        let spr_xe = vic.regs[usize::from(vic_reg::SPR_X_EXP)];
        let spr_ye = vic.regs[usize::from(vic_reg::SPR_Y_EXP)];
        let msbx = vic.regs[usize::from(vic_reg::MSBX)];
        for s in 0..8 {
            let bit = 1u8 << s;
            let x = u16::from(vic.regs[s * 2]) | (u16::from((msbx >> s) & 1) << 8);
            let y = vic.regs[s * 2 + 1];
            let col = vic.regs[usize::from(vic_reg::S0C) + s] & 0x0F;
            oam_summary.push(format!(
                "SPR{s}: en={} pos=({x},{y}) col={col} mc={} x2={} y2={}",
                u8::from((spr_en & bit) != 0),
                u8::from((spr_mc & bit) != 0),
                u8::from((spr_xe & bit) != 0),
                u8::from((spr_ye & bit) != 0),
            ));
        }

        let extra_registers = vec![
            RegisterEntry::new("VIC_D011", u32::from(vic.peek(vic_reg::CTRL1)), 8),
            RegisterEntry::new("VIC_D012", u32::from(vic.raster), 16),
            RegisterEntry::new("VIC_D016", u32::from(vic.peek(vic_reg::CTRL2)), 8),
            RegisterEntry::new("VIC_D018", u32::from(vic.peek(vic_reg::MEMPTR)), 8),
            RegisterEntry::new("VIC_BANK", u32::from(self.bus.vic_bank_base()), 16),
            RegisterEntry::new("VIC_IRR", u32::from(vic.peek(vic_reg::IRR)), 8),
            RegisterEntry::new("VIC_IMR", u32::from(vic.peek(vic_reg::IMR)), 8),
            RegisterEntry::new(
                "VIC_EC",
                u32::from(vic.regs[usize::from(vic_reg::EC)] & 0x0F),
                8,
            ),
            RegisterEntry::new(
                "VIC_B0C",
                u32::from(vic.regs[usize::from(vic_reg::B0C)] & 0x0F),
                8,
            ),
            RegisterEntry::new(
                "SID_OSC3",
                u32::from(self.bus.peek_io(0xD400 + u16::from(sid_reg::OSC3))),
                8,
            ),
            RegisterEntry::new(
                "SID_ENV3",
                u32::from(self.bus.peek_io(0xD400 + u16::from(sid_reg::ENV3))),
                8,
            ),
            RegisterEntry::new(
                "SID_POTX",
                u32::from(self.bus.peek_io(0xD400 + u16::from(sid_reg::POTX))),
                8,
            ),
            RegisterEntry::new(
                "SID_POTY",
                u32::from(self.bus.peek_io(0xD400 + u16::from(sid_reg::POTY))),
                8,
            ),
            RegisterEntry::new("CIA1_TA", u32::from(self.bus.cia1.ta), 16),
            RegisterEntry::new("CIA1_TB", u32::from(self.bus.cia1.tb), 16),
            RegisterEntry::new(
                "CIA1_ICR",
                u32::from(self.bus.peek_io(0xDC00 + u16::from(cia_reg::ICR))),
                8,
            ),
            RegisterEntry::new("CIA2_TA", u32::from(self.bus.cia2.ta), 16),
            RegisterEntry::new("CIA2_PA", u32::from(self.bus.cia2.port_a_output()), 8),
            RegisterEntry::new(
                "CIA2_ICR",
                u32::from(self.bus.peek_io(0xDD00 + u16::from(cia_reg::ICR))),
                8,
            ),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: vic.raster,
            dot: vic.cycle * 8,
            palettes_rgba: packed_palette_u32(self.config.region),
            tile_atlas_width: 0,
            tile_atlas_height: 0,
            tile_atlas_rgba: Vec::new(),
            oam_summary,
            layers: vec![
                VideoLayerInfo {
                    id: 0,
                    name: String::from("VIC-II Playfield"),
                    enabled: (vic.regs[usize::from(vic_reg::CTRL1)] & 0x10) != 0,
                    width: w,
                    height: h,
                },
                VideoLayerInfo {
                    id: 1,
                    name: String::from("VIC-II Sprites (8)"),
                    enabled: spr_en != 0,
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
        self.sync_drive1541_breakpoints();
        id
    }

    fn clear_breakpoint(&mut self, id: u32) {
        self.breakpoints.retain(|bp| bp.id != id);
        self.sync_drive1541_breakpoints();
    }

    fn list_breakpoints(&self) -> Vec<Breakpoint> {
        self.breakpoints.clone()
    }
}
