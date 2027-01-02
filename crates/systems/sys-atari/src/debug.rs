// SPDX-License-Identifier: MIT
//! Complete [`DebugInspector`] implementation for [`AtariMachine`]:
//! - CPU 0 = MOS 6507 (Atari 2600) or Atari 6502C "SALLY" (Atari 7800) with variant-aware
//!   disassembly via `wasmulator-cpu-6502::disassemble_at_variant`
//! - 9 inspectable memory regions (`RAM`, `CART_RAM`, `CPU_BUS`, `TIA_REGS`, `RIOT_REGS`,
//!   `MARIA_REGS`, `POKEY_REGS`, `HSC_NVRAM`, `SAVEKEY_EEPROM`) aligned 1:1 with `AtariCheatDecoder`
//! - Rich [`VideoDebugSnapshot`] exposing TIA color-clock beam, all 15 collision latches, RIOT
//!   timers/switches, MARIA DLL/DL/palettes/DMA telemetry, and TIA + POKEY audio state.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_6502::{disassemble_at_variant, Bus6502};

use crate::machine::AtariMachine;
use crate::maria::reg as maria_reg;
use crate::profile::{
    A2600_WIDTH, A7800_HEIGHT, ATARI_HSC_NVRAM_BYTES, ATARI_SAVEKEY_EEPROM_BYTES,
};

/// Authoritative inspectable Atari 2600 / 7800 memory regions (`Region 0 = RAM`, `Region 1 = CART_RAM`
/// align 1:1 with `AtariCheatDecoder`).
pub static ATARI_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "RAM",
        base_addr: 0x0000,
        size: 0x3000, // 2600 RIOT $0080..$00FF + 7800 4 KiB Work RAM $1800..$27FF & mirror $2800..$2FFF
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "CART_RAM",
        base_addr: 0x4000,
        size: 0x8000, // Up to 32 KiB SuperGame EXRAM / DPC+ 4 KiB / 2600 Superchip/FA/E7 RAM
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "CPU_BUS",
        base_addr: 0x0000,
        size: 0x1_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "TIA_REGS",
        base_addr: 0x0000,
        size: 0x0040,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "RIOT_REGS",
        base_addr: 0x0280,
        size: 0x0020,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "MARIA_REGS",
        base_addr: 0x0020,
        size: 0x0020,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "POKEY_REGS",
        base_addr: 0x4000,
        size: 0x0010,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "HSC_NVRAM",
        base_addr: 0x1000,
        size: ATARI_HSC_NVRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 8,
        name: "SAVEKEY_EEPROM",
        base_addr: 0x0000,
        size: ATARI_SAVEKEY_EEPROM_BYTES as u32,
        writable: true,
    },
];

impl DebugInspector for AtariMachine {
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
            RegisterEntry::new("MODE", u32::from(self.active_hw as u8), 8),
            RegisterEntry::new("INPTCTRL", u32::from(self.bus.inptctrl), 8),
            RegisterEntry::new("BANK", u32::from(self.bus.cart.bank), 8),
            RegisterEntry::new("CYC", (self.cpu.cycles & 0xFFFF_FFFF) as u32, 32),
        ]
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        if name.eq_ignore_ascii_case("PC") {
            self.cpu.pc = (value & u32::from(self.cpu.address_mask())) as u16;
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
        } else {
            false
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        if cpu_id != 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        let mask = self.cpu.address_mask();
        let variant = self.cpu.variant();
        let mut cur = (addr as u16) & mask;
        for _ in 0..count {
            let ins = disassemble_at_variant(&self.bus, cur, variant);
            let mut bytes = [0u8; 8];
            bytes[0..3].copy_from_slice(&ins.bytes);
            out.push(DisasmLine {
                addr: u32::from(cur),
                bytes,
                byte_len: ins.len,
                text: ins.format_text(),
            });
            cur = cur.wrapping_add(u16::from(ins.len.max(1))) & mask;
        }
        out
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        ATARI_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            // Region 0: Console Work RAM (`0x0000..=0x2FFF`, including 7800 mirror `$2800..=$2FFF`)
            0 => {
                if off >= 0x3000 {
                    return 0;
                }
                let n = out.len().min(0x3000 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    let a = off + i;
                    *slot = if !self.bus.in_maria_mode() {
                        if (0x0080..=0x00FF).contains(&a) || (0x0180..=0x01FF).contains(&a) {
                            self.bus.riot.ram[a & 0x7F]
                        } else {
                            0
                        }
                    } else if (0x1800..=0x27FF).contains(&a) {
                        self.bus.work_ram[a - 0x1800]
                    } else if (0x2800..=0x2FFF).contains(&a) {
                        self.bus.work_ram[0x0800 + (a & 0x07FF)]
                    } else if (0x0040..=0x00FF).contains(&a) || (0x0140..=0x01FF).contains(&a) {
                        self.bus.work_ram[0x0800 + a]
                    } else if (0x0480..=0x04FF).contains(&a) || (0x0580..=0x05FF).contains(&a) {
                        self.bus.riot.ram[a & 0x7F]
                    } else {
                        0
                    };
                }
                n
            }
            // Region 1: Cartridge Expansion RAM (`ram_2600` on 2600 non-DPC+, else `exram`)
            1 => {
                let use_ram_2600 = !self.bus.in_maria_mode()
                    && !matches!(self.bus.cart.mapper_2600, crate::cart::Mapper2600::DpcPlus);
                let slice: &[u8] = if use_ram_2600 {
                    &self.bus.cart.ram_2600[..]
                } else if !self.bus.in_maria_mode() {
                    &self.bus.cart.exram[..4096]
                } else {
                    &self.bus.cart.exram[..]
                };
                if off >= slice.len() {
                    return 0;
                }
                let n = out.len().min(slice.len() - off);
                out[..n].copy_from_slice(&slice[off..off + n]);
                n
            }
            // Region 2: Full CPU Bus peek
            2 => {
                if off >= 0x1_0000 {
                    return 0;
                }
                let n = out.len().min(0x1_0000 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek((off + i) as u16);
                }
                n
            }
            // Region 3: TIA registers (`0x00..=0x3F`: write-shadow regs + live read regs)
            3 => {
                if off >= 0x40 {
                    return 0;
                }
                let n = out.len().min(0x40 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.tia.peek_debug_reg((off + i) as u8);
                }
                n
            }
            // Region 4: RIOT registers (`0x0280..=0x029F`)
            4 => {
                if off >= 0x20 {
                    return 0;
                }
                let n = out.len().min(0x20 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.riot.peek_reg(0x0280 + (off + i) as u16);
                }
                n
            }
            // Region 5: MARIA registers (`0x0020..=0x003F`)
            5 => {
                if off >= 0x20 {
                    return 0;
                }
                let n = out.len().min(0x20 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.maria.read((off + i) as u8);
                }
                n
            }
            // Region 6: POKEY registers (`0x00..=0x0F`: write shadows + live RANDOM)
            6 => {
                if off >= 0x10 {
                    return 0;
                }
                let n = out.len().min(0x10 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.pokey.peek_debug_reg((off + i) as u8);
                }
                n
            }
            // Region 7: High Score Cart 4 KiB NVRAM
            7 => {
                let len = self.bus.hsc.nvram.len();
                if off >= len {
                    return 0;
                }
                let n = out.len().min(len - off);
                out[..n].copy_from_slice(&self.bus.hsc.nvram[off..off + n]);
                n
            }
            // Region 8: SaveKey / AtariVox 32 KiB I2C EEPROM
            8 => {
                let len = self.bus.savekey.data.len();
                if off >= len {
                    return 0;
                }
                let n = out.len().min(len - off);
                out[..n].copy_from_slice(&self.bus.savekey.data[off..off + n]);
                n
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                if off >= 0x3000 {
                    return 0;
                }
                let n = data.len().min(0x3000 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    let a = off + i;
                    if !self.bus.in_maria_mode() {
                        if (0x0080..=0x00FF).contains(&a) || (0x0180..=0x01FF).contains(&a) {
                            self.bus.riot.ram[a & 0x7F] = b;
                            self.bus.dirty_pages[0] |= 1u64 << 1;
                        }
                    } else if (0x1800..=0x27FF).contains(&a) {
                        self.bus.work_ram[a - 0x1800] = b;
                        self.bus.dirty_pages[0] |= 1u64 << 0;
                    } else if (0x2800..=0x2FFF).contains(&a) {
                        self.bus.work_ram[0x0800 + (a & 0x07FF)] = b;
                        self.bus.dirty_pages[0] |= 1u64 << 0;
                    } else if (0x0040..=0x00FF).contains(&a) || (0x0140..=0x01FF).contains(&a) {
                        self.bus.work_ram[0x0800 + a] = b;
                        self.bus.dirty_pages[0] |= 1u64 << 0;
                    } else if (0x0480..=0x04FF).contains(&a) || (0x0580..=0x05FF).contains(&a) {
                        self.bus.riot.ram[a & 0x7F] = b;
                        self.bus.dirty_pages[0] |= 1u64 << 1;
                    }
                }
                n
            }
            1 => {
                let use_ram_2600 = !self.bus.in_maria_mode()
                    && !matches!(self.bus.cart.mapper_2600, crate::cart::Mapper2600::DpcPlus);
                if use_ram_2600 {
                    let len = self.bus.cart.ram_2600.len();
                    if off >= len {
                        return 0;
                    }
                    let n = data.len().min(len - off);
                    self.bus.cart.ram_2600[off..off + n].copy_from_slice(&data[..n]);
                    self.bus.dirty_pages[0] |= 1u64 << 1;
                    n
                } else {
                    let len = if !self.bus.in_maria_mode() {
                        4096
                    } else {
                        self.bus.cart.exram.len()
                    };
                    if off >= len {
                        return 0;
                    }
                    let n = data.len().min(len - off);
                    self.bus.cart.exram[off..off + n].copy_from_slice(&data[..n]);
                    for a in off..off + n {
                        self.bus.dirty_pages[0] |= 1u64 << (2 + (a >> 12));
                    }
                    n
                }
            }
            2 => {
                if off >= 0x1_0000 {
                    return 0;
                }
                let n = data.len().min(0x1_0000 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write((off + i) as u16, b);
                }
                n
            }
            3 => {
                if off >= 0x40 {
                    return 0;
                }
                let n = data.len().min(0x40 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.tia.write((off + i) as u8, b);
                }
                n
            }
            4 => {
                if off >= 0x20 {
                    return 0;
                }
                let n = data.len().min(0x20 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.riot.write_reg(0x0280 + (off + i) as u16, b);
                }
                n
            }
            5 => {
                if off >= 0x20 {
                    return 0;
                }
                let n = data.len().min(0x20 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.maria.write((off + i) as u8, b);
                }
                n
            }
            6 => {
                if off >= 0x10 {
                    return 0;
                }
                self.bus.flush_audio();
                let n = data.len().min(0x10 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.pokey.write((off + i) as u8, b);
                }
                n
            }
            7 => {
                let len = self.bus.hsc.nvram.len();
                if off >= len {
                    return 0;
                }
                let n = data.len().min(len - off);
                self.bus.hsc.nvram[off..off + n].copy_from_slice(&data[..n]);
                self.bus.hsc.dirty = true;
                self.bus.dirty_pages[0] |= 1u64 << 10;
                n
            }
            8 => {
                let len = self.bus.savekey.data.len();
                if off >= len {
                    return 0;
                }
                let n = data.len().min(len - off);
                self.bus.savekey.data[off..off + n].copy_from_slice(&data[..n]);
                self.bus.savekey.dirty = true;
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let tia = &self.bus.tia;
        let maria = &self.bus.maria;
        let riot = &self.bus.riot;
        let pokey = &self.bus.pokey;

        if self.bus.in_maria_mode() {
            let (w, _h) = maria.active_dimensions();
            let pal_tbl = self.bus.palettes.maria(self.config.region);
            // Export the 32 active MARIA palette entries (8 palettes × 4 colors)
            let mut palettes_rgba = Vec::with_capacity(32);
            let bg = pal_tbl[usize::from(maria.regs[usize::from(maria_reg::BACKGRND)])];
            for p in 0u8..8 {
                palettes_rgba.push(bg);
                for c in 1u8..4 {
                    let idx = usize::from((p << 2) | c);
                    palettes_rgba.push(pal_tbl[usize::from(maria.regs[idx])]);
                }
            }

            let oam_summary = vec![
                format!(
                    "DLL=${:04X} DL=${:04X} zone_off={} DLI={} H16={} H8={}",
                    maria.dll_ptr,
                    maria.dl_ptr,
                    maria.zone_offset,
                    u8::from(maria.zone_dli),
                    u8::from(maria.zone_h16),
                    u8::from(maria.zone_h8),
                ),
                format!(
                    "DMA last_line={}cyc frame_total={}cyc dli_count={}",
                    maria.last_dma_cycles, maria.total_frame_dma_cycles, maria.last_dli_count
                ),
                format!(
                    "POKEY addr=${:04X} AUDCTL=${:02X} AUDC={:02X}/{:02X}/{:02X}/{:02X}",
                    self.bus.effective_pokey_addr(),
                    pokey.audctl,
                    pokey.audc[0],
                    pokey.audc[1],
                    pokey.audc[2],
                    pokey.audc[3],
                ),
            ];

            let extra_registers = vec![
                RegisterEntry::new("MARIA_CTRL", u32::from(maria.regs[usize::from(maria_reg::CTRL)]), 8),
                RegisterEntry::new("MARIA_MSTAT", u32::from(maria.read(maria_reg::MSTAT)), 8),
                RegisterEntry::new(
                    "MARIA_DPP",
                    u32::from(u16::from_be_bytes([
                        maria.regs[usize::from(maria_reg::DPPH)],
                        maria.regs[usize::from(maria_reg::DPPL)],
                    ])),
                    16,
                ),
                RegisterEntry::new("MARIA_CHBASE", u32::from(maria.regs[usize::from(maria_reg::CHBASE)]), 8),
                RegisterEntry::new("MARIA_BG", u32::from(maria.regs[usize::from(maria_reg::BACKGRND)]), 8),
                RegisterEntry::new("RIOT_INTIM", u32::from(riot.timer), 8),
                RegisterEntry::new("RIOT_SWCHA", u32::from(riot.effective_swcha()), 8),
                RegisterEntry::new("RIOT_SWCHB", u32::from(riot.effective_swchb()), 8),
                RegisterEntry::new("TIA_AUDV0", u32::from(tia.audio_ch[0].audv), 8),
                RegisterEntry::new("TIA_AUDV1", u32::from(tia.audio_ch[1].audv), 8),
                RegisterEntry::new("POKEY_AUDCTL", u32::from(pokey.audctl), 8),
                RegisterEntry::new("POKEY_AUDF1", u32::from(pokey.audf[0]), 8),
                RegisterEntry::new("POKEY_AUDF2", u32::from(pokey.audf[1]), 8),
            ];

            return VideoDebugSnapshot {
                frame: self.frame_number,
                scanline: maria.scanline,
                dot: self.bus.maria_line_clocks,
                palettes_rgba,
                tile_atlas_width: 0,
                tile_atlas_height: 0,
                tile_atlas_rgba: Vec::new(),
                oam_summary,
                layers: vec![VideoLayerInfo {
                    id: 0,
                    name: String::from("MARIA Display List"),
                    enabled: ((maria.regs[usize::from(maria_reg::CTRL)] >> 5) & 0x03) == 0x02,
                    width: w,
                    height: A7800_HEIGHT,
                }],
                extra_registers,
            };
        }

        // Atari 2600 TIA inspector snapshot
        let pal = self.bus.palettes.tia(self.config.region);
        let palettes_rgba = vec![
            pal[usize::from((tia.colubk >> 1) & 0x7F)],
            pal[usize::from((tia.colupf >> 1) & 0x7F)],
            pal[usize::from((tia.colup0 >> 1) & 0x7F)],
            pal[usize::from((tia.colup1 >> 1) & 0x7F)],
        ];

        let oam_summary = vec![
            format!(
                "P0: x={} grp=${:02X} nusiz=${:02X} ref={} vdel={}",
                tia.p0_screen_x(), tia.grp0, tia.nusiz0, u8::from(tia.refp0 != 0), tia.vdelp0
            ),
            format!(
                "P1: x={} grp=${:02X} nusiz=${:02X} ref={} vdel={}",
                tia.p1_screen_x(), tia.grp1, tia.nusiz1, u8::from(tia.refp1 != 0), tia.vdelp1
            ),
            format!(
                "M0: x={} en={} lock={} | M1: x={} en={} lock={} | BL: x={} en={} vdel={}",
                tia.m0_screen_x(),
                u8::from(tia.enam0 != 0),
                u8::from(tia.resmp0 != 0),
                tia.m1_screen_x(),
                u8::from(tia.enam1 != 0),
                u8::from(tia.resmp1 != 0),
                tia.bl_screen_x(),
                u8::from(tia.enabl != 0),
                tia.vdelbl,
            ),
            format!(
                "CX: M0P=${:02X} M1P=${:02X} P0FB=${:02X} P1FB=${:02X} M0FB=${:02X} M1FB=${:02X} BLPF=${:02X} PPMM=${:02X}",
                tia.cxm0p, tia.cxm1p, tia.cxp0fb, tia.cxp1fb, tia.cxm0fb, tia.cxm1fb, tia.cxblpf, tia.cxppmm
            ),
        ];

        let extra_registers = vec![
            RegisterEntry::new("TIA_VSYNC", u32::from(tia.vsync), 8),
            RegisterEntry::new("TIA_VBLANK", u32::from(tia.vblank), 8),
            RegisterEntry::new("TIA_CTRLPF", u32::from(tia.ctrlpf), 8),
            RegisterEntry::new("TIA_COLUBK", u32::from(tia.colubk), 8),
            RegisterEntry::new("TIA_COLUPF", u32::from(tia.colupf), 8),
            RegisterEntry::new("TIA_COLUP0", u32::from(tia.colup0), 8),
            RegisterEntry::new("TIA_COLUP1", u32::from(tia.colup1), 8),
            RegisterEntry::new("TIA_PF0", u32::from(tia.pf0), 8),
            RegisterEntry::new("TIA_PF1", u32::from(tia.pf1), 8),
            RegisterEntry::new("TIA_PF2", u32::from(tia.pf2), 8),
            RegisterEntry::new("TIA_AUDC0", u32::from(tia.audio_ch[0].audc), 8),
            RegisterEntry::new("TIA_AUDF0", u32::from(tia.audio_ch[0].audf), 8),
            RegisterEntry::new("TIA_AUDV0", u32::from(tia.audio_ch[0].audv), 8),
            RegisterEntry::new("TIA_AUDC1", u32::from(tia.audio_ch[1].audc), 8),
            RegisterEntry::new("TIA_AUDF1", u32::from(tia.audio_ch[1].audf), 8),
            RegisterEntry::new("TIA_AUDV1", u32::from(tia.audio_ch[1].audv), 8),
            RegisterEntry::new("RIOT_INTIM", u32::from(riot.timer), 8),
            RegisterEntry::new("RIOT_TIMINT", u32::from(riot.peek_reg(0x0285)), 8),
            RegisterEntry::new("RIOT_SWCHA", u32::from(riot.effective_swcha()), 8),
            RegisterEntry::new("RIOT_SWCHB", u32::from(riot.effective_swchb()), 8),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: tia.scanline,
            dot: tia.horiz_clock,
            palettes_rgba,
            tile_atlas_width: 0,
            tile_atlas_height: 0,
            tile_atlas_rgba: Vec::new(),
            oam_summary,
            layers: vec![
                VideoLayerInfo {
                    id: 0,
                    name: String::from("TIA Playfield & Ball"),
                    enabled: (tia.vblank & 0x02) == 0,
                    width: A2600_WIDTH,
                    height: tia.presented_height,
                },
                VideoLayerInfo {
                    id: 1,
                    name: String::from("TIA Players & Missiles"),
                    enabled: (tia.vblank & 0x02) == 0,
                    width: A2600_WIDTH,
                    height: tia.presented_height,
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
            addr: addr & u32::from(self.cpu.address_mask()),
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
