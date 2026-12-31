// SPDX-License-Identifier: MIT
//! Dual-CPU [`DebugInspector`] implementation for [`NeoGeoMachine`]:
//! - `cpu_id = 0`: Motorola 68000 (`D0..D7`, `A0..A7`, `USP`, `SSP`, `PC`, `SR`, `IRD`, `IRC`)
//! - `cpu_id = 1`: Zilog Z80A Sound CPU (`AF`, `BC`, `DE`, `HL`, `IX`, `IY`, `SP`, `PC`, shadows, `I`, `R`, `IM`, `IFF1/2`, `WZ`)
//! - 8 inspectable memory regions (`0 = WRAM_68K` & `1 = Z80_RAM` aligned 1:1 with
//!   `NeoGeoCheatDecoder` and Web RAM Search, plus `BUS_68K`, `VRAM_LOW`, `VRAM_HIGH`, `PALETTE`,
//!   `MEMCARD`, `NVRAM`)
//! - Structured [`VideoDebugSnapshot`] exposing LSPC2 Fix/Sprite/Palette state, 64 KiB LRU cache
//!   telemetry, and YM2610 FM/SSG/ADPCM-A/ADPCM-B channel telemetry.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_m68k::{disassemble_at as disassemble_m68k, BusM68k, CpuM68k};
use wasmulator_cpu_z80::{disassemble_at as disassemble_z80, CpuZ80, InterruptMode};

use crate::bus::Z80PeekBus;
use crate::lspc2::{LSPC2_PALETTE_ENTRIES, LSPC2_VRAM_HIGH_WORDS, LSPC2_VRAM_LOW_WORDS};
use crate::machine::NeoGeoMachine;
use crate::profile::{
    NEOGEO_DISPLAY_HEIGHT, NEOGEO_MEMCARD_BYTES, NEOGEO_NVRAM_BYTES, NEOGEO_WRAM_BYTES,
    NEOGEO_Z80_RAM_BYTES,
};

/// Static inspectable Neo Geo memory regions:
/// - `region_id = 0`: `WRAM_68K` (`64 KiB` at `$100000`, matching `NEOGEO_CHEAT_REGION_M68K_WRAM`)
/// - `region_id = 1`: `Z80_RAM` (`2 KiB` at `$F800`, matching `NEOGEO_CHEAT_REGION_Z80_RAM`)
pub static NEOGEO_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM_68K",
        base_addr: 0x0010_0000,
        size: NEOGEO_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "Z80_RAM",
        base_addr: 0x0000_F800,
        size: NEOGEO_Z80_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "BUS_68K",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "VRAM_LOW",
        base_addr: 0x0000_0000,
        size: (LSPC2_VRAM_LOW_WORDS * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "VRAM_HIGH",
        base_addr: 0x0000_8000,
        size: (LSPC2_VRAM_HIGH_WORDS * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "PALETTE",
        base_addr: 0x0040_0000,
        size: (LSPC2_PALETTE_ENTRIES * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "MEMCARD",
        base_addr: 0x0080_0000,
        size: NEOGEO_MEMCARD_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "NVRAM",
        base_addr: 0x00D0_0000,
        size: NEOGEO_NVRAM_BYTES as u32,
        writable: true,
    },
];

fn read_m68k_regs(cpu: &CpuM68k) -> Vec<RegisterEntry> {
    vec![
        RegisterEntry::new("D0", cpu.d[0], 32),
        RegisterEntry::new("D1", cpu.d[1], 32),
        RegisterEntry::new("D2", cpu.d[2], 32),
        RegisterEntry::new("D3", cpu.d[3], 32),
        RegisterEntry::new("D4", cpu.d[4], 32),
        RegisterEntry::new("D5", cpu.d[5], 32),
        RegisterEntry::new("D6", cpu.d[6], 32),
        RegisterEntry::new("D7", cpu.d[7], 32),
        RegisterEntry::new("A0", cpu.a[0], 32),
        RegisterEntry::new("A1", cpu.a[1], 32),
        RegisterEntry::new("A2", cpu.a[2], 32),
        RegisterEntry::new("A3", cpu.a[3], 32),
        RegisterEntry::new("A4", cpu.a[4], 32),
        RegisterEntry::new("A5", cpu.a[5], 32),
        RegisterEntry::new("A6", cpu.a[6], 32),
        RegisterEntry::new("A7", cpu.a[7], 32),
        RegisterEntry::new("USP", cpu.usp(), 32),
        RegisterEntry::new("SSP", cpu.ssp(), 32),
        RegisterEntry::new("PC", cpu.pc, 32),
        RegisterEntry::new("SR", u32::from(cpu.sr), 16),
        RegisterEntry::new("IRD", u32::from(cpu.ird), 16),
        RegisterEntry::new("IRC", u32::from(cpu.irc), 16),
        RegisterEntry::new("CYC", (cpu.total_cycles & 0xFFFF_FFFF) as u32, 32),
    ]
}

fn read_z80_regs(cpu: &CpuZ80) -> Vec<RegisterEntry> {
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
        RegisterEntry::new("CYC", (cpu.cycles & 0xFFFF_FFFF) as u32, 32),
    ]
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

impl DebugInspector for NeoGeoMachine {
    fn cpu_count(&self) -> u8 {
        2
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            0 => read_m68k_regs(&self.m68k),
            1 => read_z80_regs(&self.z80),
            _ => Vec::new(),
        }
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        match cpu_id {
            0 => {
                if name.len() == 2 {
                    let b = name.as_bytes();
                    let kind = b[0].to_ascii_uppercase();
                    if b[1].is_ascii_digit() {
                        let idx = usize::from(b[1] - b'0');
                        if idx < 8 {
                            if kind == b'D' {
                                self.m68k.d[idx] = value;
                                return true;
                            } else if kind == b'A' {
                                self.m68k.a[idx] = value;
                                self.m68k.sync_stack_pointers();
                                return true;
                            }
                        }
                    }
                }
                if name.eq_ignore_ascii_case("PC") {
                    let _ = self.m68k.set_pc_and_prefetch(&mut self.bus, value);
                    true
                } else if name.eq_ignore_ascii_case("SR") {
                    self.m68k.set_sr(value as u16);
                    true
                } else if name.eq_ignore_ascii_case("USP") {
                    self.m68k.set_usp(value);
                    true
                } else if name.eq_ignore_ascii_case("SSP") {
                    self.m68k.set_ssp(value);
                    true
                } else {
                    false
                }
            }
            1 => write_z80_reg(&mut self.z80, name, value),
            _ => false,
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        let mut out = Vec::with_capacity(count);
        match cpu_id {
            0 => {
                let mut cur = addr & 0x00FF_FFFE;
                for _ in 0..count {
                    let ins = disassemble_m68k(&self.bus, cur);
                    let mut bytes = [0u8; 8];
                    let copy_len = usize::from(ins.len).min(8);
                    for i in 0..(copy_len / 2) {
                        let [hi, lo] = ins.words[i].to_be_bytes();
                        bytes[i * 2] = hi;
                        bytes[i * 2 + 1] = lo;
                    }
                    out.push(DisasmLine {
                        addr: cur,
                        bytes,
                        byte_len: copy_len as u8,
                        text: ins.format_text(),
                    });
                    cur = cur.wrapping_add(u32::from(ins.len.max(2))) & 0x00FF_FFFF;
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
        NEOGEO_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        match region_id {
            0 => {
                let start = offset as usize;
                if start >= NEOGEO_WRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(NEOGEO_WRAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.wram[start..start + n]);
                n
            }
            1 => {
                let start = offset as usize;
                if start >= NEOGEO_Z80_RAM_BYTES {
                    return 0;
                }
                let n = out.len().min(NEOGEO_Z80_RAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.z80_ram[start..start + n]);
                n
            }
            2 => {
                let mut read = 0usize;
                for (i, slot) in out.iter_mut().enumerate() {
                    let a = offset.wrapping_add(i as u32);
                    if a > 0x00FF_FFFF {
                        break;
                    }
                    *slot = self.bus.peek8(a);
                    read += 1;
                }
                read
            }
            3 => read_words_be(&self.bus.lspc2.vram_low, offset, out),
            4 => read_words_be(&self.bus.lspc2.vram_high, offset, out),
            5 => {
                let bank = usize::from(self.bus.lspc2.palette_bank & 1);
                read_words_be(&self.bus.lspc2.palette_ram[bank], offset, out)
            }
            6 => {
                let start = offset as usize;
                if start >= NEOGEO_MEMCARD_BYTES {
                    return 0;
                }
                let n = out.len().min(NEOGEO_MEMCARD_BYTES - start);
                out[..n].copy_from_slice(&self.bus.memcard[start..start + n]);
                n
            }
            7 => {
                let start = offset as usize;
                if start >= NEOGEO_NVRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(NEOGEO_NVRAM_BYTES - start);
                out[..n].copy_from_slice(&self.bus.nvram[start..start + n]);
                n
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        match region_id {
            0 => {
                let start = offset as usize;
                if start >= NEOGEO_WRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(NEOGEO_WRAM_BYTES - start);
                for (i, &b) in data[..n].iter().enumerate() {
                    let pos = start + i;
                    self.bus.wram[pos] = b;
                    self.bus.dirty_pages.mark_addr_dirty(pos as u32);
                }
                n
            }
            1 => {
                let start = offset as usize;
                if start >= NEOGEO_Z80_RAM_BYTES {
                    return 0;
                }
                let n = data.len().min(NEOGEO_Z80_RAM_BYTES - start);
                self.bus.z80_ram[start..start + n].copy_from_slice(&data[..n]);
                n
            }
            2 => {
                let mut written = 0usize;
                for (i, &b) in data.iter().enumerate() {
                    let a = offset.wrapping_add(i as u32);
                    if a > 0x00FF_FFFF {
                        break;
                    }
                    self.bus.write8(a, b);
                    written += 1;
                }
                written
            }
            3 => write_words_be(&mut self.bus.lspc2.vram_low, offset, data),
            4 => write_words_be(&mut self.bus.lspc2.vram_high, offset, data),
            5 => {
                let bank = usize::from(self.bus.lspc2.palette_bank & 1);
                let n = write_words_be(&mut self.bus.lspc2.palette_ram[bank], offset, data);
                if n > 0 {
                    self.bus.lspc2.rebuild_palette_luts();
                }
                n
            }
            6 => {
                let start = offset as usize;
                if start >= NEOGEO_MEMCARD_BYTES {
                    return 0;
                }
                let n = data.len().min(NEOGEO_MEMCARD_BYTES - start);
                self.bus.memcard[start..start + n].copy_from_slice(&data[..n]);
                if n > 0 {
                    self.bus.memcard_dirty = true;
                }
                n
            }
            7 => {
                let start = offset as usize;
                if start >= NEOGEO_NVRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(NEOGEO_NVRAM_BYTES - start);
                self.bus.nvram[start..start + n].copy_from_slice(&data[..n]);
                if n > 0 {
                    self.bus.nvram_dirty = true;
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let lspc = &self.bus.lspc2;
        let w = self.bus.config.output_width();
        let h = NEOGEO_DISPLAY_HEIGHT;

        // Render first 256 Fix tiles (16×16 tiles = 128×128 RGBA) using active Palette 0.
        const ATLAS_TILES: usize = 16;
        const ATLAS_W: usize = ATLAS_TILES * 8;
        const ATLAS_H: usize = ATLAS_TILES * 8;
        let mut atlas = vec![0u8; ATLAS_W * ATLAS_H * 4];
        let srom: &[u8] = if !lspc.use_bios_fix && !self.bus.cart.s_rom.is_empty() {
            &self.bus.cart.s_rom
        } else {
            &self.bus.bios_sfix
        };
        let pal_rgba = lspc.palette_rgba_u32();
        if srom.len() >= 32 {
            for tile in 0..(ATLAS_TILES * ATLAS_TILES) {
                let tx = (tile % ATLAS_TILES) * 8;
                let ty = (tile / ATLAS_TILES) * 8;
                let base = (tile * 32) % srom.len();
                if base + 32 > srom.len() {
                    continue;
                }
                let t = &srom[base..base + 32];
                for row in 0..8usize {
                    let b01 = t[16 + row];
                    let b23 = t[24 + row];
                    let b45 = t[row];
                    let b67 = t[8 + row];
                    let px = [
                        b01 & 0x0F,
                        b01 >> 4,
                        b23 & 0x0F,
                        b23 >> 4,
                        b45 & 0x0F,
                        b45 >> 4,
                        b67 & 0x0F,
                        b67 >> 4,
                    ];
                    for (col, &ci) in px.iter().enumerate() {
                        let rgba = pal_rgba[usize::from(ci)].to_le_bytes();
                        let off = ((ty + row) * ATLAS_W + (tx + col)) * 4;
                        atlas[off..off + 4].copy_from_slice(&rgba);
                    }
                }
            }
        }

        // Summarize first 16 active sprites (`SCB2/3/4`)
        let mut oam_summary = Vec::with_capacity(16);
        for s in 1..=16usize {
            let scb2 = lspc.vram_high[s];
            let scb3 = lspc.vram_high[0x200 + s];
            let scb4 = lspc.vram_high[0x400 + s];
            let x = (scb4 >> 7) & 0x1FF;
            let raw_y = (scb3 >> 7) & 0x1FF;
            let sticky = (scb3 & 0x0040) != 0;
            let height = scb3 & 0x3F;
            let hs = (scb2 >> 8) & 0x0F;
            let vs = scb2 & 0xFF;
            let tile0 = lspc.vram_low[s * 64];
            oam_summary.push(format!(
                "SPR#{s:03} x={x} y={} h={height} {} sh={hs:X}/{vs:02X} t0={tile0:04X}",
                496u16.wrapping_sub(raw_y) & 0x1FF,
                if sticky { "STICKY" } else { "CHAIN0" }
            ));
        }

        // Collect LSPC2, LRU cache, and YM2610 FM/SSG/ADPCM-A/ADPCM-B telemetry registers.
        let ym = &self.bus.audio.ym2610;
        let adpcm_a_active: u32 = ym.adpcm_a().map_or(0, |a| {
            let mut mask = 0u32;
            for (i, ch) in a.channels.iter().enumerate() {
                if ch.active {
                    mask |= 1u32 << i;
                }
            }
            mask
        });
        let adpcm_b_busy: u32 = ym.adpcm_b_ym2610().map_or(0, |b| u32::from(b.is_busy()));
        let ssg_a_tone: u32 = ym.psg().map_or(0, |p| u32::from(p.tone_period(0)));
        let c_stats = self.bus.cart.c_cache_stats();
        let v1_stats = self.bus.cart.v1_cache_stats();

        let extra_registers = vec![
            RegisterEntry::new("LSPC_MODE", u32::from(lspc.lspc_mode), 16),
            RegisterEntry::new("LSPC_VCNT", u32::from(lspc.vcounter()), 16),
            RegisterEntry::new("LSPC_AA", u32::from(lspc.aa_counter), 8),
            RegisterEntry::new("LSPC_TMR", lspc.timer_counter, 32),
            RegisterEntry::new("LSPC_IRQ", u32::from(lspc.irq_pending), 8),
            RegisterEntry::new("PAL_BANK", u32::from(lspc.palette_bank), 8),
            RegisterEntry::new("SHADOW", u32::from(lspc.shadow_mode), 8),
            RegisterEntry::new("MAX_SPR_LN", u32::from(lspc.max_sprites_on_line), 16),
            RegisterEntry::new("P_BANK", u32::from(self.bus.p_bank), 8),
            RegisterEntry::new("SND_CMD", u32::from(self.bus.sound_cmd), 8),
            RegisterEntry::new("SND_REPLY", u32::from(self.bus.sound_reply), 8),
            RegisterEntry::new("YM_STAT0", u32::from(ym.read_status()), 8),
            RegisterEntry::new("YM_STAT1", u32::from(ym.read_status_ext()), 8),
            RegisterEntry::new("YM_SSG_A", ssg_a_tone, 16),
            RegisterEntry::new("YM_ADPCMA", adpcm_a_active, 8),
            RegisterEntry::new("YM_ADPCMB", adpcm_b_busy, 8),
            RegisterEntry::new("C_LRU_HIT", (c_stats.hits & 0xFFFF_FFFF) as u32, 32),
            RegisterEntry::new("C_LRU_MISS", (c_stats.misses & 0xFFFF_FFFF) as u32, 32),
            RegisterEntry::new("V_LRU_HIT", (v1_stats.hits & 0xFFFF_FFFF) as u32, 32),
        ];

        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: lspc.current_line,
            dot: lspc.line_pixel,
            palettes_rgba: pal_rgba,
            tile_atlas_width: ATLAS_W as u16,
            tile_atlas_height: ATLAS_H as u16,
            tile_atlas_rgba: atlas,
            oam_summary,
            layers: vec![
                VideoLayerInfo {
                    id: 0,
                    name: String::from("LSPC2 Sprites (380)"),
                    enabled: true,
                    width: w,
                    height: h,
                },
                VideoLayerInfo {
                    id: 1,
                    name: String::from("LSPC2 Fix Layer (40x32)"),
                    enabled: true,
                    width: w,
                    height: h,
                },
            ],
            extra_registers,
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
}

fn read_words_be(words: &[u16], offset: u32, out: &mut [u8]) -> usize {
    let total = words.len() * 2;
    let start = offset as usize;
    if start >= total {
        return 0;
    }
    let n = out.len().min(total - start);
    for (i, slot) in out[..n].iter_mut().enumerate() {
        let pos = start + i;
        let w = words[pos / 2];
        *slot = if (pos & 1) == 0 {
            (w >> 8) as u8
        } else {
            w as u8
        };
    }
    n
}

fn write_words_be(words: &mut [u16], offset: u32, data: &[u8]) -> usize {
    let total = words.len() * 2;
    let start = offset as usize;
    if start >= total {
        return 0;
    }
    let n = data.len().min(total - start);
    for (i, &b) in data[..n].iter().enumerate() {
        let pos = start + i;
        let idx = pos / 2;
        let cur = words[idx];
        words[idx] = if (pos & 1) == 0 {
            (u16::from(b) << 8) | (cur & 0x00FF)
        } else {
            (cur & 0xFF00) | u16::from(b)
        };
    }
    n
}
