// SPDX-License-Identifier: MIT
//! Triple-CPU [`DebugInspector`] implementation for [`McdMachine`]:
//! - `cpu_id = 0`: Main Motorola 68000 (`7.67 MHz` / `7.60 MHz`)
//! - `cpu_id = 1`: Sub Motorola 68000 (`12.5 MHz`)
//! - `cpu_id = 2`: Zilog Z80 Sound Sub-CPU (`3.58 MHz` / `3.55 MHz`)
//! - 12 inspectable memory regions (`0 = MAIN_WRAM`, `1 = PRG_RAM`, `2 = WORD_RAM` matching
//!   `McdActionReplayDecoder` & Web RAM Search 1:1, plus PCM RAM, MD VRAM/CRAM, Z80 RAM,
//!   Internal BRAM, Cart BRAM, CDC 16 KiB RAM, Main 68k Bus, and Sub 68k Bus).
//! - Structured [`VideoDebugSnapshot`] exposing MD CRAM palettes, VRAM tile atlas, VDP planes,
//!   Gate Array IPC (`COMFLAGS`/`COMCMD`/`COMSTAT`, `1M`/`2M` Word RAM), ASIC Stamp Blitter,
//!   CDD/CDC telemetry, and Ricoh RF5C164 + CD-DA + YM2612 + PSG status.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_m68k::{disassemble_at as disassemble_m68k, BusM68k, CpuM68k};
use wasmulator_cpu_z80::{disassemble_at as disassemble_z80, CpuZ80, InterruptMode};
use wasmulator_md::{
    MdExpandedBus, MdExpandedPeekBus, MdExpandedZ80PeekBus, MdVdp, MD_WRAM_BYTES, MD_Z80_RAM_BYTES,
    VDP_CRAM_ENTRIES, VDP_VRAM_BYTES,
};

use crate::bus::{McdM68kBus, McdM68kPeekBus, McdSubBus, McdSubPeekBus};
use crate::machine::McdMachine;
use crate::profile::{
    MCD_BRAM_CART_BYTES, MCD_BRAM_INTERNAL_BYTES, MCD_CDC_RAM_BYTES, MCD_PCM_RAM_BYTES,
    MCD_PRG_RAM_BYTES, MCD_WORD_RAM_BYTES,
};

/// Static inspectable Sega Mega-CD memory regions (`region_id = 0` Main WRAM, `1` PRG-RAM,
/// `2` Word RAM matching `McdActionReplayDecoder` & `CheatEngine` 1:1!).
pub static MCD_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "MAIN_WRAM",
        base_addr: 0x00FF_0000,
        size: MD_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "PRG_RAM",
        base_addr: 0x0000_0000,
        size: MCD_PRG_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "WORD_RAM",
        base_addr: 0x0020_0000,
        size: MCD_WORD_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "PCM_RAM",
        base_addr: 0x0000_0000,
        size: MCD_PCM_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "MD_VRAM",
        base_addr: 0x0000_0000,
        size: VDP_VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "MD_CRAM",
        base_addr: 0x0000_0000,
        size: (VDP_CRAM_ENTRIES * 2) as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 6,
        name: "Z80_RAM",
        base_addr: 0x0000_0000,
        size: MD_Z80_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 7,
        name: "BRAM_INT",
        base_addr: 0x00FE_0000,
        size: MCD_BRAM_INTERNAL_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 8,
        name: "BRAM_CART",
        base_addr: 0x0060_0000,
        size: MCD_BRAM_CART_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 9,
        name: "CDC_RAM",
        base_addr: 0x0000_0000,
        size: MCD_CDC_RAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 10,
        name: "BUS_MAIN_68K",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 11,
        name: "BUS_SUB_68K",
        base_addr: 0x0000_0000,
        size: 0x0100_0000,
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

fn write_m68k_reg_common<B: BusM68k>(
    cpu: &mut CpuM68k,
    bus: &mut B,
    name: &str,
    value: u32,
) -> bool {
    if name.len() == 2 {
        let b = name.as_bytes();
        let kind = b[0].to_ascii_uppercase();
        if b[1].is_ascii_digit() {
            let idx = usize::from(b[1] - b'0');
            if idx < 8 {
                if kind == b'D' {
                    cpu.d[idx] = value;
                    return true;
                } else if kind == b'A' {
                    cpu.a[idx] = value;
                    cpu.sync_stack_pointers();
                    return true;
                }
            }
        }
    }
    if name.eq_ignore_ascii_case("PC") {
        let _ = cpu.set_pc_and_prefetch(bus, value);
        true
    } else if name.eq_ignore_ascii_case("SR") {
        cpu.set_sr(value as u16);
        true
    } else if name.eq_ignore_ascii_case("USP") {
        cpu.set_usp(value);
        true
    } else if name.eq_ignore_ascii_case("SSP") {
        cpu.set_ssp(value);
        true
    } else {
        false
    }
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

impl DebugInspector for McdMachine {
    fn cpu_count(&self) -> u8 {
        3
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        match cpu_id {
            0 => read_m68k_regs(&self.main_m68k),
            1 => read_m68k_regs(&self.sub_m68k),
            2 => read_z80_regs(&self.z80),
            _ => Vec::new(),
        }
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        match cpu_id {
            0 => {
                let mut bus = McdM68kBus::Main(MdExpandedBus::new(&mut self.md, &mut self.exp));
                write_m68k_reg_common(&mut self.main_m68k, &mut bus, name, value)
            }
            1 => {
                let mut sbus = McdM68kBus::Sub(McdSubBus { exp: &mut self.exp });
                write_m68k_reg_common(&mut self.sub_m68k, &mut sbus, name, value)
            }
            2 => write_z80_reg(&mut self.z80, name, value),
            _ => false,
        }
    }

    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
        let mut out = Vec::with_capacity(count);
        match cpu_id {
            0 | 1 => {
                let peek = if cpu_id == 0 {
                    McdM68kPeekBus::Main(MdExpandedPeekBus {
                        md: &self.md,
                        exp: &self.exp,
                    })
                } else {
                    McdM68kPeekBus::Sub(McdSubPeekBus { exp: &self.exp })
                };
                let mut cur = addr & 0x00FF_FFFE;
                for _ in 0..count {
                    let ins = disassemble_m68k(&peek, cur);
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
            2 => {
                let peek = MdExpandedZ80PeekBus {
                    md: &self.md,
                    exp: &self.exp,
                };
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
        MCD_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => copy_slice(&self.md.wram[..], off, out),
            1 => copy_slice(&self.exp.prg_ram[..], off, out),
            2 => copy_slice(&self.exp.word_ram[..], off, out),
            3 => copy_slice(&self.exp.rf5c68.wave_ram()[..], off, out),
            4 => copy_slice(&self.md.vdp.vram[..], off, out),
            5 => {
                let total = VDP_CRAM_ENTRIES * 2;
                let n = out.len().min(total.saturating_sub(off));
                for (i, dst) in out.iter_mut().take(n).enumerate() {
                    let idx = (off + i) >> 1;
                    let [hi, lo] = self.md.vdp.cram[idx].to_be_bytes();
                    *dst = if ((off + i) & 1) == 0 { hi } else { lo };
                }
                n
            }
            6 => copy_slice(&self.md.z80_ram[..], off, out),
            7 => copy_slice(&self.exp.bram.internal[..], off, out),
            8 => copy_slice(&self.exp.bram.cart[..], off, out),
            9 => copy_slice(&self.exp.cdc.ram[..], off, out),
            10 => {
                let peek = MdExpandedPeekBus {
                    md: &self.md,
                    exp: &self.exp,
                };
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = peek.peek8(offset.wrapping_add(i as u32) & 0x00FF_FFFF);
                }
                out.len()
            }
            11 => {
                let peek = McdSubPeekBus { exp: &self.exp };
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = peek.peek8(offset.wrapping_add(i as u32) & 0x00FF_FFFF);
                }
                out.len()
            }
            _ => 0,
        }
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                let n = write_slice(&mut self.md.wram[..], off, data);
                for i in 0..n {
                    self.md.dirty_pages.mark_addr_dirty((off + i) as u32);
                }
                n
            }
            1 => {
                let n = write_slice(&mut self.exp.prg_ram[..], off, data);
                for i in 0..n {
                    self.exp.prg_dirty.mark_addr_dirty((off + i) as u32);
                }
                n
            }
            2 => {
                let n = write_slice(&mut self.exp.word_ram[..], off, data);
                for i in 0..n {
                    self.exp.word_dirty.mark_addr_dirty((off + i) as u32);
                }
                n
            }
            3 => {
                let n = write_slice(&mut self.exp.rf5c68.wave_ram_mut()[..], off, data);
                for i in 0..n {
                    self.exp.pcm_dirty.mark_addr_dirty((off + i) as u32);
                }
                n
            }
            4 => write_slice(&mut self.md.vdp.vram[..], off, data),
            5 => {
                let total = VDP_CRAM_ENTRIES * 2;
                let n = data.len().min(total.saturating_sub(off));
                for (i, &b) in data.iter().take(n).enumerate() {
                    let idx = (off + i) >> 1;
                    let mut pair = self.md.vdp.cram[idx].to_be_bytes();
                    pair[(off + i) & 1] = b;
                    self.md.vdp.cram[idx] = u16::from_be_bytes(pair) & 0x0EEE;
                }
                if n > 0 {
                    self.md.vdp.rebuild_cram_luts();
                }
                n
            }
            6 => {
                let n = write_slice(&mut self.md.z80_ram[..], off, data);
                for i in 0..n {
                    self.exp.z80_dirty_pages |= 1u8 << (((off + i) >> 12) & 1);
                }
                n
            }
            7 => {
                let n = write_slice(&mut self.exp.bram.internal[..], off, data);
                if n > 0 {
                    self.exp.bram.internal_dirty = true;
                }
                n
            }
            8 => {
                let n = write_slice(&mut self.exp.bram.cart[..], off, data);
                if n > 0 {
                    self.exp.bram.cart_dirty = true;
                }
                n
            }
            9 => write_slice(&mut self.exp.cdc.ram[..], off, data),
            10 => {
                let mut bus = MdExpandedBus::new(&mut self.md, &mut self.exp);
                for (i, &b) in data.iter().enumerate() {
                    bus.write8(offset.wrapping_add(i as u32) & 0x00FF_FFFF, b);
                }
                data.len()
            }
            11 => {
                let mut sbus = McdSubBus { exp: &mut self.exp };
                for (i, &b) in data.iter().enumerate() {
                    sbus.write8(offset.wrapping_add(i as u32) & 0x00FF_FFFF, b);
                }
                data.len()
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
        let vdp = &self.md.vdp;
        let palettes_rgba = vdp.palette_rgba_u32();

        // Build compact 16×16 tile atlas (128×128 RGBA) from the first 256 VRAM tiles.
        let atlas_w = 128u16;
        let atlas_h = 128u16;
        let mut tile_atlas_rgba = vec![0u8; usize::from(atlas_w) * usize::from(atlas_h) * 4];
        for tile in 0..256usize {
            let tx = (tile & 15) * 8;
            let ty = (tile >> 4) * 8;
            let base = tile * 32;
            for row in 0..8usize {
                for col in 0..4usize {
                    let b = vdp.vram[base + row * 4 + col];
                    let hi = usize::from(b >> 4);
                    let lo = usize::from(b & 0x0F);
                    let c0 = MdVdp::cram_word_to_rgba(vdp.cram[hi], 1);
                    let c1 = MdVdp::cram_word_to_rgba(vdp.cram[lo], 1);
                    let p0 = ((ty + row) * usize::from(atlas_w) + tx + col * 2) * 4;
                    tile_atlas_rgba[p0..p0 + 4].copy_from_slice(&c0);
                    tile_atlas_rgba[p0 + 4..p0 + 8].copy_from_slice(&c1);
                }
            }
        }

        let g = &self.exp.gate;
        let a = &self.exp.asic;
        let cdd = &self.exp.cdd;
        let cdc = &self.exp.cdc;
        let active_pcm_ch = (0..8)
            .filter(|&ch| self.exp.rf5c68.channel(ch).is_some_and(|c| c.is_enabled()))
            .count();

        let mut extra_registers = vec![
            RegisterEntry::new("GA_MAIN_CTL", u32::from(g.read_main_ctrl16()), 16),
            RegisterEntry::new("GA_MEM_MODE", u32::from(g.read_main_mem_mode16()), 16),
            RegisterEntry::new("GA_HINT_VEC", u32::from(g.hint_vector), 16),
            RegisterEntry::new("GA_STOPWATCH", u32::from(g.stopwatch), 12),
            RegisterEntry::new("GA_TIMER", u32::from(g.timer_reload), 8),
            RegisterEntry::new("GA_IRQ_MASK", u32::from(g.irq_mask), 8),
            RegisterEntry::new("GA_IRQ_PEND", u32::from(g.irq_pending), 8),
            RegisterEntry::new(
                "COMFLAGS",
                (u32::from(g.com_flag_main) << 8) | u32::from(g.com_flag_sub),
                16,
            ),
            RegisterEntry::new("ASIC_STAMP", u32::from(a.read_stamp_size()), 16),
            RegisterEntry::new("ASIC_HDOTS", u32::from(a.img_hdots), 16),
            RegisterEntry::new("ASIC_VDOTS", u32::from(a.img_vdots), 16),
            RegisterEntry::new("CDD_STAT", u32::from(cdd.status), 8),
            RegisterEntry::new("CDD_LBA", cdd.current_lba, 32),
            RegisterEntry::new("CDD_FADER", u32::from(cdd.fader_volume), 16),
            RegisterEntry::new("CDC_MODE", u32::from(cdc.read_mode16()), 16),
            RegisterEntry::new("CDC_PT", u32::from(cdc.pt), 16),
            RegisterEntry::new("PCM_CTRL", u32::from(self.exp.rf5c68.ctrl_reg()), 8),
            RegisterEntry::new(
                "PCM_ON",
                u32::from(self.exp.rf5c68.active_channel_mask()),
                8,
            ),
            RegisterEntry::new("MD_VDP_STAT", u32::from(vdp.peek_control()), 16),
            RegisterEntry::new("YM_STAT", u32::from(self.md.audio.read_ym2612_status()), 8),
            RegisterEntry::new("Z80_BANK", u32::from(self.md.z80_bank), 16),
        ];
        for i in 0..8 {
            extra_registers.push(RegisterEntry::new(
                match i {
                    0 => "COMCMD0",
                    1 => "COMCMD1",
                    2 => "COMCMD2",
                    3 => "COMCMD3",
                    4 => "COMCMD4",
                    5 => "COMCMD5",
                    6 => "COMCMD6",
                    _ => "COMCMD7",
                },
                u32::from(g.com_cmd[i]),
                16,
            ));
            extra_registers.push(RegisterEntry::new(
                match i {
                    0 => "COMSTAT0",
                    1 => "COMSTAT1",
                    2 => "COMSTAT2",
                    3 => "COMSTAT3",
                    4 => "COMSTAT4",
                    5 => "COMSTAT5",
                    6 => "COMSTAT6",
                    _ => "COMSTAT7",
                },
                u32::from(g.com_stat[i]),
                16,
            ));
        }

        let oam_summary = vec![
            format!(
                "Gate Array {} MODE={} RET={} DMNA={} FLAGS={:02X}:{:02X}",
                if g.sub_can_run() {
                    "SUB RUN"
                } else {
                    "SUB HOLD"
                },
                if g.word_ram_1m { "1M" } else { "2M" },
                u8::from(g.ret),
                u8::from(g.dmna),
                g.com_flag_main,
                g.com_flag_sub,
            ),
            format!(
                "ASIC GRON={} blits={} {}x{} {}x{}",
                u8::from(a.busy),
                a.completed_blits,
                if (a.stamp_size & 2) != 0 { 32 } else { 16 },
                if (a.stamp_size & 2) != 0 { 32 } else { 16 },
                a.img_hdots,
                a.img_vdots,
            ),
            format!(
                "CDD stat={:X} LBA={} fader={} CDC sec={} dma={}B PCM en={} ch={}/8 bank={}",
                cdd.status,
                cdd.current_lba,
                cdd.fader_volume,
                cdc.sectors_decoded,
                cdc.dma_bytes_transferred,
                u8::from(self.exp.rf5c68.sound_enabled()),
                active_pcm_ch,
                self.exp.rf5c68.current_wave_bank(),
            ),
        ];

        let w = vdp.active_width();
        let h = vdp.active_height();
        VideoDebugSnapshot {
            frame: self.frame_number,
            scanline: vdp.current_line,
            dot: vdp.line_master_pos,
            palettes_rgba,
            tile_atlas_width: atlas_w,
            tile_atlas_height: atlas_h,
            tile_atlas_rgba,
            oam_summary,
            layers: vec![
                VideoLayerInfo {
                    id: 0,
                    name: String::from("MD Plane A"),
                    enabled: vdp.display_enabled(),
                    width: w,
                    height: h,
                },
                VideoLayerInfo {
                    id: 1,
                    name: String::from("MD Plane B"),
                    enabled: vdp.display_enabled(),
                    width: w,
                    height: h,
                },
                VideoLayerInfo {
                    id: 2,
                    name: String::from("MD Sprites"),
                    enabled: vdp.display_enabled(),
                    width: w,
                    height: h,
                },
                VideoLayerInfo {
                    id: 3,
                    name: format!(
                        "MCD ASIC ({})",
                        if g.word_ram_1m {
                            "1M Swizzle"
                        } else {
                            "2M Stamp"
                        }
                    ),
                    enabled: a.busy || a.completed_blits > 0 || g.word_ram_1m,
                    width: a.img_hdots.max(w),
                    height: a.img_vdots.max(h),
                },
            ],
            extra_registers,
        }
    }
}

fn copy_slice(src: &[u8], off: usize, out: &mut [u8]) -> usize {
    if off >= src.len() {
        return 0;
    }
    let n = out.len().min(src.len() - off);
    out[..n].copy_from_slice(&src[off..off + n]);
    n
}

fn write_slice(dst: &mut [u8], off: usize, data: &[u8]) -> usize {
    if off >= dst.len() {
        return 0;
    }
    let n = data.len().min(dst.len() - off);
    dst[off..off + n].copy_from_slice(&data[..n]);
    n
}
