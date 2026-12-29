// SPDX-License-Identifier: MIT
//! Full [`wasmulator_core_api::DebugInspector`] implementation for [`SmsMachine`]:
//! Z80 register read/write (`AF..WZ/I/R/IM/IFF1/IFF2`), side-effect-free Z80 disassembly,
//! inspectable memory regions (`WRAM`, `SRAM`, `CPU_BUS`, `VRAM`, `CRAM`, `IO`),
//! Mode 4 / TMS9918A video debug snapshot, and software breakpoints/watchpoints.

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_z80::{disassemble_at, BusZ80, InterruptMode};

use crate::bus::{DIRTY_PAGE_SRAM_BASE, DIRTY_PAGE_VRAM_BASE, DIRTY_PAGE_WRAM_BASE};
use crate::cartridge::SEGA_SRAM_BYTES;
use crate::machine::SmsMachine;
use crate::profile::SMS_WRAM_BYTES;
use crate::vdp::{CRAM_BYTES, VRAM_BYTES};

/// Static inspectable SMS / Game Gear / SG-1000 memory regions aligned with `SmsParDecoder`
/// (`region 0 = WRAM`, `0x0000..0x1FFF`), Web RAM Search, TUI, and CLI tools.
pub static SMS_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "WRAM",
        base_addr: 0xC000,
        size: SMS_WRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "SRAM",
        base_addr: 0x8000,
        size: SEGA_SRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "CPU_BUS",
        base_addr: 0x0000,
        size: 0x10000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "VRAM",
        base_addr: 0x0000,
        size: VRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "CRAM",
        base_addr: 0x0000,
        size: CRAM_BYTES as u32,
        writable: true,
    },
    MemoryRegionDesc {
        id: 5,
        name: "IO",
        base_addr: 0x0000,
        size: 0x0100,
        writable: false,
    },
];

impl DebugInspector for SmsMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
        if cpu_id != 0 {
            return Vec::new();
        }
        vec![
            RegisterEntry::new("AF", u32::from(self.cpu.af()), 16),
            RegisterEntry::new("BC", u32::from(self.cpu.bc()), 16),
            RegisterEntry::new("DE", u32::from(self.cpu.de()), 16),
            RegisterEntry::new("HL", u32::from(self.cpu.hl()), 16),
            RegisterEntry::new("IX", u32::from(self.cpu.ix), 16),
            RegisterEntry::new("IY", u32::from(self.cpu.iy), 16),
            RegisterEntry::new("SP", u32::from(self.cpu.sp), 16),
            RegisterEntry::new("PC", u32::from(self.cpu.pc), 16),
            RegisterEntry::new("AF'", u32::from(self.cpu.af_), 16),
            RegisterEntry::new("BC'", u32::from(self.cpu.bc_), 16),
            RegisterEntry::new("DE'", u32::from(self.cpu.de_), 16),
            RegisterEntry::new("HL'", u32::from(self.cpu.hl_), 16),
            RegisterEntry::new("I", u32::from(self.cpu.i), 8),
            RegisterEntry::new("R", u32::from(self.cpu.r), 8),
            RegisterEntry::new("IM", u32::from(self.cpu.im.as_u8()), 8),
            RegisterEntry::new("IFF1", u32::from(self.cpu.iff1), 8),
            RegisterEntry::new("IFF2", u32::from(self.cpu.iff2), 8),
            RegisterEntry::new("WZ", u32::from(self.cpu.wz), 16),
            RegisterEntry::new("CYC", (self.cpu.cycles & 0xFFFF_FFFF) as u32, 32),
        ]
    }

    fn write_register(&mut self, cpu_id: u8, name: &str, value: u32) -> bool {
        if cpu_id != 0 {
            return false;
        }
        let v16 = (value & 0xFFFF) as u16;
        let v8 = (value & 0xFF) as u8;
        if name.eq_ignore_ascii_case("AF") {
            self.cpu.set_af(v16);
        } else if name.eq_ignore_ascii_case("BC") {
            self.cpu.set_bc(v16);
        } else if name.eq_ignore_ascii_case("DE") {
            self.cpu.set_de(v16);
        } else if name.eq_ignore_ascii_case("HL") {
            self.cpu.set_hl(v16);
        } else if name.eq_ignore_ascii_case("IX") {
            self.cpu.ix = v16;
        } else if name.eq_ignore_ascii_case("IY") {
            self.cpu.iy = v16;
        } else if name.eq_ignore_ascii_case("SP") {
            self.cpu.sp = v16;
        } else if name.eq_ignore_ascii_case("PC") {
            self.cpu.pc = v16;
        } else if name.eq_ignore_ascii_case("AF'") {
            self.cpu.af_ = v16;
        } else if name.eq_ignore_ascii_case("BC'") {
            self.cpu.bc_ = v16;
        } else if name.eq_ignore_ascii_case("DE'") {
            self.cpu.de_ = v16;
        } else if name.eq_ignore_ascii_case("HL'") {
            self.cpu.hl_ = v16;
        } else if name.eq_ignore_ascii_case("I") {
            self.cpu.i = v8;
        } else if name.eq_ignore_ascii_case("R") {
            self.cpu.r = v8;
        } else if name.eq_ignore_ascii_case("IM") {
            self.cpu.im = InterruptMode::from_u8(v8);
        } else if name.eq_ignore_ascii_case("IFF1") {
            self.cpu.iff1 = v8 != 0;
        } else if name.eq_ignore_ascii_case("IFF2") {
            self.cpu.iff2 = v8 != 0;
        } else if name.eq_ignore_ascii_case("WZ") {
            self.cpu.wz = v16;
        } else {
            return false;
        }
        true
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
            bytes[0..4].copy_from_slice(&ins.bytes);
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
        SMS_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                let len = usize::from(self.bus.effective_profile.wram_mask()) + 1;
                if off >= len {
                    return 0;
                }
                let n = out.len().min(len - off);
                out[..n].copy_from_slice(&self.bus.wram[off..off + n]);
                n
            }
            1 => {
                let Some(cart) = self.bus.cart.as_ref() else {
                    return 0;
                };
                if off >= cart.sram.len() {
                    return 0;
                }
                let n = out.len().min(cart.sram.len() - off);
                out[..n].copy_from_slice(&cart.sram[off..off + n]);
                n
            }
            2 => {
                if off >= 0x10000 {
                    return 0;
                }
                let n = out.len().min(0x10000 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek_mem((off + i) as u16);
                }
                n
            }
            3 => {
                if off >= VRAM_BYTES {
                    return 0;
                }
                let n = out.len().min(VRAM_BYTES - off);
                out[..n].copy_from_slice(&self.bus.vdp.vram[off..off + n]);
                n
            }
            4 => {
                let len = if self.bus.effective_profile.is_game_gear() {
                    CRAM_BYTES
                } else {
                    32
                };
                if off >= len {
                    return 0;
                }
                let n = out.len().min(len - off);
                out[..n].copy_from_slice(&self.bus.vdp.cram[off..off + n]);
                n
            }
            5 => {
                if off >= 0x100 {
                    return 0;
                }
                let n = out.len().min(0x100 - off);
                for (i, slot) in out.iter_mut().take(n).enumerate() {
                    *slot = self.bus.peek_io_port((off + i) as u8);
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
                let len = usize::from(self.bus.effective_profile.wram_mask()) + 1;
                if off >= len {
                    return 0;
                }
                let n = data.len().min(len - off);
                self.bus.wram[off..off + n].copy_from_slice(&data[..n]);
                for p in (off >> 12)..=((off + n.saturating_sub(1)) >> 12) {
                    self.bus.dirty_pages.mark_dirty(DIRTY_PAGE_WRAM_BASE + p);
                }
                n
            }
            1 => {
                let Some(cart) = self.bus.cart.as_mut() else {
                    return 0;
                };
                if off >= cart.sram.len() {
                    return 0;
                }
                let n = data.len().min(cart.sram.len() - off);
                cart.sram[off..off + n].copy_from_slice(&data[..n]);
                cart.sram_used = true;
                cart.ram_dirty = true;
                for p in (off >> 12)..=((off + n.saturating_sub(1)) >> 12) {
                    self.bus.dirty_pages.mark_dirty(DIRTY_PAGE_SRAM_BASE + p);
                }
                n
            }
            2 => {
                if off >= 0x10000 {
                    return 0;
                }
                let n = data.len().min(0x10000 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    self.bus.write_mem((off + i) as u16, b);
                }
                n
            }
            3 => {
                if off >= VRAM_BYTES {
                    return 0;
                }
                let n = data.len().min(VRAM_BYTES - off);
                self.bus.vdp.vram[off..off + n].copy_from_slice(&data[..n]);
                for p in (off >> 12)..=((off + n.saturating_sub(1)) >> 12) {
                    self.bus.dirty_pages.mark_dirty(DIRTY_PAGE_VRAM_BASE + p);
                }
                n
            }
            4 => {
                let len = if self.bus.effective_profile.is_game_gear() {
                    CRAM_BYTES
                } else {
                    32
                };
                if off >= len {
                    return 0;
                }
                let n = data.len().min(len - off);
                self.bus.vdp.cram[off..off + n].copy_from_slice(&data[..n]);
                self.bus.vdp.rebuild_palette_cache();
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let vdp = &self.bus.vdp;
        let palettes_rgba: Vec<u32> = vdp
            .cached_palette_rgba()
            .iter()
            .map(|&rgba| u32::from_le_bytes(rgba))
            .collect();

        let sat_base = (usize::from(vdp.regs[5] & 0x7E)) << 7;
        let mut oam_summary = Vec::with_capacity(64);
        for i in 0..64usize {
            let y = vdp.vram[(sat_base + i) & 0x3FFF];
            let x = vdp.vram[(sat_base + 0x80 + i * 2) & 0x3FFF];
            let tile = vdp.vram[(sat_base + 0x80 + i * 2 + 1) & 0x3FFF];
            oam_summary.push(format!("#{i:02} X:{x:03} Y:{y:03} T:${tile:02X}"));
        }

        let (out_w, out_h) = vdp.output_dimensions();
        let disp_on = (vdp.regs[1] & 0x40) != 0;
        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: String::from("Background"),
                enabled: disp_on,
                width: out_w,
                height: out_h,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from("Sprites"),
                enabled: disp_on,
                width: out_w,
                height: out_h,
            },
        ];

        let mut extra_registers = Vec::with_capacity(18);
        for (i, &val) in vdp.regs.iter().enumerate() {
            extra_registers.push(RegisterEntry::new(
                match i {
                    0 => "R0",
                    1 => "R1",
                    2 => "R2",
                    3 => "R3",
                    4 => "R4",
                    5 => "R5",
                    6 => "R6",
                    7 => "R7",
                    8 => "R8",
                    9 => "R9",
                    _ => "R10",
                },
                u32::from(val),
                8,
            ));
        }
        extra_registers.push(RegisterEntry::new(
            "STATUS",
            u32::from(vdp.peek_status()),
            8,
        ));
        extra_registers.push(RegisterEntry::new(
            "VCNT",
            u32::from(vdp.read_v_counter()),
            8,
        ));
        extra_registers.push(RegisterEntry::new(
            "HCNT",
            u32::from(vdp.read_h_counter()),
            8,
        ));
        extra_registers.push(RegisterEntry::new(
            "MEMCTRL",
            u32::from(self.bus.mem_ctrl),
            8,
        ));
        extra_registers.push(RegisterEntry::new("IOCTRL", u32::from(self.bus.io_ctrl), 8));
        extra_registers.push(RegisterEntry::new(
            "FMCTRL",
            u32::from(self.bus.audio.read_fm_ctrl()),
            8,
        ));

        VideoDebugSnapshot {
            frame: vdp.frame_count,
            scanline: vdp.scanline,
            dot: ((vdp.line_cycle * 3) / 2) as u16,
            palettes_rgba,
            tile_atlas_width: 128,
            tile_atlas_height: 256,
            tile_atlas_rgba: vdp.render_tile_atlas(),
            oam_summary,
            layers,
            extra_registers,
        }
    }

    fn set_breakpoint(&mut self, cpu_id: u8, addr: u32, kind: BreakpointKind) -> u32 {
        let id = self.next_bp_id;
        self.next_bp_id = self.next_bp_id.saturating_add(1);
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
