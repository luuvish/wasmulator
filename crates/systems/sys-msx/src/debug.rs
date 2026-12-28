// SPDX-License-Identifier: MIT
//! Full [`DebugInspector`] implementation for [`MsxMachine`]: Z80 registers (`AF..WZ`),
//! disassembly via `wasmulator_cpu_z80::disassemble_at`, inspectable memory regions
//! (`RAM`, `SLOTS`, `VRAM`, `PALETTE`, `IO`), breakpoints (`Execute`/`Read`/`Write`/`ReadWrite`),
//! and [`VideoDebugSnapshot`] (VDP mode, scroll, palette, sprites, scanline, tile atlas).

use wasmulator_core_api::{
    Breakpoint, BreakpointKind, DebugInspector, DisasmLine, MemoryRegionDesc, RegisterEntry,
    VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_cpu_z80::{disassemble_at, BusZ80, InterruptMode};

use crate::machine::MsxMachine;
use crate::slots::SlotDevice;

/// Static inspectable MSX memory regions aligned with `CheatEngine`, TUI, Web RAM Search, and GDB.
pub static MSX_MEMORY_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "RAM",
        base_addr: 0x0000,
        size: 0x80000, // Up to 512 KiB window (clamped dynamically to active RAM size on read/write)
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "SLOTS",
        base_addr: 0x0000,
        size: 0x10000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "VRAM",
        base_addr: 0x0000,
        size: 0x20000, // 16 KiB on MSX1, 128 KiB on MSX2/2+
        writable: true,
    },
    MemoryRegionDesc {
        id: 3,
        name: "PALETTE",
        base_addr: 0x0000,
        size: 0x0020, // 16 × 2-byte V9938/V9958 RGB333 entries
        writable: true,
    },
    MemoryRegionDesc {
        id: 4,
        name: "IO",
        base_addr: 0x0000,
        size: 0x0100, // 256-port MSX I/O snapshot
        writable: false,
    },
];

impl DebugInspector for MsxMachine {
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
        MSX_MEMORY_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let off = offset as usize;
        match region_id {
            0 => {
                // RAM (64 KiB .. 4 MiB linear system RAM)
                let ram = self.bus.slots.ram();
                if off >= ram.len() {
                    return 0;
                }
                let n = out.len().min(ram.len() - off);
                out[..n].copy_from_slice(&ram[off..off + n]);
                n
            }
            1 => {
                // SLOTS (64 KiB Z80 active slot space, side-effect-free peek)
                if off >= 0x10000 {
                    return 0;
                }
                let n = out.len().min(0x10000 - off);
                for (i, cell) in out.iter_mut().take(n).enumerate() {
                    *cell = self.bus.peek_mem((off + i) as u16);
                }
                n
            }
            2 => {
                // VRAM (16 KiB on MSX1, 128 KiB on MSX2/2+)
                let vram = self.bus.vdp.vram();
                if off >= vram.len() {
                    return 0;
                }
                let n = out.len().min(vram.len() - off);
                out[..n].copy_from_slice(&vram[off..off + n]);
                n
            }
            3 => {
                // PALETTE (16 × 2-byte V9938/V9958 RGB333 format: 0RRR0BBB, 00000GGG)
                if off >= 32 {
                    return 0;
                }
                let pal = self.bus.vdp.palette_rgb333();
                let mut raw = [0u8; 32];
                for (i, &(r, g, b)) in pal.iter().enumerate() {
                    raw[i * 2] = ((r & 7) << 4) | (b & 7);
                    raw[i * 2 + 1] = g & 7;
                }
                let n = out.len().min(32 - off);
                out[..n].copy_from_slice(&raw[off..off + n]);
                n
            }
            4 => {
                // IO (256-port side-effect-free register snapshot)
                if off >= 256 {
                    return 0;
                }
                let n = out.len().min(256 - off);
                for (i, cell) in out.iter_mut().take(n).enumerate() {
                    let port = (off + i) as u8;
                    *cell = self.peek_io_port(port);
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
                let ram_len = self.bus.slots.ram_len();
                if off >= ram_len {
                    return 0;
                }
                let n = data.len().min(ram_len - off);
                self.bus.slots.ram_mut()[off..off + n].copy_from_slice(&data[..n]);
                for byte_off in (off..off + n).step_by(4096) {
                    self.bus.slots.mark_ram_dirty(byte_off);
                }
                if n > 0 {
                    self.bus.slots.mark_ram_dirty(off + n - 1);
                }
                n
            }
            1 => {
                if off >= 0x10000 {
                    return 0;
                }
                let n = data.len().min(0x10000 - off);
                for (i, &b) in data.iter().take(n).enumerate() {
                    let addr = (off + i) as u16;
                    let page = (addr >> 14) as usize;
                    let (pri, sub) = self.bus.slots.active_slot_for_page(page);
                    if matches!(
                        self.bus.slots.device(pri as u8, sub as u8),
                        Some(SlotDevice::PlainRam | SlotDevice::MemoryMapper)
                    ) {
                        self.bus.slots.write(addr, b);
                    }
                }
                n
            }
            2 => {
                let vram_len = self.bus.vdp.vram().len();
                if off >= vram_len {
                    return 0;
                }
                let n = data.len().min(vram_len - off);
                self.bus.vdp.vram_mut()[off..off + n].copy_from_slice(&data[..n]);
                n
            }
            3 => {
                if off >= 32 {
                    return 0;
                }
                let n = data.len().min(32 - off);
                let mut raw = [0u8; 32];
                for (i, &(r, g, b)) in self.bus.vdp.palette_rgb333().iter().enumerate() {
                    raw[i * 2] = ((r & 7) << 4) | (b & 7);
                    raw[i * 2 + 1] = g & 7;
                }
                raw[off..off + n].copy_from_slice(&data[..n]);
                for i in 0..16usize {
                    let r = (raw[i * 2] >> 4) & 7;
                    let b = raw[i * 2] & 7;
                    let g = raw[i * 2 + 1] & 7;
                    self.bus.vdp.set_palette_rgb333_entry(i, r, g, b);
                }
                n
            }
            _ => 0,
        }
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        let vdp = &self.bus.vdp;
        let snap = vdp.inspect();
        let (w, h) = (snap.width, snap.height);

        let palettes_rgba: Vec<u32> = snap
            .palette_rgba
            .iter()
            .map(|&[r, g, b, a]| u32::from_be_bytes([r, g, b, a]))
            .collect();

        let tile_atlas_rgba = vdp.render_pattern_atlas();

        // Summarize all 32 hardware sprite entries from the active Sprite Attribute Table.
        let mode2 = snap.screen_mode.uses_sprite_mode_2();
        let sat = if mode2 {
            vdp.sprite_attr_base_mode2()
        } else {
            vdp.sprite_attr_base_mode1()
        };
        let mut oam_summary = Vec::with_capacity(32);
        for i in 0..32u32 {
            let base = sat + i * 4;
            let y = vdp.vram_read_logical(base);
            let x = vdp.vram_read_logical(base + 1);
            let pat = vdp.vram_read_logical(base + 2);
            let attr = vdp.vram_read_logical(base + 3);
            oam_summary.push(format!(
                "#{i:02} X:{x:03} Y:{y:03} P:${pat:02X} C:${attr:02X}"
            ));
        }

        let display_enabled = (vdp.register(1) & 0x40) != 0;
        let sprites_enabled = display_enabled && (vdp.register(8) & 0x02) == 0;
        let layers = vec![
            VideoLayerInfo {
                id: 0,
                name: format!("Background ({:?})", snap.screen_mode),
                enabled: display_enabled,
                width: w,
                height: h,
            },
            VideoLayerInfo {
                id: 1,
                name: String::from(if mode2 {
                    "Sprites (Mode 2)"
                } else {
                    "Sprites (Mode 1)"
                }),
                enabled: sprites_enabled,
                width: w,
                height: h,
            },
        ];

        let mregs = self.bus.slots.mapper_regs();
        let extra_registers = vec![
            RegisterEntry::new("VDP_R0", u32::from(vdp.register(0)), 8),
            RegisterEntry::new("VDP_R1", u32::from(vdp.register(1)), 8),
            RegisterEntry::new("VDP_R2_PNT", u32::from(vdp.register(2)), 8),
            RegisterEntry::new("VDP_R7_COL", u32::from(vdp.register(7)), 8),
            RegisterEntry::new("VDP_R8", u32::from(vdp.register(8)), 8),
            RegisterEntry::new("VDP_R9", u32::from(vdp.register(9)), 8),
            RegisterEntry::new("VDP_R19_IL", u32::from(vdp.register(19)), 8),
            RegisterEntry::new("VDP_R23_VSC", u32::from(vdp.register(23)), 8),
            RegisterEntry::new("VDP_R25_CTL", u32::from(vdp.register(25)), 8),
            RegisterEntry::new("VDP_R26_HSC", u32::from(vdp.register(26)), 8),
            RegisterEntry::new("VDP_R27_HSF", u32::from(vdp.register(27)), 8),
            RegisterEntry::new("PRI_SLOT", u32::from(self.bus.slots.primary_slot()), 8),
            RegisterEntry::new("MAP_FC", u32::from(mregs[0]), 8),
            RegisterEntry::new("MAP_FD", u32::from(mregs[1]), 8),
            RegisterEntry::new("MAP_FE", u32::from(mregs[2]), 8),
            RegisterEntry::new("MAP_FF", u32::from(mregs[3]), 8),
        ];

        VideoDebugSnapshot {
            frame: snap.frame_count,
            scanline: snap.scanline,
            dot: vdp.line_cycle as u16,
            palettes_rgba,
            tile_atlas_width: 128,
            tile_atlas_height: 128,
            tile_atlas_rgba,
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

impl MsxMachine {
    /// Side-effect-free peek of MSX I/O port space (`$00..=$FF`) for `DebugInspector` region `"IO"`.
    fn peek_io_port(&self, port: u8) -> u8 {
        match port {
            0xA0 => self.bus.audio.psg.address_latch(),
            0xA2 => self.bus.audio.psg.read_data(),
            0xA8..=0xAB => self.bus.ppi.read_port(port - 0xA8),
            0xB4 => self.bus.rtc.address(),
            0xB5 => {
                if self.config.profile.has_rtc() {
                    self.bus.rtc.read_data() & 0x0F
                } else {
                    0xFF
                }
            }
            0xC0 => self.bus.audio.read_y8950_status(),
            0xC4 => self.bus.audio.read_opl4_status(),
            0xF5 => self.bus.system_control,
            0xFC..=0xFF if self.config.profile.has_memory_mapper() => {
                self.bus.slots.read_mapper(port)
            }
            _ => 0xFF,
        }
    }
}
