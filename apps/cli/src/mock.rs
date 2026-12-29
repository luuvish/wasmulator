// SPDX-License-Identifier: MIT
//! Built-in deterministic clean-room mock `Machine` + `DebugInspector` for unit testing
//! CLI subcommands, TUI panels, GDB RSP, Rewind/SaveState determinism, and suite runners.

use wasmulator_core_api::{
    button_bits, BlockStorage, Breakpoint, BreakpointKind, ButtonDescriptor, CheatKind, CheatTable,
    CoreError, CpuTraceRecord, DebugInspector, DebugProbe, DisasmLine, DisplayDescriptor,
    FrameContext, FrameStats, InputDeviceKind, InputPortDescriptor, InterlaceField, Machine,
    MediaSlotDescriptor, MemoryRegionDesc, PixelFormat, RegisterEntry, ResetKind, SaveStateReader,
    SaveStateWriter, StepStats, SystemDescriptor, SystemId, VideoDebugSnapshot, VideoLayerInfo,
};
use wasmulator_runtime_common::{sha256, DirtyPageBitset, PAGE_SIZE};

const MOCK_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: 0,
        id: "up",
        label: "Up",
    },
    ButtonDescriptor {
        bit: 1,
        id: "down",
        label: "Down",
    },
    ButtonDescriptor {
        bit: 2,
        id: "left",
        label: "Left",
    },
    ButtonDescriptor {
        bit: 3,
        id: "right",
        label: "Right",
    },
    ButtonDescriptor {
        bit: 4,
        id: "a",
        label: "A",
    },
    ButtonDescriptor {
        bit: 5,
        id: "b",
        label: "B",
    },
    ButtonDescriptor {
        bit: 10,
        id: "select",
        label: "Select",
    },
    ButtonDescriptor {
        bit: 11,
        id: "start",
        label: "Start",
    },
];

static MOCK_NES_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Nes,
    display_name: "NES (Mock)",
    native_fps_num: 39_375_000,
    native_fps_den: 655_171,
    displays: &[DisplayDescriptor {
        id: 0,
        label: "Primary",
        max_width: 256,
        max_height: 240,
        par_num: 8,
        par_den: 7,
        aspect_num: 4,
        aspect_den: 3,
        touch_capable: false,
    }],
    input_ports: &[InputPortDescriptor {
        port_id: 0,
        label: "Gamepad P1",
        kind: InputDeviceKind::Gamepad {
            buttons: MOCK_BUTTONS,
            axes: &[],
        },
        required: true,
    }],
    media_slots: &[MediaSlotDescriptor {
        slot_id: 0,
        name: "Cartridge",
        extensions: &["nes"],
        writable: false,
        required: true,
        hot_swappable: false,
    }],
    firmware_slots: &[],
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

static MOCK_REGIONS: &[MemoryRegionDesc] = &[
    MemoryRegionDesc {
        id: 0,
        name: "CPU",
        base_addr: 0x0000,
        size: 0x10000,
        writable: true,
    },
    MemoryRegionDesc {
        id: 1,
        name: "WRAM",
        base_addr: 0x0000,
        size: 0x0800,
        writable: true,
    },
    MemoryRegionDesc {
        id: 2,
        name: "VRAM",
        base_addr: 0x2000,
        size: 0x1000,
        writable: true,
    },
];

/// Configurable mock machine implementing the full `Machine` and `DebugInspector` contracts.
pub struct MockMachine {
    pub pc: u16,
    pub a: u8,
    pub x: u8,
    pub y: u8,
    pub sp: u8,
    pub p: u8,
    pub cycle: u64,
    pub frame: u64,
    pub soft_resets: u32,
    pub mem: Vec<u8>,
    pub vram: Vec<u8>,
    pub rom: Vec<u8>,
    pub media_fp: [u8; 32],
    pub dirty_pages: DirtyPageBitset,
    pub breakpoints: Vec<Breakpoint>,
    next_bp_id: u32,
    audio_phase: f64,
    /// Optional simulated Blargg `$6000` behavior for unit tests.
    pub blargg_sim: Option<BlarggSimConfig>,
    /// Optional canned instruction trace sequence emitted by `step_instruction`.
    pub canned_traces: Vec<CpuTraceRecord>,
    canned_idx: usize,
}

#[derive(Clone, Debug)]
pub struct BlarggSimConfig {
    pub trigger_reset_at_frame: Option<u64>,
    pub complete_at_frame: u64,
    pub final_status: u8,
    pub message: String,
    reset_requested: bool,
}

impl BlarggSimConfig {
    pub fn pass_after(frames: u64, message: impl Into<String>) -> Self {
        Self {
            trigger_reset_at_frame: None,
            complete_at_frame: frames,
            final_status: 0x00,
            message: message.into(),
            reset_requested: false,
        }
    }

    pub fn with_soft_reset(mut self, at_frame: u64) -> Self {
        self.trigger_reset_at_frame = Some(at_frame);
        self
    }
}

impl Default for MockMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl MockMachine {
    pub fn new() -> Self {
        let mut mem = vec![0u8; 0x10000];
        // Put a small deterministic NOP/INX/JMP loop at $C000
        mem[0xC000] = 0xEA; // NOP
        mem[0xC001] = 0xE8; // INX
        mem[0xC002] = 0x4C; // JMP $C000
        mem[0xC003] = 0x00;
        mem[0xC004] = 0xC0;

        Self {
            pc: 0xC000,
            a: 0x00,
            x: 0x00,
            y: 0x00,
            sp: 0xFD,
            p: 0x24,
            cycle: 7,
            frame: 0,
            soft_resets: 0,
            mem,
            vram: vec![b' '; 0x1000],
            rom: Vec::new(),
            media_fp: [0u8; 32],
            dirty_pages: DirtyPageBitset::new(0x10000 / PAGE_SIZE),
            breakpoints: Vec::new(),
            next_bp_id: 1,
            audio_phase: 0.0,
            blargg_sim: None,
            canned_traces: Vec::new(),
            canned_idx: 0,
        }
    }

    /// Writes ASCII text into nametable VRAM starting at `offset` (for `framebuffer_hash` tests).
    pub fn write_nametable_ascii(&mut self, offset: usize, text: &str) {
        let bytes = text.as_bytes();
        let end = (offset + bytes.len()).min(self.vram.len());
        if offset < end {
            self.vram[offset..end].copy_from_slice(&bytes[..end - offset]);
        }
    }

    fn write_blargg_state(&mut self, status: u8, msg: &str) {
        self.mem[0x6000] = status;
        self.mem[0x6001] = 0xDE;
        self.mem[0x6002] = 0xB0;
        self.mem[0x6003] = 0x61;
        let bytes = msg.as_bytes();
        let max_len = bytes.len().min(0x0FF0);
        self.mem[0x6004..0x6004 + max_len].copy_from_slice(&bytes[..max_len]);
        self.mem[0x6004 + max_len] = 0;
        self.dirty_pages.mark_dirty(0x6000 / PAGE_SIZE);
    }

    fn render_frame(&self, ctx: &mut FrameContext<'_>) -> bool {
        if !ctx.present_video {
            return false;
        }
        if let Some(mut surf) = ctx.video.surface_mut(0, 256, 240, PixelFormat::Rgba8888) {
            let shift = (self.frame as u32)
                .wrapping_add(self.a as u32)
                .wrapping_add(ctx.input.pad_buttons[0] & 0xFF);
            for y in 0..240u16 {
                if let Some(row) = surf.row_mut(y) {
                    let stripe = ((y as u32 + shift) >> 4) & 7;
                    for x in 0..256usize {
                        let c = ((x as u32 + shift) ^ (y as u32)) as u8;
                        let r = if (stripe & 1) != 0 { c } else { 0x20 };
                        let g = if (stripe & 2) != 0 {
                            c.wrapping_add(64)
                        } else {
                            0x30
                        };
                        let b = if (stripe & 4) != 0 {
                            c.wrapping_add(128)
                        } else {
                            0x48
                        };
                        let off = x * 4;
                        row[off] = r;
                        row[off + 1] = g;
                        row[off + 2] = b;
                        row[off + 3] = 0xFF;
                    }
                }
            }
            ctx.video.present(
                0,
                256,
                240,
                PixelFormat::Rgba8888,
                InterlaceField::Progressive,
            );
            true
        } else {
            false
        }
    }

    fn generate_audio(&mut self, ctx: &mut FrameContext<'_>) -> u32 {
        let rate = ctx.audio.sample_rate_hz().max(8_000) as f64;
        let frames = (rate / 60.0).round() as usize;
        let freq = 220.0 + ((self.a as f64) * 2.0);
        let inc = std::f64::consts::TAU * freq / rate;
        let mut buf = [0.0f32; 256];
        let mut remaining = frames;
        while remaining > 0 {
            let chunk = remaining.min(buf.len() / 2);
            for i in 0..chunk {
                let s = (self.audio_phase.sin() * 0.25) as f32;
                buf[i * 2] = s;
                buf[i * 2 + 1] = s;
                self.audio_phase = (self.audio_phase + inc) % std::f64::consts::TAU;
            }
            ctx.audio.push_stereo_f32(&buf[..chunk * 2]);
            remaining -= chunk;
        }
        frames as u32
    }
}

impl Machine for MockMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &MOCK_NES_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        self.pc = 0xC000;
        self.sp = 0xFD;
        self.p = 0x24;
        if kind == ResetKind::Hard {
            self.a = 0;
            self.x = 0;
            self.y = 0;
            self.cycle = 7;
            self.frame = 0;
            self.audio_phase = 0.0;
            self.canned_idx = 0;
        } else {
            self.soft_resets = self.soft_resets.saturating_add(1);
            if let Some(sim) = self.blargg_sim.as_mut() {
                sim.reset_requested = false;
            }
            self.mem[0x6000] = 0x80;
        }
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.frame = self.frame.wrapping_add(1);
        self.cycle = self.cycle.wrapping_add(29_780);
        let input_mix = (ctx.input.pad_buttons[0] & 0xFF) as u8;
        let step_inc = if ctx.input.button_pressed(0, button_bits::A) {
            7u8
        } else {
            1u8
        };
        self.a = self.a.wrapping_add(step_inc).wrapping_add(input_mix);
        self.x = self.x.wrapping_add(1);
        self.y = self.y.wrapping_add(2);
        self.mem[0x0000] = self.a;
        self.mem[0x0001] = self.x;
        self.dirty_pages.mark_dirty(0);

        if let Some(mut sim) = self.blargg_sim.clone() {
            if let Some(reset_f) = sim.trigger_reset_at_frame {
                if self.frame == reset_f && self.soft_resets == 0 && !sim.reset_requested {
                    sim.reset_requested = true;
                    self.write_blargg_state(0x81, "Resetting...");
                } else if self.frame < sim.complete_at_frame {
                    if !sim.reset_requested {
                        self.write_blargg_state(0x80, "Running");
                    }
                } else {
                    self.write_blargg_state(sim.final_status, &sim.message);
                }
            } else if self.frame < sim.complete_at_frame {
                self.write_blargg_state(0x80, "Running");
            } else {
                self.write_blargg_state(sim.final_status, &sim.message);
            }
            self.blargg_sim = Some(sim);
        }

        let video_updated = self.render_frame(ctx);
        let audio_frames_produced = self.generate_audio(ctx);

        Ok(FrameStats {
            cycles_executed: 29_780,
            instructions_executed: 9_900,
            frame_number: self.frame,
            audio_frames_produced,
            gpu_command_bytes: 0,
            video_updated,
            persistent_dirty: false,
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        let mut executed = 0u32;
        let mut instrs = 0u32;
        while executed < max_cycles {
            let st = self.step_instruction(ctx, None)?;
            executed = executed.saturating_add(st.cycles_executed.max(1));
            instrs = instrs.saturating_add(st.instructions_executed);
            if st.hit_breakpoint.is_some() || st.frame_completed {
                return Ok(StepStats {
                    cycles_executed: executed,
                    instructions_executed: instrs,
                    frame_completed: st.frame_completed,
                    hit_breakpoint: st.hit_breakpoint,
                });
            }
        }
        Ok(StepStats {
            cycles_executed: executed,
            instructions_executed: instrs,
            frame_completed: false,
            hit_breakpoint: None,
        })
    }

    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        if let Some(rec) = self.canned_traces.get(self.canned_idx).copied() {
            self.canned_idx += 1;
            self.pc = rec.pc as u16;
            self.a = rec.regs[0] as u8;
            self.x = rec.regs[1] as u8;
            self.y = rec.regs[2] as u8;
            self.sp = rec.regs[3] as u8;
            self.p = rec.flags as u8;
            self.cycle = rec.cycle;
            if let Some(p) = probe {
                p.on_cpu_trace(&rec);
            }
            return Ok(StepStats {
                cycles_executed: 2,
                instructions_executed: 1,
                frame_completed: false,
                hit_breakpoint: None,
            });
        }

        let op = self.mem[self.pc as usize];
        let rec = CpuTraceRecord {
            cpu_id: 0,
            cycle: self.cycle,
            pc: self.pc as u32,
            opcode: op as u32,
            regs: {
                let mut r = [0u32; 16];
                r[0] = self.a as u32;
                r[1] = self.x as u32;
                r[2] = self.y as u32;
                r[3] = self.sp as u32;
                r
            },
            flags: self.p as u32,
        };
        if let Some(p) = probe {
            p.on_cpu_trace(&rec);
        }

        let cycles = match op {
            0xEA => {
                self.pc = self.pc.wrapping_add(1);
                2
            }
            0xE8 => {
                self.x = self.x.wrapping_add(1);
                self.pc = self.pc.wrapping_add(1);
                2
            }
            0x4C => {
                let lo = self.mem[self.pc.wrapping_add(1) as usize] as u16;
                let hi = self.mem[self.pc.wrapping_add(2) as usize] as u16;
                self.pc = lo | (hi << 8);
                3
            }
            _ => {
                self.a = self.a.wrapping_add(1);
                self.pc = self.pc.wrapping_add(1);
                2
            }
        };
        self.cycle = self.cycle.wrapping_add(cycles as u64);

        let frame_completed = self.cycle.is_multiple_of(20);
        if frame_completed {
            self.frame = self.frame.wrapping_add(1);
            let _ = self.render_frame(ctx);
        }

        let hit_breakpoint = self
            .breakpoints
            .iter()
            .find(|bp| {
                bp.enabled && bp.kind == BreakpointKind::Execute && bp.addr == self.pc as u32
            })
            .map(|bp| bp.id);

        Ok(StepStats {
            cycles_executed: cycles,
            instructions_executed: 1,
            frame_completed,
            hit_breakpoint,
        })
    }

    fn mount_media(
        &mut self,
        slot_id: u8,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        if slot_id != 0 {
            return Err(CoreError::InvalidSlot(slot_id));
        }
        let data = storage.read_all()?;
        self.media_fp = sha256(&data);
        self.rom = data;
        Ok(())
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        if slot_id != 0 {
            return Err(CoreError::InvalidSlot(slot_id));
        }
        self.rom.clear();
        self.media_fp = [0u8; 32];
        Ok(())
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let mut regs = [0u8; 36];
        regs[0..2].copy_from_slice(&self.pc.to_le_bytes());
        regs[2] = self.a;
        regs[3] = self.x;
        regs[4] = self.y;
        regs[5] = self.sp;
        regs[6] = self.p;
        regs[8..16].copy_from_slice(&self.cycle.to_le_bytes());
        regs[16..24].copy_from_slice(&self.frame.to_le_bytes());
        regs[24..32].copy_from_slice(&self.audio_phase.to_bits().to_le_bytes());
        regs[32..36].copy_from_slice(&self.soft_resets.to_le_bytes());
        writer.write_section_bytes("CPU_MOCK", 1, &regs)?;
        writer.write_section_bytes("WRAM", 1, &self.mem)?;
        writer.write_section_bytes("VRAM", 1, &self.vram)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        let (_, regs) = reader.read_section_bytes("CPU_MOCK")?;
        if regs.len() < 36 {
            return Err(CoreError::InvalidState(String::from(
                "truncated CPU_MOCK section",
            )));
        }
        self.pc = u16::from_le_bytes([regs[0], regs[1]]);
        self.a = regs[2];
        self.x = regs[3];
        self.y = regs[4];
        self.sp = regs[5];
        self.p = regs[6];
        self.cycle = u64::from_le_bytes(regs[8..16].try_into().unwrap());
        self.frame = u64::from_le_bytes(regs[16..24].try_into().unwrap());
        self.audio_phase = f64::from_bits(u64::from_le_bytes(regs[24..32].try_into().unwrap()));
        self.soft_resets = u32::from_le_bytes(regs[32..36].try_into().unwrap());
        let (_, mem) = reader.read_section_bytes("WRAM")?;
        self.mem.clear();
        self.mem.extend_from_slice(mem);
        let (_, vram) = reader.read_section_bytes("VRAM")?;
        self.vram.clear();
        self.vram.extend_from_slice(vram);
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.dirty_pages.take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        for entry in cheats.active_entries() {
            if let CheatKind::RamWrite {
                addr, value, width, ..
            } = entry.kind
            {
                let off = addr as usize;
                let bytes = value.to_le_bytes();
                let n = width.byte_len();
                if off + n <= self.mem.len() {
                    self.mem[off..off + n].copy_from_slice(&bytes[..n]);
                }
            }
        }
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.media_fp
    }
}

impl DebugInspector for MockMachine {
    fn cpu_count(&self) -> u8 {
        1
    }

    fn read_registers(&self, _cpu_id: u8) -> Vec<RegisterEntry> {
        vec![
            RegisterEntry::new("A", self.a as u32, 8),
            RegisterEntry::new("X", self.x as u32, 8),
            RegisterEntry::new("Y", self.y as u32, 8),
            RegisterEntry::new("SP", self.sp as u32, 8),
            RegisterEntry::new("P", self.p as u32, 8),
            RegisterEntry::new("PC", self.pc as u32, 16),
        ]
    }

    fn write_register(&mut self, _cpu_id: u8, name: &str, value: u32) -> bool {
        match name.to_ascii_uppercase().as_str() {
            "A" => self.a = value as u8,
            "X" => self.x = value as u8,
            "Y" => self.y = value as u8,
            "SP" => self.sp = value as u8,
            "P" => self.p = value as u8,
            "PC" => self.pc = value as u16,
            _ => return false,
        }
        true
    }

    fn disassemble(&self, _cpu_id: u8, mut addr: u32, count: usize) -> Vec<DisasmLine> {
        let mut lines = Vec::with_capacity(count);
        for _ in 0..count {
            let a = (addr & 0xFFFF) as usize;
            let op = self.mem[a];
            let (len, text) = match op {
                0xEA => (1u8, String::from("NOP")),
                0xE8 => (1u8, String::from("INX")),
                0x4C => {
                    let lo = self.mem[(a + 1) & 0xFFFF] as u16;
                    let hi = self.mem[(a + 2) & 0xFFFF] as u16;
                    (3u8, format!("JMP ${:04X}", lo | (hi << 8)))
                }
                _ => (1u8, format!("DB ${op:02X}")),
            };
            let mut bytes = [0u8; 8];
            for (i, slot) in bytes.iter_mut().enumerate().take(len as usize) {
                *slot = self.mem[(a + i) & 0xFFFF];
            }
            lines.push(DisasmLine {
                addr: a as u32,
                bytes,
                byte_len: len,
                text,
            });
            addr = addr.wrapping_add(len as u32);
        }
        lines
    }

    fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
        MOCK_REGIONS
    }

    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
        let src: &[u8] = match region_id {
            0 => &self.mem,
            1 => &self.mem[..0x0800],
            2 => &self.vram,
            _ => return 0,
        };
        let start = offset as usize;
        if start >= src.len() {
            return 0;
        }
        let n = out.len().min(src.len() - start);
        out[..n].copy_from_slice(&src[start..start + n]);
        n
    }

    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        let dst: &mut [u8] = match region_id {
            0 => &mut self.mem,
            1 => &mut self.mem[..0x0800],
            2 => &mut self.vram,
            _ => return 0,
        };
        let start = offset as usize;
        if start >= dst.len() {
            return 0;
        }
        let n = data.len().min(dst.len() - start);
        dst[start..start + n].copy_from_slice(&data[..n]);
        n
    }

    fn inspect_video_state(&self) -> VideoDebugSnapshot {
        VideoDebugSnapshot {
            frame: self.frame,
            scanline: (self.cycle % 262) as u16,
            dot: (self.cycle % 341) as u16,
            palettes_rgba: vec![
                0x1010_18FF,
                0xE030_30FF,
                0x30C8_48FF,
                0x3080_F0FF,
                0xF0D0_30FF,
                0xD040_E0FF,
                0x40E0_D8FF,
                0xF4F4_F4FF,
            ],
            tile_atlas_width: 0,
            tile_atlas_height: 0,
            tile_atlas_rgba: Vec::new(),
            oam_summary: vec![
                format!("SPR#00 X={:03} Y={:03} TILE=$01", self.x, self.y),
                format!("SPR#01 X={:03} Y={:03} TILE=$02", self.a, self.sp),
            ],
            layers: vec![
                VideoLayerInfo {
                    id: 0,
                    name: String::from("Background"),
                    enabled: true,
                    width: 256,
                    height: 240,
                },
                VideoLayerInfo {
                    id: 1,
                    name: String::from("Sprites"),
                    enabled: true,
                    width: 256,
                    height: 240,
                },
            ],
            extra_registers: vec![
                RegisterEntry::new("PPUCTRL", 0x80, 8),
                RegisterEntry::new("PPUMASK", 0x1E, 8),
                RegisterEntry::new("PPUSTATUS", 0x80, 8),
            ],
        }
    }

    fn set_breakpoint(&mut self, cpu_id: u8, addr: u32, kind: BreakpointKind) -> u32 {
        let id = self.next_bp_id;
        self.next_bp_id = self.next_bp_id.saturating_add(1);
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
