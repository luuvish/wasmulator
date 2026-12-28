// SPDX-License-Identifier: MIT
//! Stateful controller for `wasmulator tui` driving 4 toggleable panels, hotkeys,
//! SaveState slots, Dirty-Page Rewind, `.wmov` recording, RAM cheat search, and debugger ops.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use wasmulator_core_api::{
    button_bits, Breakpoint, BreakpointKind, DisasmLine, FrameContext, InputFrame, Machine,
    MemoryRegionDesc, OwnedFramebuffer, RegisterEntry, ResetKind, VideoDebugSnapshot,
};
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, CheatEngine, RamSearcher, RewindBuffer, RewindConfig,
    SchemaPolicy, SearchFilter, SearchWidth, WmovMovie,
};

use crate::error::CliError;
use crate::run::{allocate_framebuffer, save_movie_file};
use crate::tui::audio::TuiAudioOutput;
use crate::tui::graphics::GraphicsProtocol;

/// Interactive TUI panel identifiers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TuiPanel {
    Viewport = 0,
    Cpu = 1,
    Memory = 2,
    Video = 3,
}

/// Snapshot of debugger/inspector data refreshed for Panels 2, 3, and 4.
#[derive(Clone, Debug, Default)]
pub struct InspectorCache {
    pub registers: Vec<RegisterEntry>,
    pub pc: u32,
    pub disassembly: Vec<DisasmLine>,
    pub breakpoints: Vec<Breakpoint>,
    pub regions: Vec<MemoryRegionDesc>,
    pub memory_slice: Vec<u8>,
    pub video: VideoDebugSnapshot,
}

/// Complete state of an interactive `wasmulator tui` session.
pub struct TuiApp {
    pub machine: Box<dyn Machine>,
    pub framebuffer: OwnedFramebuffer,
    pub audio: TuiAudioOutput,
    pub protocol: GraphicsProtocol,
    pub media_name: String,

    pub running: bool,
    pub fast_forward: bool,
    pub show_help: bool,
    pub should_quit: bool,

    /// Toggleable visibility for the 4 core panels:
    /// `[0]=Viewport, [1]=CPU/Disasm/BP, [2]=Memory/Cheats, [3]=PPU/VRAM/Palette/OAM`.
    pub panels_visible: [bool; 4],
    pub active_panel: TuiPanel,

    /// Rolling per-frame durations in milliseconds for live FPS / frame-time bar.
    pub frame_times_ms: VecDeque<f64>,
    pub total_frames: u64,
    pub last_tick_fps: f64,

    /// 10 quick SaveState slots (`0..=9`).
    pub save_slots: [Option<Vec<u8>>; 10],
    pub active_slot: usize,

    /// Adaptive Dirty-Page Rewind ring buffer.
    pub rewind: RewindBuffer,

    /// Optional active `.wmov` movie recorder.
    pub recording_movie: Option<WmovMovie>,
    pub recording_output_dir: PathBuf,

    /// Cheat engine & interactive RAM searcher (Panel 3).
    pub cheats: CheatEngine,
    pub ram_searcher: RamSearcher,
    pub selected_region_idx: usize,
    pub mem_scroll_offset: u32,
    pub prompt_mode: Option<PromptKind>,
    pub prompt_input: String,

    /// Held gamepad buttons with short frame decay (terminals often omit KeyRelease).
    pub current_input: InputFrame,
    button_hold_frames: [u8; 16],

    pub inspector_cache: InspectorCache,
    pub status_message: String,
}

/// Active mini-prompt at the bottom of the TUI for RAM search exact value or cheat entry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PromptKind {
    RamExactSearch,
    AddCheatCode,
    GotoMemoryAddr,
}

impl TuiApp {
    pub fn new(
        mut machine: Box<dyn Machine>,
        media_name: String,
        protocol: GraphicsProtocol,
        enable_audio: bool,
        cheats: CheatEngine,
    ) -> Result<Self, CliError> {
        let desc = machine.descriptor();
        let framebuffer = allocate_framebuffer(desc);
        let (audio, audio_msg) = TuiAudioOutput::new(enable_audio);
        let stride = desc.default_rewind_stride.max(1);
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride,
            schema_version: 1,
            ..RewindConfig::default()
        });
        if cheats.table().has_active_cheats() {
            machine.sync_cheats(cheats.table());
        }
        // Record initial frame 0 into rewind ring buffer.
        let _ = rewind.record_machine_frame(&mut *machine, 0, InputFrame::neutral());

        let mut app = Self {
            machine,
            framebuffer,
            audio,
            protocol,
            media_name,
            running: true,
            fast_forward: false,
            show_help: false,
            should_quit: false,
            panels_visible: [true, true, true, true],
            active_panel: TuiPanel::Viewport,
            frame_times_ms: VecDeque::with_capacity(64),
            total_frames: 0,
            last_tick_fps: 0.0,
            save_slots: Default::default(),
            active_slot: 0,
            rewind,
            recording_movie: None,
            recording_output_dir: PathBuf::from("."),
            cheats,
            ram_searcher: RamSearcher::new(SearchWidth::U8),
            selected_region_idx: 0,
            mem_scroll_offset: 0,
            prompt_mode: None,
            prompt_input: String::new(),
            current_input: InputFrame::neutral(),
            button_hold_frames: [0; 16],
            inspector_cache: InspectorCache::default(),
            status_message: format!("Ready | graphics={} | audio={audio_msg}", protocol.label()),
        };
        app.refresh_inspector_cache();
        Ok(app)
    }

    /// Computes rolling average frame execution time in milliseconds.
    pub fn avg_frame_ms(&self) -> f64 {
        if self.frame_times_ms.is_empty() {
            0.0
        } else {
            self.frame_times_ms.iter().sum::<f64>() / (self.frame_times_ms.len() as f64)
        }
    }

    /// Refreshes Panel 2/3/4 inspector data via `DebugInspector`.
    pub fn refresh_inspector_cache(&mut self) {
        let Some(insp) = self.machine.inspector() else {
            return;
        };
        let regs = insp.read_registers(0);
        let pc = regs
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case("PC"))
            .map(|r| r.value)
            .unwrap_or(0);
        let disasm = insp.disassemble(0, pc, 18);
        let breakpoints = insp.list_breakpoints();
        let regions = insp.memory_regions().to_vec();

        if self.selected_region_idx >= regions.len() {
            self.selected_region_idx = 0;
        }
        let mut memory_slice = vec![0u8; 256];
        if let Some(region) = regions.get(self.selected_region_idx) {
            let max_off = region.size.saturating_sub(16);
            if self.mem_scroll_offset > max_off {
                self.mem_scroll_offset = max_off & !0xF;
            }
            let n = insp.read_memory(region.id, self.mem_scroll_offset, &mut memory_slice);
            memory_slice.truncate(n);
        } else {
            memory_slice.clear();
        }

        let video = insp.inspect_video_state();

        self.inspector_cache = InspectorCache {
            registers: regs,
            pc,
            disassembly: disasm,
            breakpoints,
            regions,
            memory_slice,
            video,
        };
    }

    /// Advances emulation by 1 frame (or multiple frames if `fast_forward` is enabled).
    pub fn step_frame(&mut self) -> Result<(), CliError> {
        let frames_to_run = if self.fast_forward { 4 } else { 1 };
        let t0 = Instant::now();

        for i in 0..frames_to_run {
            let input = self.build_frame_input();
            if self.cheats.table().has_active_cheats() {
                if let Some(insp) = self.machine.inspector() {
                    self.cheats.apply_frame_to_inspector(insp);
                }
            }

            let present = i + 1 == frames_to_run;
            self.framebuffer.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut self.framebuffer, &mut self.audio)
                .with_present_video(present);
            let _stats = self.machine.run_frame(&mut ctx)?;
            self.total_frames = self.total_frames.saturating_add(1);

            if let Some(mov) = self.recording_movie.as_mut() {
                mov.push_frame(input);
            }
            let _ = self
                .rewind
                .record_machine_frame(&mut *self.machine, self.total_frames, input);
        }

        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (frames_to_run as f64);
        if self.frame_times_ms.len() >= 60 {
            self.frame_times_ms.pop_front();
        }
        self.frame_times_ms.push_back(ms);
        self.decay_button_holds();
        self.refresh_inspector_cache();
        Ok(())
    }

    /// Executes a single CPU instruction (debugger step-in).
    pub fn step_instruction(&mut self) -> Result<(), CliError> {
        self.running = false;
        let input = self.current_input;
        let mut ctx = FrameContext::new(&input, &mut self.framebuffer, &mut self.audio)
            .with_present_video(true);
        let st = self.machine.step_instruction(&mut ctx, None)?;
        self.refresh_inspector_cache();
        self.status_message = format!(
            "Stepped 1 instr (PC=${:04X}, cyc={}, bp={:?})",
            self.inspector_cache.pc, st.cycles_executed, st.hit_breakpoint
        );
        Ok(())
    }

    /// Saves current machine state into `save_slots[active_slot]`.
    pub fn save_active_slot(&mut self) {
        match save_machine_state(&*self.machine, 1, true) {
            Ok(bytes) => {
                let len = bytes.len();
                self.save_slots[self.active_slot] = Some(bytes);
                self.status_message =
                    format!("Saved state to slot {} ({len} bytes)", self.active_slot);
            }
            Err(err) => {
                self.status_message = format!("SaveState error: {err}");
            }
        }
    }

    /// Loads machine state from `save_slots[active_slot]`.
    pub fn load_active_slot(&mut self) {
        let Some(bytes) = self.save_slots[self.active_slot].clone() else {
            self.status_message = format!("Slot {} is empty", self.active_slot);
            return;
        };
        match load_machine_state(
            &mut *self.machine,
            &bytes,
            1,
            SchemaPolicy::StrictExact,
            false,
        ) {
            Ok(_) => {
                self.refresh_inspector_cache();
                self.status_message = format!("Loaded state from slot {}", self.active_slot);
            }
            Err(err) => {
                self.status_message = format!("LoadState error: {err}");
            }
        }
    }

    /// Rewinds by `count` frames using `RewindBuffer`.
    pub fn rewind_step(&mut self, count: usize) {
        match self
            .rewind
            .rewind_frames(count, &mut *self.machine, &mut self.framebuffer)
        {
            Ok(frame) => {
                self.total_frames = frame;
                self.refresh_inspector_cache();
                let st = self.rewind.stats();
                self.status_message = format!(
                    "Rewound to frame {frame} ({} frames buffered, {} KiB)",
                    st.total_frames_rewindable,
                    st.memory_usage_bytes / 1024
                );
            }
            Err(err) => {
                self.status_message = format!("Rewind: {err}");
            }
        }
    }

    /// Starts or stops `.wmov` movie recording (saving file automatically on stop).
    pub fn toggle_movie_recording(&mut self) {
        if let Some(movie) = self.recording_movie.take() {
            let sys = movie.header.system_id.as_str();
            let filename = format!("wasmulator-{sys}-f{}.wmov", self.total_frames);
            let out_path = self.recording_output_dir.join(&filename);
            match save_movie_file(&out_path, &movie) {
                Ok(()) => {
                    self.status_message = format!(
                        "Saved WMOV '{}' ({} frames)",
                        out_path.display(),
                        movie.total_frames()
                    );
                }
                Err(err) => {
                    self.status_message = format!("Failed to save WMOV: {err}");
                }
            }
        } else {
            let sys = self.machine.descriptor().id;
            let mut movie = WmovMovie::new(sys, self.machine.media_fingerprint());
            movie.set_cheat_hash(self.cheats.active_table_hash());
            if self.total_frames > 0 {
                if let Ok(state) = save_machine_state(&*self.machine, 1, true) {
                    movie.set_initial_state(state);
                }
            }
            self.recording_movie = Some(movie);
            self.status_message = String::from("Started .wmov recording (press F10 to stop/save)");
        }
    }

    /// Toggles an execute breakpoint at the current CPU PC.
    pub fn toggle_breakpoint_at_pc(&mut self) {
        let pc = self.inspector_cache.pc;
        let existing_id = self
            .inspector_cache
            .breakpoints
            .iter()
            .find(|bp| bp.addr == pc && bp.kind == BreakpointKind::Execute)
            .map(|bp| bp.id);
        if let Some(insp) = self.machine.inspector() {
            if let Some(id) = existing_id {
                insp.clear_breakpoint(id);
                self.status_message = format!("Cleared breakpoint #{id} at ${pc:04X}");
            } else {
                let id = insp.set_breakpoint(0, pc, BreakpointKind::Execute);
                self.status_message = format!("Set breakpoint #{id} at ${pc:04X}");
            }
        }
        self.refresh_inspector_cache();
    }

    fn read_selected_region_all(&mut self) -> Vec<u8> {
        let Some(region) = self
            .inspector_cache
            .regions
            .get(self.selected_region_idx)
            .copied()
        else {
            return Vec::new();
        };
        let len = (region.size as usize).min(64 * 1024);
        let mut buf = vec![0u8; len];
        if let Some(insp) = self.machine.inspector() {
            let n = insp.read_memory(region.id, 0, &mut buf);
            buf.truncate(n);
        }
        buf
    }

    /// Runs an interactive RAM search filter (`initial` resets candidates, else narrows them).
    pub fn apply_ram_search(&mut self, filter: SearchFilter, reset: bool) {
        let mem = self.read_selected_region_all();
        if mem.is_empty() {
            self.status_message = String::from("RAM search: no readable memory region");
            return;
        }
        if reset || self.ram_searcher.candidates().is_empty() {
            self.ram_searcher.start(&mem, SearchWidth::U8, Some(filter));
        } else {
            self.ram_searcher.filter(&mem, filter);
        }
        self.status_message = format!(
            "RAM search ({filter:?}): {} candidate(s)",
            self.ram_searcher.candidates().len()
        );
    }

    fn press_gamepad_bit(&mut self, bit_index: usize) {
        if bit_index < self.button_hold_frames.len() {
            self.button_hold_frames[bit_index] = 6;
        }
    }

    fn build_frame_input(&mut self) -> InputFrame {
        let mut mask = 0u32;
        for (bit, &rem) in self.button_hold_frames.iter().enumerate() {
            if rem > 0 {
                mask |= 1u32 << bit;
            }
        }
        self.current_input.pad0_buttons = mask;
        self.current_input
    }

    fn decay_button_holds(&mut self) {
        for rem in &mut self.button_hold_frames {
            *rem = rem.saturating_sub(1);
        }
    }

    /// Handles a single keyboard event and updates TUI / emulator state.
    pub fn handle_key(&mut self, key: KeyEvent) -> Result<(), CliError> {
        // Ctrl+C always exits cleanly.
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.should_quit = true;
            return Ok(());
        }

        // Modal text prompt handling (RAM search exact value / add cheat / jump address).
        if let Some(kind) = self.prompt_mode {
            match key.code {
                KeyCode::Esc => {
                    self.prompt_mode = None;
                    self.prompt_input.clear();
                    self.status_message = String::from("Prompt cancelled");
                }
                KeyCode::Backspace => {
                    self.prompt_input.pop();
                }
                KeyCode::Enter => {
                    let entered = self.prompt_input.trim().to_string();
                    self.prompt_mode = None;
                    self.prompt_input.clear();
                    self.submit_prompt(kind, &entered);
                }
                KeyCode::Char(c) => {
                    self.prompt_input.push(c);
                }
                _ => {}
            }
            return Ok(());
        }

        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => {
                if self.show_help {
                    self.show_help = false;
                } else {
                    self.should_quit = true;
                }
            }
            KeyCode::Char('?') | KeyCode::F(1) => {
                self.show_help = !self.show_help;
            }
            // Panel visibility toggles (1..4)
            KeyCode::Char('1') => self.toggle_panel(0),
            KeyCode::Char('2') => self.toggle_panel(1),
            KeyCode::Char('3') => self.toggle_panel(2),
            KeyCode::Char('4') => self.toggle_panel(3),
            // Execution controls
            KeyCode::Char(' ') | KeyCode::F(2) => {
                self.running = !self.running;
                self.status_message = if self.running {
                    String::from("Resumed")
                } else {
                    String::from("Paused (F7=step instr, F8=step frame)")
                };
            }
            KeyCode::F(7) | KeyCode::Char('n') => {
                self.step_instruction()?;
            }
            KeyCode::F(8) | KeyCode::Char('.') => {
                self.running = false;
                self.step_frame()?;
                self.status_message = format!("Stepped 1 frame (#{})", self.total_frames);
            }
            KeyCode::Tab => {
                self.fast_forward = !self.fast_forward;
                self.status_message = if self.fast_forward {
                    String::from("Fast-Forward ON (4x)")
                } else {
                    String::from("Fast-Forward OFF (1x)")
                };
            }
            // SaveState / LoadState / Slot cycle
            KeyCode::F(5) => self.save_active_slot(),
            KeyCode::F(9) => self.load_active_slot(),
            KeyCode::Char('[') => {
                self.active_slot = (self.active_slot + 9) % 10;
                self.status_message = format!("Selected SaveState slot {}", self.active_slot);
            }
            KeyCode::Char(']') => {
                self.active_slot = (self.active_slot + 1) % 10;
                self.status_message = format!("Selected SaveState slot {}", self.active_slot);
            }
            // Rewind step
            KeyCode::Char('r') | KeyCode::Backspace => {
                self.rewind_step(1);
            }
            KeyCode::Char('R') => {
                self.rewind_step(10);
            }
            // Movie record toggle
            KeyCode::F(10) => {
                self.toggle_movie_recording();
            }
            // Audio mute toggle
            KeyCode::Char('m') => {
                let muted = self.audio.toggle_mute();
                self.status_message = if muted {
                    String::from("Audio muted")
                } else if self.audio.has_live_backend() {
                    String::from("Audio unmuted (live)")
                } else {
                    String::from("Audio unmuted (silent stub; build with --features tui-audio)")
                };
            }
            // Reset
            KeyCode::F(4) => {
                self.machine.reset(ResetKind::Soft);
                self.refresh_inspector_cache();
                self.status_message = String::from("Soft reset issued");
            }
            // Debugger & Memory / Cheat controls
            KeyCode::Char('b') => self.toggle_breakpoint_at_pc(),
            KeyCode::Char('v') => {
                if !self.inspector_cache.regions.is_empty() {
                    self.selected_region_idx =
                        (self.selected_region_idx + 1) % self.inspector_cache.regions.len();
                    self.mem_scroll_offset = 0;
                    self.refresh_inspector_cache();
                    let name = self.inspector_cache.regions[self.selected_region_idx].name;
                    self.status_message = format!("Memory region: {name}");
                }
            }
            KeyCode::PageDown => {
                self.mem_scroll_offset = self.mem_scroll_offset.saturating_add(128);
                self.refresh_inspector_cache();
            }
            KeyCode::PageUp => {
                self.mem_scroll_offset = self.mem_scroll_offset.saturating_sub(128);
                self.refresh_inspector_cache();
            }
            KeyCode::Char('=') => {
                self.prompt_mode = Some(PromptKind::RamExactSearch);
                self.prompt_input.clear();
                self.status_message = String::from("RAM Exact Search (dec or 0xHEX): ");
            }
            KeyCode::Char('c') => {
                self.prompt_mode = Some(PromptKind::AddCheatCode);
                self.prompt_input.clear();
                self.status_message = String::from("Add Cheat (Game Genie / PAR / ADDR:VAL): ");
            }
            KeyCode::Char('g') => {
                self.prompt_mode = Some(PromptKind::GotoMemoryAddr);
                self.prompt_input.clear();
                self.status_message = String::from("Memory hex address (e.g. 0200): ");
            }
            KeyCode::Char('+') => self.apply_ram_search(SearchFilter::Increased, false),
            KeyCode::Char('-') => self.apply_ram_search(SearchFilter::Decreased, false),
            KeyCode::Char('!') => self.apply_ram_search(SearchFilter::Changed, false),
            KeyCode::Char('0') => {
                let mem = self.read_selected_region_all();
                self.ram_searcher.start(&mem, SearchWidth::U8, None);
                self.status_message = format!(
                    "RAM search reset ({} addresses snapshotted)",
                    self.ram_searcher.candidates().len()
                );
            }
            // Gamepad P1 controls
            KeyCode::Up => self.press_gamepad_bit(button_bits::UP.trailing_zeros() as usize),
            KeyCode::Down => self.press_gamepad_bit(button_bits::DOWN.trailing_zeros() as usize),
            KeyCode::Left => self.press_gamepad_bit(button_bits::LEFT.trailing_zeros() as usize),
            KeyCode::Right => self.press_gamepad_bit(button_bits::RIGHT.trailing_zeros() as usize),
            KeyCode::Char('z') => self.press_gamepad_bit(button_bits::A.trailing_zeros() as usize),
            KeyCode::Char('x') => self.press_gamepad_bit(button_bits::B.trailing_zeros() as usize),
            KeyCode::Enter => self.press_gamepad_bit(button_bits::START.trailing_zeros() as usize),
            KeyCode::Char('s') => {
                self.press_gamepad_bit(button_bits::SELECT.trailing_zeros() as usize)
            }
            _ => {}
        }

        Ok(())
    }

    fn toggle_panel(&mut self, idx: usize) {
        self.panels_visible[idx] = !self.panels_visible[idx];
        // Ensure at least one panel remains visible.
        if !self.panels_visible.iter().any(|&v| v) {
            self.panels_visible[0] = true;
        }
        let labels = ["Viewport", "CPU/Disasm", "Memory/Cheats", "PPU/Video"];
        self.status_message = format!(
            "Panel {} ({}) {}",
            idx + 1,
            labels[idx],
            if self.panels_visible[idx] {
                "ON"
            } else {
                "OFF"
            }
        );
    }

    fn submit_prompt(&mut self, kind: PromptKind, input: &str) {
        match kind {
            PromptKind::RamExactSearch => {
                let parsed = if let Some(hex) = input
                    .strip_prefix("0x")
                    .or_else(|| input.strip_prefix("0X"))
                {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    input.parse::<u32>().ok()
                };
                if let Some(val) = parsed {
                    self.apply_ram_search(SearchFilter::Exact(val), false);
                } else {
                    self.status_message = format!("Invalid RAM search value '{input}'");
                }
            }
            PromptKind::AddCheatCode => {
                let sys = self.machine.descriptor().id;
                match self
                    .cheats
                    .parse_and_add(sys, format!("TUI Cheat ({input})"), input)
                {
                    Ok(id) => {
                        self.machine.sync_cheats(self.cheats.table());
                        self.status_message = format!("Added & synced cheat #{id}: {input}");
                    }
                    Err(err) => {
                        self.status_message = format!("Cheat error: {err}");
                    }
                }
            }
            PromptKind::GotoMemoryAddr => {
                let cleaned = input
                    .trim_start_matches("0x")
                    .trim_start_matches("0X")
                    .trim_start_matches('$');
                if let Ok(addr) = u32::from_str_radix(cleaned, 16) {
                    self.mem_scroll_offset = addr & !0xF;
                    self.refresh_inspector_cache();
                    self.status_message =
                        format!("Memory view jumped to ${:04X}", self.mem_scroll_offset);
                } else {
                    self.status_message = format!("Invalid hex address '{input}'");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::MockMachine;

    #[test]
    fn tui_app_hotkeys_savestate_rewind_panels_and_ram_search() {
        let mut app = TuiApp::new(
            Box::new(MockMachine::new()),
            String::from("mock.nes"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();

        // Step 5 frames
        for _ in 0..5 {
            app.step_frame().unwrap();
        }
        assert_eq!(app.total_frames, 5);

        // Save slot 0, advance 3 frames, load slot 0
        app.handle_key(KeyEvent::from(KeyCode::F(5))).unwrap();
        assert!(app.save_slots[0].is_some());
        for _ in 0..3 {
            app.step_frame().unwrap();
        }
        assert_eq!(app.total_frames, 8);

        // Rewind 2 frames
        app.handle_key(KeyEvent::from(KeyCode::Char('r'))).unwrap();
        app.handle_key(KeyEvent::from(KeyCode::Char('r'))).unwrap();
        assert_eq!(app.total_frames, 6);

        // Toggle panels 2, 3, 4 off and back on
        app.handle_key(KeyEvent::from(KeyCode::Char('2'))).unwrap();
        assert!(!app.panels_visible[1]);
        app.handle_key(KeyEvent::from(KeyCode::Char('2'))).unwrap();
        assert!(app.panels_visible[1]);

        // Toggle breakpoint at PC
        app.handle_key(KeyEvent::from(KeyCode::Char('b'))).unwrap();
        assert_eq!(app.inspector_cache.breakpoints.len(), 1);
        app.handle_key(KeyEvent::from(KeyCode::Char('b'))).unwrap();
        assert!(app.inspector_cache.breakpoints.is_empty());

        // Pause & single step instruction
        app.handle_key(KeyEvent::from(KeyCode::Char(' '))).unwrap();
        assert!(!app.running);
        let old_pc = app.inspector_cache.pc;
        app.handle_key(KeyEvent::from(KeyCode::F(7))).unwrap();
        assert_ne!(app.inspector_cache.pc, old_pc);

        // Load slot 0 restores cleanly
        app.handle_key(KeyEvent::from(KeyCode::F(9))).unwrap();
        assert!(app.status_message.contains("Loaded state"));

        // Movie recording toggle saves valid .wmov into temp dir
        let tmp = std::env::temp_dir().join(format!("wasmulator-tui-rec-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        app.recording_output_dir = tmp.clone();
        app.handle_key(KeyEvent::from(KeyCode::F(10))).unwrap();
        assert!(app.recording_movie.is_some());
        app.step_frame().unwrap();
        app.step_frame().unwrap();
        app.handle_key(KeyEvent::from(KeyCode::F(10))).unwrap();
        assert!(app.recording_movie.is_none());
        assert!(app.status_message.contains("Saved WMOV"));

        // Interactive RAM search & cheat prompt
        app.handle_key(KeyEvent::from(KeyCode::Char('0'))).unwrap();
        assert!(!app.ram_searcher.candidates().is_empty());
        app.step_frame().unwrap();
        app.handle_key(KeyEvent::from(KeyCode::Char('!'))).unwrap();
        app.handle_key(KeyEvent::from(KeyCode::Char('c'))).unwrap();
        for ch in "0020:8:77".chars() {
            app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
        }
        app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
        assert_eq!(app.cheats.table().entries().len(), 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
