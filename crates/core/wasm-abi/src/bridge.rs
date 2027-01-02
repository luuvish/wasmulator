// SPDX-License-Identifier: MIT
//! Generic Hybrid WASM↔JS runtime bridge wrapping any `wasmulator_core_api::Machine`.

use wasmulator_core_api::{
    BlockStorage, CoreError, FrameContext, GpuCommandBuffer, InputFrame, Machine,
    MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, ResetKind, SliceAudioSink, StepStats,
    SystemDescriptor, CANONICAL_SAMPLE_RATE_HZ, INPUT_FRAME_BYTES,
};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, CheatEngine, CowBlockStorage, LruBlockCache,
    RewindBuffer, RewindConfig, RewindStats, SchemaPolicy, WmltHeader, WmovMovie, WmovPlayer,
    DEFAULT_COW_BLOCK_SIZE, DEFAULT_REWIND_MAX_BYTES, DEFAULT_WASM_CACHE_BLOCKS, LRU_BLOCK_SIZE,
};

use crate::host_storage::{HostBlockCallbacks, HostBlockStorage};
use crate::layout::{FrameRunSummary, HotBufferLayout, MemoryEpochTracker, TrackedPointers};

/// Default pre-allocated audio output capacity in stereo frames (`4096` frames = `8192` `f32`s).
pub const DEFAULT_AUDIO_RING_FRAMES: usize = 4096;
/// Default pre-allocated 3D `GpuCommandBuffer` capacity in bytes (256 KiB) for 3D systems.
pub const DEFAULT_GPU_CMD_CAPACITY: usize = 256 * 1024;

/// Core Hybrid ABI host adapter wrapping any [`Machine`].
///
/// All hot buffers (`input_buf`, `framebuffer`, `audio_buf`, `gpu_cmd_buf`, `block_io_buf`) are
/// heap-allocated once at construction so their linear-memory addresses remain stable across
/// moves of `WasmMachineBridge` itself. `run_frame()` performs zero JS allocations and zero
/// JSON/serde serialization.
pub struct WasmMachineBridge<M: Machine> {
    machine: M,
    schema_version: u16,
    /// Boxed fixed 128-byte `InputFrame` slot with a stable linear-memory pointer.
    input_buf: Box<[u8; INPUT_FRAME_BYTES]>,
    framebuffer: OwnedFramebuffer,
    audio_buf: Vec<f32>,
    audio_sample_rate_hz: u32,
    gpu_cmd_buf: GpuCommandBuffer,
    block_io_buf: Vec<u8>,
    cheats: CheatEngine,
    rewind: RewindBuffer,
    movie_recorder: Option<WmovMovie>,
    movie_player: Option<WmovPlayer>,
    last_frame: FrameRunSummary,
    epoch_tracker: MemoryEpochTracker,
}

impl<M: Machine> WasmMachineBridge<M> {
    /// Initializes all pre-allocated linear-memory hot buffers from `machine.descriptor()`.
    pub fn new(machine: M, schema_version: u16) -> Self {
        let desc = machine.descriptor();
        let framebuffer = match desc.displays {
            [d0] => OwnedFramebuffer::new_single(d0.max_width, d0.max_height),
            [d0, d1, ..] => OwnedFramebuffer::new_dual(
                (d0.max_width, d0.max_height),
                (d1.max_width, d1.max_height),
            ),
            [] => OwnedFramebuffer::new_single(256, 240),
        };

        let gpu_cap = if desc.supports_gpu_3d {
            DEFAULT_GPU_CMD_CAPACITY
        } else {
            64
        };
        let gpu_cmd_buf = GpuCommandBuffer::with_capacity(gpu_cap);
        let input_buf = Box::new([0u8; INPUT_FRAME_BYTES]);
        let audio_buf = vec![0.0f32; DEFAULT_AUDIO_RING_FRAMES * 2];
        let block_io_buf = vec![0u8; LRU_BLOCK_SIZE];

        let rewind = RewindBuffer::new(RewindConfig {
            enabled: desc.supports_save_state,
            stride: desc.default_rewind_stride.max(1),
            max_bytes: DEFAULT_REWIND_MAX_BYTES,
            schema_version,
        });

        let ptrs = TrackedPointers {
            input: input_buf.as_ptr() as usize,
            video0: framebuffer.buffer(0).map_or(0, |b| b.as_ptr() as usize),
            video1: framebuffer.buffer(1).map_or(0, |b| b.as_ptr() as usize),
            audio: audio_buf.as_ptr() as usize,
            gpu_cmd: gpu_cmd_buf.as_ptr() as usize,
            block_io: block_io_buf.as_ptr() as usize,
        };

        let mut bridge = Self {
            machine,
            schema_version,
            input_buf,
            framebuffer,
            audio_buf,
            audio_sample_rate_hz: CANONICAL_SAMPLE_RATE_HZ,
            gpu_cmd_buf,
            block_io_buf,
            cheats: CheatEngine::new(),
            rewind,
            movie_recorder: None,
            movie_player: None,
            last_frame: FrameRunSummary::default(),
            epoch_tracker: MemoryEpochTracker::new(ptrs),
        };
        bridge.last_frame.memory_epoch = bridge.epoch_tracker.epoch();
        bridge
    }

    #[inline]
    pub fn machine(&self) -> &M {
        &self.machine
    }

    #[inline]
    pub fn machine_mut(&mut self) -> &mut M {
        &mut self.machine
    }

    #[inline]
    pub fn descriptor(&self) -> &'static SystemDescriptor {
        self.machine.descriptor()
    }

    /// Control plane: returns static [`SystemDescriptor`] serialized as JSON.
    pub fn descriptor_json(&self) -> String {
        serde_json::to_string(self.machine.descriptor()).unwrap_or_else(|_| String::from("{}"))
    }

    fn current_ptrs(&self) -> TrackedPointers {
        TrackedPointers {
            input: self.input_buf.as_ptr() as usize,
            video0: self
                .framebuffer
                .buffer(0)
                .map_or(0, |b| b.as_ptr() as usize),
            video1: self
                .framebuffer
                .buffer(1)
                .map_or(0, |b| b.as_ptr() as usize),
            audio: self.audio_buf.as_ptr() as usize,
            gpu_cmd: self.gpu_cmd_buf.as_ptr() as usize,
            block_io: self.block_io_buf.as_ptr() as usize,
        }
    }

    /// Checks for WASM linear memory growth (`memory.grow`) or pointer relocation and returns the
    /// current monotonic `memory_epoch`.
    #[inline]
    pub fn memory_epoch(&mut self) -> u32 {
        let ptrs = self.current_ptrs();
        self.epoch_tracker.refresh(ptrs)
    }

    /// Returns all hot linear-memory buffer pointers, capacities, and current `memory_epoch`.
    pub fn hot_buffer_layout(&mut self) -> HotBufferLayout {
        let epoch = self.memory_epoch();
        let v0 = self.framebuffer.buffer(0).unwrap_or(&[]);
        let v1 = self.framebuffer.buffer(1).unwrap_or(&[]);
        HotBufferLayout {
            memory_epoch: epoch,
            input_ptr: self.input_buf.as_ptr() as u32,
            input_len: INPUT_FRAME_BYTES as u32,
            video0_ptr: v0.as_ptr() as u32,
            video0_capacity_bytes: v0.len() as u32,
            video1_ptr: v1.as_ptr() as u32,
            video1_capacity_bytes: v1.len() as u32,
            audio_ptr: self.audio_buf.as_ptr() as u32,
            audio_capacity_samples: self.audio_buf.len() as u32,
            gpu_cmd_ptr: self.gpu_cmd_buf.as_ptr() as u32,
            gpu_cmd_capacity_bytes: self.gpu_cmd_buf.capacity() as u32,
            block_io_ptr: self.block_io_buf.as_ptr() as u32,
            block_io_capacity_bytes: self.block_io_buf.len() as u32,
        }
    }

    pub fn hot_buffer_layout_json(&mut self) -> String {
        let layout = self.hot_buffer_layout();
        serde_json::to_string(&layout).unwrap_or_else(|_| String::from("{}"))
    }

    // --- Raw Linear Memory Pointer Accessors (Hot Data Plane) ---

    #[inline]
    pub fn input_buffer_ptr(&self) -> u32 {
        self.input_buf.as_ptr() as u32
    }

    #[inline]
    pub const fn input_buffer_len(&self) -> u32 {
        INPUT_FRAME_BYTES as u32
    }

    #[inline]
    pub fn input_buffer_mut(&mut self) -> &mut [u8; INPUT_FRAME_BYTES] {
        &mut self.input_buf
    }

    #[inline]
    pub fn video_buffer_ptr(&self, display_id: u8) -> u32 {
        self.framebuffer
            .buffer(display_id)
            .map_or(0, |b| b.as_ptr() as u32)
    }

    #[inline]
    pub fn video_buffer_len(&self, display_id: u8) -> u32 {
        self.framebuffer
            .buffer(display_id)
            .map_or(0, |b| b.len() as u32)
    }

    #[inline]
    pub fn video_width(&self, display_id: u8) -> u16 {
        self.framebuffer.meta(display_id).map_or(0, |m| m.width)
    }

    #[inline]
    pub fn video_height(&self, display_id: u8) -> u16 {
        self.framebuffer.meta(display_id).map_or(0, |m| m.height)
    }

    #[inline]
    pub fn video_format(&self, display_id: u8) -> u8 {
        self.framebuffer
            .meta(display_id)
            .map_or(0, |m| m.format as u8)
    }

    #[inline]
    pub fn video_field(&self, display_id: u8) -> u8 {
        self.framebuffer
            .meta(display_id)
            .map_or(0, |m| m.field as u8)
    }

    #[inline]
    pub fn audio_buffer_ptr(&self) -> u32 {
        self.audio_buf.as_ptr() as u32
    }

    #[inline]
    pub fn audio_buffer_capacity_samples(&self) -> u32 {
        self.audio_buf.len() as u32
    }

    #[inline]
    pub const fn audio_samples_written(&self) -> u32 {
        self.last_frame.audio_samples_written
    }

    #[inline]
    pub fn audio_output_slice(&self) -> &[f32] {
        let n = (self.last_frame.audio_samples_written as usize).min(self.audio_buf.len());
        &self.audio_buf[..n]
    }

    #[inline]
    pub fn gpu_cmd_buffer_ptr(&self) -> u32 {
        self.gpu_cmd_buf.as_ptr() as u32
    }

    #[inline]
    pub fn gpu_cmd_buffer_len(&self) -> u32 {
        self.last_frame.gpu_command_bytes
    }

    #[inline]
    pub fn gpu_cmd_buffer(&self) -> &GpuCommandBuffer {
        &self.gpu_cmd_buf
    }

    #[inline]
    pub fn block_io_buffer_ptr(&self) -> u32 {
        self.block_io_buf.as_ptr() as u32
    }

    #[inline]
    pub fn block_io_buffer_len(&self) -> u32 {
        self.block_io_buf.len() as u32
    }

    #[inline]
    pub const fn last_frame_summary(&self) -> FrameRunSummary {
        self.last_frame
    }

    /// Zero-allocation haptic rumble getter for `port` (`0..4`): returns
    /// `(low_motor as u16) | ((high_motor as u16) << 8)`, or `0` for `port >= 4`.
    #[inline]
    pub const fn last_frame_rumble(&self, port: u8) -> u16 {
        if (port as usize) < 4 {
            let pair = self.last_frame.rumble[port as usize];
            (pair[0] as u16) | ((pair[1] as u16) << 8)
        } else {
            0
        }
    }

    #[inline]
    pub fn set_audio_sample_rate_hz(&mut self, sample_rate_hz: u32) {
        self.audio_sample_rate_hz = sample_rate_hz.clamp(8_000, 192_000);
    }

    // --- Lifecycle & Media Control Plane ---

    pub fn reset(&mut self, hard: bool) {
        self.machine.reset(if hard {
            ResetKind::Hard
        } else {
            ResetKind::Soft
        });
        self.clear_rewind();
    }

    /// Clears native rewind history and resets stale per-frame counters after an internal
    /// machine hard reset (for example, switching GB/GBC hardware mode via `set_gb_profile`).
    pub fn clear_rewind(&mut self) {
        self.rewind.clear();
        self.last_frame.frame_number = 0;
        self.last_frame.rumble = [[0; 2]; 4];
        self.memory_epoch();
    }

    pub fn mount_media_bytes(
        &mut self,
        slot_id: u8,
        bytes: Vec<u8>,
        writable: bool,
    ) -> Result<(), CoreError> {
        let storage = if writable {
            MemoryBlockStorage::new_writable(bytes)
        } else {
            MemoryBlockStorage::new_read_only(bytes)
        };
        self.mount_media_storage(slot_id, Box::new(storage))
    }

    pub fn mount_media_storage(
        &mut self,
        slot_id: u8,
        storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        self.machine.mount_media(slot_id, storage)?;
        self.rewind.clear();
        self.machine.sync_cheats(self.cheats.table());
        self.memory_epoch();
        Ok(())
    }

    /// Mounts a large (>64 MiB) synchronous host-backed media image (e.g. Web Worker
    /// `FileReaderSync` or OPFS `FileSystemSyncAccessHandle`) wrapped inside a 64 KiB × 256
    /// (16 MiB default) [`LruBlockCache`] with zero whole-ROM RAM copy.
    pub fn mount_host_media<C: HostBlockCallbacks + 'static>(
        &mut self,
        slot_id: u8,
        handle: u32,
        total_len: u64,
        writable: bool,
        callbacks: C,
    ) -> Result<(), CoreError> {
        let storage = HostBlockStorage::new(handle, total_len, writable, callbacks);
        let cached = LruBlockCache::new(storage, DEFAULT_WASM_CACHE_BLOCKS);
        self.mount_media_storage(slot_id, Box::new(cached))
    }

    /// Mounts a large (>64 MiB) immutable host-backed HDD image wrapped inside a 64 KiB
    /// [`LruBlockCache`] and a sparse Copy-on-Write [`CowBlockStorage`] overlay (optionally
    /// restoring a persisted `WCOV` overlay blob) without duplicating the base HDD into RAM.
    pub fn mount_cow_host_media<C: HostBlockCallbacks + 'static>(
        &mut self,
        slot_id: u8,
        handle: u32,
        total_len: u64,
        block_size: Option<usize>,
        initial_overlay: Option<&[u8]>,
        callbacks: C,
    ) -> Result<(), CoreError> {
        let base = HostBlockStorage::new(handle, total_len, false, callbacks);
        let cached = LruBlockCache::new(base, DEFAULT_WASM_CACHE_BLOCKS);
        let bs = block_size.unwrap_or(DEFAULT_COW_BLOCK_SIZE);
        let mut cow = CowBlockStorage::with_block_size(Box::new(cached), bs)?;
        if let Some(overlay_bytes) = initial_overlay {
            cow.import_overlay(overlay_bytes)?;
        }
        self.mount_media_storage(slot_id, Box::new(cow))
    }

    pub fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        self.machine.eject_media(slot_id)?;
        self.rewind.clear();
        self.memory_epoch();
        Ok(())
    }

    pub fn mount_firmware(&mut self, slot_id: &str, bytes: Vec<u8>) -> Result<(), CoreError> {
        self.machine.mount_firmware(slot_id, bytes)?;
        self.rewind.clear();
        self.memory_epoch();
        Ok(())
    }

    pub fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.machine.flush_persistent_storage()
    }

    // --- Hot Per-Frame Execution Path ---

    /// Executes exactly one native emulated frame using the pre-allocated linear-memory buffers.
    ///
    /// Performs zero JS heap allocations and zero JSON/serde crossings. Returns the number of
    /// 48 kHz (or host-rate) stereo audio frames written into `audio_buffer_ptr`.
    pub fn run_frame(
        &mut self,
        drc_fill_ratio: f32,
        present_video: bool,
    ) -> Result<u32, CoreError> {
        let input = if let Some(player) = self.movie_player.as_mut() {
            if let Some(frame_input) = player.next_frame() {
                frame_input
            } else {
                self.movie_player = None;
                InputFrame::from_bytes(&self.input_buf)
            }
        } else {
            InputFrame::from_bytes(&self.input_buf)
        };

        if let Some(rec) = self.movie_recorder.as_mut() {
            rec.push_frame(input);
        }

        // Zero-hot-loop-cost cheats: apply RAM cheats at frame boundary and sync CoW ROM table.
        if self.cheats.table().has_active_cheats() {
            if let Some(insp) = self.machine.inspector() {
                self.cheats.apply_frame_to_inspector(insp);
            }
        }
        self.machine.sync_cheats(self.cheats.table());

        self.framebuffer.begin_frame();
        let supports_3d = self.machine.descriptor().supports_gpu_3d;
        let gpu_cap_before = self.gpu_cmd_buf.capacity();
        if supports_3d {
            self.gpu_cmd_buf.clear();
        }

        let (stats, audio_samples_written) = {
            let mut audio_sink = SliceAudioSink::new(
                &mut self.audio_buf,
                self.audio_sample_rate_hz,
                drc_fill_ratio,
            );
            let mut ctx = FrameContext::new(&input, &mut self.framebuffer, &mut audio_sink)
                .with_present_video(present_video);
            if supports_3d && present_video {
                ctx.gpu_commands = Some(&mut self.gpu_cmd_buf);
            }
            let stats = self.machine.run_frame(&mut ctx)?;
            (stats, audio_sink.written_samples() as u32)
        };

        if self.rewind.config().enabled && self.machine.descriptor().supports_save_state {
            // Best-effort rewind snapshot; never breaks gameplay if serialization is disabled.
            let _ = self
                .rewind
                .record_machine_frame(&mut self.machine, stats.frame_number, input);
        }

        let epoch_before = self.epoch_tracker.epoch();
        let mut epoch = self.memory_epoch();
        // Guarantee an epoch bump whenever `gpu_cmd_buf` grows (even if `realloc` extended it
        // in-place at the same base pointer) so JS re-sizes its linear-memory TypedArray view.
        if self.gpu_cmd_buf.capacity() != gpu_cap_before && epoch == epoch_before {
            epoch = self.epoch_tracker.bump();
        }
        let m0 = self.framebuffer.meta(0).unwrap_or_default();
        let m1 = self.framebuffer.meta(1).unwrap_or_default();
        let gpu_bytes = if supports_3d && !self.gpu_cmd_buf.is_empty() {
            self.gpu_cmd_buf.len() as u32
        } else {
            stats.gpu_command_bytes
        };

        self.last_frame = FrameRunSummary {
            frame_number: stats.frame_number,
            cycles_executed: stats.cycles_executed,
            instructions_executed: stats.instructions_executed,
            audio_frames_produced: audio_samples_written / 2,
            audio_samples_written,
            gpu_command_bytes: gpu_bytes,
            video0_width: m0.width,
            video0_height: m0.height,
            video0_format: m0.format as u8,
            video0_field: m0.field as u8,
            video0_updated: m0.presented,
            video1_width: m1.width,
            video1_height: m1.height,
            video1_format: m1.format as u8,
            video1_field: m1.field as u8,
            video1_updated: m1.presented,
            persistent_dirty: stats.persistent_dirty,
            memory_epoch: epoch,
            rumble: stats.rumble,
        };

        Ok(self.last_frame.audio_frames_produced)
    }

    // --- SaveState (`WMLT`) ---

    pub fn save_state_wmlt(&self, compress: bool) -> Result<Vec<u8>, CoreError> {
        save_machine_state(&self.machine, self.schema_version, compress)
    }

    pub fn load_state_wmlt(
        &mut self,
        bytes: &[u8],
        verify_fingerprint: bool,
    ) -> Result<WmltHeader, CoreError> {
        let header = load_machine_state(
            &mut self.machine,
            bytes,
            self.schema_version,
            SchemaPolicy::StrictExact,
            verify_fingerprint,
        )?;
        self.rewind.clear();
        self.memory_epoch();
        Ok(header)
    }

    // --- Cheats ---

    pub fn add_cheat(&mut self, name: &str, code: &str) -> Result<u32, String> {
        let sys_id = self.machine.descriptor().id;
        let id = self
            .cheats
            .parse_and_add(sys_id, name, code)
            .map_err(|e| e.to_string())?;
        self.machine.sync_cheats(self.cheats.table());
        Ok(id)
    }

    pub fn remove_cheat(&mut self, id: u32) -> bool {
        let removed = self.cheats.table_mut().remove(id);
        if removed {
            self.machine.sync_cheats(self.cheats.table());
        }
        removed
    }

    pub fn set_cheat_enabled(&mut self, id: u32, enabled: bool) -> bool {
        let found = self.cheats.table_mut().set_enabled(id, enabled);
        if found {
            self.machine.sync_cheats(self.cheats.table());
        }
        found
    }

    pub fn clear_cheats(&mut self) {
        self.cheats.table_mut().clear();
        self.machine.sync_cheats(self.cheats.table());
    }

    pub fn cheats_json(&self) -> String {
        serde_json::to_string(self.cheats.table()).unwrap_or_else(|_| String::from("{}"))
    }

    // --- Rewind ---

    pub fn set_rewind_config(&mut self, enabled: bool, max_mb: u32, stride: u8) {
        let max_bytes = (max_mb.max(1) as usize).saturating_mul(1024 * 1024);
        self.rewind.set_config(RewindConfig {
            enabled,
            stride,
            max_bytes,
            schema_version: self.schema_version,
        });
        self.memory_epoch();
    }

    pub fn rewind_frames(&mut self, count: usize) -> Result<u64, String> {
        let supports_3d = self.machine.descriptor().supports_gpu_3d;
        let gpu_cap_before = self.gpu_cmd_buf.capacity();
        if supports_3d {
            self.gpu_cmd_buf.clear();
        }
        self.framebuffer.begin_frame();
        let landed = {
            let gpu_opt = if supports_3d {
                Some(&mut self.gpu_cmd_buf)
            } else {
                None
            };
            self.rewind
                .rewind_frames_with_gpu(count, &mut self.machine, &mut self.framebuffer, gpu_opt)
                .map_err(|e| e.to_string())?
        };
        let epoch_before = self.epoch_tracker.epoch();
        let mut epoch = self.memory_epoch();
        if self.gpu_cmd_buf.capacity() != gpu_cap_before && epoch == epoch_before {
            epoch = self.epoch_tracker.bump();
        }
        let m0 = self.framebuffer.meta(0).unwrap_or_default();
        let m1 = self.framebuffer.meta(1).unwrap_or_default();
        let gpu_bytes = if supports_3d && !self.gpu_cmd_buf.is_empty() {
            self.gpu_cmd_buf.len() as u32
        } else {
            0
        };
        self.last_frame.frame_number = landed;
        self.last_frame.audio_samples_written = 0;
        self.last_frame.audio_frames_produced = 0;
        self.last_frame.gpu_command_bytes = gpu_bytes;
        self.last_frame.video0_width = m0.width;
        self.last_frame.video0_height = m0.height;
        self.last_frame.video0_format = m0.format as u8;
        self.last_frame.video0_field = m0.field as u8;
        self.last_frame.video0_updated = m0.presented;
        self.last_frame.video1_width = m1.width;
        self.last_frame.video1_height = m1.height;
        self.last_frame.video1_format = m1.format as u8;
        self.last_frame.video1_field = m1.field as u8;
        self.last_frame.video1_updated = m1.presented;
        self.last_frame.rumble = [[0; 2]; 4];
        self.last_frame.memory_epoch = epoch;
        Ok(landed)
    }

    pub fn rewind_stats(&self) -> RewindStats {
        self.rewind.stats()
    }

    pub fn rewind_memory_bytes(&self) -> usize {
        self.rewind.memory_usage_bytes()
    }

    // --- Movie (`WMOV`) ---

    pub fn start_movie_recording(&mut self, embed_initial_state: bool) -> Result<(), CoreError> {
        let sys_id = self.machine.descriptor().id;
        let fp = self.machine.media_fingerprint();
        let mut movie = WmovMovie::new(sys_id, fp);
        movie.set_cheat_hash(self.cheats.active_table_hash());
        if embed_initial_state {
            let state = self.save_state_wmlt(true)?;
            movie.set_initial_state(state);
        }
        self.movie_recorder = Some(movie);
        Ok(())
    }

    pub fn stop_movie_recording(&mut self) -> Result<Vec<u8>, String> {
        let movie = self
            .movie_recorder
            .take()
            .ok_or_else(|| String::from("no active movie recording"))?;
        movie.encode().map_err(|e| e.to_string())
    }

    pub fn load_movie_bytes(&mut self, bytes: &[u8]) -> Result<u64, String> {
        let movie = WmovMovie::decode(bytes).map_err(|e| e.to_string())?;
        let total = movie.total_frames();
        if let Some(init_state) = movie.initial_state.as_deref() {
            self.load_state_wmlt(init_state, false)
                .map_err(|e| e.to_string())?;
        } else {
            self.reset(true);
        }
        self.movie_player = Some(WmovPlayer::new(movie));
        Ok(total)
    }

    pub fn stop_movie_playback(&mut self) {
        self.movie_player = None;
    }

    // --- Debug / Inspector Control Plane ---

    pub fn step_instruction(&mut self) -> Result<StepStats, CoreError> {
        let input = InputFrame::from_bytes(&self.input_buf);
        let mut audio = NullAudioSink::new();
        let mut ctx = FrameContext::new(&input, &mut self.framebuffer, &mut audio);
        let stats = self.machine.step_instruction(&mut ctx, None)?;
        self.memory_epoch();
        Ok(stats)
    }

    pub fn step_cycles(&mut self, max_cycles: u32) -> Result<StepStats, CoreError> {
        let input = InputFrame::from_bytes(&self.input_buf);
        let mut audio = NullAudioSink::new();
        let mut ctx = FrameContext::new(&input, &mut self.framebuffer, &mut audio);
        let stats = self.machine.step_cycles(max_cycles, &mut ctx)?;
        self.memory_epoch();
        Ok(stats)
    }

    pub fn debug_registers_json(&mut self, cpu_id: u8) -> String {
        match self.machine.inspector() {
            Some(insp) => {
                let regs = insp.read_registers(cpu_id);
                serde_json::to_string(&regs).unwrap_or_else(|_| String::from("[]"))
            }
            None => String::from("[]"),
        }
    }

    pub fn debug_disassemble_json(&mut self, cpu_id: u8, addr: u32, count: usize) -> String {
        match self.machine.inspector() {
            Some(insp) => {
                let lines = insp.disassemble(cpu_id, addr, count);
                serde_json::to_string(&lines).unwrap_or_else(|_| String::from("[]"))
            }
            None => String::from("[]"),
        }
    }

    pub fn debug_memory_regions_json(&mut self) -> String {
        match self.machine.inspector() {
            Some(insp) => {
                serde_json::to_string(insp.memory_regions()).unwrap_or_else(|_| String::from("[]"))
            }
            None => String::from("[]"),
        }
    }

    pub fn debug_read_memory(&mut self, region_id: u8, offset: u32, len: usize) -> Vec<u8> {
        match self.machine.inspector() {
            Some(insp) => {
                let mut out = vec![0u8; len.min(1024 * 1024)];
                let n = insp.read_memory(region_id, offset, &mut out);
                out.truncate(n);
                out
            }
            None => Vec::new(),
        }
    }

    pub fn debug_write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
        match self.machine.inspector() {
            Some(insp) => insp.write_memory(region_id, offset, data),
            None => 0,
        }
    }

    pub fn debug_video_snapshot_json(&mut self) -> String {
        match self.machine.inspector() {
            Some(insp) => {
                let snap = insp.inspect_video_state();
                serde_json::to_string(&snap).unwrap_or_else(|_| String::from("{}"))
            }
            None => String::from("{}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::{
        BreakpointKind, CheatTable, DebugInspector, DebugProbe, DisasmLine, DisplayDescriptor,
        FrameStats, GpuCommandOpcode, InterlaceField, MemoryRegionDesc, PixelFormat, RegisterEntry,
        SaveStateReader, SaveStateWriter, ShaderPipelineId, SystemId, VideoDebugSnapshot,
    };

    static DUAL_3D_DESC: SystemDescriptor = SystemDescriptor {
        id: SystemId::Nds,
        display_name: "MOCK-NDS",
        native_fps_num: 33_513_982,
        native_fps_den: 560_190,
        displays: &[
            DisplayDescriptor {
                id: 0,
                label: "Top",
                max_width: 256,
                max_height: 192,
                par_num: 1,
                par_den: 1,
                aspect_num: 4,
                aspect_den: 3,
                touch_capable: false,
            },
            DisplayDescriptor {
                id: 1,
                label: "Bottom",
                max_width: 256,
                max_height: 192,
                par_num: 1,
                par_den: 1,
                aspect_num: 4,
                aspect_den: 3,
                touch_capable: true,
            },
        ],
        input_ports: &[],
        media_slots: &[],
        firmware_slots: &[],
        supports_gpu_3d: true,
        supports_save_state: true,
        default_rewind_stride: 4,
    };

    static REGIONS: &[MemoryRegionDesc] = &[MemoryRegionDesc {
        id: 0,
        name: "WRAM",
        base_addr: 0,
        size: 64,
        writable: true,
    }];

    struct Dual3dMock {
        frame: u64,
        wram: [u8; 64],
        extra_vertex_bytes: usize,
        mounted_media: Option<Box<dyn BlockStorage>>,
        last_header_sample: [u8; 16],
        last_high_offset_sample: [u8; 16],
    }

    impl Dual3dMock {
        fn new() -> Self {
            Self {
                frame: 0,
                wram: [0; 64],
                extra_vertex_bytes: 0,
                mounted_media: None,
                last_header_sample: [0; 16],
                last_high_offset_sample: [0; 16],
            }
        }
    }

    impl DebugInspector for Dual3dMock {
        fn cpu_count(&self) -> u8 {
            2
        }
        fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry> {
            vec![RegisterEntry::new(
                "R15",
                if cpu_id == 0 {
                    0x0200_0000
                } else {
                    0x0380_0000
                },
                32,
            )]
        }
        fn disassemble(&self, _: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
            (0..count)
                .map(|i| DisasmLine {
                    addr: addr + (i as u32) * 4,
                    bytes: [0; 8],
                    byte_len: 4,
                    text: String::from("NOP"),
                })
                .collect()
        }
        fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
            REGIONS
        }
        fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
            if region_id != 0 || offset as usize >= self.wram.len() {
                return 0;
            }
            let n = out.len().min(self.wram.len() - offset as usize);
            out[..n].copy_from_slice(&self.wram[offset as usize..offset as usize + n]);
            n
        }
        fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
            if region_id != 0 || offset as usize >= self.wram.len() {
                return 0;
            }
            let n = data.len().min(self.wram.len() - offset as usize);
            self.wram[offset as usize..offset as usize + n].copy_from_slice(&data[..n]);
            n
        }
        fn inspect_video_state(&self) -> VideoDebugSnapshot {
            VideoDebugSnapshot {
                frame: self.frame,
                ..VideoDebugSnapshot::default()
            }
        }
        fn set_breakpoint(&mut self, _: u8, _: u32, _: BreakpointKind) -> u32 {
            1
        }
        fn clear_breakpoint(&mut self, _: u32) {}
    }

    impl Machine for Dual3dMock {
        fn descriptor(&self) -> &'static SystemDescriptor {
            &DUAL_3D_DESC
        }
        fn reset(&mut self, _: ResetKind) {
            self.frame = 0;
            self.wram.fill(0);
        }
        fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
            self.frame += 1;
            ctx.video.present(
                0,
                256,
                192,
                PixelFormat::Rgba8888,
                InterlaceField::Progressive,
            );
            ctx.video.present(
                1,
                256,
                192,
                PixelFormat::Rgba8888,
                InterlaceField::Progressive,
            );
            if let Some(gpu) = ctx.gpu_commands.as_deref_mut() {
                gpu.push_begin_pass(0, 1, 0xFF00_0000, 1.0);
                gpu.push_bind_pipeline(ShaderPipelineId::Nds3d, 0);
                gpu.push_set_uniforms(0, &[0u8; 64]);
                if self.extra_vertex_bytes > 0 {
                    let vtx = vec![0xA5u8; self.extra_vertex_bytes];
                    let count = (self.extra_vertex_bytes / 48) as u32;
                    gpu.push_upload_vertices(48, count, &vtx);
                    gpu.push_upload_indices(0, 3, &[0, 0, 1, 0, 2, 0]);
                    gpu.push_draw_indexed(3, 3, 0, 0);
                } else {
                    gpu.push_draw_arrays(3, 0, 12);
                }
                gpu.push_end_pass();
            }
            Ok(FrameStats {
                frame_number: self.frame,
                video_updated: true,
                rumble: [[0x40, 0x80], [0x00, 0xFF], [0x12, 0x34], [0xAA, 0x55]],
                ..FrameStats::default()
            })
        }
        fn step_cycles(
            &mut self,
            c: u32,
            _: &mut FrameContext<'_>,
        ) -> Result<StepStats, CoreError> {
            Ok(StepStats {
                cycles_executed: c,
                ..StepStats::default()
            })
        }
        fn step_instruction(
            &mut self,
            _: &mut FrameContext<'_>,
            _: Option<&mut dyn DebugProbe>,
        ) -> Result<StepStats, CoreError> {
            Ok(StepStats {
                cycles_executed: 4,
                instructions_executed: 1,
                ..StepStats::default()
            })
        }
        fn mount_media(
            &mut self,
            slot_id: u8,
            mut storage: Box<dyn BlockStorage>,
        ) -> Result<(), CoreError> {
            if slot_id == 0 {
                if storage.len() >= 16 {
                    storage.read_exact_at(0, &mut self.last_header_sample)?;
                }
                let high_off = 96 * 1024 * 1024u64;
                if storage.len() >= high_off + 16 {
                    storage.read_exact_at(high_off, &mut self.last_high_offset_sample)?;
                    // Re-read inside block 0 to exercise the 64 KiB LRU cache hit path.
                    let mut again = [0u8; 16];
                    storage.read_exact_at(16, &mut again)?;
                }
                self.mounted_media = Some(storage);
                Ok(())
            } else if slot_id == 1 {
                if storage.is_writable() && storage.len() >= 4 {
                    storage.write_at(0, &[0xDE, 0xAD, 0xBE, 0xEF])?;
                }
                self.mounted_media = Some(storage);
                Ok(())
            } else {
                Err(CoreError::InvalidSlot(slot_id))
            }
        }
        fn eject_media(&mut self, _: u8) -> Result<(), CoreError> {
            self.mounted_media = None;
            Ok(())
        }
        fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
            writer.write_section_bytes("WRAM", 1, &self.wram)?;
            Ok(())
        }
        fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
            let (_, data) = reader.read_section_bytes("WRAM")?;
            self.wram.copy_from_slice(data);
            Ok(())
        }
        fn take_dirty_pages(&mut self, out: &mut [u64]) {
            out.fill(0);
        }
        fn sync_cheats(&mut self, _: &CheatTable) {}
        fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
            if let Some(storage) = self.mounted_media.as_mut() {
                storage.flush()?;
            }
            Ok(())
        }
        fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
            Some(self)
        }
    }

    #[test]
    fn dual_screen_3d_gpu_commands_and_inspector_ram_cheats() {
        let mut bridge = WasmMachineBridge::new(Dual3dMock::new(), 1);
        let layout = bridge.hot_buffer_layout();
        assert_eq!(layout.input_len, 128);
        assert_eq!(layout.video0_capacity_bytes, 256 * 192 * 4);
        assert_eq!(layout.video1_capacity_bytes, 256 * 192 * 4);
        assert!(layout.gpu_cmd_capacity_bytes >= DEFAULT_GPU_CMD_CAPACITY as u32);

        // Add raw RAM cheat + Action Replay DS cheat targeting WRAM offsets at frame boundary.
        bridge.add_cheat("HP", "0010:8:77").unwrap();
        bridge.add_cheat("ARDS32", "00000020 11223344").unwrap();
        let epoch_before = bridge.memory_epoch();
        bridge.run_frame(0.5, true).unwrap();

        assert_eq!(
            bridge.last_frame_summary().rumble,
            [[0x40, 0x80], [0x00, 0xFF], [0x12, 0x34], [0xAA, 0x55]]
        );
        assert_eq!(bridge.last_frame_rumble(0), 0x8040);
        assert_eq!(bridge.last_frame_rumble(1), 0xFF00);
        assert_eq!(bridge.last_frame_rumble(2), 0x3412);
        assert_eq!(bridge.last_frame_rumble(3), 0x55AA);
        assert_eq!(bridge.last_frame_rumble(4), 0);
        assert_eq!(bridge.last_frame_rumble(255), 0);

        assert_eq!(bridge.debug_read_memory(0, 0x10, 1), vec![0x77]);
        assert_eq!(
            bridge.debug_read_memory(0, 0x20, 4),
            vec![0x44, 0x33, 0x22, 0x11]
        );
        assert!(bridge.gpu_cmd_buffer_len() > 12);
        assert_eq!(
            bridge.last_frame_summary().gpu_command_bytes,
            bridge.gpu_cmd_buffer_len()
        );
        assert!(bridge.last_frame_summary().video0_updated);
        assert!(bridge.last_frame_summary().video1_updated);
        assert_eq!(bridge.memory_epoch(), epoch_before);
        let ops: Vec<GpuCommandOpcode> = bridge.gpu_cmd_buffer().iter().map(|c| c.opcode).collect();
        assert_eq!(
            ops,
            vec![
                GpuCommandOpcode::BeginPass,
                GpuCommandOpcode::BindPipeline,
                GpuCommandOpcode::SetUniforms,
                GpuCommandOpcode::DrawArrays,
                GpuCommandOpcode::EndPass,
            ]
        );

        // Force `gpu_cmd_buf` to grow past DEFAULT_GPU_CMD_CAPACITY (256 KiB):
        // must update `last_frame.gpu_command_bytes` AND bump `memory_epoch()`.
        bridge.machine_mut().extra_vertex_bytes = DEFAULT_GPU_CMD_CAPACITY + 48 * 1024;
        bridge.run_frame(0.5, true).unwrap();
        let epoch_after = bridge.memory_epoch();
        assert!(epoch_after > epoch_before);
        assert_eq!(bridge.last_frame_summary().memory_epoch, epoch_after);
        assert!(bridge.gpu_cmd_buffer_len() as usize > DEFAULT_GPU_CMD_CAPACITY);
        assert_eq!(
            bridge.last_frame_summary().gpu_command_bytes,
            bridge.gpu_cmd_buffer_len()
        );
        let grown_layout = bridge.hot_buffer_layout();
        assert!(grown_layout.gpu_cmd_capacity_bytes >= bridge.gpu_cmd_buffer_len());
        let grown_ops: Vec<GpuCommandOpcode> =
            bridge.gpu_cmd_buffer().iter().map(|c| c.opcode).collect();
        assert_eq!(
            grown_ops,
            vec![
                GpuCommandOpcode::BeginPass,
                GpuCommandOpcode::BindPipeline,
                GpuCommandOpcode::SetUniforms,
                GpuCommandOpcode::UploadVertices,
                GpuCommandOpcode::UploadIndices,
                GpuCommandOpcode::DrawIndexed,
                GpuCommandOpcode::EndPass,
            ]
        );

        assert!(bridge.debug_registers_json(0).contains("R15"));
        assert!(bridge
            .debug_disassemble_json(0, 0x0200_0000, 2)
            .contains("NOP"));
        assert!(bridge.debug_memory_regions_json().contains("WRAM"));
        assert!(bridge.debug_video_snapshot_json().contains("\"frame\":2"));
        assert_eq!(bridge.step_instruction().unwrap().instructions_executed, 1);
        assert_eq!(bridge.step_cycles(128).unwrap().cycles_executed, 128);
    }

    #[test]
    fn mount_host_media_streams_over_64mib_rom_via_lru_without_full_copy() {
        use std::sync::{Arc, Mutex};
        use wasmulator_core_api::StorageError;

        #[derive(Default)]
        struct Telemetry {
            reads: u32,
            bytes_read: u64,
            writes: u32,
            flushes: u32,
            last_handle: u32,
            written_bytes: Vec<u8>,
        }

        struct SyntheticHostCallbacks {
            telemetry: Arc<Mutex<Telemetry>>,
        }

        impl HostBlockCallbacks for SyntheticHostCallbacks {
            fn read_at(
                &mut self,
                handle: u32,
                offset: u64,
                out: &mut [u8],
            ) -> Result<usize, StorageError> {
                let mut t = self.telemetry.lock().unwrap();
                t.reads += 1;
                t.bytes_read += out.len() as u64;
                t.last_handle = handle;
                for (i, b) in out.iter_mut().enumerate() {
                    let pos = offset + i as u64;
                    *b = ((pos ^ (pos >> 16) ^ 0x5A) & 0xFF) as u8;
                }
                Ok(out.len())
            }

            fn write_at(
                &mut self,
                handle: u32,
                _offset: u64,
                data: &[u8],
            ) -> Result<usize, StorageError> {
                let mut t = self.telemetry.lock().unwrap();
                t.writes += 1;
                t.last_handle = handle;
                t.written_bytes = data.to_vec();
                Ok(data.len())
            }

            fn flush(&mut self, handle: u32) -> Result<(), StorageError> {
                let mut t = self.telemetry.lock().unwrap();
                t.flushes += 1;
                t.last_handle = handle;
                Ok(())
            }
        }

        let mut bridge = WasmMachineBridge::new(Dual3dMock::new(), 1);
        let telemetry = Arc::new(Mutex::new(Telemetry::default()));
        let rom_len = 128 * 1024 * 1024u64; // 128 MiB (>64 MiB streaming threshold)

        bridge
            .mount_host_media(
                0,
                42,
                rom_len,
                false,
                SyntheticHostCallbacks {
                    telemetry: Arc::clone(&telemetry),
                },
            )
            .unwrap();

        // Verify exact bytes streamed from offset 0 and offset 96 MiB.
        for i in 0..16u64 {
            assert_eq!(
                bridge.machine().last_header_sample[i as usize],
                ((i ^ (i >> 16) ^ 0x5A) & 0xFF) as u8
            );
            let pos = 96 * 1024 * 1024 + i;
            assert_eq!(
                bridge.machine().last_high_offset_sample[i as usize],
                ((pos ^ (pos >> 16) ^ 0x5A) & 0xFF) as u8
            );
        }

        // Only 2 × 64 KiB blocks fetched (third read at offset 16 hit block 0 in LruBlockCache).
        {
            let t = telemetry.lock().unwrap();
            assert_eq!(t.last_handle, 42);
            assert_eq!(t.reads, 2);
            assert_eq!(t.bytes_read, (LRU_BLOCK_SIZE * 2) as u64);
        }

        // Verify writable host media write-through and flush forwarding.
        let save_telemetry = Arc::new(Mutex::new(Telemetry::default()));
        bridge
            .mount_host_media(
                1,
                99,
                64 * 1024,
                true,
                SyntheticHostCallbacks {
                    telemetry: Arc::clone(&save_telemetry),
                },
            )
            .unwrap();
        bridge.flush_persistent_storage().unwrap();
        let st = save_telemetry.lock().unwrap();
        assert_eq!(st.last_handle, 99);
        assert_eq!(st.writes, 1);
        assert_eq!(st.written_bytes, vec![0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(st.flushes, 1);
    }

    #[test]
    fn frame_run_summary_serde_defaults_rumble_and_supports_aux_display() {
        // Legacy JSON missing `rumble` must deserialize cleanly with zeroed 4P motors.
        let legacy_json = r#"{
            "frame_number": 7,
            "cycles_executed": 1000,
            "instructions_executed": 250,
            "audio_frames_produced": 800,
            "audio_samples_written": 1600,
            "gpu_command_bytes": 0,
            "video0_width": 640,
            "video0_height": 480,
            "video0_format": 0,
            "video0_field": 0,
            "video0_updated": true,
            "video1_width": 48,
            "video1_height": 32,
            "video1_format": 0,
            "video1_field": 0,
            "video1_updated": true,
            "persistent_dirty": false,
            "memory_epoch": 1
        }"#;
        let parsed: FrameRunSummary = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(parsed.rumble, [[0, 0]; 4]);
        assert_eq!(parsed.video1_width, 48);
        assert_eq!(parsed.video1_height, 32);

        let mut with_rumble = parsed;
        with_rumble.rumble = [[10, 20], [30, 40], [50, 60], [255, 128]];
        let encoded = serde_json::to_string(&with_rumble).unwrap();
        let round_tripped: FrameRunSummary = serde_json::from_str(&encoded).unwrap();
        assert_eq!(round_tripped, with_rumble);
    }

    #[test]
    fn wasm_bridge_gb_single_display_mbc5_rumble_cheats_wmlt_wmov_and_rewind() {
        use wasmulator_core_api::button_bits;

        static GB_DESC: SystemDescriptor = SystemDescriptor {
            id: SystemId::Gb,
            display_name: "GB / GBC",
            native_fps_num: 4_194_304,
            native_fps_den: 70_224,
            displays: &[DisplayDescriptor {
                id: 0,
                label: "LCD",
                max_width: 160,
                max_height: 144,
                par_num: 1,
                par_den: 1,
                aspect_num: 10,
                aspect_den: 9,
                touch_capable: false,
            }],
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };

        struct MockGbBridgeMachine {
            frame: u64,
            rumble_on: bool,
            last_cheat_count: usize,
        }

        impl Machine for MockGbBridgeMachine {
            fn descriptor(&self) -> &'static SystemDescriptor {
                &GB_DESC
            }
            fn reset(&mut self, _: ResetKind) {
                self.frame = 0;
                self.rumble_on = false;
            }
            fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
                self.frame += 1;
                self.rumble_on = ctx.input.button_pressed(0, button_bits::A);
                if ctx.present_video {
                    if let Some(mut surf) =
                        ctx.video.surface_mut(0, 160, 144, PixelFormat::Rgba8888)
                    {
                        surf.put_pixel_rgba8888(0, 0, [0x9B, 0xBC, 0x0F, 0xFF]);
                    }
                    ctx.video.present(
                        0,
                        160,
                        144,
                        PixelFormat::Rgba8888,
                        InterlaceField::Progressive,
                    );
                }
                let samples = [0.0f32; 1600];
                ctx.audio.push_stereo_f32(&samples);
                let rumble = if self.rumble_on {
                    [[0xE0, 0xFF], [0, 0], [0, 0], [0, 0]]
                } else {
                    [[0; 2]; 4]
                };
                Ok(FrameStats {
                    cycles_executed: 70_224,
                    instructions_executed: 17_556,
                    frame_number: self.frame,
                    audio_frames_produced: 800,
                    gpu_command_bytes: 0,
                    video_updated: ctx.present_video,
                    persistent_dirty: false,
                    rumble,
                })
            }
            fn step_cycles(
                &mut self,
                _: u32,
                _: &mut FrameContext<'_>,
            ) -> Result<StepStats, CoreError> {
                Ok(StepStats::default())
            }
            fn step_instruction(
                &mut self,
                _: &mut FrameContext<'_>,
                _: Option<&mut dyn DebugProbe>,
            ) -> Result<StepStats, CoreError> {
                Ok(StepStats::default())
            }
            fn mount_media(&mut self, _: u8, _: Box<dyn BlockStorage>) -> Result<(), CoreError> {
                Ok(())
            }
            fn eject_media(&mut self, _: u8) -> Result<(), CoreError> {
                Ok(())
            }
            fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
                let mut raw = [0u8; 9];
                raw[0..8].copy_from_slice(&self.frame.to_le_bytes());
                raw[8] = u8::from(self.rumble_on);
                writer.write_section_bytes("GB_MOCK", 1, &raw)?;
                Ok(())
            }
            fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
                reader.expect_system(SystemId::Gb, 1)?;
                let (_, raw) = reader.read_section_bytes("GB_MOCK")?;
                self.frame = u64::from_le_bytes(raw[0..8].try_into().unwrap());
                self.rumble_on = raw[8] != 0;
                Ok(())
            }
            fn take_dirty_pages(&mut self, out: &mut [u64]) {
                out.fill(0);
            }
            fn sync_cheats(&mut self, cheats: &CheatTable) {
                self.last_cheat_count = cheats.entries().len();
            }
            fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
                Ok(())
            }
        }

        let mut bridge = WasmMachineBridge::new(
            MockGbBridgeMachine {
                frame: 0,
                rumble_on: false,
                last_cheat_count: 0,
            },
            1,
        );
        assert_eq!(bridge.descriptor().id, SystemId::Gb);
        assert!(bridge.descriptor_json().contains("\"Gb\""));
        assert_eq!(bridge.video_buffer_len(0), 160 * 144 * 4);
        assert_eq!(bridge.video_buffer_len(1), 0);

        // Press A on port 0 -> MBC5 rumble active on port 0, silent on ports 1..4.
        let mut inp = InputFrame::neutral();
        inp.set_button(0, button_bits::A, true);
        bridge.input_buffer_mut().copy_from_slice(&inp.to_bytes());
        bridge.run_frame(0.5, true).unwrap();
        assert_eq!(bridge.video_width(0), 160);
        assert_eq!(bridge.video_height(0), 144);
        assert_eq!(bridge.last_frame_rumble(0), 0xFFE0);
        assert_eq!(bridge.last_frame_rumble(1), 0);
        assert_eq!(bridge.last_frame_rumble(2), 0);
        assert_eq!(bridge.last_frame_rumble(3), 0);
        assert_eq!(
            bridge.last_frame_summary().rumble,
            [[0xE0, 0xFF], [0, 0], [0, 0], [0, 0]]
        );

        // WMLT save/load + WMOV v2 record/replay + stride-1 rewind.
        let state = bridge.save_state_wmlt(true).unwrap();
        assert_eq!(u16::from_le_bytes([state[8], state[9]]), 7);

        bridge.start_movie_recording(true).unwrap();
        bridge.run_frame(0.5, true).unwrap();
        let movie = bridge.stop_movie_recording().unwrap();
        assert_eq!(u16::from_le_bytes([movie[8], movie[9]]), 7);

        let landed = bridge.rewind_frames(1).unwrap();
        assert_eq!(landed, 1);
        assert_eq!(bridge.last_frame_rumble(0), 0); // rewind clears stale rumble output

        bridge.load_state_wmlt(&state, true).unwrap();
        assert_eq!(bridge.machine().frame, 1);

        let total = bridge.load_movie_bytes(&movie).unwrap();
        assert_eq!(total, 1);
        bridge.input_buffer_mut().fill(0);
        bridge.run_frame(0.5, true).unwrap();
        assert_eq!(bridge.last_frame_rumble(0), 0xFFE0); // replayed button A triggers MBC5 rumble

        // GB Game Genie (6/9-char), GB/GBC GameShark (standard & WRAM bank), and Raw cheats.
        bridge.add_cheat("GG6", "004-BCE").unwrap();
        bridge.add_cheat("GG9", "004-BCE-E66").unwrap();
        bridge.add_cheat("GS Std", "01FF16D0").unwrap();
        bridge.add_cheat("GS GBC", "92AB20D1").unwrap();
        bridge.add_cheat("Raw", "C010:8:7F").unwrap();
        assert_eq!(bridge.machine().last_cheat_count, 5);

        // Reset clears rumble cleanly.
        bridge.reset(true);
        assert_eq!(bridge.last_frame_rumble(0), 0);

        // clear_rewind clears native rewind buffer, frame_number, and stale rumble after internal mode reset.
        bridge.input_buffer_mut().copy_from_slice(&inp.to_bytes());
        bridge.run_frame(0.5, true).unwrap();
        bridge.run_frame(0.5, true).unwrap();
        assert!(bridge.rewind_memory_bytes() > 0);
        assert_eq!(bridge.last_frame_summary().frame_number, 2);
        assert_eq!(bridge.last_frame_rumble(0), 0xFFE0);
        bridge.clear_rewind();
        assert_eq!(bridge.rewind_memory_bytes(), 0);
        assert_eq!(bridge.last_frame_summary().frame_number, 0);
        assert_eq!(bridge.last_frame_rumble(0), 0);
        assert!(bridge.rewind_frames(1).is_err());
    }

    #[test]
    fn bridge_3d_rewind_emits_wgp1_and_fast_forward_skips_gpu_commands() {
        let mut bridge = WasmMachineBridge::new(Dual3dMock::new(), 1);
        // Fast-forward frame (present_video = false) must NOT populate gpu_cmd_buf.
        bridge.run_frame(0.5, false).unwrap();
        assert_eq!(bridge.gpu_cmd_buffer_len(), 0);
        assert_eq!(bridge.last_frame_summary().gpu_command_bytes, 0);

        // Run 12 presented frames (stride=4 -> keyframes at 1, 5, 9, 13).
        for _ in 0..12 {
            bridge.run_frame(0.5, true).unwrap();
        }
        assert!(bridge.gpu_cmd_buffer_len() > 12);

        // Rewind 8 frames (13 -> 5, directly onto keyframe 5) and verify fresh WGP1 emitted!
        let landed = bridge.rewind_frames(8).unwrap();
        assert_eq!(landed, 5);
        assert!(
            bridge.gpu_cmd_buffer_len() > 12,
            "3D rewind must emit fresh WGP1 commands"
        );
        assert_eq!(
            bridge.last_frame_summary().gpu_command_bytes,
            bridge.gpu_cmd_buffer_len()
        );
    }

    #[test]
    fn wasm_bridge_pce_dynamic_width_4p_multitap_raw_cheats_wmlt_wmov_and_adaptive_rewind() {
        use wasmulator_core_api::button_bits;

        static PCE_DESC: SystemDescriptor = SystemDescriptor {
            id: SystemId::Pce,
            display_name: "PC Engine",
            native_fps_num: 21_477_272,
            native_fps_den: 358_770,
            displays: &[DisplayDescriptor {
                id: 0,
                label: "VCE",
                max_width: 512,
                max_height: 242,
                par_num: 1,
                par_den: 1,
                aspect_num: 4,
                aspect_den: 3,
                touch_capable: false,
            }],
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };

        static PCE_REGIONS: &[MemoryRegionDesc] = &[
            MemoryRegionDesc {
                id: 0,
                name: "WRAM",
                base_addr: 0x2000,
                size: 0x2000,
                writable: true,
            },
            MemoryRegionDesc {
                id: 2,
                name: "ARCADE_DRAM",
                base_addr: 0,
                size: 0x20_0000,
                writable: true,
            },
        ];

        struct MockPceBridgeMachine {
            frame: u64,
            active_width: u16,
            active_height: u16,
            wram: [u8; 0x2000],
            arcade_dram: Vec<u8>,
            last_multitap_buttons: [u32; 4],
            last_cheat_count: usize,
        }

        impl DebugInspector for MockPceBridgeMachine {
            fn cpu_count(&self) -> u8 {
                1
            }
            fn read_registers(&self, _cpu_id: u8) -> Vec<RegisterEntry> {
                vec![RegisterEntry::new("PC", 0xE000, 16)]
            }
            fn disassemble(&self, _: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
                (0..count)
                    .map(|i| DisasmLine {
                        addr: addr + i as u32,
                        bytes: [0xEA, 0, 0, 0, 0, 0, 0, 0],
                        byte_len: 1,
                        text: String::from("NOP"),
                    })
                    .collect()
            }
            fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
                PCE_REGIONS
            }
            fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
                let slice = if region_id == 2 {
                    self.arcade_dram
                        .get(offset as usize..(offset as usize).saturating_add(out.len()))
                } else if (0x2000..0x4000).contains(&offset) {
                    let off = (offset - 0x2000) as usize;
                    self.wram.get(off..off.saturating_add(out.len()))
                } else if (0x1F_0000..0x1F_2000).contains(&offset) {
                    let off = (offset - 0x1F_0000) as usize;
                    self.wram.get(off..off.saturating_add(out.len()))
                } else {
                    None
                };
                if let Some(src) = slice {
                    out.copy_from_slice(src);
                    out.len()
                } else {
                    0
                }
            }
            fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
                let dst = if region_id == 2 {
                    self.arcade_dram
                        .get_mut(offset as usize..(offset as usize).saturating_add(data.len()))
                } else if (0x2000..0x4000).contains(&offset) {
                    let off = (offset - 0x2000) as usize;
                    self.wram.get_mut(off..off.saturating_add(data.len()))
                } else if (0x1F_0000..0x1F_2000).contains(&offset) {
                    let off = (offset - 0x1F_0000) as usize;
                    self.wram.get_mut(off..off.saturating_add(data.len()))
                } else {
                    None
                };
                if let Some(slot) = dst {
                    slot.copy_from_slice(data);
                    data.len()
                } else {
                    0
                }
            }
            fn inspect_video_state(&self) -> VideoDebugSnapshot {
                VideoDebugSnapshot::default()
            }
            fn set_breakpoint(&mut self, _: u8, _: u32, _: BreakpointKind) -> u32 {
                0
            }
            fn clear_breakpoint(&mut self, _: u32) {}
        }

        impl Machine for MockPceBridgeMachine {
            fn descriptor(&self) -> &'static SystemDescriptor {
                &PCE_DESC
            }
            fn reset(&mut self, _: ResetKind) {
                self.frame = 0;
                self.active_width = 256;
                self.active_height = 224;
                self.wram.fill(0);
                self.arcade_dram.fill(0);
                self.last_multitap_buttons = [0; 4];
            }
            fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
                self.frame += 1;
                self.last_multitap_buttons = ctx.input.pad_buttons;
                // Cycle through PCE VCE dot-clock widths (256 / 341 / 512) and heights (224..242).
                let (w, h) = match self.frame % 3 {
                    1 => (256u16, 224u16),
                    2 => (341u16, 240u16),
                    _ => (512u16, 242u16),
                };
                self.active_width = w;
                self.active_height = h;
                if ctx.present_video {
                    if let Some(mut surf) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
                        surf.put_pixel_rgba8888(0, 0, [0x22, 0x99, 0xEE, 0xFF]);
                    }
                    ctx.video
                        .present(0, w, h, PixelFormat::Rgba8888, InterlaceField::Progressive);
                }
                let samples = [0.0f32; 1604];
                ctx.audio.push_stereo_f32(&samples);
                Ok(FrameStats {
                    cycles_executed: 119_590,
                    instructions_executed: 30_000,
                    frame_number: self.frame,
                    audio_frames_produced: 802,
                    gpu_command_bytes: 0,
                    video_updated: ctx.present_video,
                    persistent_dirty: false,
                    rumble: [[0; 2]; 4],
                })
            }
            fn step_cycles(
                &mut self,
                _: u32,
                _: &mut FrameContext<'_>,
            ) -> Result<StepStats, CoreError> {
                Ok(StepStats::default())
            }
            fn step_instruction(
                &mut self,
                _: &mut FrameContext<'_>,
                _: Option<&mut dyn DebugProbe>,
            ) -> Result<StepStats, CoreError> {
                Ok(StepStats::default())
            }
            fn mount_media(&mut self, _: u8, _: Box<dyn BlockStorage>) -> Result<(), CoreError> {
                Ok(())
            }
            fn eject_media(&mut self, _: u8) -> Result<(), CoreError> {
                Ok(())
            }
            fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
                let mut meta = [0u8; 28];
                meta[0..8].copy_from_slice(&self.frame.to_le_bytes());
                meta[8..10].copy_from_slice(&self.active_width.to_le_bytes());
                meta[10..12].copy_from_slice(&self.active_height.to_le_bytes());
                for (i, b) in self.last_multitap_buttons.iter().enumerate() {
                    let off = 12 + i * 4;
                    meta[off..off + 4].copy_from_slice(&b.to_le_bytes());
                }
                writer.write_section_bytes("PCE_META", 1, &meta)?;
                writer.write_section_bytes("WRAM", 1, &self.wram)?;
                Ok(())
            }
            fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
                reader.expect_system(SystemId::Pce, 1)?;
                let (_, meta) = reader.read_section_bytes("PCE_META")?;
                self.frame = u64::from_le_bytes(meta[0..8].try_into().unwrap());
                self.active_width = u16::from_le_bytes([meta[8], meta[9]]);
                self.active_height = u16::from_le_bytes([meta[10], meta[11]]);
                for i in 0..4 {
                    let off = 12 + i * 4;
                    self.last_multitap_buttons[i] =
                        u32::from_le_bytes(meta[off..off + 4].try_into().unwrap());
                }
                let (_, wram) = reader.read_section_bytes("WRAM")?;
                self.wram.copy_from_slice(wram);
                Ok(())
            }
            fn take_dirty_pages(&mut self, out: &mut [u64]) {
                out.fill(0);
            }
            fn sync_cheats(&mut self, cheats: &CheatTable) {
                self.last_cheat_count = cheats.entries().len();
            }
            fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
                Ok(())
            }
            fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
                Some(self)
            }
        }

        let mut bridge = WasmMachineBridge::new(
            MockPceBridgeMachine {
                frame: 0,
                active_width: 256,
                active_height: 224,
                wram: [0u8; 0x2000],
                arcade_dram: vec![0u8; 0x20_0000],
                last_multitap_buttons: [0; 4],
                last_cheat_count: 0,
            },
            1,
        );
        assert_eq!(bridge.descriptor().id, SystemId::Pce);
        assert!(bridge.descriptor_json().contains("\"Pce\""));
        assert_eq!(bridge.video_buffer_len(0), 512 * 242 * 4);
        assert_eq!(bridge.video_buffer_len(1), 0);

        let initial_epoch = bridge.memory_epoch();

        // Drive 4P Multitap + 6-button inputs across dynamic 256 / 341 / 512 horizontal modes.
        let mut inp = InputFrame::neutral();
        inp.set_button(0, button_bits::A | button_bits::START, true);
        inp.set_button(1, button_bits::X | button_bits::Y, true);
        inp.set_button(2, button_bits::L | button_bits::R, true);
        inp.set_button(3, button_bits::B | button_bits::SELECT, true);
        bridge.input_buffer_mut().copy_from_slice(&inp.to_bytes());

        for (expected_w, expected_h) in [(256, 224), (341, 240), (512, 242)] {
            bridge.run_frame(0.5, true).unwrap();
            assert_eq!(bridge.video_width(0), expected_w);
            assert_eq!(bridge.video_height(0), expected_h);
        }
        assert_eq!(bridge.memory_epoch(), initial_epoch); // zero video buffer reallocation
        assert_eq!(bridge.machine().last_multitap_buttons, inp.pad_buttons);

        // WMLT save/load + WMOV v2 record/replay store SystemId::Pce == 9 at offset 8..10.
        let state = bridge.save_state_wmlt(true).unwrap();
        assert_eq!(u16::from_le_bytes([state[8], state[9]]), 9);

        bridge.start_movie_recording(true).unwrap();
        bridge.run_frame(0.5, true).unwrap();
        let movie = bridge.stop_movie_recording().unwrap();
        assert_eq!(u16::from_le_bytes([movie[8], movie[9]]), 9);

        // Stride-1 HuCard rewind steps back 1 frame cleanly and refreshes framebuffer dimensions!
        assert_eq!(bridge.video_width(0), 256); // frame 4 was 256x224
        assert_eq!(bridge.rewind_frames(1).unwrap(), 3);
        assert_eq!(bridge.machine().frame, 3);
        assert!(
            bridge.last_frame_summary().video0_updated,
            "stride-1 rewind must present refreshed framebuffer"
        );
        assert_eq!(
            (bridge.video_width(0), bridge.video_height(0)),
            (512, 242),
            "video0 must reflect target rewound frame 3 (512x242), not stale forward frame 4 (256x224)"
        );

        // Adaptive 4-frame stride (for 2 MiB Arcade Card) records & micro-replays accurately.
        bridge.clear_rewind();
        bridge.set_rewind_config(true, 64, 4);
        for _ in 0..6 {
            bridge.run_frame(0.5, true).unwrap();
        }
        assert_eq!(bridge.rewind_stats().stride, 4);
        assert_eq!(bridge.rewind_frames(2).unwrap(), 7);
        assert_eq!(bridge.machine().frame, 7);

        // Restore WMLT + replay WMOV v2 with neutral live input.
        bridge.load_state_wmlt(&state, true).unwrap();
        assert_eq!(bridge.machine().frame, 3);
        assert_eq!(bridge.load_movie_bytes(&movie).unwrap(), 1);
        bridge.input_buffer_mut().fill(0);
        bridge.run_frame(0.5, true).unwrap();
        assert_eq!(bridge.machine().last_multitap_buttons, inp.pad_buttons);

        // PCE Raw RAM (16-bit logical, 21-bit physical, Arcade Card region) and Raw ROM cheats.
        bridge.add_cheat("Logical", "2010:63").unwrap();
        bridge.add_cheat("Phys21", "1F0020:16:03E7").unwrap();
        bridge.add_cheat("Arcade", "02:180000:8:7F").unwrap();
        bridge.add_cheat("RomPatch", "ROM:028123:EA=A9").unwrap();
        assert_eq!(bridge.machine().last_cheat_count, 4);
        bridge.run_frame(0.5, false).unwrap();
        assert_eq!(bridge.machine().wram[0x0010], 0x63);
        assert_eq!(
            u16::from_le_bytes([bridge.machine().wram[0x0020], bridge.machine().wram[0x0021]]),
            0x03E7
        );
        assert_eq!(bridge.machine().arcade_dram[0x18_0000], 0x7F);
    }

    #[test]
    fn x68k_hybrid_abi_bridge_dynamic_crtc_cow_hdd_rewind_and_cheats() {
        use wasmulator_core_api::button_bits;

        static X68K_DESC: SystemDescriptor = SystemDescriptor {
            id: SystemId::X68k,
            display_name: "Sharp X68000 / X68030",
            native_fps_num: 5545,
            native_fps_den: 100,
            displays: &[DisplayDescriptor {
                id: 0,
                label: "CRTC",
                max_width: 1024,
                max_height: 512,
                par_num: 1,
                par_den: 1,
                aspect_num: 4,
                aspect_den: 3,
                touch_capable: false,
            }],
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 4,
        };

        static X68K_REGIONS: &[MemoryRegionDesc] = &[
            MemoryRegionDesc {
                id: 0,
                name: "MAIN_RAM",
                base_addr: 0x0000_0000,
                size: 0x0020_0000,
                writable: true,
            },
            MemoryRegionDesc {
                id: 1,
                name: "HIGH_RAM_030",
                base_addr: 0x0200_0000,
                size: 0x0001_0000,
                writable: true,
            },
        ];

        struct SyntheticHddCallbacks;
        impl HostBlockCallbacks for SyntheticHddCallbacks {
            fn read_at(
                &mut self,
                _handle: u32,
                offset: u64,
                out: &mut [u8],
            ) -> Result<usize, wasmulator_core_api::StorageError> {
                for (i, dst) in out.iter_mut().enumerate() {
                    let pos = offset + i as u64;
                    *dst = ((pos.wrapping_mul(13) ^ (pos >> 9)) & 0xFF) as u8;
                }
                Ok(out.len())
            }
        }

        struct MockX68kBridgeMachine {
            frame: u64,
            active_width: u16,
            active_height: u16,
            main_ram: Vec<u8>,
            high_ram: Vec<u8>,
            hdd: Option<Box<dyn BlockStorage>>,
            last_input: InputFrame,
            last_cheat_count: usize,
        }

        impl DebugInspector for MockX68kBridgeMachine {
            fn cpu_count(&self) -> u8 {
                1
            }
            fn read_registers(&self, _cpu_id: u8) -> Vec<RegisterEntry> {
                vec![RegisterEntry::new("PC", 0x00FF_0000, 32)]
            }
            fn disassemble(&self, _: u8, addr: u32, count: usize) -> Vec<DisasmLine> {
                (0..count)
                    .map(|i| DisasmLine {
                        addr: addr + (i as u32) * 2,
                        bytes: [0x4E, 0x71, 0, 0, 0, 0, 0, 0],
                        byte_len: 2,
                        text: String::from("NOP"),
                    })
                    .collect()
            }
            fn memory_regions(&self) -> &'static [MemoryRegionDesc] {
                X68K_REGIONS
            }
            fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize {
                let slice = match region_id {
                    0 => self
                        .main_ram
                        .get(offset as usize..(offset as usize).saturating_add(out.len())),
                    1 => offset
                        .checked_sub(0x0200_0000)
                        .and_then(|o| self.high_ram.get(o as usize..o as usize + out.len())),
                    _ => None,
                };
                if let Some(src) = slice {
                    out.copy_from_slice(src);
                    out.len()
                } else {
                    0
                }
            }
            fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize {
                let dst = match region_id {
                    0 => self
                        .main_ram
                        .get_mut(offset as usize..(offset as usize).saturating_add(data.len())),
                    1 => offset
                        .checked_sub(0x0200_0000)
                        .and_then(|o| self.high_ram.get_mut(o as usize..o as usize + data.len())),
                    _ => None,
                };
                if let Some(slot) = dst {
                    slot.copy_from_slice(data);
                    data.len()
                } else {
                    0
                }
            }
            fn inspect_video_state(&self) -> VideoDebugSnapshot {
                VideoDebugSnapshot {
                    frame: self.frame,
                    ..VideoDebugSnapshot::default()
                }
            }
            fn set_breakpoint(&mut self, _: u8, _: u32, _: BreakpointKind) -> u32 {
                0
            }
            fn clear_breakpoint(&mut self, _: u32) {}
        }

        impl Machine for MockX68kBridgeMachine {
            fn descriptor(&self) -> &'static SystemDescriptor {
                &X68K_DESC
            }
            fn reset(&mut self, _: ResetKind) {
                self.frame = 0;
                self.active_width = 512;
                self.active_height = 512;
                self.main_ram.fill(0);
                self.high_ram.fill(0);
            }
            fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
                self.frame += 1;
                self.last_input = *ctx.input;
                let (w, h, field) = match self.frame % 4 {
                    1 => (256u16, 256u16, InterlaceField::Progressive),
                    2 => (512u16, 512u16, InterlaceField::Progressive),
                    3 => (768u16, 512u16, InterlaceField::Progressive),
                    _ => (1024u16, 512u16, InterlaceField::Even),
                };
                self.active_width = w;
                self.active_height = h;
                if ctx.present_video {
                    if let Some(mut surf) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
                        surf.put_pixel_rgba8888(0, 0, [0x68, 0x30, 0x00, 0xFF]);
                    }
                    ctx.video.present(0, w, h, PixelFormat::Rgba8888, field);
                }
                let samples = [0.0f32; 1732];
                ctx.audio.push_stereo_f32(&samples);
                let persistent_dirty = self.hdd.as_ref().is_some_and(|h| h.is_dirty());
                Ok(FrameStats {
                    cycles_executed: 180_340,
                    instructions_executed: 40_000,
                    frame_number: self.frame,
                    audio_frames_produced: 866,
                    gpu_command_bytes: 0,
                    video_updated: ctx.present_video,
                    persistent_dirty,
                    rumble: [[0; 2]; 4],
                })
            }
            fn step_cycles(
                &mut self,
                _: u32,
                _: &mut FrameContext<'_>,
            ) -> Result<StepStats, CoreError> {
                Ok(StepStats::default())
            }
            fn step_instruction(
                &mut self,
                _: &mut FrameContext<'_>,
                _: Option<&mut dyn DebugProbe>,
            ) -> Result<StepStats, CoreError> {
                Ok(StepStats::default())
            }
            fn mount_media(
                &mut self,
                slot_id: u8,
                storage: Box<dyn BlockStorage>,
            ) -> Result<(), CoreError> {
                if slot_id == 2 {
                    self.hdd = Some(storage);
                }
                Ok(())
            }
            fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
                if slot_id == 2 {
                    self.hdd = None;
                }
                Ok(())
            }
            fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
                let mut meta = [0u8; 12];
                meta[0..8].copy_from_slice(&self.frame.to_le_bytes());
                meta[8..10].copy_from_slice(&self.active_width.to_le_bytes());
                meta[10..12].copy_from_slice(&self.active_height.to_le_bytes());
                writer.write_section_bytes("X68K_META", 1, &meta)?;
                writer.write_section_bytes("MAIN_RAM", 1, &self.main_ram)?;
                Ok(())
            }
            fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
                reader.expect_system(SystemId::X68k, 1)?;
                let (_, meta) = reader.read_section_bytes("X68K_META")?;
                self.frame = u64::from_le_bytes(meta[0..8].try_into().unwrap());
                self.active_width = u16::from_le_bytes([meta[8], meta[9]]);
                self.active_height = u16::from_le_bytes([meta[10], meta[11]]);
                let (_, ram) = reader.read_section_bytes("MAIN_RAM")?;
                self.main_ram.copy_from_slice(ram);
                Ok(())
            }
            fn take_dirty_pages(&mut self, out: &mut [u64]) {
                out.fill(0);
            }
            fn sync_cheats(&mut self, cheats: &CheatTable) {
                self.last_cheat_count = cheats.entries().len();
            }
            fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
                if let Some(hdd) = self.hdd.as_mut() {
                    hdd.flush()?;
                }
                Ok(())
            }
            fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
                Some(self)
            }
        }

        let mut bridge = WasmMachineBridge::new(
            MockX68kBridgeMachine {
                frame: 0,
                active_width: 512,
                active_height: 512,
                main_ram: vec![0u8; 0x20_0000],
                high_ram: vec![0u8; 0x1_0000],
                hdd: None,
                last_input: InputFrame::neutral(),
                last_cheat_count: 0,
            },
            1,
        );
        assert_eq!(bridge.descriptor().id, SystemId::X68k);
        assert!(bridge.descriptor_json().contains("\"X68k\""));
        assert_eq!(bridge.video_buffer_len(0), 1024 * 512 * 4);
        assert_eq!(bridge.rewind_stats().stride, 4);

        // Mount a 128 MiB >64 MiB SASI/SCSI HDD via CowBlockStorage over HostBlockStorage + LRU!
        const HDD_128M: u64 = 128 * 1024 * 1024;
        bridge
            .mount_cow_host_media(2, 42, HDD_128M, None, None, SyntheticHddCallbacks)
            .unwrap();
        {
            let hdd = bridge.machine_mut().hdd.as_mut().unwrap();
            assert_eq!(hdd.len(), HDD_128M);
            assert!(hdd.is_writable());
            assert!(!hdd.is_dirty());
            hdd.write_at(96 * 1024 * 1024 + 512, b"X68K-COW-HDD")
                .unwrap();
            assert!(hdd.is_dirty());
            let mut verify = [0u8; 12];
            hdd.read_exact_at(96 * 1024 * 1024 + 512, &mut verify)
                .unwrap();
            assert_eq!(&verify, b"X68K-COW-HDD");
        }

        let epoch_after_mount = bridge.memory_epoch();

        // Exercise dynamic CRTC resolutions (256x256, 512x512, 768x512, 1024x512 interlaced) + JIS + mouse.
        let mut inp = InputFrame::neutral();
        inp.set_button(0, button_bits::A | button_bits::B, true);
        inp.keyboard_layout = 1;
        inp.keyboard_matrix[1] = 0x24;
        inp.pointer_x = -6;
        inp.pointer_y = 9;
        inp.pointer_buttons = 1;
        bridge.input_buffer_mut().copy_from_slice(&inp.to_bytes());

        for (w, h) in [(256, 256), (512, 512), (768, 512), (1024, 512)] {
            bridge.run_frame(0.5, true).unwrap();
            assert_eq!(bridge.video_width(0), w);
            assert_eq!(bridge.video_height(0), h);
        }
        assert_eq!(bridge.memory_epoch(), epoch_after_mount);
        assert!(bridge.last_frame_summary().persistent_dirty);
        assert_eq!(bridge.machine().last_input, inp);

        // WMLT & WMOV v2 store wire discriminant 13 at header offset 8..10.
        let state = bridge.save_state_wmlt(true).unwrap();
        assert_eq!(u16::from_le_bytes([state[8], state[9]]), 13);

        bridge.start_movie_recording(true).unwrap();
        bridge.run_frame(0.5, true).unwrap();
        let movie = bridge.stop_movie_recording().unwrap();
        assert_eq!(u16::from_le_bytes([movie[8], movie[9]]), 13);

        // Rewind back 2 frames (stride 4 micro-replay) & restore WMLT + WMOV.
        assert_eq!(bridge.rewind_frames(2).unwrap(), 3);
        assert_eq!(bridge.machine().frame, 3);
        bridge.load_state_wmlt(&state, true).unwrap();
        assert_eq!(bridge.machine().frame, 4);
        assert_eq!(bridge.load_movie_bytes(&movie).unwrap(), 1);
        bridge.input_buffer_mut().fill(0);
        bridge.run_frame(0.5, true).unwrap();
        assert_eq!(bridge.machine().last_input, inp);

        // 24-bit 68000 & 32-bit 68030 Raw RAM/ROM cheats work end-to-end.
        bridge.add_cheat("Ram24", "001234:16:1234").unwrap();
        bridge
            .add_cheat("Ram32", "01:02000100:32:DEADBEEF")
            .unwrap();
        bridge.add_cheat("RomPatch", "ROM:00FF0010:4E=66").unwrap();
        assert_eq!(bridge.machine().last_cheat_count, 3);
        bridge.run_frame(0.5, false).unwrap();
        assert_eq!(
            u16::from_le_bytes([
                bridge.machine().main_ram[0x1234],
                bridge.machine().main_ram[0x1235]
            ]),
            0x1234
        );
        assert_eq!(
            u32::from_le_bytes(
                bridge.machine().high_ram[0x0100..0x0104]
                    .try_into()
                    .unwrap()
            ),
            0xDEAD_BEEF
        );
    }

    #[test]
    fn mount_firmware_clears_stale_rewind_history() {
        static FW_DESC: SystemDescriptor = SystemDescriptor {
            id: SystemId::Mcd,
            display_name: "MOCK-FW-REWIND",
            native_fps_num: 60,
            native_fps_den: 1,
            displays: &[DisplayDescriptor {
                id: 0,
                label: "Main",
                max_width: 320,
                max_height: 240,
                par_num: 1,
                par_den: 1,
                aspect_num: 4,
                aspect_den: 3,
                touch_capable: false,
            }],
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };

        struct MockFirmwareMachine {
            frame: u64,
            bios_mounted: bool,
        }

        impl Machine for MockFirmwareMachine {
            fn descriptor(&self) -> &'static SystemDescriptor {
                &FW_DESC
            }
            fn reset(&mut self, _: ResetKind) {
                self.frame = 0;
            }
            fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
                self.frame += 1;
                if ctx.present_video {
                    ctx.video.present(
                        0,
                        320,
                        240,
                        PixelFormat::Rgba8888,
                        InterlaceField::Progressive,
                    );
                }
                Ok(FrameStats {
                    cycles_executed: 1000,
                    instructions_executed: 250,
                    frame_number: self.frame,
                    audio_frames_produced: 0,
                    gpu_command_bytes: 0,
                    video_updated: ctx.present_video,
                    persistent_dirty: false,
                    rumble: [[0; 2]; 4],
                })
            }
            fn step_cycles(
                &mut self,
                _: u32,
                _: &mut FrameContext<'_>,
            ) -> Result<StepStats, CoreError> {
                Ok(StepStats::default())
            }
            fn step_instruction(
                &mut self,
                _: &mut FrameContext<'_>,
                _: Option<&mut dyn DebugProbe>,
            ) -> Result<StepStats, CoreError> {
                Ok(StepStats::default())
            }
            fn mount_media(&mut self, _: u8, _: Box<dyn BlockStorage>) -> Result<(), CoreError> {
                Ok(())
            }
            fn eject_media(&mut self, _: u8) -> Result<(), CoreError> {
                Ok(())
            }
            fn mount_firmware(&mut self, slot_id: &str, bytes: Vec<u8>) -> Result<(), CoreError> {
                if slot_id != "mcd-bios-us" || bytes.is_empty() {
                    return Err(CoreError::InvalidMedia(String::from("bad firmware")));
                }
                self.bios_mounted = true;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
                let mut b = [0u8; 9];
                b[0..8].copy_from_slice(&self.frame.to_le_bytes());
                b[8] = u8::from(self.bios_mounted);
                writer.write_section_bytes("FW_META", 1, &b)?;
                Ok(())
            }
            fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
                reader.expect_system(SystemId::Mcd, 1)?;
                let (_, b) = reader.read_section_bytes("FW_META")?;
                self.frame = u64::from_le_bytes(b[0..8].try_into().unwrap());
                self.bios_mounted = b[8] != 0;
                Ok(())
            }
            fn take_dirty_pages(&mut self, out: &mut [u64]) {
                out.fill(0);
            }
            fn sync_cheats(&mut self, _: &CheatTable) {}
            fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
                Ok(())
            }
        }

        let mut bridge = WasmMachineBridge::new(
            MockFirmwareMachine {
                frame: 0,
                bios_mounted: false,
            },
            1,
        );
        for _ in 0..10 {
            bridge.run_frame(0.5, true).unwrap();
        }
        assert!(bridge.rewind_stats().total_frames_rewindable > 0);
        assert!(bridge.rewind_stats().keyframes_stored > 0);

        // Failing mount_firmware must leave existing rewind snapshots intact.
        assert!(bridge
            .mount_firmware("invalid-slot", vec![1, 2, 3])
            .is_err());
        assert!(bridge.rewind_stats().total_frames_rewindable > 0);

        // Successful BYO BIOS mount must clear all pre-BIOS rewind snapshots cleanly.
        bridge
            .mount_firmware("mcd-bios-us", [0x4E, 0x71].repeat(64))
            .unwrap();
        assert!(bridge.machine().bios_mounted);
        assert_eq!(bridge.rewind_stats().total_frames_rewindable, 0);
        assert_eq!(bridge.rewind_stats().keyframes_stored, 0);
        assert!(
            bridge.rewind_frames(1).is_err(),
            "stale pre-BIOS rewind snapshots must not survive mount_firmware"
        );
    }
}
