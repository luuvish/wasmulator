// SPDX-License-Identifier: MIT
//! Declarative macro generating a complete `#[wasm_bindgen]` Hybrid ABI export class for any
//! `wasmulator_core_api::Machine` implementation (e.g. `sys-nes` -> `wasmulator-nes.wasm`).

/// Generates a `#[wasm_bindgen]` struct wrapping [`crate::WasmMachineBridge`] with the full
/// wasmulator Hybrid ABI:
/// - **Control / Metadata Plane**: `descriptor_json`, `hot_buffer_layout_json`, `reset`,
///   `mount_media`, `mount_host_media` (when `wasm32` + `host-block-imports` feature is enabled),
///   `eject_media`, `mount_firmware`, `save_state`, `load_state`, cheat controls, rewind controls,
///   `.wmov` recording/playback, and `DebugInspector` queries.
/// - **Hot Per-Frame Data Plane**: fixed linear-memory pointer accessors (`input_buffer_ptr`,
///   `video_buffer_ptr`, `audio_buffer_ptr`, `gpu_cmd_buffer_ptr`, `block_io_buffer_ptr`),
///   `memory_epoch`, and zero-allocation scalar `run_frame`.
///
/// Note: crates invoking `export_wasm_machine!` should include `wasm-bindgen = { workspace = true }`
/// in their `[dependencies]` so `wasm-bindgen`'s `#[derive(BindgenedStruct)]` and `#[wasm_bindgen]`
/// macro expansions resolve cleanly against the pinned workspace `wasm-bindgen` version.
///
/// # Example
/// ```ignore
/// wasmulator_wasm_bridge::export_wasm_machine!(
///     pub struct WasmulatorNes => NesMachine,
///     new: NesMachine::new,
///     schema_version: 1
/// );
/// ```
/// Internal helper macro evaluated against `wasmulator-wasm-bridge`'s own `host-block-imports`
/// feature so downstream crates without that Cargo feature stay 100% unchanged and warning-free.
#[cfg(all(target_arch = "wasm32", feature = "host-block-imports"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __wasmulator_export_host_media {
    ($wrapper:ident) => {
        #[::wasm_bindgen::prelude::wasm_bindgen]
        impl $wrapper {
            /// Mounts a large (>64 MiB) synchronous host-backed media image (Web Worker
            /// `FileReaderSync` or OPFS `FileSystemSyncAccessHandle`) via `globalThis`
            /// `__wasmulator_host_block_*` bindings wrapped in a 64 KiB × 256 (16 MiB) LRU cache.
            pub fn mount_host_media(
                &mut self,
                slot_id: u8,
                handle: u32,
                byte_len: f64,
                writable: bool,
            ) -> Result<(), String> {
                if !(0.0..=9_007_199_254_740_991.0).contains(&byte_len) || byte_len.fract() != 0.0 {
                    return Err(String::from(
                        "invalid host media byte_len (expected non-negative safe integer)",
                    ));
                }
                self.inner
                    .mount_host_media(
                        slot_id,
                        handle,
                        byte_len as u64,
                        writable,
                        $crate::WasmExternBlockCallbacks,
                    )
                    .map_err(|e| e.to_string())
            }
        }
    };
}

/// No-op expansion when not targeting `wasm32` with `host-block-imports`.
#[cfg(not(all(target_arch = "wasm32", feature = "host-block-imports")))]
#[doc(hidden)]
#[macro_export]
macro_rules! __wasmulator_export_host_media {
    ($wrapper:ident) => {};
}

#[macro_export]
macro_rules! export_wasm_machine {
    (
        $vis:vis struct $wrapper:ident => $machine:ty,
        new: $constructor:expr,
        schema_version: $schema_ver:expr $(,)?
    ) => {
        #[::wasm_bindgen::prelude::wasm_bindgen]
        $vis struct $wrapper {
            inner: $crate::WasmMachineBridge<$machine>,
        }

        impl $wrapper {
            /// Borrows the underlying generic [`WasmMachineBridge`]($crate::WasmMachineBridge).
            #[inline]
            $vis fn bridge(&self) -> &$crate::WasmMachineBridge<$machine> {
                &self.inner
            }

            /// Mutably borrows the underlying generic [`WasmMachineBridge`]($crate::WasmMachineBridge).
            #[inline]
            $vis fn bridge_mut(&mut self) -> &mut $crate::WasmMachineBridge<$machine> {
                &mut self.inner
            }
        }

        #[::wasm_bindgen::prelude::wasm_bindgen]
        impl $wrapper {
            #[wasm_bindgen(constructor)]
            pub fn new() -> Self {
                Self {
                    inner: $crate::WasmMachineBridge::new(($constructor)(), $schema_ver),
                }
            }

            // --- Metadata & Hot Buffer Layout ---

            pub fn descriptor_json(&self) -> String {
                self.inner.descriptor_json()
            }

            pub fn hot_buffer_layout_json(&mut self) -> String {
                self.inner.hot_buffer_layout_json()
            }

            pub fn memory_epoch(&mut self) -> u32 {
                self.inner.memory_epoch()
            }

            // --- Raw Linear Memory Pointer Accessors ---

            pub fn input_buffer_ptr(&self) -> u32 {
                self.inner.input_buffer_ptr()
            }

            pub fn input_buffer_len(&self) -> u32 {
                self.inner.input_buffer_len()
            }

            pub fn video_buffer_ptr(&self, display_id: u8) -> u32 {
                self.inner.video_buffer_ptr(display_id)
            }

            pub fn video_buffer_len(&self, display_id: u8) -> u32 {
                self.inner.video_buffer_len(display_id)
            }

            pub fn video_width(&self, display_id: u8) -> u16 {
                self.inner.video_width(display_id)
            }

            pub fn video_height(&self, display_id: u8) -> u16 {
                self.inner.video_height(display_id)
            }

            pub fn video_format(&self, display_id: u8) -> u8 {
                self.inner.video_format(display_id)
            }

            pub fn video_field(&self, display_id: u8) -> u8 {
                self.inner.video_field(display_id)
            }

            pub fn audio_buffer_ptr(&self) -> u32 {
                self.inner.audio_buffer_ptr()
            }

            pub fn audio_buffer_capacity_samples(&self) -> u32 {
                self.inner.audio_buffer_capacity_samples()
            }

            pub fn audio_samples_written(&self) -> u32 {
                self.inner.audio_samples_written()
            }

            pub fn gpu_cmd_buffer_ptr(&self) -> u32 {
                self.inner.gpu_cmd_buffer_ptr()
            }

            pub fn gpu_cmd_buffer_len(&self) -> u32 {
                self.inner.gpu_cmd_buffer_len()
            }

            pub fn block_io_buffer_ptr(&self) -> u32 {
                self.inner.block_io_buffer_ptr()
            }

            pub fn block_io_buffer_len(&self) -> u32 {
                self.inner.block_io_buffer_len()
            }

            pub fn set_audio_sample_rate_hz(&mut self, sample_rate_hz: u32) {
                self.inner.set_audio_sample_rate_hz(sample_rate_hz);
            }

            pub fn frame_number(&self) -> u64 {
                self.inner.last_frame_summary().frame_number
            }

            pub fn persistent_dirty(&self) -> bool {
                self.inner.last_frame_summary().persistent_dirty
            }

            pub fn last_frame_rumble(&self, port: u8) -> u16 {
                self.inner.last_frame_rumble(port)
            }

            // --- Hot Per-Frame Execution ---

            pub fn run_frame(
                &mut self,
                drc_fill_ratio: f32,
                present_video: bool,
            ) -> Result<u32, String> {
                self.inner
                    .run_frame(drc_fill_ratio, present_video)
                    .map_err(|e| e.to_string())
            }

            // --- Lifecycle & Media ---

            pub fn reset(&mut self, hard: bool) {
                self.inner.reset(hard);
            }

            pub fn mount_media(
                &mut self,
                slot_id: u8,
                bytes: &[u8],
                writable: bool,
            ) -> Result<(), String> {
                self.inner
                    .mount_media_bytes(slot_id, bytes.to_vec(), writable)
                    .map_err(|e| e.to_string())
            }

            pub fn eject_media(&mut self, slot_id: u8) -> Result<(), String> {
                self.inner.eject_media(slot_id).map_err(|e| e.to_string())
            }

            pub fn mount_firmware(&mut self, slot_id: &str, bytes: &[u8]) -> Result<(), String> {
                self.inner
                    .mount_firmware(slot_id, bytes.to_vec())
                    .map_err(|e| e.to_string())
            }

            pub fn flush_persistent_storage(&mut self) -> Result<(), String> {
                self.inner.flush_persistent_storage().map_err(|e| e.to_string())
            }

            // --- SaveState (`WMLT`) ---

            pub fn save_state(&self, compress: bool) -> Result<Vec<u8>, String> {
                self.inner.save_state_wmlt(compress).map_err(|e| e.to_string())
            }

            pub fn load_state(
                &mut self,
                bytes: &[u8],
                verify_fingerprint: bool,
            ) -> Result<(), String> {
                self.inner
                    .load_state_wmlt(bytes, verify_fingerprint)
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            }

            // --- Cheats ---

            pub fn add_cheat(&mut self, name: &str, code: &str) -> Result<u32, String> {
                self.inner.add_cheat(name, code)
            }

            pub fn remove_cheat(&mut self, id: u32) -> bool {
                self.inner.remove_cheat(id)
            }

            pub fn set_cheat_enabled(&mut self, id: u32, enabled: bool) -> bool {
                self.inner.set_cheat_enabled(id, enabled)
            }

            pub fn clear_cheats(&mut self) {
                self.inner.clear_cheats();
            }

            pub fn cheats_json(&self) -> String {
                self.inner.cheats_json()
            }

            // --- Rewind ---

            pub fn set_rewind_config(&mut self, enabled: bool, max_mb: u32, stride: u8) {
                self.inner.set_rewind_config(enabled, max_mb, stride);
            }

            pub fn rewind_frames(&mut self, count: u32) -> Result<u64, String> {
                self.inner.rewind_frames(count as usize)
            }

            pub fn rewind_memory_bytes(&self) -> u32 {
                self.inner.rewind_memory_bytes() as u32
            }

            // --- Deterministic Movies (`WMOV`) ---

            pub fn start_movie_recording(&mut self, embed_initial_state: bool) -> Result<(), String> {
                self.inner
                    .start_movie_recording(embed_initial_state)
                    .map_err(|e| e.to_string())
            }

            pub fn stop_movie_recording(&mut self) -> Result<Vec<u8>, String> {
                self.inner.stop_movie_recording()
            }

            pub fn load_movie(&mut self, bytes: &[u8]) -> Result<u64, String> {
                self.inner.load_movie_bytes(bytes)
            }

            pub fn stop_movie_playback(&mut self) {
                self.inner.stop_movie_playback();
            }

            // --- Debug Inspector ---

            pub fn debug_registers_json(&mut self, cpu_id: u8) -> String {
                self.inner.debug_registers_json(cpu_id)
            }

            pub fn debug_disassemble_json(&mut self, cpu_id: u8, addr: u32, count: u32) -> String {
                self.inner.debug_disassemble_json(cpu_id, addr, count as usize)
            }

            pub fn debug_memory_regions_json(&mut self) -> String {
                self.inner.debug_memory_regions_json()
            }

            pub fn debug_read_memory(&mut self, region_id: u8, offset: u32, len: u32) -> Vec<u8> {
                self.inner.debug_read_memory(region_id, offset, len as usize)
            }

            pub fn debug_write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> u32 {
                self.inner.debug_write_memory(region_id, offset, data) as u32
            }

            pub fn debug_video_snapshot_json(&mut self) -> String {
                self.inner.debug_video_snapshot_json()
            }
        }

        impl Default for $wrapper {
            fn default() -> Self {
                Self::new()
            }
        }

        $crate::__wasmulator_export_host_media!($wrapper);
    };
}

#[cfg(test)]
mod tests {
    use wasmulator_core_api::{
        button_bits, BlockStorage, CheatTable, CoreError, DebugProbe, DisplayDescriptor,
        FrameContext, FrameStats, InputFrame, InterlaceField, Machine, PixelFormat, ResetKind,
        SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
    };

    static MOCK_DESC: SystemDescriptor = SystemDescriptor {
        id: SystemId::Nes,
        display_name: "MOCK-NES",
        native_fps_num: 39_375_000,
        native_fps_den: 655_171,
        displays: &[DisplayDescriptor {
            id: 0,
            label: "Main",
            max_width: 256,
            max_height: 240,
            par_num: 8,
            par_den: 7,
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

    pub struct MockNesMachine {
        frame: u64,
        score: u32,
        rom: Vec<u8>,
    }

    impl MockNesMachine {
        fn new() -> Self {
            Self {
                frame: 0,
                score: 0,
                rom: Vec::new(),
            }
        }
    }

    impl Machine for MockNesMachine {
        fn descriptor(&self) -> &'static SystemDescriptor {
            &MOCK_DESC
        }

        fn reset(&mut self, _kind: ResetKind) {
            self.frame = 0;
            self.score = 0;
        }

        fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
            self.frame += 1;
            if ctx.input.button_pressed(0, button_bits::A) {
                self.score = self.score.wrapping_add(10);
            } else {
                self.score = self.score.wrapping_add(1);
            }

            if ctx.present_video {
                if let Some(mut surf) = ctx.video.surface_mut(0, 256, 240, PixelFormat::Rgba8888) {
                    let c = (self.score & 0xFF) as u8;
                    surf.put_pixel_rgba8888(0, 0, [c, 0x80, 0x40, 0xFF]);
                }
                ctx.video.present(
                    0,
                    256,
                    240,
                    PixelFormat::Rgba8888,
                    InterlaceField::Progressive,
                );
            }

            // Emit 800 stereo frames (~16.67 ms at 48 kHz).
            let samples = [0.25f32; 1600];
            ctx.audio.push_stereo_f32(&samples);

            let rumble = if ctx.input.button_pressed(0, button_bits::A) {
                [[128, 255], [0, 0], [64, 32], [0, 0]]
            } else {
                [[0; 2]; 4]
            };

            Ok(FrameStats {
                cycles_executed: 29_780,
                instructions_executed: 10_000,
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

        fn mount_media(
            &mut self,
            _slot_id: u8,
            mut storage: Box<dyn BlockStorage>,
        ) -> Result<(), CoreError> {
            self.rom = storage.read_all()?;
            Ok(())
        }

        fn eject_media(&mut self, _slot_id: u8) -> Result<(), CoreError> {
            self.rom.clear();
            Ok(())
        }

        fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
            let mut raw = [0u8; 12];
            raw[0..8].copy_from_slice(&self.frame.to_le_bytes());
            raw[8..12].copy_from_slice(&self.score.to_le_bytes());
            writer.write_section_bytes("MOCK", 1, &raw)?;
            Ok(())
        }

        fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
            let (_, raw) = reader.read_section_bytes("MOCK")?;
            self.frame = u64::from_le_bytes(raw[0..8].try_into().unwrap());
            self.score = u32::from_le_bytes(raw[8..12].try_into().unwrap());
            Ok(())
        }

        fn take_dirty_pages(&mut self, out: &mut [u64]) {
            out.fill(0);
        }

        fn sync_cheats(&mut self, _cheats: &CheatTable) {}

        fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
            Ok(())
        }
    }

    export_wasm_machine!(
        pub struct WasmMockNes => MockNesMachine,
        new: MockNesMachine::new,
        schema_version: 1
    );

    #[test]
    fn hybrid_abi_bridge_end_to_end() {
        let mut core = WasmMockNes::new();
        assert!(core.descriptor_json().contains("\"MOCK-NES\""));
        assert_eq!(core.input_buffer_len(), 128);
        assert_eq!(core.video_buffer_len(0), 256 * 240 * 4);
        assert_eq!(core.audio_buffer_capacity_samples(), 8192);
        assert!(core.memory_epoch() >= 1);

        core.mount_media(0, &[0x4E, 0x45, 0x53, 0x1A], false)
            .unwrap();

        // Write 128-byte InputFrame directly into the hot linear-memory buffer (simulating JS DataView).
        let mut inp = InputFrame::neutral();
        inp.set_button(0, button_bits::A, true);
        core.bridge_mut()
            .input_buffer_mut()
            .copy_from_slice(&inp.to_bytes());

        let audio_frames = core.run_frame(0.5, true).unwrap();
        assert_eq!(audio_frames, 800);
        assert_eq!(core.audio_samples_written(), 1600);
        assert_eq!(core.video_width(0), 256);
        assert_eq!(core.video_height(0), 240);
        assert_eq!(core.frame_number(), 1);
        assert_eq!(core.bridge().machine().score, 10);
        assert_eq!(core.last_frame_rumble(0), 128 | (255 << 8));
        assert_eq!(core.last_frame_rumble(1), 0);
        assert_eq!(core.last_frame_rumble(2), 64 | (32 << 8));
        assert_eq!(core.last_frame_rumble(3), 0);
        assert_eq!(core.last_frame_rumble(4), 0);

        // SaveState round-trip via WMLT.
        let state = core.save_state(true).unwrap();
        core.run_frame(0.5, true).unwrap();
        assert_eq!(core.bridge().machine().score, 20);
        core.load_state(&state, true).unwrap();
        assert_eq!(core.bridge().machine().score, 10);

        // Movie record + replay round-trip via WMOV.
        core.start_movie_recording(true).unwrap();
        core.run_frame(0.5, true).unwrap();
        core.run_frame(0.5, true).unwrap();
        assert_eq!(core.bridge().machine().score, 30);
        let movie = core.stop_movie_recording().unwrap();

        // Replay the movie with neutral live input -> must reproduce score == 30!
        core.bridge_mut().input_buffer_mut().fill(0);
        let total = core.load_movie(&movie).unwrap();
        assert_eq!(total, 2);
        core.run_frame(0.5, true).unwrap();
        core.run_frame(0.5, true).unwrap();
        assert_eq!(core.bridge().machine().score, 30);

        // Rewind back 1 frame -> score returns to 20.
        let landed = core.rewind_frames(1).unwrap();
        assert_eq!(landed, 2);
        assert_eq!(core.bridge().machine().score, 20);

        // Cheat control plane + hot buffer layout JSON.
        let layout_json = core.hot_buffer_layout_json();
        assert!(layout_json.contains("\"memory_epoch\""));
        let cid = core.add_cheat("GG", "GOSSIP").unwrap();
        assert!(core.cheats_json().contains("GOSSIP"));
        assert!(core.set_cheat_enabled(cid, false));
        assert!(core.remove_cheat(cid));
    }
}
