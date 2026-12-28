// SPDX-License-Identifier: MIT
//! Hybrid two-tier `Machine` execution trait and `FrameContext`.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::audio::AudioSink;
use crate::cheat::CheatTable;
use crate::debug::{DebugInspector, DebugProbe};
use crate::input::InputFrame;
use crate::savestate::{SaveStateReader, SaveStateWriter};
use crate::storage::BlockStorage;
use crate::system::{CoreError, FrameStats, ResetKind, StepStats, SystemDescriptor};
use crate::video::{GpuCommandBuffer, VideoSink};

/// Per-frame host I/O context passed into [`Machine::run_frame`] and stepping methods.
pub struct FrameContext<'a> {
    pub input: &'a InputFrame,
    pub video: &'a mut dyn VideoSink,
    pub audio: &'a mut dyn AudioSink,
    pub gpu_commands: Option<&'a mut GpuCommandBuffer>,
    /// When `false`, the core may skip expensive pixel writes (e.g. frameskip or Rewind
    /// micro-replay) while keeping guest state timing 100% deterministic.
    pub present_video: bool,
    /// Host audio ring buffer fill ratio in `[0.0, 1.0]` for Dynamic Rate Control.
    pub drc_fill_ratio: f32,
}

impl<'a> FrameContext<'a> {
    pub fn new(
        input: &'a InputFrame,
        video: &'a mut dyn VideoSink,
        audio: &'a mut dyn AudioSink,
    ) -> Self {
        let drc_fill_ratio = audio.buffer_fill_ratio();
        Self {
            input,
            video,
            audio,
            gpu_commands: None,
            present_video: true,
            drc_fill_ratio,
        }
    }

    #[inline]
    pub fn with_gpu_commands(mut self, gpu_commands: &'a mut GpuCommandBuffer) -> Self {
        self.gpu_commands = Some(gpu_commands);
        self
    }

    #[inline]
    pub fn with_present_video(mut self, present_video: bool) -> Self {
        self.present_video = present_video;
        self
    }
}

/// Primary narrow contract implemented by every emulated system engine (`sys-*`).
pub trait Machine {
    /// Returns static system capabilities, display specs, input descriptors, and slot layouts.
    fn descriptor(&self) -> &'static SystemDescriptor;

    /// Hard or soft reset. Must be 100% deterministic given identical media, firmware, and config.
    fn reset(&mut self, kind: ResetKind);

    /// Tier 1 (Performance Path): Execute exactly one native video frame.
    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError>;

    /// Tier 2 (Verification / Debug Path): Advance by at most `max_cycles` master cycles.
    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError>;

    /// Tier 2 (Verification / Debug Path): Execute one primary CPU instruction and optionally emit
    /// a [`crate::CpuTraceRecord`] to `probe`.
    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError>;

    /// Mounts or hot-swaps a media storage medium into `slot_id`.
    fn mount_media(&mut self, slot_id: u8, storage: Box<dyn BlockStorage>)
        -> Result<(), CoreError>;

    /// Ejects media currently mounted in `slot_id`.
    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError>;

    /// Mounts a local user-supplied or open-source firmware image into a named firmware slot.
    fn mount_firmware(&mut self, _slot_id: &str, _data: Vec<u8>) -> Result<(), CoreError> {
        Err(CoreError::InvalidState(String::from(
            "firmware slots are not supported by this system",
        )))
    }

    /// Serializes pure deterministic guest state into TLV sections.
    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError>;

    /// Restores pure deterministic guest state from TLV sections.
    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError>;

    /// Copies and clears Fastmem 4 KiB dirty-page write-watch bits since the last call.
    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]);

    /// Applies frame-level RAM cheats and refreshes Copy-on-Write ROM patch pages.
    fn sync_cheats(&mut self, cheats: &CheatTable);

    /// Flushes dirty battery-backed RAM / Flash / EEPROM / floppy writes to host storage.
    fn flush_persistent_storage(&mut self) -> Result<(), CoreError>;

    /// Optional debugger & TUI inspection interface (zero runtime cost when unused).
    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        None
    }

    /// SHA-256 fingerprint of the currently mounted primary media (used in `WMLT` / `WMOV`).
    fn media_fingerprint(&self) -> [u8; 32] {
        [0u8; 32]
    }
}
