// SPDX-License-Identifier: MIT
//! Adaptive Dirty-Page XOR-delta + `lz4_flex` Rewind ring buffer with micro-replay support.
//!
//! Uses reverse XOR deltas (`prev ^ curr`) anchored at the latest snapshot `tip` so:
//! - Stepping 1 keyframe backward is O(1) (`lz4::decompress` + XOR into `tip`).
//! - FIFO eviction of the oldest keyframe from the front of the ring buffer NEVER invalidates
//!   any newer delta entries.
//! - For `stride > 1` (e.g. NDS/PSP), intermediate [`InputFrame`]s are stored per keyframe window
//!   and headlessly micro-replayed to provide smooth single-frame rewinding.

use std::collections::VecDeque;
use std::fmt;

use wasmulator_core_api::{
    CoreError, FrameContext, InputFrame, Machine, NullAudioSink, SaveStateReader, SaveStateWriter,
    SystemId, VideoSink,
};

use crate::fastmem::{DirtyPageBitset, PAGE_SIZE};

/// Default Rewind ring buffer memory cap (64 MiB).
pub const DEFAULT_REWIND_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Minimum allowed keyframe snapshot stride (`1` = every frame).
pub const MIN_REWIND_STRIDE: u8 = 1;
/// Maximum allowed keyframe snapshot stride (`10` frames).
pub const MAX_REWIND_STRIDE: u8 = 10;

/// Configuration for [`RewindBuffer`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RewindConfig {
    pub enabled: bool,
    /// Snapshot every `stride` frames (`1..=10`). `1` for 8/16-bit, `4..=10` for NDS/PSP.
    pub stride: u8,
    /// Hard memory cap in bytes (default 64 MiB).
    pub max_bytes: usize,
    /// Schema version passed to `SaveStateWriter`/`SaveStateReader`.
    pub schema_version: u16,
}

impl Default for RewindConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            stride: 1,
            max_bytes: DEFAULT_REWIND_MAX_BYTES,
            schema_version: 1,
        }
    }
}

/// Live telemetry reported to the Web HUD and CLI.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RewindStats {
    pub keyframes_stored: usize,
    pub total_frames_rewindable: usize,
    pub memory_usage_bytes: usize,
    pub max_bytes: usize,
    pub stride: u8,
    pub evictions: u64,
}

/// Errors produced during Rewind snapshot capture or restoration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RewindError {
    Empty,
    Decompression(String),
    Core(CoreError),
}

impl fmt::Display for RewindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("rewind buffer has no earlier frame"),
            Self::Decompression(msg) => write!(f, "rewind decompression error: {msg}"),
            Self::Core(err) => write!(f, "rewind machine error: {err}"),
        }
    }
}

impl std::error::Error for RewindError {}

impl From<CoreError> for RewindError {
    fn from(err: CoreError) -> Self {
        Self::Core(err)
    }
}

/// How a keyframe stores the transition from `self` back to the immediately preceding keyframe.
#[derive(Clone, Debug)]
enum ReverseDelta {
    /// Oldest keyframe boundary (no previous state).
    Base,
    /// `lz4_flex::block::compress(prev_state XOR curr_state)` when lengths match.
    XorLz4(Vec<u8>),
    /// Sparse dirty-page reverse XOR: header/non-RAM XOR (`lz4`) + dirty 4 KiB page XORs (`lz4`).
    SparseDirtyXorLz4 {
        dirty_base_offset: usize,
        dirty_region_len: usize,
        /// Compressed XOR of bytes outside the dirty-tracked region (prefix + suffix).
        non_ram_xor_lz4: Vec<u8>,
        non_ram_len: usize,
        /// Sorted dirty page indices inside the RAM region.
        page_indices: Vec<u32>,
        /// Concatenated `page_indices.len() * PAGE_SIZE` XOR bytes compressed with `lz4`.
        pages_xor_lz4: Vec<u8>,
        pages_raw_len: usize,
    },
    /// Fallback when snapshot byte length changed between consecutive keyframes.
    PrevFullLz4 {
        prev_uncompressed_len: usize,
        compressed: Vec<u8>,
    },
}

impl ReverseDelta {
    fn heap_bytes(&self) -> usize {
        match self {
            Self::Base => 0,
            Self::XorLz4(v) => v.capacity(),
            Self::SparseDirtyXorLz4 {
                non_ram_xor_lz4,
                page_indices,
                pages_xor_lz4,
                ..
            } => {
                non_ram_xor_lz4.capacity()
                    + page_indices.capacity() * core::mem::size_of::<u32>()
                    + pages_xor_lz4.capacity()
            }
            Self::PrevFullLz4 { compressed, .. } => compressed.capacity(),
        }
    }
}

#[derive(Clone, Debug)]
struct KeyframeSlot {
    frame_number: u64,
    /// Inputs recorded *after* the previous keyframe leading up to this keyframe (up to `stride`).
    inputs_from_prev: Vec<InputFrame>,
    delta_to_prev: ReverseDelta,
}

impl KeyframeSlot {
    fn approx_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            + self.inputs_from_prev.capacity() * core::mem::size_of::<InputFrame>()
            + self.delta_to_prev.heap_bytes()
    }
}

/// Adaptive Dirty-Page XOR-delta + `lz4_flex` Rewind ring buffer.
pub struct RewindBuffer {
    config: RewindConfig,
    keyframes: VecDeque<KeyframeSlot>,
    /// Uncompressed guest state corresponding to `keyframes.back()`.
    tip_state: Vec<u8>,
    /// Inputs executed *after* `keyframes.back()` (when `stride > 1`, length `0..stride`).
    tail_inputs: Vec<InputFrame>,
    /// Reusable scratch buffer for XOR computation (avoids per-frame heap allocation).
    xor_scratch: Vec<u8>,
    /// Reusable SaveStateWriter buffer.
    writer_scratch: Option<SaveStateWriter>,
    /// Reusable dirty-page bitset scratch.
    dirty_scratch: Vec<u64>,
    stored_bytes: usize,
    evictions: u64,
    frames_since_keyframe: u8,
}

impl RewindBuffer {
    pub fn new(mut config: RewindConfig) -> Self {
        config.stride = config.stride.clamp(MIN_REWIND_STRIDE, MAX_REWIND_STRIDE);
        Self {
            config,
            keyframes: VecDeque::new(),
            tip_state: Vec::new(),
            tail_inputs: Vec::with_capacity(config.stride as usize),
            xor_scratch: Vec::new(),
            writer_scratch: None,
            dirty_scratch: vec![0u64; 256], // covers up to 64 MiB of 4 KiB pages
            stored_bytes: 0,
            evictions: 0,
            frames_since_keyframe: 0,
        }
    }

    pub fn config(&self) -> RewindConfig {
        self.config
    }

    pub fn set_config(&mut self, mut config: RewindConfig) {
        config.stride = config.stride.clamp(MIN_REWIND_STRIDE, MAX_REWIND_STRIDE);
        self.config = config;
        if !self.config.enabled {
            self.clear();
        } else {
            self.enforce_budget();
        }
    }

    /// Clears all stored rewind history while retaining reusable scratch buffers.
    pub fn clear(&mut self) {
        self.keyframes.clear();
        self.tip_state.clear();
        self.tail_inputs.clear();
        self.stored_bytes = 0;
        self.frames_since_keyframe = 0;
    }

    pub fn stats(&self) -> RewindStats {
        let keyframe_frames: usize = self
            .keyframes
            .iter()
            .skip(1)
            .map(|k| k.inputs_from_prev.len().max(1))
            .sum();
        RewindStats {
            keyframes_stored: self.keyframes.len(),
            total_frames_rewindable: keyframe_frames + self.tail_inputs.len(),
            memory_usage_bytes: self.memory_usage_bytes(),
            max_bytes: self.config.max_bytes,
            stride: self.config.stride,
            evictions: self.evictions,
        }
    }

    #[inline]
    pub fn memory_usage_bytes(&self) -> usize {
        self.stored_bytes
            + self.tip_state.len()
            + self.tail_inputs.len() * core::mem::size_of::<InputFrame>()
    }

    /// Records the result of executing `input` to reach `frame_number` on `machine`.
    ///
    /// Automatically captures a compressed XOR-delta keyframe every `config.stride` frames and
    /// buffers intermediate `InputFrame`s for headless micro-replay between keyframes.
    pub fn record_machine_frame(
        &mut self,
        machine: &mut dyn Machine,
        frame_number: u64,
        input: InputFrame,
    ) -> Result<(), RewindError> {
        if !self.config.enabled {
            return Ok(());
        }

        let need_keyframe =
            self.keyframes.is_empty() || self.frames_since_keyframe + 1 >= self.config.stride;

        if !self.keyframes.is_empty() {
            self.tail_inputs.push(input);
        }

        if need_keyframe {
            let sys_id = machine.descriptor().id;
            let schema = self.config.schema_version;
            let mut writer = self
                .writer_scratch
                .take()
                .unwrap_or_else(|| SaveStateWriter::new(sys_id, schema));
            writer.clear(sys_id, schema);
            machine.save_state(&mut writer)?;
            // Drain machine dirty bits so hardware dirty state stays synchronized with keyframes.
            machine.take_dirty_pages(&mut self.dirty_scratch);

            let inputs = core::mem::take(&mut self.tail_inputs);
            self.push_keyframe_bytes(frame_number, writer.payload(), inputs, None);
            self.writer_scratch = Some(writer);
            self.frames_since_keyframe = 0;
        } else {
            self.frames_since_keyframe += 1;
        }

        Ok(())
    }

    /// Low-level keyframe insertion supporting explicit Dirty-Page fast-path XOR.
    ///
    /// When `dirty_region` is `Some((base_offset, region_len, dirty_words))`, bytes inside
    /// `[base_offset .. base_offset + region_len]` are XOR-scanned **only** on 4 KiB pages marked
    /// dirty in `dirty_words`, avoiding touching megabytes of unmodified RAM on NDS/PSP.
    pub fn push_keyframe_bytes(
        &mut self,
        frame_number: u64,
        state_bytes: &[u8],
        inputs_from_prev: Vec<InputFrame>,
        dirty_region: Option<(usize, usize, &[u64])>,
    ) {
        if !self.config.enabled {
            return;
        }

        let delta = if self.keyframes.is_empty() {
            self.tip_state.clear();
            self.tip_state.extend_from_slice(state_bytes);
            ReverseDelta::Base
        } else if self.tip_state.len() != state_bytes.len() {
            let compressed = lz4_flex::block::compress(&self.tip_state);
            let prev_len = self.tip_state.len();
            self.tip_state.clear();
            self.tip_state.extend_from_slice(state_bytes);
            ReverseDelta::PrevFullLz4 {
                prev_uncompressed_len: prev_len,
                compressed,
            }
        } else if let Some((base_offset, region_len, dirty_words)) = dirty_region {
            let end_offset = base_offset
                .saturating_add(region_len)
                .min(state_bytes.len());
            let actual_region_len = end_offset.saturating_sub(base_offset);
            let non_ram_len = base_offset + (state_bytes.len() - end_offset);

            self.xor_scratch.clear();
            self.xor_scratch.reserve(non_ram_len);
            for (&prev, &curr) in self.tip_state[..base_offset]
                .iter()
                .zip(&state_bytes[..base_offset])
            {
                self.xor_scratch.push(prev ^ curr);
            }
            for (&prev, &curr) in self.tip_state[end_offset..]
                .iter()
                .zip(&state_bytes[end_offset..])
            {
                self.xor_scratch.push(prev ^ curr);
            }
            let non_ram_xor_lz4 = lz4_flex::block::compress(&self.xor_scratch);

            let max_pages = actual_region_len.div_ceil(PAGE_SIZE);
            let mut page_indices = Vec::new();
            self.xor_scratch.clear();
            DirtyPageBitset::for_each_dirty_bit(dirty_words, |page_idx| {
                if page_idx >= max_pages {
                    return;
                }
                let start = base_offset + page_idx * PAGE_SIZE;
                let end = (start + PAGE_SIZE).min(end_offset);
                page_indices.push(page_idx as u32);
                for (&prev, &curr) in self.tip_state[start..end]
                    .iter()
                    .zip(&state_bytes[start..end])
                {
                    self.xor_scratch.push(prev ^ curr);
                }
            });
            let pages_raw_len = self.xor_scratch.len();
            let pages_xor_lz4 = lz4_flex::block::compress(&self.xor_scratch);

            // Update tip in place: copy non-RAM slices and only dirty pages.
            self.tip_state[..base_offset].copy_from_slice(&state_bytes[..base_offset]);
            self.tip_state[end_offset..].copy_from_slice(&state_bytes[end_offset..]);
            for &p in &page_indices {
                let start = base_offset + (p as usize) * PAGE_SIZE;
                let end = (start + PAGE_SIZE).min(end_offset);
                self.tip_state[start..end].copy_from_slice(&state_bytes[start..end]);
            }

            ReverseDelta::SparseDirtyXorLz4 {
                dirty_base_offset: base_offset,
                dirty_region_len: actual_region_len,
                non_ram_xor_lz4,
                non_ram_len,
                page_indices,
                pages_xor_lz4,
                pages_raw_len,
            }
        } else {
            self.xor_scratch.resize(state_bytes.len(), 0);
            for ((dst, &prev), &curr) in self
                .xor_scratch
                .iter_mut()
                .zip(self.tip_state.iter())
                .zip(state_bytes.iter())
            {
                *dst = prev ^ curr;
            }
            let compressed = lz4_flex::block::compress(&self.xor_scratch);
            self.tip_state.copy_from_slice(state_bytes);
            ReverseDelta::XorLz4(compressed)
        };

        let slot = KeyframeSlot {
            frame_number,
            inputs_from_prev,
            delta_to_prev: delta,
        };
        self.stored_bytes += slot.approx_bytes();
        self.keyframes.push_back(slot);
        self.enforce_budget();
    }

    /// Rewinds the machine by exactly **1 frame**, using direct restore for `stride == 1` or
    /// keyframe restore + headless micro-replay for `stride > 1`.
    pub fn rewind_one_frame(
        &mut self,
        machine: &mut dyn Machine,
        video: &mut dyn VideoSink,
    ) -> Result<u64, RewindError> {
        let sys_id = machine.descriptor().id;
        let schema = self.config.schema_version;

        // Case A: We have uncommitted tail frames after the latest keyframe (`stride > 1`).
        if !self.tail_inputs.is_empty() {
            self.tail_inputs.pop();
            self.frames_since_keyframe = self.tail_inputs.len() as u8;
            let base_frame = self
                .keyframes
                .back()
                .ok_or(RewindError::Empty)?
                .frame_number;
            self.load_tip_into_machine(machine, sys_id, schema)?;
            self.micro_replay(machine, video)?;
            return Ok(base_frame + self.tail_inputs.len() as u64);
        }

        // Case B: Pop the current tip keyframe and apply its reverse delta to reconstruct the
        // previous keyframe into `self.tip_state`.
        if self.keyframes.len() <= 1 {
            return Err(RewindError::Empty);
        }
        let popped = self.keyframes.pop_back().ok_or(RewindError::Empty)?;
        self.stored_bytes = self.stored_bytes.saturating_sub(popped.approx_bytes());
        self.apply_reverse_delta(&popped.delta_to_prev)?;

        // If the popped window spanned multiple frames (`inputs_from_prev.len() > 1`), replay
        // `len - 1` inputs from the restored earlier keyframe to land exactly 1 frame prior!
        let mut replay_inputs = popped.inputs_from_prev;
        if !replay_inputs.is_empty() {
            replay_inputs.pop();
        }
        self.tail_inputs = replay_inputs;
        self.frames_since_keyframe = self.tail_inputs.len() as u8;

        let base_frame = self
            .keyframes
            .back()
            .ok_or(RewindError::Empty)?
            .frame_number;
        self.load_tip_into_machine(machine, sys_id, schema)?;
        self.micro_replay(machine, video)?;
        Ok(base_frame + self.tail_inputs.len() as u64)
    }

    /// Rewinds `count` frames in a single call (returning the target frame number reached).
    pub fn rewind_frames(
        &mut self,
        count: usize,
        machine: &mut dyn Machine,
        video: &mut dyn VideoSink,
    ) -> Result<u64, RewindError> {
        let mut last_frame = 0u64;
        for _ in 0..count {
            last_frame = self.rewind_one_frame(machine, video)?;
        }
        Ok(last_frame)
    }

    /// Pops one raw keyframe state directly (primarily for unit tests and raw state inspection).
    pub fn pop_keyframe_state(&mut self) -> Result<(u64, Vec<u8>), RewindError> {
        if self.keyframes.len() <= 1 {
            return Err(RewindError::Empty);
        }
        let popped = self.keyframes.pop_back().ok_or(RewindError::Empty)?;
        self.stored_bytes = self.stored_bytes.saturating_sub(popped.approx_bytes());
        self.apply_reverse_delta(&popped.delta_to_prev)?;
        let prev_frame = self
            .keyframes
            .back()
            .ok_or(RewindError::Empty)?
            .frame_number;
        Ok((prev_frame, self.tip_state.clone()))
    }

    fn load_tip_into_machine(
        &self,
        machine: &mut dyn Machine,
        sys_id: SystemId,
        schema: u16,
    ) -> Result<(), RewindError> {
        let mut reader = SaveStateReader::from_payload(sys_id, schema, self.tip_state.clone())
            .map_err(CoreError::SaveState)?;
        machine.load_state(&mut reader)?;
        Ok(())
    }

    fn micro_replay(
        &self,
        machine: &mut dyn Machine,
        video: &mut dyn VideoSink,
    ) -> Result<(), RewindError> {
        if self.tail_inputs.is_empty() {
            return Ok(());
        }
        let mut null_audio = NullAudioSink::new();
        let last_idx = self.tail_inputs.len() - 1;
        for (i, input) in self.tail_inputs.iter().enumerate() {
            let mut ctx =
                FrameContext::new(input, video, &mut null_audio).with_present_video(i == last_idx);
            machine.run_frame(&mut ctx)?;
        }
        Ok(())
    }

    fn apply_reverse_delta(&mut self, delta: &ReverseDelta) -> Result<(), RewindError> {
        match delta {
            ReverseDelta::Base => Err(RewindError::Empty),
            ReverseDelta::XorLz4(compressed) => {
                let raw_xor = lz4_flex::block::decompress(compressed, self.tip_state.len())
                    .map_err(|e| RewindError::Decompression(e.to_string()))?;
                for (dst, &x) in self.tip_state.iter_mut().zip(raw_xor.iter()) {
                    *dst ^= x;
                }
                Ok(())
            }
            ReverseDelta::SparseDirtyXorLz4 {
                dirty_base_offset,
                dirty_region_len,
                non_ram_xor_lz4,
                non_ram_len,
                page_indices,
                pages_xor_lz4,
                pages_raw_len,
            } => {
                let non_ram_xor = lz4_flex::block::decompress(non_ram_xor_lz4, *non_ram_len)
                    .map_err(|e| RewindError::Decompression(e.to_string()))?;
                let end_offset = dirty_base_offset
                    .saturating_add(*dirty_region_len)
                    .min(self.tip_state.len());
                let mut cursor = 0usize;
                for i in 0..*dirty_base_offset {
                    self.tip_state[i] ^= non_ram_xor[cursor];
                    cursor += 1;
                }
                for i in end_offset..self.tip_state.len() {
                    self.tip_state[i] ^= non_ram_xor[cursor];
                    cursor += 1;
                }

                let pages_xor = lz4_flex::block::decompress(pages_xor_lz4, *pages_raw_len)
                    .map_err(|e| RewindError::Decompression(e.to_string()))?;
                let mut p_cursor = 0usize;
                for &p in page_indices {
                    let start = dirty_base_offset + (p as usize) * PAGE_SIZE;
                    let end = (start + PAGE_SIZE).min(end_offset);
                    for i in start..end {
                        self.tip_state[i] ^= pages_xor[p_cursor];
                        p_cursor += 1;
                    }
                }
                Ok(())
            }
            ReverseDelta::PrevFullLz4 {
                prev_uncompressed_len,
                compressed,
            } => {
                let restored = lz4_flex::block::decompress(compressed, *prev_uncompressed_len)
                    .map_err(|e| RewindError::Decompression(e.to_string()))?;
                self.tip_state = restored;
                Ok(())
            }
        }
    }

    fn enforce_budget(&mut self) {
        while self.keyframes.len() > 1 && self.memory_usage_bytes() > self.config.max_bytes {
            if let Some(evicted) = self.keyframes.pop_front() {
                self.stored_bytes = self.stored_bytes.saturating_sub(evicted.approx_bytes());
                self.evictions += 1;
                // The new front slot becomes the oldest boundary (`Base`).
                if let Some(front) = self.keyframes.front_mut() {
                    let old_bytes = front.approx_bytes();
                    front.delta_to_prev = ReverseDelta::Base;
                    front.inputs_from_prev.clear();
                    let new_bytes = front.approx_bytes();
                    self.stored_bytes = self
                        .stored_bytes
                        .saturating_sub(old_bytes)
                        .saturating_add(new_bytes);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::{
        button_bits, BlockStorage, CheatTable, DisplayDescriptor, FrameStats, OwnedFramebuffer,
        ResetKind, StepStats, SystemDescriptor,
    };

    static TEST_DESC: SystemDescriptor = SystemDescriptor {
        id: SystemId::Nes,
        display_name: "TEST",
        native_fps_num: 60,
        native_fps_den: 1,
        displays: &[DisplayDescriptor {
            id: 0,
            label: "Main",
            max_width: 16,
            max_height: 16,
            par_num: 1,
            par_den: 1,
            aspect_num: 1,
            aspect_den: 1,
            touch_capable: false,
        }],
        input_ports: &[],
        media_slots: &[],
        firmware_slots: &[],
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride: 1,
    };

    struct CounterMachine {
        frame: u64,
        accum: u64,
    }

    impl Machine for CounterMachine {
        fn descriptor(&self) -> &'static SystemDescriptor {
            &TEST_DESC
        }
        fn reset(&mut self, _kind: ResetKind) {
            self.frame = 0;
            self.accum = 0;
        }
        fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
            self.frame += 1;
            let delta = if (ctx.input.pad0_buttons & button_bits::A) != 0 {
                7
            } else {
                1
            };
            self.accum = self.accum.wrapping_mul(3).wrapping_add(delta);
            Ok(FrameStats {
                frame_number: self.frame,
                ..FrameStats::default()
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
            _: Option<&mut dyn wasmulator_core_api::DebugProbe>,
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
            let mut raw = [0u8; 16];
            raw[0..8].copy_from_slice(&self.frame.to_le_bytes());
            raw[8..16].copy_from_slice(&self.accum.to_le_bytes());
            writer.write_section_bytes("STATE", 1, &raw)?;
            Ok(())
        }
        fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
            let (_, raw) = reader.read_section_bytes("STATE")?;
            self.frame = u64::from_le_bytes(raw[0..8].try_into().unwrap());
            self.accum = u64::from_le_bytes(raw[8..16].try_into().unwrap());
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

    #[test]
    fn stride_4_micro_replay_rewind_is_bit_exact() {
        let mut machine = CounterMachine { frame: 0, accum: 0 };
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 4,
            max_bytes: 1024 * 1024,
            schema_version: 1,
        });
        let mut fb = OwnedFramebuffer::new_single(16, 16);
        let mut audio = NullAudioSink::new();

        // Record initial frame 0 snapshot before running frames 1..=14.
        rewind
            .record_machine_frame(&mut machine, 0, InputFrame::neutral())
            .unwrap();
        let mut history = vec![(0u64, 0u64)];

        for f in 1..=14u64 {
            let mut input = InputFrame::neutral();
            if f % 3 == 0 {
                input.pad0_buttons = button_bits::A;
            }
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            machine.run_frame(&mut ctx).unwrap();
            rewind.record_machine_frame(&mut machine, f, input).unwrap();
            history.push((machine.frame, machine.accum));
        }

        // Rewind frame-by-frame from 14 all the way back to 0 and verify exact match every step!
        for expected_frame in (0..14).rev() {
            let landed = rewind.rewind_one_frame(&mut machine, &mut fb).unwrap();
            assert_eq!(landed, expected_frame as u64);
            assert_eq!((machine.frame, machine.accum), history[expected_frame]);
        }
    }

    #[test]
    fn sparse_dirty_page_xor_and_fifo_eviction() {
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 1,
            max_bytes: 64 * 1024,
            schema_version: 1,
        });

        let header_len = 64usize;
        let ram_len = PAGE_SIZE * 4;
        let mut state = vec![0u8; header_len + ram_len];
        let mut snapshots = Vec::new();

        for step in 0..10u8 {
            state[0] = step;
            let dirty_page = (step as usize) % 4;
            let off = header_len + dirty_page * PAGE_SIZE + (step as usize) * 7;
            state[off] = step.wrapping_mul(13);
            let mut bs = DirtyPageBitset::new(4);
            bs.mark_dirty(dirty_page);
            rewind.push_keyframe_bytes(
                step as u64,
                &state,
                vec![InputFrame::neutral()],
                Some((header_len, ram_len, bs.words())),
            );
            snapshots.push(state.clone());
        }

        // Pop 5 steps back and verify bit-exact reconstruction on every step.
        for step in (4..9).rev() {
            let (frame, restored) = rewind.pop_keyframe_state().unwrap();
            assert_eq!(frame, step as u64);
            assert_eq!(restored, snapshots[step]);
        }
    }

    #[test]
    fn fifo_eviction_under_tiny_budget_preserves_recent_rewinds() {
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 1,
            max_bytes: 2048,
            schema_version: 1,
        });

        let mut snapshots = Vec::new();
        for step in 0..40u8 {
            // Distinct pseudo-random bytes so compressed deltas exceed 2048 bytes overall.
            let mut state = vec![0u8; 512];
            for (i, b) in state.iter_mut().enumerate() {
                *b = ((i as u32 * 31 + step as u32 * 17) ^ (step as u32 * 97)) as u8;
            }
            rewind.push_keyframe_bytes(step as u64, &state, vec![InputFrame::neutral()], None);
            snapshots.push(state);
        }

        let stats = rewind.stats();
        assert!(
            stats.evictions > 0,
            "expected FIFO evictions under 2 KiB cap"
        );
        assert!(stats.keyframes_stored >= 2);
        // Most recent keyframe step backward must still reconstruct bit-exactly!
        let (prev_frame, prev_state) = rewind.pop_keyframe_state().unwrap();
        assert_eq!(prev_frame, 38);
        assert_eq!(prev_state, snapshots[38]);
    }

    #[test]
    fn stride_10_and_variable_length_snapshots_rewind_cleanly() {
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 10,
            max_bytes: 1024 * 1024,
            schema_version: 1,
        });
        let s0 = vec![0x11u8; 64];
        let s1 = vec![0x22u8; 96]; // different length -> PrevFullLz4 path
        rewind.push_keyframe_bytes(0, &s0, Vec::new(), None);
        rewind.push_keyframe_bytes(10, &s1, vec![InputFrame::neutral(); 10], None);
        let (f, restored) = rewind.pop_keyframe_state().unwrap();
        assert_eq!(f, 0);
        assert_eq!(restored, s0);
    }
}
