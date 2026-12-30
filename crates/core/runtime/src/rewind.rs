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

use wasmulator_core_api::savestate::{SECTION_HEADER_LEN, SECTION_TAG_LEN};
use wasmulator_core_api::{
    CoreError, FrameContext, GpuCommandBuffer, InputFrame, Machine, NullAudioSink, SaveStateReader,
    SaveStateWriter, SystemId, VideoSink,
};

use crate::fastmem::{DirtyPageBitset, PAGE_SIZE};

/// TLV section tag tracked by the dirty-page Rewind fast path (e.g. NDS 4 MiB Main RAM).
const MAIN_RAM_SECTION_TAG: &[u8] = b"MAIN_RAM";

/// Zero-allocation scanner for a TLV section inside a [`SaveStateWriter`] payload.
///
/// Matches the `wasmulator_core_api::savestate` section layout:
/// `[tag: 16 (zero-padded UTF-8)][version: u16 LE][flags: u16 LE][len: u32 LE][payload: len]`.
/// Returns `Some((data_offset, data_len))` for the first matching section, or `None` if absent
/// or if the payload is truncated before the target section.
fn find_tlv_section(payload: &[u8], target_tag: &[u8]) -> Option<(usize, usize)> {
    if target_tag.is_empty() || target_tag.len() > SECTION_TAG_LEN || target_tag.contains(&0) {
        return None;
    }
    let mut expected_tag = [0u8; SECTION_TAG_LEN];
    expected_tag[..target_tag.len()].copy_from_slice(target_tag);

    let mut cursor = 0usize;
    while cursor < payload.len() {
        let data_start = cursor.checked_add(SECTION_HEADER_LEN)?;
        if data_start > payload.len() {
            return None;
        }
        let len_off = cursor + SECTION_TAG_LEN + 4;
        let len = u32::from_le_bytes([
            payload[len_off],
            payload[len_off + 1],
            payload[len_off + 2],
            payload[len_off + 3],
        ]) as usize;
        let data_end = data_start.checked_add(len)?;
        if data_end > payload.len() {
            return None;
        }
        if payload[cursor..cursor + SECTION_TAG_LEN] == expected_tag {
            return Some((data_start, len));
        }
        cursor = data_end;
    }
    None
}

#[inline]
fn xor_slice_into(dst: &mut [u8], prev: &[u8], curr: &[u8]) {
    debug_assert_eq!(dst.len(), prev.len());
    debug_assert_eq!(dst.len(), curr.len());
    for ((d, &p), &c) in dst.iter_mut().zip(prev).zip(curr) {
        *d = p ^ c;
    }
}

#[inline]
fn compress_block(raw: &[u8]) -> Vec<u8> {
    if raw.is_empty() {
        Vec::new()
    } else {
        lz4_flex::block::compress(raw)
    }
}

#[inline]
fn decompress_block_into(
    compressed: &[u8],
    dst: &mut Vec<u8>,
    expected_len: usize,
) -> Result<(), RewindError> {
    dst.resize(expected_len, 0);
    if expected_len == 0 {
        return Ok(());
    }
    let written = lz4_flex::block::decompress_into(compressed, dst)
        .map_err(|e| RewindError::Decompression(e.to_string()))?;
    if written != expected_len {
        return Err(RewindError::Decompression(format!(
            "decompressed length mismatch: expected {expected_len}, got {written}"
        )));
    }
    Ok(())
}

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
    /// Sparse dirty-page reverse XOR: variable-length prefix/suffix XOR (`lz4`) + dirty 4 KiB
    /// page XORs (`lz4`). Works even when prefix or suffix byte lengths vary across keyframes, as
    /// long as both snapshots contain the dirty-tracked region with the same `dirty_region_len`.
    SparseDirtyXorLz4 {
        /// Byte offset of the dirty-tracked region in the previous state (`prev_prefix_len`).
        prev_dirty_base_offset: usize,
        /// Trailing byte count after the dirty-tracked region in the previous state.
        prev_suffix_len: usize,
        /// Byte offset of the dirty-tracked region in the current state (`curr_prefix_len`).
        curr_dirty_base_offset: usize,
        /// Byte length of the dirty-tracked region (identical in previous and current states).
        dirty_region_len: usize,
        /// Compressed reverse XOR of non-RAM bytes: `prev_prefix_delta` (`prev_dirty_base_offset`
        /// bytes) followed by `prev_suffix_delta` (`prev_suffix_len` bytes).
        non_ram_xor_lz4: Vec<u8>,
        /// Sorted dirty page indices inside the RAM region.
        page_indices: Vec<u32>,
        /// Concatenated dirty-page XOR bytes compressed with `lz4`.
        pages_xor_lz4: Vec<u8>,
        pages_raw_len: usize,
    },
    /// Fallback when snapshot byte length changed between consecutive keyframes without a matching
    /// dirty-tracked region.
    PrevFullLz4 {
        prev_uncompressed_len: usize,
        compressed: Vec<u8>,
        prev_dirty_region: Option<(usize, usize)>,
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
    /// `(base_offset, region_len)` of the dirty-tracked RAM region inside `tip_state`, if any.
    tip_dirty_region: Option<(usize, usize)>,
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
            tip_dirty_region: None,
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
        self.tip_dirty_region = None;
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

        let need_keyframe = self.keyframes.is_empty()
            || self.frames_since_keyframe.saturating_add(1) >= self.config.stride;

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
            // Clear and drain machine dirty bits so hardware dirty state stays synchronized with
            // keyframes.
            self.dirty_scratch.fill(0);
            machine.take_dirty_pages(&mut self.dirty_scratch);

            let max_tracked_pages = self.dirty_scratch.len().saturating_mul(64);
            let dirty_section = find_tlv_section(writer.payload(), MAIN_RAM_SECTION_TAG)
                .filter(|&(_, len)| len > 0 && len.div_ceil(PAGE_SIZE) <= max_tracked_pages);

            if dirty_section.is_some()
                && self.tip_dirty_region.is_none()
                && !self.keyframes.is_empty()
            {
                self.tip_dirty_region = find_tlv_section(&self.tip_state, MAIN_RAM_SECTION_TAG)
                    .filter(|&(_, len)| len > 0);
            }

            let dirty_scratch = core::mem::take(&mut self.dirty_scratch);
            let dirty_region =
                dirty_section.map(|(base, len)| (base, len, dirty_scratch.as_slice()));
            let inputs = core::mem::take(&mut self.tail_inputs);
            self.push_keyframe_bytes(frame_number, writer.payload(), inputs, dirty_region);
            self.dirty_scratch = dirty_scratch;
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

        let curr_dirty = dirty_region.and_then(|(base, len, words)| {
            if base > state_bytes.len() {
                return None;
            }
            let end = base.saturating_add(len).min(state_bytes.len());
            Some((base, end - base, words))
        });

        let delta = if self.keyframes.is_empty() {
            self.tip_state.clear();
            self.tip_state.extend_from_slice(state_bytes);
            self.tip_dirty_region = curr_dirty.map(|(base, len, _)| (base, len));
            ReverseDelta::Base
        } else if let Some((prev_base, curr_base, actual_region_len, dirty_words)) = curr_dirty
            .and_then(|(curr_base, actual_region_len, dirty_words)| {
                let prev_base = match self.tip_dirty_region {
                    Some((pb, pl))
                        if pl == actual_region_len
                            && pb
                                .checked_add(pl)
                                .is_some_and(|pe| pe <= self.tip_state.len()) =>
                    {
                        pb
                    }
                    None if self.tip_state.len() == state_bytes.len() => curr_base,
                    _ => return None,
                };
                Some((prev_base, curr_base, actual_region_len, dirty_words))
            })
        {
            let prev_end = prev_base + actual_region_len;
            let curr_end = curr_base + actual_region_len;
            let prev_suffix_len = self.tip_state.len() - prev_end;
            let non_ram_len = prev_base + prev_suffix_len;

            // Encode variable-length reverse XOR for prefix (`prev_base` B) and suffix
            // (`prev_suffix_len` B): XOR common prefix/suffix bytes, then append raw `prev` tail
            // bytes whenever `prev` is longer than `curr`.
            self.xor_scratch.resize(non_ram_len, 0);
            let common_prefix = prev_base.min(curr_base);
            xor_slice_into(
                &mut self.xor_scratch[..common_prefix],
                &self.tip_state[..common_prefix],
                &state_bytes[..common_prefix],
            );
            if prev_base > common_prefix {
                self.xor_scratch[common_prefix..prev_base]
                    .copy_from_slice(&self.tip_state[common_prefix..prev_base]);
            }

            let prev_suffix = &self.tip_state[prev_end..];
            let curr_suffix = &state_bytes[curr_end..];
            let common_suffix = prev_suffix_len.min(curr_suffix.len());
            let suffix_dst = &mut self.xor_scratch[prev_base..non_ram_len];
            xor_slice_into(
                &mut suffix_dst[..common_suffix],
                &prev_suffix[..common_suffix],
                &curr_suffix[..common_suffix],
            );
            if prev_suffix_len > common_suffix {
                suffix_dst[common_suffix..].copy_from_slice(&prev_suffix[common_suffix..]);
            }
            let non_ram_xor_lz4 = compress_block(&self.xor_scratch);

            // Scan and XOR only dirty 4 KiB pages inside the tracked RAM region.
            let max_pages = actual_region_len.div_ceil(PAGE_SIZE);
            let mut page_indices = Vec::new();
            let mut pages_raw_len = 0usize;
            DirtyPageBitset::for_each_dirty_bit(dirty_words, |page_idx| {
                if page_idx >= max_pages {
                    return;
                }
                let rel_start = page_idx * PAGE_SIZE;
                let rel_end = (rel_start + PAGE_SIZE).min(actual_region_len);
                page_indices.push(page_idx as u32);
                pages_raw_len += rel_end - rel_start;
            });

            self.xor_scratch.resize(pages_raw_len, 0);
            let mut cursor = 0usize;
            for &p in &page_indices {
                let rel_start = (p as usize) * PAGE_SIZE;
                let rel_end = (rel_start + PAGE_SIZE).min(actual_region_len);
                let page_len = rel_end - rel_start;
                xor_slice_into(
                    &mut self.xor_scratch[cursor..cursor + page_len],
                    &self.tip_state[prev_base + rel_start..prev_base + rel_end],
                    &state_bytes[curr_base + rel_start..curr_base + rel_end],
                );
                cursor += page_len;
            }
            let pages_xor_lz4 = compress_block(&self.xor_scratch);

            // Update tip in place without copying clean RAM pages when `prev_base == curr_base`
            // (and shift via `copy_within` only if the prefix changed length).
            if prev_base != curr_base {
                if curr_end > self.tip_state.len() {
                    self.tip_state.resize(state_bytes.len(), 0);
                }
                self.tip_state.copy_within(prev_base..prev_end, curr_base);
            }
            self.tip_state.resize(state_bytes.len(), 0);
            self.tip_state[..curr_base].copy_from_slice(&state_bytes[..curr_base]);
            self.tip_state[curr_end..].copy_from_slice(&state_bytes[curr_end..]);
            for &p in &page_indices {
                let rel_start = (p as usize) * PAGE_SIZE;
                let rel_end = (rel_start + PAGE_SIZE).min(actual_region_len);
                self.tip_state[curr_base + rel_start..curr_base + rel_end]
                    .copy_from_slice(&state_bytes[curr_base + rel_start..curr_base + rel_end]);
            }
            self.tip_dirty_region = Some((curr_base, actual_region_len));

            ReverseDelta::SparseDirtyXorLz4 {
                prev_dirty_base_offset: prev_base,
                prev_suffix_len,
                curr_dirty_base_offset: curr_base,
                dirty_region_len: actual_region_len,
                non_ram_xor_lz4,
                page_indices,
                pages_xor_lz4,
                pages_raw_len,
            }
        } else if self.tip_state.len() != state_bytes.len() {
            let compressed = compress_block(&self.tip_state);
            let prev_len = self.tip_state.len();
            let prev_dirty_region = self.tip_dirty_region;
            self.tip_state.clear();
            self.tip_state.extend_from_slice(state_bytes);
            self.tip_dirty_region = curr_dirty.map(|(base, len, _)| (base, len));
            ReverseDelta::PrevFullLz4 {
                prev_uncompressed_len: prev_len,
                compressed,
                prev_dirty_region,
            }
        } else {
            self.xor_scratch.resize(state_bytes.len(), 0);
            xor_slice_into(&mut self.xor_scratch, &self.tip_state, state_bytes);
            let compressed = compress_block(&self.xor_scratch);
            self.tip_state.copy_from_slice(state_bytes);
            self.tip_dirty_region = curr_dirty.map(|(base, len, _)| (base, len));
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
        self.rewind_frames_with_gpu(1, machine, video, None)
    }

    /// Rewinds `count` frames in a single call (returning the target frame number reached),
    /// loading the nearest preceding keyframe ONCE and micro-replaying only `0..stride` frames.
    pub fn rewind_frames(
        &mut self,
        count: usize,
        machine: &mut dyn Machine,
        video: &mut dyn VideoSink,
    ) -> Result<u64, RewindError> {
        self.rewind_frames_with_gpu(count, machine, video, None)
    }

    /// Rewinds `count` frames in a single seek, optionally populating `gpu_commands` with fresh
    /// `WGP1` 3D commands on the final replayed frame (for NDS/PSP WebGPU/WebGL2 presentation).
    pub fn rewind_frames_with_gpu(
        &mut self,
        count: usize,
        machine: &mut dyn Machine,
        video: &mut dyn VideoSink,
        gpu_commands: Option<&mut GpuCommandBuffer>,
    ) -> Result<u64, RewindError> {
        if count == 0 {
            let base = self
                .keyframes
                .back()
                .ok_or(RewindError::Empty)?
                .frame_number;
            return Ok(base + self.tail_inputs.len() as u64);
        }
        if count > self.stats().total_frames_rewindable {
            return Err(RewindError::Empty);
        }

        let sys_id = machine.descriptor().id;
        let schema = self.config.schema_version;

        // Walk backward in memory applying reverse XOR deltas directly on `self.tip_state`
        // without redundant `load_state` or intermediate `run_frame` calls.
        let mut remaining = count;
        while remaining > 0 {
            if !self.tail_inputs.is_empty() {
                let take = remaining.min(self.tail_inputs.len());
                self.tail_inputs.truncate(self.tail_inputs.len() - take);
                self.frames_since_keyframe = self.tail_inputs.len().min(u8::MAX as usize) as u8;
                remaining -= take;
            } else {
                if self.keyframes.len() <= 1 {
                    return Err(RewindError::Empty);
                }
                let popped = self.keyframes.pop_back().ok_or(RewindError::Empty)?;
                self.stored_bytes = self.stored_bytes.saturating_sub(popped.approx_bytes());
                self.apply_reverse_delta(&popped.delta_to_prev)?;

                let mut replay_inputs = popped.inputs_from_prev;
                if !replay_inputs.is_empty() {
                    replay_inputs.pop();
                }
                self.tail_inputs = replay_inputs;
                self.frames_since_keyframe = self.tail_inputs.len().min(u8::MAX as usize) as u8;
                remaining -= 1;
            }
        }

        // When we landed directly on a keyframe boundary (empty `tail_inputs`), step back one
        // preceding keyframe window so the final frame runs through `machine.run_frame` and
        // populates `video` (and fresh `WGP1` commands for 3D systems) with the exact landed frame.
        if self.tail_inputs.is_empty()
            && self.keyframes.len() > 1
            && self
                .keyframes
                .back()
                .is_some_and(|k| !k.inputs_from_prev.is_empty())
        {
            let popped = self.keyframes.pop_back().ok_or(RewindError::Empty)?;
            self.stored_bytes = self.stored_bytes.saturating_sub(popped.approx_bytes());
            self.apply_reverse_delta(&popped.delta_to_prev)?;
            self.tail_inputs = popped.inputs_from_prev;
            self.frames_since_keyframe = self.tail_inputs.len().min(u8::MAX as usize) as u8;
        }

        let base_frame = self
            .keyframes
            .back()
            .ok_or(RewindError::Empty)?
            .frame_number;
        self.load_tip_into_machine(machine, sys_id, schema)?;
        self.micro_replay(machine, video, gpu_commands)?;
        Ok(base_frame + self.tail_inputs.len() as u64)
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
        mut gpu_commands: Option<&mut GpuCommandBuffer>,
    ) -> Result<(), RewindError> {
        if self.tail_inputs.is_empty() {
            return Ok(());
        }
        let mut null_audio = NullAudioSink::new();
        let last_idx = self.tail_inputs.len() - 1;
        for (i, input) in self.tail_inputs.iter().enumerate() {
            let is_last = i == last_idx;
            let mut ctx =
                FrameContext::new(input, video, &mut null_audio).with_present_video(is_last);
            if is_last {
                if let Some(gpu_buf) = gpu_commands.as_deref_mut() {
                    gpu_buf.clear();
                    ctx.gpu_commands = Some(gpu_buf);
                }
            }
            machine.run_frame(&mut ctx)?;
        }
        Ok(())
    }

    fn apply_reverse_delta(&mut self, delta: &ReverseDelta) -> Result<(), RewindError> {
        match delta {
            ReverseDelta::Base => Err(RewindError::Empty),
            ReverseDelta::XorLz4(compressed) => {
                let expected_len = self.tip_state.len();
                decompress_block_into(compressed, &mut self.xor_scratch, expected_len)?;
                for (dst, &x) in self.tip_state.iter_mut().zip(self.xor_scratch.iter()) {
                    *dst ^= x;
                }
                self.tip_dirty_region = None;
                Ok(())
            }
            ReverseDelta::SparseDirtyXorLz4 {
                prev_dirty_base_offset,
                prev_suffix_len,
                curr_dirty_base_offset,
                dirty_region_len,
                non_ram_xor_lz4,
                page_indices,
                pages_xor_lz4,
                pages_raw_len,
            } => {
                let prev_base = *prev_dirty_base_offset;
                let prev_suffix_len = *prev_suffix_len;
                let curr_base = *curr_dirty_base_offset;
                let region_len = *dirty_region_len;

                let curr_end = curr_base
                    .checked_add(region_len)
                    .filter(|&end| end <= self.tip_state.len())
                    .ok_or_else(|| {
                        RewindError::Decompression(
                            "current dirty region exceeds tip_state length".to_string(),
                        )
                    })?;
                let prev_end = prev_base.checked_add(region_len).ok_or_else(|| {
                    RewindError::Decompression("previous dirty region overflow".to_string())
                })?;
                let prev_total = prev_end.checked_add(prev_suffix_len).ok_or_else(|| {
                    RewindError::Decompression("previous state length overflow".to_string())
                })?;
                let non_ram_len = prev_base.checked_add(prev_suffix_len).ok_or_else(|| {
                    RewindError::Decompression("non-ram xor length overflow".to_string())
                })?;

                // Decompress non-RAM reverse XOR into `self.xor_scratch` and reconstruct exact
                // `prev_prefix` and `prev_suffix` in place before shifting RAM.
                decompress_block_into(non_ram_xor_lz4, &mut self.xor_scratch, non_ram_len)?;
                let curr_suffix_len = self.tip_state.len() - curr_end;
                let common_prefix = prev_base.min(curr_base);
                for (dst, &c) in self.xor_scratch[..common_prefix]
                    .iter_mut()
                    .zip(&self.tip_state[..common_prefix])
                {
                    *dst ^= c;
                }
                let common_suffix = prev_suffix_len.min(curr_suffix_len);
                for (dst, &c) in self.xor_scratch[prev_base..prev_base + common_suffix]
                    .iter_mut()
                    .zip(&self.tip_state[curr_end..curr_end + common_suffix])
                {
                    *dst ^= c;
                }

                // Shift the dirty-tracked RAM region only when its base offset changed, then
                // resize and write reconstructed prefix & suffix.
                if prev_base != curr_base {
                    if prev_end > self.tip_state.len() {
                        self.tip_state.resize(prev_total, 0);
                    }
                    self.tip_state.copy_within(curr_base..curr_end, prev_base);
                }
                self.tip_state.resize(prev_total, 0);
                self.tip_state[..prev_base].copy_from_slice(&self.xor_scratch[..prev_base]);
                self.tip_state[prev_end..prev_total]
                    .copy_from_slice(&self.xor_scratch[prev_base..non_ram_len]);

                // Decompress dirty page XORs into `self.xor_scratch` and apply in place.
                decompress_block_into(pages_xor_lz4, &mut self.xor_scratch, *pages_raw_len)?;
                let mut p_cursor = 0usize;
                for &p in page_indices {
                    let rel_start = (p as usize).saturating_mul(PAGE_SIZE);
                    if rel_start >= region_len {
                        return Err(RewindError::Decompression(
                            "dirty page index out of range".to_string(),
                        ));
                    }
                    let rel_end = (rel_start + PAGE_SIZE).min(region_len);
                    let page_len = rel_end - rel_start;
                    if p_cursor + page_len > self.xor_scratch.len() {
                        return Err(RewindError::Decompression(
                            "truncated dirty page xor payload".to_string(),
                        ));
                    }
                    let dst = &mut self.tip_state[prev_base + rel_start..prev_base + rel_end];
                    for (b, &x) in dst
                        .iter_mut()
                        .zip(&self.xor_scratch[p_cursor..p_cursor + page_len])
                    {
                        *b ^= x;
                    }
                    p_cursor += page_len;
                }
                self.tip_dirty_region = Some((prev_base, region_len));
                Ok(())
            }
            ReverseDelta::PrevFullLz4 {
                prev_uncompressed_len,
                compressed,
                prev_dirty_region,
            } => {
                let restored = if *prev_uncompressed_len == 0 {
                    Vec::new()
                } else {
                    let out = lz4_flex::block::decompress(compressed, *prev_uncompressed_len)
                        .map_err(|e| RewindError::Decompression(e.to_string()))?;
                    if out.len() != *prev_uncompressed_len {
                        return Err(RewindError::Decompression(format!(
                            "decompressed length mismatch: expected {prev_uncompressed_len}, got {}",
                            out.len()
                        )));
                    }
                    out
                };
                self.tip_state = restored;
                self.tip_dirty_region = *prev_dirty_region;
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
        button_bits, BlockStorage, CheatTable, DebugProbe, DisplayDescriptor, FrameStats,
        OwnedFramebuffer, ResetKind, StepStats, SystemDescriptor,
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
            let delta = if ctx.input.button_pressed(0, button_bits::A) {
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
                input.pad_buttons[0] = button_bits::A;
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

    #[test]
    fn find_tlv_section_handles_valid_and_malformed_payloads() {
        let mut writer = SaveStateWriter::new(SystemId::Nds, 1);
        writer.write_section_bytes("ARM9", 1, &[1, 2, 3]).unwrap();
        writer
            .write_section_bytes("MAIN_RAM_EXTRA", 1, &[9, 9])
            .unwrap();
        let main_ram = vec![0xABu8; 64];
        writer
            .write_section_bytes("MAIN_RAM", 1, &main_ram)
            .unwrap();
        writer
            .write_section_bytes("GX3D", 1, &[4, 5, 6, 7])
            .unwrap();

        let payload = writer.payload();
        let reader = SaveStateReader::from_payload(SystemId::Nds, 1, payload.to_vec()).unwrap();
        let expected = reader
            .sections()
            .iter()
            .find(|s| s.tag == "MAIN_RAM")
            .unwrap();

        assert_eq!(
            find_tlv_section(payload, b"MAIN_RAM"),
            Some((expected.offset, expected.len))
        );
        assert_eq!(find_tlv_section(payload, b"MISSING"), None);
        assert_eq!(find_tlv_section(&[], b"MAIN_RAM"), None);
        assert_eq!(find_tlv_section(&payload[..10], b"MAIN_RAM"), None);
        // Truncate inside MAIN_RAM payload so data_end > payload.len().
        assert_eq!(
            find_tlv_section(&payload[..expected.offset + 8], b"MAIN_RAM"),
            None
        );
        // Invalid target tags.
        assert_eq!(find_tlv_section(payload, b""), None);
        assert_eq!(find_tlv_section(payload, b"TOO_LONG_TAG_12345"), None);
        assert_eq!(find_tlv_section(payload, b"BAD\0TAG"), None);
    }

    #[test]
    fn variable_length_tlv_4mib_main_ram_uses_sparse_dirty_xor_bit_exact() {
        const MAIN_RAM_LEN: usize = 4 * 1024 * 1024;
        const MAIN_RAM_PAGES: usize = MAIN_RAM_LEN / PAGE_SIZE;

        // Deterministic incompressible pseudo-random 4 MiB RAM so PrevFullLz4 would be ~4 MiB.
        let mut main_ram = vec![0u8; MAIN_RAM_LEN];
        let mut lcg = 0x1234_5678_9ABC_DEF0u64;
        for chunk in main_ram.chunks_exact_mut(8) {
            lcg = lcg
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            chunk.copy_from_slice(&lcg.to_le_bytes());
        }
        let mut tcm_wram = vec![0x3Cu8; 16 * 1024];
        let mut vram = vec![0x5Au8; 64 * 1024];

        let prefix_lens = [120usize, 145, 110, 110, 210, 64, 64, 180, 32, 128];
        let gx3d_lens = [500usize, 4200, 150, 9000, 0, 1700, 1700, 320, 6400, 12];
        let dirty_plan: [&[usize]; 10] = [
            &[0],
            &[3, 512],
            &[],
            &[0, 17, 1023],
            &[42],
            &[7, 8, 9, 500],
            &[1023],
            &[1, 256, 768],
            &[],
            &[12, 34, 56],
        ];

        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 6,
            max_bytes: 64 * 1024 * 1024,
            schema_version: 1,
        });
        let mut snapshots = Vec::new();
        let mut writer = SaveStateWriter::new(SystemId::Nds, 1);

        for step in 0..prefix_lens.len() {
            let mut bs = DirtyPageBitset::new(MAIN_RAM_PAGES);
            for &page in dirty_plan[step] {
                let start = page * PAGE_SIZE;
                main_ram[start] = main_ram[start].wrapping_add((step as u8).wrapping_mul(19) + 1);
                main_ram[start + PAGE_SIZE - 1] ^= (step as u8).wrapping_mul(37) ^ 0xA5;
                bs.mark_dirty(page);
            }
            tcm_wram[step * 13] ^= 0xFF;
            vram[step * 29] = step as u8;

            let arm9: Vec<u8> = (0..prefix_lens[step])
                .map(|i| ((i * 7 + step * 13) & 0xFF) as u8)
                .collect();
            let gx3d: Vec<u8> = (0..gx3d_lens[step])
                .map(|i| ((i * 11 + step * 23) & 0xFF) as u8)
                .collect();

            writer.clear(SystemId::Nds, 1);
            writer.write_section_bytes("ARM9", 1, &arm9).unwrap();
            writer
                .write_section_bytes("MAIN_RAM", 1, &main_ram)
                .unwrap();
            writer
                .write_section_bytes("TCM_WRAM", 1, &tcm_wram)
                .unwrap();
            writer.write_section_bytes("VRAM", 1, &vram).unwrap();
            writer.write_section_bytes("GX3D", 1, &gx3d).unwrap();

            let payload = writer.payload();
            let (ram_base, ram_len) = find_tlv_section(payload, MAIN_RAM_SECTION_TAG).unwrap();
            assert_eq!(ram_len, MAIN_RAM_LEN);

            rewind.push_keyframe_bytes(
                (step as u64) * 6,
                payload,
                vec![InputFrame::neutral(); 6],
                Some((ram_base, ram_len, bs.words())),
            );
            assert_eq!(rewind.tip_dirty_region, Some((ram_base, MAIN_RAM_LEN)));
            snapshots.push(payload.to_vec());

            if step > 0 {
                let slot = rewind.keyframes.back().unwrap();
                match &slot.delta_to_prev {
                    ReverseDelta::SparseDirtyXorLz4 {
                        page_indices,
                        dirty_region_len,
                        ..
                    } => {
                        assert_eq!(*dirty_region_len, MAIN_RAM_LEN);
                        let expected_pages: Vec<u32> =
                            dirty_plan[step].iter().map(|&p| p as u32).collect();
                        assert_eq!(
                            page_indices, &expected_pages,
                            "clean pages must not appear in page_indices at step {step}"
                        );
                        let delta_bytes = slot.delta_to_prev.heap_bytes();
                        assert!(
                            delta_bytes < 128 * 1024,
                            "expected tiny sparse delta << 4 MiB at step {step}, got {delta_bytes} B"
                        );
                    }
                    other => panic!("expected SparseDirtyXorLz4 at step {step}, got {other:?}"),
                }
            }
        }

        // Rewind every keyframe back to step 0 and verify 100% bit-exact reconstruction.
        for expected_step in (0..prefix_lens.len() - 1).rev() {
            let (frame, restored) = rewind.pop_keyframe_state().unwrap();
            assert_eq!(frame, (expected_step as u64) * 6);
            assert_eq!(
                restored.len(),
                snapshots[expected_step].len(),
                "restored length mismatch at step {expected_step}"
            );
            assert_eq!(
                restored, snapshots[expected_step],
                "bit-exact mismatch at step {expected_step}"
            );
            assert_eq!(
                rewind.tip_dirty_region,
                find_tlv_section(&restored, MAIN_RAM_SECTION_TAG)
            );
        }
    }

    static MOCK_NDS_DESC: SystemDescriptor = SystemDescriptor {
        id: SystemId::Nds,
        display_name: "MOCK_NDS",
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
        supports_gpu_3d: true,
        supports_save_state: true,
        default_rewind_stride: 6,
    };

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MockNdsSnapshot {
        frame: u64,
        accum: u64,
        arm9_extra: Vec<u8>,
        main_ram: Vec<u8>,
        vram: Vec<u8>,
        gx3d: Vec<u8>,
    }

    struct MockNdsMachine {
        frame: u64,
        accum: u64,
        arm9_extra: Vec<u8>,
        main_ram: Vec<u8>,
        vram: Vec<u8>,
        gx3d: Vec<u8>,
        dirty: DirtyPageBitset,
    }

    impl MockNdsMachine {
        const MAIN_RAM_LEN: usize = 4 * 1024 * 1024;
        const MAIN_RAM_PAGES: usize = Self::MAIN_RAM_LEN / PAGE_SIZE;

        fn new() -> Self {
            let mut main_ram = vec![0u8; Self::MAIN_RAM_LEN];
            let mut lcg = 0xCAFE_BABE_DEAD_BEEFu64;
            for chunk in main_ram.chunks_exact_mut(8) {
                lcg = lcg
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                chunk.copy_from_slice(&lcg.to_le_bytes());
            }
            let mut dirty = DirtyPageBitset::new(Self::MAIN_RAM_PAGES);
            dirty.mark_all_dirty();
            Self {
                frame: 0,
                accum: 1,
                arm9_extra: vec![0x11; 32],
                main_ram,
                vram: vec![0x42; 16 * 1024],
                gx3d: vec![0x77; 128],
                dirty,
            }
        }

        fn write_main_ram_byte(&mut self, offset: usize, val: u8) {
            let off = offset % Self::MAIN_RAM_LEN;
            self.main_ram[off] = val;
            self.dirty.mark_dirty(off / PAGE_SIZE);
        }

        fn snapshot(&self) -> MockNdsSnapshot {
            MockNdsSnapshot {
                frame: self.frame,
                accum: self.accum,
                arm9_extra: self.arm9_extra.clone(),
                main_ram: self.main_ram.clone(),
                vram: self.vram.clone(),
                gx3d: self.gx3d.clone(),
            }
        }
    }

    impl Machine for MockNdsMachine {
        fn descriptor(&self) -> &'static SystemDescriptor {
            &MOCK_NDS_DESC
        }
        fn reset(&mut self, _kind: ResetKind) {
            *self = Self::new();
        }
        fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
            self.frame += 1;
            let btn_mix = if ctx.input.button_pressed(0, button_bits::A) {
                13u64
            } else {
                3u64
            };
            self.accum = self
                .accum
                .wrapping_mul(5)
                .wrapping_add(btn_mix + self.frame);

            // Vary prefix size occasionally (testing both equal & shifting MAIN_RAM offsets).
            let arm9_len = match self.frame % 5 {
                0 => 24,
                1 => 48,
                2 => 48,
                3 => 16,
                _ => 72,
            };
            self.arm9_extra.resize(arm9_len, 0);
            for (i, b) in self.arm9_extra.iter_mut().enumerate() {
                *b = ((self.accum as usize).wrapping_add(i * 7) & 0xFF) as u8;
            }

            // Touch 2 sparse pages in 4 MiB MAIN_RAM.
            let p1 = ((self.frame * 7 + btn_mix) as usize) % Self::MAIN_RAM_PAGES;
            let p2 = ((self.frame * 31 + 5) as usize) % Self::MAIN_RAM_PAGES;
            self.write_main_ram_byte(p1 * PAGE_SIZE + 17, (self.accum & 0xFF) as u8);
            self.write_main_ram_byte(p2 * PAGE_SIZE + 4095, ((self.accum >> 8) & 0xFF) as u8);

            // Modify a few bytes of fixed-offset VRAM.
            let v_off = ((self.frame * 23) as usize) % self.vram.len();
            self.vram[v_off] ^= (self.accum & 0xFF) as u8;

            // Vary GX3D polygon section length every frame (just like DQ4!).
            let gx_len = 64 + (((self.frame * 137 + btn_mix * 53) as usize) % 2048);
            self.gx3d.resize(gx_len, 0);
            for (i, b) in self.gx3d.iter_mut().enumerate() {
                *b = ((self.accum as usize).wrapping_add(i * 3) & 0xFF) as u8;
            }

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
            let mut arm9 = Vec::with_capacity(16 + self.arm9_extra.len());
            arm9.extend_from_slice(&self.frame.to_le_bytes());
            arm9.extend_from_slice(&self.accum.to_le_bytes());
            arm9.extend_from_slice(&self.arm9_extra);
            writer.write_section_bytes("ARM9", 1, &arm9)?;
            writer.write_section_bytes("ARM7", 1, &[0xA7; 16])?;
            writer.write_section_bytes("MAIN_RAM", 1, &self.main_ram)?;
            writer.write_section_bytes("VRAM", 1, &self.vram)?;
            writer.write_section_bytes("GX3D", 1, &self.gx3d)?;
            Ok(())
        }
        fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
            let (_, arm9) = reader.read_section_bytes("ARM9")?;
            self.frame = u64::from_le_bytes(arm9[0..8].try_into().unwrap());
            self.accum = u64::from_le_bytes(arm9[8..16].try_into().unwrap());
            self.arm9_extra = arm9[16..].to_vec();
            let (_, ram) = reader.read_section_bytes("MAIN_RAM")?;
            self.main_ram.copy_from_slice(ram);
            let (_, vram) = reader.read_section_bytes("VRAM")?;
            self.vram.copy_from_slice(vram);
            let (_, gx3d) = reader.read_section_bytes("GX3D")?;
            self.gx3d = gx3d.to_vec();
            // Match NdsMachine::load_state contract.
            self.dirty.mark_all_dirty();
            Ok(())
        }
        fn take_dirty_pages(&mut self, out: &mut [u64]) {
            self.dirty.take_into(out);
        }
        fn sync_cheats(&mut self, _: &CheatTable) {}
        fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
            Ok(())
        }
    }

    #[test]
    fn record_machine_frame_tlv_main_ram_uses_sparse_dirty_xor_stride_1_and_6() {
        for stride in [1u8, 6u8] {
            let mut machine = MockNdsMachine::new();
            let mut rewind = RewindBuffer::new(RewindConfig {
                enabled: true,
                stride,
                max_bytes: 64 * 1024 * 1024,
                schema_version: 1,
            });
            let mut fb = OwnedFramebuffer::new_single(16, 16);
            let mut audio = NullAudioSink::new();

            rewind
                .record_machine_frame(&mut machine, 0, InputFrame::neutral())
                .unwrap();
            let mut history = vec![machine.snapshot()];

            let total_frames = if stride == 1 { 10u64 } else { 20u64 };
            for f in 1..=total_frames {
                let mut input = InputFrame::neutral();
                if f % 3 == 0 {
                    input.pad_buttons[0] = button_bits::A;
                }
                let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
                machine.run_frame(&mut ctx).unwrap();
                rewind.record_machine_frame(&mut machine, f, input).unwrap();
                history.push(machine.snapshot());
            }

            // Every non-Base keyframe must use SparseDirtyXorLz4 (never PrevFullLz4), keep delta
            // bytes tiny, and only list pages touched during the stride window.
            assert!(rewind.keyframes.len() >= 3);
            for (idx, slot) in rewind.keyframes.iter().enumerate().skip(1) {
                match &slot.delta_to_prev {
                    ReverseDelta::SparseDirtyXorLz4 {
                        page_indices,
                        dirty_region_len,
                        ..
                    } => {
                        assert_eq!(*dirty_region_len, MockNdsMachine::MAIN_RAM_LEN);
                        let max_expected_pages = (stride as usize) * 2;
                        assert!(
                            !page_indices.is_empty() && page_indices.len() <= max_expected_pages,
                            "stride={stride} slot={idx}: expected 1..={max_expected_pages} dirty pages, got {}",
                            page_indices.len()
                        );
                        let delta_bytes = slot.delta_to_prev.heap_bytes();
                        assert!(
                            delta_bytes < 128 * 1024,
                            "stride={stride} slot={idx}: delta too large ({delta_bytes} B)"
                        );
                    }
                    other => {
                        panic!(
                            "stride={stride} slot={idx}: expected SparseDirtyXorLz4, got {other:?}"
                        )
                    }
                }
            }

            // Rewind frame-by-frame all the way back to frame 0 and assert 100% bit-exact state.
            for expected_frame in (0..total_frames as usize).rev() {
                let landed = rewind.rewind_one_frame(&mut machine, &mut fb).unwrap();
                assert_eq!(landed, expected_frame as u64);
                assert_eq!(
                    machine.snapshot(),
                    history[expected_frame],
                    "stride={stride} frame={expected_frame} mismatch"
                );
            }
        }
    }

    #[test]
    fn record_machine_frame_resume_after_mid_window_rewind_is_bit_exact() {
        let mut machine = MockNdsMachine::new();
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 6,
            max_bytes: 64 * 1024 * 1024,
            schema_version: 1,
        });
        let mut fb = OwnedFramebuffer::new_single(16, 16);
        let mut audio = NullAudioSink::new();

        rewind
            .record_machine_frame(&mut machine, 0, InputFrame::neutral())
            .unwrap();
        let mut history = vec![machine.snapshot()];

        for f in 1..=15u64 {
            let input = InputFrame::neutral();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            machine.run_frame(&mut ctx).unwrap();
            rewind.record_machine_frame(&mut machine, f, input).unwrap();
            history.push(machine.snapshot());
        }

        // Rewind 5 frames (15 -> 10, crossing keyframe boundary at 12!).
        let landed = rewind.rewind_frames(5, &mut machine, &mut fb).unwrap();
        assert_eq!(landed, 10);
        assert_eq!(machine.snapshot(), history[10]);

        // Branch into a new timeline with button A pressed for 14 more frames (11..=24).
        history.truncate(11);
        for f in 11..=24u64 {
            let mut input = InputFrame::neutral();
            input.pad_buttons[0] = button_bits::A;
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            machine.run_frame(&mut ctx).unwrap();
            rewind.record_machine_frame(&mut machine, f, input).unwrap();
            history.push(machine.snapshot());
        }

        // Rewind from 24 all the way back to 0 across both timelines!
        for expected_frame in (0..24usize).rev() {
            let landed = rewind.rewind_one_frame(&mut machine, &mut fb).unwrap();
            assert_eq!(landed, expected_frame as u64);
            assert_eq!(
                machine.snapshot(),
                history[expected_frame],
                "branched timeline mismatch at frame {expected_frame}"
            );
        }
    }

    #[test]
    fn sparse_dirty_xor_partial_final_page_and_zero_prefix_suffix() {
        let region_len = PAGE_SIZE * 2 + 37;
        let num_pages = region_len.div_ceil(PAGE_SIZE);
        let mut ram = vec![0x55u8; region_len];
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 1,
            max_bytes: 1024 * 1024,
            schema_version: 1,
        });

        let cases: &[(usize, usize, &[usize])] = &[
            (0, 0, &[]),
            (17, 29, &[2]),
            (0, 0, &[0, 2]),
            (53, 11, &[]),
            (5, 64, &[1, 2]),
            (5, 0, &[0]),
        ];

        let mut snapshots = Vec::new();
        for (step, &(prefix_len, suffix_len, dirty_pages)) in cases.iter().enumerate() {
            let mut bs = DirtyPageBitset::new(num_pages);
            for &p in dirty_pages {
                let start = p * PAGE_SIZE;
                let end = (start + PAGE_SIZE).min(region_len);
                ram[start] ^= (step as u8).wrapping_mul(29) + 1;
                ram[end - 1] = ram[end - 1].wrapping_add((step as u8) + 7);
                bs.mark_dirty(p);
            }

            let mut state = Vec::with_capacity(prefix_len + region_len + suffix_len);
            for i in 0..prefix_len {
                state.push(((i * 5 + step * 11) & 0xFF) as u8);
            }
            state.extend_from_slice(&ram);
            for i in 0..suffix_len {
                state.push(((i * 13 + step * 3) & 0xFF) as u8);
            }

            rewind.push_keyframe_bytes(
                step as u64,
                &state,
                vec![InputFrame::neutral()],
                Some((prefix_len, region_len, bs.words())),
            );
            if step > 0 {
                assert!(matches!(
                    rewind.keyframes.back().unwrap().delta_to_prev,
                    ReverseDelta::SparseDirtyXorLz4 { .. }
                ));
            }
            snapshots.push(state);
        }

        for expected_step in (0..cases.len() - 1).rev() {
            let (frame, restored) = rewind.pop_keyframe_state().unwrap();
            assert_eq!(frame, expected_step as u64);
            assert_eq!(restored, snapshots[expected_step]);
        }
    }

    #[test]
    fn gb_stride_1_dirty_page_rewind_round_trip() {
        static GB_DESC: SystemDescriptor = SystemDescriptor {
            id: SystemId::Gb,
            display_name: "MOCK-GB",
            native_fps_num: 4_194_304,
            native_fps_den: 70_224,
            displays: &[],
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };

        struct MockGbMachine {
            frame: u64,
            wram: [u8; 8 * PAGE_SIZE], // 32 KiB CGB WRAM (8 x 4 KiB pages)
            dirty: DirtyPageBitset,
        }

        impl MockGbMachine {
            fn new() -> Self {
                Self {
                    frame: 0,
                    wram: [0u8; 8 * PAGE_SIZE],
                    dirty: DirtyPageBitset::new(8),
                }
            }

            fn snapshot(&self) -> (u64, Vec<u8>) {
                (self.frame, self.wram.to_vec())
            }
        }

        impl Machine for MockGbMachine {
            fn descriptor(&self) -> &'static SystemDescriptor {
                &GB_DESC
            }
            fn reset(&mut self, _: ResetKind) {
                self.frame = 0;
                self.wram.fill(0);
                self.dirty.mark_all_dirty();
            }
            fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
                self.frame += 1;
                let bank = (self.frame as usize) % 8;
                let off = bank * PAGE_SIZE + ((self.frame as usize * 17) % PAGE_SIZE);
                let delta = if ctx.input.button_pressed(0, button_bits::A) {
                    7
                } else {
                    1
                };
                self.wram[off] = self.wram[off].wrapping_add(delta);
                self.dirty.mark_dirty(bank);
                Ok(FrameStats {
                    frame_number: self.frame,
                    rumble: if ctx.input.button_pressed(0, button_bits::B) {
                        [[200, 128], [0, 0], [0, 0], [0, 0]]
                    } else {
                        [[0; 2]; 4]
                    },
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
                writer.write_section_bytes("META", 1, &self.frame.to_le_bytes())?;
                writer.write_section_bytes("WRAM", 1, &self.wram)?;
                Ok(())
            }
            fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
                reader.expect_system(SystemId::Gb, 1)?;
                let (_, meta) = reader.read_section_bytes("META")?;
                self.frame = u64::from_le_bytes(meta.try_into().unwrap());
                let (_, wram) = reader.read_section_bytes("WRAM")?;
                self.wram.copy_from_slice(wram);
                self.dirty.clear();
                Ok(())
            }
            fn take_dirty_pages(&mut self, out: &mut [u64]) {
                self.dirty.take_into(out);
            }
            fn sync_cheats(&mut self, _: &CheatTable) {}
            fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
                Ok(())
            }
        }

        let mut machine = MockGbMachine::new();
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 1,
            max_bytes: 1024 * 1024,
            schema_version: 1,
        });
        let mut fb = OwnedFramebuffer::new_single(160, 144);
        let mut audio = NullAudioSink::new();

        rewind
            .record_machine_frame(&mut machine, 0, InputFrame::neutral())
            .unwrap();
        let mut history = vec![machine.snapshot()];

        for f in 1..=16u64 {
            let mut input = InputFrame::neutral();
            if f % 3 == 0 {
                input.set_button(0, button_bits::A | button_bits::B, true);
            }
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            machine.run_frame(&mut ctx).unwrap();
            rewind.record_machine_frame(&mut machine, f, input).unwrap();
            history.push(machine.snapshot());
        }

        for expected in (0..16usize).rev() {
            let landed = rewind.rewind_one_frame(&mut machine, &mut fb).unwrap();
            assert_eq!(landed, expected as u64);
            assert_eq!(machine.snapshot(), history[expected]);
        }
    }

    #[test]
    fn rewind_frames_seeks_once_and_emits_3d_wgp1_on_keyframe_boundary() {
        use wasmulator_core_api::ShaderPipelineId;

        struct Counting3dMachine {
            frame: u64,
            load_calls: usize,
            run_calls: usize,
        }

        impl Machine for Counting3dMachine {
            fn descriptor(&self) -> &'static SystemDescriptor {
                &MOCK_NDS_DESC
            }
            fn reset(&mut self, _: ResetKind) {
                self.frame = 0;
            }
            fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
                self.frame += 1;
                self.run_calls += 1;
                if let Some(gpu) = ctx.gpu_commands.as_deref_mut() {
                    gpu.push_begin_pass(0, 1, self.frame as u32, 1.0);
                    gpu.push_bind_pipeline(ShaderPipelineId::PspGu, 0);
                    gpu.push_end_pass();
                }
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
                writer.write_section_bytes("F", 1, &self.frame.to_le_bytes())?;
                Ok(())
            }
            fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
                self.load_calls += 1;
                let (_, raw) = reader.read_section_bytes("F")?;
                self.frame = u64::from_le_bytes(raw.try_into().unwrap());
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

        let mut machine = Counting3dMachine {
            frame: 0,
            load_calls: 0,
            run_calls: 0,
        };
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 6,
            max_bytes: 4 * 1024 * 1024,
            schema_version: 1,
        });
        let mut fb = OwnedFramebuffer::new_single(16, 16);
        let mut audio = NullAudioSink::new();
        rewind
            .record_machine_frame(&mut machine, 0, InputFrame::neutral())
            .unwrap();
        for f in 1..=36u64 {
            let input = InputFrame::neutral();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            machine.run_frame(&mut ctx).unwrap();
            rewind.record_machine_frame(&mut machine, f, input).unwrap();
        }

        machine.load_calls = 0;
        machine.run_calls = 0;
        let mut gpu = GpuCommandBuffer::with_capacity(1024);
        // Rewind 30 frames (36 -> 6, landing directly on keyframe 6) WITH gpu_commands:
        // must load_state ONCE, replay only 1 stride window (6 frames), and emit fresh WGP1!
        let landed = rewind
            .rewind_frames_with_gpu(30, &mut machine, &mut fb, Some(&mut gpu))
            .unwrap();
        assert_eq!(landed, 6);
        assert_eq!(machine.frame, 6);
        assert_eq!(
            machine.load_calls, 1,
            "rewind_frames(30) must load nearest keyframe ONCE"
        );
        assert_eq!(machine.run_calls, 6);
        assert!(
            !gpu.is_empty(),
            "rewind_frames_with_gpu must populate WGP1 commands even on keyframe boundaries"
        );
    }

    #[test]
    fn pce_hucard_stride_1_and_arcade_card_2mib_stride_4_dirty_page_rewind() {
        static PCE_DESC: SystemDescriptor = SystemDescriptor {
            id: SystemId::Pce,
            display_name: "MOCK-PCE",
            native_fps_num: 21_477_272,
            native_fps_den: 358_770,
            displays: &[],
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 1,
        };

        struct MockPceMachine {
            frame: u64,
            wram: Vec<u8>,
            main_ram: Vec<u8>,
            dirty: DirtyPageBitset,
        }

        impl MockPceMachine {
            fn new(ram_bytes: usize) -> Self {
                let mut main_ram = vec![0u8; ram_bytes];
                // Seed incompressible pseudo-random bytes so full copies would blow up budget.
                let mut lcg = 0x5043_4539_1234_5678u64;
                for chunk in main_ram.chunks_exact_mut(8) {
                    lcg = lcg
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    chunk.copy_from_slice(&lcg.to_le_bytes());
                }
                let pages = ram_bytes.div_ceil(PAGE_SIZE);
                Self {
                    frame: 0,
                    wram: vec![0u8; 8 * 1024],
                    main_ram,
                    dirty: DirtyPageBitset::new(pages),
                }
            }

            fn snapshot(&self) -> (u64, Vec<u8>, Vec<u8>) {
                (self.frame, self.wram.clone(), self.main_ram.clone())
            }
        }

        impl Machine for MockPceMachine {
            fn descriptor(&self) -> &'static SystemDescriptor {
                &PCE_DESC
            }
            fn reset(&mut self, _: ResetKind) {
                self.frame = 0;
                self.wram.fill(0);
                self.main_ram.fill(0);
                self.dirty.mark_all_dirty();
            }
            fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
                self.frame += 1;
                let mix = (ctx.input.pad_buttons[0]
                    ^ ctx.input.pad_buttons[1].rotate_left(3)
                    ^ ctx.input.pad_buttons[2].rotate_left(5)
                    ^ ctx.input.pad_buttons[3].rotate_left(7)) as u64;
                let wram_idx = ((self.frame * 29 + mix) as usize) % self.wram.len();
                self.wram[wram_idx] =
                    self.wram[wram_idx].wrapping_add(((self.frame ^ mix) | 1) as u8);

                let num_pages = self.main_ram.len() / PAGE_SIZE;
                for salt in [7u64, 31u64] {
                    let page =
                        ((self.frame.wrapping_mul(salt).wrapping_add(mix)) as usize) % num_pages;
                    let off = page * PAGE_SIZE + ((self.frame as usize * 13) % PAGE_SIZE);
                    self.main_ram[off] = self.main_ram[off].wrapping_add(((salt ^ mix) | 1) as u8);
                    self.dirty.mark_dirty(page);
                }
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
                writer.write_section_bytes("META", 1, &self.frame.to_le_bytes())?;
                writer.write_section_bytes("WRAM", 1, &self.wram)?;
                writer.write_section_bytes("MAIN_RAM", 1, &self.main_ram)?;
                Ok(())
            }
            fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
                reader.expect_system(SystemId::Pce, 1)?;
                let (_, meta) = reader.read_section_bytes("META")?;
                self.frame = u64::from_le_bytes(meta.try_into().unwrap());
                let (_, wram) = reader.read_section_bytes("WRAM")?;
                self.wram.copy_from_slice(wram);
                let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
                self.main_ram.copy_from_slice(main_ram);
                self.dirty.clear();
                Ok(())
            }
            fn take_dirty_pages(&mut self, out: &mut [u64]) {
                self.dirty.take_into(out);
            }
            fn sync_cheats(&mut self, _: &CheatTable) {}
            fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
                Ok(())
            }
        }

        let mut fb = OwnedFramebuffer::new_single(512, 242);
        let mut audio = NullAudioSink::new();

        // Part 1: HuCard / SuperGrafx 1-frame stride (32 KiB RAM, 8 x 4 KiB pages).
        let mut hucard = MockPceMachine::new(32 * 1024);
        let mut rewind_hc = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 1,
            max_bytes: 4 * 1024 * 1024,
            schema_version: 1,
        });
        rewind_hc
            .record_machine_frame(&mut hucard, 0, InputFrame::neutral())
            .unwrap();
        let mut hc_history = vec![hucard.snapshot()];
        for f in 1..=12u64 {
            let mut input = InputFrame::neutral();
            if f.is_multiple_of(2) {
                input.set_button(0, button_bits::A | button_bits::START, true);
                input.set_button(3, button_bits::B, true);
            }
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            hucard.run_frame(&mut ctx).unwrap();
            rewind_hc
                .record_machine_frame(&mut hucard, f, input)
                .unwrap();
            hc_history.push(hucard.snapshot());
        }
        assert_eq!(rewind_hc.stats().stride, 1);
        for expected in (0..12usize).rev() {
            let landed = rewind_hc.rewind_one_frame(&mut hucard, &mut fb).unwrap();
            assert_eq!(landed, expected as u64);
            assert_eq!(hucard.snapshot(), hc_history[expected]);
        }

        // Part 2: 2 MiB Arcade Card adaptive 4-frame stride (512 x 4 KiB dirty-tracked pages).
        const ARCADE_RAM_BYTES: usize = 2 * 1024 * 1024;
        let mut arcade = MockPceMachine::new(ARCADE_RAM_BYTES);
        let mut rewind_ac = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 4,
            max_bytes: DEFAULT_REWIND_MAX_BYTES,
            schema_version: 1,
        });
        rewind_ac
            .record_machine_frame(&mut arcade, 0, InputFrame::neutral())
            .unwrap();
        let mut ac_history = vec![arcade.snapshot()];
        for f in 1..=18u64 {
            let mut input = InputFrame::neutral();
            if f.is_multiple_of(3) {
                input.set_button(0, button_bits::A | button_bits::X, true);
            }
            if f.is_multiple_of(5) {
                input.set_button(2, button_bits::RIGHT | button_bits::Y, true);
            }
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            arcade.run_frame(&mut ctx).unwrap();
            rewind_ac
                .record_machine_frame(&mut arcade, f, input)
                .unwrap();
            ac_history.push(arcade.snapshot());
        }

        // Every non-base keyframe must use SparseDirtyXorLz4 on the 2 MiB MAIN_RAM region.
        assert_eq!(rewind_ac.stats().stride, 4);
        assert_eq!(rewind_ac.stats().keyframes_stored, 5); // frames 0, 4, 8, 12, 16
        for slot in rewind_ac.keyframes.iter().skip(1) {
            match &slot.delta_to_prev {
                ReverseDelta::SparseDirtyXorLz4 {
                    dirty_region_len,
                    page_indices,
                    ..
                } => {
                    assert_eq!(*dirty_region_len, ARCADE_RAM_BYTES);
                    assert!(
                        !page_indices.is_empty() && page_indices.len() <= 8,
                        "expected <= 8 dirty pages per 4-frame window, got {}",
                        page_indices.len()
                    );
                }
                other => panic!("expected SparseDirtyXorLz4 for 2 MiB Arcade Card, got {other:?}"),
            }
        }
        // Total memory stays near a single 2 MiB tip + tiny sparse deltas (well below 4 MiB).
        assert!(
            rewind_ac.memory_usage_bytes() < 3 * 1024 * 1024,
            "sparse 2 MiB Arcade Card rewind used {} bytes",
            rewind_ac.memory_usage_bytes()
        );

        // Rewind to frame 11 (mid-stride), resume forward for 3 frames, then rewind all the way to 0.
        for expected in (11..18usize).rev() {
            let landed = rewind_ac.rewind_one_frame(&mut arcade, &mut fb).unwrap();
            assert_eq!(landed, expected as u64);
            assert_eq!(arcade.snapshot(), ac_history[expected]);
        }
        let mut branch_history = ac_history[..=11].to_vec();
        for f in 12..=14u64 {
            let mut input = InputFrame::neutral();
            input.set_button(1, button_bits::B | button_bits::START, true);
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            arcade.run_frame(&mut ctx).unwrap();
            rewind_ac
                .record_machine_frame(&mut arcade, f, input)
                .unwrap();
            branch_history.push(arcade.snapshot());
        }
        for expected in (0..14usize).rev() {
            let landed = rewind_ac.rewind_one_frame(&mut arcade, &mut fb).unwrap();
            assert_eq!(landed, expected as u64);
            assert_eq!(arcade.snapshot(), branch_history[expected]);
        }
    }

    #[test]
    fn stride_1_rewind_refreshes_2d_framebuffer_to_target_frame() {
        use wasmulator_core_api::{InterlaceField, PixelFormat};

        struct PixelFrameMachine {
            frame: u64,
        }

        impl Machine for PixelFrameMachine {
            fn descriptor(&self) -> &'static SystemDescriptor {
                &TEST_DESC
            }
            fn reset(&mut self, _: ResetKind) {
                self.frame = 0;
            }
            fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
                self.frame += 1;
                if ctx.present_video {
                    if let Some(surface) = ctx.video.surface_mut(0, 4, 4, PixelFormat::Rgba8888) {
                        surface.pixels.fill((self.frame & 0xFF) as u8);
                    }
                    ctx.video
                        .present(0, 4, 4, PixelFormat::Rgba8888, InterlaceField::Progressive);
                }
                Ok(FrameStats {
                    frame_number: self.frame,
                    video_updated: ctx.present_video,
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
                writer.write_section_bytes("F", 1, &self.frame.to_le_bytes())?;
                Ok(())
            }
            fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
                let (_, raw) = reader.read_section_bytes("F")?;
                self.frame = u64::from_le_bytes(raw.try_into().unwrap());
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

        let mut machine = PixelFrameMachine { frame: 0 };
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 1,
            max_bytes: 1024 * 1024,
            schema_version: 1,
        });
        let mut fb = OwnedFramebuffer::new_single(4, 4);
        let mut audio = NullAudioSink::new();

        for f in 1..=20u64 {
            let input = InputFrame::neutral();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            machine.run_frame(&mut ctx).unwrap();
            rewind.record_machine_frame(&mut machine, f, input).unwrap();
        }
        assert_eq!(fb.buffer(0).unwrap()[0], 20);

        // Rewind 5 frames (20 -> 15): framebuffer must refresh to frame 15, NOT stay stale on 20!
        let landed = rewind.rewind_frames(5, &mut machine, &mut fb).unwrap();
        assert_eq!(landed, 15);
        assert_eq!(machine.frame, 15);
        assert_eq!(
            fb.buffer(0).unwrap()[0],
            15,
            "stride-1 rewind_frames must refresh VideoSink framebuffer to target frame 15"
        );
        assert!(fb.meta(0).unwrap().presented);

        // Step backward 1 more frame (15 -> 14): framebuffer updates to frame 14 cleanly.
        let landed2 = rewind.rewind_one_frame(&mut machine, &mut fb).unwrap();
        assert_eq!(landed2, 14);
        assert_eq!(fb.buffer(0).unwrap()[0], 14);
    }

    #[test]
    fn x68k_2mib_to_12mib_adaptive_stride_4_to_6_dirty_page_rewind() {
        static X68K_DESC: SystemDescriptor = SystemDescriptor {
            id: SystemId::X68k,
            display_name: "MOCK-X68K",
            native_fps_num: 5545,
            native_fps_den: 100,
            displays: &[],
            input_ports: &[],
            media_slots: &[],
            firmware_slots: &[],
            supports_gpu_3d: false,
            supports_save_state: true,
            default_rewind_stride: 4,
        };

        struct MockX68kMachine {
            frame: u64,
            sram: [u8; 16 * 1024],
            main_ram: Vec<u8>,
            dirty: DirtyPageBitset,
        }

        impl MockX68kMachine {
            fn new(ram_bytes: usize) -> Self {
                let mut main_ram = vec![0u8; ram_bytes];
                // Incompressible pseudo-random RAM so full snapshots would exceed budget quickly.
                let mut lcg = 0x5836_384B_0001_2345u64;
                for chunk in main_ram.chunks_exact_mut(8) {
                    lcg = lcg
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    chunk.copy_from_slice(&lcg.to_le_bytes());
                }
                let pages = ram_bytes.div_ceil(PAGE_SIZE);
                Self {
                    frame: 0,
                    sram: [0u8; 16 * 1024],
                    main_ram,
                    dirty: DirtyPageBitset::new(pages),
                }
            }

            fn fingerprint(&self) -> (u64, u32, u32) {
                (
                    self.frame,
                    crate::hash::crc32c(&self.sram),
                    crate::hash::crc32c(&self.main_ram),
                )
            }
        }

        impl Machine for MockX68kMachine {
            fn descriptor(&self) -> &'static SystemDescriptor {
                &X68K_DESC
            }
            fn reset(&mut self, _: ResetKind) {
                self.frame = 0;
                self.sram.fill(0);
                self.main_ram.fill(0);
                self.dirty.mark_all_dirty();
            }
            fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
                self.frame += 1;
                let mix = (ctx.input.pad_buttons[0]
                    ^ ctx.input.pad_buttons[1].rotate_left(5)
                    ^ (ctx.input.keyboard_matrix[0] as u32)
                    ^ ((ctx.input.pointer_x as u16 as u32) << 8)) as u64;
                let sram_idx = ((self.frame * 19 + mix) as usize) % self.sram.len();
                self.sram[sram_idx] =
                    self.sram[sram_idx].wrapping_add(((self.frame ^ mix) | 1) as u8);

                let num_pages = self.main_ram.len() / PAGE_SIZE;
                for salt in [11u64, 37u64, 73u64] {
                    let page =
                        ((self.frame.wrapping_mul(salt).wrapping_add(mix)) as usize) % num_pages;
                    let off = page * PAGE_SIZE + ((self.frame as usize * 23) % PAGE_SIZE);
                    self.main_ram[off] = self.main_ram[off].wrapping_add(((salt ^ mix) | 1) as u8);
                    self.dirty.mark_dirty(page);
                }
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
                writer.write_section_bytes("META", 1, &self.frame.to_le_bytes())?;
                writer.write_section_bytes("SRAM", 1, &self.sram)?;
                writer.write_section_bytes("MAIN_RAM", 1, &self.main_ram)?;
                Ok(())
            }
            fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
                reader.expect_system(SystemId::X68k, 1)?;
                let (_, meta) = reader.read_section_bytes("META")?;
                self.frame = u64::from_le_bytes(meta.try_into().unwrap());
                let (_, sram) = reader.read_section_bytes("SRAM")?;
                self.sram.copy_from_slice(sram);
                let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
                self.main_ram.copy_from_slice(main_ram);
                self.dirty.clear();
                Ok(())
            }
            fn take_dirty_pages(&mut self, out: &mut [u64]) {
                self.dirty.take_into(out);
            }
            fn sync_cheats(&mut self, _: &CheatTable) {}
            fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
                Ok(())
            }
        }

        let mut fb = OwnedFramebuffer::new_single(512, 512);
        let mut audio = NullAudioSink::new();

        // Exercise both X68000 Ace (2 MiB, stride 4) and X68030 (12 MiB, stride 6) within 64 MiB cap.
        for (ram_bytes, stride, total_frames) in [
            (2 * 1024 * 1024usize, 4u8, 16u64),
            (12 * 1024 * 1024usize, 6u8, 18u64),
        ] {
            let mut machine = MockX68kMachine::new(ram_bytes);
            let mut rewind = RewindBuffer::new(RewindConfig {
                enabled: true,
                stride,
                max_bytes: DEFAULT_REWIND_MAX_BYTES,
                schema_version: 1,
            });
            rewind
                .record_machine_frame(&mut machine, 0, InputFrame::neutral())
                .unwrap();
            let mut history = vec![machine.fingerprint()];

            for f in 1..=total_frames {
                let mut input = InputFrame::neutral();
                if f.is_multiple_of(3) {
                    input.set_button(0, button_bits::A | button_bits::RIGHT, true);
                    input.keyboard_matrix[0] = (f & 0xFF) as u8;
                }
                if f.is_multiple_of(5) {
                    input.pointer_x = f as i16;
                }
                let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
                machine.run_frame(&mut ctx).unwrap();
                rewind.record_machine_frame(&mut machine, f, input).unwrap();
                history.push(machine.fingerprint());
            }

            assert_eq!(rewind.stats().stride, stride);
            assert!(
                rewind.memory_usage_bytes() <= DEFAULT_REWIND_MAX_BYTES,
                "X68k {ram_bytes}B rewind exceeded 64 MiB cap: {} bytes",
                rewind.memory_usage_bytes()
            );
            // Verify every non-base keyframe used SparseDirtyXorLz4 on the 2-12 MiB MAIN_RAM.
            assert!(rewind.keyframes.len() >= 4);
            for slot in rewind.keyframes.iter().skip(1) {
                match &slot.delta_to_prev {
                    ReverseDelta::SparseDirtyXorLz4 {
                        dirty_region_len,
                        page_indices,
                        ..
                    } => {
                        assert_eq!(*dirty_region_len, ram_bytes);
                        assert!(
                            !page_indices.is_empty() && page_indices.len() <= (stride as usize) * 3,
                            "unexpected dirty page count {}",
                            page_indices.len()
                        );
                    }
                    other => {
                        panic!("expected SparseDirtyXorLz4 for X68k {ram_bytes}B, got {other:?}")
                    }
                }
            }

            // Rewind frame-by-frame back to 0 and verify exact state reconstruction at every frame.
            for expected in (0..total_frames as usize).rev() {
                let landed = rewind.rewind_one_frame(&mut machine, &mut fb).unwrap();
                assert_eq!(landed, expected as u64);
                assert_eq!(machine.fingerprint(), history[expected]);
            }
        }
    }
}
