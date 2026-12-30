// SPDX-License-Identifier: MIT
//! Fixed linear-memory hot buffer descriptors and `memory_epoch` growth tracking.

use serde::{Deserialize, Serialize};

/// Pointer and capacity descriptor for all pre-allocated linear-memory hot buffers.
///
/// The Web Worker queries this layout once at initialization and re-queries whenever
/// `memory_epoch` increments (indicating WASM linear `memory.grow` or buffer relocation).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotBufferLayout {
    pub memory_epoch: u32,
    pub input_ptr: u32,
    pub input_len: u32,
    pub video0_ptr: u32,
    pub video0_capacity_bytes: u32,
    pub video1_ptr: u32,
    pub video1_capacity_bytes: u32,
    pub audio_ptr: u32,
    pub audio_capacity_samples: u32,
    pub gpu_cmd_ptr: u32,
    pub gpu_cmd_capacity_bytes: u32,
    pub block_io_ptr: u32,
    pub block_io_capacity_bytes: u32,
}

/// Scalar metadata captured after each `run_frame()` invocation without JS heap allocation.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameRunSummary {
    pub frame_number: u64,
    pub cycles_executed: u64,
    pub instructions_executed: u64,
    pub audio_frames_produced: u32,
    pub audio_samples_written: u32,
    pub gpu_command_bytes: u32,
    pub video0_width: u16,
    pub video0_height: u16,
    pub video0_format: u8,
    pub video0_field: u8,
    pub video0_updated: bool,
    pub video1_width: u16,
    pub video1_height: u16,
    pub video1_format: u8,
    pub video1_field: u8,
    pub video1_updated: bool,
    pub persistent_dirty: bool,
    pub memory_epoch: u32,
    /// Per-port haptic rumble motor intensities (`[low_motor, high_motor]` in `0..=255` for ports `0..4`).
    #[serde(default)]
    pub rumble: [[u8; 2]; 4],
}

/// Snapshot of tracked buffer pointer addresses used to detect relocations and memory growth.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TrackedPointers {
    pub input: usize,
    pub video0: usize,
    pub video1: usize,
    pub audio: usize,
    pub gpu_cmd: usize,
    pub block_io: usize,
}

/// Tracks WebAssembly linear memory page count (`memory.size`) and hot buffer pointer stability.
///
/// Whenever `memory.grow` occurs on `wasm32` (detaching existing JS `ArrayBuffer` views) OR any
/// hot buffer reallocates to a new address, `epoch` increments monotonically so the Web Worker
/// refreshes its `Uint8Array` / `Float32Array` views safely.
#[derive(Copy, Clone, Debug)]
pub struct MemoryEpochTracker {
    epoch: u32,
    last_wasm_pages: usize,
    last_ptrs: TrackedPointers,
}

impl MemoryEpochTracker {
    pub fn new(initial_ptrs: TrackedPointers) -> Self {
        Self {
            epoch: 1,
            last_wasm_pages: current_wasm_memory_pages(),
            last_ptrs: initial_ptrs,
        }
    }

    #[inline]
    pub const fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Checks whether linear memory grew or any tracked pointer changed; bumps `epoch` if so.
    #[inline]
    pub fn refresh(&mut self, ptrs: TrackedPointers) -> u32 {
        let pages = current_wasm_memory_pages();
        if pages != self.last_wasm_pages || ptrs != self.last_ptrs {
            self.last_wasm_pages = pages;
            self.last_ptrs = ptrs;
            self.epoch = self.epoch.wrapping_add(1).max(1);
        }
        self.epoch
    }

    /// Explicitly increments the epoch (e.g. after media mount/reset or in native tests).
    #[inline]
    pub fn bump(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1).max(1);
        self.epoch
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn current_wasm_memory_pages() -> usize {
    core::arch::wasm32::memory_size(0)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn current_wasm_memory_pages() -> usize {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_tracker_bumps_on_pointer_change() {
        let p0 = TrackedPointers {
            input: 100,
            video0: 200,
            ..TrackedPointers::default()
        };
        let mut tracker = MemoryEpochTracker::new(p0);
        assert_eq!(tracker.epoch(), 1);
        assert_eq!(tracker.refresh(p0), 1);

        let p1 = TrackedPointers {
            input: 100,
            video0: 400,
            ..TrackedPointers::default()
        };
        assert_eq!(tracker.refresh(p1), 2);
        assert_eq!(tracker.refresh(p1), 2);
    }
}
