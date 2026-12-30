// SPDX-License-Identifier: MIT
//! Hybrid WASM↔JS ABI bridge combining a `wasm-bindgen` control/metadata plane with zero-copy
//! Raw Linear Memory pointer views for hot per-frame channels (`InputFrame`, 2D `VideoSurface`,
//! 48 kHz audio PCM, 3D `GpuCommandBuffer`, and sync `BlockStorage`).

pub mod bridge;
pub mod export_macro;
pub mod host_storage;
pub mod layout;

pub use bridge::{WasmMachineBridge, DEFAULT_AUDIO_RING_FRAMES, DEFAULT_GPU_CMD_CAPACITY};
#[cfg(all(target_arch = "wasm32", feature = "host-block-imports"))]
pub use host_storage::wasm_extern::WasmExternBlockCallbacks;
pub use host_storage::{HostBlockCallbacks, HostBlockStorage};
pub use layout::{FrameRunSummary, HotBufferLayout, MemoryEpochTracker};

// Re-export wasm-bindgen for downstream system crates invoking `export_wasm_machine!`.
pub use wasm_bindgen;
