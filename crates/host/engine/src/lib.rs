// SPDX-License-Identifier: MIT
//! Shared OS native execution engine for wasmulator (`crates/host/engine`).
//!
//! Provides the canonical 23-system native machine factory, Stage 2B Cranelift native
//! JIT wiring, 0-copy OS file-backed [`HostFileBlockStorage`] + 64 KiB LRU caching,
//! lazy-create [`GrowableHostSaveStorage`], and native Rewind ring capacity bounds.
//!
//! Shared cleanly by both `crates/host/server` (`wasmulator-local-server`) and
//! `apps/cli` (`wasmulator-cli`), with zero networking or `wgpu` dependencies.

#![forbid(unsafe_code)]

pub mod error;
pub mod factory;
pub mod storage;

/// Default native host Rewind ring buffer cap in MiB (`256 MiB`).
pub const DEFAULT_REWIND_CAP_MB: u32 = 256;

/// Minimum configurable native host Rewind ring buffer cap in MiB (`64 MiB`).
pub const MIN_REWIND_CAP_MB: u32 = 64;

/// Maximum configurable native host Rewind ring buffer cap in MiB (`512 MiB`).
pub const MAX_REWIND_CAP_MB: u32 = 512;

pub use error::NativeEngineError;
#[cfg(feature = "sys-nds")]
pub use factory::build_synthetic_nds_rom;
#[cfg(any(feature = "sys-psx", feature = "sys-pce", feature = "sys-saturn"))]
pub use factory::open_cue_track_files;
pub use factory::{
    allocate_framebuffer_for_descriptor, apply_cps_runtime_config, apply_dc_runtime_config,
    apply_n64_runtime_config, apply_neogeo_runtime_config, apply_ngp_runtime_config,
    apply_saturn_runtime_config, apply_sega32x_runtime_config, apply_vb_runtime_config,
    apply_ws_runtime_config, available_system_slugs, available_systems, build_synthetic_nes_rom,
    clear_neogeo_firmware, clear_ngp_firmware, clear_ws_firmware, create_native_machine,
    create_native_machine_with_jit, inspect_cps_runtime_config, inspect_dc_runtime_config,
    inspect_n64_runtime_config, inspect_native_jit_stats, inspect_neogeo_runtime_config,
    inspect_ngp_runtime_config, inspect_saturn_runtime_config, inspect_sega32x_runtime_config,
    inspect_vb_runtime_config, inspect_ws_runtime_config, mount_cue_disc, mount_gdi_disc,
    mount_synthetic_smoke, native_jit_supported, resolve_jit_backend, CpsRuntimeConfigSnapshot,
    CpsRuntimeConfigUpdate, DcRuntimeConfigSnapshot, DcRuntimeConfigUpdate, JitBackendKind,
    LoadSystemParams, N64RuntimeConfigSnapshot, N64RuntimeConfigUpdate, NativeJitRuntimeStats,
    NativeMachine, NeoGeoRuntimeConfigSnapshot, NeoGeoRuntimeConfigUpdate,
    NgpRuntimeConfigSnapshot, NgpRuntimeConfigUpdate, SaturnRuntimeConfigSnapshot,
    SaturnRuntimeConfigUpdate, Sega32xRuntimeConfigSnapshot, Sega32xRuntimeConfigUpdate,
    VbRuntimeConfigSnapshot, VbRuntimeConfigUpdate, WsRuntimeConfigSnapshot, WsRuntimeConfigUpdate,
};
pub use storage::{
    default_save_capacity_for_slot, infer_system_from_extension, open_host_file_lru,
    resolve_media_slot_for_path, GrowableHostSaveStorage, HostFileBlockStorage,
    DEFAULT_HOST_LRU_BLOCKS,
};
