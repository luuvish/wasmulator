// SPDX-License-Identifier: MIT
//! Shared OS native execution engine for wasmulator (`crates/host/engine`).
//!
//! Provides the canonical 31-system native machine factory, Stage 2B Cranelift native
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
#[cfg(any(
    feature = "sys-psx",
    feature = "sys-pce",
    feature = "sys-saturn",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd"
))]
pub use factory::open_cue_track_files;
pub use factory::{
    allocate_framebuffer_for_descriptor, amiga_cow_stats_json, amiga_media_slot_dirty,
    apply_amiga_runtime_config, apply_atari_runtime_config, apply_c64_runtime_config,
    apply_coleco_runtime_config, apply_cps_runtime_config, apply_dc_runtime_config,
    apply_dos_runtime_config, apply_fmtowns_runtime_config, apply_lynx_runtime_config,
    apply_mcd_runtime_config, apply_n64_runtime_config, apply_neogeo_runtime_config,
    apply_ngp_runtime_config, apply_saturn_runtime_config, apply_sega32x_runtime_config,
    apply_vb_runtime_config, apply_ws_runtime_config, atari_media_slot_dirty,
    available_system_slugs, available_systems, build_synthetic_nes_rom, c64_media_slot_dirty,
    clear_amiga_firmware, clear_atari_firmware, clear_c64_firmware, clear_coleco_firmware,
    clear_dos_firmware, clear_fmtowns_firmware, clear_lynx_firmware, clear_mcd_firmware,
    clear_neogeo_firmware, clear_ngp_firmware, clear_ws_firmware, coleco_media_slot_dirty,
    create_native_machine, create_native_machine_with_jit, dos_cow_stats_json,
    dos_media_slot_dirty, export_amiga_cow_overlay, export_amiga_media_bytes,
    export_atari_media_bytes, export_c64_media_bytes, export_coleco_media_bytes,
    export_dos_cow_overlay, export_dos_media_bytes, export_fmtowns_cow_overlay,
    export_fmtowns_media_bytes, export_lynx_media_bytes, fdd_is_write_protected,
    fmtowns_cow_stats_json, fmtowns_media_slot_dirty, import_amiga_cow_overlay,
    import_dos_cow_overlay, import_fmtowns_cow_overlay, inspect_amiga_runtime_config,
    inspect_atari_runtime_config, inspect_c64_runtime_config, inspect_coleco_runtime_config,
    inspect_cps_runtime_config, inspect_dc_runtime_config, inspect_dos_runtime_config,
    inspect_fmtowns_runtime_config, inspect_lynx_runtime_config, inspect_mcd_runtime_config,
    inspect_n64_runtime_config, inspect_native_jit_stats, inspect_neogeo_runtime_config,
    inspect_ngp_runtime_config, inspect_saturn_runtime_config, inspect_sega32x_runtime_config,
    inspect_vb_runtime_config, inspect_ws_runtime_config, load_staged_cue_manifest,
    lynx_media_slot_dirty, machine_inspector, mount_cue_disc, mount_gdi_disc, mount_m3u_playlist,
    mount_synthetic_smoke, native_jit_supported, resolve_jit_backend, stage_cue_track,
    AmigaRuntimeConfigSnapshot, AmigaRuntimeConfigUpdate, AtariRuntimeConfigSnapshot,
    AtariRuntimeConfigUpdate, C64RuntimeConfigSnapshot, C64RuntimeConfigUpdate,
    ColecoRuntimeConfigSnapshot, ColecoRuntimeConfigUpdate, CpsRuntimeConfigSnapshot,
    CpsRuntimeConfigUpdate, DcRuntimeConfigSnapshot, DcRuntimeConfigUpdate,
    DosRuntimeConfigSnapshot, DosRuntimeConfigUpdate, FmTownsRuntimeConfigSnapshot,
    FmTownsRuntimeConfigUpdate, JitBackendKind, LoadSystemParams, LynxRuntimeConfigSnapshot,
    LynxRuntimeConfigUpdate, M3uDiscSource, McdRuntimeConfigSnapshot, McdRuntimeConfigUpdate,
    N64RuntimeConfigSnapshot, N64RuntimeConfigUpdate, NativeJitRuntimeStats, NativeMachine,
    NeoGeoRuntimeConfigSnapshot, NeoGeoRuntimeConfigUpdate, NgpRuntimeConfigSnapshot,
    NgpRuntimeConfigUpdate, SaturnRuntimeConfigSnapshot, SaturnRuntimeConfigUpdate,
    Sega32xRuntimeConfigSnapshot, Sega32xRuntimeConfigUpdate, VbRuntimeConfigSnapshot,
    VbRuntimeConfigUpdate, WsRuntimeConfigSnapshot, WsRuntimeConfigUpdate,
};
pub use storage::{
    default_save_capacity_for_slot, infer_system_from_extension, open_host_file_lru,
    probe_hdf_is_amiga, probe_phase21_system, resolve_media_slot_for_path, GrowableHostSaveStorage,
    HostFileBlockStorage, COLECO_PROBE_MAX_BYTES, COLECO_PROBE_MIN_BYTES, DEFAULT_HOST_LRU_BLOCKS,
};
