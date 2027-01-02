// SPDX-License-Identifier: MIT
//! Clean-room Commodore Amiga 500 (OCS/ECS MC68000) & Amiga 1200 (AGA MC68020) system engine
//! (`SystemId::Amiga = 26`) for `wasmulator`.
//!
//! - `#![forbid(unsafe_code)]`, zero `dyn` in hot execution loops, 100% clean-room MIT, zero
//!   proprietary Kickstart ROM bytes.
//! - Reuses `wasmulator-cpu-m68k` (`CpuM68k020Core::{Mc68000, Mc68020}`) and
//!   `wasmulator-runtime::{CowBlockStorage, DrcResampler}`.

#![forbid(unsafe_code)]

pub mod audio;
pub mod blitter;
pub mod bus;
pub mod cia;
pub mod copper;
pub mod cow;
pub mod debug;
pub mod hle_kickstart;
pub mod input;
pub mod machine;
pub mod profile;
pub mod smoke_rom;
pub mod storage;
pub mod video;

#[cfg(feature = "wasm")]
pub mod wasm_api;

pub use cow::CowOverlayStats;
pub use debug::AMIGA_MEMORY_REGIONS;
pub use hle_kickstart::{compute_amiga_bootblock_checksum, verify_amiga_bootblock_checksum};
pub use machine::{AmigaMachine, AMIGA_SCHEMA_VERSION};
pub use profile::{
    firmware_ids, media_slots, AmigaAudioFilterMode, AmigaConfig, AmigaDeinterlaceMode, AmigaModel,
    AmigaRegion, AMIGA_A1200_NTSC_DESCRIPTOR, AMIGA_A1200_PAL_DESCRIPTOR,
    AMIGA_A500_NTSC_DESCRIPTOR, AMIGA_A500_PAL_DESCRIPTOR, AMIGA_ADF_DD_BYTES, AMIGA_ADF_HD_BYTES,
    AMIGA_DISPLAY_HEIGHT, AMIGA_DISPLAY_MAX_HEIGHT, AMIGA_DISPLAY_MAX_WIDTH,
    AMIGA_DISPLAY_NTSC_HEIGHT, AMIGA_DISPLAY_WIDTH, AMIGA_KICKSTART_256K, AMIGA_KICKSTART_512K,
};
pub use smoke_rom::{
    build_data_adf, build_smoke_adf, build_smoke_hdf, smoke_addrs, AmigaSmokeScenario,
};

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorAmiga;
