// SPDX-License-Identifier: MIT
//! Complete clean-room Fujitsu FM Towns system engine (`wasmulator-fmtowns`,
//! `SystemId::FmTowns = 24`):
//! - **CPU & Chipset**: Reused `wasmulator-cpu-x86` (`FmTowns16` 16 MHz 2–6 MiB, `FmTowns20`
//!   20 MHz 2–10 MiB, `FmTowns33` 33 MHz + 80387 x87 FPU 2–32 MiB; Stage 1 IR + opt-in
//!   Stage 2A `jit-wasm` defaulting `use_wasm_jit = false` + Stage 2B Cranelift `native-jit`),
//!   full 32-bit flat/segmented PM, paging, `$8000_0000+` physical VRAM/Sprite/ROM/PCM/CMOS
//!   windows, dual i8259A PIC, dual i8253 PIT, uPD71071 4-ch 16-bit DMAC, Ricoh RF5C01 RTC,
//!   and 8 KiB battery-backed CMOS RAM.
//! - **Dual-Layer Towns CRTC & 1024-Sprite Engine**: `512 KiB` VRAM, independent Page 0 & Page 1
//!   scroll, `1×..=16×` integer zoom, 16 / 256 / 32,768-color (GRB555) modes, layer priority &
//!   transparency keying, up to `640×480`, HSYNC/VSYNC raster compare IRQs, optional `off` /
//!   `15khz` / `31khz` scanlines, and `128 KiB` Sprite RAM (`1,024` 16×16 sprites, double-buffered).
//! - **Audio**: Reused `wasmulator-sound-rf5c68` (`Rf5c68Variant::Rf5c68`, 8-ch 8-bit sign-magnitude
//!   PCM w/ 64 KiB Wave RAM), `wasmulator-sound-opn` (`OpnVariant::Ym2612`, 6-ch FM + Timer IRQ),
//!   PIT Ch1 beeper, and `cdrom-drive` Red Book CD-DA -> 48 kHz 16-tap+ SIMD Sinc `DrcResampler`.
//! - **Storage & Clean-Room HLE Towns BIOS**: Slot `0` CD-ROM (`.cue`/`.bin`/`.chd`/`.iso`),
//!   Slots `1`/`2` FDD0/FDD1 (`.bin`/`.d88`/`.fdi` via `Upd765::mount_pc_disk`), Slot `3` SCSI HDD0
//!   (`.hdi`/`.hd0` via `CowBlockStorage` `WCOV` v1), Slot `4` 8 KiB CMOS RAM, optional BYO firmware
//!   (`fmtowns-sys`, `fmtowns-dos`, `fmtowns-f20`, `fmtowns-fnt`), clean-room HLE Towns BIOS +
//!   embedded `wasmulator-jis-font`, and locked [`WasmulatorFmTowns`] Hybrid WASM ABI.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod chipset;
pub mod cow;
pub mod debug;
pub mod hle_bios;
pub mod machine;
pub mod profile;
pub mod smoke_rom;
pub mod storage;
pub mod video;

#[cfg(feature = "wasm")]
pub mod wasm_api;

pub use audio::{
    FmTownsAudio, FmTownsAudioState, CDDA_RATE_HZ, FMTOWNS_NATIVE_AUDIO_RATE_HZ,
    FMTOWNS_YM2612_CLOCK_HZ,
};
pub use bus::{FmTownsBus, FmTownsBusState, DIRTY_PAGE_WORDS, RAM_CHUNK_BYTES, RAM_TOUCHED_WORDS};
pub use chipset::{
    irq, DualPic, FmTownsChipset, FmTownsGameport, FmTownsKeyboard, Pic8259, Pit8253, PitChannel,
    RtcRf5c01, Upd71071Channel, Upd71071Dmac, FMTOWNS_PIT_CLOCK_HZ,
};
pub use cow::{
    CowBlockStorage, CowOverlayStats, COW_BLOCK_SIZE, WCOV_ENTRY_HEADER_BYTES, WCOV_HEADER_BYTES,
    WCOV_MAGIC, WCOV_VERSION,
};
pub use debug::FMTOWNS_MEMORY_REGIONS;
pub use hle_bios::{
    build_hle_bios_rom, handle_hle_int, handle_hle_trap, init_hle_bios_and_boot,
    install_32bit_smoke_program, stub_off, HLE_BIOS_SEG, HLE_SYS_ROM_BYTES,
};
pub use machine::{FmTownsMachine, FMTOWNS_SCHEMA_VERSION};
pub use profile::{
    firmware_ids, firmware_sizes, media_slots, FmTownsConfig, FmTownsProfile, FmTownsScanlineMode,
    FMTOWNS_CMOS_BYTES, FMTOWNS_DEFAULT_RAM_MB, FMTOWNS_DESCRIPTOR, FMTOWNS_DESCRIPTOR_16,
    FMTOWNS_DESCRIPTOR_20, FMTOWNS_FPS_DEN, FMTOWNS_FPS_NUM, FMTOWNS_MAX_HEIGHT, FMTOWNS_MAX_WIDTH,
    FMTOWNS_PAD_BITMASK, FMTOWNS_RAM_MAX_MB, FMTOWNS_RAM_MIN_MB, FMTOWNS_TOTAL_LINES_15K,
    FMTOWNS_TOTAL_LINES_31K,
};
pub use smoke_rom::{
    build_synthetic_cdrom_iso, build_synthetic_cue_and_bin, build_synthetic_floppy_bin,
    build_synthetic_scsi_hdi, build_synthetic_smoke_program, scenario_for_config, smoke_addrs,
    FmTownsSmokeScenario, SMOKE_CODE_BASE, SMOKE_GDT_BASE, SMOKE_IDT_BASE, SMOKE_STACK_TOP,
};
pub use storage::{
    probe_scsi_hdd_geometry, FmTownsStorage, FmTownsStorageState, ScsiHddGeometry, ScsiPhase,
    TownsCdc, TownsCdcSnapshot, TownsScsi, TownsScsiSnapshot,
};
pub use video::{
    grb555_to_rgba, pack_grb555, vram_1layer_to_2layer_offset, FmTownsVideo, FmTownsVideoState,
    PageDepth, CVRAM_BYTES, MAX_FB_BYTES, MAX_SPRITES, SPRITE_RAM_BYTES, VRAM_BYTES,
    VRAM_PAGE_BYTES,
};

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorFmTowns;
#[cfg(feature = "jit-wasm")]
pub use wasmulator_cpu_x86::WasmJitExecutor;
#[cfg(feature = "native-jit")]
pub use wasmulator_cpu_x86::{NativeJitExecutor, X86NativeJitBackend, X86NativeJitStats};
