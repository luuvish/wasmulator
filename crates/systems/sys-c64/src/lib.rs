// SPDX-License-Identifier: MIT
//! Complete clean-room Commodore 64 system engine (`wasmulator-c64`, `SystemId::C64 = 25`):
//! - **MOS 6510 + PLA + Dual CIA 6526**: Reuses `wasmulator-cpu-6502` (`Cpu6502::new_6510`,
//!   `Bus6502::{on_cycle, rdy_low}`, `step_exact`), 64 KiB Main RAM + `$00`/`$01` I/O port,
//!   full 32-state PLA memory map, and cycle-accurate `CIA1` (`$DC00` -> IRQ) & `CIA2`
//!   (`$DD00` -> NMI) with 16-bit Timers A/B (one-shot/continuous/cascaded), 50/60 Hz BCD TOD
//!   clocks, SDR shift registers, 8×8 keyboard matrix, 2P joysticks (`joy_swap`), and IEC bus.
//! - **Scanline / Badline-Accurate VIC-II (`6569` PAL / `6567R8` NTSC)**: Badline 40-cycle
//!   `BA`/`RDY` stalls, `VC`/`VCBASE`/`RC` counters, idle ghostbytes, all 5 graphics modes,
//!   mid-frame `FLP`/`FLD`/`FLI`/`AFLI` splits, 8 sprites (collisions/multiplexing/expansion),
//!   top/bottom & left/right border opening (`384×272` PAL / `384×242` NTSC / `320×200`), and
//!   mathematical 16-color PAL/NTSC palettes.
//! - **Audio (`sound-sid`)**: Reuses `wasmulator-sound-sid` (`SidModel::{Mos6581, Mos8580}`,
//!   `digi_boost`, `POTX`/`POTY` 1351 mouse & paddles) bridged to 48 kHz 16-tap+ SIMD windowed-Sinc
//!   [`wasmulator_runtime::DrcResampler`].
//! - **Storage, Cartridges, 1541, Tape, `.prg` & Clean-Room HLE**: `.crt` (Standard/Action Replay/
//!   Ocean/Magic Desk/writable EasyFlash AM29F040), writable `.d64`/`.g64` + HLE Fast IEC &
//!   cycle-synced 1541 drive (2nd `Cpu6502` + Dual VIA 6522), `.t64`/`.tap`, instant `.prg`,
//!   clean-room HLE Kernal/BASIC + embedded 8×8 PETSCII font + optional BYO ROM slots.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod cart;
pub mod cia;
pub mod debug;
pub mod hle_kernal;
pub mod machine;
pub mod petscii_font;
pub mod profile;
pub mod smoke_rom;
pub mod storage;
pub mod vic2;

#[cfg(feature = "wasm")]
pub mod wasm_api;

pub use audio::{C64Audio, C64AudioState, C64_SID_INTERMEDIATE_RATE_HZ};
pub use bus::{
    C64Bus, C64BusState, HleKernalIoState, PlaMapping, C64_COLOR_RAM_BYTES, C64_RAM_BYTES,
};
pub use cart::{
    append_chip_packet, hw_type, Am29f040Chip, C64Cartridge, CartridgeState, FlashState,
    CART_BANK_BYTES, CRT_MAGIC, EASYFLASH_BANKS,
};
pub use cia::{evaluate_cia1_ports, icr_bits, reg as cia_reg, Cia6526};
pub use debug::C64_MEMORY_REGIONS;
pub use hle_kernal::{
    build_hle_basic_rom, build_hle_kernal_rom, clear_screen, hle_chrout, hle_trap,
    write_screen_text, BASIC_ROM_BYTES, KERNAL_ROM_BYTES,
};
pub use machine::{C64Machine, C64_SCHEMA_VERSION};
pub use petscii_font::{ascii_to_screen_code, build_clean_room_chargen, CHARGEN_BYTES};
pub use profile::{
    firmware_ids, firmware_sizes, media_slots, sid_model_from_slug, sid_model_slug, C64Config,
    C64Region, C64_ACTIVE_HEIGHT, C64_ACTIVE_WIDTH, C64_DESCRIPTOR, C64_DESCRIPTOR_NTSC_6581,
    C64_DESCRIPTOR_NTSC_8580, C64_DESCRIPTOR_PAL_6581, C64_DESCRIPTOR_PAL_8580, C64_JOY_BITMASK,
    C64_MAX_HEIGHT, C64_MAX_WIDTH, C64_NTSC_BORDERS_HEIGHT, C64_NTSC_BORDERS_WIDTH,
    C64_NTSC_CLOCK_HZ, C64_NTSC_CYCLES_PER_FRAME, C64_NTSC_CYCLES_PER_LINE, C64_NTSC_FPS_DEN,
    C64_NTSC_FPS_NUM, C64_NTSC_LINES_PER_FRAME, C64_PAL_BORDERS_HEIGHT, C64_PAL_BORDERS_WIDTH,
    C64_PAL_CLOCK_HZ, C64_PAL_CYCLES_PER_FRAME, C64_PAL_CYCLES_PER_LINE, C64_PAL_FPS_DEN,
    C64_PAL_FPS_NUM, C64_PAL_LINES_PER_FRAME, C64_RESTORE_MATRIX_COL, C64_RESTORE_MATRIX_ROW,
    C64_SYSTEM_FLAG_RESTORE_NMI,
};
pub use smoke_rom::{
    build_d64_payload_prg, build_smoke_prg, build_synthetic_d64, build_synthetic_easyflash_crt,
    build_synthetic_t64, build_synthetic_tap, scenario_for_config, smoke_addrs, C64SmokeScenario,
    SMOKE_ENTRY_PC,
};
pub use storage::{
    build_clean_room_1541_rom, d64_sector_offset, d64_sectors_per_track, d64_speed_zone, DiskImage,
    Drive1541, Drive1541State, PrgImage, T64Entry, TapeDeck, TapeState, Via6522,
    D64_35_TRACK_BYTES, D64_35_TRACK_ERR_BYTES, D64_40_TRACK_BYTES, DRIVE_1541_CLOCK_HZ,
    DRIVE_1541_ROM_BYTES,
};
pub use vic2::{
    irq_bits as vic_irq_bits, packed_palette_u32, palette_for_region, reg as vic_reg, Vic2,
    Vic2State, PALETTE_NTSC_RGBA, PALETTE_PAL_RGBA, VIC_FB_PIXELS,
};
pub use wasmulator_sound_sid::SidModel;

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorC64;
