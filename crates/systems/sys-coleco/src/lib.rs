// SPDX-License-Identifier: MIT
//! Complete clean-room ColecoVision system engine (`wasmulator-coleco`, `SystemId::Coleco = 27`):
//! - **100% Reused Tier 1 Silicon**: `wasmulator-cpu-z80` (Z80A @ `3.579545 MHz` NTSC / `3.546893 MHz`
//!   PAL, 1 KiB mirrored Base Work RAM `$6000..=$7FFF`, VDP VBlank -> Z80 NMI, `$80..=$FF` I/O),
//!   `wasmulator-sound-sn76489` (TI SN76489AN 15-bit tapped LFSR on `$E0..=$FF`), and optional
//!   **Super Game Module (SGM)** reusing `wasmulator-sound-psg` (AY-3-8910 on `$50`/`$51`/`$52`)
//!   and `32 KiB` expanded RAM (`$53`/`$7F`), mixed through `wasmulator-runtime`'s 16-tap+ SIMD
//!   windowed-Sinc 48 kHz DRC resampler.
//! - **Scanline / Mid-Line Catch-Up TMS9918A VDP** (`16 KiB` VRAM): Graphics I, Graphics II,
//!   Multicolor (`64×48`), Text Mode (`40×24`), 32 hardware sprites (`8×8`/`16×16`, `1×`/`2×`,
//!   4/line 5th-sprite flag + collision latch + optional no-sprite-limit toggle), authentic
//!   15-color composite palette + optional `288×216` overscan border.
//! - **Cartridges & Persistence**: Standard `8–32 KiB` `.col`/`.rom`, MegaCart bankswitching
//!   (up to `1 MiB` via `$FFC0..=$FFFF`), Activision PCB + I²C serial EEPROM (`24C08` / `24C256`)
//!   and battery-backed 8 KiB Cartridge SRAM (`Slot 1 = SAVE`).
//! - **Clean-Room HLE OS7 BIOS Default + Optional Local BYO BIOS (`coleco-bios`, 8 KiB)**:
//!   Documented `$1F61..=$1FFF` OS7 vector table, original permissive MIT 8×8 bitmap font, sound
//!   table player, controller/keypad poller, timers/RNG, and `$AA55`/`$55AA` cartridge boot handoff.
//!   Zero proprietary BIOS bytes.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod cartridge;
pub mod debug;
pub mod font;
pub mod hle_os7;
pub mod machine;
pub mod profile;
pub mod smoke_rom;
pub mod vdp;

#[cfg(feature = "wasm")]
pub mod wasm_api;

pub use audio::{sn76489_unipolar_mono, ColecoAudio, ColecoAudioState, AUDIO_STEP_CYCLES};
pub use bus::{ColecoBus, ColecoBusState, COLECO_DIRTY_PAGE_COUNT};
pub use cartridge::{
    inspect_coleco_header, BatterySaveSlot, ColecoCartHeader, ColecoCartridge,
    ColecoCartridgeState, ColecoEepromKind, ColecoHeaderKind, ColecoI2cEeprom, ColecoMapperKind,
    COLECO_BANK_BYTES, COLECO_CART_SRAM_BYTES, COLECO_MAX_ROM_BYTES, COLECO_STANDARD_ROM_BYTES,
    EEPROM_24C08_BYTES, EEPROM_24C256_BYTES,
};
pub use debug::COLECO_MEMORY_REGIONS;
pub use font::{
    glyph_for_ascii, write_font_table, CLEAN_ROOM_FONT_8X8, FONT_FIRST_ASCII, FONT_GLYPH_COUNT,
    FONT_TOTAL_BYTES,
};
pub use hle_os7::{
    build_hle_os7_rom, decode_keypad_nibble, maybe_execute_hle_trap, os7_ram, os7_vec, HleOs7Host,
    HleOs7State, Os7SoundChannel, Os7TimerSlot, HLE_NO_CART_IDLE_PC, HLE_TRAP_BASE, HLE_TRAP_BOOT,
    HLE_TRAP_END, HLE_TRAP_VEC_BASE, OS7_FONT_ADDR, OS7_VECTOR_COUNT,
};
pub use machine::{ColecoMachine, COLECO_SCHEMA_VERSION};
pub use profile::{
    coleco_buttons, firmware_ids, media_slots, packed_tms9918a_palette_u32, ColecoBiosMode,
    ColecoConfig, ColecoControllerMode, ColecoRegion, COLECO_ACTIVE_HEIGHT, COLECO_ACTIVE_WIDTH,
    COLECO_BASE_RAM_BYTES, COLECO_BIOS_BYTES, COLECO_DESCRIPTOR, COLECO_DESCRIPTOR_NTSC,
    COLECO_DESCRIPTOR_NTSC_SGM, COLECO_DESCRIPTOR_PAL, COLECO_DESCRIPTOR_PAL_SGM,
    COLECO_MAX_HEIGHT, COLECO_MAX_WIDTH, COLECO_NTSC_CYCLES_PER_FRAME, COLECO_NTSC_FPS_DEN,
    COLECO_NTSC_FPS_NUM, COLECO_NTSC_SCANLINES, COLECO_NTSC_Z80_CLOCK_HZ, COLECO_OVERSCAN_BOTTOM,
    COLECO_OVERSCAN_HEIGHT, COLECO_OVERSCAN_LEFT, COLECO_OVERSCAN_RIGHT, COLECO_OVERSCAN_TOP,
    COLECO_OVERSCAN_WIDTH, COLECO_PAL_CYCLES_PER_FRAME, COLECO_PAL_FPS_DEN, COLECO_PAL_FPS_NUM,
    COLECO_PAL_SCANLINES, COLECO_PAL_Z80_CLOCK_HZ, COLECO_SGM_RAM_BYTES, COLECO_VRAM_BYTES,
    COLECO_Z80_CYCLES_PER_LINE, TMS9918A_PALETTE,
};
pub use smoke_rom::{
    build_smoke_rom, scenario_for_config, smoke_addrs, ColecoSmokeScenario,
};
pub use vdp::{Tms9918a, Tms9918aState, TmsMode, VDP_ACTIVE_PIXELS};

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorColeco;
