// SPDX-License-Identifier: MIT
//! Complete clean-room Capcom CPS-1 / CPS-2 arcade system engine (`wasmulator-cps`,
//! `SystemId::Cps = 19`):
//! - **Strict Clean-Room Policy**: `#![no_std]` (+ `alloc`), `#![forbid(unsafe_code)]`, zero
//!   `dyn` in hot loops, **STRICTLY ZERO** Kabuki Z80 decryption keys, **ZERO** CPS-2 XOR /
//!   Phoenix encryption keys, and **ZERO** proprietary QSound DSP ROMs.
//! - [`profile`]: Hardware profiles (`Cps1` 10 MHz, `Cps1Qsound` 12 MHz, `Cps2` 16 MHz),
//!   `59.6374 Hz` raster timing, optional `90°`/`270°` TATE rotation (`384×224` ↔ `224×384`),
//!   exact locked 2P/4P button bits (`0..13`), and [`CPS_DESCRIPTOR`].
//! - [`media`]: Unencrypted `.cps`/`.cps1`/`.cps2`/`CPSQ` container & tagged chunk loader,
//!   uncompressed PKZIP STORE bundle parser, raw 68000 ROM loader, authentic 4bpp planar GFX
//!   decoder, CoW ROM cheat overlay, and strict [`wasmulator_core_api::CoreError::EncryptedMediaUnsupported`]
//!   rejection for encrypted headers or key/DSP archives.
//! - [`ppu`]: CPS-A / CPS-B & CPS-2 PPU (Scroll 1 `8×8`, Scroll 2 `16×16` + per-scanline Rowscroll,
//!   Scroll 3 `32×32`, `256`/`1024` grouped Objects, dual CPS-1 Starfields, CPS-B layer-order &
//!   4-bit Priority Masks, CPS-2 8-level per-sprite/per-layer priority, `6×32×16` RGB444 + 4-bit
//!   brightness palettes, CPS-2 dual programmable Scanline Raster IRQs, and TATE output rotation).
//! - [`audio`] & [`qsound`]: CPS-1 Yamaha YM2151 OPM + OKI MSM6295 (`OkiPin7::High` = `/132`),
//!   and 100% clean-room HLE QSound DSP (`16-ch PCM + 3-ch ADPCM + 33-pos spatial panning + echo`)
//!   resampled to 48 kHz stereo via `DrcResampler`.
//! - [`eeprom`] & [`input`]: Clean-room 93C46 Serial Microwire EEPROM (`128` bytes) + `8 KiB`
//!   Board NVRAM persistence, and 2P/4P arcade inputs with exact TATE D-pad rotation.
//! - [`bus`], [`machine`], [`debug`], [`smoke_rom`], [`wasm_api`]: Full [`wasmulator_core_api::Machine`],
//!   dual-CPU [`wasmulator_core_api::DebugInspector`], built-in clean-room smoke ROM, and
//!   [`WasmulatorCps`] Hybrid WASM ABI export.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod audio;
pub mod bus;
pub mod debug;
pub mod eeprom;
pub mod input;
pub mod machine;
pub mod media;
pub mod ppu;
pub mod profile;
pub mod qsound;
pub mod smoke_rom;

#[cfg(feature = "wasm")]
pub mod wasm_api;

#[cfg(test)]
mod tests;

pub use audio::{CpsAudio, CpsAudioSaveState, CPS1_OPM_SAMPLE_RATE_HZ};
pub use bus::{
    CpsBus, Z80BusView, Z80PeekBus, CPS_MAIN_RAM_PAGES, CPS_MAIN_RAM_TRACKED_BYTES,
    CPS_QSOUND_RAM_BYTES, CPS_WRAM_BYTES, CPS_Z80_RAM_BYTES, DIRTY_PAGE_GFX_BASE,
    DIRTY_PAGE_OBJ_BASE, DIRTY_PAGE_WRAM_BASE,
};
pub use debug::CPS_MEMORY_REGIONS;
pub use eeprom::{
    CpsEeprom93C46, CpsEepromSaveState, CPS_BOARD_NVRAM_BYTES, CPS_EEPROM_BYTES, CPS_EEPROM_WORDS,
};
pub use input::{rotate_cps_dpad_bits, CpsInput, CpsInputSaveState};
pub use machine::{CpsMachine, CPS_SCHEMA_VERSION};
pub use media::{
    build_cps_container, classify_cps_bundle_entry, decode_cps_gfx_planar_in_place,
    encode_cps_planar_span, interleave_gfx_64_byte, interleave_gfx_64_word,
    interleave_m68k_even_odd, normalize_cps_m68k_endianness, unshuffle_cps2_gfx,
    unshuffle_u64_slice, CpsBundlePartKind, CpsMediaSourceKind, CpsRomMetadata, CpsRomSet,
    CPS2_GFX_UNSHUFFLE_BANK_BYTES, CPS_CONTAINER_HEADER_LEN, CPS_FLAG_ENCRYPTED,
    CPS_FLAG_GFX_PREPACKED, CPS_FLAG_NO_BYTESWAP, MAGIC_CPS1, MAGIC_CPS2, MAGIC_CPSQ,
};
pub use ppu::{
    cps_color_to_rgba_u32, CpsBLayout, CpsLayerMask, CpsPpu, CpsPpuSaveState,
    CPS1_OBJ_SNAPSHOT_BYTES, CPS2_OBJ_BANK_BYTES, CPS2_OBJ_RAM_TOTAL_BYTES, CPS_GFX_RAM_BYTES,
    CPS_PALETTE_ENTRIES, CPS_PALETTE_PAGES,
};
pub use profile::{
    cps_button_bits, media_slots, CpsBoardProfile, CpsConfig, CpsEffectiveBoard, CpsRegion,
    CpsRotation, CPS1_M68K_CLOCK_HZ, CPS1_M68K_CYCLES_PER_LINE, CPS1_OKI_CLOCK_HZ,
    CPS1_QSOUND_M68K_CLOCK_HZ, CPS1_QSOUND_M68K_CYCLES_PER_LINE, CPS1_Z80_CLOCK_HZ,
    CPS2_M68K_CLOCK_HZ, CPS2_M68K_CYCLES_PER_LINE, CPS_ACTIVE_LINES, CPS_DESCRIPTOR,
    CPS_DISPLAY_HEIGHT, CPS_DISPLAY_MAX_HEIGHT, CPS_DISPLAY_MAX_WIDTH, CPS_DISPLAY_WIDTH,
    CPS_FIRST_ACTIVE_LINE, CPS_FPS_DEN, CPS_FPS_NUM, CPS_LINES_PER_FRAME, CPS_QSOUND_Z80_CLOCK_HZ,
    CPS_QSOUND_Z80_CYCLES_PER_LINE, CPS_TATE_DESCRIPTOR, CPS_TATE_DISPLAY_HEIGHT,
    CPS_TATE_DISPLAY_WIDTH, CPS_VBLANK_LINE,
};
pub use qsound::{
    QSoundAdpcmChannel, QSoundDsp, QSoundPcmChannel, QSoundSnapshot, QSOUND_ADPCM_CHANNELS,
    QSOUND_ECHO_BUF_LEN, QSOUND_ECHO_DELAY_BASE_OFFSET, QSOUND_PAN_POSITIONS, QSOUND_PCM_CHANNELS,
    QSOUND_SAMPLE_RATE_HZ, QSOUND_STATUS_READY,
};
pub use smoke_rom::{build_synthetic_smoke_rom, build_synthetic_smoke_rom_for_board, smoke_addrs};

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorCps;
