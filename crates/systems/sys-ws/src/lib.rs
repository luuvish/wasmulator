// SPDX-License-Identifier: MIT
//! Complete clean-room Bandai WonderSwan / WonderSwan Color / SwanCrystal system engine
//! (`wasmulator-ws`, `SystemId::Ws = 20`):
//! - **Clean-Room & Safety**: `#![no_std]` (+ `alloc`), `#![forbid(unsafe_code)]`, zero `dyn` in
//!   hot loops, ZERO proprietary boot ROM bytes, ZERO commercial titles or hashes.
//! - [`profile`]: Hardware models (`Auto`/`Mono`/`Color`/`SwanCrystal`), `75.4717 Hz` timing,
//!   dynamic Horizontal (`224×144`) ↔ Vertical TATE (`144×224`, `90°` CCW) rotation, locked 11-bit
//!   dual-D-pad masks & [`rotate_ws_input_bits`], mono LCD palettes, reflective TFT RGB444 color
//!   correction LUT ([`WsColorLut`]), and authoritative [`WS_DESCRIPTOR`] / [`WS_TATE_DESCRIPTOR`].
//! - [`eeprom`]: Clean-room `93LCx6` Serial EEPROM controller (`128 B` / `1 KiB` / `2 KiB`, used
//!   for both Internal SoC `$BA..$BE` and External Cart `$C4..$C8`) + deterministic **Seiko
//!   S-3511A** RTC (`$CA/$CB`).
//! - [`cartridge`]: `.ws`/`.wsc` footer parser, **Bandai 2001** (`$C0..$C3`) & **Bandai 2003**
//!   (`$CE/$CF/$D0..$D5`, up to `64 MiB` ROM) mappers, banked Cart SRAM, CoW ROM cheat overlay,
//!   and auto-growing Slot 1 persistence.
//! - [`ppu`]: Scanline PPU supporting Screen 1 & Screen 2 (`32×32`, scroll, H/V flip, Color
//!   1024-tile bank), 128 Hardware Sprites (up to 32/scanline, priority & Sprite Window), Screen 2
//!   Window, Mono 2bpp planar + 1-frame LCD persistence, Color 2bpp planar / 4bpp planar / 4bpp
//!   packed-pixel (`$60`) + RGB444 palettes at `$FE00..$FFFF`, and dynamic `90°` CCW TATE output.
//! - [`apu`]: 4-Channel `32×4-bit` Wavetable APU (Ch2 Direct PCM Voice, Ch3 Hardware Sweep, Ch4
//!   15-bit LFSR Noise) + Color Hyper Voice Stereo DMA -> 48 kHz SIMD windowed-Sinc `DrcResampler`.
//! - [`bus`], [`machine`], [`debug`], [`smoke_rom`], [`wasm_api`]: NEC V30MZ (`wasmulator-cpu-x86`
//!   without `jit-wasm`), GDMA/SDMA, HBlank/VBlank timers, 8-source prioritized IRQs, Clean-Room
//!   Direct Boot + optional BYO `ws-boot`, [`WsMachine`] (`Machine` + `DebugInspector`), built-in
//!   synthetic V30MZ smoke ROM, and [`WasmulatorWs`] Hybrid WASM ABI export.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod apu;
pub mod bus;
pub mod cartridge;
pub mod debug;
pub mod eeprom;
pub mod machine;
pub mod ppu;
pub mod profile;
pub mod smoke_rom;

#[cfg(feature = "wasm")]
pub mod wasm_api;

#[cfg(test)]
mod tests;

pub use apu::{
    WsApu, WsApuSaveState, WS_APU_CYCLES_PER_SAMPLE, WS_APU_SAMPLE_RATE_HZ, WS_NOISE_TAPS,
};
pub use bus::{irq_bit, WsBus, WsSocSaveState, WS_IRAM_PAGES};
pub use cartridge::{
    WsCartHeader, WsCartSaveState, WsCartridge, WsMapperKind, WS_MAX_ROM_BYTES, WS_MIN_ROM_BYTES,
};
pub use debug::WS_MEMORY_REGIONS;
pub use eeprom::{
    SeikoS3511aRtc, WsEepromController, WsEepromSaveState, WsRtcSaveState, WS_RTC_TAIL_BYTES,
    WS_RTC_TAIL_MAGIC,
};
pub use machine::{WsMachine, WS_SCHEMA_VERSION};
pub use ppu::{WsPpu, WsPpuSaveState, WS_FB_BYTES, WS_MAX_SPRITES_PER_LINE, WS_TOTAL_SPRITES};
pub use profile::{
    firmware_ids, media_slots, rgb444_to_corrected_rgba, rgb444_to_raw_rgba, rotate_ws_input_bits,
    ws_button_bits, WsColorLut, WsConfig, WsEffectiveModel, WsModel, WsMonoPalette, WsOrientation,
    WS_ACTIVE_LINES, WS_BOOT_COLOR_BYTES, WS_BOOT_MONO_BYTES, WS_COLOR_IEEPROM_BYTES,
    WS_COLOR_IRAM_BYTES, WS_CYCLES_PER_FRAME, WS_CYCLES_PER_LINE, WS_DESCRIPTOR, WS_DISPLAY_HEIGHT,
    WS_DISPLAY_MAX_HEIGHT, WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_WIDTH, WS_FPS_DEN, WS_FPS_NUM,
    WS_LINES_PER_FRAME, WS_MASTER_CLOCK_HZ, WS_MONO_IEEPROM_BYTES, WS_MONO_IRAM_BYTES,
    WS_TATE_DESCRIPTOR, WS_TATE_DISPLAY_HEIGHT, WS_TATE_DISPLAY_WIDTH,
};
pub use smoke_rom::{
    build_synthetic_smoke_rom, build_synthetic_smoke_rom_with_options, smoke_addrs,
};

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorWs;
