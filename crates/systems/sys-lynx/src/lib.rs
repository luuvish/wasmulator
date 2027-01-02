// SPDX-License-Identifier: MIT
//! Complete clean-room Atari Lynx (I / II) system engine (`wasmulator-lynx`, `SystemId::Lynx = 29`):
//! - **WDC 65SC02 (Mikey) @ 4.00 MHz**: Reuses 100% Tier 1 `wasmulator-cpu-6502`
//!   (`Cpu6502::new_65sc02`, `Bus6502::{on_cycle, halt_low, on_halt_cycle}`), 64 KiB unified RAM,
//!   `MAPCTL` (`$FFF9`) mapping Suzy (`$FC00`), Mikey (`$FD00`), Boot ROM (`$FE00`), and vectors
//!   (`$FFFA`), plus accurate CPU bus-halt timing while Suzy executes `SPRGO` DMA bursts.
//! - **Suzy Hardware Sprite Engine & Math Unit**: SCB linked-list blitter with arbitrary 8.8
//!   fixed-point scaling, stretching, vertical stretch, and tilting; all 8 sprite types; literal &
//!   RLE-packed bitstreams; 1/2/3/4 bpp pen-index remapping; H/V flip & window clipping; 4-bit
//!   hardware Collision Buffer with per-sprite depository writeback; 16×16→32 signed/unsigned
//!   hardware multiply (+ accumulate) and 32÷16→32 hardware divide.
//! - **Mikey Timers, `160×102` 12-Bit TATE LCD & 4-Ch LFSR/PCM Stereo Audio**: 8× cascadable
//!   timers (`TIM0`–`TIM7`), programmable 50/60/75 Hz refresh, `TIM0` HBlank palette splits
//!   (>16 simultaneous RGB444 colors), dynamic Normal / Left-90 / Right-90 TATE rotation + D-Pad
//!   remapping, LCD color calibration & dot-grid, ComLynx UART single-wire loopback stub, and
//!   4-ch LFSR/PCM audio (Lynx I Mono & Lynx II Stereo `MPAN`/`MSTEREO`) into 48 kHz Sinc DRC.
//! - **Cartridges, `93Cxx` EEPROM & Clean-Room HLE Boot**: `.lnx` (64B header, bank0/bank1,
//!   rotation, `AUDIN` banking, `93C46`–`93C86` 8/16-bit EEPROM), `.o` BLL & `.lyx` loaders,
//!   Clean-Room HLE Boot default + optional BYO `"lynx-boot"` (512 B).

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod cart;
pub mod debug;
pub mod eeprom;
pub mod machine;
pub mod mikey;
pub mod profile;
pub mod smoke_rom;
pub mod suzy;

#[cfg(feature = "wasm")]
pub mod wasm_api;

#[cfg(test)]
mod tests;

pub use audio::{
    LynxAudio, LynxAudioState, MikeyAudioChannel, LYNX_AUDIO_INTERMEDIATE_RATE_HZ,
    LYNX_AUDIO_SAMPLE_DIVIDER,
};
pub use bus::{LynxBus, LynxBusState};
pub use cart::{
    build_bll_executable, build_clean_room_hle_boot_rom, build_lnx_image, HleBootResult,
    LynxCartHeader, LynxCartState, LynxCartridge, LynxMediaFormat, LynxRomCheat, BLL_MAGIC_PREFIX,
    BLL_SIGNATURE, LNX_HEADER_BYTES, LNX_MAGIC, WMLX_HLE_MAGIC,
};
pub use debug::LYNX_MEMORY_REGIONS;
pub use eeprom::{LynxEeprom, LynxEepromState, LynxEepromType};
pub use machine::{LynxMachine, LYNX_SCHEMA_VERSION};
pub use mikey::{
    reg as mikey_reg, ComLynxUart, Mikey, MikeyState, MikeyTimer, LYNX_FB_BYTES, MIKEY_HW_REV,
    MIKEY_SW_REV,
};
pub use profile::{
    firmware_ids, lynx_button_bits, media_slots, rgb444_to_calibrated_rgba, rgb444_to_raw_rgba,
    rotate_lynx_input_bits, LynxBiosMode, LynxColorLut, LynxConfig, LynxEffectiveOrientation,
    LynxModel, LynxOrientation, LYNX_ACTIVE_LINES, LYNX_BOOT_ROM_BYTES, LYNX_CPU_CLOCK_HZ,
    LYNX_DEFAULT_CYCLES_PER_FRAME, LYNX_DEFAULT_TIM0_BKUP, LYNX_DEFAULT_TIM2_BKUP,
    LYNX_DESCRIPTOR, LYNX_DISPLAY_HEIGHT, LYNX_DISPLAY_MAX_HEIGHT, LYNX_DISPLAY_MAX_WIDTH,
    LYNX_DISPLAY_WIDTH, LYNX_FPS_DEN, LYNX_FPS_NUM, LYNX_MASTER_CLOCK_HZ, LYNX_RAM_BYTES,
    LYNX_TATE_DESCRIPTOR, LYNX_TATE_DISPLAY_HEIGHT, LYNX_TATE_DISPLAY_WIDTH,
};
pub use smoke_rom::{
    build_smoke_bll_o, build_smoke_lnx, build_smoke_payload, scenario_for_config, smoke_addrs,
    LynxSmokeScenario, SMOKE_ENTRY_PC,
};
pub use suzy::{reg as suzy_reg, SpriteType, Suzy, SuzyLastBurstStats, SUZY_HW_REV, SUZY_SW_REV};

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorLynx;
