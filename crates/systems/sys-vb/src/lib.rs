// SPDX-License-Identifier: MIT
//! Complete clean-room Nintendo Virtual Boy system engine (`wasmulator-vb`, `SystemId::Vb = 22`):
//! - **Clean-Room & Safety**: `#![no_std]` (+ `alloc`), `#![forbid(unsafe_code)]`, zero `dyn`
//!   in hot execution loops, direct cartridge boot (zero BIOS required, zero commercial titles/hashes).
//! - [`profile`]: Hardware timing (`20.0 MHz`, `397_840` cycles/frame = `50.2715 Hz`), locked
//!   Dual-D-Pad button bitmasks (`0..=13`), [`VbStereoMode`], [`VbEyeSelect`], [`VbConfig`],
//!   and [`VB_DESCRIPTOR`].
//! - [`vip`]: Dual-Eye `384×224` 32-World Stereoscopic Renderer with authentic column-major
//!   2bpp double-buffered framebuffers (`L0/L1`, `R0/R1`), Normal / H-Bias / Affine / OBJ worlds,
//!   `BRT1..3` + `BKCOL` + Column-Table shading, and all 5 stereoscopic presentation modes
//!   (incl. `768×224` Side-by-Side 3D).
//! - [`vsu`]: 6-channel stereo VSU synthesizer (5 wavetable channels + Channel 5 Sweep/Modulation
//!   + Channel 6 8-tap LFSR Noise) resampled to 48 kHz via `DrcResampler`.
//! - [`input`], [`timer`], [`sram`], [`media`], [`bus`]: 27-bit mirrored Virtual Boy bus,
//!   Dual-D-Pad serial interface, 16-bit `20 µs`/`100 µs` Timer, `8 KiB`–`64 KiB` auto-growing
//!   Battery SRAM, and Cartridge ROM loader with CoW ROM cheat overlay.
//! - [`machine`], [`debug`], [`smoke_rom`], [`wasm_api`]: Full [`wasmulator_core_api::Machine`],
//!   [`wasmulator_core_api::DebugInspector`], built-in clean-room NEC V810 smoke ROM, and
//!   [`WasmulatorVb`] Hybrid WASM ABI export.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod bus;
pub mod debug;
pub mod input;
pub mod machine;
pub mod media;
pub mod profile;
pub mod smoke_rom;
pub mod sram;
pub mod timer;
pub mod vip;
pub mod vsu;

#[cfg(feature = "wasm")]
pub mod wasm_api;

#[cfg(test)]
mod tests;

pub use bus::{
    VbBus, DIRTY_PAGE_VIP_DRAM_BASE, DIRTY_PAGE_VIP_VRAM_BASE, DIRTY_PAGE_WRAM_BASE,
    VB_BUS_ADDR_MASK, VB_MAIN_RAM_PAGES, VB_MAIN_RAM_TRACKED_BYTES, VB_WRAM_BYTES,
};
pub use debug::VB_MEMORY_REGIONS;
pub use input::{
    encode_vb_button_mask_to_hw, encode_vb_gamepad_serial, scr_bits, vb_hw_pad_bits, VbGamepad,
    VB_GAMEPAD_READ_CYCLES,
};
pub use machine::{VbMachine, VB_SCHEMA_VERSION};
pub use media::{
    parse_vb_footer, VbCartridge, VbRomHeaderInfo, VB_FOOTER_OFFSET_FROM_END, VB_MAX_ROM_BYTES,
    VB_MIN_ROM_BYTES,
};
pub use profile::{
    media_slots, vb_button_bits, VbConfig, VbEyeSelect, VbStereoMode, VB_CPU_CLOCK_HZ,
    VB_CYCLES_PER_FRAME, VB_DESCRIPTOR, VB_DISPLAY_HEIGHT, VB_DISPLAY_MAX_HEIGHT,
    VB_DISPLAY_MAX_WIDTH, VB_DISPLAY_WIDTH, VB_FPS_DEN, VB_FPS_NUM, VB_SBS_DISPLAY_HEIGHT,
    VB_SBS_DISPLAY_WIDTH,
};
pub use smoke_rom::{build_synthetic_smoke_rom, smoke_addrs, SMOKE_ROM_BYTES};
pub use sram::{VbSram, VbSramSaveState, VB_SRAM_DEFAULT_BYTES, VB_SRAM_MAX_BYTES};
pub use timer::{tcr_bits, VbMiscHwRegs, VbTimer, VB_TIMER_PERIOD_100US, VB_TIMER_PERIOD_20US};
pub use vip::{
    dp_bits, vip_irq, xp_bits, VbVip, VbVipSaveState, VIP_BLOCK_COUNT, VIP_DRAM_BYTES,
    VIP_FB_BYTES, VIP_TOTAL_RAM_BYTES, VIP_VRAM_BYTES, VRAM_COLTABLE_L_OFFSET,
    VRAM_COLTABLE_R_OFFSET, VRAM_OAM_OFFSET, VRAM_WORLDS_OFFSET,
};
pub use vsu::{
    VbVsu, VbVsuSaveState, VsuChannel, VSU_CHANNEL_COUNT, VSU_CYCLES_PER_SAMPLE, VSU_MOD_RAM_LEN,
    VSU_NATIVE_SAMPLE_RATE_HZ, VSU_NOISE_TAP_BITS, VSU_WAVE_RAM_COUNT, VSU_WAVE_RAM_LEN,
};

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorVb;
