// SPDX-License-Identifier: MIT
//! Clean-room SNES foundational subsystems (`wasmulator-snes`):
//! - [`profile`]: Region timing (NTSC/PAL), video options, configuration, and [`SNES_DESCRIPTOR`].
//! - [`cartridge`]: `.smc` copier stripping, LoROM/HiROM/ExHiROM header scoring, coprocessor
//!   auto-detection, non-power-of-2 ROM mirroring, and battery SRAM.
//! - [`ppu`]: Performance-first scanline + tile-cache S-PPU1/S-PPU2 (BG Modes 0–7, Mode 7 affine
//!   and EXTBG, OPT, Mosaic, 128 OAM sprites with 32/34 limits, Dual Windows, Color Math, Hi-Res,
//!   Pseudo-HiRes blending, and Bob/Weave deinterlacing).
//! - [`dma`]: 8-channel General DMA (`$420B`) and HBlank HDMA (`$420C`) via generic [`DmaBus`].
//! - [`input`]: 2P 12-button SNES Gamepad + SNES Mouse serial & Auto-Joypad Read controller.

#![forbid(unsafe_code)]

pub mod cartridge;
pub mod dma;
pub mod input;
pub mod ppu;
pub mod profile;

pub use cartridge::{
    compute_snes_checksum, mirror_rom_offset, region_from_country_code, strip_copier_header,
    Cartridge, CartridgeHeader, CoprocessorKind, MappingMode, COPIER_HEADER_BYTES,
    MIN_SNES_ROM_BYTES,
};
pub use dma::{DmaBus, DmaChannel, DmaController};
pub use input::{pack_snes_pad, SnesInputController};
pub use ppu::{layer_mask, Ppu, PpuRegsSnapshot, CGRAM_BYTES, OAM_BYTES, VRAM_BYTES};
pub use profile::{
    firmware_ids, media_slots, SnesConfig, SnesDeinterlaceMode, SnesRegion, SnesVideoOptions,
    SNES_DESCRIPTOR, SNES_DOTS_PER_SCANLINE, SNES_MASTER_CYCLES_PER_SCANLINE,
    SNES_MAX_FIELD_HEIGHT, SNES_MAX_HEIGHT, SNES_MAX_WIDTH, SNES_NTSC_FPS_DEN, SNES_NTSC_FPS_NUM,
    SNES_NTSC_MASTER_CLOCK_HZ, SNES_NTSC_SCANLINES, SNES_PAL_FPS_DEN, SNES_PAL_FPS_NUM,
    SNES_PAL_MASTER_CLOCK_HZ, SNES_PAL_SCANLINES, SNES_SHORT_SCANLINE_MASTER_CYCLES,
};
