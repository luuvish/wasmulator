// SPDX-License-Identifier: MIT
//! Complete clean-room SNES system engine (`wasmulator-snes`):
//! - [`profile`]: Region timing (NTSC/PAL), video options, configuration, and [`SNES_DESCRIPTOR`].
//! - [`cartridge`]: `.smc` copier stripping, LoROM/HiROM/ExHiROM header scoring, coprocessor
//!   auto-detection, non-power-of-2 ROM mirroring, and battery SRAM.
//! - [`ppu`]: Performance-first scanline + tile-cache S-PPU1/S-PPU2 (BG Modes 0–7, Mode 7 affine
//!   and EXTBG, OPT, Mosaic, 128 OAM sprites with 32/34 limits, Dual Windows, Color Math, Hi-Res,
//!   Pseudo-HiRes blending, and Bob/Weave deinterlacing).
//! - [`dma`]: 8-channel General DMA (`$420B`) and HBlank HDMA (`$420C`) via generic [`DmaBus`].
//! - [`input`]: 2P 12-button SNES Gamepad + SNES Mouse serial & Auto-Joypad Read controller.
//! - [`sa1`]: SA-1 10.74 MHz 65C816 coprocessor (9th v1 enhancement chip).
//! - [`bus`]: 24-bit 5A22 bus, 4 KiB Fastmem + CoW ROM cheat pages + Dirty-Page bitset, catch-up
//!   APU & all 9 v1 coprocessors.
//! - [`machine`]: [`SnesMachine`] implementing [`wasmulator_core_api::Machine`] with 13-section
//!   WMLT SaveState, 48 kHz Sinc DRC audio, cheats, rewind, and optional BYO uPD77C25 DSP LLE.
//! - [`debug`]: Full [`wasmulator_core_api::DebugInspector`] (65816, SPC700, coprocessors).
//! - [`WasmulatorSnes`]: Hybrid ABI `#[wasm_bindgen]` WebAssembly export matching `apps/web`.

#![forbid(unsafe_code)]

pub mod bus;
pub mod cartridge;
pub mod debug;
pub mod dma;
pub mod input;
pub mod machine;
pub mod ppu;
pub mod profile;
pub mod sa1;

pub use bus::{ActiveCoprocessor, SnesBus, SnesSchedulerState, WRAM_BYTES};
pub use cartridge::{
    compute_snes_checksum, mirror_rom_offset, region_from_country_code, strip_copier_header,
    Cartridge, CartridgeHeader, CoprocessorKind, MappingMode, COPIER_HEADER_BYTES,
    MIN_SNES_ROM_BYTES,
};
pub use debug::SNES_MEMORY_REGIONS;
pub use dma::{DmaBus, DmaChannel, DmaController};
pub use input::{pack_snes_pad, SnesInputController};
pub use machine::{SnesMachine, FIRMWARE_ALIAS_DSP_LLE, SNES_SCHEMA_VERSION};
pub use ppu::{layer_mask, Ppu, PpuRegsSnapshot, CGRAM_BYTES, OAM_BYTES, VRAM_BYTES};
pub use profile::{
    firmware_ids, media_slots, SnesConfig, SnesDeinterlaceMode, SnesRegion, SnesVideoOptions,
    SNES_DESCRIPTOR, SNES_DOTS_PER_SCANLINE, SNES_MASTER_CYCLES_PER_SCANLINE,
    SNES_MAX_FIELD_HEIGHT, SNES_MAX_HEIGHT, SNES_MAX_WIDTH, SNES_NTSC_FPS_DEN, SNES_NTSC_FPS_NUM,
    SNES_NTSC_MASTER_CLOCK_HZ, SNES_NTSC_SCANLINES, SNES_PAL_FPS_DEN, SNES_PAL_FPS_NUM,
    SNES_PAL_MASTER_CLOCK_HZ, SNES_PAL_SCANLINES, SNES_SHORT_SCANLINE_MASTER_CYCLES,
};
pub use sa1::{Sa1, SA1_DEFAULT_BWRAM_BYTES, SA1_IRAM_BYTES, SA1_MAX_BWRAM_BYTES};

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

wasmulator_wasm_bridge::export_wasm_machine!(
    pub struct WasmulatorSnes => SnesMachine,
    new: SnesMachine::new,
    schema_version: SNES_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorSnes {
    /// Selects the active SNES video timing region (`"ntsc"` or `"pal"`).
    pub fn set_region(&mut self, region: &str) {
        let r = SnesRegion::from_slug(region).unwrap_or(SnesRegion::Ntsc);
        self.bridge_mut().machine_mut().set_region(r);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Updates SNES display post-processing (Pseudo-HiRes horizontal blend & Bob/Weave deinterlacing).
    pub fn set_snes_video_options(&mut self, pseudo_hires_blend: bool, deinterlace_mode: &str) {
        let mode =
            SnesDeinterlaceMode::from_slug(deinterlace_mode).unwrap_or(SnesDeinterlaceMode::Weave);
        let opts = SnesVideoOptions {
            pseudo_hires_blend,
            deinterlace: mode,
        };
        self.bridge_mut().machine_mut().set_video_options(opts);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Routes SNES Mouse protocol explicitly (`0` = Port 1, `1` = Port 2, `< 0` = automatic).
    pub fn set_snes_mouse_port(&mut self, port: i8) {
        let opt = if port == 0 || port == 1 {
            Some(port as u8)
        } else {
            None
        };
        self.bridge_mut().machine_mut().set_mouse_port(opt);
    }

    /// Exports raw bytes for a writable media slot (Slot 1 = Battery SRAM / BW-RAM / SuperFX / OBC1).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_media_bytes(slot_id)
    }

    /// Unmounts and clears an optional BYO uPD77C25 DSP firmware slot, reverting cleanly to HLE.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }
}
