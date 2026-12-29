// SPDX-License-Identifier: MIT
//! Complete clean-room Game Boy / Game Boy Color system engine (`wasmulator-gb`):
//! - [`profile`]: Hardware profiles (`Auto`/`Dmg`/`Cgb`), `GB_DESCRIPTOR`, DMG 4-shade palettes,
//!   CGB LCD color-correction LUT, CGB DMG-compat auto-palettes, and SGB bridge hook seam.
//! - [`cartridge`]: Header parser & MBCs (`ROM Only`, `MBC1`/`MBC1M`, `MBC2`, `MBC3`/`MBC30` +
//!   48-byte RTC, `MBC5` + Rumble, `HuC1`, `MMM01`).
//! - [`timer`]: Exact 16-bit falling-edge DIV/TIMA/TMA/TAC timer + reload/overflow cycle quirks.
//! - [`apu`]: Cycle-accurate 4-channel APU + 16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler.
//! - [`ppu`]: Scanline + mid-line catch-up `160 × 144` DMG/CGB PPU with variable Mode 3 timing,
//!   exact STAT IRQ blocking, 10-sprite limit, Window line counter, and RGB555 palettes.
//! - [`bus`]: M-cycle SM83 bus, OAM DMA, CGB GDMA/HDMA, KEY1 speed switch, Fastmem + CoW ROM cheats.
//! - [`machine`]: [`GbMachine`] implementing [`wasmulator_core_api::Machine`].
//! - [`debug`]: Full [`wasmulator_core_api::DebugInspector`] (SM83 regs/disasm, memory regions, PPU).
//! - [`WasmulatorGb`]: Hybrid ABI `#[wasm_bindgen]` WebAssembly export matching `apps/web`.

#![forbid(unsafe_code)]

pub mod apu;
pub mod bus;
pub mod cartridge;
pub mod debug;
pub mod machine;
pub mod ppu;
pub mod profile;
pub mod timer;

pub use apu::Apu;
pub use bus::{GbBus, GbBusSaveState, HRAM_BYTES, WRAM_BYTES};
pub use cartridge::{
    BatterySaveSlot, Cartridge, CartridgeHeader, CartridgeSaveState, Mbc3Rtc, MbcKind,
    MBC3_RTC_BYTES,
};
pub use debug::GB_MEMORY_REGIONS;
pub use machine::{GbMachine, GB_SCHEMA_VERSION};
pub use ppu::{OamSprite, Ppu, PpuEvents, MODE_DRAWING, MODE_HBLANK, MODE_OAM_SCAN, MODE_VBLANK};
pub use profile::{
    firmware_ids, media_slots, rgb555_to_corrected_rgba, rgb555_to_raw_rgba,
    select_cgb_dmg_compat_palettes, CgbColorLut, CgbDmgCompatPalettes, GbConfig,
    GbDmgPalettePreset, GbEffectiveMode, GbHardwareProfile, SgbBridgeHook,
    CGB_DMG_DEFAULT_PALETTES, DMG_PALETTE_CLASSIC_OLIVE, DMG_PALETTE_GRAYSCALE,
    DMG_PALETTE_POCKET_GRAY, GBC_BOOT_ROM_BYTES, GB_BOOT_ROM_BYTES, GB_DESCRIPTOR,
    GB_DISPLAY_HEIGHT, GB_DISPLAY_WIDTH, GB_DOTS_PER_FRAME, GB_DOTS_PER_SCANLINE, GB_FPS_DEN,
    GB_FPS_NUM, GB_MASTER_CLOCK_HZ, GB_SCANLINES_PER_FRAME,
};
pub use timer::{TimaState, Timer, TimerTickEvents};

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

wasmulator_wasm_bridge::export_wasm_machine!(
    pub struct WasmulatorGb => GbMachine,
    new: GbMachine::new,
    schema_version: GB_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorGb {
    /// Selects the active GB/GBC hardware profile (`"auto"`, `"dmg"`, or `"cgb"`).
    ///
    /// When the resolved hardware mode changes (`Dmg` <-> `Cgb`/`CgbDmgCompat`), the inner
    /// machine performs a hard reset and native rewind history is cleared so rewinding can
    /// never jump back across a hardware-mode boundary into stale frames.
    pub fn set_gb_profile(&mut self, profile: &str) {
        let p = GbHardwareProfile::from_slug(profile).unwrap_or(GbHardwareProfile::Auto);
        let prev_mode = self.bridge().machine().effective_mode();
        self.bridge_mut().machine_mut().set_profile(p);
        if self.bridge().machine().effective_mode() != prev_mode {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Sets the active 4-shade DMG palette from 12 contiguous RGB bytes (`[r0,g0,b0, ..., r3,g3,b3]`).
    pub fn set_gb_dmg_palette(&mut self, rgb12: &[u8]) {
        self.bridge_mut().machine_mut().set_dmg_palette_rgb12(rgb12);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Enables or disables authentic CGB reflective TFT LCD color correction.
    pub fn set_gb_color_correction(&mut self, enabled: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_color_correction(enabled);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Clears a previously mounted optional BYO boot ROM (`"gb-boot"` or `"gbc-boot"`).
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Exports raw persistent bytes for a writable media slot (Slot 1 = Battery SRAM + optional 48-byte RTC).
    pub fn export_media(&self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }
}
