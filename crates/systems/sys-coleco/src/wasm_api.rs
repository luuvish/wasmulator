// SPDX-License-Identifier: MIT
//! Locked Phase 21 Hybrid WASM↔JS ABI export class ([`WasmulatorColeco`]) matching every
//! method signature, parameter order, slot ID, firmware key, and rewind invariant shared with
//! `apps/web/src/abi/wasm-loader.ts` and `apps/web/src/worker/coleco-control.ts`.

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

use crate::cartridge::{ColecoEepromKind, ColecoMapperKind};
use crate::machine::{ColecoMachine, COLECO_SCHEMA_VERSION};
use crate::profile::{ColecoBiosMode, ColecoConfig, ColecoControllerMode, ColecoRegion};

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorColeco => ColecoMachine,
    new: ColecoMachine::new_for_wasm,
    schema_version: COLECO_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorColeco {
    /// Atomically applies all 6 locked ColecoVision runtime configuration fields:
    /// - `region`: `"ntsc" | "pal"`
    /// - `sgm`: `bool` (Super Game Module: 32 KiB expanded RAM + AY-3-8910 PSG)
    /// - `sprite_limit`: `bool` (`true` = 4 sprites/line hardware limit, `false` = unlimited)
    /// - `overscan_border`: `bool` (`false` = `256×192`, `true` = `288×216`)
    /// - `bios_mode`: `"auto" | "hle" | "bios"`
    /// - `controller`: `"standard" | "super-action" | "roller"`
    pub fn set_coleco_config(
        &mut self,
        region: &str,
        sgm: bool,
        sprite_limit: bool,
        overscan_border: bool,
        bios_mode: &str,
        controller: &str,
    ) {
        let cfg = ColecoConfig {
            region: ColecoRegion::from_slug(region),
            sgm,
            sprite_limit,
            overscan_border,
            bios_mode: ColecoBiosMode::from_slug(bios_mode),
            controller: ColecoControllerMode::from_slug(controller),
        };
        let reset_occurred = self.bridge_mut().machine_mut().set_config(cfg);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects NTSC (`59.9227 Hz`) or PAL (`49.7015 Hz`) region and clears rewind on reset.
    pub fn set_coleco_region(&mut self, region: &str) {
        let reg = ColecoRegion::from_slug(region);
        let reset_occurred = self.bridge_mut().machine_mut().set_region(reg);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Generic fallback alias for [`Self::set_coleco_region`].
    pub fn set_region(&mut self, region: &str) {
        self.set_coleco_region(region);
    }

    /// Enables or disables the Super Game Module (32 KiB RAM + AY-3-8910 PSG), clearing rewind on reset.
    pub fn set_coleco_sgm(&mut self, enabled: bool) {
        let reset_occurred = self.bridge_mut().machine_mut().set_sgm(enabled);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Updates live TMS9918A visual options (`sprite_limit`, `overscan_border`) without resetting.
    pub fn set_coleco_video_options(&mut self, sprite_limit: bool, overscan_border: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(sprite_limit, overscan_border);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Generic fallback alias for [`Self::set_coleco_video_options`].
    pub fn set_video_options(&mut self, sprite_limit: bool, overscan_border: bool) {
        self.set_coleco_video_options(sprite_limit, overscan_border);
    }

    /// Switches BIOS execution policy (`"auto" | "hle" | "bios"`), clearing rewind if active BIOS changes.
    pub fn set_coleco_bios_mode(&mut self, bios_mode: &str) {
        let mode = ColecoBiosMode::from_slug(bios_mode);
        let reset_occurred = self.bridge_mut().machine_mut().set_bios_mode(mode);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Switches attached controller hardware mode (`"standard" | "super-action" | "roller"`).
    pub fn set_coleco_controller(&mut self, controller: &str) {
        let mode = ColecoControllerMode::from_slug(controller);
        let reset_occurred = self.bridge_mut().machine_mut().set_controller(mode);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Overrides the active cartridge mapper architecture (`"auto" | "standard" | "megacart" | "activision" | "sram"`).
    pub fn set_coleco_cart_mapper(&mut self, mapper: &str) {
        let kind = ColecoMapperKind::from_slug(mapper);
        let reset_occurred = self.bridge_mut().machine_mut().set_cart_mapper(kind);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Overrides the cartridge I²C serial EEPROM chip model (`"auto" | "24c08" | "24c256"`).
    pub fn set_coleco_eeprom_kind(&mut self, kind: &str) {
        let model = ColecoEepromKind::from_slug(kind);
        let reset_occurred = self.bridge_mut().machine_mut().set_cart_eeprom_kind(model);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns the active ColecoVision runtime config & BYO BIOS status as JSON:
    /// `{"region","sgm","sprite_limit","overscan_border","bios_mode","controller","byo_bios_loaded","byo_bios_active"}`.
    pub fn coleco_config_json(&self) -> String {
        self.bridge().machine().config_json()
    }

    /// Returns `true` when writable save slot `1 = SAVE` (EEPROM/SRAM) has unsaved writes.
    pub fn coleco_media_slot_dirty(&self, slot_id: u8) -> bool {
        self.bridge().machine().media_slot_dirty(slot_id)
    }

    /// Exports persistent media bytes (`0 = CARTRIDGE`, `1 = SAVE` 24C08/24C256 EEPROM or SRAM).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }

    /// Unmounts an optional local BYO BIOS (`"coleco-bios"`), reverting cleanly to Clean-Room HLE OS7
    /// and clearing rewind history.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.bridge_mut().clear_rewind();
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }
}
