// SPDX-License-Identifier: MIT
//! Locked Phase 21 Hybrid WASM↔JS ABI export class ([`WasmulatorAtari`]) aligned 1:1 with
//! `@web-runtime` handoff `#21` and `tests/suites/atari.toml`.

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

use crate::machine::{AtariMachine, ATARI_SCHEMA_VERSION};
use crate::profile::{AtariConfig, AtariController, AtariModel, AtariPokeyMode, AtariRegion};

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorAtari => AtariMachine,
    new: AtariMachine::new_for_wasm,
    schema_version: ATARI_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorAtari {
    /// Atomically applies all 7 Atari 2600/7800 runtime configuration keys:
    /// - `model`: `"auto" | "atari2600" | "atari7800"`
    /// - `region`: `"ntsc" | "pal"`
    /// - `phosphor_blend`: `bool`
    /// - `artifact_colors`: `bool`
    /// - `controller`: `"joystick" | "paddle" | "proline"`
    /// - `pokey`: `"auto" | "off" | "4000" | "0450"`
    /// - `hsc_enabled`: `bool`
    #[allow(clippy::too_many_arguments)]
    pub fn set_atari_config(
        &mut self,
        model: &str,
        region: &str,
        phosphor_blend: bool,
        artifact_colors: bool,
        controller: &str,
        pokey: &str,
        hsc_enabled: bool,
    ) {
        let cfg = AtariConfig {
            model: AtariModel::from_slug(model),
            region: AtariRegion::from_slug(region),
            phosphor_blend,
            artifact_colors,
            controller: AtariController::from_slug(controller),
            pokey: AtariPokeyMode::from_slug(pokey),
            hsc_enabled,
        };
        let reset_occurred = self.bridge_mut().machine_mut().set_config(cfg);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects Atari console model (`"auto"`, `"atari2600"`, `"atari7800"`), clearing rewind on reset.
    pub fn set_atari_model(&mut self, model: &str) {
        let reset_occurred = self
            .bridge_mut()
            .machine_mut()
            .set_model(AtariModel::from_slug(model));
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects NTSC (`59.94 Hz`, `262` lines) or PAL (`50.00 Hz`, `312` lines), clearing rewind on reset.
    pub fn set_atari_region(&mut self, region: &str) {
        let reset_occurred = self
            .bridge_mut()
            .machine_mut()
            .set_region(AtariRegion::from_slug(region));
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Generic fallback alias for [`Self::set_atari_region`].
    pub fn set_region(&mut self, region: &str) {
        self.set_atari_region(region);
    }

    /// Updates live CRT phosphor-persistence blend (2600) and NTSC artifact-color blend (7800).
    pub fn set_atari_video_options(&mut self, phosphor_blend: bool, artifact_colors: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(phosphor_blend, artifact_colors);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Generic fallback alias for [`Self::set_atari_video_options`].
    pub fn set_video_options(&mut self, phosphor_blend: bool, artifact_colors: bool) {
        self.set_atari_video_options(phosphor_blend, artifact_colors);
    }

    /// Selects controller mode (`"joystick"`, `"paddle"`, `"proline"`) live without resetting.
    pub fn set_atari_controller(&mut self, controller: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_controller(AtariController::from_slug(controller));
    }

    /// Selects Atari 7800 cartridge POKEY mode (`"auto"`, `"off"`, `"4000"`, `"0450"`).
    pub fn set_atari_pokey(&mut self, pokey: &str) {
        let reset_occurred = self
            .bridge_mut()
            .machine_mut()
            .set_pokey(AtariPokeyMode::from_slug(pokey));
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Enables or disables the Atari 7800 High Score Cart (`4 KiB` NVRAM).
    pub fn set_atari_hsc_enabled(&mut self, enabled: bool) {
        let reset_occurred = self.bridge_mut().machine_mut().set_hsc_enabled(enabled);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns the resolved active console hardware slug (`"atari2600"` or `"atari7800"`).
    pub fn atari_active_model(&self) -> String {
        String::from(self.bridge().machine().active_hardware().slug())
    }

    /// Returns active Atari configuration & resolved runtime telemetry as JSON.
    pub fn atari_config_json(&self) -> String {
        self.bridge().machine().config_json()
    }

    /// Returns `true` when writable media slot `slot_id` (`1=HSC_NVRAM`, `2=SAVEKEY_EEPROM`) is dirty.
    pub fn atari_media_slot_dirty(&self, slot_id: u8) -> bool {
        self.bridge().machine().media_slot_dirty(slot_id)
    }

    /// Exports persistent bytes for writable slots (`1=HSC_NVRAM`, `2=SAVEKEY_EEPROM`).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }

    /// Clears optional BYO firmware slot (`"a7800-bios"`), reverting to clean-room direct boot.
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
