// SPDX-License-Identifier: MIT
//! Hybrid WASM↔JS ABI export class ([`WasmulatorLynx`]) matching EVERY Atari Lynx (I / II)
//! method signature, parameter order, slot ID, and rewind invariant shared with `apps/web`
//! (`#19`).

use wasm_bindgen::prelude::wasm_bindgen;

use crate::machine::{LynxMachine, LYNX_SCHEMA_VERSION};
use crate::profile::{LynxBiosMode, LynxConfig, LynxModel, LynxOrientation};

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorLynx => LynxMachine,
    new: LynxMachine::new_for_wasm,
    schema_version: LYNX_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorLynx {
    /// Atomically applies all 6 Atari Lynx runtime configuration fields:
    /// - `model`: `"lynx1" | "lynx2"`
    /// - `orientation`: `"auto" | "normal" | "left-90" | "right-90"`
    /// - `auto_rotate_controls`: `bool`
    /// - `lcd_color_correction`: `bool`
    /// - `lcd_grid`: `bool`
    /// - `bios_mode`: `"auto" | "hle" | "bios"`
    pub fn set_lynx_config(
        &mut self,
        model: &str,
        orientation: &str,
        auto_rotate_controls: bool,
        lcd_color_correction: bool,
        lcd_grid: bool,
        bios_mode: &str,
    ) {
        let cfg = LynxConfig {
            model: LynxModel::from_slug(model),
            orientation: LynxOrientation::from_slug(orientation),
            auto_rotate_controls,
            lcd_color_correction,
            lcd_grid,
            bios_mode: LynxBiosMode::from_slug(bios_mode),
        };
        let clear_rewind = self.bridge_mut().machine_mut().set_config(cfg);
        if clear_rewind {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Selects Atari Lynx I (`"lynx1"` Mono) or Atari Lynx II (`"lynx2"` Stereo).
    pub fn set_lynx_model(&mut self, model: &str) {
        let parsed = LynxModel::from_slug(model);
        let changed = self.bridge_mut().machine_mut().set_model(parsed);
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Selects dynamic TATE orientation (`"auto"`, `"normal"`, `"left-90"`, `"right-90"`) and
    /// automatic D-Pad axis remapping live (no reset or rewind wipe required).
    pub fn set_lynx_orientation(&mut self, orientation: &str, auto_rotate_controls: bool) {
        let parsed = LynxOrientation::from_slug(orientation);
        self.bridge_mut()
            .machine_mut()
            .set_orientation(parsed, auto_rotate_controls);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Configures backlit STN LCD color correction and subtle LCD dot-grid modulation live.
    pub fn set_lynx_video_options(&mut self, lcd_color_correction: bool, lcd_grid: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(lcd_color_correction, lcd_grid);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Generic fallback alias for [`Self::set_lynx_video_options`].
    pub fn set_video_options(&mut self, lcd_color_correction: bool, lcd_grid: bool) {
        self.set_lynx_video_options(lcd_color_correction, lcd_grid);
    }

    /// Selects boot firmware mode (`"auto"`, `"hle"`, `"bios"`).
    pub fn set_lynx_bios_mode(&mut self, bios_mode: &str) {
        let parsed = LynxBiosMode::from_slug(bios_mode);
        let reset_occurred = self.bridge_mut().machine_mut().set_bios_mode(parsed);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Returns JSON video/runtime options for Web/CLI inspection.
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options_json()
    }

    /// Returns `true` when writable media slot `slot_id` (`1 = EEPROM`) has unsaved writes.
    pub fn lynx_media_slot_dirty(&self, slot_id: u8) -> bool {
        self.bridge().machine().media_slot_dirty(slot_id)
    }

    /// Exports persistent bytes for a media slot (`0 = CART`, `1 = EEPROM`).
    pub fn export_media(&self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }

    /// Clears a previously mounted optional BYO Boot ROM (`"lynx-boot"`), reverting cleanly to
    /// Clean-Room HLE Boot and clearing rewind history.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), String> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| e.to_string())?;
        self.bridge_mut().clear_rewind();
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }
}
