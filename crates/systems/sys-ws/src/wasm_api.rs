// SPDX-License-Identifier: MIT
//! Hybrid WASM↔JS ABI export class (`WasmulatorWs`) matching every Bandai WonderSwan / Color /
//! SwanCrystal method expected by `apps/web/src/abi/wasm-loader.ts` and
//! `apps/web/src/worker/ws-control.ts`.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use wasm_bindgen::prelude::wasm_bindgen;

use crate::machine::{WsMachine, WS_SCHEMA_VERSION};
use crate::profile::{WsConfig, WsModel, WsMonoPalette, WsOrientation};

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorWs => WsMachine,
    new: WsMachine::new,
    schema_version: WS_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorWs {
    /// Applies complete Bandai WonderSwan / Color / SwanCrystal runtime configuration atomically,
    /// aligned 1:1 with `apps/web/src/abi/wasm-loader.ts::setWsConfig`.
    pub fn set_ws_config(
        &mut self,
        model: &str,
        orientation: &str,
        auto_rotate_controls: bool,
        lcd_color_correction: bool,
        lcd_persistence: bool,
        mono_palette: &str,
    ) {
        let cfg = WsConfig {
            model: WsModel::from_slug(model),
            orientation: WsOrientation::from_slug(orientation),
            auto_rotate_controls,
            lcd_color_correction,
            lcd_persistence,
            mono_palette: WsMonoPalette::from_slug(mono_palette),
        };
        let clear_rewind = self.bridge_mut().machine_mut().set_config(cfg);
        if clear_rewind {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Selects active WonderSwan silicon model (`"auto"`, `"mono"`, `"color"`, `"swancrystal"`).
    pub fn set_ws_model(&mut self, model: &str) {
        let parsed = WsModel::from_slug(model);
        let changed = self.bridge_mut().machine_mut().set_model(parsed);
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Selects dynamic display orientation (`"auto"`, `"horizontal"`, `"vertical"`) and simultaneous
    /// dual-D-pad `90°` CCW input rotation (no reset or rewind wipe required).
    pub fn set_ws_orientation(&mut self, orientation: &str, auto_rotate_controls: bool) {
        let parsed = WsOrientation::from_slug(orientation);
        self.bridge_mut()
            .machine_mut()
            .set_orientation(parsed, auto_rotate_controls);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Configures Color/SwanCrystal reflective TFT LCD color correction and Mono LCD persistence.
    pub fn set_ws_video_options(&mut self, lcd_color_correction: bool, lcd_persistence: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(lcd_color_correction, lcd_persistence);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Fallback alias matching `wasm-loader.ts::set_video_options`.
    pub fn set_video_options(&mut self, lcd_color_correction: bool, lcd_persistence: bool) {
        self.set_ws_video_options(lcd_color_correction, lcd_persistence);
    }

    /// Selects Monochrome LCD 8-shade palette (`"classic"`, `"grayscale"`, `"amber"`).
    pub fn set_ws_mono_palette(&mut self, mono_palette: &str) {
        let parsed = WsMonoPalette::from_slug(mono_palette);
        self.bridge_mut().machine_mut().set_mono_palette(parsed);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns JSON video/runtime options for Web/CLI inspection.
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options_json()
    }

    /// Clears a previously mounted optional BYO boot ROM (`"ws-boot"`), reverting to Clean-Room
    /// Direct Boot.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), String> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| e.to_string())?;
        self.bridge_mut().clear_rewind();
        Ok(())
    }

    /// Exports raw persistent bytes for a media slot (`0 = CART`, `1 = SRAM / EEPROM / RTC`).
    pub fn export_media(&self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }
}
