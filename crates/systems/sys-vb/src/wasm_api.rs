// SPDX-License-Identifier: MIT
//! Hybrid WASM↔JS ABI export class (`WasmulatorVb`) matching every Nintendo Virtual Boy method
//! expected by `apps/web/src/abi/wasm-loader.ts` and `apps/web/src/worker/vb-control.ts`.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use wasm_bindgen::prelude::wasm_bindgen;

use crate::machine::{VbMachine, VB_SCHEMA_VERSION};
use crate::profile::{VbConfig, VbEyeSelect, VbStereoMode};

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorVb => VbMachine,
    new: VbMachine::new,
    schema_version: VB_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorVb {
    /// Applies complete Virtual Boy stereoscopic configuration atomically, aligned 1:1 with
    /// `apps/web/src/abi/wasm-loader.ts::setVbConfig`.
    pub fn set_vb_config(
        &mut self,
        stereo_mode: &str,
        eye_select: &str,
        anaglyph_ghosting: u8,
        parallax_scale: u16,
    ) {
        let cfg = VbConfig {
            stereo_mode: VbStereoMode::from_slug(stereo_mode),
            eye_select: VbEyeSelect::from_slug(eye_select),
            anaglyph_ghosting: VbConfig::normalize_anaglyph_ghosting(anaglyph_ghosting),
            parallax_scale: VbConfig::normalize_parallax_scale(parallax_scale),
        };
        self.bridge_mut().machine_mut().set_config(cfg);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects stereoscopic presentation mode (`"anaglyph-red-cyan"`, `"2d-red"`,
    /// `"2d-grayscale"`, `"sbs-3d"`, `"anaglyph-red-blue"`).
    pub fn set_vb_stereo_mode(&mut self, stereo_mode: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_stereo_mode(VbStereoMode::from_slug(stereo_mode));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects single eye (`"left"` or `"right"`) for 2D presentation modes.
    pub fn set_vb_eye_select(&mut self, eye_select: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_eye_select(VbEyeSelect::from_slug(eye_select));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Configures anaglyph cross-eye anti-ghosting balance (`0..=100`).
    pub fn set_vb_anaglyph_ghosting(&mut self, ghosting: u8) {
        self.bridge_mut()
            .machine_mut()
            .set_anaglyph_ghosting(ghosting);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Configures hardware stereoscopic parallax depth scaling (`0..=200` percent).
    pub fn set_vb_parallax_scale(&mut self, scale: u16) {
        self.bridge_mut().machine_mut().set_parallax_scale(scale);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns JSON video/stereo options consumed by `apps/web/src/abi/wasm-loader.ts`.
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options_json()
    }

    /// Exports raw bytes for a media slot (`0 = Cartridge ROM`, `1 = Battery SRAM`).
    pub fn export_media(&self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }
}
