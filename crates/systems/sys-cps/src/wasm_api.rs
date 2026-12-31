// SPDX-License-Identifier: MIT
//! Hybrid WASM↔JS ABI export class (`WasmulatorCps`) matching every Capcom CPS-1 / CPS-2 method
//! expected by `apps/web/src/abi/wasm-loader.ts` and `apps/web/src/worker/cps-control.ts`.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use wasm_bindgen::prelude::wasm_bindgen;

use crate::machine::{CpsMachine, CPS_SCHEMA_VERSION};
use crate::profile::{CpsBoardProfile, CpsConfig, CpsRegion, CpsRotation};

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorCps => CpsMachine,
    new: CpsMachine::new,
    schema_version: CPS_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorCps {
    /// Applies complete Capcom CPS-1 / CPS-2 runtime configuration atomically, aligned 1:1 with
    /// `apps/web/src/abi/wasm-loader.ts::setCpsConfig`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_cps_config(
        &mut self,
        board: &str,
        rotation: &str,
        tate_rotate_controls: bool,
        players: u8,
        region: &str,
        qsound_echo: bool,
        dip_a: u8,
        dip_b: u8,
        dip_c: u8,
    ) {
        let cfg = CpsConfig {
            board: CpsBoardProfile::from_slug(board),
            rotation: CpsRotation::from_slug(rotation),
            tate_rotate_controls,
            players: CpsConfig::normalize_players(players),
            region: CpsRegion::from_slug(region),
            qsound_echo,
            dip_a,
            dip_b,
            dip_c,
        };
        let clear_rewind = self.bridge_mut().machine_mut().set_config(cfg);
        if clear_rewind {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Selects active CPS board profile (`"auto"`, `"cps1"`, `"cps1-qsound"`, `"cps2"`).
    pub fn set_cps_board(&mut self, board: &str) {
        let parsed = CpsBoardProfile::from_slug(board);
        let changed = self.bridge_mut().machine_mut().set_board(parsed);
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Selects TATE display rotation (`"normal"`, `"tate-cw"`, `"tate-ccw"`) and control rotation.
    pub fn set_cps_rotation(&mut self, rotation: &str, tate_rotate_controls: bool) {
        let parsed = CpsRotation::from_slug(rotation);
        self.bridge_mut()
            .machine_mut()
            .set_rotation(parsed, tate_rotate_controls);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects 2-player (`2`) or 4-player (`4`) cabinet routing.
    pub fn set_cps_players(&mut self, players: u8) {
        let changed = self.bridge_mut().machine_mut().set_players(players);
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Selects arcade hardware region (`"us"`, `"jp"`, `"eu"`).
    pub fn set_cps_region(&mut self, region: &str) {
        let parsed = CpsRegion::from_slug(region);
        let changed = self.bridge_mut().machine_mut().set_region(parsed);
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Alias matching `wasm-loader.ts` fallback `set_region`.
    pub fn set_region(&mut self, region: &str) {
        self.set_cps_region(region);
    }

    /// Enables or disables the clean-room HLE QSound echo/reverb delay line.
    pub fn set_cps_qsound_echo(&mut self, enabled: bool) {
        self.bridge_mut().machine_mut().set_qsound_echo(enabled);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Configures CPS-1 DIP switches A, B, and C (`0x00..=0xFF`, active-LOW).
    pub fn set_cps_dips(&mut self, dip_a: u8, dip_b: u8, dip_c: u8) {
        self.bridge_mut()
            .machine_mut()
            .set_dips(dip_a, dip_b, dip_c);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns JSON video/audio options consumed by `apps/web/src/abi/wasm-loader.ts`:
    /// `{"rotation":"normal"|"tate-cw"|"tate-ccw","tate_rotate_controls":bool,"qsound_echo":bool}`.
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options_json()
    }

    /// Exports raw bytes for a media slot (`0 = ROMSET`, `1 = 93C46 EEPROM / Board NVRAM`).
    pub fn export_media(&self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }
}
