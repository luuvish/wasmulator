// SPDX-License-Identifier: MIT
//! Locked Phase 20 Hybrid WASM↔JS ABI export class ([`WasmulatorC64`]) matching EVERY
//! method signature, parameter order, slot ID, and rewind invariant specified in `#87`
//! and `apps/web/src/abi/wasm-loader.ts`.

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

use crate::machine::{C64Machine, C64_SCHEMA_VERSION};
use crate::profile::{sid_model_from_slug, C64Config, C64Region};

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorC64 => C64Machine,
    new: C64Machine::new_for_wasm,
    schema_version: C64_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorC64 {
    /// Atomically applies all 7 locked Commodore 64 runtime configuration keys:
    /// - `region`: `"pal" | "ntsc"`
    /// - `sid_model`: `"6581" | "8580"`
    /// - `digi_boost`: `bool`
    /// - `show_borders`: `bool`
    /// - `joy_swap`: `bool`
    /// - `mouse_1351`: `bool`
    /// - `true_drive_1541`: `bool`
    #[allow(clippy::too_many_arguments)]
    pub fn set_c64_config(
        &mut self,
        region: &str,
        sid_model: &str,
        digi_boost: bool,
        show_borders: bool,
        joy_swap: bool,
        mouse_1351: bool,
        true_drive_1541: bool,
    ) {
        let cfg = C64Config {
            region: C64Region::from_slug(region),
            sid_model: sid_model_from_slug(sid_model),
            digi_boost,
            show_borders,
            joy_swap,
            mouse_1351,
            true_drive_1541,
        };
        let reset_occurred = self.bridge_mut().machine_mut().set_config(cfg);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects PAL (`6569`, `50.1245 Hz`) or NTSC (`6567R8`, `59.8261 Hz`) region and clears
    /// rewind history on reset.
    pub fn set_c64_region(&mut self, region: &str) {
        let reg = C64Region::from_slug(region);
        let reset_occurred = self.bridge_mut().machine_mut().set_region(reg);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Generic fallback alias for [`Self::set_c64_region`].
    pub fn set_region(&mut self, region: &str) {
        self.set_c64_region(region);
    }

    /// Selects MOS 6581 or MOS 8580 SID silicon revision and optional 8580 `digi_boost`.
    pub fn set_c64_sid(&mut self, sid_model: &str, digi_boost: bool) {
        let model = sid_model_from_slug(sid_model);
        self.bridge_mut().machine_mut().set_sid(model, digi_boost);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Enables or disables visible overscan borders (`384×272`/`384×242` vs `320×200`).
    pub fn set_c64_video_options(&mut self, show_borders: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(show_borders);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Generic fallback alias for [`Self::set_c64_video_options`].
    pub fn set_video_options(&mut self, show_borders: bool) {
        self.set_c64_video_options(show_borders);
    }

    /// Toggles Joystick Port 1 / Port 2 swap (`Alt+J`).
    pub fn set_c64_joy_swap(&mut self, joy_swap: bool) {
        self.bridge_mut().machine_mut().set_joy_swap(joy_swap);
    }

    /// Enables or disables Commodore 1351 proportional mouse (`SID POTX/POTY` + Port 1 buttons).
    pub fn set_c64_mouse_1351(&mut self, enabled: bool) {
        self.bridge_mut().machine_mut().set_mouse_1351(enabled);
    }

    /// Enables or disables cycle-synced Commodore 1541 floppy drive emulation, clearing rewind
    /// history when changed.
    pub fn set_c64_true_drive_1541(&mut self, enabled: bool) {
        let reset_occurred = self.bridge_mut().machine_mut().set_true_drive_1541(enabled);
        if reset_occurred {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns `true` when writable media slot `slot_id` (`1=DISK8`, `4=EASYFLASH`) has unsaved writes.
    pub fn c64_media_slot_dirty(&self, slot_id: u8) -> bool {
        self.bridge().machine().media_slot_dirty(slot_id)
    }

    /// Exports persistent bytes for writable media slots (`1=DISK8 .d64/.g64`, `4=EASYFLASH .crt`).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_media_bytes(slot_id)
    }

    /// Rewinds the mounted `.tap`/`.t64` datasette tape to the start.
    pub fn cassette_rewind(&mut self) {
        self.bridge_mut().machine_mut().cassette_rewind();
    }

    /// Fast-forwards the mounted `.tap`/`.t64` datasette tape to the next block/entry.
    pub fn cassette_fast_forward(&mut self) {
        self.bridge_mut().machine_mut().cassette_fast_forward();
    }

    /// Seeks the mounted `.tap`/`.t64` datasette tape to `offset` (block index or byte offset).
    pub fn cassette_seek(&mut self, offset: u32) {
        self.bridge_mut().machine_mut().cassette_seek(offset);
    }

    /// Returns JSON datasette status matching `apps/web/src/abi/wasm-loader.ts`'s `CassetteStatus`.
    pub fn cassette_status_json(&self) -> String {
        self.bridge().machine().cassette_status_json()
    }

    /// Clears an optional local BYO firmware slot (`"c64-kernal"`, `"c64-basic"`, `"c64-chargen"`,
    /// `"c64-1541"`), reverting seamlessly to clean-room HLE / embedded PETSCII font and clearing
    /// rewind history.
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
