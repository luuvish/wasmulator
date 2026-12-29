// SPDX-License-Identifier: MIT
//! Clean-room NEC PC-8801mkII SR / PC-8801MA system engine (`wasmulator-pc88`).
//!
//! Exposes [`Pc88Machine`] implementing [`wasmulator_core_api::Machine`] and
//! [`wasmulator_core_api::DebugInspector`], plus [`WasmulatorPc88`] generated via
//! [`wasmulator_wasm_bridge::export_wasm_machine!`] alongside PC-88-specific WASM control plane
//! methods aligned 100% with `apps/web/src/abi/wasm-loader.ts`.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod cassette;
pub mod debug;
pub mod hle;
pub mod machine;
pub mod profile;
pub mod sub_cpu;
pub mod video;

pub use audio::{Pc88Audio, Pc88AudioState};
pub use bus::{Pc88Bus, Pc88InputPorts, Pc88IrqController};
pub use cassette::{build_t88_image, CassetteSaveState, Pc88Cassette, TapeFormat};
pub use hle::{build_synthetic_smoke_d88, smoke_addrs};
pub use machine::{Pc88Machine, PC88_SCHEMA_VERSION};
pub use profile::{
    firmware_ids, media_slots, Pc88BootMode, Pc88Config, Pc88Profile, PC88_DESCRIPTOR,
};
pub use sub_cpu::{HleSubDiskBios, PpiLink, SubCpuBus};
pub use video::{CrtcUpd3301, DmacUpd8257, HardwareAlu, Pc88Video};

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

wasmulator_wasm_bridge::export_wasm_machine!(
    pub struct WasmulatorPc88 => Pc88Machine,
    new: Pc88Machine::new,
    schema_version: PC88_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorPc88 {
    /// Selects the active NEC PC-8801 hardware profile (`"mk2sr"` / `"ma"`), boot mode
    /// (`"v2"` / `"v1h"` / `"v1s"` / `"n"`), and 200-line CRT scanlines toggle.
    pub fn set_pc88_profile(&mut self, profile: &str, mode: &str, scanlines_200: bool) {
        let p = Pc88Profile::from_slug(profile).unwrap_or(Pc88Profile::Mk2Sr);
        let m = Pc88BootMode::from_slug(mode).unwrap_or(Pc88BootMode::V2);
        self.bridge_mut()
            .machine_mut()
            .set_pc88_profile(p, m, scanlines_200);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Unmounts and clears an optional BYO firmware slot (`pc88-n88`, `pc88-n88-0..3`,
    /// `pc88-disk`, `pc88-kanji`), restoring clean-room HLE / embedded `jis-font` seamlessly.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Rewinds the mounted `.t88`/`.cmt` cassette tape back to block 0 / byte offset 0.
    pub fn cassette_rewind(&mut self) {
        self.bridge_mut().machine_mut().cassette_rewind();
    }

    /// Fast-forwards the mounted `.t88`/`.cmt` cassette tape to the next indexed block.
    pub fn cassette_fast_forward(&mut self) {
        self.bridge_mut().machine_mut().cassette_fast_forward();
    }

    /// Seeks the mounted `.t88`/`.cmt` cassette tape directly to `block_index`.
    pub fn cassette_seek(&mut self, block_index: u32) {
        let _ = self
            .bridge_mut()
            .machine_mut()
            .cassette_seek(block_index as usize);
    }

    /// Returns JSON cassette deck status matching `apps/web`'s `CassetteStatus` contract.
    pub fn cassette_status_json(&self) -> String {
        self.bridge().machine().cassette_status_json()
    }

    /// Exports raw bytes for a writable media slot (Floppy Drive 1 = `0`, Floppy Drive 2 = `1`).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_media_bytes(slot_id)
    }
}
