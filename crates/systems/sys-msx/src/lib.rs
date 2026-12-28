// SPDX-License-Identifier: MIT
//! Clean-room MSX / MSX2 / MSX2+ system engine (`wasmulator-msx`).
//!
//! Exposes [`MsxMachine`] implementing [`wasmulator_core_api::Machine`] and
//! [`wasmulator_core_api::DebugInspector`], plus [`WasmulatorMsx`] generated via
//! [`wasmulator_wasm_bridge::export_wasm_machine!`] alongside MSX-specific WASM control plane
//! methods aligned with `apps/web/src/abi/wasm-loader.ts`.

pub mod audio;
pub mod bus;
pub mod cassette;
pub mod debug;
pub mod machine;
pub mod megarom;
pub mod ppi;
pub mod profile;
pub mod rtc;
pub mod scc;
pub mod slots;
pub mod vdp;

pub use audio::MsxAudioMixer;
pub use bus::{MsxBus, MsxEvent, MsxJoystickPorts};
pub use machine::{MsxMachine, MSX_SCHEMA_VERSION};
pub use profile::{MsxConfig, MsxFdcKind, MsxProfile, MsxRegion, MSX_DESCRIPTOR};

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

wasmulator_wasm_bridge::export_wasm_machine!(
    pub struct WasmulatorMsx => MsxMachine,
    new: MsxMachine::new,
    schema_version: MSX_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorMsx {
    /// Unmounts and clears a previously loaded firmware slot from the live MSX machine.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }
    /// Selects the active MSX machine profile (`"msx1"`, `"msx2"`, `"msx2plus"`, `"korean-msx2"`,
    /// `"korean-msx2plus"`) and video timing region (`"ntsc"`, `"pal"`).
    pub fn set_msx_profile(&mut self, profile: &str, region: &str) {
        let p = MsxProfile::from_slug(profile).unwrap_or(MsxProfile::Msx2Plus);
        let r = MsxRegion::from_slug(region).unwrap_or(MsxRegion::Ntsc);
        self.bridge_mut().machine_mut().set_profile_and_region(p, r);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects the active MSX profile while keeping the current video region.
    pub fn set_profile(&mut self, profile: &str) {
        let region = self.bridge().machine().config().region;
        let p = MsxProfile::from_slug(profile).unwrap_or(MsxProfile::Msx2Plus);
        self.bridge_mut()
            .machine_mut()
            .set_profile_and_region(p, region);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects the active video region (`"ntsc"` or `"pal"`) while keeping the current profile.
    pub fn set_region(&mut self, region: &str) {
        let profile = self.bridge().machine().config().profile;
        let r = MsxRegion::from_slug(region).unwrap_or(MsxRegion::Ntsc);
        self.bridge_mut()
            .machine_mut()
            .set_profile_and_region(profile, r);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Rewinds the mounted `.cas` cassette tape back to block 0 / byte offset 0.
    pub fn cassette_rewind(&mut self) {
        self.bridge_mut().machine_mut().cassette_rewind();
    }

    /// Fast-forwards the mounted `.cas` cassette tape to the next block.
    pub fn cassette_fast_forward(&mut self) {
        self.bridge_mut().machine_mut().cassette_fast_forward();
    }

    /// Seeks the mounted `.cas` cassette tape directly to `block_index`.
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

    /// Exports raw bytes for a writable media slot (Floppy A/B `.dsk` or Game Master 2 SRAM).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_media_bytes(slot_id)
    }

    /// Returns `true` when an OPL4 PCM wavebank (BYO or open replacement) is currently loaded.
    pub fn opl4_wavebank_loaded(&self) -> bool {
        self.bridge().machine().opl4_wavebank_loaded()
    }

    /// Routes MSX Mouse protocol explicitly (`0` = Port A, `1` = Port B, `< 0` = automatic).
    pub fn set_mouse_port(&mut self, port: i8) {
        let opt = if port == 0 || port == 1 {
            Some(port as u8)
        } else {
            None
        };
        self.bridge_mut().machine_mut().set_mouse_port(opt);
    }

    /// Toggles MSX BIOS cassette fast-load hooks (`TAPION`/`TAPIN`/`TAPIOF`).
    pub fn set_cassette_fast_load(&mut self, enabled: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_cassette_fast_load(enabled);
    }

    /// Enables or disables optional MSX expansion audio chips (`MSX-AUDIO` Y8950 and
    /// `MoonSound` OPL4 FM + 512 KiB PCM SRAM).
    pub fn set_expansion_audio(&mut self, msx_audio: bool, moonsound: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_expansion_audio(msx_audio, moonsound);
    }
}
