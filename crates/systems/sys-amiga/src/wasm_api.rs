// SPDX-License-Identifier: MIT
//! Locked Phase 20 Hybrid WASM↔JS ABI export class (`WasmulatorAmiga`) matching EVERY
//! method signature, parameter order, slot ID, firmware key, and JSON schema locked in
//! Wave 1 (`#87`, `apps/web/src/abi/wasm-loader.ts`, `apps/web/src/worker/amiga-control.ts`).

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

use crate::machine::{AmigaMachine, AMIGA_SCHEMA_VERSION};
use crate::profile::{
    AmigaAudioFilterMode, AmigaConfig, AmigaDeinterlaceMode, AmigaModel, AmigaRegion,
};

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorAmiga => AmigaMachine,
    new: AmigaMachine::new_for_wasm,
    schema_version: AMIGA_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorAmiga {
    /// Atomically applies complete Commodore Amiga 500/1200 runtime configuration:
    /// - `model`: `"a500" | "a1200"`
    /// - `region`: `"pal" | "ntsc"`
    /// - `chip_ram_kb`: `512 | 1024 | 2048` (always `2048` on `a1200`)
    /// - `slow_ram_kb`: `0 | 512` (always `0` on `a1200`)
    /// - `fast_ram_mb`: `0 | 2 | 4 | 8`
    /// - `deinterlace_bob`: `false` = `"weave"`, `true` = `"bob"`
    /// - `audio_filter`: `"auto" | "on" | "off"`
    /// - `stereo_separation`: `0..=100`
    /// - `floppy_turbo`: `bool`
    /// - `cd32_pad`: `bool`
    #[allow(clippy::too_many_arguments)]
    pub fn set_amiga_config(
        &mut self,
        model: &str,
        region: &str,
        chip_ram_kb: u32,
        slow_ram_kb: u32,
        fast_ram_mb: u32,
        deinterlace_bob: bool,
        audio_filter: &str,
        stereo_separation: u32,
        floppy_turbo: bool,
        cd32_pad: bool,
    ) {
        let cfg = AmigaConfig {
            model: AmigaModel::from_slug(model).unwrap_or(AmigaModel::Amiga500),
            region: AmigaRegion::from_slug(region),
            chip_ram_kb: chip_ram_kb.min(u32::from(u16::MAX)) as u16,
            slow_ram_kb: slow_ram_kb.min(u32::from(u16::MAX)) as u16,
            fast_ram_mb: fast_ram_mb.min(u32::from(u8::MAX)) as u8,
            deinterlace: AmigaDeinterlaceMode::from_bob(deinterlace_bob),
            audio_filter: AmigaAudioFilterMode::from_slug(audio_filter),
            stereo_separation: stereo_separation.min(100) as u8,
            floppy_turbo,
            cd32_pad,
        };
        let clear_rewind = self.bridge_mut().machine_mut().set_config(cfg);
        if clear_rewind {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects active Amiga hardware model (`"a500" | "a1200"`) and Chip/Slow/Fast RAM capacities.
    pub fn set_amiga_model(
        &mut self,
        model: &str,
        chip_ram_kb: u32,
        slow_ram_kb: u32,
        fast_ram_mb: u32,
    ) {
        let m = AmigaModel::from_slug(model).unwrap_or(AmigaModel::Amiga500);
        let clear_rewind = self.bridge_mut().machine_mut().set_model(
            m,
            chip_ram_kb.min(u32::from(u16::MAX)) as u16,
            slow_ram_kb.min(u32::from(u16::MAX)) as u16,
            fast_ram_mb.min(u32::from(u8::MAX)) as u8,
        );
        if clear_rewind {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Switches PAL (`"pal"`, 50.00 Hz) vs NTSC (`"ntsc"`, 59.94 Hz) timing.
    pub fn set_amiga_region(&mut self, region: &str) {
        let reg = AmigaRegion::from_slug(region);
        let clear_rewind = self.bridge_mut().machine_mut().set_region(reg);
        if clear_rewind {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Shared fallback alias for [`Self::set_amiga_region`].
    pub fn set_region(&mut self, region: &str) {
        self.set_amiga_region(region);
    }

    /// Toggles Bob (`true`) vs Weave (`false`) deinterlacing live without resetting rewind.
    pub fn set_amiga_video_options(&mut self, deinterlace_bob: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_deinterlace(AmigaDeinterlaceMode::from_bob(deinterlace_bob));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Shared fallback alias for [`Self::set_amiga_video_options`].
    pub fn set_video_options(&mut self, deinterlace_bob: bool) {
        self.set_amiga_video_options(deinterlace_bob);
    }

    /// Updates A500 audio filter mode (`"auto" | "on" | "off"`) & headphone stereo separation (`0..=100`).
    pub fn set_amiga_audio_options(&mut self, audio_filter: &str, stereo_separation: u32) {
        self.bridge_mut().machine_mut().set_audio_options(
            AmigaAudioFilterMode::from_slug(audio_filter),
            stereo_separation.min(100) as u8,
        );
    }

    /// Enables or disables Paula MFM floppy turbo-seek speed live.
    pub fn set_amiga_floppy_turbo(&mut self, enabled: bool) {
        self.bridge_mut().machine_mut().set_floppy_turbo(enabled);
    }

    /// Enables or disables CD32 7-button serial shift pad protocol on Port 1 live.
    pub fn set_amiga_cd32_pad(&mut self, enabled: bool) {
        self.bridge_mut().machine_mut().set_cd32_pad(enabled);
    }

    /// Returns `true` when media slot `slot_id` (`0..=3 = DF0..DF3`, `4 = HDF0`) has unsaved writes.
    pub fn amiga_media_slot_dirty(&self, slot_id: u8) -> bool {
        self.bridge().machine().media_slot_dirty(slot_id)
    }

    /// Returns locked JSON CoW `.hdf` HDD overlay telemetry (`#87`):
    /// `{"mounted":bool,"dirty_blocks":u32,"total_overlay_bytes":u64,"base_size_bytes":u64}`.
    pub fn amiga_cow_stats_json(&self) -> String {
        self.bridge().machine().cow_stats_json()
    }

    /// Imports sparse `WCOV` v1 Copy-on-Write overlay bytes onto `HDF0` (`slot_id = 4`).
    /// Empty slice resets the overlay cleanly to 0 dirty blocks and clears rewind.
    pub fn import_cow_overlay(&mut self, slot_id: u8, overlay_bytes: &[u8]) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .import_cow_overlay(slot_id, overlay_bytes)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.bridge_mut().clear_rewind();
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Exports sparse `WCOV` v1 Copy-on-Write overlay bytes for `HDF0` (`slot_id = 4`).
    pub fn export_cow_overlay(&self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_cow_overlay(slot_id)
    }

    /// Exports persistent media bytes (`0..=3 = DF0..DF3 .adf`, `4 = HDF0 WCOV overlay`).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_media_bytes(slot_id)
    }

    /// Unmounts an optional BYO Kickstart ROM (`"amiga-kickstart"`), seamlessly reverting to
    /// clean-room HLE Kickstart and clearing rewind history.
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
