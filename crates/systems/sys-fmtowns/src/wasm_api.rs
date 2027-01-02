// SPDX-License-Identifier: MIT
//! Locked Phase 19 Hybrid WASM↔JS ABI export class (`WasmulatorFmTowns`) matching EVERY
//! method signature, parameter order, and camelCase JSON schema in `apps/web/src/abi/wasm-loader.ts`
//! and `apps/web/src/worker/fmtowns-control.ts` (`#12`).

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};
use wasmulator_core_api::MemoryBlockStorage;

use crate::machine::{FmTownsMachine, FMTOWNS_SCHEMA_VERSION};
use crate::profile::{FmTownsConfig, FmTownsProfile, FmTownsScanlineMode};

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorFmTowns => FmTownsMachine,
    new: FmTownsMachine::new_for_wasm,
    schema_version: FMTOWNS_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorFmTowns {
    /// Atomically applies Fujitsu FM Towns runtime configuration:
    /// - `profile`: `"fmtowns16" | "fmtowns20" | "fmtowns33"`
    /// - `ram_mb`: `2..=32` (clamped: `fmtowns16 <= 6`, `fmtowns20 <= 10`, `fmtowns33 <= 32`)
    /// - `scanline_mode`: `"off" | "15khz" | "31khz"`
    /// - `use_wasm_jit`: `bool` (defaults to `false`)
    pub fn set_fmtowns_config(
        &mut self,
        profile: &str,
        ram_mb: u8,
        scanline_mode: &str,
        use_wasm_jit: bool,
    ) {
        let p = FmTownsProfile::from_slug(profile).unwrap_or(FmTownsProfile::FmTowns33);
        let cfg = FmTownsConfig {
            profile: p,
            ram_mb: p.clamp_ram_mb(ram_mb),
            scanline_mode: FmTownsScanlineMode::from_slug(scanline_mode),
            use_wasm_jit,
        };
        let clear_rewind = self.bridge_mut().machine_mut().set_config(cfg);
        if clear_rewind {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().step_cycles(0);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects active FM Towns profile (`"fmtowns16" | "fmtowns20" | "fmtowns33"`) and RAM in MiB.
    pub fn set_fmtowns_profile(&mut self, profile: &str, ram_mb: u8) {
        let p = FmTownsProfile::from_slug(profile).unwrap_or(FmTownsProfile::FmTowns33);
        let clear_rewind = self
            .bridge_mut()
            .machine_mut()
            .set_profile(p, p.clamp_ram_mb(ram_mb));
        if clear_rewind {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().step_cycles(0);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Sets optional CRT scanline mode (`"off" | "15khz" | "31khz"`) without clearing rewind.
    pub fn set_fmtowns_video_options(&mut self, scanline_mode: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_scanline_mode(FmTownsScanlineMode::from_slug(scanline_mode));
        let _ = self.bridge_mut().step_cycles(0);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Enables or disables opt-in Stage 2A `jit-wasm` execution (defaults to `false`).
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.bridge_mut().machine_mut().set_use_wasm_jit(enabled);
    }

    /// Returns `true` when media slot `slot_id` (`1=FDD0`, `2=FDD1`, `3=HDD0`, `4=CMOS`) is dirty.
    pub fn fmtowns_media_slot_dirty(&self, slot_id: u8) -> bool {
        self.bridge().machine().media_slot_dirty(slot_id)
    }

    /// Imports sparse `WCOV` Copy-on-Write overlay bytes onto SCSI HDD slot `3`
    /// (empty slice resets overlay to 0 dirty blocks).
    pub fn import_cow_overlay(&mut self, slot_id: u8, overlay_bytes: &[u8]) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .import_cow_overlay(slot_id, overlay_bytes)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.bridge_mut().clear_rewind();
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Exports sparse `WCOV` Copy-on-Write overlay bytes for SCSI HDD slot `3`.
    pub fn export_cow_overlay(&self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_cow_overlay(slot_id)
    }

    /// Returns locked camelCase JSON SCSI CoW HDD telemetry:
    /// `{"mounted":bool,"dirtyBlocks":u32,"totalOverlayBytes":u64,"baseSizeBytes":u64}`.
    pub fn fmtowns_cow_stats_json(&self) -> String {
        self.bridge().machine().cow_stats_json()
    }

    /// Returns locked camelCase JSON Stage 2A `jit-wasm` telemetry:
    /// `{"enabled":bool,"blocksCompiled":u64,"blocksExecuted":u64,"smcInvalidations":u64,"bailouts":u64}`.
    pub fn fmtowns_jit_stats_json(&self) -> String {
        self.bridge().machine().jit_stats_json()
    }

    /// Stages a companion `.cue` track file (`name`, `bytes`) prior to [`Self::load_cue_manifest`].
    pub fn mount_cue_track(&mut self, name: &str, bytes: &[u8]) {
        self.bridge_mut()
            .machine_mut()
            .mount_cue_track(String::from(name), bytes.to_vec());
    }

    /// Parses a `.cue` manifest using previously staged track files and mounts it into CD-ROM slot `0`.
    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .load_cue_manifest(cue_text)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.bridge_mut().clear_rewind();
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Parses a `.cue` manifest using previously staged track files and hot-swaps CD-ROM slot `0`
    /// without resetting CPU or guest RAM (`WH-05`).
    pub fn swap_cue_manifest(&mut self, cue_text: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .swap_cue_manifest(cue_text)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps an in-memory FM Towns CD-ROM disc in slot `0` without resetting RAM.
    pub fn swap_disc(&mut self, bytes: &[u8], _writable: bool) -> Result<(), String> {
        let storage = Box::new(MemoryBlockStorage::new_read_only(bytes.to_vec()));
        self.bridge_mut()
            .machine_mut()
            .swap_disc(storage)
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps a large (`>64 MiB`) synchronous host-backed FM Towns CD-ROM disc via
    /// `FileReaderSync` / OPFS wrapped in a 64 KiB × 256 LRU cache without copying into WASM memory.
    #[cfg(target_arch = "wasm32")]
    pub fn swap_host_disc(&mut self, handle: u32, byte_len: f64) -> Result<(), String> {
        if !(0.0..=9_007_199_254_740_991.0).contains(&byte_len) || byte_len.fract() != 0.0 {
            return Err(String::from(
                "invalid host disc byte_len (expected non-negative safe integer)",
            ));
        }
        let host = wasmulator_wasm_abi::HostBlockStorage::new(
            handle,
            byte_len as u64,
            false,
            wasmulator_wasm_abi::WasmExternBlockCallbacks,
        );
        let cached = wasmulator_runtime::LruBlockCache::new(
            host,
            wasmulator_runtime::DEFAULT_WASM_CACHE_BLOCKS,
        );
        self.bridge_mut()
            .machine_mut()
            .swap_disc(Box::new(cached))
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Exports persistent media bytes (`1=FDD0`, `2=FDD1`, `3=HDD0 WCOV overlay`, `4=8 KiB CMOS`).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_media_bytes(slot_id)
    }

    /// Unmounts an optional local BYO firmware slot (`fmtowns-sys`, `fmtowns-dos`, `fmtowns-f20`,
    /// `fmtowns-fnt`), seamlessly reverting to clean-room HLE Towns BIOS & embedded `jis-font`
    /// and clearing rewind history (`WH-04b`).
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
