// SPDX-License-Identifier: MIT
//! Locked Phase 19 Hybrid WASM↔JS ABI export class (`WasmulatorDos`) matching EVERY method,
//! parameter order, and camelCase JSON schema specified in board `#12` and
//! `apps/web/src/abi/wasm-loader.ts`.

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};
use wasmulator_core_api::MemoryBlockStorage;

use crate::machine::{DosMachine, DOS_SCHEMA_VERSION};
use crate::profile::{DosConfig, DosProfile};

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorDos => DosMachine,
    new: DosMachine::new_for_wasm,
    schema_version: DOS_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorDos {
    /// Applies complete IBM PC / MS-DOS runtime configuration atomically:
    /// `profile`: `"pcxt8086" | "pcat286" | "pc386dx"`, `ram_mb`: `1..=64` (clamped per profile),
    /// `cga_composite`: NTSC artifact decoder toggle, `use_wasm_jit`: Stage 2A WASM-JIT toggle.
    pub fn set_dos_config(
        &mut self,
        profile: &str,
        ram_mb: u8,
        cga_composite: bool,
        use_wasm_jit: bool,
    ) {
        let p = DosProfile::from_slug(profile).unwrap_or(DosProfile::Pc386Dx);
        let cfg = DosConfig {
            profile: p,
            ram_mb: p.clamp_ram_mb(ram_mb),
            cga_composite,
            use_wasm_jit,
        };
        let hw_changed = self.bridge_mut().machine_mut().set_config(cfg);
        if hw_changed {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().step_cycles(0);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects active DOS hardware profile (`"pcxt8086"`, `"pcat286"`, `"pc386dx"`) & RAM size.
    pub fn set_dos_profile(&mut self, profile: &str, ram_mb: u8) {
        let p = DosProfile::from_slug(profile).unwrap_or(DosProfile::Pc386Dx);
        let hw_changed = self.bridge_mut().machine_mut().set_profile(p, Some(ram_mb));
        if hw_changed {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().step_cycles(0);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Toggles mathematical NTSC CGA composite artifact-color decoding cleanly without reset.
    pub fn set_dos_video_options(&mut self, cga_composite: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_cga_composite(cga_composite);
        let _ = self.bridge_mut().step_cycles(0);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Enables or disables opt-in Stage 2A `jit-wasm` execution (default `false`).
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.bridge_mut().machine_mut().set_use_wasm_jit(enabled);
    }

    /// Returns `true` when media slot `slot_id` (`0`=FDD_A, `1`=FDD_B, `2`=HDD_C) has unflushed writes.
    pub fn dos_media_slot_dirty(&self, slot_id: u8) -> bool {
        self.bridge().machine().media_slot_dirty(slot_id)
    }

    /// Imports sparse `WCOV` v1 Copy-on-Write overlay bytes onto `HDD_C` (`slot_id = 2`; empty resets clean).
    pub fn import_cow_overlay(&mut self, slot_id: u8, overlay_bytes: &[u8]) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .import_cow_overlay(slot_id, overlay_bytes)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.bridge_mut().clear_rewind();
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Exports sparse `WCOV` v1 Copy-on-Write overlay bytes for `HDD_C` (`slot_id = 2`).
    pub fn export_cow_overlay(&self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_cow_overlay(slot_id)
    }

    /// Exports raw disk bytes for `FDD_A`/`FDD_B` (`0`/`1`) or sparse `WCOV` overlay bytes for `HDD_C` (`2`).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_media_bytes(slot_id)
    }

    /// Returns locked camelCase CoW HDD telemetry JSON:
    /// `{"mounted":bool,"dirtyBlocks":u32,"totalOverlayBytes":u64,"baseSizeBytes":u64}`.
    pub fn dos_cow_stats_json(&self) -> String {
        self.bridge().machine().cow_stats_json()
    }

    /// Returns locked camelCase Stage 2A `jit-wasm` telemetry JSON:
    /// `{"enabled":bool,"blocksCompiled":u64,"blocksExecuted":u64,"smcInvalidations":u64,"bailouts":u64}`.
    pub fn dos_jit_stats_json(&self) -> String {
        self.bridge().machine().jit_stats_json()
    }

    /// Stages a companion `.cue` track file (`disc.bin`, `track02.bin`, etc.) prior to [`Self::load_cue_manifest`].
    pub fn mount_cue_track(&mut self, name: &str, bytes: &[u8]) {
        self.bridge_mut()
            .machine_mut()
            .mount_cue_track(name, bytes.to_vec());
    }

    /// Parses a `.cue` manifest against previously staged tracks and mounts the CD-ROM on slot `3`.
    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .load_cue_manifest(cue_text)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.bridge_mut().clear_rewind();
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps a `.cue` manifest against previously staged tracks on slot `3` without resetting guest RAM (`WH-05`).
    pub fn swap_cue_manifest(&mut self, cue_text: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .swap_cue_manifest(cue_text)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps an in-memory CD-ROM image on slot `3` without resetting guest RAM.
    pub fn swap_disc(&mut self, bytes: &[u8], _writable: bool) -> Result<(), String> {
        let storage = Box::new(MemoryBlockStorage::new_read_only(bytes.to_vec()));
        self.bridge_mut()
            .machine_mut()
            .swap_disc(storage)
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps a large (>64 MiB) synchronous host-backed CD-ROM disc (`FileReaderSync` / OPFS)
    /// wrapped in a 64 KiB × 256 LRU cache without copying into WASM linear memory.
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

    /// Unmounts an optional BYO firmware slot (`"dos-bios"`, `"dos-vgabios"`), restoring clean-room HLE BIOS.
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
