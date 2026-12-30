// SPDX-License-Identifier: MIT
//! Clean-room NEC PC-9801 / PC-9821 system engine (`wasmulator-pc98`, `SystemId::Pc98 = 14`).
//!
//! Exposes [`Pc98Machine`] implementing [`wasmulator_core_api::Machine`] and
//! [`wasmulator_core_api::DebugInspector`], plus [`WasmulatorPc98`] generated via
//! [`wasmulator_wasm_bridge::export_wasm_machine!`] alongside the locked Phase 13
//! PC-98 WebAssembly control plane aligned 100% with `apps/web`.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod chipset;
pub mod cow;
pub mod debug;
pub mod hle_bios;
pub mod machine;
pub mod profile;
pub mod storage;
pub mod video;

pub use audio::{Cs4231Codec, Pc98Audio, Pc98AudioState, Pc98JoypadIo, Pcm86Fifo};
pub use bus::{Pc98Bus, Pc98BusState};
pub use chipset::{
    irq, Dma8237, DualPic, Pc98BusMouse, Pc98Chipset, Pc98Keyboard, Pic8259, Pit8253, RtcUpd4990a,
};
pub use cow::{CowBlockStorage, CowOverlayStats, COW_BLOCK_SIZE, WCOV_MAGIC};
pub use debug::PC98_MEMORY_REGIONS;
pub use hle_bios::{build_hle_bios_rom, HLE_BIOS_ROM_BYTES};
pub use machine::{Pc98Machine, PC98_SCHEMA_VERSION};
pub use profile::{
    firmware_ids, firmware_sizes, media_slots, Pc98Config, Pc98Profile, Pc98SoundBoard,
    ResolvedSoundBoard, PC98_DESCRIPTOR, PC98_DESCRIPTOR_31K,
};
pub use storage::{probe_hdd_geometry, HddGeometry, Pc98Storage, Pc98StorageState};
pub use video::{
    EgcState, Pc98Video, Pc98VideoState, Upd7220, AVRAM_BYTES, CGRAM_BYTES, GVRAM_TOTAL_BYTES,
    PEGC_VRAM_BYTES, TVRAM_BYTES,
};

use std::cell::RefCell;

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};
use wasmulator_core_api::{BlockStorage, Machine, StorageError};
use wasmulator_runtime_common::{LruBlockCache, DEFAULT_WASM_CACHE_BLOCKS};

// Zero-`unsafe`, `Send`-safe handle registry for JS `FileReaderSync` host read callbacks
// on single-threaded `wasm32` Web Workers.
thread_local! {
    static HOST_READ_FNS: RefCell<Vec<Option<js_sys::Function>>> = const { RefCell::new(Vec::new()) };
}

fn register_host_read_fn(read_fn: js_sys::Function) -> usize {
    HOST_READ_FNS.with(|cell| {
        let mut table = cell.borrow_mut();
        for (idx, slot) in table.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(read_fn);
                return idx;
            }
        }
        let idx = table.len();
        table.push(Some(read_fn));
        idx
    })
}

fn unregister_host_read_fn(handle: usize) {
    HOST_READ_FNS.with(|cell| {
        let mut table = cell.borrow_mut();
        if let Some(slot) = table.get_mut(handle) {
            *slot = None;
        }
    });
}

/// Zero-`unsafe` `BlockStorage` backed by a JS `(offset: bigint, out: Uint8Array) => number`
/// callback (e.g., Web Worker `FileReaderSync`), wrapped in `LruBlockCache` for `>64 MiB`
/// HDD (`.hdi`/`.nhd`/`.thd`) and CD-ROM (`.iso`/`.chd`) streaming.
struct JsReadFnBlockStorage {
    handle: usize,
    total_len: u64,
}

impl JsReadFnBlockStorage {
    fn new(size_bytes: u64, read_fn: js_sys::Function) -> Self {
        Self {
            handle: register_host_read_fn(read_fn),
            total_len: size_bytes,
        }
    }
}

impl Drop for JsReadFnBlockStorage {
    fn drop(&mut self) {
        unregister_host_read_fn(self.handle);
    }
}

impl BlockStorage for JsReadFnBlockStorage {
    #[inline]
    fn len(&self) -> u64 {
        self.total_len
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset > self.total_len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.total_len,
            });
        }
        if out.is_empty() || offset == self.total_len {
            return Ok(0);
        }
        let avail = (self.total_len - offset).min(out.len() as u64) as usize;
        let to_read = avail.min(u32::MAX as usize);
        let handle = self.handle;

        HOST_READ_FNS.with(|cell| {
            let table = cell.borrow();
            let func = table
                .get(handle)
                .and_then(Option::as_ref)
                .ok_or_else(|| StorageError::Io(String::from("host read callback released")))?;

            let js_buf = js_sys::Uint8Array::new_with_length(to_read as u32);
            let res = func
                .call2(&JsValue::NULL, &JsValue::from(offset), &js_buf)
                .map_err(|e| StorageError::Io(format!("host read_fn threw: {e:?}")))?;
            let n_f64 = res.as_f64().unwrap_or(0.0);
            if !n_f64.is_finite() || n_f64 < 0.0 {
                return Err(StorageError::Io(String::from(
                    "host read_fn returned invalid byte count",
                )));
            }
            let n = (n_f64 as usize).min(to_read);
            if n > 0 {
                js_buf.subarray(0, n as u32).copy_to(&mut out[..n]);
            }
            Ok(n)
        })
    }
}

wasmulator_wasm_bridge::export_wasm_machine!(
    pub struct WasmulatorPc98 => Pc98Machine,
    new: Pc98Machine::new,
    schema_version: PC98_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorPc98 {
    /// Selects active PC-98 hardware profile (`"pc9801vm"`, `"pc9801vx"`, `"pc9821"`),
    /// sound board override (`"auto"`, `"26k"`, `"86"`, `"86-cs4231"`), and 24 kHz scanlines.
    ///
    /// Clears native rewind history only when `profile` or `sound_board` actually changes
    /// (preserving rewind history across `scanlines_24k`-only toggles) and immediately
    /// refreshes the presented framebuffer so paused displays update instantaneously.
    pub fn set_pc98_profile(&mut self, profile: &str, sound_board: &str, scanlines_24k: bool) {
        let p = Pc98Profile::from_slug(profile).unwrap_or(Pc98Profile::Pc9821);
        let sb = Pc98SoundBoard::from_slug(sound_board).unwrap_or(Pc98SoundBoard::Auto);
        let prev = self.bridge().machine().config();
        let hardware_changed = prev.profile != p || prev.sound_board != sb;
        let scanlines_changed = prev.scanlines_24k != scanlines_24k;
        self.bridge_mut()
            .machine_mut()
            .set_pc98_profile(p, sb, scanlines_24k);
        if hardware_changed {
            self.bridge_mut().clear_rewind();
        }
        if hardware_changed || scanlines_changed {
            let _ = self.bridge_mut().step_cycles(0);
        }
    }

    /// Unmounts an optional BYO firmware slot (`pc98-bios`, `pc98-font`, `pc98-sound`, `pc98-itf`),
    /// restoring clean-room HLE BIOS / embedded `jis-font`.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Returns the number of sub-disks inside floppy `slot_id` (`0` = FDD0, `1` = FDD1).
    pub fn pc98_disk_count(&self, slot_id: u8) -> u32 {
        self.bridge().machine().disk_count(slot_id)
    }

    /// Returns the currently selected sub-disk index in floppy `slot_id` (`0` = FDD0, `1` = FDD1).
    pub fn pc98_current_disk(&self, slot_id: u8) -> u32 {
        self.bridge().machine().current_disk(slot_id)
    }

    /// Selects sub-disk `disk_index` inside a multi-disk `.d88` on floppy `slot_id`.
    pub fn pc98_select_disk(&mut self, slot_id: u8, disk_index: u32) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .select_disk(slot_id, disk_index as usize)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Returns a JSON array of trimmed sub-disk titles for floppy `slot_id`.
    pub fn pc98_disk_names_json(&self, slot_id: u8) -> String {
        self.bridge().machine().disk_names_json(slot_id)
    }

    /// Returns `true` when media `slot_id` (`0`=FDD0, `1`=FDD1, `2`=HDD0) has unflushed writes.
    pub fn pc98_media_slot_dirty(&self, slot_id: u8) -> bool {
        self.bridge().machine().media_slot_dirty(slot_id)
    }

    /// Exports raw disk bytes for FDD0/FDD1 (`0`/`1`) or sparse `WCOV` overlay bytes for HDD0 (`2`).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_media_bytes(slot_id)
    }

    /// Imports sparse `WCOV` Copy-on-Write overlay bytes onto HDD slot `2` (0-len resets overlay clean).
    pub fn import_cow_overlay(&mut self, slot_id: u8, overlay_bytes: &[u8]) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .import_cow_overlay(slot_id, overlay_bytes)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Exports sparse `WCOV` Copy-on-Write overlay bytes for HDD slot `2`.
    pub fn export_cow_overlay(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_cow_overlay(slot_id)
    }

    /// Mounts a large (`>64 MiB`) synchronous host-backed HDD (slot `2`) or CD-ROM (slot `3`)
    /// via JS `FileReaderSync` callback `(offset: bigint, out: Uint8Array) => number`, wrapped
    /// in a 64 KiB × 256 (16 MiB) LRU cache (and sparse `WCOV` CoW overlay for HDD slot `2`).
    pub fn mount_host_media(
        &mut self,
        slot_id: u8,
        size_bytes: u64,
        read_fn: js_sys::Function,
    ) -> Result<(), JsValue> {
        let host = JsReadFnBlockStorage::new(size_bytes, read_fn);
        let cached = LruBlockCache::new(host, DEFAULT_WASM_CACHE_BLOCKS);
        self.bridge_mut()
            .machine_mut()
            .mount_media(slot_id, Box::new(cached))
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.bridge_mut().clear_rewind();
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Returns JSON CoW HDD telemetry:
    /// `{"mounted":bool,"dirtyBlocks":u32,"totalOverlayBytes":u32,"baseSizeBytes":u64}`.
    pub fn pc98_cow_stats_json(&self) -> String {
        self.bridge().machine().cow_stats_json()
    }

    /// Returns JSON Stage 2 `runtime-jit` telemetry:
    /// `{"enabled":bool,"blocksCompiled":u64,"blocksExecuted":u64,"smcInvalidations":u64,"bailouts":u64}`.
    pub fn pc98_jit_stats_json(&self) -> String {
        self.bridge().machine().jit_stats_json()
    }
}
