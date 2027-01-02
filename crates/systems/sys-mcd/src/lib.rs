// SPDX-License-Identifier: MIT
//! Complete clean-room Sega Mega-CD / Sega CD system engine (`wasmulator-mcd`,
//! `SystemId::Mcd = 31`):
//! - Composes `wasmulator-md` (`default-features = false`, zero `WasmulatorMd` export overhead)
//!   via monomorphized `MdExpansionBus` / `MdExpandedBus` / `MdExpandedZ80BusView` for Main
//!   Motorola 68000 (`7.67 MHz` NTSC / `7.60 MHz` PAL), Zilog Z80, Yamaha YM7101 VDP, YM2612 +
//!   SN76489 audio, and 2P/4P 3/6-button pads (`0x0180_0AFF`).
//! - Second `wasmulator-cpu-m68k` Sub-CPU @ `12.5 MHz` with `512 KiB` PRG-RAM (banked `128 KiB`
//!   Main windows + `WP` write-protect), `256 KiB` Shared Word RAM (`2M` ping-pong & `1M` dual
//!   `128 KiB` banks + hardware linear-to-VDP-tile cell swizzling), 12-bit Stopwatch, `INT3`
//!   Timer, Level 1–6 Sub IRQs (`GFX`, `MDINT`, `TIMER`, `CDD`, `CDC`, `SUBCODE`), and
//!   `COMFLAGS` / `COMCMD0..7` / `COMSTAT0..7` mailboxes.
//! - Gate Array Graphics ASIC: `2M` Word RAM Affine Stamp Rotation / Scaling Blitter (`16×16` &
//!   `32×32` stamps, `256×256` & `4096×4096` Stamp Maps, HFLIP/rotations, wrap/clip, per-scanline
//!   Trace Vector Table, cycle-paced `INT1` `GFX`) + hardware 1bpp→4bpp Font Color Expansion.
//! - Optical CD-ROM reusing `wasmulator-cdrom-drive` (`.cue`/`.bin`/`.chd`/`.iso`/`.m3u` +
//!   hot-swap), clean-room CDD `75 Hz` serial controller + hardware CD-DA fader, and Sanyo
//!   LC89510 CDC `16 KiB` ring buffer + DMA (PRG-RAM, Word RAM, PCM Wave RAM, Main/Sub Host).
//! - Reuses Phase 19 `wasmulator-sound-rf5c68` (`Rf5c68Variant::Rf5c164`, `12.5 MHz`) mixed with
//!   Red Book CD-DA + YM2612 + SN76489 into 48 kHz 16-tap+ SIMD windowed-Sinc `DrcResampler`.
//! - Internal `8 KiB` BRAM (`slot 1`) + optional `128 KiB` Backup RAM Cartridge (`slot 2`),
//!   Clean-Room HLE CD Boot Stub (`_CDBIOS`/`_CDBOOT`/`_BURAM`) + optional BYO BIOS
//!   (`mcd-bios-jp`, `mcd-bios-us`, `mcd-bios-eu`).
//! - `McdActionReplayDecoder` cheats, Dirty-Page Rewind, `WMLT` SaveState, Triple-CPU
//!   `DebugInspector`, built-in synthetic smoke cases, and [`WasmulatorMcd`] WASM export.

#![forbid(unsafe_code)]

pub mod asic;
pub mod bios_hle;
pub mod bram;
pub mod bus;
pub mod cdc;
pub mod cdd;
pub mod debug;
pub mod gate_array;
pub mod machine;
pub mod profile;
pub mod smoke_rom;

pub use asic::{swizzle_1m_cell_to_linear, write_pixel_nibble, McdAsic, PriorityMode};
pub use bios_hle::{
    build_hle_main_boot_rom, buram_fn, cdbios_fn, dispatch_sub_hle_trap, hle_trap,
    install_hle_sub_bios, install_hle_sub_bios_module, load_disc_ip_sp_hle, read_disc_bytes,
    sub_bios_entry, HleBootLoadResult, McdBiosSet, McdDiscHeader, MCD_HLE_TRAP_ADDR,
    MCD_IP_LOAD_ADDR, MCD_MAIN_RAM_HINT_VEC, MCD_MAIN_RAM_VINT_VEC, MCD_SP_LOAD_ADDR,
};
pub use bram::{
    bram_delete_file, bram_find_file, bram_list_files, bram_read_file, bram_stats, bram_write_file,
    format_bram, is_bram_formatted, BramFileEntry, McdBram, McdBramSaveState, BRAM_BLOCK_SIZE,
    BRAM_CART_SIZE_ID_128K, BRAM_FILENAME_LEN, BRAM_FORMAT_MAGIC_A, BRAM_FORMAT_MAGIC_B,
    BRAM_RECORD_HEADER_SIZE,
};
pub use bus::{
    dirty_page_base, peek_sub8, McdExpansion, McdM68kBus, McdM68kPeekBus, McdSubBus, McdSubPeekBus,
    MCD_MAIN_RAM_TOTAL_BYTES,
};
pub use cdc::{ctrl0, dma_dest, ifctrl, ifstat, McdCdc, McdCdcSaveState};
pub use cdd::{
    cdd_cmd, cdd_req, cdd_status, CddTickEvents, McdCdd, McdCddSaveState, CDDA_RING_FRAMES,
    CDD_FADER_MAX_VOLUME, MCD_SUBCODE_WORDS,
};
pub use debug::MCD_MEMORY_REGIONS;
pub use gate_array::{sub_irq, McdGateArray};
pub use machine::{McdMachine, MCD_SCHEMA_VERSION};
pub use profile::{
    descriptor_for_region, firmware_ids, media_slots, parse_mcd_pad_mode, McdConfig,
    McdDeinterlaceMode, McdEffectiveRegion, McdPadMode, McdRegion, McdVideoOptions,
    MCD_ACTIVE_MASTER_CYCLES_PER_LINE, MCD_BIOS_BYTES, MCD_BRAM_CART_BYTES,
    MCD_BRAM_INTERNAL_BYTES, MCD_CDC_RAM_BYTES, MCD_CDDA_SAMPLE_RATE_HZ, MCD_CDD_SECTOR_HZ,
    MCD_DEFAULT_REWIND_STRIDE, MCD_DESCRIPTOR, MCD_DISPLAY_HEIGHT, MCD_DISPLAY_MAX_HEIGHT,
    MCD_DISPLAY_MAX_WIDTH, MCD_DISPLAY_WIDTH, MCD_HBLANK_MASTER_CYCLES_PER_LINE,
    MCD_MAIN_M68K_CLOCK_DIV, MCD_MASTER_CYCLES_PER_LINE, MCD_NTSC_FPS_DEN, MCD_NTSC_FPS_NUM,
    MCD_NTSC_LINES_PER_FRAME, MCD_NTSC_MAIN_M68K_HZ, MCD_NTSC_MASTER_CLOCK_HZ, MCD_PAL_DESCRIPTOR,
    MCD_PAL_FPS_DEN, MCD_PAL_FPS_NUM, MCD_PAL_LINES_PER_FRAME, MCD_PAL_MAIN_M68K_HZ,
    MCD_PAL_MASTER_CLOCK_HZ, MCD_PCM_RAM_BYTES, MCD_PRG_RAM_BANK_BYTES, MCD_PRG_RAM_BYTES,
    MCD_RF5C164_CLOCK_HZ, MCD_SUB_M68K_CLOCK_HZ, MCD_TIMER_PRESCALER_CYCLES,
    MCD_WORD_RAM_BANK_BYTES, MCD_WORD_RAM_BYTES, MCD_Z80_CLOCK_DIV,
};
pub use smoke_rom::{
    build_synthetic_mcd_smoke_disc, build_synthetic_mcd_smoke_disc_for_case, smoke_addrs,
    McdSmokeCase, SyntheticMcdDisc,
};

#[cfg(feature = "wasm")]
use wasm_bindgen::prelude::wasm_bindgen;
#[cfg(feature = "wasm")]
use wasmulator_core_api::MemoryBlockStorage;

#[cfg(feature = "wasm")]
wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorMcd => McdMachine,
    new: McdMachine::new,
    schema_version: MCD_SCHEMA_VERSION
);

#[cfg(feature = "wasm")]
#[wasm_bindgen]
impl WasmulatorMcd {
    /// Applies combined Sega Mega-CD runtime configuration atomically, aligned 1:1 with `#12`
    /// (`apps/web/src/abi/wasm-loader.ts::setMcdConfig`).
    pub fn set_mcd_config(
        &mut self,
        region: &str,
        six_button: bool,
        deinterlace_bob: bool,
        composite_blend: bool,
        bram_cart_enabled: bool,
    ) {
        let cfg = McdConfig {
            region: McdRegion::parse_str(region),
            pad_mode: McdPadMode::from_six_button(six_button),
            video_options: McdVideoOptions {
                deinterlace_bob,
                composite_blend,
            },
            bram_cart_enabled,
        };
        let changed = self.bridge_mut().machine_mut().set_config(cfg);
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Selects Mega-CD region (`"auto"`, `"jp"`, `"us"`, `"eu"`).
    pub fn set_region(&mut self, region: &str) {
        let changed = self
            .bridge_mut()
            .machine_mut()
            .set_region(McdRegion::parse_str(region));
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Selects 3-button (`false`) or 6-button (`true`) controller protocol across Ports 1–4.
    pub fn set_pad_mode(&mut self, six_button: bool) {
        self.bridge_mut().machine_mut().set_pad_mode(six_button);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Configures Mega-CD video options (`deinterlace_bob`, `composite_blend`).
    pub fn set_mcd_video_options(&mut self, deinterlace_bob: bool, composite_blend: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(McdVideoOptions {
                deinterlace_bob,
                composite_blend,
            });
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Fallback alias matching `apps/web/src/abi/wasm-loader.ts::setMcdVideoOptions`.
    pub fn set_video_options(&mut self, deinterlace_bob: bool, composite_blend: bool) {
        self.set_mcd_video_options(deinterlace_bob, composite_blend);
    }

    /// Returns current Mega-CD video options serialized as JSON.
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options_json()
    }

    /// Enables or disables the `128 KiB` Backup RAM Cartridge (`$400000..=$7FFFFF`).
    pub fn set_mcd_bram_cart_enabled(&mut self, enabled: bool) {
        let changed = self
            .bridge_mut()
            .machine_mut()
            .set_bram_cart_enabled(enabled);
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Stages a companion `.cue` track file prior to calling [`Self::load_cue_manifest`].
    pub fn mount_cue_track(&mut self, name: &str, bytes: &[u8]) {
        self.bridge_mut()
            .machine_mut()
            .mount_cue_track(name, bytes.to_vec());
    }

    /// Parses a `.cue` manifest using previously staged track files and boots the disc.
    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), String> {
        self.bridge_mut()
            .machine_mut()
            .load_cue_manifest(cue_text)
            .map_err(|e| e.to_string())?;
        self.bridge_mut().clear_rewind();
        Ok(())
    }

    /// Parses a `.cue` manifest using previously staged track files and hot-swaps the disc
    /// without resetting CPU/RAM (`WH-05`).
    pub fn swap_cue_manifest(&mut self, cue_text: &str) -> Result<(), String> {
        self.bridge_mut()
            .machine_mut()
            .swap_cue_manifest(cue_text)
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps an in-memory optical disc image without resetting CPU/RAM.
    pub fn swap_disc(&mut self, bytes: &[u8], _writable: Option<bool>) -> Result<(), String> {
        let storage = Box::new(MemoryBlockStorage::new_read_only(bytes.to_vec()));
        self.bridge_mut()
            .machine_mut()
            .swap_disc(storage)
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps a large (>64 MiB) host-streamed Mega-CD disc (`FileReaderSync` or OPFS) wrapped
    /// in a `64 KiB × 256` LRU cache without copying into WASM linear memory.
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

    /// Exports persistent Backup RAM bytes for slot `1` (`8 KiB` Internal BRAM) or slot `2`
    /// (`128 KiB` Backup RAM Cartridge) for OPFS storage.
    pub fn export_media(&self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }

    /// Unmounts an optional BYO BIOS slot (`"mcd-bios-jp"`, `"mcd-bios-us"`, `"mcd-bios-eu"`),
    /// reverting to Clean-Room HLE CD Boot Stub.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), String> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| e.to_string())?;
        self.bridge_mut().clear_rewind();
        Ok(())
    }
}
