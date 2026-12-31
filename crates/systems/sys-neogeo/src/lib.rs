// SPDX-License-Identifier: MIT
//! Complete clean-room SNK Neo Geo (AES / MVS) system engine (`wasmulator-neogeo`,
//! `SystemId::NeoGeo = 18`):
//! - [`profile`]: AES (`59.5995 Hz`) / MVS (`59.1856 Hz`) timing constants, [`NeoGeoConfig`],
//!   [`NeoGeoMachineMode`], [`NeoGeoRegion`], [`NeoGeoBiosMode`], locked 2P arcade button bits,
//!   media/firmware slots, and authoritative [`NEOGEO_DESCRIPTOR`] / [`NEOGEO_MVS_DESCRIPTOR`].
//! - [`storage`]: Strictly unencrypted `.neo` container, PKZIP STORE P/C/S/M/V bundle, and raw
//!   P-ROM loader with `> 64 MiB` zero-copy `BlockStorage` streaming via a fast **64 KiB**
//!   set-associative Rust LRU cache and zero-`dyn` [`VromLruReader`] (`AdpcmRomRead`).
//! - [`lspc2`]: 100% sprite-driven LSPC2 Video Engine (`320×224` / `304×224` overscan crop,
//!   380 hardware sprites, `96`/line limit toggle, sticky horizontal chaining, clean-room exact
//!   4-bit X & 8-bit Y shrink, 4/8-frame auto-animation, `40×32` Fix layer, dual-bank `2×4096`
//!   Palette RAM + shadow/dark bit, and 32-bit reloadable scanline raster pixel timer IRQ).
//! - [`audio`]: Yamaha YM2610 (OPNB: 4-ch FM + 3-ch SSG + 6-ch ADPCM-A + 1-ch Delta-T ADPCM-B)
//!   streaming directly from V-ROM LRU into 48 kHz 16-tap+ SIMD windowed-Sinc `DrcResampler`.
//! - [`bus`], [`rtc`], [`input`], [`hle_bios`]: 68000 @ `12 MHz` + Z80A @ `4 MHz` (4 M-ROM
//!   bank windows + NMI command latch), `μPD4990A` calendar RTC, hardware watchdog, AES Memory
//!   Card (2 KiB) & MVS Backup NVRAM (64 KiB), and Clean-Room HLE BIOS + optional BYO `neogeo-bios`.
//! - [`machine`], [`debug`], [`smoke_rom`]: [`NeoGeoMachine`] (`Machine` + Dual-CPU
//!   `DebugInspector`), built-in clean-room [`build_synthetic_smoke_rom`], and [`WasmulatorNeoGeo`]
//!   Hybrid ABI WASM export aligned 100% with `apps/web/src/abi/wasm-loader.ts`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod audio;
pub mod bus;
pub mod debug;
pub mod hle_bios;
pub mod input;
pub mod lspc2;
pub mod machine;
pub mod profile;
pub mod rtc;
pub mod smoke_rom;
pub mod storage;

pub use audio::{NeoGeoAudio, NeoGeoAudioSaveState};
pub use bus::{
    NeoGeoBus, Z80BusView, Z80PeekBus, DEFAULT_Z80_BANKS, NEOGEO_WATCHDOG_TIMEOUT_CYCLES,
};
pub use debug::NEOGEO_MEMORY_REGIONS;
pub use hle_bios::{
    bios_entries, bios_ram, build_clean_room_hle_bios, build_clean_room_sfix_rom,
    build_clean_room_sm1_rom, encode_sfix_tile, NEOGEO_SFIX_BYTES, NEOGEO_SM1_BYTES,
};
pub use input::NeoGeoInput;
pub use lspc2::{
    lspc_irq, map_y_shrink, neogeo_color_to_rgba_u32, Lspc2, Lspc2SaveState, LSPC2_BACKDROP_INDEX,
    LSPC2_MAX_SPRITES, LSPC2_PALETTE_ENTRIES, LSPC2_SCANLINE_SPRITE_LIMIT, LSPC2_VRAM_HIGH_WORDS,
    LSPC2_VRAM_LOW_WORDS, X_SHRINK_TABLE,
};
pub use machine::{NeoGeoMachine, NEOGEO_SCHEMA_VERSION};
pub use profile::{
    firmware_ids, media_slots, neogeo_button_bits, NeoGeoBiosMode, NeoGeoConfig, NeoGeoMachineMode,
    NeoGeoRegion, NEOGEO_ACTIVE_LINE_END, NEOGEO_ACTIVE_LINE_START, NEOGEO_ACTIVE_PIXELS_PER_LINE,
    NEOGEO_AES_FPS_DEN, NEOGEO_AES_FPS_NUM, NEOGEO_AES_MASTER_CLOCK_HZ, NEOGEO_AES_YM2610_CLOCK_HZ,
    NEOGEO_BIOS_BYTES, NEOGEO_DESCRIPTOR, NEOGEO_DISPLAY_CROPPED_WIDTH, NEOGEO_DISPLAY_HEIGHT,
    NEOGEO_DISPLAY_WIDTH, NEOGEO_HBLANK_PIXELS_PER_LINE, NEOGEO_LINES_PER_FRAME,
    NEOGEO_M68K_CLOCK_HZ, NEOGEO_M68K_CYCLES_PER_LINE, NEOGEO_MEMCARD_BYTES, NEOGEO_MVS_DESCRIPTOR,
    NEOGEO_MVS_FPS_DEN, NEOGEO_MVS_FPS_NUM, NEOGEO_MVS_MASTER_CLOCK_HZ, NEOGEO_MVS_YM2610_CLOCK_HZ,
    NEOGEO_NVRAM_BYTES, NEOGEO_PIXELS_PER_LINE, NEOGEO_TIMER_VBLANK_RELOAD_LINE,
    NEOGEO_VBLANK_IRQ_LINE, NEOGEO_VCOUNTER_START, NEOGEO_WRAM_BYTES,
    NEOGEO_YM2610_CYCLES_PER_LINE, NEOGEO_Z80_CLOCK_HZ, NEOGEO_Z80_CYCLES_PER_LINE,
    NEOGEO_Z80_RAM_BYTES,
};
pub use rtc::Upd4990aRtc;
pub use smoke_rom::{
    build_synthetic_smoke_rom, encode_crom_tile, pack_unencrypted_neo_container, smoke_addrs,
};
pub use storage::{
    CromLayout, NeoGeoCartMetadata, NeoGeoCartridge, RomExtent, RomLruCache, RomLruStats,
    SharedBlockSource, StreamRegion, VromLruReader, LRU_LINE_BYTES, NEO_HEADER_BYTES,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use alloc::string::{String, ToString};
    use alloc::vec::Vec;
    use wasm_bindgen::prelude::wasm_bindgen;

    use crate::machine::{NeoGeoMachine, NEOGEO_SCHEMA_VERSION};
    use crate::profile::{NeoGeoBiosMode, NeoGeoConfig, NeoGeoMachineMode, NeoGeoRegion};

    wasmulator_wasm_abi::export_wasm_machine!(
        pub struct WasmulatorNeoGeo => NeoGeoMachine,
        new: NeoGeoMachine::new,
        schema_version: NEOGEO_SCHEMA_VERSION
    );

    #[wasm_bindgen]
    impl WasmulatorNeoGeo {
        /// Applies combined SNK Neo Geo runtime configuration atomically, matching
        /// `apps/web/src/abi/wasm-loader.ts::setNeoGeoConfig`.
        pub fn set_neogeo_config(
            &mut self,
            machine_mode: &str,
            region: &str,
            crop_overscan: bool,
            sprite_limit: bool,
            bios_mode: &str,
            dip_switches: u8,
        ) {
            let next = NeoGeoConfig {
                machine_mode: NeoGeoMachineMode::parse_str(machine_mode),
                region: NeoGeoRegion::parse_str(region),
                crop_overscan,
                sprite_limit,
                bios_mode: NeoGeoBiosMode::parse_str(bios_mode),
                dip_switches,
            };
            let changed = self.bridge_mut().machine_mut().set_config(next);
            if changed {
                self.bridge_mut().clear_rewind();
            } else {
                let _ = self.bridge_mut().memory_epoch();
            }
        }

        /// Selects AES (`"aes"`, `59.5995 Hz`) vs MVS (`"mvs"`, `59.1856 Hz`) hardware mode.
        pub fn set_neogeo_machine_mode(&mut self, machine_mode: &str) {
            let mode = NeoGeoMachineMode::parse_str(machine_mode);
            let changed = self.bridge_mut().machine_mut().set_machine_mode(mode);
            if changed {
                self.bridge_mut().clear_rewind();
            } else {
                let _ = self.bridge_mut().memory_epoch();
            }
        }

        /// Selects BIOS territory (`"us"`, `"jp"`, `"eu"`).
        pub fn set_neogeo_region(&mut self, region: &str) {
            let reg = NeoGeoRegion::parse_str(region);
            let changed = self.bridge_mut().machine_mut().set_region(reg);
            if changed {
                self.bridge_mut().clear_rewind();
            } else {
                let _ = self.bridge_mut().memory_epoch();
            }
        }

        /// Fallback region setter alias called by `apps/web/src/abi/wasm-loader.ts`.
        pub fn set_region(&mut self, region: &str) {
            self.set_neogeo_region(region);
        }

        /// Configures Neo Geo overscan crop (`304×224` vs `320×224`) and `96`/line sprite limit.
        pub fn set_neogeo_video_options(&mut self, crop_overscan: bool, sprite_limit: bool) {
            self.bridge_mut()
                .machine_mut()
                .set_video_options(crop_overscan, sprite_limit);
            let _ = self.bridge_mut().memory_epoch();
        }

        /// Fallback video options alias called by `apps/web/src/abi/wasm-loader.ts`.
        pub fn set_video_options(&mut self, crop_overscan: bool, sprite_limit: bool) {
            self.set_neogeo_video_options(crop_overscan, sprite_limit);
        }

        /// Returns current Neo Geo video options serialized as JSON:
        /// `{"crop_overscan":bool,"sprite_limit":bool}`.
        pub fn video_options_json(&self) -> String {
            self.bridge().machine().video_options_json()
        }

        /// Selects BIOS mode (`"auto"`, `"hle"`, `"bios"`).
        pub fn set_neogeo_bios_mode(&mut self, bios_mode: &str) {
            let mode = NeoGeoBiosMode::parse_str(bios_mode);
            let changed = self.bridge_mut().machine_mut().set_bios_mode(mode);
            if changed {
                self.bridge_mut().clear_rewind();
            } else {
                let _ = self.bridge_mut().memory_epoch();
            }
        }

        /// Sets MVS 8-bit hardware DIP switches (`0..=255`).
        pub fn set_neogeo_dip_switches(&mut self, dip_switches: u8) {
            self.bridge_mut()
                .machine_mut()
                .set_dip_switches(dip_switches);
            let _ = self.bridge_mut().memory_epoch();
        }

        /// Exports raw bytes for a persistent slot (`1 = AES Memory Card 2 KiB`, `2 = MVS NVRAM 64 KiB`).
        pub fn export_media(&self, slot_id: u8) -> Vec<u8> {
            self.bridge().machine().export_media_bytes(slot_id)
        }

        /// Unmounts optional local BYO `"neogeo-bios"`, reverting seamlessly to Clean-Room HLE BIOS.
        pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), String> {
            self.bridge_mut()
                .machine_mut()
                .clear_firmware(slot_id)
                .map_err(|e| e.to_string())?;
            self.bridge_mut().clear_rewind();
            Ok(())
        }
    }
}

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorNeoGeo;
