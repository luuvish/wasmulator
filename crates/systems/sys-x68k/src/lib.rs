// SPDX-License-Identifier: MIT
//! Complete clean-room Sharp X68000 / X68030 system engine (`wasmulator-x68k`):
//! - [`profile`]: Profiles (`X68000Ace` 10 MHz, `X68000Xvi` 16 MHz, `X68030` 25 MHz MC68030 +
//!   PMMU + MC68881/68882 FPU), `X68K_DESCRIPTOR` (`SystemId::X68k = 13`), media/firmware slots.
//! - [`bus`]: 24-bit / 32-bit bus with 4 KiB Fastmem page tables, Dirty-Page write-watch bits,
//!   MC68030 PMMU `mmu_epoch()` Fastmem invalidation, 2–12 MiB Main RAM + 4 MiB 32-bit High RAM.
//! - [`video`]: Programmable CRTC (`R00`–`R23`, dynamic `256×256`–`1024×512`, `R09` raster IRQ),
//!   4-plane `1024×1024` TVRAM, `512 KiB` GVRAM (`16c/256c/65536c/1024×1024`), Cynthia 128 sprites
//!   & dual `BG0`/`BG1`, Vicon priority & half-color translucency, live layer toggles.
//! - [`mfp`], [`dmac`], [`peripherals`]: Motorola MC68901 MFP, Hitachi HD63450 4-channel DMAC,
//!   Ricoh RP5C15 RTC, Intel i8255 PPI, Zilog Z8530 SCC, System Port, 16 KiB Battery SRAM.
//! - [`audio`]: Yamaha YM2151 OPM + OKI MSM6258 ADPCM (DMAC Ch3) -> 48 kHz SIMD windowed-Sinc DRC.
//! - [`storage`]: Dual writable `.xdf`/`.dim` FDD (`Upd765`) + SASI/SCSI HDD (`CowBlockStorage` `WCOV`).
//! - [`cgrom`], [`hle_ipl`]: Embedded `wasmulator-jis-font` CGROM + full clean-room HLE IPL/IOCS
//!   (`TRAP #15`) with seamless optional BYO `x68k-ipl`, `x68k-cgrom`, and `x68k-scsi` override.
//! - [`machine`], [`debug`], [`WasmulatorX68k`]: `Machine`, `DebugInspector`, and Hybrid WASM ABI
//!   aligned 1:1 with `apps/web/src/abi/wasm-loader.ts`.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod cgrom;
pub mod debug;
pub mod dmac;
pub mod hle_ipl;
pub mod machine;
pub mod mfp;
pub mod peripherals;
pub mod profile;
pub mod storage;
pub mod video;

pub use audio::{X68kAudio, X68kAudioState};
pub use bus::{X68kBus, FASTMEM_24BIT_PAGES};
pub use cgrom::X68kCgrom;
pub use debug::X68K_MEMORY_REGIONS;
pub use dmac::{DmacChannel, Hd63450Dmac};
pub use hle_ipl::{
    build_hle_ipl_rom, HleIocsState, FDD_BOOT_LOAD_ADDR, HDD_BOOT_LOAD_ADDR, HLE_BOOT_ENTRY_PC,
    HLE_IDLE_LOOP_PC, HLE_IOCS_ENTRY_PC,
};
pub use machine::{X68kMachine, X68K_SCHEMA_VERSION};
pub use mfp::Mc68901Mfp;
pub use peripherals::{
    init_default_sram, I8255Ppi, IoInterruptController, Rp5c15Rtc, SystemPort, Z8530Scc,
};
pub use profile::{
    clamp_ram_mb, firmware_ids, media_slots, X68kConfig, X68kJoypadMode, X68kProfile,
    X68kVideoOptions, X68030_HIGH_RAM_BASE, X68030_HIGH_RAM_BYTES, X68K_030_CLOCK_HZ,
    X68K_030_DESCRIPTOR, X68K_ACE_CLOCK_HZ, X68K_ACE_DESCRIPTOR, X68K_CGROM_BYTES, X68K_DESCRIPTOR,
    X68K_DISPLAY_MAX_HEIGHT, X68K_DISPLAY_MAX_WIDTH, X68K_FPS_15KHZ_DEN, X68K_FPS_15KHZ_NUM,
    X68K_FPS_31KHZ_DEN, X68K_FPS_31KHZ_NUM, X68K_IPL_ROM_BYTES, X68K_PERIPH_CLOCK_HZ,
    X68K_RAM_MAX_MB, X68K_RAM_MIN_MB, X68K_SCSI_ROM_BYTES, X68K_SRAM_BYTES, X68K_XVI_CLOCK_HZ,
};
pub use storage::{SasiPhase, X68kFdc, X68kFdcSaveState, X68kHddController, X68kHddSaveState};
pub use video::{
    grb555i_to_rgba_u32, CynthiaSprite, X68kVideo, X68kVideoRegState, CYNTHIA_HW_SPRITE_LIMIT,
    CYNTHIA_RAM_BYTES, CYNTHIA_SPRITE_COUNT, GVRAM_BYTES, GVRAM_WORDS, TVRAM_BYTES,
    TVRAM_PLANE_BYTES,
};

use wasm_bindgen::prelude::wasm_bindgen;

wasmulator_wasm_bridge::export_wasm_machine!(
    pub struct WasmulatorX68k => X68kMachine,
    new: X68kMachine::new,
    schema_version: X68K_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorX68k {
    /// Selects the active Sharp X68000 / X68030 hardware profile (`"x68000-ace"`,
    /// `"x68000-xvi"`, or `"x68030"`), clearing native rewind history when the profile changes.
    pub fn set_x68k_profile(&mut self, profile: &str) {
        let parsed = X68kProfile::from_slug(profile).unwrap_or(X68kProfile::X68000Xvi);
        let changed = self.bridge_mut().machine_mut().set_profile(parsed);
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Configures Main RAM size in MiB (`2..=12`), clearing native rewind history when changed.
    pub fn set_x68k_ram_mb(&mut self, ram_mb: u8) {
        let changed = self.bridge_mut().machine_mut().set_ram_mb(ram_mb);
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Configures live X68k video layer toggles and Cynthia extended sprite limit (`32` vs `128`).
    pub fn set_x68k_video_options(
        &mut self,
        text_enabled: bool,
        gvram_enabled: bool,
        sprites_enabled: bool,
        bg_enabled: bool,
        extended_sprite_limit: bool,
    ) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(X68kVideoOptions {
                text_enabled,
                gvram_enabled,
                sprites_enabled,
                bg_enabled,
                extended_sprite_limit,
            });
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns JSON CoW HDD overlay telemetry matching `apps/web/src/abi/wasm-loader.ts`.
    pub fn x68k_cow_stats_json(&self) -> String {
        self.bridge().machine().cow_stats_json()
    }

    /// Exports the sparse 32-byte-header `WCOV` v1 CoW overlay for `HDD0` (`slot 2`).
    pub fn export_x68k_cow_overlay(&mut self) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_cow_overlay()
    }

    /// Imports a `WCOV` v1 CoW overlay onto `HDD0` (`slot 2`).
    pub fn import_x68k_cow_overlay(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.bridge_mut()
            .machine_mut()
            .import_cow_overlay(bytes)
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Resets `HDD0` CoW overlay back to its clean immutable base image.
    pub fn reset_x68k_cow_overlay(&mut self) {
        self.bridge_mut().machine_mut().reset_cow_overlay();
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Clears an optional BYO firmware slot (`"x68k-ipl"`, `"x68k-cgrom"`, `"x68k-scsi"`),
    /// restoring clean-room HLE IPL / embedded `jis-font` CGROM.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), String> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| e.to_string())?;
        self.bridge_mut().clear_rewind();
        Ok(())
    }

    /// Exports persistent bytes for a writable media slot (`0=FDD0`, `1=FDD1`, `2=HDD0 WCOV`).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_media_bytes(slot_id)
    }
}
