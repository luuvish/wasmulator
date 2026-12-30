// SPDX-License-Identifier: MIT
//! Complete clean-room Sega Dreamcast system engine (`wasmulator-dc`):
//! - [`profile`]: Timing constants, [`DcConfig`], [`DcRegion`], [`DcCableKind`],
//!   [`DcMapleSlotKind`], [`DcVideoOptions`], and authoritative [`DC_DESCRIPTOR`] /
//!   [`DC_NTSC_DESCRIPTOR`] / [`DC_PAL_DESCRIPTOR`] (dual display: `640×480` PVR2 + `48×32` VMU).
//! - [`bus`]: Unified Holly System Bus (`16 MiB` Main RAM with 4 KiB Dirty-Page + SH-4 SMC
//!   tracking, `8 MiB` PowerVR2 VRAM, `2 MiB` AICA Wave RAM, Store Queues, Ch2 TA DMA, G2 AICA
//!   DMA, `SB_ISTNRM`/`SB_ISTEXT`/`SB_IML2/4/6*` -> SH-4 IRL, Clean-Room Local Loopback Modem/BBA
//!   stub with zero host sockets).
//! - [`maple`] & [`vmu`]: Maple Bus DMA, 4P controllers (`D-Pad`, `A/B/X/Y/Start`, `LX/LY`,
//!   Analog `LT/RT` triggers), 4P Jump Pack / Puru Puru Rumble (`FrameStats.rumble`), and 4×
//!   `128 KiB` persistent VMUs + live `48 × 32` monochrome LCD on **`display_id = 1`**.
//! - [`gdrom`]: G1-ATA GD-ROM controller + G1 DMA + Red Book CD-DA audio into AICA `EXTS`,
//!   backed by `wasmulator-cdrom-drive` (`.gdi`/`.chd`/`.cdi`/ISO9660).
//! - [`hle_bios`] & [`loader`]: Zero-proprietary-bytes Clean-Room HLE BIOS (`SYSINFO`, `FONT`,
//!   `FLASHROM`, `GDROM`, `MISC`/`MEMINFO`) + optional local BYO `dc-bios` (`2 MiB`) / `dc-flash`
//!   (`128 KiB`) + `.gdi`/`.chd`/`.cdi`/`.elf`/`.bin` boot loader.
//! - [`machine`], [`debug`], [`test_rom`]: [`DcMachine`], dual-CPU [`DebugInspector`] (SH-4 +
//!   ARM7DI AICA), built-in SH-4 smoke workload, and [`WasmulatorDc`] `#[wasm_bindgen]` export
//!   aligned 100% with `apps/web/src/abi/wasm-loader.ts` and `apps/web/src/worker/dc-control.ts`.

#![forbid(unsafe_code)]

pub mod bus;
pub mod debug;
pub mod gdrom;
pub mod hle_bios;
pub mod loader;
pub mod machine;
pub mod maple;
pub mod profile;
pub mod test_rom;
pub mod vmu;

#[cfg(test)]
mod tests;

pub use bus::{
    g2_reg, istext, istnrm, sb_reg, DcBus, DcPeripheralsSnapshot, HollyRegs, LoopbackNetStub,
    AICA_RAM_PAGES, MAIN_RAM_PAGES, VRAM_PAGES,
};
pub use debug::DC_MEMORY_REGIONS;
pub use gdrom::{
    ata_reg, ata_status, disc_format, drive_status, g1_reg, spi, GdromController, GdromPhase,
    GdromSnapshot,
};
pub use hle_bios::{
    build_clean_room_flash_rom, build_clean_room_hle_bios_rom, handle_syscall,
    install_hle_bios_boot_env, syscall_id, HleBiosState, DC_BOOT_ENTRY_PC, DC_BOOT_INITIAL_SP,
    FLASH_PARTITIONS, HLE_FONT_ROM_OFFSET, HLE_FONT_VADDR, HLE_SYSCALL_MMIO_BASE,
};
pub use loader::{
    descramble_milcd_binary, is_sh4_elf, load_disc_boot_binary, load_elf_sh4, load_flat_bin,
    open_auto_media, read_iso9660_file_at_session, scramble_milcd_binary, AutoDetectedMedia,
    BootLoadResult, IpBinInfo, LoadedMediaKind, DC_BOOT_BIN_RAM_OFFSET, DC_IP_BIN_RAM_OFFSET,
    ELF_MACHINE_SH, ELF_MAGIC, GDROM_HD_SESSION_LBA,
};
pub use machine::{DcMachine, DcSchedulerState, DC_SCHEMA_VERSION};
pub use maple::{
    cmd as maple_cmd, dc_btn, func as maple_func, map_stick_axis, map_trigger_axis,
    pad_state_from_input, reg as maple_reg, DcPadState, MapleBus, PuruPuruState,
};
pub use profile::{
    firmware_ids, media_slots, DcCableKind, DcConfig, DcMapleSlotKind, DcRegion, DcVideoOptions,
    DC_AICA_SAMPLE_RATE_HZ, DC_BIOS_BYTES, DC_CPU_CLOCK_HZ, DC_DEFAULT_REWIND_STRIDE,
    DC_DESCRIPTOR, DC_DISPLAY_HEIGHT, DC_DISPLAY_WIDTH, DC_FLASH_BYTES, DC_MAIN_RAM_BYTES,
    DC_NTSC_CYCLES_PER_FRAME, DC_NTSC_DESCRIPTOR, DC_NTSC_FPS_DEN, DC_NTSC_FPS_NUM,
    DC_NTSC_SCANLINES, DC_PAL_CYCLES_PER_FRAME, DC_PAL_DESCRIPTOR, DC_PAL_FPS_DEN, DC_PAL_FPS_NUM,
    DC_PAL_SCANLINES, DC_TOTAL_DIRTY_RAM_BYTES, DC_VGA_CYCLES_PER_FRAME, DC_VGA_FPS_DEN,
    DC_VGA_FPS_NUM, DC_VGA_SCANLINES, DC_VMU_BYTES, DC_VMU_LCD_HEIGHT, DC_VMU_LCD_WIDTH,
    DC_VRAM_BYTES,
};
pub use test_rom::{
    build_sh4_elf, build_synthetic_gdrom_track_2352, build_synthetic_smoke_bin, smoke_addr, Sh4Asm,
};
pub use vmu::{
    build_default_vmu_lcd_bitmap, format_vmu_filesystem, is_vmu_formatted, VmuUnit,
    VMU_BLOCK_COUNT, VMU_BLOCK_SIZE, VMU_DIR_BLOCK, VMU_DIR_SIZE, VMU_FAT_BLOCK, VMU_LCD_BG_RGBA,
    VMU_LCD_BYTES, VMU_LCD_FG_RGBA, VMU_ROOT_BLOCK, VMU_USER_BLOCKS,
};

#[cfg(feature = "native-jit")]
pub use wasmulator_cpu_sh4::{Sh4NativeJitBackend, Sh4NativeJitStats};
#[cfg(feature = "wasm-jit")]
pub use wasmulator_cpu_sh4::{Sh4WasmJitBackend, Sh4WasmJitStats};

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};
use wasmulator_core_api::MemoryBlockStorage;
use wasmulator_dc_pvr2::clamp_internal_scale;

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorDc => DcMachine,
    new: DcMachine::new_for_wasm,
    schema_version: DC_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorDc {
    /// Sets Dreamcast region timing (`"auto"`, `"ntsc-u"`, `"ntsc-j"`, `"pal"`).
    pub fn set_region(&mut self, region: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_region(DcRegion::parse_str(region));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Sets Dreamcast AV cable mode (`"vga"`, `"rgb"`, `"composite"`).
    pub fn set_dc_cable(&mut self, cable: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_cable(DcCableKind::parse_str(cable));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Updates Dreamcast PowerVR2 & VMU video options (`1×–4×`, WebGPU OIT, Modifier Volumes,
    /// 16:9 widescreen, and `display_id = 1` VMU LCD toggle).
    pub fn set_dc_video_options(
        &mut self,
        scale: u8,
        oit_enabled: bool,
        modifier_volumes: bool,
        widescreen_16x9: bool,
        show_vmu_lcd: bool,
    ) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(DcVideoOptions {
                internal_scale: clamp_internal_scale(scale),
                oit_enabled,
                modifier_volumes,
                widescreen_16x9,
                show_vmu_lcd,
            });
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Configures Maple sub-slot accessories (`"vmu-rumble"`, `"vmu-only"`, `"rumble-only"`, `"none"`)
    /// for controller `port` (`0..4`).
    pub fn set_dc_maple_port(&mut self, port: u8, slot: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_maple_port(port, DcMapleSlotKind::parse_str(slot));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Applies combined Dreamcast runtime configuration atomically (aligned 100% with
    /// `apps/web/src/abi/wasm-loader.ts::setDcConfig`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_dc_config(
        &mut self,
        region: &str,
        cable: &str,
        scale: u8,
        oit_enabled: bool,
        modifier_volumes: bool,
        widescreen_16x9: bool,
        show_vmu_lcd: bool,
    ) {
        let machine = self.bridge_mut().machine_mut();
        machine.set_region(DcRegion::parse_str(region));
        machine.set_cable(DcCableKind::parse_str(cable));
        machine.set_video_options(DcVideoOptions {
            internal_scale: clamp_internal_scale(scale),
            oit_enabled,
            modifier_volumes,
            widescreen_16x9,
            show_vmu_lcd,
        });
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns current Dreamcast video options serialized as JSON.
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options().to_json_string()
    }

    /// Stages a companion `.gdi` track file (`track01.bin`, `track02.raw`, etc.) prior to calling
    /// [`Self::load_gdi_manifest`].
    pub fn mount_gdi_track(&mut self, name: &str, bytes: &[u8]) {
        self.bridge_mut()
            .machine_mut()
            .mount_gdi_track(name, bytes.to_vec());
    }

    /// Parses a Dreamcast `.gdi` manifest using previously staged track files from
    /// [`Self::mount_gdi_track`] and boots the resulting GD-ROM disc image.
    pub fn load_gdi_manifest(&mut self, gdi_text: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .load_gdi_manifest(gdi_text)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps an in-memory Dreamcast GD-ROM / ELF / BIN image without resetting RAM (for discs).
    pub fn swap_disc(&mut self, bytes: &[u8], _writable: bool) -> Result<(), String> {
        let storage = Box::new(MemoryBlockStorage::new_read_only(bytes.to_vec()));
        self.bridge_mut()
            .machine_mut()
            .swap_disc(storage)
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps a large (>64 MiB) synchronous host-backed GD-ROM disc (`FileReaderSync` or OPFS)
    /// wrapped in a 64 KiB × 256 LRU cache without copying the disc into WASM linear memory.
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

    /// Exports persistent `128 KiB` VMU flash bytes (`slots 1..=4`: `VMU_A1..VMU_D1`) for OPFS.
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }

    /// Unmounts an optional BYO firmware slot (`"dc-bios"` or `"dc-flash"`), reverting to HLE.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Enables or disables deterministic PowerVR2 software rasterization into VRAM.
    pub fn set_software_3d_enabled(&mut self, enabled: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_software_3d_enabled(enabled);
    }

    /// Selects Stage 2A `Sh4WasmJitBackend` (`true`) vs Stage 1 IR cache (`false`).
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.bridge_mut().machine_mut().set_use_wasm_jit(enabled);
    }
}
