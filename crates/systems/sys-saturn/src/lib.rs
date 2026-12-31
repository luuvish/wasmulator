// SPDX-License-Identifier: MIT
//! Complete clean-room Sega Saturn system engine (`wasmulator-saturn`, `SystemId::Saturn = 17`,
//! `ShaderPipelineId::SaturnVdp1 = 6`):
//! - [`profile`]: Timing constants (`28.63636 MHz` / `26.8741 MHz`), [`SaturnConfig`],
//!   [`SaturnRegion`], [`SaturnCartSlot`], [`SaturnPadMode`], [`SaturnVideoOptions`], locked
//!   `0x00C0_0BFF` button bitmask, and authoritative [`SATURN_DESCRIPTOR`] /
//!   [`SATURN_PAL_DESCRIPTOR`].
//! - [`bus`]: Unified Saturn System Bus (`1 MiB` WRAM-H + `1 MiB` WRAM-L with Main-RAM-only
//!   exact Dirty-Page + Dual-SH-2 SMC tracking, `MINIT`/`SINIT` FRT `FTI` sync, cache-through
//!   `0x2000_0000`, VDP1/VDP2/SCSP/SCU/SMPC/CD Block/Backup/Cartridge maps, and 68EC000 SCSP bus).
//! - [`scu`]: SCU 3-level Direct & Indirect DMA (`D0`/`D1`/`D2`), Timers 0/1, prioritized
//!   `IMS`/`IST` SH-2 IRL dispatch, and clean-room `14.3 MHz` VLIW SCU DSP + disassembler.
//! - [`smpc`]: Full SMPC command engine, RTC calendar (`1995..2000` default epoch), region area
//!   code, and 2P **6-Button Saturn Control Pad** + **Saturn 3D Control Pad** (`LX/LY/LT/RT`).
//! - [`cdblock`]: Clean-room HLE CD-ROM Block (`CR1..CR4`/`HIRQ`/`HIRQMASK`/`DTR`, 24 filters/
//!   partitions, 200-sector pool, TOC/FAD/Play/Seek/GetSector/DeleteSector/Authenticate + Red Book
//!   CD-DA into SCSP `EXTS`) reusing `wasmulator-cdrom-drive`.
//! - [`backup_cart`]: `32 KiB` Internal Backup RAM (slot `1`) + Cartridge Slot (`Auto`/`None`/
//!   `1 MiB RAM`/`4 MiB RAM`/`512 KiB Backup`/`4 MiB Backup`/`ROM`, Cart Backup on slot `2`).
//! - [`hle_bios`] & [`loader`]: Clean-Room HLE BIOS (`SYS_*`/`BUP_*`/SMPC/Clock) + optional BYO
//!   `saturn-bios` (`512 KiB`) + `.cue/.bin`, `.chd`, `.iso`, Big-Endian SH-2 `.elf`, flat `.bin`.
//! - [`machine`], [`debug`], [`test_rom`]: [`SaturnMachine`], Quad-CPU [`DebugInspector`]
//!   (`Master SH-2`, `Slave SH-2`, `SCU DSP`, `68EC000`), `BuiltInSmoke`, and [`WasmulatorSaturn`]
//!   `#[wasm_bindgen]` export aligned 100% with `apps/web/src/abi/wasm-loader.ts` and
//!   `apps/web/src/worker/saturn-control.ts`.

#![forbid(unsafe_code)]

pub mod backup_cart;
pub mod bus;
pub mod cdblock;
pub mod debug;
pub mod hle_bios;
pub mod loader;
pub mod machine;
pub mod profile;
pub mod scu;
pub mod smpc;
pub mod test_rom;

#[cfg(test)]
mod tests;

pub use backup_cart::{
    cart_bup_has_user_data, format_backup_ram, is_backup_ram_formatted, BackupAndCart,
    BupFileEntry, BUP_FORMAT_MAGIC,
};
pub use bus::{
    MasterBusView, SaturnBus, SaturnPeripheralsSnapshot, ScspM68kBus, SlaveBusView,
    BASE_RAM_PAGES, SATURN_BASE_DIRTY_RAM_BYTES, WRAM_H_PAGES, WRAM_L_PAGES,
};
pub use cdblock::{
    cd_reg, cd_status, hirq, CdBlock, CdBlockSnapshot, CdBufferedSector, CdFilter,
    CD_MAX_BUFFER_SECTORS, CD_NUM_FILTERS,
};
pub use debug::SATURN_MEMORY_REGIONS;
pub use hle_bios::{
    build_clean_room_hle_bios_rom, handle_hle_syscall, hle_syscall, install_hle_bios_boot_env,
    scu_trampoline_addr, HleBiosState, HLE_DEFAULT_RTE_PC, HLE_SCU_HANDLER_TABLE_BASE,
    HLE_SCU_TRAMPOLINE_BASE, HLE_SLAVE_IDLE_PC, HLE_SYSCALL_MMIO_BASE, SATURN_MASTER_INITIAL_SP,
    SATURN_MASTER_VBR, SATURN_SLAVE_ENTRY_MAILBOX, SATURN_SLAVE_INITIAL_SP, SATURN_SLAVE_VBR,
};
pub use loader::{
    is_sh2_elf, load_disc_boot_binary, load_elf_sh2, load_flat_bin, looks_like_cue_sheet,
    open_auto_media, AutoDetectedMedia, BootLoadResult, LoadedMediaKind, SaturnIpBinInfo,
    ELF_MACHINE_SH, ELF_MAGIC, SATURN_BOOT_ENTRY_PC, SATURN_IP_LOAD_ADDR,
};
pub use machine::{SaturnMachine, SaturnSchedulerState, SATURN_SCHEMA_VERSION};
pub use profile::{
    firmware_ids, media_slots, SaturnCartSlot, SaturnClockSpeed, SaturnConfig, SaturnPadMode,
    SaturnRegion, SaturnVideoOptions, SATURN_BIOS_BYTES, SATURN_BUP_CART_4M_BYTES,
    SATURN_BUP_CART_512K_BYTES, SATURN_BUP_INT_BYTES, SATURN_BUTTON_BITMASK,
    SATURN_CART_RAM_1M_BYTES, SATURN_CART_RAM_4M_BYTES, SATURN_CPU_CLOCK_320_HZ,
    SATURN_CPU_CLOCK_352_HZ, SATURN_DEFAULT_REWIND_STRIDE, SATURN_DESCRIPTOR,
    SATURN_DISPLAY_HEIGHT, SATURN_DISPLAY_MAX_HEIGHT, SATURN_DISPLAY_MAX_WIDTH,
    SATURN_DISPLAY_WIDTH, SATURN_M68K_CLOCK_HZ, SATURN_NTSC_FPS_DEN, SATURN_NTSC_FPS_NUM,
    SATURN_NTSC_SCANLINES, SATURN_PAL_DESCRIPTOR, SATURN_PAL_FPS_DEN, SATURN_PAL_FPS_NUM,
    SATURN_PAL_SCANLINES, SATURN_SCSP_SAMPLE_RATE_HZ, SATURN_SCU_DSP_CLOCK_HZ,
    SATURN_WRAM_H_BYTES, SATURN_WRAM_L_BYTES,
};
pub use scu::{
    disasm_scu_dsp, dma_factor, scu_irq, scu_reg, Scu, ScuDmaBus, ScuDmaChannel, ScuDsp,
};
pub use smpc::{
    from_bcd, map_stick_axis, map_trigger_axis, pad_state_from_input, smpc_cmd, smpc_reg, to_bcd,
    SaturnPadState, Smpc, SmpcEvent, SmpcRtc,
};
pub use test_rom::{
    build_sh2_elf, build_smoke_m68k_sound_driver, build_synthetic_saturn_cue_and_tracks,
    build_synthetic_saturn_iso, build_synthetic_smoke_bin, rgb555, smoke_addr, smoke_scu_dsp_words,
    Sh2Asm, SMOKE_EXPECTED_DSP_RESULT,
};

#[cfg(feature = "native-jit")]
pub use wasmulator_cpu_sh2::{Sh2NativeJitBackend, Sh2NativeJitStats};
#[cfg(feature = "wasm-jit")]
pub use wasmulator_cpu_sh2::{Sh2WasmJitBackend, Sh2WasmJitStats};

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};
use wasmulator_core_api::MemoryBlockStorage;
use wasmulator_saturn_vdp::clamp_internal_scale;

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorSaturn => SaturnMachine,
    new: SaturnMachine::new_for_wasm,
    schema_version: SATURN_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorSaturn {
    /// Sets Sega Saturn region timing & SMPC area code (`"auto"`, `"ntsc-j"`, `"ntsc-u"`, `"pal"`).
    pub fn set_region(&mut self, region: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_region(SaturnRegion::parse_str(region));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Sets Sega Saturn Expansion Cartridge Slot (`"auto"`, `"none"`, `"ram-1m"`, `"ram-4m"`,
    /// `"bup-512k"`, `"bup-4m"`, `"rom"`).
    pub fn set_saturn_cart_slot(&mut self, cart_slot: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_cart_slot(SaturnCartSlot::parse_str(cart_slot));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Sets Sega Saturn controller mode (`"standard-6btn"` or `"3d-pad"`).
    pub fn set_saturn_pad_mode(&mut self, pad_mode: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_pad_mode(SaturnPadMode::parse_str(pad_mode));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Updates Sega Saturn VDP1/VDP2 video options (`1×–4×` scaling, smooth mesh alpha toggle,
    /// and Bob vs Weave deinterlace).
    pub fn set_saturn_video_options(
        &mut self,
        scale: u8,
        mesh_smooth_alpha: bool,
        deinterlace_bob: bool,
    ) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(SaturnVideoOptions {
                internal_scale: clamp_internal_scale(scale),
                mesh_smooth_alpha,
                deinterlace_bob,
            });
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Applies combined Sega Saturn runtime configuration atomically (aligned 100% with
    /// `apps/web/src/abi/wasm-loader.ts::setSaturnConfig`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_saturn_config(
        &mut self,
        region: &str,
        cart_slot: &str,
        pad_mode: &str,
        scale: u8,
        mesh_smooth_alpha: bool,
        deinterlace_bob: bool,
        use_wasm_jit: bool,
    ) {
        let machine = self.bridge_mut().machine_mut();
        machine.set_region(SaturnRegion::parse_str(region));
        machine.set_cart_slot(SaturnCartSlot::parse_str(cart_slot));
        machine.set_pad_mode(SaturnPadMode::parse_str(pad_mode));
        machine.set_video_options(SaturnVideoOptions {
            internal_scale: clamp_internal_scale(scale),
            mesh_smooth_alpha,
            deinterlace_bob,
        });
        machine.set_use_wasm_jit(use_wasm_jit);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects Stage 2A `Sh2WasmJitBackend` (`true`) vs Stage 1 IR cache (`false`).
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.bridge_mut().machine_mut().set_use_wasm_jit(enabled);
    }

    /// Returns current Sega Saturn video options serialized as JSON.
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options().to_json_string()
    }

    /// Stages a companion `.cue` track file (`game.bin`, `track02.wav`, `game.iso`, etc.)
    /// prior to calling [`Self::load_cue_manifest`].
    pub fn mount_cue_track(&mut self, name: &str, bytes: &[u8]) {
        self.bridge_mut()
            .machine_mut()
            .mount_cue_track(name, bytes.to_vec());
    }

    /// Parses a Sega Saturn `.cue` manifest using previously staged track files from
    /// [`Self::mount_cue_track`] and boots the resulting CD-ROM disc image.
    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .load_cue_manifest(cue_text)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps an in-memory Sega Saturn CD-ROM / ELF / BIN image without resetting RAM (for discs).
    pub fn swap_disc(&mut self, bytes: &[u8], _writable: bool) -> Result<(), String> {
        let storage = Box::new(MemoryBlockStorage::new_read_only(bytes.to_vec()));
        self.bridge_mut()
            .machine_mut()
            .swap_disc(storage)
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps a large (>64 MiB) synchronous host-backed Saturn CD-ROM disc (`FileReaderSync`
    /// or OPFS) wrapped in a 64 KiB × 256 LRU cache without copying into WASM linear memory.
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

    /// Exports persistent Backup RAM bytes for slot `1` (Internal `32 KiB`) or slot `2` (Cart
    /// Backup RAM `512 KiB` / `4 MiB`) for OPFS storage.
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }

    /// Unmounts optional local BYO `"saturn-bios"`, reverting seamlessly to Clean-Room HLE BIOS.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }
}
