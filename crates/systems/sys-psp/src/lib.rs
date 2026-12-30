// SPDX-License-Identifier: MIT
//! Complete clean-room PSP system engine (`wasmulator-psp`):
//! - [`profile`]: Timing constants, [`PspConfig`], and authoritative [`PSP_DESCRIPTOR`].
//! - [`bus`]: 32/64 MiB Main RAM + 2 MiB EDRAM + 16 KiB Scratchpad with 4 KiB `FastmemPageTable`
//!   & `DirtyPageBitset` write-watch, `GeMemory`, and zero-`dyn` `BusMips` ([`PspBus`]).
//! - [`loader`]: Zero-key encrypted `~PSP` rejection, static ELF32 + relocatable PSP PRX +
//!   `EBOOT.PBP`/`PARAM.SFO` + on-demand streaming ISO9660/`CsoBlockStorage` UMD reader +
//!   [`build_synthetic_smoke_elf`].
//! - [`hle`]: Clean-room HLE OS Kernel (`ThreadManForUser`, `SysMemUserForUser`,
//!   `IoFileMgrForUser`, `sceUmdUser`, `sceDisplay`, `sceGe_user`, `sceCtrl`, `sceAudio`,
//!   `sceSasCore`, `sceMpeg`, `sceAtrac3plus`, `sceMp3`, `sceRtc`, `scePower`, `sceUtility`
//!   Web JSON modal bridge & CLI auto-confirm, `sceFont`, and local loopback `sceNet*`).
//! - [`machine`]: [`PspMachine`] implementing [`wasmulator_core_api::Machine`] with Stage 1 IR /
//!   Stage 2 `WasmJitBackend`, 8-section guest-only `WMLT` SaveState (`≤ 50 ms`), 48 kHz SIMD
//!   Sinc DRC audio, CWCheat + Raw RAM cheats, and O(dirty) Adaptive Rewind.
//! - [`debug`]: Full [`wasmulator_core_api::DebugInspector`] (MIPS32/FPU/VFPU, 5 regions, GE/HLE).
//! - [`WasmulatorPsp`]: Hybrid ABI `#[wasm_bindgen]` WebAssembly export with `host-block-imports`
//!   streaming (`mount_host_media`), `set_psp_3d_scale`, and `sceUtility` JSON bridge aligned
//!   with `apps/web`.

#![forbid(unsafe_code)]

pub mod bus;
pub mod debug;
pub mod hle;
pub mod loader;
pub mod machine;
pub mod profile;

pub use bus::{
    PspBus, PspMemory, CALLBACK_RET_TRAMPOLINE_ADDR, DEFAULT_MAIN_RAM_BYTES, EDRAM_BASE,
    EDRAM_BYTES, MAIN_RAM_BASE, MAX_MAIN_RAM_BYTES, SCRATCHPAD_BASE, SCRATCHPAD_BYTES,
    THREAD_EXIT_TRAMPOLINE_ADDR, USER_RAM_BASE,
};
pub use debug::PSP_MEMORY_REGIONS;
pub use hle::{
    psp_ctrl, PspHleKernel, PspUtilityDialogRequest, PspUtilityDialogResponse,
    PspUtilityMsgOptions, PspUtilitySaveDataMode, SyscallId,
};
pub use loader::{
    build_synthetic_smoke_elf, fingerprint_executable, load_elf_or_prx, parse_param_sfo, parse_pbp,
    IsoDirEntry, LoadedElfInfo, ParsedPbp, SfoMetadata, UmdDisc, CSO_MAGIC, ELF_MAGIC,
    ENCRYPTED_PSP_MAGIC, ENCRYPTED_PSP_NOTICE, ET_EXEC, ET_PRX, PBP_MAGIC, PRX_DEFAULT_LOAD_BASE,
    SFO_MAGIC,
};
pub use machine::{PspMachine, PspSchedulerState, PSP_SCHEMA_VERSION};
#[cfg(feature = "native-jit")]
pub use wasmulator_cpu_mips_allegrex::{
    AllegrexNativeJitBackend, AllegrexNativeJitCpu, AllegrexNativeJitStats,
};
pub use profile::{
    clamp_3d_scale, clamp_ram_mb, firmware_ids, media_slots, PspConfig, PSP_AUDIO_SAMPLE_RATE_HZ,
    PSP_AUDIO_SAMPLE_RATE_HZ_EXACT, PSP_DEFAULT_CPU_CLOCK_HZ, PSP_DEFAULT_RAM_MB, PSP_DESCRIPTOR,
    PSP_FPS_DEN, PSP_FPS_NUM, PSP_FRAME_US, PSP_MAX_3D_SCALE, PSP_MAX_CPU_CLOCK_HZ, PSP_MAX_RAM_MB,
    PSP_MIN_3D_SCALE, PSP_SCREEN_HEIGHT, PSP_SCREEN_WIDTH,
};

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

wasmulator_wasm_bridge::export_wasm_machine!(
    pub struct WasmulatorPsp => PspMachine,
    new: PspMachine::new_for_wasm,
    schema_version: PSP_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorPsp {
    /// Sets the official `1×–4×` internal GU 3D resolution scale factor (clamped cleanly).
    pub fn set_psp_3d_scale(&mut self, scale: u8) {
        self.bridge_mut().machine_mut().set_psp_3d_scale(scale);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Polls any pending `sceUtility` dialog request (`SaveData`/`MsgDialog`/`OSK`) as a JSON
    /// string matching `apps/web/src/abi/types.ts::PspUtilityDialogRequest`, or `""` if none.
    pub fn poll_utility_dialog_json(&mut self) -> String {
        self.bridge_mut().machine_mut().poll_utility_dialog_json()
    }

    /// Delivers a host `PspUtilityDialogResponse` JSON payload back to the active `sceUtility`
    /// dialog state machine.
    pub fn respond_utility_dialog_json(&mut self, json: &str) {
        let _ = self
            .bridge_mut()
            .machine_mut()
            .respond_utility_dialog_json(json);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Enables or disables software 3D rasterization into the 2D surface (disabled by default
    /// in Web where WebGPU/WebGL2 renders `WGP1` `SHADER_PSP_GU`).
    pub fn set_software_3d_enabled(&mut self, enabled: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_software_3d_enabled(enabled);
    }

    /// Selects Stage 2 `WasmJitBackend` (`true`) vs Stage 1 `DecodedBlockCache` (`false`).
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.bridge_mut().machine_mut().set_use_wasm_jit(enabled);
    }

    /// Enables or disables PSP LCD color/gamma correction LUT.
    pub fn set_lcd_color_correction(&mut self, enabled: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_lcd_color_correction(enabled);
    }

    /// Exports raw bytes for a writable media slot (Slot 1 = `ms0:/` Memory Stick container).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_media_bytes(slot_id)
    }

    /// Unmounts an optional BYO firmware/font slot (`psp-font`), reverting cleanly to open HLE.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }
}
