// SPDX-License-Identifier: MIT
//! Complete clean-room Nintendo 64 system engine (`wasmulator-n64`):
//! - [`profile`]: Timing constants, [`N64Config`], [`N64Region`], [`N64RdpMode`], [`N64PakKind`],
//!   [`N64VideoOptions`], and authoritative [`N64_DESCRIPTOR`] / [`N64_PAL_DESCRIPTOR`].
//! - [`cart`]: `.z64`/`.v64`/`.n64` streaming [`BlockStorage`] automatic endianness normalization,
//!   clean-room CIC-6101..6106 IPL3 variant detection, save auto-detection, 32 KiB SRAM, and
//!   128 KiB MX29L1100 FlashRAM state machine.
//! - [`vi`]: Video Interface (`0x0440_0000`, NTSC 59.94 Hz / PAL 50.00 Hz, `320×240`..`640×480`
//!   RGBA5551/RGBA8888 scanout + optional VI AA/divot/gamma).
//! - [`ai`]: Audio Interface (`0x0450_0000`, 2-deep FIFO DMA feeding stereo PCM into the 16-tap+
//!   SIMD windowed-Sinc 48 kHz `DrcResampler`).
//! - [`pif`]: Serial Interface (`0x0480_0000`) + Clean-Room HLE PIF (`0x1FC0_0000..=0x1FC0_07FF`,
//!   zero proprietary PIF ROM or CIC security keys!), 64-byte Joybus 4P controllers + octagonal
//!   stick clamping + 4× 32 KiB Controller Paks + 4P Rumble Pak + 4/16 Kbit EEPROM.
//! - [`bus`]: Unified `4/8 MiB` Big-Endian RDRAM (`DirtyPageBitset` + CPU SMC tracking), MI/RI/PI,
//!   and `wasmulator-n64-rcp` (`LLE`/`HLE` RSP + `LLE` RDP + dual-mode `WGP1` `SHADER_N64_RDP`).
//! - [`machine`], [`debug`], [`test_rom`]: [`N64Machine`], [`DebugInspector`], synthetic `.z64`
//!   ROM builder, and [`WasmulatorN64`] `#[wasm_bindgen]` export aligned 100% with `apps/web`.

#![forbid(unsafe_code)]

pub mod ai;
pub mod bus;
pub mod cart;
pub mod debug;
pub mod machine;
pub mod pif;
pub mod profile;
pub mod test_rom;
pub mod vi;

#[cfg(test)]
mod tests;

pub use ai::{ai_status, AiDmaSlot, AudioInterface};
pub use bus::{mi_intr, N64Bus, N64PeripheralsSnapshot, PiRegs, RdramMemory, RiRegs, MI_VERSION_VALUE};
pub use cart::{
    ieee_crc32, CartSave, CartridgeRom, CicVariant, FlashRam, FlashRamMode, RomEndian, RomHeader,
    N64_MAGIC, N64_MIN_ROM_BYTES, V64_MAGIC, Z64_MAGIC,
};
pub use debug::{N64_MEMORY_REGIONS, N64_MEMORY_REGIONS_4MB};
pub use machine::{N64Machine, N64SchedulerState, N64_SCHEMA_VERSION};
pub use pif::{
    apply_hle_pif_boot, clamp_n64_octagonal_stick, joybus_data_crc, n64_btn, si_status,
    N64ControllerPort, PifController, PIF_RAM_BYTES, PIF_ROM_BYTES,
};
pub use profile::{
    media_slots, parse_rsp_mode, N64Config, N64PakKind, N64RdpMode, N64Region, N64SaveType,
    N64VideoOptions, N64_CPU_CLOCK_HZ, N64_DESCRIPTOR, N64_DISPLAY_BASE_HEIGHT,
    N64_DISPLAY_BASE_WIDTH, N64_DISPLAY_MAX_HEIGHT, N64_DISPLAY_MAX_WIDTH, N64_EEPROM_16K_BYTES,
    N64_EEPROM_4K_BYTES, N64_FLASHRAM_SIZE_BYTES, N64_MEMPAK_SIZE_BYTES, N64_NTSC_4MB_DESCRIPTOR,
    N64_NTSC_CYCLES_PER_FRAME, N64_NTSC_FPS_DEN, N64_NTSC_FPS_NUM, N64_NTSC_SCANLINES,
    N64_PAL_4MB_DESCRIPTOR, N64_PAL_CYCLES_PER_FRAME, N64_PAL_DESCRIPTOR, N64_PAL_FPS_DEN,
    N64_PAL_FPS_NUM, N64_PAL_SCANLINES, N64_RCP_CLOCK_HZ, N64_RDRAM_4MB, N64_RDRAM_8MB,
    N64_REWIND_STRIDE_4MB, N64_REWIND_STRIDE_8MB, N64_SRAM_SIZE_BYTES, N64_VI_CLOCK_NTSC,
    N64_VI_CLOCK_PAL,
};
pub use test_rom::{build_synthetic_smoke_z64, build_z64_rom, convert_z64_endian};
pub use vi::{vi_ctrl, VideoInterface};

#[cfg(feature = "native-jit")]
pub use wasmulator_cpu_mips_vr4300i::{Vr4300NativeJitBackend, Vr4300NativeJitStats};
#[cfg(feature = "wasm-jit")]
pub use wasmulator_cpu_mips_vr4300i::{Vr4300WasmJitBackend, Vr4300WasmJitStats};
pub use wasmulator_n64_rcp::RspMode;

use wasm_bindgen::prelude::wasm_bindgen;
use wasmulator_n64_rcp::clamp_internal_scale;

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorN64 => N64Machine,
    new: N64Machine::new_for_wasm,
    schema_version: N64_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorN64 {
    /// Sets N64 region timing (`"auto"`, `"ntsc"`, or `"pal"`).
    pub fn set_region(&mut self, region: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_region(N64Region::parse_str(region));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects RSP execution mode (`"lle"` default vs `"hle"`).
    pub fn set_n64_rsp_mode(&mut self, mode: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_rsp_mode(parse_rsp_mode(mode));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects RDP presentation mode (`"webgpu-lle"` default vs `"hle"`).
    pub fn set_n64_rdp_mode(&mut self, mode: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_rdp_mode(N64RdpMode::parse_str(mode));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Enables (`8 MiB`) or disables (`4 MiB`) the Expansion Pak, clearing rewind history if
    /// installed RDRAM capacity changed.
    pub fn set_n64_expansion_pak(&mut self, enabled: bool) {
        let changed = self.bridge().machine().config().expansion_pak != enabled;
        self.bridge_mut().machine_mut().set_expansion_pak(enabled);
        if changed {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Updates N64 internal resolution scaling (`1..=4`), VI AA/divot, VI gamma, and 16:9 hack.
    pub fn set_n64_video_options(
        &mut self,
        scale: u8,
        vi_aa_divot: bool,
        vi_gamma: bool,
        widescreen_16x9: bool,
    ) {
        let cur_rdp_mode = self.bridge().machine().video_options().rdp_mode;
        self.bridge_mut()
            .machine_mut()
            .set_video_options(N64VideoOptions {
                internal_scale: clamp_internal_scale(scale),
                rdp_mode: cur_rdp_mode,
                vi_aa_divot,
                vi_gamma,
                widescreen_16x9,
            });
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects Controller Pak / Rumble Pak / None for Joybus controller `port` (`0..4`).
    pub fn set_n64_controller_pak(&mut self, port: u8, pak: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_controller_pak(port, N64PakKind::parse_str(pak));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Applies combined N64 runtime configuration atomically (matching `wasm-loader.ts::setN64Config`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_n64_config(
        &mut self,
        rsp_mode: &str,
        rdp_mode: &str,
        expansion_pak: bool,
        scale: u8,
        vi_aa_divot: bool,
        vi_gamma: bool,
        widescreen_16x9: bool,
    ) {
        let changed_ram = self.bridge().machine().config().expansion_pak != expansion_pak;
        let machine = self.bridge_mut().machine_mut();
        machine.set_rsp_mode(parse_rsp_mode(rsp_mode));
        machine.set_expansion_pak(expansion_pak);
        machine.set_video_options(N64VideoOptions {
            internal_scale: clamp_internal_scale(scale),
            rdp_mode: N64RdpMode::parse_str(rdp_mode),
            vi_aa_divot,
            vi_gamma,
            widescreen_16x9,
        });
        if changed_ram {
            self.bridge_mut().clear_rewind();
        }
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns current N64 video options serialized as JSON.
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options().to_json_string()
    }

    /// Enables or disables LLE RDP software rasterization into RDRAM.
    pub fn set_software_rdp_enabled(&mut self, enabled: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_software_rdp_enabled(enabled);
    }

    /// Selects Stage 2A `Vr4300WasmJitBackend` (`true`) vs Stage 1 IR cache (`false`).
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.bridge_mut().machine_mut().set_use_wasm_jit(enabled);
    }

    /// Exports persistent save bytes (`slot 1` = EEPROM/SRAM/FlashRAM, `slots 2..=5` = 32 KiB
    /// Controller Paks) for OPFS storage.
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }
}
