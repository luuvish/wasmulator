// SPDX-License-Identifier: MIT
//! Complete clean-room PlayStation 1 / PSX system engine (`wasmulator-psx`):
//! - [`profile`]: Timing constants, [`PsxConfig`], [`PsxRegion`], [`PsxVideoOptions`],
//!   [`PsxControllerMode`], and authoritative [`PSX_DESCRIPTOR`] / [`PSX_PAL_DESCRIPTOR`].
//! - [`gpu`]: `GP0`/`GP1` command FIFO, `1 MiB` (`1024×512`) VRAM, software 2D/3D rasterizer,
//!   and deterministic `WGP1` `SHADER_PSX_3D` (`ShaderPipelineId::Psx3d = 3`) command emitter
//!   (`1×–4×`, PGXP, 4 blend modes, mask bit, CLUT/direct 64-bit texture hashing, Virtual RTT `1..=8`).
//! - [`mdec`]: Clean-room MDEC macroblock YCbCr->RGB15/RGB24 decoder with DMA0/DMA1 pipeline.
//! - [`cdrom`]: PS1 CD-ROM controller (`0x1F80_1800..=1803`) wrapping `cdrom-drive::DiscTray`,
//!   `INT1..INT5`, 1×/2× streaming, XA-ADPCM & Red Book CD-DA mixing, and multi-disc hot-swap.
//! - [`sio`]: SIO0 4P Multitap Digital/DualShock controller + Rumble + dual `128 KiB` Memory Cards.
//! - [`dma`] & [`timers`]: All 7 DMA channels (`MDECin/out`, `GPU`, `CDROM`, `SPU`, `PIO`, `OTC`)
//!   and 3 Root Timers (`Timer 0/1/2`).
//! - [`hle_bios`]: Clean-room HLE PSX Kernel/BIOS (`A0`/`B0`/`C0`, `PS-X EXE`, ISO9660 `SYSTEM.CNF`),
//!   seamlessly overridden when optional local `512 KiB` BYO `psx-bios` is mounted.
//! - [`bus`], [`debug`], [`machine`]: Static-dispatch [`PsxBus`], [`DebugInspector`], [`PsxMachine`],
//!   and [`WasmulatorPsx`] Hybrid WASM export aligned 100% with `apps/web`.

#![forbid(unsafe_code)]

pub mod bus;
pub mod cdrom;
pub mod debug;
pub mod dma;
pub mod gpu;
pub mod hle_bios;
pub mod machine;
pub mod mdec;
pub mod profile;
pub mod sio;
pub mod timers;

pub use bus::{PsxBus, IRQ_SPU, MAIN_RAM_PAGES};
pub use cdrom::{PsxCdrom, PsxCdromSnapshot, IRQ_CDROM};
pub use debug::PSX_MEMORY_REGIONS;
pub use dma::{DmaChannel, PsxDma, DMA_CHANNEL_COUNT, IRQ_DMA};
pub use gpu::{
    encode_texel15_to_rgba8, psx_attr_bit, psx_flag_bit, psx_pipe_flag, PsxGpu, PsxGpuRegState,
    CAPTURE_RTT_ASYNC_READBACK, IRQ_GPU, IRQ_VBLANK, PSX_3D_UNIFORM_SLOT0_BYTES,
    PSX_3D_VERTEX_STRIDE_BYTES, VRAM_BYTES, VRAM_HALFWORDS, VRAM_HEIGHT, VRAM_WIDTH,
};
pub use hle_bios::{
    boot_iso9660_disc, build_synthetic_smoke_psx_exe, detect_pal_region_from_disc, load_psx_exe,
    PsxHleBios,
};
pub use machine::{PsxMachine, PsxSchedulerState, PSX_SCHEMA_VERSION};
pub use mdec::PsxMdec;
pub use profile::{
    clamp_3d_scale, firmware_ids, media_slots, PsxConfig, PsxControllerMode, PsxRegion,
    PsxVideoOptions, PSX_AUDIO_SAMPLE_RATE_HZ, PSX_AUDIO_SAMPLE_RATE_HZ_EXACT, PSX_BIOS_BYTES,
    PSX_CPU_CLOCK_HZ, PSX_CYCLES_PER_AUDIO_SAMPLE, PSX_DEFAULT_HEIGHT, PSX_DEFAULT_WIDTH,
    PSX_DESCRIPTOR, PSX_MAIN_RAM_BYTES, PSX_MAX_3D_SCALE, PSX_MAX_HEIGHT, PSX_MAX_WIDTH,
    PSX_MEMORY_CARD_BYTES, PSX_MIN_3D_SCALE, PSX_NTSC_CYCLES_PER_FRAME, PSX_NTSC_FPS_DEN,
    PSX_NTSC_FPS_NUM, PSX_PAL_CYCLES_PER_FRAME, PSX_PAL_DESCRIPTOR, PSX_PAL_FPS_DEN,
    PSX_PAL_FPS_NUM, PSX_SCRATCHPAD_BYTES,
};
pub use sio::{
    create_blank_memory_card, ControllerState, MemoryCardSlot, PsxSio, IRQ_SIO0, MC_SECTOR_BYTES,
    MC_SECTOR_COUNT,
};
pub use timers::{PsxTimers, RootTimer, IRQ_TIMER0, IRQ_TIMER1, IRQ_TIMER2};

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};
use wasmulator_core_api::MemoryBlockStorage;

wasmulator_wasm_bridge::export_wasm_machine!(
    pub struct WasmulatorPsx => PsxMachine,
    new: PsxMachine::new_for_wasm,
    schema_version: PSX_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorPsx {
    /// Sets PSX region timing (`"auto"`, `"ntsc"`, or `"pal"`).
    pub fn set_region(&mut self, region: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_region(PsxRegion::parse_str(region));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Updates `SHADER_PSX_3D` video options (`1×–4×`, PGXP, dithering, 24-bit, Bob deinterlace).
    pub fn set_video_options(
        &mut self,
        resolution_scale: u8,
        pgxp_enabled: bool,
        dithering: bool,
        true_color_24: bool,
        deinterlace_bob: bool,
    ) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(PsxVideoOptions {
                resolution_scale: clamp_3d_scale(resolution_scale),
                pgxp_enabled,
                dithering,
                true_color_24,
                deinterlace_bob,
            });
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns current PSX video options as JSON matching `apps/web::WasmHybridCore`.
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options().to_json_string()
    }

    /// Switches SIO0 controller mode (`"digital"` vs `"dualshock"`).
    pub fn set_controller_mode(&mut self, mode: &str) {
        self.bridge_mut()
            .machine_mut()
            .set_controller_mode(PsxControllerMode::parse_str(mode));
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Hot-swaps an in-memory CD-ROM disc without resetting CPU/RAM or clearing rewind history.
    pub fn swap_disc(&mut self, bytes: &[u8], _writable: bool) -> Result<(), String> {
        let storage = Box::new(MemoryBlockStorage::new_read_only(bytes.to_vec()));
        self.bridge_mut()
            .machine_mut()
            .swap_disc(storage)
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Hot-swaps a large (>64 MiB) synchronous host-backed disc (`FileReaderSync` or OPFS)
    /// wrapped in a 64 KiB × 256 LRU cache without resetting CPU/RAM or clearing rewind history.
    #[cfg(target_arch = "wasm32")]
    pub fn swap_host_disc(&mut self, handle: u32, byte_len: f64) -> Result<(), String> {
        if !(0.0..=9_007_199_254_740_991.0).contains(&byte_len) || byte_len.fract() != 0.0 {
            return Err(String::from(
                "invalid host disc byte_len (expected non-negative safe integer)",
            ));
        }
        let host = wasmulator_wasm_bridge::HostBlockStorage::new(
            handle,
            byte_len as u64,
            false,
            wasmulator_wasm_bridge::WasmExternBlockCallbacks,
        );
        let cached = wasmulator_runtime_common::LruBlockCache::new(
            host,
            wasmulator_runtime_common::DEFAULT_WASM_CACHE_BLOCKS,
        );
        self.bridge_mut()
            .machine_mut()
            .swap_disc(Box::new(cached))
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }

    /// Enables or disables software 2D/3D rasterization into VRAM.
    pub fn set_software_3d_enabled(&mut self, enabled: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_software_3d_enabled(enabled);
    }

    /// Exports raw `128 KiB` Memory Card bytes (`slot 1 = mc0`, `slot 2 = mc1`).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }

    /// Unmounts an optional BYO firmware slot (`psx-bios`), reverting cleanly to HLE BIOS.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }
}
