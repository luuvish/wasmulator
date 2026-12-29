// SPDX-License-Identifier: MIT
//! Complete clean-room NDS dual-CPU system engine (`wasmulator-nds`):
//! - [`profile`]: Timing constants, [`NdsConfig`], and authoritative [`NDS_DESCRIPTOR`].
//! - [`cartridge`]: Clean-room NDS header parser, 64 KiB LRU chunked ROM streaming
//!   (`BlockStorage`), Gamecard ROM command protocol, and auto-detected SPI Save Backup.
//! - [`vram`]: 656 KiB VRAM (`Banks A..I`), exact `VRAMCNT_A..I` routing tables, 2 KiB Palette
//!   RAM, 2 KiB OAM, and async `DISPCAPCNT` readback injection.
//! - [`ppu2d`]: Dual 2D Engines (Engine A + Engine B, Modes 0–6, 128 OAM sprites/engine, windows,
//!   color effects, `MASTER_BRIGHT`, `POWCNT1` swap, LCD color correction LUT, `DISPCAPCNT`).
//! - [`gx3d`]: GX 3D Geometry Engine (`SHADER_NDS_3D` `WGP1` emitter backed directly by
//!   `GpuCommandBuffer` + deterministic software 3D rasterizer).
//! - [`audio`]: 16-channel ARM7 Sound Engine (PCM8/PCM16/ADPCM/PSG/Noise + 2 capture channels).
//! - [`hle_bios`]: Clean-room HLE BIOS SWI handlers & virtual 256 KiB SPI Firmware generator.
//! - [`wifi`]: Clean-room Local Loopback Wi-Fi Stub (`$0480_0000..$0480_FFFF`).
//! - [`bus`]: Dual-CPU ARM946E-S / ARM7TDMI bus, 4 MiB Main RAM Fastmem + Dirty-Page bitset,
//!   ITCM/DTCM, Shared/ARM7 WRAM, IPC Sync/FIFO, 8 DMAs, 8 Timers, ARM9 Div/Sqrt, SPI Touch/Mic,
//!   deterministic RTC, and separate Interrupt Controllers.
//! - [`machine`]: [`NdsMachine`] implementing [`wasmulator_core_api::Machine`] with 12-section
//!   guest-only `WMLT` SaveState, 48 kHz SIMD Sinc DRC audio, ARDS/Raw cheats, and Adaptive Rewind.
//! - [`debug`]: Full [`wasmulator_core_api::DebugInspector`] (ARM9, ARM7, 10 regions, 3D stats).
//! - [`WasmulatorNds`]: Hybrid ABI `#[wasm_bindgen]` WebAssembly export with `host-block-imports`
//!   streaming (`mount_host_media`) aligned with `apps/web`.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod cartridge;
pub mod debug;
pub mod gx3d;
pub mod hle_bios;
pub mod machine;
pub mod ppu2d;
pub mod profile;
pub mod vram;
pub mod wifi;

pub use audio::{
    AudioMemoryBus, NdsAudio, SoundCapture, SoundChannel, SoundFormat, NDS_CAPTURE_CHANNELS,
    NDS_SOUND_CHANNELS,
};
pub use bus::{
    irq_bits, isqrt_u64, tick_timers, Arm7BusView, Arm9BusView, Arm9Math, BusIpcSnapshot, IpcFifo,
    NdsBus, NdsDmaChannel, NdsRtc, NdsTimer, PowerManagerSpi, TouchMicSpi, ARM7_WRAM_BYTES,
    BIOS7_BYTES, BIOS9_BYTES, DTCM_BYTES, ITCM_BYTES, MAIN_RAM_BYTES, MAIN_RAM_PAGES,
    SH_WRAM_BYTES,
};
pub use cartridge::{
    compute_chip_id, crc16_nds, strip_dsv_footer, BoxedBlockStorage, CartridgeState, NdsCartridge,
    NdsHeader, SaveBackupType, SecureAreaStatus, SpiBackup, MAX_GAMECARD_TRANSFER_BYTES,
    NDS_HEADER_BYTES,
};
pub use debug::NDS_MEMORY_REGIONS;
pub use gx3d::{
    decode_nds_texture, pack_nds3d_attr0, tex_flags, DecodedTextureMeta, GxTriangle, GxVertex,
    Mat4Fixed, NdsGx3d, Wgp1Encoder, Wgp1Sink, INDEX_FORMAT_U16, INDEX_FORMAT_U32,
    MAX_NDS_POLYGONS, MAX_NDS_VERTICES, SHADER_NDS_3D_UNIFORM_SLOT0_BYTES,
    SHADER_NDS_3D_UNIFORM_SLOT1_BYTES, SHADER_NDS_3D_VERTEX_STRIDE, TEX_FORMAT_RGBA8888,
    TOPOLOGY_TRIANGLE_LIST,
};
pub use hle_bios::{
    execute_hle_swi, generate_virtual_firmware, get_pitch_table, get_sine_table, get_volume_table,
    isqrt_u32, FirmwareSpi, HleCpuKind, HleMemory, HleSwiOutcome, HleSwiRegs,
    FIRMWARE_USER_SETTINGS_0, FIRMWARE_USER_SETTINGS_1, VIRTUAL_FIRMWARE_BYTES,
};
pub use machine::{NdsMachine, NdsSchedulerState, NDS_SCHEMA_VERSION};
pub use ppu2d::{
    layer_mask, rgb555_to_rgb666, rgb666_to_rgb555_opaque, rgb666_to_rgba8888, BgAffineRegs,
    DispCapRequest, NdsPpu2d, Ppu2dEngine,
};
pub use profile::{
    clamp_3d_scale, firmware_ids, media_slots, NdsConfig, NDS_ARM7_CLOCK_HZ,
    NDS_ARM7_CYCLES_PER_SAMPLE, NDS_ARM7_CYCLES_PER_SCANLINE, NDS_ARM9_CLOCK_HZ,
    NDS_ARM9_CYCLES_PER_SCANLINE, NDS_AUDIO_SAMPLE_RATE_HZ, NDS_AUDIO_SAMPLE_RATE_HZ_EXACT,
    NDS_DESCRIPTOR, NDS_DOTS_PER_SCANLINE, NDS_FPS_DEN, NDS_FPS_NUM, NDS_MAX_3D_SCALE,
    NDS_MIN_3D_SCALE, NDS_SCANLINES_PER_FRAME, NDS_SCREEN_HEIGHT, NDS_SCREEN_WIDTH,
    NDS_VISIBLE_SCANLINES,
};
pub use vram::{
    bank, NdsVram, VramSnapshot, BANK_OFFSETS, BANK_SIZES, OAM_BYTES, PALETTE_RAM_BYTES,
    VRAM_BANK_COUNT, VRAM_TOTAL_BYTES,
};
pub use wifi::{wifi_irq, NdsWifiStub, WIFI_HARDWARE_ID, WIFI_RAM_BYTES};

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

wasmulator_wasm_bridge::export_wasm_machine!(
    pub struct WasmulatorNds => NdsMachine,
    new: NdsMachine::new,
    schema_version: NDS_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorNds {
    /// Sets the internal hardware 3D resolution scale factor (`1..=4`, clamped cleanly).
    pub fn set_nds_3d_scale(&mut self, scale: u8) {
        self.bridge_mut().machine_mut().set_internal_3d_scale(scale);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Enables or disables NDS LCD color/gamma correction LUT when presenting 2D screens.
    pub fn set_lcd_color_correction(&mut self, enabled: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_lcd_color_correction(enabled);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Injects an async 1-frame-delayed host GPU `DISPCAPCNT` readback (`RGBA8888`) into the
    /// VRAM bank (`0..=3` = Banks A..D) backing Virtual RTT `rtt_id` without stalling `run_frame`.
    pub fn set_readback_framebuffer(&mut self, rtt_id: u32, rgba: &[u8]) {
        self.bridge_mut()
            .machine_mut()
            .set_readback_framebuffer(rtt_id, rgba);
    }

    /// Exports raw bytes for a writable media slot (Slot 1 = SPI Save Backup `.sav`).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge_mut().machine_mut().export_media_bytes(slot_id)
    }

    /// Unmounts and clears an optional BYO firmware/BIOS slot (`nds-bios7`, `nds-bios9`,
    /// `nds-firmware`), reverting cleanly back to clean-room HLE.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }
}
