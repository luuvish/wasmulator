// SPDX-License-Identifier: MIT
//! Complete clean-room GBA system engine (`wasmulator-gba`):
//! - [`profile`]: Timing constants, [`GbaVideoOptions`], [`GbaConfig`], and authoritative
//!   [`GBA_DESCRIPTOR`].
//! - [`cartridge`]: ROM loader (`<= 32 MiB`), header parser, auto-detected SRAM 32 KiB,
//!   EEPROM 512 B / 8 KiB serial protocol, Flash 64 KiB / 128 KiB (Macronix/Sanyo/SST/Panasonic),
//!   and GPIO Seiko S-3511A deterministic RTC (`0x0800_00C4..=0x0800_00C8`).
//! - [`ppu`]: Scanline 2D PPU (`240 × 160` Modes 0–5, 128 OAM sprites, windows, mosaic, 5-bit
//!   color math, reflective GBA LCD color-correction LUT).
//! - [`audio`]: 4 DMG legacy PSG channels + Dual 8-bit Signed Direct Sound FIFOs (`FIFO_A`/`FIFO_B`)
//!   clocked by Timers 0/1 -> `wasmulator-runtime::DrcResampler` (16-tap+ SIMD Sinc 48 kHz).
//! - [`hle_bios`]: Clean-room `16 KiB` HLE BIOS (protected read-latch, IRQ trampoline, documented
//!   SWIs `0x00..=0x2A`), seamlessly overridden when optional BYO `gba-bios` is mounted.
//! - [`bus`]: `BusArm` impl for `CpuArm<ArmV4T>` with Fastmem 4 KiB pages + Dirty-Page bitset,
//!   `WAITCNT` waitstates + prefetch, 4 DMAs, 4 cascading timers, keypad, `IE`/`IF`/`IME`, SIO.
//! - [`debug`]: Full [`wasmulator_core_api::DebugInspector`] (`ARM7TDMI`, 7 regions, video state).
//! - [`machine`]: [`GbaMachine`] implementing [`wasmulator_core_api::Machine`].
//! - [`WasmulatorGba`]: Hybrid ABI `#[wasm_bindgen]` WebAssembly export aligned with `apps/web`.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod cartridge;
pub mod debug;
pub mod hle_bios;
pub mod machine;
pub mod ppu;
pub mod profile;

pub use audio::{DirectSoundFifo, GbaAudio, NoiseChannel, PulseChannel, WaveChannel};
pub use bus::{
    irq_bits, GbaBus, GbaBusStateSnapshot, GbaDmaChannel, GbaPeekBus, GbaSioStub, GbaTimer,
    EWRAM_BYTES, EWRAM_PAGES, IWRAM_BYTES, IWRAM_PAGES, TOTAL_RAM_PAGES,
};
pub use cartridge::{
    CartridgeState, FlashChipId, GbaCartridge, GbaGpioRtc, GbaHeader, SaveType, EEPROM_512_BYTES,
    EEPROM_8K_BYTES, FLASH_128K_BYTES, FLASH_64K_BYTES, GBA_HEADER_BYTES, MAX_GBA_ROM_BYTES,
    SRAM_BYTES,
};
pub use debug::GBA_MEMORY_REGIONS;
pub use hle_bios::{
    execute_gba_hle_swi, hle_bios_word, isqrt_u32, GbaHleMemory, GbaSwiOutcome,
    BIOS_LATCH_POST_BOOT, BIOS_LATCH_POST_IRQ, BIOS_LATCH_POST_SWI, GBA_BIOS_BYTES,
    GBA_BIOS_CHECKSUM,
};
pub use machine::{GbaMachine, GbaSchedulerState, GBA_SCHEMA_VERSION};
pub use ppu::{
    layer_mask, normalize_vram_offset, rgb555_to_rgba8888, BgAffineRegs, GbaPpu, GbaPpuRegs,
    OAM_BYTES, PALETTE_RAM_BYTES, VRAM_BYTES,
};
pub use profile::{
    firmware_ids, media_slots, GbaConfig, GbaVideoOptions, GBA_AUDIO_CYCLES_PER_SAMPLE,
    GBA_AUDIO_SAMPLE_RATE_HZ, GBA_CPU_CLOCK_HZ, GBA_CYCLES_PER_DOT, GBA_CYCLES_PER_FRAME,
    GBA_CYCLES_PER_SCANLINE, GBA_DESCRIPTOR, GBA_DOTS_PER_SCANLINE, GBA_FPS_DEN, GBA_FPS_NUM,
    GBA_HBLANK_START_CYCLE, GBA_HDRAW_CYCLES, GBA_SCANLINES_PER_FRAME, GBA_SCREEN_HEIGHT,
    GBA_SCREEN_WIDTH, GBA_VISIBLE_SCANLINES,
};

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorGba => GbaMachine,
    new: GbaMachine::new,
    schema_version: GBA_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorGba {
    /// Updates GBA video presentation options (reflective LCD color/gamma correction LUT).
    pub fn set_video_options(&mut self, lcd_color_correction: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(GbaVideoOptions {
                lcd_color_correction,
            });
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns the active GBA video options serialized as JSON (`{"lcd_color_correction":...}`).
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options().to_json()
    }

    /// Exports raw bytes for a writable media slot (Slot 1 = Save Backup `.sav`).
    pub fn export_media(&mut self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }

    /// Unmounts and clears an optional BYO firmware/BIOS slot (`gba-bios`), reverting cleanly
    /// back to the clean-room HLE BIOS.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }
}
