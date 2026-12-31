// SPDX-License-Identifier: MIT
//! Complete clean-room SNK Neo Geo Pocket / Color system engine (`wasmulator-ngp`,
//! `SystemId::Ngp = 21`):
//! - [`profile`]: Exact `6.144 MHz` / `199 × 515` (`≈ 59.9502 Hz`) timing constants, [`NgpConfig`],
//!   [`NgpModel`], [`NgpEffectiveModel`], [`NgpLanguage`], [`NgpMonoPalette`], [`NgpBiosMode`],
//!   locked 1P active-HIGH button bits (`0..=6`), media/firmware slots, and [`NGP_DESCRIPTOR`].
//! - [`ppu`]: K1GE Monochrome & K2GE 4096-Color RGB444 `160 × 152` scanline PPU with Plane 1 & 2,
//!   64 hardware sprites with `H.CHAIN`/`V.CHAIN` relative chaining, rectangular clipping window,
//!   HBlank `TI0` MicroDMA splits, reflective TFT LCD color-correction LUT, and K1GE mono palettes.
//! - [`audio`]: Toshiba T6W28 dual-port stereo PSG (`$4000`/`$4001`, `$A0`/`$A1`) + Dual 8-bit
//!   unsigned PCM DACs (`$A2`/`$A3`) mixed natively into 48 kHz 16-tap+ SIMD `DrcResampler`.
//! - [`flash`]: Cartridge ROM loader (`CS0` + `CS1`, up to 4 MiB) + Toshiba (`TC58FVB*`) & AMD
//!   (`AM29F*`) JEDEC Flash command FSM + compact sparse modified-sector persistence (`NGF1`/`.ngf`).
//! - [`rtc`], [`hle_bios`], [`bus`]: Deterministic calendar RTC (`$90..=$97`), Clean-Room HLE BIOS
//!   (original 8×8 bitmap font, `$6F80..=$6FFF` variables, `SWI 1` & `$FFFE00` vector table) +
//!   optional BYO `ngp-bios` (`64 KiB`), and 4 KiB dirty-page tracked 24-bit TLCS-900/H + Z80A buses.
//! - [`machine`], [`debug`], [`smoke_rom`]: [`NgpMachine`] (`Machine` + Dual-CPU `DebugInspector`),
//!   built-in clean-room TLCS-900/H + Z80A [`build_synthetic_smoke_rom`], and [`WasmulatorNgp`]
//!   Hybrid ABI WASM export aligned 100% with `apps/web/src/abi/wasm-loader.ts`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod audio;
pub mod bus;
pub mod debug;
pub mod flash;
pub mod hle_bios;
pub mod machine;
pub mod ppu;
pub mod profile;
pub mod rtc;
pub mod smoke_rom;

#[cfg(test)]
mod tests;

pub use audio::{
    NgpAudio, NgpAudioSaveState, NGP_AUDIO_INPUT_RATE_HZ, NGP_AUDIO_MASTER_CLOCKS_PER_SAMPLE,
};
pub use bus::{resolve_effective_model, NgpBus, Z80BusView, Z80PeekBus, COM_LOOPBACK_CAPACITY};
pub use debug::NGP_MEMORY_REGIONS;
pub use flash::{
    FlashBlockDesc, FlashChip, FlashChipSaveState, FlashFsmState, NgpCartHeader, NgpCartridge,
    NgpFlashSaveState, FLASH_DEV_16MBIT, FLASH_DEV_4MBIT, FLASH_DEV_8MBIT, FLASH_MFR_AMD,
    FLASH_MFR_SAMSUNG, FLASH_MFR_SHARP, FLASH_MFR_TOSHIBA, NGF1_HEADER_LEN, NGF1_MAGIC,
    NGF1_VERSION,
};
pub use hle_bios::{
    bios_ram, boot_hle_bios, build_clean_room_hle_bios, clean_room_font_glyph, dispatch_vector,
    handle_hle_trap, install_sysfont, ram_user_vector_for_irq, sys_vec, HLE_CALL_STUB_BASE,
    HLE_CALL_STUB_STRIDE, HLE_IDLE_LOOP_ADDR, HLE_RETI_STUB_ADDR, HLE_SYS_VECTOR_TABLE_ADDR,
};
pub use machine::{NgpMachine, NGP_SCHEMA_VERSION};
pub use ppu::{
    rgb444_to_corrected_rgba, rgb444_to_raw_rgba, NgpPpu, NgpPpuSaveState, K1GE_MONO_PAL_BYTES,
    K2GE_CHAR_RAM_BYTES, K2GE_MAX_SPRITES_PER_SCANLINE, K2GE_PALETTE_RAM_BYTES, K2GE_PLANE_BYTES,
    K2GE_SPRITE_COLOR_BYTES, K2GE_SPRITE_RAM_BYTES, K2GE_TILE_COUNT, NGP_FRAMEBUFFER_BYTES,
};
pub use profile::{
    firmware_ids, media_slots, ngp_button_bits, NgpBiosMode, NgpConfig, NgpEffectiveModel,
    NgpLanguage, NgpModel, NgpMonoPalette, NGP_ACTIVE_CLOCKS_PER_LINE, NGP_ACTIVE_LINES,
    NGP_BIOS_BYTES, NGP_CLOCKS_PER_FRAME, NGP_CLOCKS_PER_LINE, NGP_DESCRIPTOR, NGP_DISPLAY_HEIGHT,
    NGP_DISPLAY_WIDTH, NGP_FPS_DEN, NGP_FPS_NUM, NGP_HBLANK_CLOCKS_PER_LINE, NGP_LINES_PER_FRAME,
    NGP_MAIN_RAM_BYTES, NGP_MASTER_CLOCK_HZ, NGP_MAX_CHIP_BYTES, NGP_Z80_CLOCK_HZ,
    NGP_Z80_RAM_BYTES,
};
pub use rtc::NgpRtc;
pub use smoke_rom::{build_synthetic_mono_smoke_rom, build_synthetic_smoke_rom, smoke_addrs};

#[cfg(feature = "wasm")]
mod wasm_api {
    use alloc::string::{String, ToString};
    use alloc::vec::Vec;
    use wasm_bindgen::prelude::wasm_bindgen;

    use crate::machine::{NgpMachine, NGP_SCHEMA_VERSION};
    use crate::profile::{NgpBiosMode, NgpConfig, NgpLanguage, NgpModel, NgpMonoPalette};

    wasmulator_wasm_abi::export_wasm_machine!(
        pub struct WasmulatorNgp => NgpMachine,
        new: NgpMachine::new,
        schema_version: NGP_SCHEMA_VERSION
    );

    #[wasm_bindgen]
    impl WasmulatorNgp {
        /// Applies combined SNK Neo Geo Pocket / Color runtime configuration atomically, matching
        /// `apps/web/src/abi/wasm-loader.ts::setNgpConfig`.
        pub fn set_ngp_config(
            &mut self,
            model: &str,
            language: &str,
            lcd_color_correction: bool,
            mono_palette: &str,
            bios_mode: &str,
        ) {
            let next = NgpConfig {
                model: NgpModel::parse_str(model),
                language: NgpLanguage::parse_str(language),
                lcd_color_correction,
                mono_palette: NgpMonoPalette::parse_str(mono_palette),
                bios_mode: NgpBiosMode::parse_str(bios_mode),
            };
            let hw_changed = self.bridge_mut().machine_mut().set_config(next);
            if hw_changed {
                self.bridge_mut().clear_rewind();
            } else {
                let _ = self.bridge_mut().memory_epoch();
            }
        }

        /// Selects hardware model (`"auto"`, `"mono"`, `"color"`).
        pub fn set_ngp_model(&mut self, model: &str) {
            let changed = self
                .bridge_mut()
                .machine_mut()
                .set_model(NgpModel::parse_str(model));
            if changed {
                self.bridge_mut().clear_rewind();
            } else {
                let _ = self.bridge_mut().memory_epoch();
            }
        }

        /// Selects BIOS language (`"en"`, `"jp"`).
        pub fn set_ngp_language(&mut self, language: &str) {
            let changed = self
                .bridge_mut()
                .machine_mut()
                .set_language(NgpLanguage::parse_str(language));
            if changed {
                self.bridge_mut().clear_rewind();
            } else {
                let _ = self.bridge_mut().memory_epoch();
            }
        }

        /// Configures reflective LCD color correction and K1GE monochrome palette preset.
        pub fn set_ngp_video_options(&mut self, lcd_color_correction: bool, mono_palette: &str) {
            self.bridge_mut().machine_mut().set_video_options(
                lcd_color_correction,
                NgpMonoPalette::parse_str(mono_palette),
            );
            let _ = self.bridge_mut().memory_epoch();
        }

        /// Returns JSON video/runtime options for Web/CLI inspection.
        pub fn video_options_json(&self) -> String {
            self.bridge().machine().video_options_json()
        }

        /// Selects BIOS execution mode (`"auto"`, `"hle"`, `"bios"`).
        pub fn set_ngp_bios_mode(&mut self, bios_mode: &str) {
            let changed = self
                .bridge_mut()
                .machine_mut()
                .set_bios_mode(NgpBiosMode::parse_str(bios_mode));
            if changed {
                self.bridge_mut().clear_rewind();
            } else {
                let _ = self.bridge_mut().memory_epoch();
            }
        }

        /// Unmounts optional local BYO `"ngp-bios"`, reverting seamlessly to Clean-Room HLE BIOS.
        pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), String> {
            self.bridge_mut()
                .machine_mut()
                .clear_firmware(slot_id)
                .map_err(|e| e.to_string())?;
            self.bridge_mut().clear_rewind();
            Ok(())
        }

        /// Exports sparse modified Flash bytes (`NGF1`) for writable Slot 1 (`FLASH`).
        pub fn export_media(&self, slot_id: u8) -> Vec<u8> {
            self.bridge().machine().export_media_bytes(slot_id)
        }
    }
}

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorNgp;
