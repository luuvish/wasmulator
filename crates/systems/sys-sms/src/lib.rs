// SPDX-License-Identifier: MIT
//! Complete clean-room Sega Master System / Game Gear / SG-1000 system engine (`wasmulator-sms`).
//!
//! - [`profile`]: Hardware profiles (`Auto`, `SmsNtsc`, `SmsPal`, `SmsJapanFm`, `GameGear`,
//!   `Sg1000`), timing constants, [`SMS_DESCRIPTOR`], and 6-bit SMS / 12-bit GG / TMS9918A palettes.
//! - [`cartridge`]: `"TMR SEGA"` & Codemasters header inspection, Sega/Codemasters/Korean/4Pak/
//!   SG-1000 mappers, 93C46 serial EEPROM, and battery save persistence (`Slot 1 = SAVE`).
//! - [`vdp`]: Scanline-accurate Sega Mode 4 (192/224/240 lines, scroll locks, left-col blanking,
//!   64 sprites, HINT/VINT, GG 160×144 viewport & LCD color correction) + legacy TMS9918A Modes 0–3.
//! - [`audio`]: SN76489 PSG (with GG `$06` stereo) + YM2413 FM Sound Unit (`$F0..$F2`) routed
//!   through `wasmulator-runtime`'s 16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler.
//! - [`bus`]: Zero-allocation static-dispatch `BusZ80`, optional BYO BIOS (`sms-bios`, `gg-bios`),
//!   Export vs Japan `$3F` TH nationalization, Dirty-Page tracking, and Game Genie / PAR cheats.
//! - [`machine`]: [`SmsMachine`] implementing [`wasmulator_core_api::Machine`].
//! - [`debug`]: Full [`wasmulator_core_api::DebugInspector`] (Z80 regs/disasm, memory, VDP, BPs).
//! - [`smoke_rom`]: Clean-room synthetic SMS & Game Gear Z80 smoke ROM builders.
//! - [`WasmulatorSms`]: Locked `#105` `#[wasm_bindgen]` WebAssembly Hybrid ABI export.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod cartridge;
pub mod debug;
pub mod machine;
pub mod profile;
pub mod smoke_rom;
pub mod vdp;

pub use audio::{SmsAudio, SmsAudioSaveState, AUDIO_STEP_CYCLES};
pub use bus::{
    SmsBus, SmsBusSaveState, DIRTY_PAGE_SRAM_BASE, DIRTY_PAGE_VRAM_BASE, DIRTY_PAGE_WRAM_BASE,
    TOTAL_DIRTY_PAGES,
};
pub use cartridge::{
    compute_sega_checksum, inspect_cartridge_header, BatterySaveSlot, Cartridge,
    CartridgeSaveState, Eeprom93c46, MapperKind, Sg1000RamMode, SmsCartHeader, CART_RAM_8K_BYTES,
    EEPROM_93C46_BYTES, SEGA_SRAM_BYTES,
};
pub use debug::SMS_MEMORY_REGIONS;
pub use machine::{SmsMachine, SMS_SCHEMA_VERSION};
pub use profile::{
    firmware_ids, gg_cram12_to_corrected_rgba, gg_cram12_to_raw_rgba, media_slots,
    sms_cram6_to_rgba, GgColorLut, SmsConfig, SmsEffectiveProfile, SmsFmMode, SmsProfile,
    SmsVideoOptions, GG_DISPLAY_HEIGHT, GG_DISPLAY_WIDTH, GG_VIEWPORT_X, GG_VIEWPORT_Y,
    SG1000_WRAM_BYTES, SMS_CRAM_LUT, SMS_DESCRIPTOR, SMS_DISPLAY_HEIGHT, SMS_DISPLAY_MAX_HEIGHT,
    SMS_DISPLAY_MAX_WIDTH, SMS_DISPLAY_WIDTH, SMS_NTSC_CYCLES_PER_FRAME, SMS_NTSC_FPS_DEN,
    SMS_NTSC_FPS_NUM, SMS_NTSC_MASTER_CLOCK_HZ, SMS_NTSC_SCANLINES, SMS_NTSC_Z80_CLOCK_HZ,
    SMS_PAL_CYCLES_PER_FRAME, SMS_PAL_FPS_DEN, SMS_PAL_FPS_NUM, SMS_PAL_MASTER_CLOCK_HZ,
    SMS_PAL_SCANLINES, SMS_PAL_Z80_CLOCK_HZ, SMS_WRAM_BYTES, SMS_Z80_CYCLES_PER_LINE,
    TMS9918A_PALETTE,
};
pub use smoke_rom::{build_synthetic_gg_smoke_rom, build_synthetic_sms_smoke_rom};
pub use vdp::{Vdp, VdpMode, VdpSaveState, CRAM_BYTES, VRAM_BYTES};

use wasm_bindgen::prelude::wasm_bindgen;

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorSms => SmsMachine,
    new: SmsMachine::new,
    schema_version: SMS_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorSms {
    /// Selects the SMS / Game Gear / SG-1000 hardware profile:
    /// `0 = auto`, `1 = sms-ntsc`, `2 = sms-pal`, `3 = sms-japan-fm`, `4 = game-gear`, `5 = sg1000`.
    ///
    /// Clears native rewind history when the resolved effective profile changes so rewinding
    /// can never jump back across a hardware-profile boundary.
    pub fn set_profile(&mut self, profile: u8) {
        let prev = self.bridge().machine().effective_profile();
        self.bridge_mut()
            .machine_mut()
            .set_profile(SmsProfile::from_code(profile));
        if self.bridge().machine().effective_profile() != prev {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Updates live SMS / Game Gear audio & video options:
    /// - `fm_mode`: `0 = auto`, `1 = on`, `2 = off`
    /// - `sprite_limit`: enforce 8/line (Mode 4) or 4/line (TMS9918A) hardware sprite limit
    /// - `gg_lcd_cc`: apply Game Gear backlit TFT LCD color correction
    pub fn set_video_options(&mut self, fm_mode: u8, sprite_limit: bool, gg_lcd_cc: bool) {
        self.bridge_mut().machine_mut().set_video_options(
            SmsFmMode::from_code(fm_mode),
            sprite_limit,
            gg_lcd_cc,
        );
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns current video options as locked `#105` JSON:
    /// `{"fm_mode":0|1|2,"sprite_limit":bool,"gg_lcd_cc":bool}`.
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options_json()
    }

    /// Exports media bytes for `slot` (`0 = CARTRIDGE`, `1 = SAVE`).
    pub fn export_media(&self, slot: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot)
    }

    /// Clears a previously mounted optional BYO firmware ROM (`"sms-bios"` or `"gg-bios"`).
    pub fn clear_firmware(&mut self, id: &str) -> Result<(), String> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(id)
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }
}
