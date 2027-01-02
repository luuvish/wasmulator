// SPDX-License-Identifier: MIT
//! Complete clean-room Sega Mega Drive / Genesis system engine (`wasmulator-md`):
//! - [`profile`]: Timing constants (`59.9227 Hz` NTSC / `49.7015 Hz` PAL), region detection,
//!   video/audio options, media slots (`0=CARTRIDGE`, `1=SAVE`), and [`MD_DESCRIPTOR`].
//! - [`vdp`]: Scanline/event-accurate Yamaha YM7101 VDP (Planes A/B/Window, H/V-scroll,
//!   80 sprites, Shadow & Highlight, Interlace Mode 1/2, all 3 DMA modes, 4-entry FIFO,
//!   HV counter, `HINT`/`VINT`).
//! - [`audio`]: `wasmulator-sound-opn` (`OpnVariant::Ym2612`) + `wasmulator-sound-sn76489`
//!   (`Sn76489::new_sega()`) mixed into 48 kHz SIMD windowed-Sinc `DrcResampler`.
//! - [`cartridge`] & [`svp`]: Raw `.md`/`.gen`/`.bin` & `.smd` deinterleave, SSF2 up to 32 MiB,
//!   battery SRAM/FRAM, serial I2C EEPROMs (`24C01`..`24C65` + Sega/Acclaim/EA/Codemasters),
//!   clean-room SVP (Samsung SSP1601 DSP), and CoW ROM cheat overlay.
//! - [`input`]: 3-button / 6-button TH-strobed pads + 4P Sega Team Player & EA 4-Way Play
//!   using canonical 128B `InputFrame` (`C` -> `button_bits::R`).
//! - [`bus`]: 24-bit 68000 bus (`tas_allows_write() -> false`) + Z80 sub-bus + `BUSREQ`/`RESET`
//!   + 9-bit serial bank register + 4 KiB Dirty-Page Rewind tracking.
//! - [`machine`] & [`debug`]: [`MdMachine`] implementing [`wasmulator_core_api::Machine`] and
//!   [`wasmulator_core_api::DebugInspector`], plus [`WasmulatorMd`] Hybrid ABI WASM export.
//! - [`smoke_rom`]: Clean-room synthetic Mega Drive smoke & benchmark ROM builder.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod cartridge;
pub mod debug;
pub mod input;
pub mod machine;
pub mod profile;
pub mod smoke_rom;
pub mod svp;
pub mod vdp;

pub use audio::{MdAudio, MdAudioSaveState, MD_MASTER_CYCLES_PER_FM_SAMPLE};
pub use bus::{
    MdBus, MdExpandedBus, MdExpandedPeekBus, MdExpandedZ80BusView, MdExpandedZ80PeekBus,
    MdExpansionBus, Z80BusView, Z80PeekBus, MCD_GATE_ARRAY_END, MCD_GATE_ARRAY_START,
    MD_WRAM_BYTES, MD_Z80_RAM_BYTES,
};
pub use cartridge::{
    deinterleave_smd_if_needed, detect_region_from_header, is_smd_format, CartridgeSaveState,
    EepromConfig, EepromKind, EepromWiring, MdCartHeader, MdCartridge, SerialEeprom,
    SramAccessMode, SSF2_BANK_BYTES,
};
pub use debug::MD_MEMORY_REGIONS;
pub use input::{MdInputSaveState, MdIoController, MdMultitapMode, MdPadButtons};
pub use machine::{MdMachine, MD_SCHEMA_VERSION};
pub use profile::{
    media_slots, MdConfig, MdEffectiveRegion, MdPadMode, MdRegionSetting, MdVideoOptions,
    MD_ACTIVE_MASTER_CYCLES_PER_LINE, MD_DESCRIPTOR, MD_DISPLAY_HEIGHT, MD_DISPLAY_MAX_HEIGHT,
    MD_DISPLAY_MAX_WIDTH, MD_DISPLAY_WIDTH, MD_HBLANK_MASTER_CYCLES_PER_LINE, MD_M68K_CLOCK_DIV,
    MD_MASTER_CYCLES_PER_LINE, MD_NTSC_FPS_DEN, MD_NTSC_FPS_NUM, MD_NTSC_LINES_PER_FRAME,
    MD_NTSC_M68K_HZ, MD_NTSC_MASTER_CLOCK_HZ, MD_PAL_DESCRIPTOR, MD_PAL_FPS_DEN, MD_PAL_FPS_NUM,
    MD_PAL_LINES_PER_FRAME, MD_PAL_M68K_HZ, MD_PAL_MASTER_CLOCK_HZ, MD_Z80_CLOCK_DIV,
};
pub use smoke_rom::{build_synthetic_smoke_rom, smoke_addrs};
pub use svp::{SvpCore, SvpSaveState, SVP_DRAM_BYTES, SVP_DRAM_WORDS, SVP_IRAM_WORDS};
pub use vdp::{
    MdVdp, Pending68kDma, VdpSaveState, VDP_CRAM_ENTRIES, VDP_DAC_HIGHLIGHT_LUT,
    VDP_DAC_NORMAL_LUT, VDP_DAC_SHADOW_LUT, VDP_VRAM_BYTES, VDP_VSRAM_ENTRIES,
};

#[cfg(feature = "wasm")]
use wasm_bindgen::prelude::wasm_bindgen;

#[cfg(feature = "wasm")]
wasmulator_wasm_abi::export_wasm_machine!(
    pub struct WasmulatorMd => MdMachine,
    new: MdMachine::new,
    schema_version: MD_SCHEMA_VERSION
);

#[cfg(feature = "wasm")]
#[wasm_bindgen]
impl WasmulatorMd {
    /// Configures Mega Drive video & YM2612 DAC options aligned 1:1 with `apps/web` (#105).
    pub fn set_video_options(
        &mut self,
        deinterlace_bob: bool,
        composite_blend: bool,
        sprite_limit: bool,
        ym2612_ladder: bool,
    ) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(MdVideoOptions {
                deinterlace_bob,
                composite_blend,
                sprite_limit,
                ym2612_ladder,
            });
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Returns locked `#105` JSON:
    /// `{"deinterlace_bob":bool,"composite_blend":bool,"sprite_limit":bool,"ym2612_ladder":bool}`.
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options_json()
    }

    /// Selects 3-button (`false`) or 6-button (`true`) controller protocol on Ports 1/2 & multitap.
    pub fn set_pad_mode(&mut self, six_button: bool) {
        self.bridge_mut().machine_mut().set_pad_mode(six_button);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects Mega Drive region (`0 = auto`, `1 = ntsc-u`, `2 = ntsc-j`, `3 = pal`).
    /// Clears native rewind history if the resolved hardware region changed.
    pub fn set_region(&mut self, region: u8) {
        let setting = MdRegionSetting::from_code(region);
        let changed = self.bridge_mut().machine_mut().set_region(setting);
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Exports raw bytes for a media slot (`0 = CARTRIDGE`, `1 = SAVE`).
    pub fn export_media(&self, slot: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot)
    }
}
