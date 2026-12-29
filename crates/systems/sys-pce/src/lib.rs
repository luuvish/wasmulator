// SPDX-License-Identifier: MIT
//! Complete clean-room PC Engine / TurboGrafx-16, SuperGrafx & CD-ROM² / Super CD-ROM² /
//! Arcade Card system engine (`wasmulator-pce`):
//! - [`profile`]: Hardware profiles (`Auto`, `Pce`, `SuperGrafx`, `CdRom2`, `SuperCdRom2`,
//!   `ArcadeCard`), `PCE_DESCRIPTOR` (`SystemId::Pce = 9`), media/firmware slots, `HUBM` BRAM.
//! - [`hucard`]: HuCard loader (512B copier strip, 384/768 KiB mirror, US bit-swap detection,
//!   Street Fighter II 2.5 MiB `$1FF0-$1FF3`, Populous 32 KiB RAM, Ten no Koe Bank BRAM).
//! - [`vce`]: HuC6260 VCE 9-bit GRB (`512` colors), RGB vs NTSC Composite LUT, `5.37`/`7.16`/`10.74 MHz`
//!   dynamic horizontal dot-clock modes (`256` / `341` / `512` px).
//! - [`vdc`]: Scanline/catch-up HuC6270 VDC (BG tilemap `32×32..128×64`, 64 sprites `16×16..32×64`,
//!   16-sprite/line limit + no-limit toggle, VRAM/SATB DMA + IRQs, `RCR` IRQ, mid-frame scroll splits).
//! - [`vpc`]: SuperGrafx HuC6202 VPC dual-VDC (`VDC1` + `VDC2`) window & 4-zone priority compositor.
//! - [`psg`]: Internal HuC6280 6-channel stereo 5-bit 32-sample wavetable PSG (DDA, LFO FM, noise).
//! - [`adpcm`]: OKI MSM5205 4-bit ADPCM decoder + `64 KiB` ADPCM RAM + half/end IRQ2 flags.
//! - [`cdrom`]: CD-ROM² / Super CD-ROM² / Arcade Card reusing `wasmulator-cdrom-drive` (`.cue`/`.bin`/
//!   `.iso`/`.chd` over sync `BlockStorage` + >64 MiB streaming, SCSI controller, Red Book CD-DA + fader,
//!   `64 KiB` CD RAM, `192 KiB` Super CD RAM, `2 MiB` Arcade Card DRAM + 4 ports, `2 KiB` `HUBM` BRAM).
//! - [`hle_bios`]: Clean-room HLE System Card CD boot stub (`$E000..=$E0FF` jump vectors, zero proprietary bytes).
//! - [`audio`]: Unified PSG + ADPCM + Red Book CD-DA mixer into 16-tap+ SIMD windowed-Sinc 48 kHz DRC.
//! - [`input`]: 4P Multitap + 2-button / 6-button Avenue Pad 6 + Turbo I/II via 128B `InputFrame`.
//! - [`bus`]: 21-bit physical bus + 8-slot Fastmem MMU page cache + Dirty-Page write-watch + CoW ROM cheats.
//! - [`machine`]: [`PceMachine`] implementing [`wasmulator_core_api::Machine`].
//! - [`debug`]: Full [`wasmulator_core_api::DebugInspector`].
//! - [`WasmulatorPce`]: Hybrid ABI `#[wasm_bindgen]` WebAssembly export aligned 1:1 with `apps/web`.

#![forbid(unsafe_code)]

pub mod adpcm;
pub mod audio;
pub mod bus;
pub mod cdrom;
pub mod debug;
pub mod hle_bios;
pub mod hucard;
pub mod input;
pub mod machine;
pub mod profile;
pub mod psg;
pub mod vce;
pub mod vdc;
pub mod vpc;

pub use adpcm::{Adpcm, AdpcmSaveState, ADPCM_RAM_BYTES};
pub use audio::{
    PceAudioMixer, PceAudioSaveState, PCE_AUDIO_MIXER_RATE_HZ, PCE_AUDIO_TICK_MASTER_CYCLES,
};
pub use bus::{MmuSlotKind, PceBus, PceBusMetaSaveState, PCE_WRAM_BYTES, SGX_WRAM_BYTES};
pub use cdrom::{
    cd_irq, ArcadeCard, ArcadePort, CdRomSaveState, CdRomUnit, CddaState, ScsiPhase,
    ARCADE_DRAM_BYTES, CD_RAM_BYTES, SUPER_CD_RAM_BYTES,
};
pub use debug::PCE_MEMORY_REGIONS;
pub use hle_bios::{bios_ram, build_hle_bios_rom, HLE_BIOS_ROM_BYTES};
pub use hucard::{
    HuCard, HuCardMapper, HuCardSaveState, HUCARD_BANK_BYTES, POPULOUS_RAM_BYTES,
    TENNOKOE_BANK_RAM_BYTES,
};
pub use input::{JoypadIo, JoypadSaveState};
pub use machine::{PceMachine, PCE_SCHEMA_VERSION};
pub use profile::{
    create_formatted_bram, firmware_ids, has_bram_hubm_header, media_slots, PceColorSpace,
    PceConfig, PceEffectiveMode, PceHardwareProfile, PcePadConfig, PcePadMode, PceVideoOptions,
    PCE_BRAM_HUBM_HEADER, PCE_BRAM_SIZE_BYTES, PCE_DESCRIPTOR, PCE_DISPLAY_MAX_HEIGHT,
    PCE_DISPLAY_MAX_WIDTH, PCE_FPS_DEN, PCE_FPS_NUM, PCE_LINES_PER_FRAME_262,
    PCE_LINES_PER_FRAME_263, PCE_MASTER_CLOCK_HZ, PCE_MASTER_CYCLES_PER_LINE,
    PCE_SYSCARD_EXPECTED_SIZE_BYTES,
};
pub use psg::{Psg, PsgChannel, PsgSaveState, PSG_CHANNEL_COUNT, PSG_WAVE_LEN};
pub use vce::{grb333_to_rgb888, Vce, VceDotClock, VceSaveState, VCE_CRAM_ENTRIES};
pub use vdc::{
    cr_bits, dcr_bits, status_bits, Vdc, VdcPixel, VdcSaveState, VDC_HW_SPRITE_CELL_LIMIT,
    VDC_MAX_SPRITES, VDC_SATB_WORDS, VDC_VRAM_WORDS,
};
pub use vpc::{Vpc, VpcSaveState};

use wasm_bindgen::prelude::{wasm_bindgen, JsValue};

wasmulator_wasm_bridge::export_wasm_machine!(
    pub struct WasmulatorPce => PceMachine,
    new: PceMachine::new,
    schema_version: PCE_SCHEMA_VERSION
);

#[wasm_bindgen]
impl WasmulatorPce {
    /// Selects the active PCE hardware profile (`"auto"`, `"pce"`, `"supergrafx"`, `"cdrom2"`,
    /// `"super-cdrom2"`, or `"arcade-card"`).
    ///
    /// Whenever the resolved hardware mode changes, the inner machine hard-resets and native
    /// rewind history is cleared via `self.bridge_mut().clear_rewind()` so rewinding can never
    /// cross a hardware-mode boundary into incompatible memory layouts.
    pub fn set_pce_profile(&mut self, profile: &str) {
        let p = PceHardwareProfile::from_slug(profile).unwrap_or(PceHardwareProfile::Auto);
        let prev_mode = self.bridge().machine().effective_mode();
        self.bridge_mut().machine_mut().set_profile(p);
        let next_mode = self.bridge().machine().effective_mode();
        if next_mode != prev_mode {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Configures HuC6260 VCE color space (`"rgb"` or `"composite"`) and authentic 16-sprite/line
    /// hardware limit (`sprite_limit`).
    pub fn set_pce_video_options(&mut self, color_space: &str, sprite_limit: bool) {
        let opts = machine::parse_pce_video_options(color_space, sprite_limit);
        self.bridge_mut().machine_mut().set_video_options(opts);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Configures controller mode (`"2-button"` or `"6-button"`) and Turbo I / II switches.
    pub fn set_pce_pad_mode(&mut self, mode: &str, turbo_i: bool, turbo_ii: bool) {
        let cfg = machine::parse_pce_pad_config(mode, turbo_i, turbo_ii);
        self.bridge_mut().machine_mut().set_pad_config(cfg);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Clears a previously mounted optional BYO System Card (`"pce-syscard"`).
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), JsValue> {
        let prev_mode = self.bridge().machine().effective_mode();
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        if self.bridge().machine().effective_mode() != prev_mode {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
        Ok(())
    }

    /// Exports persistent bytes for writable media slot (`Slot 2` = 2 KiB `HUBM` BRAM).
    pub fn export_media(&self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }
}
