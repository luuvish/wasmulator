// SPDX-License-Identifier: MIT
//! Complete clean-room Sega 32X (MARS) system engine (`wasmulator-32x`, `SystemId::Sega32x = 30`):
//! - Composes `wasmulator-md` (`default-features = false`, zero `WasmulatorMd` export overhead) for
//!   Motorola 68000, Zilog Z80, Yamaha YM7101 MD VDP, YM2612 + SN76489 audio, 2P/4P 3/6-button
//!   pads (`0x0180_0AFF`), and SRAM/24Cxx EEPROM persistence.
//! - Dual Hitachi SH-2 (`Master` & `Slave` via `wasmulator-cpu-sh2` @ `23.011 MHz` NTSC /
//!   `22.801 MHz` PAL = `3×` 68k clock) with `256 KiB` shared SDRAM, Dirty-Page + SMC tracking,
//!   and Stage 1 IR / Stage 2A `wasm-jit` / Stage 2B Cranelift `native-jit` 3-way parity.
//! - MARS System Control, `COMM0..7`, `VRES`/`VINT`/`HINT`/`CMD`/`PWM` interrupts, and Dual-Bank
//!   `4 × 16-bit` 68k → SH-2 DREQ Hardware FIFO feeding SH-2 DMAC `DREQ0`.
//! - 32X SuperVDP (`2 × 128 KiB` double-buffered DRAM + Overwrite Image + `256 × 15-bit` RGB555
//!   CRAM, Blank/Packed/Direct/RLE modes, 256-entry Line Table, `SFT`, Auto-Fill, VBlank `FS`,
//!   and exact per-pixel `PRI` + Through-bit compositing with `MdVdp`).
//! - Dual-Channel 12-bit 32X PWM audio mixed cleanly with YM2612 + SN76489 into `MdAudio`'s
//!   48 kHz 16-tap+ SIMD windowed-Sinc `DrcResampler`.
//! - Clean-room HLE MARS bootstrap + optional local BYO Boot ROMs (`32x-g`, `32x-m`, `32x-s`),
//!   clean-room `BuiltInSmoke` `.32x` ROM, `Sega32xActionReplayDecoder` cheats, Adaptive
//!   Dirty-Page XOR+`lz4` Rewind, `WMLT` SaveState, Quad-CPU `DebugInspector`, and
//!   [`Wasmulator32x`] Hybrid ABI WASM export aligned 100% with `apps/web`.

#![forbid(unsafe_code)]

pub mod boot;
pub mod bus;
pub mod debug;
pub mod machine;
pub mod mars;
pub mod profile;
pub mod pwm;
pub mod smoke_rom;
pub mod vdp;

pub use boot::{
    build_hle_icd_mars_master_boot_rom, build_hle_icd_mars_slave_boot_rom, build_hle_sh2_boot_rom,
    compute_rom_checksum, BootRomSet, MarsHeader, HLE_MASTER_INITIAL_SP, HLE_SLAVE_INITIAL_SP,
};
pub use bus::{
    dirty_page_base, Sega32xBus, Sega32xSh2BusView, Sega32xSh2PeekBus, Sega32xZ80BusView,
    Sega32xZ80PeekBus, BUS_WRITER_EXTERNAL, BUS_WRITER_MASTER, BUS_WRITER_SLAVE,
    SEGA32X_MAIN_RAM_PAGES, SEGA32X_MAIN_RAM_TOTAL_BYTES, SEGA32X_SDRAM_PAGES,
};
pub use debug::SEGA32X_MEMORY_REGIONS;
pub use machine::{Sega32xMachine, SEGA32X_SCHEMA_VERSION};
pub use mars::{
    irq_bit, irq_level, DreqFifo, MarsRegs, Sh2IrqState, DREQ_FIFO_BANK_WORDS,
    DREQ_FIFO_TOTAL_WORDS, MARS_COMM_COUNT,
};
pub use profile::{
    descriptor_for_region, firmware_ids, media_slots, parse_32x_region, region_slug, Sega32xConfig,
    Sega32xEffectiveRegion, Sega32xPadMode, Sega32xRegion, Sega32xVideoOptions,
    SEGA32X_ACTIVE_MASTER_CYCLES_PER_LINE, SEGA32X_BOOT_G_BYTES, SEGA32X_BOOT_M_BYTES,
    SEGA32X_BOOT_S_BYTES, SEGA32X_DEFAULT_REWIND_STRIDE, SEGA32X_DESCRIPTOR,
    SEGA32X_DISPLAY_HEIGHT, SEGA32X_DISPLAY_MAX_HEIGHT, SEGA32X_DISPLAY_MAX_WIDTH,
    SEGA32X_DISPLAY_WIDTH, SEGA32X_DRAM_BANK_BYTES, SEGA32X_HBLANK_MASTER_CYCLES_PER_LINE,
    SEGA32X_M68K_CLOCK_DIV, SEGA32X_MASTER_CYCLES_PER_LINE, SEGA32X_NTSC_FPS_DEN,
    SEGA32X_NTSC_FPS_NUM, SEGA32X_NTSC_LINES_PER_FRAME, SEGA32X_NTSC_M68K_HZ,
    SEGA32X_NTSC_MASTER_CLOCK_HZ, SEGA32X_NTSC_SH2_HZ, SEGA32X_PAL_DESCRIPTOR, SEGA32X_PAL_FPS_DEN,
    SEGA32X_PAL_FPS_NUM, SEGA32X_PAL_LINES_PER_FRAME, SEGA32X_PAL_M68K_HZ,
    SEGA32X_PAL_MASTER_CLOCK_HZ, SEGA32X_PAL_SH2_HZ, SEGA32X_SDRAM_BYTES, SEGA32X_SH2_MASTER_DEN,
    SEGA32X_SH2_MASTER_NUM, SEGA32X_Z80_CLOCK_DIV,
};
pub use pwm::{PwmFifo, Sega32xPwm, Sega32xPwmSaveState, PWM_FIFO_CAPACITY};
pub use smoke_rom::{build_synthetic_32x_smoke_rom, smoke_addrs, Sh2Asm};
pub use vdp::{
    rgb555_to_rgba, BitmapMode, Sega32xVdp, Sega32xVdpSaveState, VDP32X_CRAM_BYTES,
    VDP32X_CRAM_ENTRIES, VDP32X_DRAM_MASK,
};

#[cfg(feature = "native-jit")]
pub use wasmulator_cpu_sh2::{Sh2NativeJitBackend, Sh2NativeJitStats};
#[cfg(feature = "wasm-jit")]
pub use wasmulator_cpu_sh2::{Sh2WasmJitBackend, Sh2WasmJitStats};

use wasm_bindgen::prelude::wasm_bindgen;

wasmulator_wasm_abi::export_wasm_machine!(
    pub struct Wasmulator32x => Sega32xMachine,
    new: Sega32xMachine::new_for_wasm,
    schema_version: SEGA32X_SCHEMA_VERSION
);

#[wasm_bindgen]
impl Wasmulator32x {
    /// Selects Sega 32X region (`"auto"`, `"ntsc-u"`, `"ntsc-j"`, `"pal"`, or numeric `"0".."3"`).
    /// Clears native rewind history when the resolved TV timing changes.
    pub fn set_region(&mut self, region: &str) {
        let setting = parse_32x_region(region);
        let changed = self.bridge_mut().machine_mut().set_region(setting);
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Selects 3-button (`false`) or 6-button (`true`) controller protocol on Ports 1–4.
    pub fn set_pad_mode(&mut self, six_button: bool) {
        self.bridge_mut().machine_mut().set_pad_mode(six_button);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Selects Stage 2A `Sh2WasmJitBackend` (`true`) vs Stage 1 IR cache (`false`).
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.bridge_mut().machine_mut().set_use_wasm_jit(enabled);
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Configures Sega 32X video options (composite/dither blend toggle) matching `wasm-loader.ts`.
    pub fn set_32x_video_options(&mut self, composite_blend: bool) {
        self.bridge_mut()
            .machine_mut()
            .set_video_options(Sega32xVideoOptions { composite_blend });
        let _ = self.bridge_mut().memory_epoch();
    }

    /// Fallback video options alias matching `wasm-loader.ts::setSega32xVideoOptions`.
    pub fn set_video_options(&mut self, composite_blend: bool) {
        self.set_32x_video_options(composite_blend);
    }

    /// Returns current Sega 32X video options serialized as JSON (`{"composite_blend":bool}`).
    pub fn video_options_json(&self) -> String {
        self.bridge().machine().video_options_json()
    }

    /// Applies combined Sega 32X runtime configuration atomically, aligned 1:1 with
    /// `apps/web/src/abi/wasm-loader.ts::setSega32xConfig`.
    pub fn set_32x_config(
        &mut self,
        region: &str,
        six_button: bool,
        composite_blend: bool,
        use_wasm_jit: bool,
    ) {
        let setting = parse_32x_region(region);
        let changed = {
            let machine = self.bridge_mut().machine_mut();
            let region_changed = machine.set_region(setting);
            machine.set_pad_mode(six_button);
            machine.set_video_options(Sega32xVideoOptions { composite_blend });
            machine.set_use_wasm_jit(use_wasm_jit);
            region_changed
        };
        if changed {
            self.bridge_mut().clear_rewind();
        } else {
            let _ = self.bridge_mut().memory_epoch();
        }
    }

    /// Exports raw bytes for a media slot (`0 = CARTRIDGE`, `1 = SAVE` SRAM/EEPROM for OPFS).
    pub fn export_media(&self, slot_id: u8) -> Vec<u8> {
        self.bridge().machine().export_media_bytes(slot_id)
    }

    /// Unmounts an optional BYO firmware slot (`"32x-g"`, `"32x-m"`, `"32x-s"`), reverting to HLE.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), String> {
        self.bridge_mut()
            .machine_mut()
            .clear_firmware(slot_id)
            .map_err(|e| e.to_string())?;
        let _ = self.bridge_mut().memory_epoch();
        Ok(())
    }
}
