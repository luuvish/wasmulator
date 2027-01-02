// SPDX-License-Identifier: MIT
//! Complete clean-room unified Atari 2600 (VCS) & Atari 7800 (ProSystem) system engine
//! (`wasmulator-atari`, `SystemId::Atari = 28`):
//! - **Reused Tier 1 CPU (`wasmulator-cpu-6502`)**: MOS 6507 (13-bit bus, no IRQ/NMI, `RDY` halt
//!   on TIA `WSYNC`) and Atari 6502C "SALLY" (hardware `HALT` DMA bus-stealing during MARIA
//!   bursts + `1.19 MHz` slowdown on TIA/RIOT accesses).
//! - **Atari 2600 (VCS)**: Color-clock-accurate TIA (`3.579545 MHz`, `228` clocks/line),
//!   asymmetric/reflected Playfield, Players/Missiles/Ball (`NUSIZ`, `VDEL`, `RESMP`), normal &
//!   early `HMOVE`, all 15 hardware collision latches, 128-color NTSC / 104-color PAL palette,
//!   optional phosphor-persistence blend, MOS 6532 RIOT timers & switches, 2-ch polynomial audio,
//!   and bankswitching mappers (`2K/4K`, `F8/F6/F4` + Superchip, `FE`, `E0`, `E7`, `3F`, `FA`,
//!   `UA`, `DPC`, `DPC+`).
//! - **Atari 7800 (ProSystem)**: MARIA display-list renderer (`DLL`/`DL` 4-byte & 5-byte extended
//!   headers, indirect character mode, vertical offset, holey DMA, kangaroo mode, `DLI` raster
//!   NMI, all 6 video modes `160A/160B/320A/320B/320C/320D`, 256-color NTSC/PAL palette, NTSC
//!   artifact-color blend), `.a78` v1–v4 SuperGame / Bankset / EXRAM, optional cartridge **POKEY**
//!   (`$4000`/`$0450`), SaveKey/AtariVox 24LC256 I²C EEPROM, and High Score Cart 4 KiB NVRAM.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod cart;
pub mod debug;
pub mod machine;
pub mod maria;
pub mod palette;
pub mod pokey;
pub mod profile;
pub mod riot;
pub mod smoke_rom;
pub mod tia;

#[cfg(feature = "wasm")]
pub mod wasm_api;

pub use audio::{AtariAudio, AtariAudioState, ATARI_INTERMEDIATE_RATE_HZ};
pub use bus::{
    AtariBus, AtariBusState, A7800_WORK_RAM_BYTES, ATARI_MAIN_RAM_SECTION_BYTES,
    MARIA_DMA_START_CLOCK,
};
pub use cart::{
    detect_2600_mapper, A78Header, AtariCartridge, CartridgeState, DpcState, HighScoreCart,
    Mapper2600, Mapper7800, RomCheatPatch, SaveKeyEeprom, SaveKeyI2cState, A78_HEADER_BYTES,
    A78_MAGIC,
};
pub use debug::ATARI_MEMORY_REGIONS;
pub use machine::{AtariMachine, ATARI_SCHEMA_VERSION};
pub use maria::{reg as maria_reg, Maria, MariaState, MARIA_FB_PIXELS};
pub use palette::{
    apply_ntsc_artifact_line, blend_phosphor_50, build_maria_ntsc_palette, build_maria_pal_palette,
    build_tia_ntsc_palette, build_tia_pal_palette, pack_rgba, unpack_rgba, AtariPalettes,
};
pub use pokey::{reg as pokey_reg, Pokey, PokeyState};
pub use profile::{
    firmware_ids, firmware_sizes, media_slots, system_flags, ActiveAtariHardware, AtariConfig,
    AtariController, AtariModel, AtariPokeyMode, AtariRegion, A2600_CYCLES_PER_LINE,
    A2600_NTSC_ACTIVE_HEIGHT, A2600_NTSC_CPU_CLOCK_HZ, A2600_NTSC_HEIGHT, A2600_PAL_CPU_CLOCK_HZ,
    A2600_PAL_HEIGHT, A2600_WIDTH, A7800_HEIGHT, A7800_NTSC_CPU_CLOCK_HZ,
    A7800_NTSC_MARIA_CLOCK_HZ, A7800_PAL_CPU_CLOCK_HZ, A7800_PAL_MARIA_CLOCK_HZ, A7800_WIDTH_160,
    A7800_WIDTH_320, ATARI_DESCRIPTOR, ATARI_DESCRIPTOR_2600_NTSC, ATARI_DESCRIPTOR_2600_PAL,
    ATARI_DESCRIPTOR_7800_NTSC, ATARI_DESCRIPTOR_7800_PAL, ATARI_HSC_NVRAM_BYTES,
    ATARI_JOY_BITMASK_P1, ATARI_JOY_BITMASK_P2, ATARI_MAX_HEIGHT, ATARI_MAX_WIDTH,
    ATARI_NTSC_FPS_DEN, ATARI_NTSC_FPS_NUM, ATARI_NTSC_LINES, ATARI_NTSC_TIA_CLOCK_HZ,
    ATARI_PAL_FPS_DEN, ATARI_PAL_FPS_NUM, ATARI_PAL_LINES, ATARI_PAL_TIA_CLOCK_HZ,
    ATARI_SAVEKEY_EEPROM_BYTES, MARIA_CLOCKS_PER_LINE, TIA_CLOCKS_PER_LINE, TIA_HBLANK_CLOCKS,
};
pub use riot::{reg as riot_reg, Riot6532, RiotState, RIOT_RAM_BYTES};
pub use smoke_rom::{
    build_2600_dpcplus_pal_smoke_rom, build_2600_tia_smoke_rom, build_7800_smoke_a78,
    build_smoke_rom, scenario_for_config, AtariSmokeScenario,
};
pub use tia::{
    rreg as tia_rreg, wreg as tia_wreg, MissileBallCounter, PlayerCounter, Tia, TiaAudioChannel,
    TiaState, TIA_FB_PIXELS,
};

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorAtari;
