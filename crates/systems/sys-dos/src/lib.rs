// SPDX-License-Identifier: MIT
//! Complete clean-room IBM PC / MS-DOS system engine (`wasmulator-dos`, `SystemId::Dos = 23`):
//! - **CPU**: Reuses `wasmulator-cpu-x86` (`PcXt8086`, `PcAt286`, `Pc386Dx` + 80387 x87 FPU)
//!   with Stage 1 IR (`DecodedBlockCache`), opt-in Stage 2A `jit-wasm` (`use_wasm_jit = false`
//!   default), and Stage 2B Cranelift `native-jit` — `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
//! - **Chipset**: Dual i8259A PIC (`IRQ 0..15`), i8253/8254 PIT, Dual i8237A DMA + 24-bit page
//!   regs, MC146818 CMOS/RTC, i8042 PS/2 + i8255 PPI, NS16550A UART (COM1 Serial Mouse),
//!   2P Gameport (`$201`), Fast A20 gate (`$92`).
//! - **Video**: CGA (`320×200`/`640×200` + mathematical NTSC composite artifact decoder),
//!   EGA planar (`320×200`/`640×350`), register-accurate VGA (Write Modes 0–3, latches, Mode 13h,
//!   unchained Mode X `320×240` w/ split-screen & pel pan, `640×480` 16-color, `80×25` text w/
//!   embedded clean-room MIT CP437 8×8/8×14/8×16 font + soft-font support), and SVGA VESA VBE 2.0
//!   (banked + `4 MiB` LFB up to `640×480`/`800×600`).
//! - **Audio**: Reused `wasmulator-sound-opl4` FM engine (AdLib OPL2 + SB16 OPL3), Sound Blaster 16
//!   DSP (8/16-bit mono/stereo single-cycle & auto-init DMA PCM, 2/3/4-bit ADPCM, CT1745 mixer),
//!   PIT PC Speaker, MPU-401 UART stub, and Red Book CD-DA -> 48 kHz 16-tap+ SIMD Sinc `DrcResampler`.
//! - **Storage & HLE Kernel**: `Upd765::mount_pc_disk` FDD (`0`/`1`), CoW `WCOV` v1 IDE HDD (`2`),
//!   IDE ATAPI CD-ROM (`3`, `.cue/.bin/.chd/.iso`), direct `.exe`/`.com` FAT VFS mount (`4`),
//!   full Clean-Room HLE PC BIOS (`INT 10h/13h/15h/16h/1Ah`) + HLE DOS Kernel (`INT 21h/33h` +
//!   EMS 4.0 / XMS 3.0 / DPMI 0.9 / MSCDEX) + optional BYO `"dos-bios"` / `"dos-vgabios"`.

#![forbid(unsafe_code)]

pub mod audio;
pub mod bus;
pub mod chipset;
pub mod cow;
pub mod cp437_font;
pub mod debug;
pub mod hle_bios;
pub mod hle_dos;
pub mod machine;
pub mod profile;
pub mod smoke_rom;
pub mod storage;
pub mod video;

#[cfg(feature = "wasm")]
pub mod wasm_api;

pub use audio::{
    DosAudio, DosAudioState, Mpu401Stub, Sb16Dsp, SbDmaMode, DOS_AUDIO_NATIVE_RATE_HZ,
};
pub use bus::{
    DosBus, DosBusState, DIRTY_PAGE_WORDS, DPMI_SCRATCH_BYTES, EXT_RAM_CHUNK_BYTES,
    EXT_RAM_TOUCHED_WORDS,
};
pub use chipset::{
    from_bcd, irq, matrix_slot_to_set1, set1_to_ascii, to_bcd, CmosRtc, Dma8237Controller,
    DmaChannel, DosChipset, DualDma, DualPic, Gameport, I8042Controller, Pic8259, Pit8254,
    PitChannel, Uart16550,
};
pub use cow::{CowBlockStorage, CowOverlayStats, COW_BLOCK_SIZE, WCOV_MAGIC};
pub use cp437_font::{
    build_font_8x14, build_font_8x16, build_font_8x8, glyph_8x14, glyph_8x16, glyph_8x8,
    CP437_GLYPH_COUNT,
};
pub use debug::DOS_MEMORY_REGIONS;
pub use hle_bios::{
    build_hle_bios_rom, build_hle_vgabios_rom, init_hle_bios_and_boot, HLE_BIOS_ROM_BYTES,
    HLE_BIOS_SEG, HLE_VGABIOS_ROM_BYTES, HLE_VGABIOS_SEG,
};
pub use hle_dos::{load_dos_executable, DosKernelState, EMS_PAGE_BYTES, EMS_PAGE_FRAME_SEG};
pub use machine::{DosMachine, DOS_SCHEMA_VERSION};
pub use profile::{
    firmware_ids, firmware_sizes, media_slots, DosConfig, DosProfile, DOS_CONV_RAM_BYTES,
    DOS_DEFAULT_RAM_MB, DOS_DESCRIPTOR, DOS_DESCRIPTOR_60, DOS_DESCRIPTOR_AT, DOS_DESCRIPTOR_AT_60,
    DOS_DESCRIPTOR_XT, DOS_DISPLAY_HEIGHT, DOS_DISPLAY_MAX_HEIGHT, DOS_DISPLAY_MAX_WIDTH,
    DOS_DISPLAY_WIDTH, DOS_FPS_60_DEN, DOS_FPS_60_NUM, DOS_FPS_VGA_70_DEN, DOS_FPS_VGA_70_NUM,
    DOS_PIT_CLOCK_HZ, DOS_RAM_MAX_MB, DOS_RAM_MIN_MB,
};
pub use smoke_rom::{
    build_smoke_386dx_vbe2_dpmi_com, build_smoke_at286_modex_opl3_com,
    build_smoke_cow_hdd_fdd_mscdex_com, build_smoke_vga_mode13h_sb16_com,
    build_smoke_xt8086_cga_composite_com, build_synthetic_smoke_cdrom_cue_and_bin,
    build_synthetic_smoke_fdd_image, build_synthetic_smoke_hdd_image, SmokeCase,
};
pub use storage::{
    probe_dos_hdd_geometry, DosHddGeometry, DosStorage, DosStorageState, IdeAtaController,
    IdeAtapiController,
};
pub use video::{
    vbe_mode_geometry, vbe_reg, DosVideo, DosVideoState, VideoModeKind, DOS_FB_MAX_BYTES,
    DOS_VRAM_BYTES, VBE_LFB_PHYS_BASE, VRAM_CHUNK_BYTES,
};

#[cfg(feature = "wasm")]
pub use wasm_api::WasmulatorDos;
