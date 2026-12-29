// SPDX-License-Identifier: MIT
//! Clean-room NDS foundational hardware subsystems (`wasmulator-nds`):
//! - [`profile`]: Timing constants, [`NdsConfig`], and authoritative [`NDS_DESCRIPTOR`].
//! - [`cartridge`]: Clean-room NDS header parser, 64 KiB LRU chunked ROM streaming
//!   (`BlockStorage`), Gamecard ROM command protocol, and auto-detected SPI Save Backup.
//! - [`vram`]: 656 KiB VRAM (`Banks A..I`), exact `VRAMCNT_A..I` routing tables, 2 KiB Palette
//!   RAM, 2 KiB OAM, and async `DISPCAPCNT` readback injection.
//! - [`ppu2d`]: Dual 2D Engines (Engine A + Engine B, Modes 0–6, 128 OAM sprites/engine, windows,
//!   color effects, `MASTER_BRIGHT`, `POWCNT1` swap, LCD color correction LUT, `DISPCAPCNT`).
//! - [`gx3d`]: GX 3D Geometry Engine (`SHADER_NDS_3D` `WGP1` emitter + deterministic software 3D
//!   rasterizer).
//! - [`audio`]: 16-channel ARM7 Sound Engine (PCM8/PCM16/ADPCM/PSG/Noise + 2 capture channels).
//! - [`hle_bios`]: Clean-room HLE BIOS SWI handlers & virtual 256 KiB SPI Firmware generator.
//! - [`wifi`]: Clean-room Local Loopback Wi-Fi Stub (`$0480_0000..$0480_FFFF`).

#![forbid(unsafe_code)]

pub mod audio;
pub mod cartridge;
pub mod gx3d;
pub mod hle_bios;
pub mod ppu2d;
pub mod profile;
pub mod vram;
pub mod wifi;

pub use audio::{
    AudioMemoryBus, NdsAudio, SoundCapture, SoundChannel, SoundFormat, NDS_CAPTURE_CHANNELS,
    NDS_SOUND_CHANNELS,
};
pub use cartridge::{
    compute_chip_id, crc16_nds, strip_dsv_footer, BoxedBlockStorage, CartridgeState, NdsCartridge,
    NdsHeader, SaveBackupType, SecureAreaStatus, SpiBackup, MAX_GAMECARD_TRANSFER_BYTES,
    NDS_HEADER_BYTES,
};
pub use gx3d::{
    decode_nds_texture, pack_nds3d_attr0, tex_flags, DecodedTextureMeta, GxTriangle, GxVertex,
    Mat4Fixed, NdsGx3d, Wgp1Encoder, Wgp1Sink, INDEX_FORMAT_U16, INDEX_FORMAT_U32,
    MAX_NDS_POLYGONS, MAX_NDS_VERTICES, SHADER_NDS_3D_UNIFORM_SLOT0_BYTES,
    SHADER_NDS_3D_UNIFORM_SLOT1_BYTES, SHADER_NDS_3D_VERTEX_STRIDE, TEX_FORMAT_RGBA8888,
    TOPOLOGY_TRIANGLE_LIST,
};
pub use hle_bios::{
    execute_hle_swi, generate_virtual_firmware, get_sine_table, isqrt_u32, FirmwareSpi, HleCpuKind,
    HleMemory, HleSwiOutcome, HleSwiRegs, FIRMWARE_USER_SETTINGS_0, FIRMWARE_USER_SETTINGS_1,
    VIRTUAL_FIRMWARE_BYTES,
};
pub use ppu2d::{
    rgb555_to_rgb666, rgb666_to_rgb555_opaque, rgb666_to_rgba8888, BgAffineRegs, DispCapRequest,
    NdsPpu2d, Ppu2dEngine,
};
pub use profile::{
    clamp_3d_scale, firmware_ids, media_slots, NdsConfig, NDS_ARM7_CLOCK_HZ,
    NDS_ARM7_CYCLES_PER_SAMPLE, NDS_ARM7_CYCLES_PER_SCANLINE, NDS_ARM9_CLOCK_HZ,
    NDS_ARM9_CYCLES_PER_SCANLINE, NDS_AUDIO_SAMPLE_RATE_HZ, NDS_DESCRIPTOR, NDS_DOTS_PER_SCANLINE,
    NDS_FPS_DEN, NDS_FPS_NUM, NDS_MAX_3D_SCALE, NDS_MIN_3D_SCALE, NDS_SCANLINES_PER_FRAME,
    NDS_SCREEN_HEIGHT, NDS_SCREEN_WIDTH, NDS_VISIBLE_SCANLINES,
};
pub use vram::{
    bank, NdsVram, VramSnapshot, BANK_OFFSETS, BANK_SIZES, OAM_BYTES, PALETTE_RAM_BYTES,
    VRAM_BANK_COUNT, VRAM_TOTAL_BYTES,
};
pub use wifi::{wifi_irq, NdsWifiStub, WIFI_HARDWARE_ID, WIFI_RAM_BYTES};
