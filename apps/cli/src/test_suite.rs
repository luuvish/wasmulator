// SPDX-License-Identifier: MIT
//! Declarative test-suite runner (`wasmulator test-suite --manifest <path.toml>`).
//!
//! Supports:
//! - `nestest_log`: line-by-line PC/opcode/A/X/Y/P/SP/cycle check + result RAM check
//! - `blargg_6000`: polling `$6000`, `$DE $B0 $61` signature, `0x81` soft-reset delay, `$6004` text
//! - `framebuffer_hash`: `xxHash64` framebuffer check + nametable text fallback
//! - `[determinism]`: SaveState split-run determinism & Rewind round-trip determinism via `.wmov.jsonl`

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, GpuCommandIter, GpuCommandOpcode,
    InputFrame, Machine, NullAudioSink, ResetKind, SystemId, VecAudioSink,
};
#[cfg(feature = "sys-gb")]
use wasmulator_gb::GbMachine;
#[cfg(feature = "sys-pce")]
use wasmulator_pce::PceMachine;
use wasmulator_runtime::{
    load_machine_state, save_machine_state, xxhash64, RewindBuffer, RewindConfig, SchemaPolicy,
};
#[cfg(feature = "sys-saturn")]
use wasmulator_saturn::SaturnMachine;
#[cfg(feature = "sys-x68k")]
use wasmulator_x68k::X68kMachine;

use crate::cli::{parse_system_id, TestSuiteArgs};
use crate::compare::parse_nestest_trace_line;
use crate::error::CliError;
use crate::factory::{mount_launch_assets, CliMachine, MachineFactory, MachineLaunchConfig};
use crate::media_io::{framebuffer_to_rgba, hash_framebuffer, read_rgba_png};
use crate::run::{allocate_framebuffer, allocate_gpu_command_buffer, load_movie_file};

/// Top-level declarative test suite manifest (`tests/suites/<system>.toml`).
#[derive(Clone, Debug, Deserialize)]
pub struct SuiteManifest {
    pub schema_version: u32,
    pub system: String,
    pub asset_root: String,
    #[serde(default)]
    pub fetch_manifest: Option<String>,
    #[serde(default)]
    pub determinism: Option<DeterminismSpec>,
    #[serde(default)]
    pub cases: Vec<TestCaseSpec>,
}

/// Automated SaveState split-run & Rewind round-trip determinism check specification.
#[derive(Clone, Debug, Deserialize)]
pub struct DeterminismSpec {
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub region: Option<String>,
    #[serde(default)]
    pub mapper: Option<String>,
    #[serde(default)]
    pub msx_audio: bool,
    #[serde(default)]
    pub moonsound: bool,
    #[serde(default)]
    pub snes_pseudo_hires: bool,
    #[serde(default)]
    pub snes_deinterlace: Option<String>,
    #[serde(default)]
    pub snes_mouse_port: Option<i8>,
    #[serde(default)]
    pub nds_3d_scale: Option<u8>,
    #[serde(default)]
    pub nds_lcd_correction: bool,
    #[serde(default)]
    pub psp_3d_scale: Option<u8>,
    #[serde(default)]
    pub psp_wasm_jit: bool,
    #[serde(default)]
    pub native_jit: bool,
    #[serde(default)]
    pub psp_lcd_correction: bool,
    #[serde(default)]
    pub gba_lcd_color_correction: bool,
    #[serde(default)]
    pub gb_palette: Option<String>,
    #[serde(default)]
    pub gb_color_correction: Option<bool>,
    #[serde(default)]
    pub psx_scale: Option<u8>,
    #[serde(default)]
    pub psx_pgxp: Option<bool>,
    #[serde(default)]
    pub psx_dither: Option<bool>,
    #[serde(default)]
    pub psx_controller: Option<String>,
    #[serde(default)]
    pub pce_color_space: Option<String>,
    #[serde(default)]
    pub pce_sprite_limit: Option<bool>,
    #[serde(default)]
    pub pce_pad_mode: Option<String>,
    #[serde(default)]
    pub pce_turbo_i: bool,
    #[serde(default)]
    pub pce_turbo_ii: bool,
    #[serde(default)]
    pub pc88_mode: Option<String>,
    #[serde(default, alias = "pc88_scanlines")]
    pub scanlines_200: bool,
    #[serde(default)]
    pub md_pad_mode: Option<String>,
    #[serde(default)]
    pub md_deinterlace: Option<String>,
    #[serde(default)]
    pub md_composite_blend: bool,
    #[serde(default)]
    pub md_sprite_limit: Option<bool>,
    #[serde(default)]
    pub md_ym2612_ladder: Option<bool>,
    #[serde(default)]
    pub sms_fm_mode: Option<String>,
    #[serde(default)]
    pub sms_sprite_limit: Option<bool>,
    #[serde(default)]
    pub sms_gg_lcd_cc: Option<bool>,
    #[serde(default)]
    pub x68k_ram_mb: Option<u8>,
    #[serde(default)]
    pub x68k_text: Option<bool>,
    #[serde(default)]
    pub x68k_gvram: Option<bool>,
    #[serde(default)]
    pub x68k_sprites: Option<bool>,
    #[serde(default)]
    pub x68k_bg: Option<bool>,
    #[serde(default)]
    pub x68k_extended_sprites: bool,
    #[serde(default)]
    pub pc98_profile: Option<String>,
    #[serde(default)]
    pub pc98_sound: Option<String>,
    #[serde(default, alias = "scanlines_24k")]
    pub pc98_scanlines: bool,
    #[serde(default)]
    pub pc98_disk_index: Option<usize>,
    #[serde(default)]
    pub pc98_disk2_index: Option<usize>,
    #[serde(default)]
    pub n64_scale: Option<u8>,
    #[serde(default)]
    pub n64_rsp: Option<String>,
    #[serde(default)]
    pub n64_rdp: Option<String>,
    #[serde(default)]
    pub n64_expansion_pak: Option<bool>,
    #[serde(default)]
    pub n64_vi_aa_divot: Option<bool>,
    #[serde(default)]
    pub n64_vi_gamma: Option<bool>,
    #[serde(default)]
    pub n64_widescreen: bool,
    #[serde(default)]
    pub n64_pak: Option<String>,
    #[serde(default)]
    pub n64_wasm_jit: bool,
    #[serde(default)]
    pub dc_scale: Option<u8>,
    #[serde(default)]
    pub dc_cable: Option<String>,
    #[serde(default)]
    pub dc_oit: Option<bool>,
    #[serde(default)]
    pub dc_modifier_volumes: Option<bool>,
    #[serde(default)]
    pub dc_widescreen: bool,
    #[serde(default)]
    pub dc_show_vmu_lcd: Option<bool>,
    #[serde(default)]
    pub dc_maple: Option<String>,
    #[serde(default)]
    pub dc_wasm_jit: bool,
    #[serde(default)]
    pub saturn_scale: Option<u8>,
    #[serde(default)]
    pub saturn_mesh_smooth: Option<bool>,
    #[serde(default)]
    pub saturn_deinterlace_bob: Option<bool>,
    #[serde(default)]
    pub saturn_cart_slot: Option<String>,
    #[serde(default)]
    pub saturn_pad_mode: Option<String>,
    #[serde(default)]
    pub saturn_wasm_jit: bool,
    #[serde(default)]
    pub sega32x_pad_mode: Option<String>,
    #[serde(default)]
    pub sega32x_composite_blend: Option<bool>,
    #[serde(default)]
    pub sega32x_wasm_jit: bool,
    #[serde(default)]
    pub neogeo_crop_overscan: Option<bool>,
    #[serde(default)]
    pub neogeo_sprite_limit: Option<bool>,
    #[serde(default)]
    pub neogeo_bios_mode: Option<String>,
    #[serde(default)]
    pub neogeo_dip_switches: Option<u8>,
    #[serde(default)]
    pub cps_rotation: Option<String>,
    #[serde(default)]
    pub cps_tate_rotate_controls: Option<bool>,
    #[serde(default)]
    pub cps_players: Option<u8>,
    #[serde(default)]
    pub cps_qsound_echo: Option<bool>,
    #[serde(default)]
    pub cps_dips: Option<String>,
    #[serde(default)]
    pub ws_orientation: Option<String>,
    #[serde(default)]
    pub ws_auto_rotate_controls: Option<bool>,
    #[serde(default)]
    pub ws_lcd_color_correction: Option<bool>,
    #[serde(default)]
    pub ws_lcd_persistence: Option<bool>,
    #[serde(default)]
    pub ws_mono_palette: Option<String>,
    #[serde(default)]
    pub ngp_language: Option<String>,
    #[serde(default)]
    pub ngp_lcd_color_correction: Option<bool>,
    #[serde(default)]
    pub ngp_mono_palette: Option<String>,
    #[serde(default)]
    pub ngp_bios_mode: Option<String>,
    #[serde(default)]
    pub vb_stereo_mode: Option<String>,
    #[serde(default)]
    pub vb_eye_select: Option<String>,
    #[serde(default)]
    pub vb_anaglyph_ghosting: Option<u8>,
    #[serde(default)]
    pub vb_parallax_scale: Option<u16>,
    #[serde(default)]
    pub dos_ram_mb: Option<u8>,
    #[serde(default)]
    pub dos_cga_composite: Option<bool>,
    #[serde(default)]
    pub dos_wasm_jit: bool,
    #[serde(default)]
    pub fmtowns_ram_mb: Option<u8>,
    #[serde(default)]
    pub fmtowns_scanlines: Option<String>,
    #[serde(default)]
    pub fmtowns_wasm_jit: bool,
    #[serde(default)]
    pub mcd_pad_mode: Option<String>,
    #[serde(default)]
    pub mcd_deinterlace: Option<String>,
    #[serde(default)]
    pub mcd_composite_blend: Option<bool>,
    #[serde(default)]
    pub mcd_bram_cart: Option<bool>,
    #[serde(default)]
    pub c64_sid_model: Option<String>,
    #[serde(default)]
    pub c64_digi_boost: Option<bool>,
    #[serde(default)]
    pub c64_show_borders: Option<bool>,
    #[serde(default)]
    pub c64_joy_swap: Option<bool>,
    #[serde(default)]
    pub c64_mouse_1351: Option<bool>,
    #[serde(default)]
    pub c64_true_drive_1541: Option<bool>,
    #[serde(default)]
    pub amiga_chip_ram_kb: Option<u16>,
    #[serde(default)]
    pub amiga_slow_ram_kb: Option<u16>,
    #[serde(default)]
    pub amiga_fast_ram_mb: Option<u8>,
    #[serde(default)]
    pub amiga_deinterlace: Option<String>,
    #[serde(default)]
    pub amiga_audio_filter: Option<String>,
    #[serde(default)]
    pub amiga_stereo_sep: Option<u8>,
    #[serde(default)]
    pub amiga_floppy_turbo: Option<bool>,
    #[serde(default)]
    pub amiga_cd32_pad: Option<bool>,
    #[serde(default)]
    pub coleco_sgm: Option<bool>,
    #[serde(default)]
    pub coleco_sprite_limit: Option<bool>,
    #[serde(default)]
    pub coleco_overscan_border: Option<bool>,
    #[serde(default)]
    pub coleco_bios_mode: Option<String>,
    #[serde(default)]
    pub coleco_controller: Option<String>,
    #[serde(default)]
    pub atari_model: Option<String>,
    #[serde(default)]
    pub atari_phosphor_blend: Option<bool>,
    #[serde(default)]
    pub atari_artifact_colors: Option<bool>,
    #[serde(default)]
    pub atari_controller: Option<String>,
    #[serde(default)]
    pub atari_pokey: Option<String>,
    #[serde(default)]
    pub atari_hsc: Option<bool>,
    #[serde(default)]
    pub lynx_model: Option<String>,
    #[serde(default)]
    pub lynx_orientation: Option<String>,
    #[serde(default)]
    pub lynx_auto_rotate_controls: Option<bool>,
    #[serde(default)]
    pub lynx_lcd_color_correction: Option<bool>,
    #[serde(default)]
    pub lynx_lcd_grid: Option<bool>,
    #[serde(default)]
    pub lynx_bios_mode: Option<String>,
    #[serde(default)]
    pub smoke_rom: String,
    #[serde(default)]
    pub smoke_movie: String,
    #[serde(default)]
    pub bios: BTreeMap<String, String>,
    #[serde(default)]
    pub firmware: BTreeMap<String, String>,
    #[serde(default)]
    pub save: Option<String>,
    #[serde(default)]
    pub cdrom: Option<String>,
    #[serde(default)]
    pub mc0: Option<String>,
    #[serde(default)]
    pub mc1: Option<String>,
    #[serde(default)]
    pub cart_b: Option<String>,
    #[serde(default, alias = "drive_1")]
    pub floppy_a: Option<String>,
    #[serde(default, alias = "drive_2")]
    pub floppy_b: Option<String>,
    #[serde(default)]
    pub cassette: Option<String>,
    #[serde(default, alias = "hdd0")]
    pub hdd: Option<String>,
    pub total_frames: u64,
    pub save_state_split_frame: u64,
    pub rewind_frames: u64,
}

/// Single test case entry in a suite manifest.
#[derive(Clone, Debug, Deserialize)]
pub struct TestCaseSpec {
    pub name: String,
    pub suite: String,
    pub category: String,
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub rom: Option<String>,
    #[serde(default)]
    pub region: Option<String>,
    #[serde(default)]
    pub mapper: Option<String>,
    #[serde(default)]
    pub msx_audio: bool,
    #[serde(default)]
    pub moonsound: bool,
    #[serde(default)]
    pub snes_pseudo_hires: bool,
    #[serde(default)]
    pub snes_deinterlace: Option<String>,
    #[serde(default)]
    pub snes_mouse_port: Option<i8>,
    #[serde(default)]
    pub nds_3d_scale: Option<u8>,
    #[serde(default)]
    pub nds_lcd_correction: bool,
    #[serde(default)]
    pub psp_3d_scale: Option<u8>,
    #[serde(default)]
    pub psp_wasm_jit: bool,
    #[serde(default)]
    pub native_jit: bool,
    #[serde(default)]
    pub psp_lcd_correction: bool,
    #[serde(default)]
    pub gba_lcd_color_correction: bool,
    #[serde(default)]
    pub gb_palette: Option<String>,
    #[serde(default)]
    pub gb_color_correction: Option<bool>,
    #[serde(default)]
    pub psx_scale: Option<u8>,
    #[serde(default)]
    pub psx_pgxp: Option<bool>,
    #[serde(default)]
    pub psx_dither: Option<bool>,
    #[serde(default)]
    pub psx_controller: Option<String>,
    #[serde(default)]
    pub pce_color_space: Option<String>,
    #[serde(default)]
    pub pce_sprite_limit: Option<bool>,
    #[serde(default)]
    pub pce_pad_mode: Option<String>,
    #[serde(default)]
    pub pce_turbo_i: bool,
    #[serde(default)]
    pub pce_turbo_ii: bool,
    #[serde(default)]
    pub pc88_mode: Option<String>,
    #[serde(default, alias = "pc88_scanlines")]
    pub scanlines_200: bool,
    #[serde(default)]
    pub md_pad_mode: Option<String>,
    #[serde(default)]
    pub md_deinterlace: Option<String>,
    #[serde(default)]
    pub md_composite_blend: bool,
    #[serde(default)]
    pub md_sprite_limit: Option<bool>,
    #[serde(default)]
    pub md_ym2612_ladder: Option<bool>,
    #[serde(default)]
    pub sms_fm_mode: Option<String>,
    #[serde(default)]
    pub sms_sprite_limit: Option<bool>,
    #[serde(default)]
    pub sms_gg_lcd_cc: Option<bool>,
    #[serde(default)]
    pub x68k_ram_mb: Option<u8>,
    #[serde(default)]
    pub x68k_text: Option<bool>,
    #[serde(default)]
    pub x68k_gvram: Option<bool>,
    #[serde(default)]
    pub x68k_sprites: Option<bool>,
    #[serde(default)]
    pub x68k_bg: Option<bool>,
    #[serde(default)]
    pub x68k_extended_sprites: bool,
    #[serde(default)]
    pub pc98_profile: Option<String>,
    #[serde(default)]
    pub pc98_sound: Option<String>,
    #[serde(default, alias = "scanlines_24k")]
    pub pc98_scanlines: bool,
    #[serde(default)]
    pub pc98_disk_index: Option<usize>,
    #[serde(default)]
    pub pc98_disk2_index: Option<usize>,
    #[serde(default)]
    pub n64_scale: Option<u8>,
    #[serde(default)]
    pub n64_rsp: Option<String>,
    #[serde(default)]
    pub n64_rdp: Option<String>,
    #[serde(default)]
    pub n64_expansion_pak: Option<bool>,
    #[serde(default)]
    pub n64_vi_aa_divot: Option<bool>,
    #[serde(default)]
    pub n64_vi_gamma: Option<bool>,
    #[serde(default)]
    pub n64_widescreen: bool,
    #[serde(default)]
    pub n64_pak: Option<String>,
    #[serde(default)]
    pub n64_wasm_jit: bool,
    #[serde(default)]
    pub dc_scale: Option<u8>,
    #[serde(default)]
    pub dc_cable: Option<String>,
    #[serde(default)]
    pub dc_oit: Option<bool>,
    #[serde(default)]
    pub dc_modifier_volumes: Option<bool>,
    #[serde(default)]
    pub dc_widescreen: bool,
    #[serde(default)]
    pub dc_show_vmu_lcd: Option<bool>,
    #[serde(default)]
    pub dc_maple: Option<String>,
    #[serde(default)]
    pub dc_wasm_jit: bool,
    #[serde(default)]
    pub saturn_scale: Option<u8>,
    #[serde(default)]
    pub saturn_mesh_smooth: Option<bool>,
    #[serde(default)]
    pub saturn_deinterlace_bob: Option<bool>,
    #[serde(default)]
    pub saturn_cart_slot: Option<String>,
    #[serde(default)]
    pub saturn_pad_mode: Option<String>,
    #[serde(default)]
    pub saturn_wasm_jit: bool,
    #[serde(default)]
    pub sega32x_pad_mode: Option<String>,
    #[serde(default)]
    pub sega32x_composite_blend: Option<bool>,
    #[serde(default)]
    pub sega32x_wasm_jit: bool,
    #[serde(default)]
    pub neogeo_crop_overscan: Option<bool>,
    #[serde(default)]
    pub neogeo_sprite_limit: Option<bool>,
    #[serde(default)]
    pub neogeo_bios_mode: Option<String>,
    #[serde(default)]
    pub neogeo_dip_switches: Option<u8>,
    #[serde(default)]
    pub cps_rotation: Option<String>,
    #[serde(default)]
    pub cps_tate_rotate_controls: Option<bool>,
    #[serde(default)]
    pub cps_players: Option<u8>,
    #[serde(default)]
    pub cps_qsound_echo: Option<bool>,
    #[serde(default)]
    pub cps_dips: Option<String>,
    #[serde(default)]
    pub ws_orientation: Option<String>,
    #[serde(default)]
    pub ws_auto_rotate_controls: Option<bool>,
    #[serde(default)]
    pub ws_lcd_color_correction: Option<bool>,
    #[serde(default)]
    pub ws_lcd_persistence: Option<bool>,
    #[serde(default)]
    pub ws_mono_palette: Option<String>,
    #[serde(default)]
    pub ngp_language: Option<String>,
    #[serde(default)]
    pub ngp_lcd_color_correction: Option<bool>,
    #[serde(default)]
    pub ngp_mono_palette: Option<String>,
    #[serde(default)]
    pub ngp_bios_mode: Option<String>,
    #[serde(default)]
    pub vb_stereo_mode: Option<String>,
    #[serde(default)]
    pub vb_eye_select: Option<String>,
    #[serde(default)]
    pub vb_anaglyph_ghosting: Option<u8>,
    #[serde(default)]
    pub vb_parallax_scale: Option<u16>,
    #[serde(default)]
    pub dos_ram_mb: Option<u8>,
    #[serde(default)]
    pub dos_cga_composite: Option<bool>,
    #[serde(default)]
    pub dos_wasm_jit: bool,
    #[serde(default)]
    pub fmtowns_ram_mb: Option<u8>,
    #[serde(default)]
    pub fmtowns_scanlines: Option<String>,
    #[serde(default)]
    pub fmtowns_wasm_jit: bool,
    #[serde(default)]
    pub mcd_pad_mode: Option<String>,
    #[serde(default)]
    pub mcd_deinterlace: Option<String>,
    #[serde(default)]
    pub mcd_composite_blend: Option<bool>,
    #[serde(default)]
    pub mcd_bram_cart: Option<bool>,
    #[serde(default)]
    pub c64_sid_model: Option<String>,
    #[serde(default)]
    pub c64_digi_boost: Option<bool>,
    #[serde(default)]
    pub c64_show_borders: Option<bool>,
    #[serde(default)]
    pub c64_joy_swap: Option<bool>,
    #[serde(default)]
    pub c64_mouse_1351: Option<bool>,
    #[serde(default)]
    pub c64_true_drive_1541: Option<bool>,
    #[serde(default)]
    pub amiga_chip_ram_kb: Option<u16>,
    #[serde(default)]
    pub amiga_slow_ram_kb: Option<u16>,
    #[serde(default)]
    pub amiga_fast_ram_mb: Option<u8>,
    #[serde(default)]
    pub amiga_deinterlace: Option<String>,
    #[serde(default)]
    pub amiga_audio_filter: Option<String>,
    #[serde(default)]
    pub amiga_stereo_sep: Option<u8>,
    #[serde(default)]
    pub amiga_floppy_turbo: Option<bool>,
    #[serde(default)]
    pub amiga_cd32_pad: Option<bool>,
    #[serde(default)]
    pub coleco_sgm: Option<bool>,
    #[serde(default)]
    pub coleco_sprite_limit: Option<bool>,
    #[serde(default)]
    pub coleco_overscan_border: Option<bool>,
    #[serde(default)]
    pub coleco_bios_mode: Option<String>,
    #[serde(default)]
    pub coleco_controller: Option<String>,
    #[serde(default)]
    pub atari_model: Option<String>,
    #[serde(default)]
    pub atari_phosphor_blend: Option<bool>,
    #[serde(default)]
    pub atari_artifact_colors: Option<bool>,
    #[serde(default)]
    pub atari_controller: Option<String>,
    #[serde(default)]
    pub atari_pokey: Option<String>,
    #[serde(default)]
    pub atari_hsc: Option<bool>,
    #[serde(default)]
    pub lynx_model: Option<String>,
    #[serde(default)]
    pub lynx_orientation: Option<String>,
    #[serde(default)]
    pub lynx_auto_rotate_controls: Option<bool>,
    #[serde(default)]
    pub lynx_lcd_color_correction: Option<bool>,
    #[serde(default)]
    pub lynx_lcd_grid: Option<bool>,
    #[serde(default)]
    pub lynx_bios_mode: Option<String>,
    #[serde(default)]
    pub bios: BTreeMap<String, String>,
    #[serde(default)]
    pub firmware: BTreeMap<String, String>,
    #[serde(default)]
    pub save: Option<String>,
    #[serde(default)]
    pub cdrom: Option<String>,
    #[serde(default)]
    pub mc0: Option<String>,
    #[serde(default)]
    pub mc1: Option<String>,
    #[serde(default)]
    pub cart_b: Option<String>,
    #[serde(default, alias = "drive_1")]
    pub floppy_a: Option<String>,
    #[serde(default, alias = "drive_2")]
    pub floppy_b: Option<String>,
    #[serde(default)]
    pub cassette: Option<String>,
    #[serde(default, alias = "hdd0")]
    pub hdd: Option<String>,
    pub frames: u64,
    #[serde(default = "default_true")]
    pub required: bool,
    #[serde(default)]
    pub description: Option<String>,
    pub pass: PassCriteria,
}

fn default_true() -> bool {
    true
}

fn default_verify_cycles() -> bool {
    true
}

fn default_reset_delay() -> u64 {
    6
}

/// Pass criteria union matching `tests/suites/nes.toml`.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PassCriteria {
    NestestLog {
        entry_pc: u32,
        golden_log: String,
        max_instructions: usize,
        #[serde(default)]
        official_only_instructions: Option<usize>,
        #[serde(default = "default_verify_cycles")]
        verify_cycles: bool,
        #[serde(default)]
        result_addrs: Vec<u32>,
        #[serde(default)]
        expected_result_bytes: Vec<u8>,
    },
    #[serde(rename = "blargg_6000")]
    Blargg6000 {
        status_addr: u32,
        signature_addr: u32,
        signature: Vec<u8>,
        running_status: u8,
        reset_request_status: u8,
        #[serde(default = "default_reset_delay")]
        reset_delay_frames: u64,
        expected_status: u8,
        text_addr: u32,
        #[serde(default)]
        expected_text_contains: Option<String>,
    },
    FramebufferHash {
        hash_algo: String,
        #[serde(default)]
        expected_hash: String,
        #[serde(default)]
        nametable_contains: Option<String>,
        #[serde(default)]
        serial_contains: Option<String>,
        #[serde(default)]
        mooneye_fib: bool,
        #[serde(default)]
        reference_png: Option<String>,
    },
}

/// Outcome of a single test case or determinism invariant.
#[derive(Clone, Debug, Serialize)]
pub struct CaseOutcome {
    pub name: String,
    pub required: bool,
    pub passed: bool,
    pub duration_ms: f64,
    pub detail: String,
}

/// Complete report for a `test-suite` invocation.
#[derive(Clone, Debug, Serialize)]
pub struct SuiteReport {
    pub system: String,
    pub manifest: String,
    pub total_cases: usize,
    pub passed_required: usize,
    pub failed_required: usize,
    pub passed_optional: usize,
    pub failed_optional: usize,
    pub outcomes: Vec<CaseOutcome>,
}

impl SuiteReport {
    pub fn all_required_passed(&self) -> bool {
        self.failed_required == 0
    }
}

/// Loads and parses a declarative suite TOML manifest.
pub fn parse_suite_manifest(path: &Path) -> Result<SuiteManifest, CliError> {
    let text = fs::read_to_string(path)?;
    let manifest: SuiteManifest = toml::from_str(&text)?;
    if manifest.schema_version != 1 {
        return Err(CliError::InvalidArgument(format!(
            "unsupported suite manifest schema_version {} (expected 1)",
            manifest.schema_version
        )));
    }
    Ok(manifest)
}

/// Resolves a repository-relative path (such as `asset_root` or `smoke_movie`) by probing the
/// current working directory and walking up parent directories from `manifest_path`.
pub fn resolve_repo_path(manifest_path: &Path, relative: &str) -> PathBuf {
    let p = Path::new(relative);
    if p.is_absolute() || p.exists() {
        return p.to_path_buf();
    }
    if let Ok(abs_manifest) = fs::canonicalize(manifest_path) {
        let mut dir = abs_manifest.parent();
        while let Some(d) = dir {
            let cand = d.join(p);
            if cand.exists() {
                return cand;
            }
            dir = d.parent();
        }
    }
    if let Some(parent) = manifest_path.parent() {
        let mut dir = Some(parent);
        while let Some(d) = dir {
            let cand = d.join(p);
            if cand.exists() {
                return cand;
            }
            dir = d.parent();
        }
    }
    p.to_path_buf()
}

/// Reads bytes from a linear CPU bus address using the best matching region in [`DebugInspector`].
pub fn read_cpu_memory(inspector: &dyn DebugInspector, addr: u32, out: &mut [u8]) -> usize {
    let regions = inspector.memory_regions();

    // 0. Full virtual buses (`PSP_BUS`, `PSX_BUS`, `BUS_V810`) accept full 32-bit addresses directly.
    if let Some(r) = regions.iter().find(|r| {
        r.name.eq_ignore_ascii_case("psp_bus")
            || r.name.eq_ignore_ascii_case("psx_bus")
            || r.name.eq_ignore_ascii_case("bus_v810")
    }) {
        return inspector.read_memory(r.id, addr, out);
    }

    // 0b. N64 VR4300i physical/KSEG0/KSEG1 address routing (avoids physical RDRAM 0x0000_0000
    //     colliding with TMEM region 4 and supports KSEG1 0xA000_0000.. mirrors).
    if let Some(rdram) = regions
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case("rdram") && r.base_addr == 0x8000_0000)
    {
        let phys = addr & 0x1FFF_FFFF;
        if phys < rdram.size {
            return inspector.read_memory(rdram.id, phys, out);
        }
        if (0x0400_0000..0x0400_1000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("sp_dmem"))
            {
                return inspector.read_memory(r.id, phys - 0x0400_0000, out);
            }
        }
        if (0x0400_1000..0x0400_2000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("sp_imem"))
            {
                return inspector.read_memory(r.id, phys - 0x0400_1000, out);
            }
        }
        if (0x1FC0_07C0..0x1FC0_0800).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("pif_ram"))
            {
                return inspector.read_memory(r.id, phys - 0x1FC0_07C0, out);
            }
        }
        if (0x1000_0000..0x1400_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("cart_rom"))
            {
                return inspector.read_memory(r.id, phys - 0x1000_0000, out);
            }
        }
    }

    // 0c. Dreamcast SH-4 P0/P1/P2 address routing (`0x0C/8C/AC` Main RAM, `0x04/84/A4` PVR2 VRAM,
    //     `0x0080/8080/A080` AICA RAM, `0x0020/8020/A020` Flash ROM, `0x0000/8000/A000` BIOS ROM).
    if let Some(dc_ram) = regions
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case("main_ram") && r.base_addr == 0x8C00_0000)
    {
        let phys = addr & 0x1FFF_FFFF;
        if (0x0C00_0000..0x0C00_0000 + dc_ram.size).contains(&phys) {
            return inspector.read_memory(dc_ram.id, phys - 0x0C00_0000, out);
        }
        if (0x0400_0000..0x0480_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("pvr2_vram"))
            {
                return inspector.read_memory(r.id, phys - 0x0400_0000, out);
            }
        }
        if (0x0080_0000..0x00A0_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("aica_ram"))
            {
                return inspector.read_memory(r.id, phys - 0x0080_0000, out);
            }
        }
        if (0x0020_0000..0x0022_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("flash_rom"))
            {
                return inspector.read_memory(r.id, phys - 0x0020_0000, out);
            }
        }
        if phys < 0x0020_0000 {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("bios_rom"))
            {
                return inspector.read_memory(r.id, phys, out);
            }
        }
    }

    // 0d. Sega Saturn SH-2 cached/cache-through (`0x00/0x20`) 29-bit physical address routing
    //     (`WRAM_H`, `WRAM_L`, `VDP1_VRAM`, `VDP2_VRAM`, `VDP2_CRAM`, `SCSP_RAM`, `BIOS_ROM`, `BUP_INT`, `CART_RAM`).
    if let Some(wram_h) = regions
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case("wram_h") && r.base_addr == 0x0600_0000)
    {
        let phys = addr & 0x1FFF_FFFF;
        if (0x0600_0000..0x0610_0000).contains(&phys) {
            return inspector.read_memory(wram_h.id, phys - 0x0600_0000, out);
        }
        if (0x0020_0000..0x0030_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("wram_l"))
            {
                return inspector.read_memory(r.id, phys - 0x0020_0000, out);
            }
        }
        if (0x05C0_0000..0x05C8_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("vdp1_vram"))
            {
                return inspector.read_memory(r.id, phys - 0x05C0_0000, out);
            }
        }
        if (0x05E0_0000..0x05E8_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("vdp2_vram"))
            {
                return inspector.read_memory(r.id, phys - 0x05E0_0000, out);
            }
        }
        if (0x05F0_0000..0x05F0_1000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("vdp2_cram"))
            {
                return inspector.read_memory(r.id, phys - 0x05F0_0000, out);
            }
        }
        if (0x05A0_0000..0x05A8_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("scsp_ram"))
            {
                return inspector.read_memory(r.id, phys - 0x05A0_0000, out);
            }
        }
        if phys < 0x0008_0000 {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("bios_rom"))
            {
                return inspector.read_memory(r.id, phys, out);
            }
        }
        if (0x0018_0000..0x0018_8000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("bup_int"))
            {
                return inspector.read_memory(r.id, phys - 0x0018_0000, out);
            }
        }
        if (0x0240_0000..0x0280_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("cart_ram"))
            {
                return inspector.read_memory(r.id, phys - 0x0240_0000, out);
            }
        }
    }

    // 1. Prefer an explicit full CPU bus region covering `addr`.
    if let Some(r) = regions.iter().find(|r| {
        let n = r.name.to_ascii_lowercase();
        (n == "cpu"
            || n == "cpu_bus"
            || n == "bus"
            || n == "bus24"
            || n == "bus_24bit"
            || n == "bus_main"
            || n == "bus_68k"
            || n == "phys_bus"
            || n == "arm9_bus"
            || n == "system"
            || n == "slots")
            && addr >= r.base_addr
            && addr < r.base_addr.saturating_add(r.size)
    }) {
        return inspector.read_memory(r.id, addr - r.base_addr, out);
    }

    // 2. Fall back to any non-video region containing `addr` (e.g. WRAM $0000, SRAM $6000).
    if let Some(r) = regions.iter().find(|r| {
        let n = r.name.to_ascii_lowercase();
        let is_video = n.contains("vram")
            || n.contains("ppu")
            || n.contains("chr")
            || n.contains("oam")
            || n.contains("nametable")
            || n.contains("palette");
        !is_video && addr >= r.base_addr && addr < r.base_addr.saturating_add(r.size)
    }) {
        return inspector.read_memory(r.id, addr - r.base_addr, out);
    }

    // 3. Final fallback: first region whose range covers `addr`.
    if let Some(r) = regions
        .iter()
        .find(|r| addr >= r.base_addr && addr < r.base_addr.saturating_add(r.size))
    {
        return inspector.read_memory(r.id, addr - r.base_addr, out);
    }

    0
}

/// Reads a null-terminated ASCII string from CPU memory starting at `addr`.
pub fn read_cpu_cstr(inspector: &dyn DebugInspector, addr: u32, max_len: usize) -> String {
    let mut buf = vec![0u8; max_len];
    let n = read_cpu_memory(inspector, addr, &mut buf);
    let end = buf[..n].iter().position(|&b| b == 0).unwrap_or(n);
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Extracts printable ASCII text from nametable/TVRAM/VRAM memory regions for screen-rendered ROMs.
pub fn extract_nametable_ascii(inspector: &dyn DebugInspector) -> String {
    let regions = inspector.memory_regions();
    let target = regions
        .iter()
        .find(|r| {
            let n = r.name.to_ascii_lowercase();
            n.contains("nametable") || n.contains("tvram") || n.contains("ciram")
        })
        .or_else(|| {
            regions
                .iter()
                .find(|r| r.name.to_ascii_lowercase().contains("vram"))
        })
        .or_else(|| {
            regions
                .iter()
                .find(|r| r.name.to_ascii_lowercase().contains("ppu"))
        });

    let Some(region) = target else {
        return String::new();
    };
    // On GB/GBC, VRAM starts at $8000 (tile data $8000..$97FF, tilemaps $9800..$9FFF).
    // Read the $9800..$9FFF tilemap window directly so Blargg VRAM console text isn't
    // preceded by raw font tile bitplanes.
    let (offset, len) = if region.name.eq_ignore_ascii_case("vram") && region.base_addr == 0x8000 {
        (0x1800u32, 0x0800usize)
    } else {
        (0u32, (region.size as usize).min(8192))
    };
    let mut raw = vec![0u8; len];
    let read = inspector.read_memory(region.id, offset, &mut raw);
    // PC-98 TVRAM ($A0000) stores 16-bit LE character cells (lo=ASCII, hi=0x00 for ANK).
    if region.name.eq_ignore_ascii_case("tvram") && region.base_addr == 0x000A_0000 {
        let mut text = String::with_capacity(read / 2);
        for cell in raw[..read].chunks_exact(2) {
            if cell[1] == 0 && (0x20..=0x7E).contains(&cell[0]) {
                text.push(cell[0] as char);
            } else {
                text.push(' ');
            }
        }
        return text;
    }
    let mut text = String::with_capacity(read);
    for &b in &raw[..read] {
        if (0x20..=0x7E).contains(&b) {
            text.push(b as char);
        } else {
            text.push(' ');
        }
    }
    text
}

struct CaptureSingleProbe {
    last: Option<CpuTraceRecord>,
}

impl DebugProbe for CaptureSingleProbe {
    fn on_cpu_trace(&mut self, record: &CpuTraceRecord) {
        self.last = Some(*record);
    }
}

/// Runs a `nestest_log` golden CPU trace verification case against `machine`.
pub fn run_nestest_case(
    machine: &mut dyn Machine,
    golden_log_path: &Path,
    entry_pc: u32,
    max_instructions: usize,
    verify_cycles: bool,
    result_addrs: &[u32],
    expected_result_bytes: &[u8],
) -> Result<(bool, String), CliError> {
    let log_text = fs::read_to_string(golden_log_path)?;
    let mut golden = Vec::with_capacity(max_instructions);
    for (idx, line) in log_text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        golden.push(parse_nestest_trace_line(trimmed, idx + 1)?);
        if golden.len() >= max_instructions {
            break;
        }
    }
    if golden.is_empty() {
        return Err(CliError::InvalidArgument(String::from(
            "golden nestest.log is empty",
        )));
    }

    machine.reset(ResetKind::Hard);
    {
        let insp = machine.inspector().ok_or_else(|| {
            CliError::TestSuiteFailed(String::from(
                "nestest_log requires DebugInspector support on target machine",
            ))
        })?;
        if !insp.write_register(0, "PC", entry_pc) {
            return Err(CliError::TestSuiteFailed(format!(
                "failed to set entry PC=0x{entry_pc:04X} via DebugInspector::write_register"
            )));
        }
    }

    let mut fb = allocate_framebuffer(machine.descriptor());
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    let mut cycle_offset: Option<i64> = None;

    for (idx, expected) in golden.iter().enumerate() {
        let mut probe = CaptureSingleProbe { last: None };
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        machine.step_instruction(&mut ctx, Some(&mut probe))?;
        let Some(actual) = probe.last else {
            return Ok((
                false,
                format!("line {}: machine did not emit CpuTraceRecord", idx + 1),
            ));
        };

        let exp_a = expected.regs.get("a").copied().unwrap_or(0) & 0xFF;
        let exp_x = expected.regs.get("x").copied().unwrap_or(0) & 0xFF;
        let exp_y = expected.regs.get("y").copied().unwrap_or(0) & 0xFF;
        let exp_sp = expected.regs.get("sp").copied().unwrap_or(0) & 0xFF;

        let act_pc = actual.pc & 0xFFFF;
        let act_op = actual.opcode & 0xFF;
        let act_a = actual.regs[0] & 0xFF;
        let act_x = actual.regs[1] & 0xFF;
        let act_y = actual.regs[2] & 0xFF;
        let act_sp = actual.regs[3] & 0xFF;
        let act_p = actual.flags & 0xFF;

        let cyc_ok = if verify_cycles {
            // Allow an initial reset cycle offset only on line 0 if the core starts at 0 instead
            // of 7, then enforce strict 100% cycle-delta equality on every subsequent instruction!
            let off = *cycle_offset.get_or_insert(if actual.cycle == 0 && expected.cycle == 7 {
                7
            } else {
                0
            });
            (actual.cycle as i64 + off) == expected.cycle as i64
        } else {
            true
        };

        if act_pc != (expected.pc & 0xFFFF)
            || act_op != (expected.op & 0xFF)
            || act_a != exp_a
            || act_x != exp_x
            || act_y != exp_y
            || act_p != (expected.flags & 0xFF)
            || act_sp != exp_sp
            || !cyc_ok
        {
            return Ok((
                false,
                format!(
                    "divergence at line {}: actual(PC={:04X} OP={:02X} A={:02X} X={:02X} Y={:02X} P={:02X} SP={:02X} CYC={}) != expected(PC={:04X} OP={:02X} A={:02X} X={:02X} Y={:02X} P={:02X} SP={:02X} CYC={})",
                    idx + 1,
                    act_pc,
                    act_op,
                    act_a,
                    act_x,
                    act_y,
                    act_p,
                    act_sp,
                    actual.cycle,
                    expected.pc & 0xFFFF,
                    expected.op & 0xFF,
                    exp_a,
                    exp_x,
                    exp_y,
                    expected.flags & 0xFF,
                    exp_sp,
                    expected.cycle
                ),
            ));
        }
    }

    // Verify result RAM bytes (e.g. $0002 = 0x00, $0003 = 0x00).
    if !result_addrs.is_empty() && result_addrs.len() == expected_result_bytes.len() {
        let insp = machine.inspector().ok_or_else(|| {
            CliError::TestSuiteFailed(String::from("missing DebugInspector for result check"))
        })?;
        for (&addr, &exp_byte) in result_addrs.iter().zip(expected_result_bytes.iter()) {
            let mut b = [0u8; 1];
            if read_cpu_memory(insp, addr, &mut b) != 1 || b[0] != exp_byte {
                return Ok((
                    false,
                    format!(
                        "result byte mismatch at ${addr:04X}: got 0x{:02X}, expected 0x{exp_byte:02X}",
                        b[0]
                    ),
                ));
            }
        }
    }

    Ok((
        true,
        format!("matched all {} golden instructions", golden.len()),
    ))
}

/// Runs a Blargg `$6000` status-protocol ROM case against `machine`.
#[allow(clippy::too_many_arguments)]
pub fn run_blargg_6000_case(
    machine: &mut dyn Machine,
    max_frames: u64,
    status_addr: u32,
    signature_addr: u32,
    signature: &[u8],
    running_status: u8,
    reset_request_status: u8,
    reset_delay_frames: u64,
    expected_status: u8,
    text_addr: u32,
    expected_text_contains: Option<&str>,
) -> Result<(bool, String), CliError> {
    let mut fb = allocate_framebuffer(machine.descriptor());
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    let mut signature_seen = false;
    let mut pending_reset_countdown: Option<u64> = None;
    let mut awaiting_post_reset_clear = false;
    let mut last_status: Option<u8> = None;

    for frame in 1..=max_frames {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        machine.run_frame(&mut ctx)?;

        if let Some(rem) = pending_reset_countdown.as_mut() {
            if *rem <= 1 {
                pending_reset_countdown = None;
                awaiting_post_reset_clear = true;
                machine.reset(ResetKind::Soft);
            } else {
                *rem -= 1;
            }
            continue;
        }

        let Some(insp) = machine.inspector() else {
            return Ok((
                false,
                String::from("machine does not implement DebugInspector for blargg_6000"),
            ));
        };

        let mut sig_buf = vec![0u8; signature.len()];
        let sig_read = read_cpu_memory(insp, signature_addr, &mut sig_buf);
        if sig_read == signature.len() && sig_buf.as_slice() == signature {
            signature_seen = true;
        }

        if !signature_seen {
            continue;
        }

        let mut status_buf = [0u8; 1];
        if read_cpu_memory(insp, status_addr, &mut status_buf) != 1 {
            continue;
        }
        let status = status_buf[0];
        last_status = Some(status);

        if awaiting_post_reset_clear {
            if status == reset_request_status {
                // Ignore stale 0x81 still sitting in PRG-RAM while ROM reboot initializes.
                continue;
            }
            awaiting_post_reset_clear = false;
        }

        if status == running_status {
            continue;
        }
        if status == reset_request_status {
            if reset_delay_frames == 0 {
                awaiting_post_reset_clear = true;
                machine.reset(ResetKind::Soft);
            } else {
                pending_reset_countdown = Some(reset_delay_frames);
            }
            continue;
        }

        // Terminal status reached (< 0x80 or other non-running code).
        let text = read_cpu_cstr(insp, text_addr, 8192).trim().to_string();
        let text_lc = text.to_ascii_lowercase();
        let text_ok = expected_text_contains
            .map(|needle| text_lc.contains(&needle.to_ascii_lowercase()))
            .unwrap_or(true);
        let passed = status == expected_status && text_ok;
        let sanitized = text.replace('\n', " | ");
        let char_count = sanitized.chars().count();
        let display_text: String = if char_count > 160 {
            let tail: String = sanitized.chars().skip(char_count - 140).collect();
            format!("...{tail}")
        } else {
            sanitized
        };
        return Ok((
            passed,
            format!("frame {frame}: status=0x{status:02X} text=\"{display_text}\""),
        ));
    }

    let final_text = machine
        .inspector()
        .map(|insp| {
            read_cpu_cstr(insp, text_addr, 256)
                .trim()
                .replace('\n', " | ")
        })
        .unwrap_or_default();
    Ok((
        false,
        format!(
            "timed out after {max_frames} frames (signature_seen={signature_seen}, last_status={last_status:?}, text=\"{final_text}\")"
        ),
    ))
}

/// Runs a `framebuffer_hash` (with optional `nametable_contains` fallback) case against `machine`.
pub fn run_framebuffer_hash_case(
    machine: &mut dyn Machine,
    frames: u64,
    expected_hash: &str,
    nametable_contains: Option<&str>,
) -> Result<(bool, String), CliError> {
    let desc = machine.descriptor();
    let mut fb = allocate_framebuffer(desc);
    let mut gpu_cmds = allocate_gpu_command_buffer(desc);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    for f in 0..frames {
        fb.begin_frame();
        if let Some(gpu) = gpu_cmds.as_mut() {
            gpu.clear();
        }
        let present = f + 1 == frames;
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(present);
        if let Some(gpu) = gpu_cmds.as_mut() {
            ctx = ctx.with_gpu_commands(gpu);
        }
        machine.run_frame(&mut ctx)?;
    }

    let Some(fb_hash) = hash_framebuffer(&fb) else {
        return Ok((
            false,
            String::from("no framebuffer presented on final frame"),
        ));
    };
    let actual_hash = format!("{fb_hash:016x}");
    let gpu_suffix = gpu_cmds
        .as_ref()
        .map(|g| {
            format!(
                " gpu_xxhash64={:016x} ({} cmds, {} B)",
                xxhash64(g.as_bytes(), 0),
                g.command_count(),
                g.len()
            )
        })
        .unwrap_or_default();

    if !expected_hash.trim().is_empty() {
        let matched = actual_hash.eq_ignore_ascii_case(expected_hash.trim());
        return Ok((
            matched,
            format!(
                "xxhash64={actual_hash} (expected {}){gpu_suffix}",
                expected_hash.trim()
            ),
        ));
    }

    if let Some(needle) = nametable_contains {
        let text = machine
            .inspector()
            .map(|insp| extract_nametable_ascii(insp))
            .unwrap_or_default();
        let matched = text
            .to_ascii_lowercase()
            .contains(&needle.to_ascii_lowercase());
        let snippet: String = text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(120)
            .collect();
        return Ok((
            matched,
            format!(
                "xxhash64={actual_hash}, nametable {} \"{needle}\" (text=\"{snippet}\"){gpu_suffix}",
                if matched { "contains" } else { "missing" }
            ),
        ));
    }

    Ok((
        true,
        format!("xxhash64={actual_hash} (smoke rendered){gpu_suffix}"),
    ))
}

/// Extended `framebuffer_hash` runner supporting GB/GBC Mooneye/SameSuite Fibonacci breakpoints
/// (`mooneye_fib`), pixel-exact `reference_png` verification (`dmg-acid2`/`cgb-acid2`),
/// serial-port output checks (`serial_contains`), and combined `expected_hash` + `nametable_contains`.
#[allow(clippy::too_many_arguments)]
pub fn run_framebuffer_hash_case_ext(
    machine: &mut dyn CliMachine,
    frames: u64,
    expected_hash: &str,
    nametable_contains: Option<&str>,
    serial_contains: Option<&str>,
    mooneye_fib: bool,
    reference_png: Option<&Path>,
) -> Result<(bool, String), CliError> {
    if !mooneye_fib
        && serial_contains.is_none()
        && reference_png.is_none()
        && (expected_hash.trim().is_empty() || nametable_contains.is_none())
    {
        return run_framebuffer_hash_case(machine, frames, expected_hash, nametable_contains);
    }

    let desc = machine.descriptor();
    let mut fb = allocate_framebuffer(desc);
    let mut gpu_cmds = allocate_gpu_command_buffer(desc);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    if mooneye_fib {
        #[cfg(feature = "sys-gb")]
        {
            let Some(gb) = machine.as_any_mut().downcast_mut::<GbMachine>() else {
                return Ok((
                    false,
                    String::from("mooneye_fib is only supported on SystemId::Gb"),
                ));
            };
            for frame in 1..=frames {
                gb.bus_mut().saw_ld_b_b = false;
                fb.begin_frame();
                let mut ctx =
                    FrameContext::new(&input, &mut fb, &mut audio).with_present_video(true);
                gb.run_frame(&mut ctx)?;
                if gb.bus().saw_ld_b_b {
                    let c = gb.cpu();
                    let fib_ok =
                        c.b == 3 && c.c == 5 && c.d == 8 && c.e == 13 && c.h == 21 && c.l == 34;
                    let ser_ok = gb.serial_output().ends_with(&[3, 5, 8, 13, 21, 34]);
                    let mooneye_ok = fib_ok || ser_ok;
                    let actual_hash = hash_framebuffer(&fb)
                        .map(|h| format!("{h:016x}"))
                        .unwrap_or_default();
                    let hash_ok = expected_hash.trim().is_empty()
                        || actual_hash.eq_ignore_ascii_case(expected_hash.trim());
                    let detail = format!(
                        "frame {frame}: mooneye_fib={} regs=[{},{},{},{},{},{}] xxhash64={actual_hash}{}",
                        if mooneye_ok { "PASS" } else { "FAIL" },
                        c.b,
                        c.c,
                        c.d,
                        c.e,
                        c.h,
                        c.l,
                        if expected_hash.trim().is_empty() {
                            String::new()
                        } else {
                            format!(" (expected {})", expected_hash.trim())
                        }
                    );
                    return Ok((mooneye_ok && hash_ok, detail));
                }
            }
            let c = gb.cpu();
            return Ok((
                false,
                format!(
                    "timed out after {frames} frames waiting for LD B,B (PC=${:04X}, regs=[{},{},{},{},{},{}])",
                    c.pc, c.b, c.c, c.d, c.e, c.h, c.l
                ),
            ));
        }
        #[cfg(not(feature = "sys-gb"))]
        {
            return Ok((
                false,
                String::from("mooneye_fib requires CLI built with `--features sys-gb`"),
            ));
        }
    }

    for f in 0..frames {
        fb.begin_frame();
        if let Some(gpu) = gpu_cmds.as_mut() {
            gpu.clear();
        }
        let present = f + 1 == frames;
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(present);
        if let Some(gpu) = gpu_cmds.as_mut() {
            ctx = ctx.with_gpu_commands(gpu);
        }
        machine.run_frame(&mut ctx)?;
    }

    let Some(fb_hash) = hash_framebuffer(&fb) else {
        return Ok((
            false,
            String::from("no framebuffer presented on final frame"),
        ));
    };
    let actual_hash = format!("{fb_hash:016x}");
    let mut all_ok = true;
    let mut notes = vec![format!("xxhash64={actual_hash}")];

    if !expected_hash.trim().is_empty() {
        let hash_ok = actual_hash.eq_ignore_ascii_case(expected_hash.trim());
        all_ok &= hash_ok;
        notes.push(format!("expected={}", expected_hash.trim()));
    }

    if let Some(png_path) = reference_png {
        if !png_path.is_file() {
            return Ok((
                false,
                format!(
                    "missing reference PNG '{}' (run fetch-suites.py)",
                    png_path.display()
                ),
            ));
        }
        let ref_img = read_rgba_png(png_path)?;
        let Some(act_img) = framebuffer_to_rgba(&fb, false)? else {
            return Ok((false, String::from("no RGBA framebuffer available")));
        };
        if (act_img.width, act_img.height) != (ref_img.width, ref_img.height) {
            all_ok = false;
            notes.push(format!(
                "ref_png dims mismatch ({}x{} vs {}x{})",
                act_img.width, act_img.height, ref_img.width, ref_img.height
            ));
        } else {
            let mut mismatches = 0usize;
            let mut first = None;
            let total_px = (act_img.width * act_img.height) as usize;
            for px in 0..total_px {
                let a = &act_img.pixels[px * 4..px * 4 + 4];
                let b = &ref_img.pixels[px * 4..px * 4 + 4];
                if a != b {
                    mismatches += 1;
                    if first.is_none() {
                        first = Some((px % act_img.width as usize, px / act_img.width as usize));
                    }
                }
            }
            if mismatches == 0 {
                notes.push(String::from("ref_png=EXACT(0 diff)"));
            } else {
                all_ok = false;
                notes.push(format!(
                    "ref_png=MISMATCH({mismatches} px, first={first:?})"
                ));
            }
        }
    }

    if let Some(needle) = nametable_contains {
        let text = machine
            .inspector()
            .map(|insp| extract_nametable_ascii(insp))
            .unwrap_or_default();
        let matched = text
            .to_ascii_lowercase()
            .contains(&needle.to_ascii_lowercase());
        all_ok &= matched;
        let snippet: String = text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(100)
            .collect();
        notes.push(format!(
            "nametable {} \"{needle}\" (\"{snippet}\")",
            if matched { "contains" } else { "missing" }
        ));
    }

    if let Some(needle) = serial_contains {
        #[cfg(feature = "sys-gb")]
        let ser_text = machine
            .as_any()
            .downcast_ref::<GbMachine>()
            .map(|gb| String::from_utf8_lossy(gb.serial_output()).into_owned())
            .unwrap_or_default();
        #[cfg(not(feature = "sys-gb"))]
        let ser_text = String::new();
        let matched = ser_text
            .to_ascii_lowercase()
            .contains(&needle.to_ascii_lowercase());
        all_ok &= matched;
        let snippet = ser_text.trim().replace('\n', " | ");
        notes.push(format!(
            "serial {} \"{needle}\" (\"{snippet}\")",
            if matched { "contains" } else { "missing" }
        ));
    }

    Ok((all_ok, notes.join(", ")))
}

/// Verifies BOTH automated determinism invariants from `docs/architecture/04-verification-and-oracle.md`:
/// 1. SaveState split-run determinism: `hash(run(N)) == hash(load(save(N/2)) + run(N/2))`
/// 2. Rewind round-trip determinism: `run(N)` == `run(N) -> rewind(K) -> replay(K)`
///
/// For dual-screen and 3D-capable systems (e.g. NDS), hashes BOTH Display 0 and Display 1 plus
/// every post-split / post-rewind `GpuCommandBuffer` (`WGP1`) stream alongside audio & SaveState.
pub fn run_determinism_checks(
    factory: &dyn MachineFactory,
    launch: &MachineLaunchConfig,
    movie_inputs: &[InputFrame],
    total_frames: u64,
    split_frame: u64,
    rewind_frames: u64,
) -> Result<Vec<CaseOutcome>, CliError> {
    let mut outcomes = Vec::new();
    let frame_input = |idx: u64| -> InputFrame {
        movie_inputs
            .get(idx as usize)
            .copied()
            .unwrap_or_else(InputFrame::neutral)
    };

    // --- 1. SaveState Split-Run Determinism ---
    let t0 = Instant::now();
    let mut m_full = factory.create(launch)?;
    mount_launch_assets(&mut *m_full, launch)?;
    let desc = m_full.descriptor();
    let supports_gpu_3d = desc.supports_gpu_3d;
    let mut fb_full = allocate_framebuffer(desc);
    let mut gpu_full = allocate_gpu_command_buffer(desc);
    let mut gpu_full_hashes = Vec::new();
    let mut audio_full_post = VecAudioSink::with_capacity_frames(65_536);
    let mut null_audio = NullAudioSink::new();

    for f in 0..total_frames {
        let inp = frame_input(f);
        fb_full.begin_frame();
        if f >= split_frame {
            if let Some(g) = gpu_full.as_mut() {
                g.clear();
            }
            let mut ctx = FrameContext::new(&inp, &mut fb_full, &mut audio_full_post);
            if let Some(g) = gpu_full.as_mut() {
                ctx = ctx.with_gpu_commands(g);
            }
            m_full.run_frame(&mut ctx)?;
            if let Some(g) = gpu_full.as_ref() {
                gpu_full_hashes.push(hash_gpu_frame_for_determinism(
                    g.as_bytes(),
                    launch.system,
                    f == split_frame,
                ));
            }
        } else {
            let mut ctx =
                FrameContext::new(&inp, &mut fb_full, &mut null_audio).with_present_video(false);
            m_full.run_frame(&mut ctx)?;
        }
    }
    let full_video_hash = hash_framebuffer(&fb_full).unwrap_or(0);
    let full_gpu_hash = hash_u64_slice(&gpu_full_hashes);
    let full_audio_hash = hash_f32_slice(audio_full_post.samples());
    let full_state = save_machine_state(&*m_full, 1, false)?;
    let full_state_hash = xxhash64(&full_state, 0);

    // Run split half 1 -> SaveState -> fresh Machine -> LoadState -> half 2
    let mut m_split = factory.create(launch)?;
    mount_launch_assets(&mut *m_split, launch)?;
    let mut fb_split = allocate_framebuffer(m_split.descriptor());
    for f in 0..split_frame {
        let inp = frame_input(f);
        fb_split.begin_frame();
        let mut ctx =
            FrameContext::new(&inp, &mut fb_split, &mut null_audio).with_present_video(false);
        m_split.run_frame(&mut ctx)?;
    }
    let split_wmlt = save_machine_state(&*m_split, 1, true)?;

    let mut m_resumed = factory.create(launch)?;
    mount_launch_assets(&mut *m_resumed, launch)?;
    load_machine_state(
        &mut *m_resumed,
        &split_wmlt,
        1,
        SchemaPolicy::StrictExact,
        true,
    )?;

    let mut gpu_split = allocate_gpu_command_buffer(m_resumed.descriptor());
    let mut gpu_split_hashes = Vec::new();
    let mut audio_split_post = VecAudioSink::with_capacity_frames(65_536);
    for f in split_frame..total_frames {
        let inp = frame_input(f);
        fb_split.begin_frame();
        if let Some(g) = gpu_split.as_mut() {
            g.clear();
        }
        let mut ctx = FrameContext::new(&inp, &mut fb_split, &mut audio_split_post);
        if let Some(g) = gpu_split.as_mut() {
            ctx = ctx.with_gpu_commands(g);
        }
        m_resumed.run_frame(&mut ctx)?;
        if let Some(g) = gpu_split.as_ref() {
            gpu_split_hashes.push(hash_gpu_frame_for_determinism(
                g.as_bytes(),
                launch.system,
                f == split_frame,
            ));
        }
    }
    let split_video_hash = hash_framebuffer(&fb_split).unwrap_or(0);
    let split_gpu_hash = hash_u64_slice(&gpu_split_hashes);
    let split_audio_hash = hash_f32_slice(audio_split_post.samples());
    let split_final_state = save_machine_state(&*m_resumed, 1, false)?;
    let split_state_hash = xxhash64(&split_final_state, 0);

    let ss_pass = full_video_hash == split_video_hash
        && full_gpu_hash == split_gpu_hash
        && full_audio_hash == split_audio_hash
        && full_state_hash == split_state_hash;
    let ss_gpu_detail = if supports_gpu_3d {
        format!(" gpu={full_gpu_hash:016x}/{split_gpu_hash:016x}")
    } else {
        String::new()
    };
    outcomes.push(CaseOutcome {
        name: String::from("determinism-savestate-split-run"),
        required: true,
        passed: ss_pass,
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        detail: format!(
            "split={split_frame}/{total_frames}: video={full_video_hash:016x}/{split_video_hash:016x}{ss_gpu_detail} audio={full_audio_hash:016x}/{split_audio_hash:016x} state={full_state_hash:016x}/{split_state_hash:016x}"
        ),
    });

    // --- 2. Rewind Round-Trip Determinism ---
    let t1 = Instant::now();
    let mut m_rw = factory.create(launch)?;
    mount_launch_assets(&mut *m_rw, launch)?;
    #[cfg(feature = "sys-pce")]
    let pce_stride = m_rw
        .as_any()
        .downcast_ref::<PceMachine>()
        .map(|pce| pce.effective_mode().recommended_rewind_stride());
    #[cfg(not(feature = "sys-pce"))]
    let pce_stride: Option<u8> = None;
    #[cfg(feature = "sys-x68k")]
    let x68k_stride = m_rw
        .as_any()
        .downcast_ref::<X68kMachine>()
        .map(|x| x.profile().recommended_rewind_stride(x.ram_mb()));
    #[cfg(not(feature = "sys-x68k"))]
    let x68k_stride: Option<u8> = None;
    #[cfg(feature = "sys-saturn")]
    let saturn_stride = m_rw
        .as_any()
        .downcast_ref::<SaturnMachine>()
        .map(|s| s.bus().backup_cart.active_cart.recommended_rewind_stride());
    #[cfg(not(feature = "sys-saturn"))]
    let saturn_stride: Option<u8> = None;
    let stride = pce_stride
        .or(x68k_stride)
        .or(saturn_stride)
        .unwrap_or_else(|| m_rw.descriptor().default_rewind_stride)
        .max(1);
    let mut fb_rw = allocate_framebuffer(m_rw.descriptor());
    let mut gpu_rw = allocate_gpu_command_buffer(m_rw.descriptor());
    let mut gpu_ref_hashes = Vec::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride,
        schema_version: 1,
        ..RewindConfig::default()
    });

    // Record initial frame 0 state before stepping 1..=total_frames.
    rewind.record_machine_frame(&mut *m_rw, 0, InputFrame::neutral())?;
    let mut audio_ref_tail = VecAudioSink::with_capacity_frames(32_768);
    let tail_start = total_frames.saturating_sub(rewind_frames);

    for f in 0..total_frames {
        let inp = frame_input(f);
        fb_rw.begin_frame();
        if f >= tail_start {
            if let Some(g) = gpu_rw.as_mut() {
                g.clear();
            }
            let mut ctx = FrameContext::new(&inp, &mut fb_rw, &mut audio_ref_tail);
            if let Some(g) = gpu_rw.as_mut() {
                ctx = ctx.with_gpu_commands(g);
            }
            m_rw.run_frame(&mut ctx)?;
            if let Some(g) = gpu_rw.as_ref() {
                gpu_ref_hashes.push(hash_gpu_frame_for_determinism(
                    g.as_bytes(),
                    launch.system,
                    f == tail_start,
                ));
            }
        } else {
            let mut ctx =
                FrameContext::new(&inp, &mut fb_rw, &mut null_audio).with_present_video(false);
            m_rw.run_frame(&mut ctx)?;
        }
        rewind.record_machine_frame(&mut *m_rw, f + 1, inp)?;
    }
    let ref_rw_video = hash_framebuffer(&fb_rw).unwrap_or(0);
    let ref_rw_gpu = hash_u64_slice(&gpu_ref_hashes);
    let ref_rw_audio = hash_f32_slice(audio_ref_tail.samples());
    let ref_rw_state = xxhash64(&save_machine_state(&*m_rw, 1, false)?, 0);

    // Rewind `rewind_frames` frames and replay identically.
    let landed = rewind.rewind_frames(rewind_frames as usize, &mut *m_rw, &mut fb_rw)?;
    let mut audio_replay_tail = VecAudioSink::with_capacity_frames(32_768);
    let mut gpu_rep_hashes = Vec::new();
    for f in tail_start..total_frames {
        let inp = frame_input(f);
        fb_rw.begin_frame();
        if let Some(g) = gpu_rw.as_mut() {
            g.clear();
        }
        let mut ctx = FrameContext::new(&inp, &mut fb_rw, &mut audio_replay_tail);
        if let Some(g) = gpu_rw.as_mut() {
            ctx = ctx.with_gpu_commands(g);
        }
        m_rw.run_frame(&mut ctx)?;
        if let Some(g) = gpu_rw.as_ref() {
            gpu_rep_hashes.push(hash_gpu_frame_for_determinism(
                g.as_bytes(),
                launch.system,
                f == tail_start,
            ));
        }
    }
    let rep_rw_video = hash_framebuffer(&fb_rw).unwrap_or(0);
    let rep_rw_gpu = hash_u64_slice(&gpu_rep_hashes);
    let rep_rw_audio = hash_f32_slice(audio_replay_tail.samples());
    let rep_rw_state = xxhash64(&save_machine_state(&*m_rw, 1, false)?, 0);

    let rw_pass = landed == tail_start
        && ref_rw_video == rep_rw_video
        && ref_rw_gpu == rep_rw_gpu
        && ref_rw_audio == rep_rw_audio
        && ref_rw_state == rep_rw_state;
    let rw_gpu_detail = if supports_gpu_3d {
        format!(" gpu={ref_rw_gpu:016x}/{rep_rw_gpu:016x}")
    } else {
        String::new()
    };
    outcomes.push(CaseOutcome {
        name: String::from("determinism-rewind-round-trip"),
        required: true,
        passed: rw_pass,
        duration_ms: t1.elapsed().as_secs_f64() * 1000.0,
        detail: format!(
            "rewind={rewind_frames} (landed={landed}, stride={stride}): video={ref_rw_video:016x}/{rep_rw_video:016x}{rw_gpu_detail} audio={ref_rw_audio:016x}/{rep_rw_audio:016x} state={ref_rw_state:016x}/{rep_rw_state:016x}"
        ),
    });

    Ok(outcomes)
}

/// Hashes a single frame's `WGP1` GPU command stream for SaveState/Rewind determinism checks.
///
/// For all systems and all post-resync frames, hashes the raw `WGP1` byte stream untouched.
/// On the single frame immediately following `load_state` (`is_first_post_load_frame == true`)
/// for `SystemId::N64`, guest-only SaveStates intentionally clear host GPU residency caches
/// (`post_load_restore` sets `rdp.tmem_dirty = true` and empties `TextureCache`), causing one-time
/// `UploadTexture` / `SetUniforms(slot=5)` TMEM re-uploads + the `TMEM_DIRTY` flag bit (`1 << 4`)
/// in `SetUniforms(slot=4)`'s header. Normalizing only those host cache-resync markers still
/// verifies 100% of every RDP command word, vertex/index buffer, viewport, scissor, pipeline, and
/// slot-0 uniform on that frame, while all subsequent frames verify raw byte-for-byte `WGP1`.
fn hash_gpu_frame_for_determinism(
    bytes: &[u8],
    system: SystemId,
    is_first_post_load_frame: bool,
) -> u64 {
    if !is_first_post_load_frame || bytes.is_empty() {
        return xxhash64(bytes, 0);
    }
    if matches!(system, SystemId::Dc | SystemId::Saturn) {
        // Guest-only Dreamcast & Sega Saturn SaveStates clear host texture upload caches
        // (`Pvr2::post_load_restore` / `SaturnVdp::post_load_restore`), causing one-time
        // `UploadTexture` re-uploads on the first post-load frame. Strip only `UploadTexture`
        // on that frame while hashing every pass, vertex/index buffer, pipeline, scissor,
        // uniform, and `BindTexture` (including its content hash) byte-for-byte.
        let mut canonical = Vec::with_capacity(bytes.len());
        for cmd in GpuCommandIter::new(bytes) {
            if cmd.opcode == GpuCommandOpcode::UploadTexture {
                continue;
            }
            canonical.extend_from_slice(&(cmd.opcode as u16).to_le_bytes());
            canonical.extend_from_slice(&cmd.flags.to_le_bytes());
            canonical.extend_from_slice(&(cmd.payload.len() as u32).to_le_bytes());
            canonical.extend_from_slice(cmd.payload);
        }
        return xxhash64(&canonical, 0);
    }
    if system != SystemId::N64 {
        return xxhash64(bytes, 0);
    }
    const N64_COMPUTE_LLE_SLOT: u32 = 4;
    const N64_COMPUTE_TMEM_SLOT: u32 = 5;
    const TMEM_DIRTY_BIT: u32 = 1 << 4;

    let mut canonical = Vec::with_capacity(bytes.len());
    for cmd in GpuCommandIter::new(bytes) {
        if cmd.opcode == GpuCommandOpcode::UploadTexture {
            continue;
        }
        if cmd.opcode == GpuCommandOpcode::SetUniforms && cmd.payload.len() >= 8 {
            let slot = u32::from_le_bytes([
                cmd.payload[0],
                cmd.payload[1],
                cmd.payload[2],
                cmd.payload[3],
            ]);
            if slot == N64_COMPUTE_TMEM_SLOT {
                continue;
            }
            if slot == N64_COMPUTE_LLE_SLOT && cmd.payload.len() >= 8 + 32 {
                canonical.extend_from_slice(&(cmd.opcode as u16).to_le_bytes());
                canonical.extend_from_slice(&cmd.flags.to_le_bytes());
                let mut payload = cmd.payload.to_vec();
                let mut flags = u32::from_le_bytes([
                    payload[8 + 28],
                    payload[8 + 29],
                    payload[8 + 30],
                    payload[8 + 31],
                ]);
                flags &= !TMEM_DIRTY_BIT;
                payload[8 + 28..8 + 32].copy_from_slice(&flags.to_le_bytes());
                canonical.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                canonical.extend_from_slice(&payload);
                continue;
            }
        }
        canonical.extend_from_slice(&(cmd.opcode as u16).to_le_bytes());
        canonical.extend_from_slice(&cmd.flags.to_le_bytes());
        canonical.extend_from_slice(&(cmd.payload.len() as u32).to_le_bytes());
        canonical.extend_from_slice(cmd.payload);
    }
    xxhash64(&canonical, 0)
}

fn hash_u64_slice(values: &[u64]) -> u64 {
    if values.is_empty() {
        return 0;
    }
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    xxhash64(&bytes, 0)
}

fn hash_f32_slice(samples: &[f32]) -> u64 {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        // Canonicalize -0.0 to +0.0 before hashing.
        let v = if s == 0.0 { 0.0f32 } else { s };
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    xxhash64(&bytes, 0)
}

fn resolve_asset_entry(asset_root: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        asset_root.join(p)
    }
}

fn resolve_bios_and_firmware_map(
    asset_root: &Path,
    bios: &BTreeMap<String, String>,
    firmware: &BTreeMap<String, String>,
) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = bios
        .iter()
        .map(|(slot, rel)| (slot.clone(), resolve_asset_entry(asset_root, rel)))
        .collect();
    for (slot, rel) in firmware {
        out.push((slot.clone(), resolve_asset_entry(asset_root, rel)));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn resolve_extra_media_map(
    system: SystemId,
    asset_root: &Path,
    save: Option<&str>,
    cdrom: Option<&str>,
    mc0: Option<&str>,
    mc1: Option<&str>,
    cart_b: Option<&str>,
    floppy_a: Option<&str>,
    floppy_b: Option<&str>,
    cassette: Option<&str>,
    hdd: Option<&str>,
) -> Vec<(u8, PathBuf)> {
    let mut out = Vec::new();
    if system == SystemId::Pc88 {
        if let Some(rel) = floppy_a.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((0, resolve_asset_entry(asset_root, rel)));
        }
        if let Some(rel) = floppy_b.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((1, resolve_asset_entry(asset_root, rel)));
        }
        if let Some(rel) = cassette.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((2, resolve_asset_entry(asset_root, rel)));
        }
        return out;
    }
    if matches!(system, SystemId::X68k | SystemId::Pc98 | SystemId::Dos) {
        if let Some(rel) = floppy_a.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((0, resolve_asset_entry(asset_root, rel)));
        }
        if let Some(rel) = floppy_b.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((1, resolve_asset_entry(asset_root, rel)));
        }
        if let Some(rel) = hdd.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((2, resolve_asset_entry(asset_root, rel)));
        }
        if matches!(system, SystemId::Pc98 | SystemId::Dos) {
            if let Some(rel) = cdrom.map(str::trim).filter(|s| !s.is_empty()) {
                out.push((3, resolve_asset_entry(asset_root, rel)));
            }
        }
        return out;
    }
    if system == SystemId::FmTowns {
        if let Some(rel) = cdrom.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((0, resolve_asset_entry(asset_root, rel)));
        }
        if let Some(rel) = floppy_a.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((1, resolve_asset_entry(asset_root, rel)));
        }
        if let Some(rel) = floppy_b.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((2, resolve_asset_entry(asset_root, rel)));
        }
        if let Some(rel) = hdd.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((3, resolve_asset_entry(asset_root, rel)));
        }
        return out;
    }
    if system == SystemId::C64 {
        if let Some(rel) = floppy_a.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((1, resolve_asset_entry(asset_root, rel)));
        }
        if let Some(rel) = cassette.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((2, resolve_asset_entry(asset_root, rel)));
        }
        if let Some(rel) = cart_b.or(save).map(str::trim).filter(|s| !s.is_empty()) {
            out.push((4, resolve_asset_entry(asset_root, rel)));
        }
        return out;
    }
    if system == SystemId::Amiga {
        if let Some(rel) = floppy_a.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((0, resolve_asset_entry(asset_root, rel)));
        }
        if let Some(rel) = floppy_b.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((1, resolve_asset_entry(asset_root, rel)));
        }
        if let Some(rel) = hdd.map(str::trim).filter(|s| !s.is_empty()) {
            out.push((4, resolve_asset_entry(asset_root, rel)));
        }
        return out;
    }
    if let Some(rel) = save.map(str::trim).filter(|s| !s.is_empty()) {
        let resolved = resolve_asset_entry(asset_root, rel);
        let save_slot = if system == SystemId::Pce
            || (system == SystemId::NeoGeo
                && wasmulator_native_engine::resolve_media_slot_for_path(
                    SystemId::NeoGeo,
                    &resolved,
                ) == 2)
            || (system == SystemId::Mcd
                && wasmulator_native_engine::resolve_media_slot_for_path(SystemId::Mcd, &resolved)
                    == 2)
            || (system == SystemId::Atari
                && wasmulator_native_engine::resolve_media_slot_for_path(
                    SystemId::Atari,
                    &resolved,
                ) == 2)
        {
            2
        } else {
            1
        };
        out.push((save_slot, resolved));
    }
    if let Some(rel) = cdrom.map(str::trim).filter(|s| !s.is_empty()) {
        let slot = if system == SystemId::Mcd { 0 } else { 1 };
        out.push((slot, resolve_asset_entry(asset_root, rel)));
    }
    if let Some(rel) = mc0.map(str::trim).filter(|s| !s.is_empty()) {
        out.push((1, resolve_asset_entry(asset_root, rel)));
    }
    if let Some(rel) = mc1.map(str::trim).filter(|s| !s.is_empty()) {
        out.push((2, resolve_asset_entry(asset_root, rel)));
    }
    if let Some(rel) = cart_b.map(str::trim).filter(|s| !s.is_empty()) {
        out.push((1, resolve_asset_entry(asset_root, rel)));
    }
    if let Some(rel) = floppy_a.map(str::trim).filter(|s| !s.is_empty()) {
        out.push((2, resolve_asset_entry(asset_root, rel)));
    }
    if let Some(rel) = floppy_b.map(str::trim).filter(|s| !s.is_empty()) {
        out.push((3, resolve_asset_entry(asset_root, rel)));
    }
    if let Some(rel) = cassette.map(str::trim).filter(|s| !s.is_empty()) {
        out.push((4, resolve_asset_entry(asset_root, rel)));
    }
    out
}

/// Executes the entire declarative test suite manifest via `factory`.
pub fn execute_test_suite(
    args: &TestSuiteArgs,
    factory: &dyn MachineFactory,
) -> Result<SuiteReport, CliError> {
    let manifest = parse_suite_manifest(&args.manifest)?;
    let system_id: SystemId = parse_system_id(&manifest.system)?;
    let asset_root = resolve_repo_path(&args.manifest, &manifest.asset_root);
    let filter_lc = args.filter.as_deref().map(str::to_ascii_lowercase);

    let mut outcomes = Vec::new();

    // 1. Run `[determinism]` checks unless skipped or filtered out.
    if !args.skip_determinism {
        if let Some(det) = &manifest.determinism {
            let include_det = match filter_lc.as_deref() {
                None => true,
                Some(f) => "determinism".contains(f) || f.contains("determinism"),
            };
            if include_det {
                let media_path = if det.smoke_rom.trim().is_empty() {
                    None
                } else {
                    Some(resolve_asset_entry(&asset_root, &det.smoke_rom))
                };
                let bios_slots =
                    resolve_bios_and_firmware_map(&asset_root, &det.bios, &det.firmware);
                let extra_media_slots = resolve_extra_media_map(
                    system_id,
                    &asset_root,
                    det.save.as_deref(),
                    det.cdrom.as_deref(),
                    det.mc0.as_deref(),
                    det.mc1.as_deref(),
                    det.cart_b.as_deref(),
                    det.floppy_a.as_deref(),
                    det.floppy_b.as_deref(),
                    det.cassette.as_deref(),
                    det.hdd.as_deref(),
                );
                let mut inputs = Vec::with_capacity(det.total_frames as usize);
                if det.smoke_movie.trim().is_empty() {
                    inputs.resize(det.total_frames as usize, InputFrame::neutral());
                } else {
                    let movie_path = resolve_repo_path(&args.manifest, &det.smoke_movie);
                    let movie = load_movie_file(&movie_path)?;
                    for i in 0..det.total_frames {
                        inputs.push(movie.frame_at(i).unwrap_or_else(InputFrame::neutral));
                    }
                }
                let launch = MachineLaunchConfig {
                    system: system_id,
                    media_path,
                    extra_media_slots,
                    bios_slots,
                    profile: if system_id == SystemId::Pc98 {
                        det.pc98_profile.clone().or_else(|| det.profile.clone())
                    } else {
                        det.profile.clone()
                    },
                    region: det.region.clone().or_else(|| {
                        if matches!(system_id, SystemId::C64 | SystemId::Amiga) {
                            Some(String::from("pal"))
                        } else {
                            Some(String::from("ntsc"))
                        }
                    }),
                    mapper: det.mapper.clone(),
                    msx_audio: det.msx_audio,
                    moonsound: det.moonsound,
                    snes_pseudo_hires: det.snes_pseudo_hires,
                    snes_deinterlace: det.snes_deinterlace.clone(),
                    snes_mouse_port: det.snes_mouse_port,
                    nds_3d_scale: det.nds_3d_scale,
                    nds_lcd_correction: det.nds_lcd_correction,
                    psp_3d_scale: det.psp_3d_scale,
                    psp_wasm_jit: det.psp_wasm_jit,
                    native_jit: det.native_jit,
                    psp_lcd_correction: det.psp_lcd_correction,
                    gba_lcd_color_correction: det.gba_lcd_color_correction,
                    gb_palette: det.gb_palette.clone(),
                    gb_color_correction: det.gb_color_correction,
                    psx_scale: det.psx_scale,
                    psx_pgxp: det.psx_pgxp,
                    psx_dither: det.psx_dither,
                    psx_controller: det.psx_controller.clone(),
                    pce_color_space: det.pce_color_space.clone(),
                    pce_sprite_limit: det.pce_sprite_limit,
                    pce_pad_mode: det.pce_pad_mode.clone(),
                    pce_turbo_i: det.pce_turbo_i,
                    pce_turbo_ii: det.pce_turbo_ii,
                    pc88_mode: det.pc88_mode.clone(),
                    pc88_scanlines: det.scanlines_200,
                    pc88_disk_index: None,
                    pc88_disk2_index: None,
                    md_pad_mode: det.md_pad_mode.clone(),
                    md_deinterlace: det.md_deinterlace.clone(),
                    md_composite_blend: det.md_composite_blend,
                    md_sprite_limit: det.md_sprite_limit,
                    md_ym2612_ladder: det.md_ym2612_ladder,
                    sms_fm_mode: det.sms_fm_mode.clone(),
                    sms_sprite_limit: det.sms_sprite_limit,
                    sms_gg_lcd_cc: det.sms_gg_lcd_cc,
                    x68k_ram_mb: det.x68k_ram_mb,
                    x68k_text: det.x68k_text,
                    x68k_gvram: det.x68k_gvram,
                    x68k_sprites: det.x68k_sprites,
                    x68k_bg: det.x68k_bg,
                    x68k_extended_sprites: det.x68k_extended_sprites,
                    x68k_save_path: if system_id == SystemId::X68k {
                        det.save
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|rel| resolve_asset_entry(&asset_root, rel))
                    } else {
                        None
                    },
                    pc98_sound: det.pc98_sound.clone(),
                    pc98_scanlines: det.pc98_scanlines,
                    pc98_disk_index: det.pc98_disk_index,
                    pc98_disk2_index: det.pc98_disk2_index,
                    n64_scale: det.n64_scale,
                    n64_rsp_mode: det.n64_rsp.clone(),
                    n64_rdp_mode: det.n64_rdp.clone(),
                    n64_expansion_pak: det.n64_expansion_pak,
                    n64_vi_aa_divot: det.n64_vi_aa_divot,
                    n64_vi_gamma: det.n64_vi_gamma,
                    n64_widescreen: det.n64_widescreen,
                    n64_pak: det.n64_pak.iter().cloned().collect(),
                    n64_wasm_jit: det.n64_wasm_jit,
                    dc_scale: det.dc_scale,
                    dc_cable: det.dc_cable.clone(),
                    dc_oit: det.dc_oit,
                    dc_modifier_volumes: det.dc_modifier_volumes,
                    dc_widescreen: det.dc_widescreen,
                    dc_show_vmu_lcd: det.dc_show_vmu_lcd,
                    dc_maple: det.dc_maple.iter().cloned().collect(),
                    dc_wasm_jit: det.dc_wasm_jit,
                    saturn_scale: det.saturn_scale,
                    saturn_mesh_smooth: det.saturn_mesh_smooth,
                    saturn_deinterlace_bob: det.saturn_deinterlace_bob,
                    saturn_cart_slot: det.saturn_cart_slot.clone(),
                    saturn_pad_mode: det.saturn_pad_mode.clone(),
                    saturn_wasm_jit: det.saturn_wasm_jit,
                    sega32x_pad_mode: det.sega32x_pad_mode.clone(),
                    sega32x_composite_blend: det.sega32x_composite_blend,
                    sega32x_wasm_jit: det.sega32x_wasm_jit,
                    neogeo_mode: None,
                    neogeo_crop_overscan: det.neogeo_crop_overscan,
                    neogeo_sprite_limit: det.neogeo_sprite_limit,
                    neogeo_bios_mode: det.neogeo_bios_mode.clone(),
                    neogeo_dip_switches: det.neogeo_dip_switches,
                    cps_board: None,
                    cps_rotation: det.cps_rotation.clone(),
                    cps_tate_rotate_controls: det.cps_tate_rotate_controls,
                    cps_players: det.cps_players,
                    cps_qsound_echo: det.cps_qsound_echo,
                    cps_dips: det.cps_dips.clone(),
                    ws_orientation: det.ws_orientation.clone(),
                    ws_auto_rotate_controls: det.ws_auto_rotate_controls,
                    ws_lcd_color_correction: det.ws_lcd_color_correction,
                    ws_lcd_persistence: det.ws_lcd_persistence,
                    ws_mono_palette: det.ws_mono_palette.clone(),
                    ngp_language: det.ngp_language.clone(),
                    ngp_lcd_color_correction: det.ngp_lcd_color_correction,
                    ngp_mono_palette: det.ngp_mono_palette.clone(),
                    ngp_bios_mode: det.ngp_bios_mode.clone(),
                    vb_stereo_mode: det.vb_stereo_mode.clone(),
                    vb_eye_select: det.vb_eye_select.clone(),
                    vb_anaglyph_ghosting: det.vb_anaglyph_ghosting,
                    vb_parallax_scale: det.vb_parallax_scale,
                    dos_ram_mb: det.dos_ram_mb,
                    dos_cga_composite: det.dos_cga_composite,
                    dos_wasm_jit: det.dos_wasm_jit,
                    dos_save_path: if system_id == SystemId::Dos {
                        det.save
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|rel| resolve_asset_entry(&asset_root, rel))
                    } else {
                        None
                    },
                    fmtowns_ram_mb: det.fmtowns_ram_mb,
                    fmtowns_scanlines: det.fmtowns_scanlines.clone(),
                    fmtowns_wasm_jit: det.fmtowns_wasm_jit,
                    fmtowns_save_path: if system_id == SystemId::FmTowns {
                        det.save
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|rel| resolve_asset_entry(&asset_root, rel))
                    } else {
                        None
                    },
                    mcd_pad_mode: det.mcd_pad_mode.clone(),
                    mcd_deinterlace: det.mcd_deinterlace.clone(),
                    mcd_composite_blend: det.mcd_composite_blend,
                    mcd_bram_cart: det.mcd_bram_cart,
                    c64_sid_model: det.c64_sid_model.clone(),
                    c64_digi_boost: det.c64_digi_boost,
                    c64_show_borders: det.c64_show_borders,
                    c64_joy_swap: det.c64_joy_swap,
                    c64_mouse_1351: det.c64_mouse_1351,
                    c64_true_drive_1541: det.c64_true_drive_1541,
                    c64_save_path: if system_id == SystemId::C64 {
                        det.save
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|rel| resolve_asset_entry(&asset_root, rel))
                    } else {
                        None
                    },
                    amiga_chip_ram_kb: det.amiga_chip_ram_kb,
                    amiga_slow_ram_kb: det.amiga_slow_ram_kb,
                    amiga_fast_ram_mb: det.amiga_fast_ram_mb,
                    amiga_deinterlace: det.amiga_deinterlace.clone(),
                    amiga_audio_filter: det.amiga_audio_filter.clone(),
                    amiga_stereo_sep: det.amiga_stereo_sep,
                    amiga_floppy_turbo: det.amiga_floppy_turbo,
                    amiga_cd32_pad: det.amiga_cd32_pad,
                    amiga_save_path: if system_id == SystemId::Amiga {
                        det.save
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|rel| resolve_asset_entry(&asset_root, rel))
                    } else {
                        None
                    },
                    coleco_sgm: det.coleco_sgm,
                    coleco_sprite_limit: det.coleco_sprite_limit,
                    coleco_overscan_border: det.coleco_overscan_border,
                    coleco_bios_mode: det.coleco_bios_mode.clone(),
                    coleco_controller: det.coleco_controller.clone(),
                    atari_model: det.atari_model.clone(),
                    atari_phosphor_blend: det.atari_phosphor_blend,
                    atari_artifact_colors: det.atari_artifact_colors,
                    atari_controller: det.atari_controller.clone(),
                    atari_pokey: det.atari_pokey.clone(),
                    atari_hsc: det.atari_hsc,
                    lynx_model: det.lynx_model.clone(),
                    lynx_orientation: det.lynx_orientation.clone(),
                    lynx_auto_rotate_controls: det.lynx_auto_rotate_controls,
                    lynx_lcd_color_correction: det.lynx_lcd_color_correction,
                    lynx_lcd_grid: det.lynx_lcd_grid,
                    lynx_bios_mode: det.lynx_bios_mode.clone(),
                    smoke_case: None,
                    writable_file_backing: false,
                };
                let det_outcomes = run_determinism_checks(
                    factory,
                    &launch,
                    &inputs,
                    det.total_frames,
                    det.save_state_split_frame,
                    det.rewind_frames,
                )?;
                outcomes.extend(det_outcomes);
            }
        }
    }

    // 2. Run all matching `[[cases]]`.
    for case in &manifest.cases {
        if let Some(f) = filter_lc.as_deref() {
            let matched = case.name.to_ascii_lowercase().contains(f)
                || case.suite.to_ascii_lowercase().contains(f)
                || case.category.to_ascii_lowercase().contains(f);
            if !matched {
                continue;
            }
        }

        let t0 = Instant::now();
        let media_path = case
            .rom
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|rel| resolve_asset_entry(&asset_root, rel));
        if let Some(ref rom_path) = media_path {
            if !rom_path.is_file() {
                outcomes.push(CaseOutcome {
                    name: case.name.clone(),
                    required: case.required,
                    passed: false,
                    duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    detail: format!(
                        "missing test ROM '{}' (run fetch-suites.py to populate asset_root)",
                        rom_path.display()
                    ),
                });
                continue;
            }
        }

        let bios_slots = resolve_bios_and_firmware_map(&asset_root, &case.bios, &case.firmware);
        if let Some((slot, missing_bios)) = bios_slots.iter().find(|(_, p)| !p.is_file()) {
            outcomes.push(CaseOutcome {
                name: case.name.clone(),
                required: case.required,
                passed: false,
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: format!(
                    "missing BIOS '{slot}' at '{}' (run fetch-suites.py to populate asset_root)",
                    missing_bios.display()
                ),
            });
            continue;
        }

        let extra_media_slots = resolve_extra_media_map(
            system_id,
            &asset_root,
            case.save.as_deref(),
            case.cdrom.as_deref(),
            case.mc0.as_deref(),
            case.mc1.as_deref(),
            case.cart_b.as_deref(),
            case.floppy_a.as_deref(),
            case.floppy_b.as_deref(),
            case.cassette.as_deref(),
            case.hdd.as_deref(),
        );
        if let Some((slot, missing_media)) = extra_media_slots.iter().find(|(_, p)| !p.is_file()) {
            outcomes.push(CaseOutcome {
                name: case.name.clone(),
                required: case.required,
                passed: false,
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: format!(
                    "missing media slot {slot} at '{}' (run fetch-suites.py to populate asset_root)",
                    missing_media.display()
                ),
            });
            continue;
        }

        let is_synthetic_smoke = media_path.is_none();
        let launch = MachineLaunchConfig {
            system: system_id,
            media_path,
            extra_media_slots,
            bios_slots,
            profile: if system_id == SystemId::Pc98 {
                case.pc98_profile.clone().or_else(|| case.profile.clone())
            } else {
                case.profile.clone()
            },
            region: case.region.clone(),
            mapper: case.mapper.clone(),
            msx_audio: case.msx_audio,
            moonsound: case.moonsound,
            snes_pseudo_hires: case.snes_pseudo_hires,
            snes_deinterlace: case.snes_deinterlace.clone(),
            snes_mouse_port: case.snes_mouse_port,
            nds_3d_scale: case.nds_3d_scale,
            nds_lcd_correction: case.nds_lcd_correction,
            psp_3d_scale: case.psp_3d_scale,
            psp_wasm_jit: case.psp_wasm_jit,
            native_jit: case.native_jit,
            psp_lcd_correction: case.psp_lcd_correction,
            gba_lcd_color_correction: case.gba_lcd_color_correction,
            gb_palette: case.gb_palette.clone(),
            gb_color_correction: case.gb_color_correction,
            psx_scale: case.psx_scale,
            psx_pgxp: case.psx_pgxp,
            psx_dither: case.psx_dither,
            psx_controller: case.psx_controller.clone(),
            pce_color_space: case.pce_color_space.clone(),
            pce_sprite_limit: case.pce_sprite_limit,
            pce_pad_mode: case.pce_pad_mode.clone(),
            pce_turbo_i: case.pce_turbo_i,
            pce_turbo_ii: case.pce_turbo_ii,
            pc88_mode: case.pc88_mode.clone(),
            pc88_scanlines: case.scanlines_200,
            pc88_disk_index: None,
            pc88_disk2_index: None,
            md_pad_mode: case.md_pad_mode.clone(),
            md_deinterlace: case.md_deinterlace.clone(),
            md_composite_blend: case.md_composite_blend,
            md_sprite_limit: case.md_sprite_limit,
            md_ym2612_ladder: case.md_ym2612_ladder,
            sms_fm_mode: case.sms_fm_mode.clone(),
            sms_sprite_limit: case.sms_sprite_limit,
            sms_gg_lcd_cc: case.sms_gg_lcd_cc,
            x68k_ram_mb: case.x68k_ram_mb,
            x68k_text: case.x68k_text,
            x68k_gvram: case.x68k_gvram,
            x68k_sprites: case.x68k_sprites,
            x68k_bg: case.x68k_bg,
            x68k_extended_sprites: case.x68k_extended_sprites,
            x68k_save_path: if system_id == SystemId::X68k {
                case.save
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|rel| resolve_asset_entry(&asset_root, rel))
            } else {
                None
            },
            pc98_sound: case.pc98_sound.clone(),
            pc98_scanlines: case.pc98_scanlines,
            pc98_disk_index: case.pc98_disk_index,
            pc98_disk2_index: case.pc98_disk2_index,
            n64_scale: case.n64_scale,
            n64_rsp_mode: case.n64_rsp.clone(),
            n64_rdp_mode: case.n64_rdp.clone(),
            n64_expansion_pak: case.n64_expansion_pak,
            n64_vi_aa_divot: case.n64_vi_aa_divot,
            n64_vi_gamma: case.n64_vi_gamma,
            n64_widescreen: case.n64_widescreen,
            n64_pak: case.n64_pak.iter().cloned().collect(),
            n64_wasm_jit: case.n64_wasm_jit,
            dc_scale: case.dc_scale,
            dc_cable: case.dc_cable.clone(),
            dc_oit: case.dc_oit,
            dc_modifier_volumes: case.dc_modifier_volumes,
            dc_widescreen: case.dc_widescreen,
            dc_show_vmu_lcd: case.dc_show_vmu_lcd,
            dc_maple: case.dc_maple.iter().cloned().collect(),
            dc_wasm_jit: case.dc_wasm_jit,
            saturn_scale: case.saturn_scale,
            saturn_mesh_smooth: case.saturn_mesh_smooth,
            saturn_deinterlace_bob: case.saturn_deinterlace_bob,
            saturn_cart_slot: case.saturn_cart_slot.clone(),
            saturn_pad_mode: case.saturn_pad_mode.clone(),
            saturn_wasm_jit: case.saturn_wasm_jit,
            sega32x_pad_mode: case.sega32x_pad_mode.clone(),
            sega32x_composite_blend: case.sega32x_composite_blend,
            sega32x_wasm_jit: case.sega32x_wasm_jit,
            neogeo_mode: None,
            neogeo_crop_overscan: case.neogeo_crop_overscan,
            neogeo_sprite_limit: case.neogeo_sprite_limit,
            neogeo_bios_mode: case.neogeo_bios_mode.clone(),
            neogeo_dip_switches: case.neogeo_dip_switches,
            cps_board: None,
            cps_rotation: case.cps_rotation.clone(),
            cps_tate_rotate_controls: case.cps_tate_rotate_controls,
            cps_players: case.cps_players,
            cps_qsound_echo: case.cps_qsound_echo,
            cps_dips: case.cps_dips.clone(),
            ws_orientation: case.ws_orientation.clone(),
            ws_auto_rotate_controls: case.ws_auto_rotate_controls,
            ws_lcd_color_correction: case.ws_lcd_color_correction,
            ws_lcd_persistence: case.ws_lcd_persistence,
            ws_mono_palette: case.ws_mono_palette.clone(),
            ngp_language: case.ngp_language.clone(),
            ngp_lcd_color_correction: case.ngp_lcd_color_correction,
            ngp_mono_palette: case.ngp_mono_palette.clone(),
            ngp_bios_mode: case.ngp_bios_mode.clone(),
            vb_stereo_mode: case.vb_stereo_mode.clone(),
            vb_eye_select: case.vb_eye_select.clone(),
            vb_anaglyph_ghosting: case.vb_anaglyph_ghosting,
            vb_parallax_scale: case.vb_parallax_scale,
            dos_ram_mb: case.dos_ram_mb,
            dos_cga_composite: case.dos_cga_composite,
            dos_wasm_jit: case.dos_wasm_jit,
            dos_save_path: if system_id == SystemId::Dos {
                case.save
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|rel| resolve_asset_entry(&asset_root, rel))
            } else {
                None
            },
            fmtowns_ram_mb: case.fmtowns_ram_mb,
            fmtowns_scanlines: case.fmtowns_scanlines.clone(),
            fmtowns_wasm_jit: case.fmtowns_wasm_jit,
            fmtowns_save_path: if system_id == SystemId::FmTowns {
                case.save
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|rel| resolve_asset_entry(&asset_root, rel))
            } else {
                None
            },
            mcd_pad_mode: case.mcd_pad_mode.clone(),
            mcd_deinterlace: case.mcd_deinterlace.clone(),
            mcd_composite_blend: case.mcd_composite_blend,
            mcd_bram_cart: case.mcd_bram_cart,
            c64_sid_model: case.c64_sid_model.clone(),
            c64_digi_boost: case.c64_digi_boost,
            c64_show_borders: case.c64_show_borders,
            c64_joy_swap: case.c64_joy_swap,
            c64_mouse_1351: case.c64_mouse_1351,
            c64_true_drive_1541: case.c64_true_drive_1541,
            c64_save_path: if system_id == SystemId::C64 {
                case.save
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|rel| resolve_asset_entry(&asset_root, rel))
            } else {
                None
            },
            amiga_chip_ram_kb: case.amiga_chip_ram_kb,
            amiga_slow_ram_kb: case.amiga_slow_ram_kb,
            amiga_fast_ram_mb: case.amiga_fast_ram_mb,
            amiga_deinterlace: case.amiga_deinterlace.clone(),
            amiga_audio_filter: case.amiga_audio_filter.clone(),
            amiga_stereo_sep: case.amiga_stereo_sep,
            amiga_floppy_turbo: case.amiga_floppy_turbo,
            amiga_cd32_pad: case.amiga_cd32_pad,
            amiga_save_path: if system_id == SystemId::Amiga {
                case.save
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|rel| resolve_asset_entry(&asset_root, rel))
            } else {
                None
            },
            coleco_sgm: case.coleco_sgm,
            coleco_sprite_limit: case.coleco_sprite_limit,
            coleco_overscan_border: case.coleco_overscan_border,
            coleco_bios_mode: case.coleco_bios_mode.clone(),
            coleco_controller: case.coleco_controller.clone(),
            atari_model: case.atari_model.clone(),
            atari_phosphor_blend: case.atari_phosphor_blend,
            atari_artifact_colors: case.atari_artifact_colors,
            atari_controller: case.atari_controller.clone(),
            atari_pokey: case.atari_pokey.clone(),
            atari_hsc: case.atari_hsc,
            lynx_model: case.lynx_model.clone(),
            lynx_orientation: case.lynx_orientation.clone(),
            lynx_auto_rotate_controls: case.lynx_auto_rotate_controls,
            lynx_lcd_color_correction: case.lynx_lcd_color_correction,
            lynx_lcd_grid: case.lynx_lcd_grid,
            lynx_bios_mode: case.lynx_bios_mode.clone(),
            smoke_case: if is_synthetic_smoke {
                Some(case.name.clone())
            } else {
                None
            },
            writable_file_backing: false,
        };

        let result = (|| -> Result<(bool, String), CliError> {
            let mut machine = factory.create(&launch)?;
            mount_launch_assets(&mut *machine, &launch)?;

            match &case.pass {
                PassCriteria::NestestLog {
                    entry_pc,
                    golden_log,
                    max_instructions,
                    verify_cycles,
                    result_addrs,
                    expected_result_bytes,
                    ..
                } => {
                    let log_path = asset_root.join(golden_log);
                    run_nestest_case(
                        &mut *machine,
                        &log_path,
                        *entry_pc,
                        *max_instructions,
                        *verify_cycles,
                        result_addrs,
                        expected_result_bytes,
                    )
                }
                PassCriteria::Blargg6000 {
                    status_addr,
                    signature_addr,
                    signature,
                    running_status,
                    reset_request_status,
                    reset_delay_frames,
                    expected_status,
                    text_addr,
                    expected_text_contains,
                } => run_blargg_6000_case(
                    &mut *machine,
                    case.frames,
                    *status_addr,
                    *signature_addr,
                    signature,
                    *running_status,
                    *reset_request_status,
                    *reset_delay_frames,
                    *expected_status,
                    *text_addr,
                    expected_text_contains.as_deref(),
                ),
                PassCriteria::FramebufferHash {
                    expected_hash,
                    nametable_contains,
                    serial_contains,
                    mooneye_fib,
                    reference_png,
                    ..
                } => {
                    let ref_png_path = reference_png
                        .as_deref()
                        .map(|rel| resolve_asset_entry(&asset_root, rel));
                    run_framebuffer_hash_case_ext(
                        &mut *machine,
                        case.frames,
                        expected_hash,
                        nametable_contains.as_deref(),
                        serial_contains.as_deref(),
                        *mooneye_fib,
                        ref_png_path.as_deref(),
                    )
                }
            }
        })();

        match result {
            Ok((passed, detail)) => outcomes.push(CaseOutcome {
                name: case.name.clone(),
                required: case.required,
                passed,
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail,
            }),
            Err(err) => outcomes.push(CaseOutcome {
                name: case.name.clone(),
                required: case.required,
                passed: false,
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: format!("error: {err}"),
            }),
        }
    }

    let mut passed_required = 0;
    let mut failed_required = 0;
    let mut passed_optional = 0;
    let mut failed_optional = 0;
    for o in &outcomes {
        match (o.required, o.passed) {
            (true, true) => passed_required += 1,
            (true, false) => failed_required += 1,
            (false, true) => passed_optional += 1,
            (false, false) => failed_optional += 1,
        }
    }

    let report = SuiteReport {
        system: manifest.system,
        manifest: args.manifest.display().to_string(),
        total_cases: outcomes.len(),
        passed_required,
        failed_required,
        passed_optional,
        failed_optional,
        outcomes,
    };

    if let Some(json_path) = &args.json_out {
        if let Some(parent) = json_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(
            json_path,
            format!("{}\n", serde_json::to_string_pretty(&report)?),
        )?;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factory::CliMachine;
    use crate::mock::{BlarggSimConfig, MockMachine};
    use wasmulator_core_api::button_bits;

    struct MockFactory;
    impl MachineFactory for MockFactory {
        fn create(&self, _config: &MachineLaunchConfig) -> Result<Box<dyn CliMachine>, CliError> {
            Ok(Box::new(MockMachine::new()))
        }
    }

    #[test]
    fn parses_real_nes_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/nes.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "nes");
            assert!(manifest.determinism.is_some());
            assert_eq!(manifest.cases.len(), 40);
            assert!(matches!(
                manifest.cases[0].pass,
                PassCriteria::NestestLog {
                    entry_pc: 0xC000,
                    max_instructions: 8991,
                    ..
                }
            ));
        }
    }

    #[test]
    fn parses_real_psx_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/psx.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "psx");
            assert!(manifest.determinism.is_some());
            assert!(manifest.cases.len() >= 4);
        }
    }

    #[test]
    fn parses_real_msx_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/msx.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "msx");
            let det = manifest.determinism.as_ref().expect("determinism section");
            assert_eq!(det.profile.as_deref(), Some("msx2plus"));
            assert_eq!(det.region.as_deref(), Some("ntsc"));
            assert!(det.bios.contains_key("cbios_main"));
            assert!(det.bios.contains_key("cbios_logo"));
            assert!(det.bios.contains_key("cbios_sub"));
            assert_eq!(manifest.cases.len(), 6);
            assert_eq!(manifest.cases[0].profile.as_deref(), Some("msx1"));
            assert!(manifest.cases[3].bios.contains_key("fmpac"));
            assert_eq!(
                manifest.cases[5].profile.as_deref(),
                Some("korean-msx2plus")
            );
        }
    }

    #[test]
    fn parses_real_snes_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/snes.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "snes");
            let det = manifest.determinism.as_ref().expect("determinism section");
            assert_eq!(det.region.as_deref(), Some("ntsc"));
            assert_eq!(det.total_frames, 120);
            assert_eq!(det.save_state_split_frame, 60);
            assert_eq!(det.rewind_frames, 30);
            assert_eq!(det.smoke_movie, "tests/movies/snes-smoke.wmov.jsonl");
            assert_eq!(manifest.cases.len(), 14);
            assert_eq!(manifest.cases[0].name, "gilyon-cputest-basic-ntsc");
            assert_eq!(manifest.cases[1].region.as_deref(), Some("pal"));
        }
    }

    #[test]
    fn parses_real_nds_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/nds.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "nds");
            let det = manifest.determinism.as_ref().expect("determinism section");
            assert_eq!(det.total_frames, 120);
            assert_eq!(det.save_state_split_frame, 60);
            assert_eq!(det.rewind_frames, 30);
            assert_eq!(det.smoke_movie, "tests/movies/nds-smoke.wmov.jsonl");
            assert_eq!(manifest.cases.len(), 2);
            assert_eq!(manifest.cases[0].name, "polyrastertest-boot-180f");
            assert_eq!(manifest.cases[1].name, "polyrastertest-gx3d-300f");
        }
    }

    #[test]
    fn parses_real_psp_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/psp.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "psp");
            assert!(manifest.determinism.is_some());
        }
    }

    #[test]
    fn parses_real_gba_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/gba.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "gba");
            let det = manifest.determinism.as_ref().expect("determinism section");
            assert_eq!(det.smoke_rom, "gba/jsmolka-tests/arm/arm.gba");
            assert_eq!(det.smoke_movie, "tests/movies/gba-smoke.wmov.jsonl");
            assert_eq!(det.total_frames, 120);
            assert_eq!(det.save_state_split_frame, 60);
            assert_eq!(det.rewind_frames, 30);
            assert_eq!(manifest.cases.len(), 2);
            assert_eq!(manifest.cases[0].name, "jsmolka-arm-180f");
            assert_eq!(manifest.cases[1].name, "jsmolka-thumb-180f");
        }
    }

    #[test]
    fn parses_real_gb_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/gb.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "gb");
            assert!(manifest.cases.len() >= 100);
            assert!(manifest.cases.iter().any(|c| c.name == "dmg-acid2-dmg"));
            assert!(manifest.cases.iter().any(|c| c.name == "cgb-acid2-cgb"));
        }
    }

    #[test]
    fn parses_real_pce_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/pce.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "pce");
            let det = manifest.determinism.as_ref().expect("determinism section");
            assert_eq!(det.smoke_rom, "pce/vdc-tests/pce_test.pce");
            assert_eq!(det.smoke_movie, "tests/movies/pce-smoke.wmov.jsonl");
            assert_eq!(det.total_frames, 120);
            assert_eq!(det.save_state_split_frame, 60);
            assert_eq!(det.rewind_frames, 30);
            assert_eq!(manifest.cases.len(), 15);
            assert!(manifest
                .cases
                .iter()
                .any(|c| c.name == "yhzmr-pce-test-vdc-dma"));
            assert!(manifest
                .cases
                .iter()
                .any(|c| c.name == "pce-mouse-test-cdrom2"));
            assert!(manifest
                .cases
                .iter()
                .any(|c| c.name == "pce-cd-seek-cdrom2"));
        }
    }

    #[test]
    fn parses_real_pc88_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/pc88.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "pc88");
            assert!(manifest.determinism.is_some());
            assert!(!manifest.cases.is_empty());
        }
    }

    #[test]
    fn parses_real_md_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/md.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "md");
            let det = manifest.determinism.as_ref().expect("determinism section");
            assert_eq!(det.smoke_movie, "tests/movies/md-smoke.wmov.jsonl");
            assert!(!manifest.cases.is_empty());
        }
    }

    #[test]
    fn parses_real_sms_suite_manifest() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/sms.toml");
        if manifest_path.is_file() {
            let manifest = parse_suite_manifest(&manifest_path).unwrap();
            assert_eq!(manifest.schema_version, 1);
            assert_eq!(manifest.system, "sms");
            let det = manifest.determinism.as_ref().expect("determinism section");
            assert_eq!(det.smoke_movie, "tests/movies/sms-smoke.wmov.jsonl");
            assert!(!manifest.cases.is_empty());
        }
    }

    #[test]
    fn parses_pc88_manifest_options_and_drive_routing() {
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator-pc88-manifest-unit-{}",
            std::process::id()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let manifest_path = tmp.join("pc88-unit.toml");
        fs::write(
            &manifest_path,
            "schema_version = 1\n\
             system = \"pc88\"\n\
             asset_root = \"local/test-suites\"\n\n\
             [determinism]\n\
             profile = \"pc8801ma\"\n\
             pc88_mode = \"v2\"\n\
             scanlines_200 = true\n\
             smoke_rom = \"pc88/open-tests/pc88-gvram-alu-palette.d88\"\n\
             smoke_movie = \"tests/movies/pc88-smoke.wmov.jsonl\"\n\
             total_frames = 120\n\
             save_state_split_frame = 60\n\
             rewind_frames = 30\n\n\
             [[cases]]\n\
             name = \"pc88-dual-drive\"\n\
             suite = \"open\"\n\
             category = \"fdd\"\n\
             profile = \"pc8801mk2sr\"\n\
             pc88_mode = \"v1h\"\n\
             scanlines_200 = false\n\
             drive_1 = \"pc88/d1.d88\"\n\
             drive_2 = \"pc88/d2.d88\"\n\
             cassette = \"pc88/tape.t88\"\n\
             frames = 30\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n",
        )
        .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "pc88");
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.profile.as_deref(), Some("pc8801ma"));
        assert_eq!(det.pc88_mode.as_deref(), Some("v2"));
        assert!(det.scanlines_200);
        let c = &manifest.cases[0];
        assert_eq!(c.profile.as_deref(), Some("pc8801mk2sr"));
        assert_eq!(c.pc88_mode.as_deref(), Some("v1h"));
        assert!(!c.scanlines_200);
        let slots = resolve_extra_media_map(
            SystemId::Pc88,
            Path::new("/assets"),
            None,
            None,
            None,
            None,
            None,
            c.floppy_a.as_deref(),
            c.floppy_b.as_deref(),
            c.cassette.as_deref(),
            c.hdd.as_deref(),
        );
        assert_eq!(
            slots,
            vec![
                (0, PathBuf::from("/assets/pc88/d1.d88")),
                (1, PathBuf::from("/assets/pc88/d2.d88")),
                (2, PathBuf::from("/assets/pc88/tape.t88")),
            ]
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parses_pc98_manifest_options_and_hdd_routing() {
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator-pc98-manifest-unit-{}",
            std::process::id()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let manifest_path = tmp.join("pc98-unit.toml");
        fs::write(
            &manifest_path,
            "schema_version = 1\n\
             system = \"pc98\"\n\
             asset_root = \"local/test-suites\"\n\n\
             [determinism]\n\
             profile = \"pc9821\"\n\
             pc98_sound = \"86-cs4231\"\n\
             pc98_scanlines = false\n\
             smoke_rom = \"pc98/open-tests/pc98-grcg-egc-16col.fdi\"\n\
             smoke_movie = \"tests/movies/pc98-smoke.wmov.jsonl\"\n\
             total_frames = 120\n\
             save_state_split_frame = 60\n\
             rewind_frames = 30\n\n\
             [[cases]]\n\
             name = \"pc98-fdd-and-hdd\"\n\
             suite = \"open\"\n\
             category = \"storage\"\n\
             pc98_profile = \"pc9801vx\"\n\
             pc98_sound = \"86\"\n\
             rom = \"pc98/open-tests/pc98-fdd-hdd-cow.fdi\"\n\
             hdd = \"pc98/open-tests/pc98-hdd-boot.hdi\"\n\
             frames = 60\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n",
        )
        .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "pc98");
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.profile.as_deref(), Some("pc9821"));
        assert_eq!(det.pc98_sound.as_deref(), Some("86-cs4231"));
        let c = &manifest.cases[0];
        assert_eq!(c.pc98_profile.as_deref(), Some("pc9801vx"));
        assert_eq!(c.pc98_sound.as_deref(), Some("86"));
        assert_eq!(c.hdd.as_deref(), Some("pc98/open-tests/pc98-hdd-boot.hdi"));
        let slots = resolve_extra_media_map(
            SystemId::Pc98,
            Path::new("/assets"),
            None,
            Some("pc98/disc.iso"),
            None,
            None,
            None,
            Some("pc98/fdd0.fdi"),
            Some("pc98/fdd1.fdi"),
            None,
            c.hdd.as_deref(),
        );
        assert_eq!(
            slots,
            vec![
                (0, PathBuf::from("/assets/pc98/fdd0.fdi")),
                (1, PathBuf::from("/assets/pc98/fdd1.fdi")),
                (
                    2,
                    PathBuf::from("/assets/pc98/open-tests/pc98-hdd-boot.hdi")
                ),
                (3, PathBuf::from("/assets/pc98/disc.iso")),
            ]
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parses_bios_only_and_multi_slot_msx_manifest() {
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator-msx-manifest-unit-{}",
            std::process::id()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let manifest_path = tmp.join("msx-multi.toml");
        fs::write(
            &manifest_path,
            "schema_version = 1\n\
             system = \"msx\"\n\
             asset_root = \"local/test-suites\"\n\n\
             [[cases]]\n\
             name = \"bios-only-boot\"\n\
             suite = \"cbios\"\n\
             category = \"boot\"\n\
             profile = \"msx2\"\n\
             rom = \"\"\n\
             frames = 30\n\
             [cases.bios]\n\
             cbios_main = \"msx/cbios/cbios_main_msx2.rom\"\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n\n\
             [[cases]]\n\
             name = \"floppy-and-cassette\"\n\
             suite = \"media\"\n\
             category = \"io\"\n\
             profile = \"msx2plus\"\n\
             mapper = \"ascii8\"\n\
             msx_audio = true\n\
             moonsound = true\n\
             floppy_a = \"disk_a.dsk\"\n\
             floppy_b = \"disk_b.dsk\"\n\
             cassette = \"tape.cas\"\n\
             cart_b = \"scc.rom\"\n\
             frames = 10\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n",
        )
        .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.cases.len(), 2);
        assert_eq!(manifest.cases[0].rom.as_deref(), Some(""));
        assert!(manifest.cases[0].mapper.is_none());
        assert!(!manifest.cases[0].msx_audio);
        assert!(!manifest.cases[0].moonsound);
        assert!(manifest.cases[1].rom.is_none());
        assert_eq!(manifest.cases[1].mapper.as_deref(), Some("ascii8"));
        assert!(manifest.cases[1].msx_audio);
        assert!(manifest.cases[1].moonsound);
        assert_eq!(manifest.cases[1].floppy_a.as_deref(), Some("disk_a.dsk"));
        assert_eq!(manifest.cases[1].floppy_b.as_deref(), Some("disk_b.dsk"));
        assert_eq!(manifest.cases[1].cassette.as_deref(), Some("tape.cas"));
        assert_eq!(manifest.cases[1].cart_b.as_deref(), Some("scc.rom"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn nestest_log_runner_matches_golden_and_checks_result_bytes() {
        let tmp =
            std::env::temp_dir().join(format!("wasmulator-nestest-unit-{}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        let log_path = tmp.join("mini.log");
        fs::write(
            &log_path,
            "C000  4C F5 C5  JMP $C5F5                       A:00 X:00 Y:00 P:24 SP:FD PPU:  0, 21 CYC:7\n\
             C5F5  A2 00     LDX #$00                        A:00 X:00 Y:00 P:24 SP:FD PPU:  0, 30 CYC:10\n",
        )
        .unwrap();

        let mut machine = MockMachine::new();
        machine.canned_traces = vec![
            CpuTraceRecord {
                cpu_id: 0,
                cycle: 7,
                pc: 0xC000,
                opcode: 0x4C,
                regs: {
                    let mut r = [0; 16];
                    r[3] = 0xFD;
                    r
                },
                flags: 0x24,
            },
            CpuTraceRecord {
                cpu_id: 0,
                cycle: 10,
                pc: 0xC5F5,
                opcode: 0xA2,
                regs: {
                    let mut r = [0; 16];
                    r[3] = 0xFD;
                    r
                },
                flags: 0x24,
            },
        ];

        let (ok, msg) = run_nestest_case(
            &mut machine,
            &log_path,
            0xC000,
            2,
            true,
            &[0x0002, 0x0003],
            &[0x00, 0x00],
        )
        .unwrap();
        assert!(ok, "expected pass: {msg}");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn blargg_6000_handles_soft_reset_and_pass_text() {
        let mut machine = MockMachine::new();
        machine.blargg_sim =
            Some(BlarggSimConfig::pass_after(15, "01-basics\n\nPassed\n").with_soft_reset(4));

        let (ok, detail) = run_blargg_6000_case(
            &mut machine,
            30,
            0x6000,
            0x6001,
            &[0xDE, 0xB0, 0x61],
            0x80,
            0x81,
            3,
            0x00,
            0x6004,
            Some("Passed"),
        )
        .unwrap();
        assert!(ok, "expected blargg pass: {detail}");
        assert_eq!(machine.soft_resets, 1);
    }

    #[test]
    fn framebuffer_hash_and_nametable_fallback_work() {
        let mut machine = MockMachine::new();
        machine.write_nametable_ascii(0x40, "01.BASICS  PASSED!");

        let (ok, detail) = run_framebuffer_hash_case(&mut machine, 3, "", Some("PASSED")).unwrap();
        assert!(ok, "expected nametable pass: {detail}");
    }

    #[test]
    fn determinism_checks_verify_savestate_split_and_rewind_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("wasmulator-det-unit-{}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        let rom_path = tmp.join("smoke.nes");
        fs::write(
            &rom_path,
            b"NES\x1a\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )
        .unwrap();

        let mut inputs = vec![InputFrame::neutral(); 20];
        inputs[5].pad_buttons[0] = button_bits::A;
        inputs[12].pad_buttons[0] = button_bits::START;

        let launch = MachineLaunchConfig::new(SystemId::Nes, Some(rom_path));
        let outcomes = run_determinism_checks(&MockFactory, &launch, &inputs, 20, 10, 6).unwrap();
        assert_eq!(outcomes.len(), 2);
        assert!(outcomes[0].passed, "{}", outcomes[0].detail);
        assert!(outcomes[1].passed, "{}", outcomes[1].detail);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn execute_test_suite_filters_and_writes_json_report() {
        let tmp = std::env::temp_dir().join(format!("wasmulator-suite-e2e-{}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        let rom_path = tmp.join("dummy.nes");
        fs::write(
            &rom_path,
            b"NES\x1a\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )
        .unwrap();
        let manifest_path = tmp.join("mini.toml");
        let report_path = tmp.join("report.json");
        fs::write(
            &manifest_path,
            format!(
                "schema_version = 1\nsystem = \"nes\"\nasset_root = \"{}\"\n\n\
                 [[cases]]\nname = \"smoke-fb\"\nsuite = \"mini\"\ncategory = \"ppu\"\n\
                 rom = \"dummy.nes\"\nframes = 2\nrequired = true\n\
                 [cases.pass]\nkind = \"framebuffer_hash\"\nhash_algo = \"xxhash64\"\nexpected_hash = \"\"\n\n\
                 [[cases]]\nname = \"other-case\"\nsuite = \"mini\"\ncategory = \"cpu\"\n\
                 rom = \"missing.nes\"\nframes = 2\nrequired = true\n\
                 [cases.pass]\nkind = \"framebuffer_hash\"\nhash_algo = \"xxhash64\"\nexpected_hash = \"\"\n",
                tmp.display()
            ),
        )
        .unwrap();

        let args = TestSuiteArgs {
            manifest: manifest_path,
            filter: Some(String::from("smoke-fb")),
            skip_determinism: true,
            json_out: Some(report_path.clone()),
        };
        let report = execute_test_suite(&args, &MockFactory).unwrap();
        assert_eq!(report.total_cases, 1);
        assert!(report.all_required_passed());
        let saved: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
        assert_eq!(
            saved.get("passed_required").and_then(|v| v.as_u64()),
            Some(1)
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parses_real_x68k_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/x68k.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "x68k");
        assert!(manifest.cases.len() >= 11);
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.profile.as_deref(), Some("x68000-xvi"));
        assert_eq!(det.smoke_movie, "tests/movies/x68k-smoke.wmov.jsonl");
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_n64_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/n64.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "n64");
        assert!(manifest.cases.len() >= 15);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            3,
            "expected 3 required clean-room N64 cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/n64-smoke.wmov.jsonl");
        assert_eq!(det.region.as_deref(), Some("ntsc"));
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_dc_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/dc.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "dc");
        assert!(manifest.cases.len() >= 20);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            4,
            "expected 4 required clean-room Dreamcast cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/dc-smoke.wmov.jsonl");
        assert_eq!(det.region.as_deref(), Some("ntsc"));
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_saturn_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/saturn.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "saturn");
        assert!(manifest.cases.len() >= 18);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            4,
            "expected 4 required clean-room Saturn cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/saturn-smoke.wmov.jsonl");
        assert_eq!(det.region.as_deref(), Some("ntsc"));
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_sega32x_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/32x.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "32x");
        assert!(manifest.cases.len() >= 10);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            4,
            "expected 4 required clean-room 32X cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/32x-smoke.wmov.jsonl");
        assert_eq!(det.region.as_deref(), Some("ntsc-u"));
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_neogeo_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/neogeo.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "neogeo");
        assert!(manifest.cases.len() >= 10);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            4,
            "expected 4 required clean-room Neo Geo cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/neogeo-smoke.wmov.jsonl");
        assert_eq!(det.profile.as_deref(), Some("aes"));
        assert_eq!(det.region.as_deref(), Some("us"));
        assert_eq!(det.neogeo_crop_overscan, Some(false));
        assert_eq!(det.neogeo_sprite_limit, Some(true));
        assert_eq!(det.neogeo_bios_mode.as_deref(), Some("hle"));
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_cps_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/cps.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "cps");
        assert!(manifest.cases.len() >= 11);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            5,
            "expected 5 required clean-room CPS cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/cps-smoke.wmov.jsonl");
        assert_eq!(det.profile.as_deref(), Some("cps1"));
        assert_eq!(det.region.as_deref(), Some("us"));
        assert_eq!(det.cps_rotation.as_deref(), Some("normal"));
        assert_eq!(det.cps_players, Some(2));
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_ws_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/ws.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "ws");
        assert!(manifest.cases.len() >= 11);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            5,
            "expected 5 required clean-room WS cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/ws-smoke.wmov.jsonl");
        assert_eq!(det.profile.as_deref(), Some("color"));
        assert_eq!(det.ws_orientation.as_deref(), Some("horizontal"));
        assert_eq!(det.ws_auto_rotate_controls, Some(true));
        assert_eq!(det.ws_lcd_color_correction, Some(true));
        assert_eq!(det.ws_lcd_persistence, Some(false));
        assert_eq!(det.ws_mono_palette.as_deref(), Some("classic"));
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_ngp_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/ngp.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "ngp");
        assert!(manifest.cases.len() >= 10);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            4,
            "expected 4 required clean-room NGP cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/ngp-smoke.wmov.jsonl");
        assert_eq!(det.profile.as_deref(), Some("color"));
        assert_eq!(det.ngp_language.as_deref(), Some("en"));
        assert_eq!(det.ngp_lcd_color_correction, Some(true));
        assert_eq!(det.ngp_mono_palette.as_deref(), Some("grayscale"));
        assert_eq!(det.ngp_bios_mode.as_deref(), Some("hle"));
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_vb_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/vb.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "vb");
        assert!(manifest.cases.len() >= 11);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            5,
            "expected 5 required clean-room VB cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/vb-smoke.wmov.jsonl");
        assert_eq!(det.vb_stereo_mode.as_deref(), Some("anaglyph-red-cyan"));
        assert_eq!(det.vb_eye_select.as_deref(), Some("left"));
        assert_eq!(det.vb_anaglyph_ghosting, Some(0));
        assert_eq!(det.vb_parallax_scale, Some(100));
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_dos_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/dos.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "dos");
        assert!(manifest.cases.len() >= 11);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            5,
            "expected 5 required clean-room DOS cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/dos-smoke.wmov.jsonl");
        assert_eq!(det.profile.as_deref(), Some("pc386dx"));
        assert_eq!(det.dos_ram_mb, Some(16));
        assert_eq!(det.dos_cga_composite, Some(false));
        assert!(!det.dos_wasm_jit);
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_fmtowns_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/fmtowns.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "fmtowns");
        assert!(manifest.cases.len() >= 11);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            5,
            "expected 5 required clean-room FM Towns cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/fmtowns-smoke.wmov.jsonl");
        assert_eq!(det.profile.as_deref(), Some("fmtowns33"));
        assert_eq!(det.fmtowns_ram_mb, Some(16));
        assert_eq!(det.fmtowns_scanlines.as_deref(), Some("off"));
        assert!(!det.fmtowns_wasm_jit);
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }

    #[test]
    fn parses_real_mcd_suite_manifest() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/suites/mcd.toml")
            .canonicalize()
            .unwrap();
        let manifest = parse_suite_manifest(&manifest_path).unwrap();
        assert_eq!(manifest.system, "mcd");
        assert!(manifest.cases.len() >= 11);
        assert_eq!(
            manifest.cases.iter().filter(|c| c.required).count(),
            5,
            "expected 5 required clean-room Mega-CD cases"
        );
        let det = manifest.determinism.as_ref().unwrap();
        assert_eq!(det.smoke_rom, "");
        assert_eq!(det.smoke_movie, "tests/movies/mcd-smoke.wmov.jsonl");
        assert_eq!(det.region.as_deref(), Some("us"));
        assert_eq!(det.mcd_pad_mode.as_deref(), Some("6-button"));
        assert_eq!(det.mcd_deinterlace.as_deref(), Some("weave"));
        assert_eq!(det.mcd_composite_blend, Some(false));
        assert_eq!(det.mcd_bram_cart, Some(true));
        assert_eq!(det.total_frames, 120);
        assert_eq!(det.save_state_split_frame, 60);
        assert_eq!(det.rewind_frames, 30);
    }
}
