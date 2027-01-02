// SPDX-License-Identifier: MIT
//! Native headless throughput benchmark (`wasmulator bench`) emitting CI-compatible JSON metrics.

use std::fs;
use std::time::Instant;

use serde::{Deserialize, Serialize};
#[cfg(any(
    feature = "sys-snes",
    feature = "sys-nds",
    feature = "sys-gba",
    feature = "sys-gb",
    feature = "sys-pce",
    feature = "sys-pc88",
    feature = "sys-pc98"
))]
use wasmulator_core_api::MemoryBlockStorage;
use wasmulator_core_api::{FrameContext, InputFrame, Machine, NullAudioSink, SystemId};

use crate::cli::{
    collect_all_media_slots, parse_firmware_specs, resolve_bool_override,
    resolve_gb_color_correction, resolve_saturn_pad_mode, resolve_sega32x_pad_mode,
    resolve_system_id, BenchArgs,
};
use crate::error::CliError;
#[cfg(any(
    feature = "sys-snes",
    feature = "sys-nds",
    feature = "sys-gba",
    feature = "sys-gb",
    feature = "sys-pce",
    feature = "sys-pc88",
    feature = "sys-pc98"
))]
use crate::factory::normalize_firmware_slot_id;
#[cfg(any(
    feature = "sys-snes",
    feature = "sys-nds",
    feature = "sys-gba",
    feature = "sys-gb",
    feature = "sys-pce"
))]
use crate::factory::open_growable_save_storage;
use crate::factory::{
    amiga_media_slots, atari_media_slots, c64_media_slots, coleco_media_slots, cps_media_slots,
    dc_media_slots, dos_media_slots, flush_amiga_persistent_media, flush_c64_persistent_media,
    flush_dos_persistent_media, flush_fmtowns_persistent_media, flush_x68k_persistent_save,
    fmtowns_media_slots, lynx_media_slots, mcd_media_slots, md_media_slots, mount_launch_assets,
    n64_media_slots, neogeo_media_slots, ngp_media_slots, psp_media_slots, psx_media_slots,
    saturn_media_slots, sega32x_media_slots, sms_media_slots, vb_media_slots, ws_media_slots,
    MachineFactory, MachineLaunchConfig,
};
#[cfg(feature = "sys-gb")]
use crate::factory::{build_gb_bench_smoke_rom, gb_media_slots};
#[cfg(feature = "sys-gba")]
use crate::factory::{build_gba_bench_smoke_rom, gba_media_slots};
#[cfg(feature = "sys-nds")]
use crate::factory::{build_nds_bench_smoke_rom, nds_media_slots};
#[cfg(feature = "sys-pc98")]
use crate::factory::{build_pc98_bench_smoke_fdi, pc98_media_slots};
#[cfg(feature = "sys-pce")]
use crate::factory::{build_pce_bench_smoke_rom, pce_media_slots};
#[cfg(feature = "sys-snes")]
use crate::factory::{build_snes_bench_smoke_rom, snes_media_slots};
use crate::media_io::hash_framebuffer;
use crate::run::{allocate_framebuffer, allocate_gpu_command_buffer};

/// Structured benchmark output schema compatible with `.github/workflows/ci.yml`'s
/// realtime throughput and regression gates.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchReport {
    pub system: String,
    pub media: String,
    pub frames: u64,
    pub warmup_frames: u64,
    pub native_fps: f64,
    pub total_ms: f64,
    pub fps: f64,
    pub realtime_multiplier: f64,
    pub avg_frame_ms: f64,
    pub min_frame_ms: f64,
    pub p50_frame_ms: f64,
    pub p95_frame_ms: f64,
    pub p99_frame_ms: f64,
    pub max_frame_ms: f64,
    pub final_frame_hash: String,
}

/// Computes percentile `p` in `[0.0, 100.0]` over a sorted ascending slice.
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((p / 100.0) * (sorted.len().saturating_sub(1) as f64)).ceil() as usize)
        .min(sorted.len() - 1);
    sorted[idx]
}

/// Resolves whether `wasmulator bench` enables Stage 2B Cranelift native JIT for `system`.
///
/// Honors explicit `--no-native-jit` override to benchmark Stage 1 IR across all JIT-capable
/// systems (PSP, N64, Dreamcast, Saturn, 32X, DOS, and FM Towns) while preserving default
/// auto-enable behavior when neither `--no-native-jit` nor a `--*-wasm-jit` override is specified.
pub(crate) fn resolve_bench_native_jit(system: SystemId, args: &BenchArgs) -> bool {
    if args.no_native_jit {
        return false;
    }
    args.native_jit
        || (system == SystemId::N64
            && !args.n64_wasm_jit
            && cfg!(feature = "native-jit")
            && wasmulator_native_engine::native_jit_supported())
        || (system == SystemId::Dc
            && !args.dc_wasm_jit
            && cfg!(feature = "native-jit")
            && wasmulator_native_engine::native_jit_supported())
        || (system == SystemId::Saturn
            && !args.saturn_wasm_jit
            && cfg!(feature = "native-jit")
            && wasmulator_native_engine::native_jit_supported())
        || (system == SystemId::Sega32x
            && !args.sega32x_wasm_jit
            && cfg!(feature = "native-jit")
            && wasmulator_native_engine::native_jit_supported())
        || (system == SystemId::Dos
            && !args.dos_wasm_jit
            && cfg!(feature = "native-jit")
            && wasmulator_native_engine::native_jit_supported())
        || (system == SystemId::FmTowns
            && !args.fmtowns_wasm_jit
            && cfg!(feature = "native-jit")
            && wasmulator_native_engine::native_jit_supported())
}

/// Executes `wasmulator bench` using the provided [`MachineFactory`].
pub fn execute_bench(
    args: &BenchArgs,
    factory: &dyn MachineFactory,
) -> Result<BenchReport, CliError> {
    let system = resolve_system_id(
        args.system.as_deref(),
        &args.media,
        &[
            args.cart_b.as_ref(),
            args.floppy_a.as_ref(),
            args.floppy_b.as_ref(),
            args.hdd.as_ref(),
            args.cassette.as_ref(),
        ],
    )?;
    let (media_path, mut extra_media_slots) = collect_all_media_slots(
        system,
        &args.media,
        args.save.as_ref(),
        args.cart_b.as_ref(),
        args.floppy_a.as_ref(),
        args.floppy_b.as_ref(),
        args.cassette.as_ref(),
    )?;
    if let Some(mc0) = args.mc0.as_ref() {
        if extra_media_slots.iter().any(|&(s, _)| s == 1) {
            return Err(CliError::InvalidArgument(format!(
                "media slot 1 specified multiple times (conflict with --mc0 '{}')",
                mc0.display()
            )));
        }
        extra_media_slots.push((1, mc0.clone()));
    }
    if let Some(mc1) = args.mc1.as_ref() {
        if extra_media_slots.iter().any(|&(s, _)| s == 2) {
            return Err(CliError::InvalidArgument(format!(
                "media slot 2 specified multiple times (conflict with --mc1 '{}')",
                mc1.display()
            )));
        }
        extra_media_slots.push((2, mc1.clone()));
    }
    if let Some(hdd) = args.hdd.as_ref() {
        let hdd_slot = match system {
            SystemId::X68k | SystemId::Pc98 | SystemId::Dos => 2,
            SystemId::FmTowns => 3,
            SystemId::Amiga => 4,
            _ => {
                return Err(CliError::InvalidArgument(format!(
                    "--hdd '{}' is only supported for '--system x68k', '--system pc98', '--system dos', '--system fmtowns', or '--system amiga'",
                    hdd.display()
                )));
            }
        };
        if extra_media_slots.iter().any(|&(s, _)| s == hdd_slot) {
            return Err(CliError::InvalidArgument(format!(
                "media slot {hdd_slot} specified multiple times (conflict with --hdd '{}')",
                hdd.display()
            )));
        }
        extra_media_slots.push((hdd_slot, hdd.clone()));
    }
    let config = MachineLaunchConfig {
        system,
        media_path,
        extra_media_slots,
        bios_slots: parse_firmware_specs(&args.bios, &args.firmware),
        profile: if system == SystemId::Pc98 {
            args.pc98_profile.clone().or_else(|| args.profile.clone())
        } else {
            args.profile.clone()
        },
        region: args.region.clone(),
        mapper: args.mapper.clone(),
        msx_audio: args.msx_audio,
        moonsound: args.moonsound,
        snes_pseudo_hires: args.snes_pseudo_hires,
        snes_deinterlace: args.snes_deinterlace.clone(),
        snes_mouse_port: args.snes_mouse_port,
        nds_3d_scale: args.nds_3d_scale,
        nds_lcd_correction: args.nds_lcd_correction,
        psp_3d_scale: args.psp_3d_scale,
        psp_wasm_jit: args.psp_wasm_jit,
        native_jit: resolve_bench_native_jit(system, args),
        psp_lcd_correction: args.psp_lcd_correction,
        gba_lcd_color_correction: args.gba_lcd_color_correction,
        gb_palette: args.gb_palette.clone(),
        gb_color_correction: resolve_gb_color_correction(
            args.gb_color_correction,
            args.no_gb_color_correction,
        ),
        psx_scale: args.psx_scale,
        psx_pgxp: resolve_bool_override(args.psx_pgxp, args.no_psx_pgxp),
        psx_dither: resolve_bool_override(args.psx_dither, args.no_psx_dither),
        psx_controller: args.psx_controller.clone(),
        pce_color_space: args.pce_color_space.clone(),
        pce_sprite_limit: resolve_bool_override(args.pce_sprite_limit, args.no_pce_sprite_limit),
        pce_pad_mode: args.pce_pad_mode.clone(),
        pce_turbo_i: args.pce_turbo_i,
        pce_turbo_ii: args.pce_turbo_ii,
        pc88_mode: args.pc88_mode.clone(),
        pc88_scanlines: args.pc88_scanlines,
        pc88_disk_index: args.pc88_disk_index,
        pc88_disk2_index: args.pc88_disk2_index,
        md_pad_mode: args.md_pad_mode.clone(),
        md_deinterlace: args.md_deinterlace.clone(),
        md_composite_blend: args.md_composite_blend,
        md_sprite_limit: resolve_bool_override(args.md_sprite_limit, args.no_md_sprite_limit),
        md_ym2612_ladder: resolve_bool_override(args.md_ym2612_ladder, args.no_md_ym2612_ladder),
        sms_fm_mode: args.sms_fm_mode.clone(),
        sms_sprite_limit: resolve_bool_override(args.sms_sprite_limit, args.no_sms_sprite_limit),
        sms_gg_lcd_cc: resolve_bool_override(args.sms_gg_lcd_cc, args.no_sms_gg_lcd_cc),
        x68k_ram_mb: args.x68k_ram_mb,
        x68k_text: resolve_bool_override(args.x68k_text, args.no_x68k_text),
        x68k_gvram: resolve_bool_override(args.x68k_gvram, args.no_x68k_gvram),
        x68k_sprites: resolve_bool_override(args.x68k_sprites, args.no_x68k_sprites),
        x68k_bg: resolve_bool_override(args.x68k_bg, args.no_x68k_bg),
        x68k_extended_sprites: args.x68k_extended_sprites,
        x68k_save_path: if system == SystemId::X68k {
            args.save.clone()
        } else {
            None
        },
        pc98_sound: args.pc98_sound.clone(),
        pc98_scanlines: args.pc98_scanlines,
        pc98_disk_index: args.pc98_disk_index,
        pc98_disk2_index: args.pc98_disk2_index,
        n64_scale: args.n64_scale,
        n64_rsp_mode: args.n64_rsp.clone(),
        n64_rdp_mode: args.n64_rdp.clone(),
        n64_expansion_pak: resolve_bool_override(args.n64_expansion_pak, args.no_n64_expansion_pak),
        n64_vi_aa_divot: resolve_bool_override(args.n64_vi_aa_divot, args.no_n64_vi_aa_divot),
        n64_vi_gamma: resolve_bool_override(args.n64_vi_gamma, args.no_n64_vi_gamma),
        n64_widescreen: args.n64_widescreen,
        n64_pak: args.n64_pak.clone(),
        n64_wasm_jit: args.n64_wasm_jit,
        dc_scale: args.dc_scale,
        dc_cable: args.dc_cable.clone(),
        dc_oit: resolve_bool_override(args.dc_oit, args.no_dc_oit),
        dc_modifier_volumes: resolve_bool_override(
            args.dc_modifier_volumes,
            args.no_dc_modifier_volumes,
        ),
        dc_widescreen: args.dc_widescreen,
        dc_show_vmu_lcd: resolve_bool_override(args.dc_vmu_lcd, args.no_dc_vmu_lcd),
        dc_maple: args.dc_maple.clone(),
        dc_wasm_jit: args.dc_wasm_jit,
        saturn_scale: args.saturn_scale,
        saturn_mesh_smooth: resolve_bool_override(
            args.saturn_mesh_smooth,
            args.no_saturn_mesh_smooth,
        ),
        saturn_deinterlace_bob: resolve_bool_override(
            args.saturn_deinterlace_bob,
            args.no_saturn_deinterlace_bob,
        ),
        saturn_cart_slot: args.saturn_cart.clone(),
        saturn_pad_mode: resolve_saturn_pad_mode(args.saturn_3d_pad, args.no_saturn_3d_pad),
        saturn_wasm_jit: args.saturn_wasm_jit,
        sega32x_pad_mode: resolve_sega32x_pad_mode(
            args.sega32x_six_button,
            args.no_sega32x_six_button,
        ),
        sega32x_composite_blend: resolve_bool_override(
            args.sega32x_composite,
            args.no_sega32x_composite,
        ),
        sega32x_wasm_jit: args.sega32x_wasm_jit,
        neogeo_mode: args.neogeo_mode.clone(),
        neogeo_crop_overscan: resolve_bool_override(
            args.neogeo_crop_overscan,
            args.no_neogeo_crop_overscan,
        ),
        neogeo_sprite_limit: resolve_bool_override(
            args.neogeo_sprite_limit,
            args.no_neogeo_sprite_limit,
        ),
        neogeo_bios_mode: args.neogeo_bios_mode.clone(),
        neogeo_dip_switches: args.neogeo_dip,
        cps_board: args.cps_board.clone(),
        cps_rotation: args.cps_rotation.clone(),
        cps_tate_rotate_controls: resolve_bool_override(
            args.cps_tate_rotate_controls,
            args.no_cps_tate_rotate_controls,
        ),
        cps_players: args.cps_players,
        cps_qsound_echo: resolve_bool_override(args.cps_qsound_echo, args.no_cps_qsound_echo),
        cps_dips: args.cps_dips.clone(),
        ws_orientation: args.ws_orientation.clone(),
        ws_auto_rotate_controls: resolve_bool_override(
            args.ws_auto_rotate_controls,
            args.no_ws_auto_rotate_controls,
        ),
        ws_lcd_color_correction: resolve_bool_override(
            args.ws_lcd_color_correction,
            args.no_ws_lcd_color_correction,
        ),
        ws_lcd_persistence: resolve_bool_override(
            args.ws_lcd_persistence,
            args.no_ws_lcd_persistence,
        ),
        ws_mono_palette: args.ws_mono_palette.clone(),
        ngp_language: args.ngp_language.clone(),
        ngp_lcd_color_correction: resolve_bool_override(
            args.ngp_lcd_color_correction,
            args.no_ngp_lcd_color_correction,
        ),
        ngp_mono_palette: args.ngp_mono_palette.clone(),
        ngp_bios_mode: args.ngp_bios_mode.clone(),
        vb_stereo_mode: args.vb_stereo_mode.clone(),
        vb_eye_select: args.vb_eye_select.clone(),
        vb_anaglyph_ghosting: args.vb_anaglyph_ghosting,
        vb_parallax_scale: args.vb_parallax_scale,
        dos_ram_mb: args.dos_ram_mb,
        dos_cga_composite: resolve_bool_override(args.dos_cga_composite, args.no_dos_cga_composite),
        dos_wasm_jit: args.dos_wasm_jit,
        dos_save_path: if system == SystemId::Dos {
            args.save.clone()
        } else {
            None
        },
        fmtowns_ram_mb: args.fmtowns_ram_mb,
        fmtowns_scanlines: args.fmtowns_scanlines.clone(),
        fmtowns_wasm_jit: args.fmtowns_wasm_jit,
        fmtowns_save_path: if system == SystemId::FmTowns {
            args.save.clone()
        } else {
            None
        },
        mcd_pad_mode: args.mcd_pad_mode.clone(),
        mcd_deinterlace: args.mcd_deinterlace.clone(),
        mcd_composite_blend: resolve_bool_override(
            args.mcd_composite_blend,
            args.no_mcd_composite_blend,
        ),
        mcd_bram_cart: resolve_bool_override(args.mcd_bram_cart, args.no_mcd_bram_cart),
        c64_sid_model: args.c64_sid_model.clone(),
        c64_digi_boost: resolve_bool_override(args.c64_digi_boost, args.no_c64_digi_boost),
        c64_show_borders: resolve_bool_override(args.c64_show_borders, args.no_c64_show_borders),
        c64_joy_swap: resolve_bool_override(args.c64_joy_swap, args.no_c64_joy_swap),
        c64_mouse_1351: resolve_bool_override(args.c64_mouse_1351, args.no_c64_mouse_1351),
        c64_true_drive_1541: resolve_bool_override(
            args.c64_true_drive_1541,
            args.no_c64_true_drive_1541,
        ),
        amiga_chip_ram_kb: args.amiga_chip_ram_kb,
        amiga_slow_ram_kb: args.amiga_slow_ram_kb,
        amiga_fast_ram_mb: args.amiga_fast_ram_mb,
        amiga_deinterlace: args.amiga_deinterlace.clone(),
        amiga_audio_filter: args.amiga_audio_filter.clone(),
        amiga_stereo_sep: args.amiga_stereo_sep,
        amiga_floppy_turbo: resolve_bool_override(
            args.amiga_floppy_turbo,
            args.no_amiga_floppy_turbo,
        ),
        amiga_cd32_pad: resolve_bool_override(args.amiga_cd32_pad, args.no_amiga_cd32_pad),
        amiga_save_path: if system == SystemId::Amiga {
            args.save.clone()
        } else {
            None
        },
        coleco_sgm: resolve_bool_override(args.coleco_sgm, args.no_coleco_sgm),
        coleco_sprite_limit: resolve_bool_override(
            args.coleco_sprite_limit,
            args.no_coleco_sprite_limit,
        ),
        coleco_overscan_border: resolve_bool_override(
            args.coleco_overscan_border,
            args.no_coleco_overscan_border,
        ),
        coleco_bios_mode: args.coleco_bios_mode.clone(),
        coleco_controller: args.coleco_controller.clone(),
        atari_model: args.atari_model.clone(),
        atari_phosphor_blend: resolve_bool_override(
            args.atari_phosphor_blend,
            args.no_atari_phosphor_blend,
        ),
        atari_artifact_colors: resolve_bool_override(
            args.atari_artifact_colors,
            args.no_atari_artifact_colors,
        ),
        atari_controller: args.atari_controller.clone(),
        atari_pokey: args.atari_pokey.clone(),
        atari_hsc: resolve_bool_override(args.atari_hsc, args.no_atari_hsc),
        lynx_model: args.lynx_model.clone(),
        lynx_orientation: args.lynx_orientation.clone(),
        lynx_auto_rotate_controls: resolve_bool_override(
            args.lynx_auto_rotate_controls,
            args.no_lynx_auto_rotate_controls,
        ),
        lynx_lcd_color_correction: resolve_bool_override(
            args.lynx_lcd_color_correction,
            args.no_lynx_lcd_color_correction,
        ),
        lynx_lcd_grid: resolve_bool_override(args.lynx_lcd_grid, args.no_lynx_lcd_grid),
        lynx_bios_mode: args.lynx_bios_mode.clone(),
        smoke_case: None,
        writable_file_backing: !matches!(
            system,
            SystemId::Pc98 | SystemId::Dos | SystemId::FmTowns | SystemId::C64 | SystemId::Amiga
        ),
    };
    let mut machine = factory.create(&config)?;

    // Support `wasmulator bench --system snes` and `wasmulator bench --system nds` without
    // requiring an external ROM path by mounting clean-room synthetic homebrew smoke ROMs.
    #[cfg(feature = "sys-snes")]
    let use_snes_smoke = system == SystemId::Snes
        && config.media_path.is_none()
        && !config
            .extra_media_slots
            .iter()
            .any(|&(slot, _)| slot == snes_media_slots::CARTRIDGE);
    #[cfg(not(feature = "sys-snes"))]
    let use_snes_smoke = false;

    #[cfg(feature = "sys-nds")]
    let use_nds_smoke = system == SystemId::Nds
        && config.media_path.is_none()
        && !config
            .extra_media_slots
            .iter()
            .any(|&(slot, _)| slot == nds_media_slots::GAME_CARD);
    #[cfg(not(feature = "sys-nds"))]
    let use_nds_smoke = false;

    #[cfg(feature = "sys-gba")]
    let use_gba_smoke = system == SystemId::Gba
        && config.media_path.is_none()
        && !config
            .extra_media_slots
            .iter()
            .any(|&(slot, _)| slot == gba_media_slots::CARTRIDGE);
    #[cfg(not(feature = "sys-gba"))]
    let use_gba_smoke = false;

    #[cfg(feature = "sys-gb")]
    let use_gb_smoke = system == SystemId::Gb
        && config.media_path.is_none()
        && !config
            .extra_media_slots
            .iter()
            .any(|&(slot, _)| slot == gb_media_slots::CARTRIDGE);
    #[cfg(not(feature = "sys-gb"))]
    let use_gb_smoke = false;

    #[cfg(feature = "sys-pce")]
    let use_pce_smoke = system == SystemId::Pce
        && config.media_path.is_none()
        && config.bios_slots.is_empty()
        && !config.extra_media_slots.iter().any(|&(slot, _)| {
            slot == pce_media_slots::HUCARD || slot == pce_media_slots::CDROM_DISC
        });
    #[cfg(not(feature = "sys-pce"))]
    let use_pce_smoke = false;

    #[cfg(feature = "sys-pc88")]
    let use_pc88_smoke = system == SystemId::Pc88
        && config.media_path.is_none()
        && config.extra_media_slots.is_empty();
    #[cfg(not(feature = "sys-pc88"))]
    let use_pc88_smoke = false;

    #[cfg(feature = "sys-pc98")]
    let use_pc98_smoke = system == SystemId::Pc98
        && config.media_path.is_none()
        && config.extra_media_slots.is_empty();
    #[cfg(not(feature = "sys-pc98"))]
    let use_pc98_smoke = false;

    let media_label = if use_snes_smoke {
        #[cfg(feature = "sys-snes")]
        {
            for (raw_slot_id, path) in &config.bios_slots {
                let slot_id = normalize_firmware_slot_id(config.system, raw_slot_id, path);
                let data = fs::read(path)?;
                machine.mount_firmware(&slot_id, data)?;
            }
            machine.mount_media(
                snes_media_slots::CARTRIDGE,
                Box::new(MemoryBlockStorage::new_read_only(
                    build_snes_bench_smoke_rom(),
                )),
            )?;
            for (slot_id, path) in &config.extra_media_slots {
                if *slot_id == snes_media_slots::BATTERY_SRAM {
                    let store = open_growable_save_storage(path, config.writable_file_backing)?;
                    machine.mount_media(*slot_id, store)?;
                }
            }
            String::from("snes-synthetic-smoke.sfc")
        }
        #[cfg(not(feature = "sys-snes"))]
        {
            unreachable!()
        }
    } else if use_nds_smoke {
        #[cfg(feature = "sys-nds")]
        {
            for (raw_slot_id, path) in &config.bios_slots {
                let slot_id = normalize_firmware_slot_id(config.system, raw_slot_id, path);
                let data = fs::read(path)?;
                machine.mount_firmware(&slot_id, data)?;
            }
            machine.mount_media(
                nds_media_slots::GAME_CARD,
                Box::new(MemoryBlockStorage::new_read_only(
                    build_nds_bench_smoke_rom(),
                )),
            )?;
            for (slot_id, path) in &config.extra_media_slots {
                if *slot_id == nds_media_slots::SAVE_BACKUP {
                    let store = open_growable_save_storage(path, config.writable_file_backing)?;
                    machine.mount_media(*slot_id, store)?;
                }
            }
            String::from("nds-synthetic-smoke.nds")
        }
        #[cfg(not(feature = "sys-nds"))]
        {
            unreachable!()
        }
    } else if use_gba_smoke {
        #[cfg(feature = "sys-gba")]
        {
            for (raw_slot_id, path) in &config.bios_slots {
                let slot_id = normalize_firmware_slot_id(config.system, raw_slot_id, path);
                let data = fs::read(path)?;
                machine.mount_firmware(&slot_id, data)?;
            }
            machine.mount_media(
                gba_media_slots::CARTRIDGE,
                Box::new(MemoryBlockStorage::new_read_only(
                    build_gba_bench_smoke_rom(),
                )),
            )?;
            for (slot_id, path) in &config.extra_media_slots {
                if *slot_id == gba_media_slots::SAVE {
                    let store = open_growable_save_storage(path, config.writable_file_backing)?;
                    machine.mount_media(*slot_id, store)?;
                }
            }
            String::from("gba-synthetic-smoke.gba")
        }
        #[cfg(not(feature = "sys-gba"))]
        {
            unreachable!()
        }
    } else if use_gb_smoke {
        #[cfg(feature = "sys-gb")]
        {
            for (raw_slot_id, path) in &config.bios_slots {
                let slot_id = normalize_firmware_slot_id(config.system, raw_slot_id, path);
                let data = fs::read(path)?;
                machine.mount_firmware(&slot_id, data)?;
            }
            machine.mount_media(
                gb_media_slots::CARTRIDGE,
                Box::new(MemoryBlockStorage::new_read_only(build_gb_bench_smoke_rom())),
            )?;
            for (slot_id, path) in &config.extra_media_slots {
                if *slot_id == gb_media_slots::SAVE_RAM {
                    let store = open_growable_save_storage(path, config.writable_file_backing)?;
                    machine.mount_media(*slot_id, store)?;
                }
            }
            String::from("gb-synthetic-smoke.gb")
        }
        #[cfg(not(feature = "sys-gb"))]
        {
            unreachable!()
        }
    } else if use_pce_smoke {
        #[cfg(feature = "sys-pce")]
        {
            for (raw_slot_id, path) in &config.bios_slots {
                let slot_id = normalize_firmware_slot_id(config.system, raw_slot_id, path);
                let data = fs::read(path)?;
                machine.mount_firmware(&slot_id, data)?;
            }
            machine.mount_media(
                pce_media_slots::HUCARD,
                Box::new(MemoryBlockStorage::new_read_only(
                    build_pce_bench_smoke_rom(),
                )),
            )?;
            for (slot_id, path) in &config.extra_media_slots {
                if *slot_id == pce_media_slots::BRAM {
                    let store = open_growable_save_storage(path, config.writable_file_backing)?;
                    machine.mount_media(*slot_id, store)?;
                }
            }
            String::from("pce-synthetic-smoke.pce")
        }
        #[cfg(not(feature = "sys-pce"))]
        {
            unreachable!()
        }
    } else if use_pc88_smoke {
        #[cfg(feature = "sys-pc88")]
        {
            for (raw_slot_id, path) in &config.bios_slots {
                let slot_id = normalize_firmware_slot_id(config.system, raw_slot_id, path);
                let data = fs::read(path)?;
                machine.mount_firmware(&slot_id, data)?;
            }
            machine.mount_media(
                wasmulator_pc88::media_slots::DRIVE_1,
                Box::new(MemoryBlockStorage::new_writable(
                    wasmulator_pc88::build_synthetic_smoke_d88(),
                )),
            )?;
            machine.reset(wasmulator_core_api::ResetKind::Hard);
            String::from("pc88-synthetic-smoke.d88")
        }
        #[cfg(not(feature = "sys-pc88"))]
        {
            unreachable!()
        }
    } else if use_pc98_smoke {
        #[cfg(feature = "sys-pc98")]
        {
            for (raw_slot_id, path) in &config.bios_slots {
                let slot_id = normalize_firmware_slot_id(config.system, raw_slot_id, path);
                let data = fs::read(path)?;
                machine.mount_firmware(&slot_id, data)?;
            }
            machine.mount_media(
                pc98_media_slots::FDD0,
                Box::new(MemoryBlockStorage::new_writable(
                    build_pc98_bench_smoke_fdi(),
                )),
            )?;
            machine.reset(wasmulator_core_api::ResetKind::Hard);
            String::from("pc98-synthetic-smoke.fdi")
        }
        #[cfg(not(feature = "sys-pc98"))]
        {
            unreachable!()
        }
    } else {
        mount_launch_assets(&mut *machine, &config)?;
        if system == SystemId::Psp
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == psp_media_slots::UMD_DISC)
        {
            String::from("psp-synthetic-smoke.elf")
        } else if system == SystemId::Psx
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == psx_media_slots::DISC)
        {
            String::from("psx-synthetic-smoke.psexe")
        } else if system == SystemId::Pc88
            && config.media_path.is_none()
            && config.extra_media_slots.is_empty()
        {
            String::from("pc88-synthetic-smoke.d88")
        } else if system == SystemId::Md
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == md_media_slots::CARTRIDGE)
        {
            String::from("md-synthetic-smoke.md")
        } else if system == SystemId::Sms
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == sms_media_slots::CARTRIDGE)
        {
            let is_gg = config.profile.as_deref().is_some_and(|p| {
                p.eq_ignore_ascii_case("game-gear") || p.eq_ignore_ascii_case("gg")
            });
            if is_gg {
                String::from("gg-synthetic-smoke.gg")
            } else {
                String::from("sms-synthetic-smoke.sms")
            }
        } else if system == SystemId::X68k
            && config.media_path.is_none()
            && config.extra_media_slots.is_empty()
        {
            String::from("x68k-hle-standby")
        } else if system == SystemId::N64
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == n64_media_slots::CARTRIDGE)
        {
            String::from("n64-synthetic-smoke.z64")
        } else if system == SystemId::Dc
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == dc_media_slots::DISC)
        {
            String::from("dc-synthetic-smoke.bin")
        } else if system == SystemId::Saturn
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == saturn_media_slots::DISC)
        {
            String::from("saturn-synthetic-smoke.bin")
        } else if system == SystemId::Sega32x
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == sega32x_media_slots::CARTRIDGE)
        {
            String::from("32x-synthetic-smoke.32x")
        } else if system == SystemId::NeoGeo
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == neogeo_media_slots::CART)
        {
            String::from("neogeo-synthetic-smoke.neo")
        } else if system == SystemId::Cps
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == cps_media_slots::ROMSET)
        {
            String::from("cps-synthetic-smoke.cps")
        } else if system == SystemId::Ws
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == ws_media_slots::CART)
        {
            String::from("ws-synthetic-smoke.wsc")
        } else if system == SystemId::Ngp
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == ngp_media_slots::CART)
        {
            String::from("ngp-synthetic-smoke.ngc")
        } else if system == SystemId::Vb
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == vb_media_slots::CART)
        {
            String::from("vb-synthetic-smoke.vb")
        } else if system == SystemId::Dos
            && config.media_path.is_none()
            && !config.extra_media_slots.iter().any(|&(slot, _)| {
                matches!(
                    slot,
                    dos_media_slots::FDD_A
                        | dos_media_slots::HDD_C
                        | dos_media_slots::CDROM
                        | dos_media_slots::EXEC
                )
            })
        {
            String::from("dos-synthetic-smoke.com")
        } else if system == SystemId::FmTowns
            && config.media_path.is_none()
            && !config.extra_media_slots.iter().any(|&(slot, _)| {
                matches!(
                    slot,
                    fmtowns_media_slots::CDROM
                        | fmtowns_media_slots::FDD0
                        | fmtowns_media_slots::HDD0
                )
            })
        {
            String::from("fmtowns-synthetic-smoke.iso")
        } else if system == SystemId::Mcd
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == mcd_media_slots::DISC)
        {
            String::from("mcd-synthetic-smoke.cue")
        } else if system == SystemId::C64
            && config.media_path.is_none()
            && !config.extra_media_slots.iter().any(|&(slot, _)| {
                matches!(
                    slot,
                    c64_media_slots::CARTRIDGE
                        | c64_media_slots::DISK8
                        | c64_media_slots::TAPE
                        | c64_media_slots::PRG
                        | c64_media_slots::EASYFLASH
                )
            })
        {
            String::from("c64-synthetic-smoke.prg")
        } else if system == SystemId::Amiga
            && config.media_path.is_none()
            && !config.extra_media_slots.iter().any(|&(slot, _)| {
                matches!(
                    slot,
                    amiga_media_slots::DF0..=amiga_media_slots::DF3 | amiga_media_slots::HDF0
                )
            })
        {
            String::from("amiga-synthetic-smoke.adf")
        } else if system == SystemId::Coleco
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == coleco_media_slots::CARTRIDGE)
        {
            String::from("coleco-synthetic-smoke.col")
        } else if system == SystemId::Atari
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == atari_media_slots::CARTRIDGE)
        {
            if config
                .atari_model
                .as_deref()
                .or(config.profile.as_deref())
                .is_some_and(|p| p.contains("7800"))
            {
                String::from("atari7800-synthetic-smoke.a78")
            } else {
                String::from("atari2600-synthetic-smoke.a26")
            }
        } else if system == SystemId::Lynx
            && config.media_path.is_none()
            && !config
                .extra_media_slots
                .iter()
                .any(|&(slot, _)| slot == lynx_media_slots::CART)
        {
            String::from("lynx-synthetic-smoke.lnx")
        } else {
            config.media_display_label()
        }
    };

    let report = bench_machine(&mut *machine, &media_label, args.frames, args.warmup)?;
    flush_x68k_persistent_save(&mut *machine, &config)?;
    flush_dos_persistent_media(&mut *machine, &config)?;
    flush_fmtowns_persistent_media(&mut *machine, &config)?;
    flush_c64_persistent_media(&mut *machine, &config)?;
    flush_amiga_persistent_media(&mut *machine, &config)?;
    machine.flush_persistent_storage()?;

    if let Some(json_path) = &args.json_out {
        if let Some(parent) = json_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let pretty = serde_json::to_string_pretty(&report)?;
        fs::write(json_path, format!("{pretty}\n"))?;
    }

    Ok(report)
}

/// Benchmarks an initialized [`Machine`] for `warmup` unmeasured + `frames` measured frames.
pub fn bench_machine(
    machine: &mut dyn Machine,
    media_label: &str,
    frames: u64,
    warmup: u64,
) -> Result<BenchReport, CliError> {
    if frames == 0 {
        return Err(CliError::InvalidArgument(String::from(
            "--frames must be greater than 0",
        )));
    }
    let desc = machine.descriptor();
    let mut fb = allocate_framebuffer(desc);
    let mut gpu_cmds = allocate_gpu_command_buffer(desc);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    for _ in 0..warmup {
        fb.begin_frame();
        if let Some(gpu) = gpu_cmds.as_mut() {
            gpu.clear();
        }
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(true);
        if let Some(gpu) = gpu_cmds.as_mut() {
            ctx = ctx.with_gpu_commands(gpu);
        }
        machine.run_frame(&mut ctx)?;
    }

    let mut samples_ms = Vec::with_capacity(frames as usize);
    let start_total = Instant::now();
    for _ in 0..frames {
        let t0 = Instant::now();
        fb.begin_frame();
        if let Some(gpu) = gpu_cmds.as_mut() {
            gpu.clear();
        }
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(true);
        if let Some(gpu) = gpu_cmds.as_mut() {
            ctx = ctx.with_gpu_commands(gpu);
        }
        machine.run_frame(&mut ctx)?;
        samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let total_elapsed = start_total.elapsed();
    let total_secs = total_elapsed.as_secs_f64().max(1e-9);
    let total_ms = total_secs * 1000.0;

    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let avg_frame_ms = total_ms / (frames as f64);
    let fps = (frames as f64) / total_secs;
    let native_fps = desc.native_fps();
    let realtime_multiplier = fps / native_fps;
    let final_hash = hash_framebuffer(&fb).unwrap_or(0);

    Ok(BenchReport {
        system: desc.id.as_str().to_string(),
        media: media_label.to_string(),
        frames,
        warmup_frames: warmup,
        native_fps,
        total_ms,
        fps,
        realtime_multiplier,
        avg_frame_ms,
        min_frame_ms: samples_ms.first().copied().unwrap_or(0.0),
        p50_frame_ms: percentile_sorted(&samples_ms, 50.0),
        p95_frame_ms: percentile_sorted(&samples_ms, 95.0),
        p99_frame_ms: percentile_sorted(&samples_ms, 99.0),
        max_frame_ms: samples_ms.last().copied().unwrap_or(0.0),
        final_frame_hash: format!("{final_hash:016x}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(
        feature = "sys-snes",
        feature = "sys-nds",
        feature = "sys-psp",
        feature = "sys-gba",
        feature = "sys-gb",
        feature = "sys-psx",
        feature = "sys-pce",
        feature = "sys-pc88",
        feature = "sys-md",
        feature = "sys-sms",
        feature = "sys-x68k",
        feature = "sys-pc98",
        feature = "sys-n64",
        feature = "sys-dc",
        feature = "sys-saturn",
        feature = "sys-32x",
        feature = "sys-neogeo",
        feature = "sys-cps",
        feature = "sys-ws",
        feature = "sys-ngp",
        feature = "sys-vb",
        feature = "sys-dos",
        feature = "sys-fmtowns",
        feature = "sys-mcd",
        feature = "sys-c64",
        feature = "sys-amiga",
        feature = "sys-coleco",
        feature = "sys-atari",
        feature = "sys-lynx"
    ))]
    use crate::factory::DefaultMachineFactory;
    use crate::mock::MockMachine;

    #[test]
    fn bench_machine_produces_ci_compatible_json() {
        let mut machine = MockMachine::new();
        let report = bench_machine(&mut machine, "mock.nes", 30, 5).unwrap();
        assert_eq!(report.system, "nes");
        assert_eq!(report.frames, 30);
        assert_eq!(report.warmup_frames, 5);
        assert!(report.fps > 0.0);
        assert!(report.avg_frame_ms > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert!(report.p95_frame_ms >= report.p50_frame_ms);
        assert!(report.p99_frame_ms >= report.p95_frame_ms);

        // Verify JSON keys expected by `.github/workflows/ci.yml`.
        let json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
        assert!(json.get("fps").and_then(|v| v.as_f64()).is_some());
        assert!(json.get("avg_frame_ms").and_then(|v| v.as_f64()).is_some());
        assert!(json
            .get("realtime_multiplier")
            .and_then(|v| v.as_f64())
            .is_some());
        assert!(json.get("p95_frame_ms").and_then(|v| v.as_f64()).is_some());
        assert!(json.get("p99_frame_ms").and_then(|v| v.as_f64()).is_some());
        assert_eq!(json.get("frames").and_then(|v| v.as_u64()), Some(30));
    }

    #[cfg(feature = "sys-snes")]
    #[test]
    fn execute_bench_snes_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("snes")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "snes");
        assert_eq!(report.media, "snes-synthetic-smoke.sfc");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-nds")]
    #[test]
    fn execute_bench_nds_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("nds")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "nds");
        assert_eq!(report.media, "nds-synthetic-smoke.nds");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-psp")]
    #[test]
    fn execute_bench_psp_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("psp")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "psp");
        assert_eq!(report.media, "psp-synthetic-smoke.elf");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-gba")]
    #[test]
    fn execute_bench_gba_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("gba")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "gba");
        assert_eq!(report.media, "gba-synthetic-smoke.gba");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-gb")]
    #[test]
    fn execute_bench_gb_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("gb")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "gb");
        assert_eq!(report.media, "gb-synthetic-smoke.gb");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-psx")]
    #[test]
    fn execute_bench_psx_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("psx")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "psx");
        assert_eq!(report.media, "psx-synthetic-smoke.psexe");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-pce")]
    #[test]
    fn execute_bench_pce_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("pce")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "pce");
        assert_eq!(report.media, "pce-synthetic-smoke.pce");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-pc88")]
    #[test]
    fn execute_bench_pc88_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("pc88")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "pc88");
        assert_eq!(report.media, "pc88-synthetic-smoke.d88");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-md")]
    #[test]
    fn execute_bench_md_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("md")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "md");
        assert_eq!(report.media, "md-synthetic-smoke.md");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-sms")]
    #[test]
    fn execute_bench_sms_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("sms")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "sms");
        assert_eq!(report.media, "sms-synthetic-smoke.sms");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-x68k")]
    #[test]
    fn execute_bench_x68k_hle_standby_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("x68k")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "x68k");
        assert_eq!(report.media, "x68k-hle-standby");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-pc98")]
    #[test]
    fn execute_bench_pc98_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("pc98")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "pc98");
        assert_eq!(report.media, "pc98-synthetic-smoke.fdi");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-n64")]
    #[test]
    fn execute_bench_n64_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("n64")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "n64");
        assert_eq!(report.media, "n64-synthetic-smoke.z64");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-dc")]
    #[test]
    fn execute_bench_dc_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("dc")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "dc");
        assert_eq!(report.media, "dc-synthetic-smoke.bin");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-saturn")]
    #[test]
    fn execute_bench_saturn_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("saturn")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "saturn");
        assert_eq!(report.media, "saturn-synthetic-smoke.bin");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-32x")]
    #[test]
    fn execute_bench_sega32x_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("32x")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "32x");
        assert_eq!(report.media, "32x-synthetic-smoke.32x");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[test]
    fn resolve_bench_native_jit_honors_no_native_jit_override_across_all_jit_systems() {
        let jit_systems = [
            SystemId::Psp,
            SystemId::N64,
            SystemId::Dc,
            SystemId::Saturn,
            SystemId::Sega32x,
            SystemId::Dos,
            SystemId::FmTowns,
        ];
        let no_jit_args = BenchArgs {
            no_native_jit: true,
            ..Default::default()
        };
        for sys in jit_systems {
            assert!(
                !resolve_bench_native_jit(sys, &no_jit_args),
                "--no-native-jit must disable Cranelift native JIT for {sys}"
            );
        }

        let explicit_jit_args = BenchArgs {
            native_jit: true,
            ..Default::default()
        };
        for sys in jit_systems {
            assert!(
                resolve_bench_native_jit(sys, &explicit_jit_args),
                "--native-jit must enable native JIT for {sys}"
            );
        }

        let default_args = BenchArgs::default();
        let expected_auto =
            cfg!(feature = "native-jit") && wasmulator_native_engine::native_jit_supported();
        for sys in [
            SystemId::N64,
            SystemId::Dc,
            SystemId::Saturn,
            SystemId::Sega32x,
            SystemId::Dos,
            SystemId::FmTowns,
        ] {
            assert_eq!(resolve_bench_native_jit(sys, &default_args), expected_auto);
        }
        assert!(!resolve_bench_native_jit(SystemId::Psp, &default_args));
    }

    #[cfg(all(feature = "sys-saturn", feature = "sys-32x"))]
    #[test]
    fn execute_bench_no_native_jit_runs_stage1_ir_on_saturn_and_32x() {
        let factory = DefaultMachineFactory;
        let sat_ir = execute_bench(
            &BenchArgs {
                system: Some(String::from("saturn")),
                no_native_jit: true,
                frames: 8,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(sat_ir.system, "saturn");
        assert_ne!(sat_ir.final_frame_hash, "0000000000000000");

        let m32x_ir = execute_bench(
            &BenchArgs {
                system: Some(String::from("32x")),
                no_native_jit: true,
                frames: 8,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(m32x_ir.system, "32x");
        assert_ne!(m32x_ir.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-neogeo")]
    #[test]
    fn execute_bench_neogeo_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("neogeo")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "neogeo");
        assert_eq!(report.media, "neogeo-synthetic-smoke.neo");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-cps")]
    #[test]
    fn execute_bench_cps_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("cps")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "cps");
        assert_eq!(report.media, "cps-synthetic-smoke.cps");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-ws")]
    #[test]
    fn execute_bench_ws_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("ws")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "ws");
        assert_eq!(report.media, "ws-synthetic-smoke.wsc");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-ngp")]
    #[test]
    fn execute_bench_ngp_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("ngp")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "ngp");
        assert_eq!(report.media, "ngp-synthetic-smoke.ngc");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-vb")]
    #[test]
    fn execute_bench_vb_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("vb")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "vb");
        assert_eq!(report.media, "vb-synthetic-smoke.vb");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-dos")]
    #[test]
    fn execute_bench_dos_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("dos")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "dos");
        assert_eq!(report.media, "dos-synthetic-smoke.com");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-fmtowns")]
    #[test]
    fn execute_bench_fmtowns_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("fmtowns")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "fmtowns");
        assert_eq!(report.media, "fmtowns-synthetic-smoke.iso");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-mcd")]
    #[test]
    fn execute_bench_mcd_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("mcd")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "mcd");
        assert_eq!(report.media, "mcd-synthetic-smoke.cue");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-c64")]
    #[test]
    fn execute_bench_c64_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("c64")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "c64");
        assert_eq!(report.media, "c64-synthetic-smoke.prg");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-amiga")]
    #[test]
    fn execute_bench_amiga_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("amiga")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "amiga");
        assert_eq!(report.media, "amiga-synthetic-smoke.adf");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-coleco")]
    #[test]
    fn execute_bench_coleco_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("coleco")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "coleco");
        assert_eq!(report.media, "coleco-synthetic-smoke.col");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-atari")]
    #[test]
    fn execute_bench_atari_2600_and_7800_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let rep2600 = execute_bench(
            &BenchArgs {
                system: Some(String::from("atari")),
                profile: Some(String::from("atari2600")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(rep2600.system, "atari");
        assert_eq!(rep2600.media, "atari2600-synthetic-smoke.a26");
        assert!(rep2600.fps > 0.0);
        assert_ne!(rep2600.final_frame_hash, "0000000000000000");

        let rep7800 = execute_bench(
            &BenchArgs {
                system: Some(String::from("atari")),
                profile: Some(String::from("atari7800")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(rep7800.system, "atari");
        assert_eq!(rep7800.media, "atari7800-synthetic-smoke.a78");
        assert!(rep7800.fps > 0.0);
        assert_ne!(rep7800.final_frame_hash, "0000000000000000");
    }

    #[cfg(feature = "sys-lynx")]
    #[test]
    fn execute_bench_lynx_synthetic_smoke_fallback() {
        let factory = DefaultMachineFactory;
        let report = execute_bench(
            &BenchArgs {
                system: Some(String::from("lynx")),
                frames: 15,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(report.system, "lynx");
        assert_eq!(report.media, "lynx-synthetic-smoke.lnx");
        assert_eq!(report.frames, 15);
        assert!(report.fps > 0.0);
        assert!(report.realtime_multiplier > 0.0);
        assert_ne!(report.final_frame_hash, "0000000000000000");
    }
}
