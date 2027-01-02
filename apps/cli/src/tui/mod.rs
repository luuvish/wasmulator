// SPDX-License-Identifier: MIT
//! Full Terminal TUI driver (`wasmulator tui`) built on `ratatui` + `crossterm`.

pub mod audio;
pub mod graphics;
pub mod state;
pub mod ui;

use std::io::{self, Write};
use std::time::{Duration, Instant};

use crossterm::cursor::MoveTo;
use crossterm::event::{self, Event};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

use crate::cli::{
    collect_all_media_slots, parse_firmware_specs, resolve_bool_override,
    resolve_gb_color_correction, resolve_saturn_pad_mode, resolve_sega32x_pad_mode,
    resolve_system_id, TuiArgs,
};
use crate::error::CliError;
use crate::factory::{
    flush_amiga_persistent_media, flush_c64_persistent_media, flush_dos_persistent_media,
    flush_fmtowns_persistent_media, flush_pc98_persistent_media, flush_x68k_persistent_save,
    mount_launch_assets, parse_cheat_specs, MachineFactory, MachineLaunchConfig,
};
use crate::tui::graphics::{
    detect_protocol, encode_kitty_rgba, encode_sixel_rgba, kitty_clear_sequence,
    resize_rgba_nearest, GraphicsProtocol,
};
use crate::tui::state::TuiApp;
use crate::tui::ui::draw_tui;

struct TerminalGuard {
    clear_kitty_on_drop: bool,
}

impl TerminalGuard {
    fn enter(clear_kitty_on_drop: bool) -> Result<Self, CliError> {
        enable_raw_mode()?;
        execute!(io::stdout(), EnterAlternateScreen)?;
        Ok(Self {
            clear_kitty_on_drop,
        })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        if self.clear_kitty_on_drop {
            let mut stdout = io::stdout();
            let _ = stdout.write_all(kitty_clear_sequence().as_bytes());
            let _ = stdout.flush();
        }
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

/// Top-level entry point for `wasmulator tui`.
pub fn execute_tui(args: &TuiArgs, factory: &dyn MachineFactory) -> Result<(), CliError> {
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
            wasmulator_core_api::SystemId::X68k
            | wasmulator_core_api::SystemId::Pc98
            | wasmulator_core_api::SystemId::Dos => 2,
            wasmulator_core_api::SystemId::FmTowns => 3,
            wasmulator_core_api::SystemId::Amiga => 4,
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
        profile: if system == wasmulator_core_api::SystemId::Pc98 {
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
        native_jit: args.native_jit
            || (system == wasmulator_core_api::SystemId::N64
                && !args.n64_wasm_jit
                && cfg!(feature = "native-jit")
                && wasmulator_native_engine::native_jit_supported())
            || (system == wasmulator_core_api::SystemId::Dc
                && !args.dc_wasm_jit
                && cfg!(feature = "native-jit")
                && wasmulator_native_engine::native_jit_supported())
            || (system == wasmulator_core_api::SystemId::Saturn
                && !args.saturn_wasm_jit
                && cfg!(feature = "native-jit")
                && wasmulator_native_engine::native_jit_supported())
            || (system == wasmulator_core_api::SystemId::Sega32x
                && !args.sega32x_wasm_jit
                && cfg!(feature = "native-jit")
                && wasmulator_native_engine::native_jit_supported())
            || (system == wasmulator_core_api::SystemId::Dos
                && !args.dos_wasm_jit
                && cfg!(feature = "native-jit")
                && wasmulator_native_engine::native_jit_supported())
            || (system == wasmulator_core_api::SystemId::FmTowns
                && !args.fmtowns_wasm_jit
                && cfg!(feature = "native-jit")
                && wasmulator_native_engine::native_jit_supported()),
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
        x68k_save_path: if system == wasmulator_core_api::SystemId::X68k {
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
        dos_save_path: if system == wasmulator_core_api::SystemId::Dos {
            args.save.clone()
        } else {
            None
        },
        fmtowns_ram_mb: args.fmtowns_ram_mb,
        fmtowns_scanlines: args.fmtowns_scanlines.clone(),
        fmtowns_wasm_jit: args.fmtowns_wasm_jit,
        fmtowns_save_path: if system == wasmulator_core_api::SystemId::FmTowns {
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
        amiga_save_path: if system == wasmulator_core_api::SystemId::Amiga {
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
        writable_file_backing: true,
    };
    let mut machine = factory.create(&config)?;
    mount_launch_assets(&mut *machine, &config)?;
    let cheats = parse_cheat_specs(system, &args.cheats)?;

    let protocol = detect_protocol(args.graphics);
    let enable_audio = args.audio && !args.mute;
    let media_name = config
        .media_path
        .as_ref()
        .or_else(|| config.extra_media_slots.first().map(|(_, p)| p))
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if system == wasmulator_core_api::SystemId::Psp {
                String::from("psp-synthetic-smoke.elf")
            } else if system == wasmulator_core_api::SystemId::Psx {
                String::from("psx-synthetic-smoke.psexe")
            } else if system == wasmulator_core_api::SystemId::Pc88 {
                String::from("pc88-synthetic-smoke.d88")
            } else if system == wasmulator_core_api::SystemId::Md {
                String::from("md-synthetic-smoke.md")
            } else if system == wasmulator_core_api::SystemId::Sms {
                String::from("sms-synthetic-smoke.sms")
            } else if system == wasmulator_core_api::SystemId::X68k {
                String::from("x68k-hle-standby")
            } else if system == wasmulator_core_api::SystemId::Pc98 {
                String::from("pc98-hle-bios")
            } else if system == wasmulator_core_api::SystemId::N64 {
                String::from("n64-synthetic-smoke.z64")
            } else if system == wasmulator_core_api::SystemId::Dc {
                String::from("dc-synthetic-smoke.bin")
            } else if system == wasmulator_core_api::SystemId::Saturn {
                String::from("saturn-synthetic-smoke.bin")
            } else if system == wasmulator_core_api::SystemId::Sega32x {
                String::from("32x-synthetic-smoke.32x")
            } else if system == wasmulator_core_api::SystemId::NeoGeo {
                String::from("neogeo-synthetic-smoke.neo")
            } else if system == wasmulator_core_api::SystemId::Cps {
                String::from("cps-synthetic-smoke.cps")
            } else if system == wasmulator_core_api::SystemId::Ws {
                String::from("ws-synthetic-smoke.wsc")
            } else if system == wasmulator_core_api::SystemId::Ngp {
                String::from("ngp-synthetic-smoke.ngc")
            } else if system == wasmulator_core_api::SystemId::Vb {
                String::from("vb-synthetic-smoke.vb")
            } else if system == wasmulator_core_api::SystemId::Dos {
                String::from("dos-synthetic-smoke.com")
            } else if system == wasmulator_core_api::SystemId::FmTowns {
                String::from("fmtowns-synthetic-smoke.iso")
            } else if system == wasmulator_core_api::SystemId::Mcd {
                String::from("mcd-synthetic-smoke.cue")
            } else if system == wasmulator_core_api::SystemId::C64 {
                String::from("c64-synthetic-smoke.prg")
            } else if system == wasmulator_core_api::SystemId::Amiga {
                String::from("amiga-synthetic-smoke.adf")
            } else if system == wasmulator_core_api::SystemId::Coleco {
                String::from("coleco-synthetic-smoke.col")
            } else if system == wasmulator_core_api::SystemId::Atari {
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
            } else if system == wasmulator_core_api::SystemId::Lynx {
                String::from("lynx-synthetic-smoke.lnx")
            } else {
                system.as_str().to_string()
            }
        });

    let mut app = TuiApp::new(machine, media_name, protocol, enable_audio, cheats)?;
    run_tui_loop(&mut app)?;
    flush_x68k_persistent_save(&mut *app.machine, &config)?;
    flush_pc98_persistent_media(&mut *app.machine, &config)?;
    flush_dos_persistent_media(&mut *app.machine, &config)?;
    flush_fmtowns_persistent_media(&mut *app.machine, &config)?;
    flush_c64_persistent_media(&mut *app.machine, &config)?;
    flush_amiga_persistent_media(&mut *app.machine, &config)?;
    app.machine.flush_persistent_storage()?;
    Ok(())
}

/// Runs the interactive terminal event & frame-pacing loop.
pub fn run_tui_loop(app: &mut TuiApp) -> Result<(), CliError> {
    let _guard = TerminalGuard::enter(app.protocol == GraphicsProtocol::Kitty)?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let target_fps = app.machine.descriptor().native_fps().clamp(30.0, 120.0);
    let frame_period = Duration::from_secs_f64(1.0 / target_fps);
    let mut next_frame = Instant::now();
    let mut fps_window_start = Instant::now();
    let mut fps_window_frames = 0u64;
    let mut kitty_placement_active = false;

    while !app.should_quit {
        // Drain pending keyboard & mouse input events without blocking frame pacing.
        while event::poll(Duration::from_millis(0))? {
            match event::read()? {
                Event::Key(key_ev) => {
                    app.handle_key(key_ev)?;
                    if app.should_quit {
                        break;
                    }
                }
                Event::Mouse(mouse_ev) => {
                    app.handle_mouse(mouse_ev);
                }
                _ => {}
            }
        }
        if app.should_quit {
            break;
        }

        let now = Instant::now();
        if app.running && now >= next_frame {
            app.step_frame()?;
            fps_window_frames += 1;
            let dt = fps_window_start.elapsed().as_secs_f64();
            if dt >= 0.5 {
                app.last_tick_fps = fps_window_frames as f64 / dt;
                fps_window_frames = 0;
                fps_window_start = Instant::now();
            }
            next_frame = (next_frame + frame_period).max(now);
        }

        let mut layout_meta = ui::UiLayoutMeta::default();
        terminal.draw(|frame| {
            layout_meta = draw_tui(frame, app);
        })?;
        app.last_viewport_rect = layout_meta.viewport_inner;

        // Flush Tier 1 (Kitty) or Tier 2 (Sixel) direct pixel output into viewport area.
        if app.protocol != GraphicsProtocol::HalfBlock {
            match (layout_meta.viewport_inner, app.show_help) {
                (Some(vp), false) => {
                    flush_pixel_protocol(app, vp)?;
                    if app.protocol == GraphicsProtocol::Kitty {
                        kitty_placement_active = true;
                    }
                }
                _ => {
                    if kitty_placement_active {
                        let mut stdout = io::stdout();
                        stdout.write_all(kitty_clear_sequence().as_bytes())?;
                        stdout.flush()?;
                        kitty_placement_active = false;
                    }
                }
            }
        }

        let wait = if app.running {
            next_frame
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(8))
        } else {
            Duration::from_millis(16)
        };
        if !wait.is_zero() {
            let _ = event::poll(wait)?;
        }
    }

    Ok(())
}

fn flush_pixel_protocol(app: &TuiApp, vp: ratatui::layout::Rect) -> Result<(), CliError> {
    let Some(img) = app.composite_viewport_rgba()? else {
        return Ok(());
    };
    let mut stdout = io::stdout();
    execute!(stdout, MoveTo(vp.x, vp.y))?;

    match app.protocol {
        GraphicsProtocol::Kitty => {
            let seq = encode_kitty_rgba(
                &img.pixels,
                img.width,
                img.height,
                vp.width,
                vp.height,
                true,
            );
            stdout.write_all(seq.as_bytes())?;
            stdout.flush()?;
        }
        GraphicsProtocol::Sixel => {
            let target_w = ((vp.width as u32) * 8).min(img.width.max(1));
            let target_h = ((vp.height as u32) * 16).min(img.height.max(1));
            let scaled =
                resize_rgba_nearest(&img.pixels, img.width, img.height, target_w, target_h);
            let seq = encode_sixel_rgba(&scaled, target_w, target_h);
            stdout.write_all(seq.as_bytes())?;
            stdout.flush()?;
        }
        GraphicsProtocol::HalfBlock => {}
    }

    Ok(())
}
