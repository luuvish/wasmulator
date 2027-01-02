// SPDX-License-Identifier: MIT
//! Ratatui 4-panel dashboard renderer for `wasmulator tui`.

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::Frame;
use wasmulator_core_api::{KeyboardLayout, SystemId};

use crate::tui::graphics::{GraphicsProtocol, HalfBlockViewport};
use crate::tui::state::{gba_layer_mask, nds_layer_mask, snes_layer_mask, TuiApp};

/// Layout geometry returned by [`draw_tui`] so Kitty/Sixel protocols can flush into the viewport.
#[derive(Copy, Clone, Debug, Default)]
pub struct UiLayoutMeta {
    pub viewport_inner: Option<Rect>,
}

/// Renders the entire Full Terminal TUI frame (header, 1-to-4 toggleable panels, footer, help).
pub fn draw_tui(frame: &mut Frame<'_>, app: &TuiApp) -> UiLayoutMeta {
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(8),
            Constraint::Length(2),
        ])
        .split(frame.area());

    render_header_bar(frame, root[0], app);

    let mut meta = UiLayoutMeta::default();
    let vis = app.panels_visible;
    let left_any = vis[0] || vis[2];
    let right_any = vis[1] || vis[3];

    if left_any && right_any {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
            .split(root[1]);
        render_column_pair(frame, cols[0], vis[0], vis[2], app, true, &mut meta);
        render_column_pair(frame, cols[1], vis[1], vis[3], app, false, &mut meta);
    } else if left_any {
        render_column_pair(frame, root[1], vis[0], vis[2], app, true, &mut meta);
    } else {
        render_column_pair(frame, root[1], vis[1], vis[3], app, false, &mut meta);
    }

    render_footer(frame, root[2], app);

    if app.show_help {
        render_help_modal(frame, frame.area());
    }

    meta
}

fn render_column_pair(
    frame: &mut Frame<'_>,
    area: Rect,
    top_vis: bool,
    bot_vis: bool,
    app: &TuiApp,
    is_left: bool,
    meta: &mut UiLayoutMeta,
) {
    match (top_vis, bot_vis) {
        (true, true) => {
            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
                .split(area);
            if is_left {
                meta.viewport_inner = render_viewport_panel(frame, rows[0], app);
                render_memory_cheat_panel(frame, rows[1], app);
            } else {
                render_cpu_panel(frame, rows[0], app);
                render_video_panel(frame, rows[1], app);
            }
        }
        (true, false) => {
            if is_left {
                meta.viewport_inner = render_viewport_panel(frame, area, app);
            } else {
                render_cpu_panel(frame, area, app);
            }
        }
        (false, true) => {
            if is_left {
                render_memory_cheat_panel(frame, area, app);
            } else {
                render_video_panel(frame, area, app);
            }
        }
        (false, false) => {}
    }
}

fn render_header_bar(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let desc = app.machine.descriptor();
    let run_badge = if !app.running {
        Span::styled(
            " PAUSED ",
            Style::default()
                .bg(Color::Yellow)
                .fg(Color::Black)
                .add_modifier(Modifier::BOLD),
        )
    } else if app.fast_forward {
        Span::styled(
            " FF 4x ",
            Style::default()
                .bg(Color::Magenta)
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            " RUN ",
            Style::default()
                .bg(Color::Green)
                .fg(Color::Black)
                .add_modifier(Modifier::BOLD),
        )
    };

    let rec_badge = if app.recording_movie.is_some() {
        Span::styled(
            " REC ",
            Style::default()
                .bg(Color::Red)
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::raw("")
    };

    let rw_stats = app.rewind.stats();
    let audio_lbl = if app.audio.is_muted() {
        "MUTE"
    } else if app.audio.has_live_backend() {
        "LIVE"
    } else {
        "STUB"
    };

    let kb_badge = if app.has_keyboard {
        let layout_lbl = match app.keyboard_layout {
            KeyboardLayout::Intl => "Intl",
            KeyboardLayout::Jis => "JIS",
            KeyboardLayout::Korean2Bulsik => "KR2B",
        };
        if app.keyboard_capture {
            Span::styled(
                format!(" KB:{layout_lbl} [CAP] "),
                Style::default()
                    .bg(Color::Blue)
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Span::styled(
                format!(" KB:{layout_lbl} "),
                Style::default().fg(Color::LightCyan),
            )
        }
    } else {
        Span::raw("")
    };

    let snes_badge = if desc.id == SystemId::Snes {
        if app.snes_mouse_mode {
            Span::styled(
                format!(" MOUSE:P{} ", app.snes_mouse_port + 1),
                Style::default()
                    .bg(Color::Blue)
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Span::styled(
                format!(" CPU:{} ", app.inspector_cache.cpu_label),
                Style::default().fg(Color::LightCyan),
            )
        }
    } else if desc.id == SystemId::Nds {
        let layout_lbl = if app.nds_side_by_side {
            "Side"
        } else {
            "Stack"
        };
        let mut flags = String::new();
        if app.nds_lid_closed {
            flags.push_str(" LID");
        }
        if app.nds_touch_active {
            flags.push_str(" TOUCH");
        }
        if app.nds_mic_active() {
            flags.push_str(" MIC");
        }
        Span::styled(
            format!(
                " CPU:{} [{layout_lbl}{flags}] ",
                app.inspector_cache.cpu_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Psp {
        let (ax, ay) = app.psp_analog_xy();
        let hold_tag = if app.psp_hold_switch { " HOLD" } else { "" };
        let stick_tag = if ax != 0 || ay != 0 {
            format!(" STICK({ax},{ay})")
        } else {
            String::new()
        };
        Span::styled(
            format!(
                " CPU:Allegrex [{}{hold_tag}{stick_tag}] ",
                app.psp_reg_bank_label()
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Gba {
        let cc_tag = if app.gba_lcd_color_correction {
            " [LCD-CC]"
        } else {
            ""
        };
        Span::styled(
            format!(" CPU:{}{cc_tag} ", app.inspector_cache.cpu_label),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Gb {
        let mode = if app.gb_effective_mode_label.is_empty() {
            "DMG"
        } else {
            app.gb_effective_mode_label.as_str()
        };
        let cc_tag = if app.gb_color_correction {
            " LCD-CC"
        } else {
            ""
        };
        let rumble_tag = if app.gb_rumble_active { " RUMBLE" } else { "" };
        Span::styled(
            format!(
                " CPU:{} [{mode}{cc_tag}{rumble_tag}] ",
                app.inspector_cache.cpu_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Psx {
        let pgxp = if app.psx_pgxp_enabled { " PGXP" } else { "" };
        let pad = if app.psx_digital_mode { "DIG" } else { "DS" };
        let rumble_tag = if app.psx_rumble_active { " RUMBLE" } else { "" };
        Span::styled(
            format!(
                " CPU:R3000A [{}|{}x{pgxp}|{pad}{rumble_tag}] ",
                app.psx_reg_bank_label(),
                app.psx_resolution_scale.clamp(1, 4)
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Pce {
        let mode = if app.pce_mode_label.is_empty() {
            "PCE"
        } else {
            app.pce_mode_label.as_str()
        };
        let cs = if app.pce_composite_color {
            "Comp"
        } else {
            "RGB"
        };
        let pad = if app.pce_six_button { "6B" } else { "2B" };
        let lim = if app.pce_sprite_limit { "" } else { "|NoLim" };
        Span::styled(
            format!(" CPU:HuC6280 [{mode}|{cs}|{pad}{lim}] "),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Pc88 {
        let prof = if app.pc88_profile_label.is_empty() {
            "mk2sr"
        } else {
            app.pc88_profile_label.as_str()
        };
        let mode = if app.pc88_mode_label.is_empty() {
            "V2"
        } else {
            app.pc88_mode_label.as_str()
        };
        let scan_tag = if app.pc88_scanlines_200 { "|SCAN" } else { "" };
        Span::styled(
            format!(
                " CPU:{} [{prof}|{mode}{scan_tag}] ",
                app.inspector_cache.cpu_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Md {
        let reg = if app.md_region_label.is_empty() {
            "NTSC-U"
        } else {
            app.md_region_label.as_str()
        };
        let pad = if app.md_six_button { "6B" } else { "3B" };
        let comp = if app.md_composite_blend { "|Comp" } else { "" };
        let lim = if app.md_sprite_limit { "" } else { "|NoLim" };
        Span::styled(
            format!(
                " CPU:{} [{reg}|{pad}{comp}{lim}] ",
                app.inspector_cache.cpu_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Sms {
        let prof = if app.sms_profile_label.is_empty() {
            "SMS-NTSC"
        } else {
            app.sms_profile_label.as_str()
        };
        let fm = if app.sms_fm_mode_label.is_empty() {
            "Auto"
        } else {
            app.sms_fm_mode_label.as_str()
        };
        let lim = if app.sms_sprite_limit { "" } else { "|NoLim" };
        Span::styled(
            format!(" CPU:Z80 [{prof}|FM:{fm}{lim}] "),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::X68k {
        let prof = if app.x68k_profile_label.is_empty() {
            "X68000 XVI"
        } else {
            app.x68k_profile_label.as_str()
        };
        let bank_tag = if app.x68k_is_030 {
            format!("|{}", app.x68k_reg_bank_label())
        } else {
            String::new()
        };
        Span::styled(
            format!(
                " CPU:{} [{prof}|{}M{bank_tag}] ",
                app.inspector_cache.cpu_label, app.x68k_ram_mb
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Pc98 {
        let prof = if app.pc98_profile_label.is_empty() {
            "pc9821"
        } else {
            app.pc98_profile_label.as_str()
        };
        let snd = if app.pc98_sound_label.is_empty() {
            "86+CS4231"
        } else {
            app.pc98_sound_label.as_str()
        };
        let scan_tag = if app.pc98_scanlines_24k { "|SCAN" } else { "" };
        Span::styled(
            format!(
                " CPU:{} [{prof}|{snd}{scan_tag}] ",
                app.inspector_cache.cpu_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::N64 {
        let ram = if app.n64_expansion_pak { "8M" } else { "4M" };
        let rsp = if app.n64_rsp_hle { "HLE" } else { "LLE" };
        let reg = if app.n64_is_pal { "PAL" } else { "NTSC" };
        let (ax, ay) = app.n64_analog_xy();
        let stick_tag = if ax != 0 || ay != 0 {
            format!(" STICK({ax},{ay})")
        } else {
            String::new()
        };
        let rumble_tag = if app.n64_rumble_mask != 0 {
            format!(" RUMBLE(0x{:X})", app.n64_rumble_mask)
        } else {
            String::new()
        };
        Span::styled(
            format!(
                " CPU:VR4300i [{}|{ram}|{rsp}|{}x|{reg}{stick_tag}{rumble_tag}] ",
                app.n64_reg_bank_label(),
                app.n64_scale.clamp(1, 4)
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Dc {
        let oit = if app.dc_oit_enabled { "|OIT" } else { "" };
        let mv = if app.dc_modifier_volumes { "|MV" } else { "" };
        let vmu = if app.dc_show_vmu_lcd { "|VMU" } else { "" };
        let (ax, ay) = app.dc_analog_xy();
        let stick_tag = if ax != 0 || ay != 0 {
            format!(" STICK({ax},{ay})")
        } else {
            String::new()
        };
        let rumble_tag = if app.dc_rumble_mask != 0 {
            format!(" RUMBLE(0x{:X})", app.dc_rumble_mask)
        } else {
            String::new()
        };
        Span::styled(
            format!(
                " CPU:{} [{}|{}|{}x{oit}{mv}{vmu}{stick_tag}{rumble_tag}] ",
                app.inspector_cache.cpu_label,
                app.dc_reg_bank_label(),
                app.dc_cable_label,
                app.dc_scale.clamp(1, 4)
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Saturn {
        let mesh = if app.saturn_mesh_smooth {
            "Smooth"
        } else {
            "Dith"
        };
        let deint = if app.saturn_deinterlace_bob {
            "Bob"
        } else {
            "Weave"
        };
        let pad = if app.saturn_3d_pad { "3D" } else { "6B" };
        let (ax, ay) = app.saturn_analog_xy();
        let stick_tag = if ax != 0 || ay != 0 {
            format!(" STICK({ax},{ay})")
        } else {
            String::new()
        };
        Span::styled(
            format!(
                " CPU:{} [{}|{}x|{}|{}|{}|{}{stick_tag}] ",
                app.inspector_cache.cpu_label,
                app.saturn_region_label,
                app.saturn_scale.clamp(1, 4),
                app.saturn_cart_label,
                pad,
                mesh,
                deint
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Sega32x {
        let pad = if app.sega32x_six_button { "6B" } else { "3B" };
        let comp = if app.sega32x_composite_blend {
            "|Comp"
        } else {
            ""
        };
        let aden = if app.sega32x_aden { "ADEN" } else { "MD" };
        Span::styled(
            format!(
                " CPU:{} [{}|{pad}|{aden}{comp}] ",
                app.inspector_cache.cpu_label, app.sega32x_region_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::NeoGeo {
        let crop = if app.neogeo_crop_overscan {
            "304"
        } else {
            "320"
        };
        let spr = if app.neogeo_sprite_limit {
            "96Spr"
        } else {
            "Unlim"
        };
        let bios = if app.neogeo_byo_bios { "BYO" } else { "HLE" };
        Span::styled(
            format!(
                " CPU:{} [{} {}|{crop}x224|{spr}|{bios}] ",
                app.inspector_cache.cpu_label, app.neogeo_mode_label, app.neogeo_region_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Cps {
        let echo = if app.cps_qsound_echo { "|Echo" } else { "" };
        Span::styled(
            format!(
                " CPU:{} [{}|{}|{}P{echo}] ",
                app.inspector_cache.cpu_label,
                app.cps_board_label,
                app.cps_rotation_label,
                app.cps_players
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Ws {
        let ori = if app.ws_is_vertical { "TATE" } else { "YOKO" };
        let cc = if app.ws_lcd_cc { "|CC" } else { "|RAW" };
        Span::styled(
            format!(
                " CPU:{} [{}|{ori}{cc}|{}] ",
                app.inspector_cache.cpu_label, app.ws_model_label, app.ws_mono_palette_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Ngp {
        let cc = if app.ngp_lcd_cc { "|CC" } else { "|RAW" };
        let bios = if app.ngp_byo_bios { "BYO" } else { "HLE" };
        Span::styled(
            format!(
                " CPU:{} [{} {}|{bios}{cc}] ",
                app.inspector_cache.cpu_label, app.ngp_model_label, app.ngp_lang_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Vb {
        Span::styled(
            format!(
                " CPU:{} [{}|{}|Par:{}%] ",
                app.inspector_cache.cpu_label,
                app.vb_stereo_mode_label,
                app.vb_eye_label,
                app.vb_parallax_scale
            ),
            Style::default().fg(Color::LightRed),
        )
    } else if desc.id == SystemId::Dos {
        let comp = if app.dos_cga_composite { "|Comp" } else { "" };
        Span::styled(
            format!(
                " CPU:{} [{}|{}MiB|{}{comp}] ",
                app.inspector_cache.cpu_label,
                app.dos_profile_label,
                app.dos_ram_mb,
                app.dos_jit_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::FmTowns {
        Span::styled(
            format!(
                " CPU:{} [{}|{}MiB|{}|Scan:{}] ",
                app.inspector_cache.cpu_label,
                app.fmtowns_profile_label,
                app.fmtowns_ram_mb,
                app.fmtowns_jit_label,
                app.fmtowns_scanlines_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Mcd {
        let pad = if app.mcd_six_button { "6B" } else { "3B" };
        let deint = if app.mcd_deinterlace_bob {
            "Bob"
        } else {
            "Wve"
        };
        let comp = if app.mcd_composite_blend { "|Comp" } else { "" };
        let bios = if app.mcd_byo_bios { "BYO" } else { "HLE" };
        Span::styled(
            format!(
                " CPU:{} [{}|{pad}|{deint}{comp}|{bios}] ",
                app.inspector_cache.cpu_label, app.mcd_region_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::C64 {
        let digi = if app.c64_digi_boost { "+Digi" } else { "" };
        let bord = if app.c64_show_borders {
            "|Bord"
        } else {
            "|320"
        };
        let d1541 = if app.c64_true_drive_1541 { "|1541" } else { "" };
        let swap = if app.c64_joy_swap { "|JSwap" } else { "" };
        let m1351 = if app.c64_mouse_1351 { "|1351" } else { "" };
        Span::styled(
            format!(
                " CPU:{} [{}|{}{digi}{bord}{d1541}{swap}{m1351}] ",
                app.inspector_cache.cpu_label, app.c64_region_label, app.c64_sid_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Amiga {
        let deint = if app.amiga_deinterlace_bob {
            "Bob"
        } else {
            "Wve"
        };
        let trb = if app.amiga_floppy_turbo { "|Trb" } else { "" };
        let pad = if app.amiga_cd32_pad { "|CD32" } else { "" };
        let rom = if app.amiga_byo_kickstart {
            "BYO"
        } else {
            "HLE"
        };
        Span::styled(
            format!(
                " CPU:{} [{} {}|{}|{deint}{trb}{pad}|{rom}] ",
                app.inspector_cache.cpu_label,
                app.amiga_model_label,
                app.amiga_region_label,
                app.amiga_ram_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Coleco {
        let sgm = if app.coleco_sgm { "|SGM" } else { "" };
        let ovs = if app.coleco_overscan_border {
            "|288"
        } else {
            "|256"
        };
        let rom = if app.coleco_byo_bios { "BYO" } else { "HLE" };
        Span::styled(
            format!(
                " CPU:{} [{}{sgm}{ovs}|{}|{rom}] ",
                app.inspector_cache.cpu_label, app.coleco_region_label, app.coleco_controller_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Atari {
        let phos = if app.atari_phosphor_blend {
            "|Phos"
        } else {
            ""
        };
        let art = if app.atari_artifact_colors {
            "|Art"
        } else {
            ""
        };
        let bw = if app.atari_bw_mode { "|B&W" } else { "" };
        let ldiff = if app.atari_left_diff_a { "|LD:A" } else { "" };
        let rdiff = if app.atari_right_diff_a { "|RD:A" } else { "" };
        let p78 = if app.atari_pause_7800 { "|P78" } else { "" };
        Span::styled(
            format!(
                " CPU:{} [{} {}|{}{phos}{art}{bw}{ldiff}{rdiff}{p78}] ",
                app.inspector_cache.cpu_label,
                app.atari_model_label,
                app.atari_region_label,
                app.atari_controller_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else if desc.id == SystemId::Lynx {
        let ori = if app.lynx_is_vertical { "TATE" } else { "YOKO" };
        let cc = if app.lynx_lcd_cc { "|CC" } else { "" };
        let grd = if app.lynx_lcd_grid { "|Grid" } else { "" };
        Span::styled(
            format!(
                " CPU:{} [{}|{ori}({}){cc}{grd}] ",
                app.inspector_cache.cpu_label, app.lynx_model_label, app.lynx_orientation_label
            ),
            Style::default().fg(Color::LightCyan),
        )
    } else {
        Span::raw("")
    };

    let line = Line::from(vec![
        Span::styled(
            format!(" wasmulator [{}] ", desc.display_name),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        run_badge,
        Span::raw(" "),
        rec_badge,
        kb_badge,
        snes_badge,
        Span::raw(format!(
            " {} | GFX:{} | FPS:{:5.1} | {:.2}ms | Slot:{} | Rew:{}f | Aud:{} ",
            app.media_name,
            app.protocol.label(),
            app.last_tick_fps,
            app.avg_frame_ms(),
            app.active_slot,
            rw_stats.total_frames_rewindable,
            audio_lbl
        )),
    ]);

    frame.render_widget(
        Paragraph::new(line).style(Style::default().bg(Color::Rgb(24, 28, 36)).fg(Color::White)),
        area,
    );
}

/// Panel 1: Live Display Viewport + FPS / frame-time bar.
fn render_viewport_panel(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) -> Option<Rect> {
    let sys = app.machine.descriptor().id;
    let is_nds = sys == SystemId::Nds;
    let is_psp = sys == SystemId::Psp;
    let dims = if is_nds {
        if app.nds_side_by_side {
            String::from(" 512x192 Side-by-Side [F6]")
        } else {
            String::from(" 256x384 Stacked [F6]")
        }
    } else if is_psp {
        String::from(" 480x272 16:9")
    } else if sys == SystemId::Pc88 {
        String::from(" 640x400 4:3")
    } else if sys == SystemId::Pc98 {
        let h = app
            .framebuffer
            .meta(0)
            .filter(|m| m.height > 0)
            .map(|m| m.height)
            .unwrap_or(400);
        format!(" 640x{h} 4:3")
    } else if sys == SystemId::N64 {
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((320, 240));
        let aspect = if app.n64_widescreen { "16:9" } else { "4:3" };
        format!(" {w}x{h} {aspect}")
    } else if sys == SystemId::Dc {
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((640, 480));
        let aspect = if app.dc_widescreen { "16:9" } else { "4:3" };
        format!(
            " {w}x{h} {aspect} {} {}",
            app.dc_cable_label, app.dc_region_label
        )
    } else if sys == SystemId::Saturn {
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((320, 224));
        format!(
            " {w}x{h} 4:3 {} {}x",
            app.saturn_region_label,
            app.saturn_scale.clamp(1, 4)
        )
    } else if sys == SystemId::Sega32x {
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((320, 224));
        format!(" {w}x{h} 4:3 {}", app.sega32x_region_label)
    } else if sys == SystemId::NeoGeo {
        let default_w = if app.neogeo_crop_overscan { 304 } else { 320 };
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((default_w, 224));
        format!(
            " {w}x{h} 4:3 {} {}",
            app.neogeo_mode_label, app.neogeo_region_label
        )
    } else if sys == SystemId::Cps {
        let (default_w, default_h) = if app.cps_is_tate {
            (224, 384)
        } else {
            (384, 224)
        };
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((default_w, default_h));
        let dar = if w < h { "3:4" } else { "4:3" };
        format!(
            " {w}x{h} {dar} {} {}",
            app.cps_board_label, app.cps_rotation_label
        )
    } else if sys == SystemId::Ws {
        let (default_w, default_h) = if app.ws_is_vertical {
            (144, 224)
        } else {
            (224, 144)
        };
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((default_w, default_h));
        let ori = if w < h { "TATE" } else { "YOKO" };
        format!(" {w}x{h} {ori} {}", app.ws_model_label)
    } else if sys == SystemId::Ngp {
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((160, 152));
        format!(" {w}x{h} {} {}", app.ngp_model_label, app.ngp_lang_label)
    } else if sys == SystemId::Vb {
        let default_w = if app.vb_is_sbs { 768 } else { 384 };
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((default_w, 224));
        format!(" {w}x{h} {}", app.vb_stereo_mode_label)
    } else if sys == SystemId::Dos {
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((640, 400));
        format!(" {w}x{h} 4:3 {}", app.dos_profile_label)
    } else if sys == SystemId::FmTowns {
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((640, 480));
        format!(" {w}x{h} 4:3 {}", app.fmtowns_profile_label)
    } else if sys == SystemId::Mcd {
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((320, 224));
        format!(" {w}x{h} 4:3 {}", app.mcd_region_label)
    } else if sys == SystemId::C64 {
        let (def_w, def_h) = if !app.c64_show_borders {
            (320, 200)
        } else if app.c64_region_label == "NTSC" {
            (384, 242)
        } else {
            (384, 272)
        };
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((def_w, def_h));
        format!(
            " {w}x{h} 4:3 {} {}",
            app.c64_region_label, app.c64_sid_label
        )
    } else if sys == SystemId::Amiga {
        let def_h = if app.amiga_region_label == "NTSC" {
            200
        } else {
            256
        };
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((320, def_h));
        format!(
            " {w}x{h} 4:3 {} {}",
            app.amiga_model_label, app.amiga_region_label
        )
    } else if sys == SystemId::Coleco {
        let (def_w, def_h) = if app.coleco_overscan_border {
            (288, 216)
        } else {
            (256, 192)
        };
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((def_w, def_h));
        format!(" {w}x{h} 4:3 {}", app.coleco_region_label)
    } else if sys == SystemId::Atari {
        let (def_w, def_h) = if app.atari_is_7800 {
            (160, 240)
        } else if app.atari_region_label == "PAL" {
            (160, 256)
        } else {
            (160, 228)
        };
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((def_w, def_h));
        format!(
            " {w}x{h} 4:3 Atari {} {}",
            app.atari_model_label, app.atari_region_label
        )
    } else if sys == SystemId::Lynx {
        let (def_w, def_h) = if app.lynx_is_vertical {
            (102, 160)
        } else {
            (160, 102)
        };
        let (w, h) = app
            .framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.width, m.height))
            .unwrap_or((def_w, def_h));
        let ori = if w < h { "TATE" } else { "YOKO" };
        format!(" {w}x{h} {ori} {}", app.lynx_model_label)
    } else {
        app.framebuffer
            .meta(0)
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| format!(" {}x{}", m.width, m.height))
            .unwrap_or_default()
    };
    let title = format!(
        " [1] Display Viewport ({}{dims}) — Frame #{} | {:.2} ms/f ",
        app.protocol.label(),
        app.total_frames,
        app.avg_frame_ms()
    );
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Cyan));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    if inner.width == 0 || inner.height == 0 {
        return None;
    }

    if app.protocol == GraphicsProtocol::HalfBlock {
        if let Ok(Some(img)) = app.composite_viewport_rgba() {
            frame.render_widget(
                HalfBlockViewport::new(&img.pixels, img.width, img.height),
                inner,
            );
        } else {
            frame.render_widget(
                Paragraph::new("Waiting for video frame...")
                    .style(Style::default().fg(Color::DarkGray)),
                inner,
            );
        }
    }

    Some(inner)
}

/// Panel 2: CPU Registers, Disassembly & Breakpoints (`DebugInspector`).
fn render_cpu_panel(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let cache = &app.inspector_cache;
    let sys = app.machine.descriptor().id;
    let is_snes = sys == SystemId::Snes;
    let is_nds = sys == SystemId::Nds;
    let is_psp = sys == SystemId::Psp;
    let is_gba = sys == SystemId::Gba;
    let is_gb = sys == SystemId::Gb;
    let is_psx = sys == SystemId::Psx;
    let is_pce = sys == SystemId::Pce;
    let is_md = sys == SystemId::Md;
    let is_sms = sys == SystemId::Sms;
    let is_x68k = sys == SystemId::X68k;
    let is_pc98 = sys == SystemId::Pc98;
    let is_n64 = sys == SystemId::N64;
    let is_dc = sys == SystemId::Dc;
    let is_saturn = sys == SystemId::Saturn;
    let is_sega32x = sys == SystemId::Sega32x;
    let is_neogeo = sys == SystemId::NeoGeo;
    let is_cps = sys == SystemId::Cps;
    let is_ws = sys == SystemId::Ws;
    let is_ngp = sys == SystemId::Ngp;
    let is_vb = sys == SystemId::Vb;
    let is_dos = sys == SystemId::Dos;
    let is_fmtowns = sys == SystemId::FmTowns;
    let is_mcd = sys == SystemId::Mcd;
    let is_c64 = sys == SystemId::C64;
    let is_amiga = sys == SystemId::Amiga;
    let is_coleco = sys == SystemId::Coleco;
    let is_atari = sys == SystemId::Atari;
    let is_lynx = sys == SystemId::Lynx;
    let title = if is_psp {
        format!(
            " [2] CPU: {} [{}] [F3=GPR/FPU/VFPU] & Breakpoints ",
            cache.cpu_label,
            app.psp_reg_bank_label()
        )
    } else if is_psx {
        format!(
            " [2] CPU: {} [{}] [F3=R3000A/COP0/GTE] & Breakpoints ",
            cache.cpu_label,
            app.psx_reg_bank_label()
        )
    } else if is_n64 {
        format!(
            " [2] CPU: {} [{}] [F3=GPR/COP0/FPU/RSP] & Breakpoints ",
            cache.cpu_label,
            app.n64_reg_bank_label()
        )
    } else if is_dc {
        format!(
            " [2] CPU: {} [{}] [F3=SH4/FPU/TLB/ARM7] & Breakpoints ",
            cache.cpu_label,
            app.dc_reg_bank_label()
        )
    } else if is_saturn {
        format!(
            " [2] CPU: {} ({}/{}) [F3=MSH2/SSH2/DSP/68k] & Breakpoints ",
            cache.cpu_label,
            cache.selected_cpu_id + 1,
            cache.cpu_count
        )
    } else if is_sega32x {
        format!(
            " [2] CPU: {} ({}/{}) [F3=68k/Z80/MSH2/SSH2] & Breakpoints ",
            cache.cpu_label,
            cache.selected_cpu_id + 1,
            cache.cpu_count
        )
    } else if is_neogeo || is_cps {
        format!(
            " [2] CPU: {} ({}/{}) [F3=68k/Z80] & Breakpoints ",
            cache.cpu_label,
            cache.selected_cpu_id + 1,
            cache.cpu_count
        )
    } else if is_ngp {
        format!(
            " [2] CPU: {} ({}/{}) [F3=TLCS-900H/Z80A] & Breakpoints ",
            cache.cpu_label,
            cache.selected_cpu_id + 1,
            cache.cpu_count
        )
    } else if is_mcd {
        format!(
            " [2] CPU: {} ({}/{}) [F3=Main68k/Sub68k/Z80] & Breakpoints ",
            cache.cpu_label,
            cache.selected_cpu_id + 1,
            cache.cpu_count
        )
    } else if is_c64 {
        if cache.cpu_count > 1 {
            format!(
                " [2] CPU: {} ({}/{}) [F3=6510/1541] & Breakpoints ",
                cache.cpu_label,
                cache.selected_cpu_id + 1,
                cache.cpu_count
            )
        } else {
            format!(
                " [2] CPU: {} ({}) Registers, Disassembly & Breakpoints ",
                cache.cpu_label, app.c64_region_label
            )
        }
    } else if is_amiga {
        format!(
            " [2] CPU: {} ({} {}) Registers, Disassembly & Breakpoints ",
            cache.cpu_label, app.amiga_model_label, app.amiga_region_label
        )
    } else if is_coleco {
        format!(
            " [2] CPU: {} ({}) Registers, Disassembly & Breakpoints ",
            cache.cpu_label, app.coleco_region_label
        )
    } else if is_atari {
        format!(
            " [2] CPU: {} (Atari {} {}) Registers, Disassembly & Breakpoints ",
            cache.cpu_label, app.atari_model_label, app.atari_region_label
        )
    } else if is_lynx {
        format!(
            " [2] CPU: {} ({}) Registers, Disassembly & Breakpoints ",
            cache.cpu_label, app.lynx_model_label
        )
    } else if is_x68k {
        if app.x68k_is_030 {
            format!(
                " [2] CPU: {} [{}] [F3=M68k/PMMU/FPU] & Breakpoints ",
                cache.cpu_label,
                app.x68k_reg_bank_label()
            )
        } else {
            format!(
                " [2] CPU: {} ({}) Registers, Disassembly & Breakpoints ",
                cache.cpu_label, app.x68k_profile_label
            )
        }
    } else if cache.cpu_count > 1 {
        format!(
            " [2] CPU: {} ({}/{}) [F3=Switch] & Breakpoints ",
            cache.cpu_label,
            cache.selected_cpu_id + 1,
            cache.cpu_count
        )
    } else if is_gba {
        let mode_lbl = if cache
            .registers
            .iter()
            .any(|r| r.name.eq_ignore_ascii_case("THUMB") && r.value != 0)
        {
            "THUMB"
        } else {
            "ARM"
        };
        format!(
            " [2] CPU: {} ({mode_lbl}) Registers, Disassembly & Breakpoints ",
            cache.cpu_label
        )
    } else if is_gb {
        let mode = if app.gb_effective_mode_label.is_empty() {
            "DMG"
        } else {
            app.gb_effective_mode_label.as_str()
        };
        format!(
            " [2] CPU: {} ({mode}) Registers, Disassembly & Breakpoints ",
            cache.cpu_label
        )
    } else if is_pce {
        let mode = if app.pce_mode_label.is_empty() {
            "PCE"
        } else {
            app.pce_mode_label.as_str()
        };
        format!(
            " [2] CPU: {} ({mode}) Registers, MPR0-7 & Breakpoints ",
            cache.cpu_label
        )
    } else if is_pc98 {
        let prof = if app.pc98_profile_label.is_empty() {
            "pc9821"
        } else {
            app.pc98_profile_label.as_str()
        };
        format!(
            " [2] CPU: {} ({prof}) Registers, Disassembly & Breakpoints ",
            cache.cpu_label
        )
    } else {
        String::from(" [2] CPU Registers, Disassembly & Breakpoints ")
    };
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::LightBlue));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let mut lines = Vec::new();

    // Register header line(s), wrapped cleanly to `inner.width` so all registers stay visible.
    if cache.registers.is_empty() {
        lines.push(Line::from(Span::styled(
            "DebugInspector not exposed by active core",
            Style::default().fg(Color::DarkGray),
        )));
    } else {
        let max_cols = usize::from(inner.width).max(32);
        let mut reg_spans = Vec::new();
        let mut col_used = 0usize;
        let bank = if is_psx {
            app.psx_reg_bank % 3
        } else if is_x68k {
            app.x68k_reg_bank % 3
        } else {
            app.psp_reg_bank % 3
        };
        let filtered_regs: Vec<&wasmulator_core_api::RegisterEntry> = if is_psp {
            match bank {
                0 => cache
                    .registers
                    .iter()
                    .filter(|r| {
                        !r.name.starts_with("$f")
                            && !r.name.starts_with('S')
                            && !r.name.starts_with("VCR_")
                            && r.name != "CYC"
                    })
                    .collect(),
                1 => cache
                    .registers
                    .iter()
                    .filter(|r| r.name == "PC" || r.name == "FCR31" || r.name.starts_with("$f"))
                    .collect(),
                _ => cache
                    .registers
                    .iter()
                    .filter(|r| {
                        r.name == "PC"
                            || r.name.starts_with("VCR_")
                            || r.name.starts_with("S0")
                            || r.name.starts_with("S1")
                    })
                    .collect(),
            }
        } else if is_psx {
            match bank {
                0 => cache
                    .registers
                    .iter()
                    .filter(|r| {
                        r.name.starts_with('$') || matches!(r.name.as_ref(), "PC" | "HI" | "LO")
                    })
                    .collect(),
                1 => cache
                    .registers
                    .iter()
                    .filter(|r| {
                        r.name.starts_with("COP0_")
                            || matches!(
                                r.name.as_ref(),
                                "PC" | "I_STAT" | "I_MASK" | "GPUSTAT" | "CYC"
                            )
                    })
                    .collect(),
                _ => cache
                    .registers
                    .iter()
                    .filter(|r| r.name == "PC" || r.name.starts_with("GTE_"))
                    .collect(),
            }
        } else if is_pce {
            cache
                .registers
                .iter()
                .filter(|r| !r.name.starts_with("MPR") && r.name != "CYC")
                .collect()
        } else if is_x68k && app.x68k_is_030 {
            match bank {
                0 => cache
                    .registers
                    .iter()
                    .filter(|r| {
                        r.name.starts_with('D')
                            || r.name.starts_with('A')
                            || matches!(
                                r.name.as_ref(),
                                "PC" | "SR" | "USP" | "ISP" | "MSP" | "VBR"
                            )
                    })
                    .collect(),
                1 => cache
                    .registers
                    .iter()
                    .filter(|r| {
                        matches!(
                            r.name.as_ref(),
                            "PC" | "VBR"
                                | "CACR"
                                | "CAAR"
                                | "TC"
                                | "CRP_HI"
                                | "CRP_LO"
                                | "SRP_HI"
                                | "SRP_LO"
                                | "TT0"
                                | "TT1"
                                | "MMUSR"
                        )
                    })
                    .collect(),
                _ => cache
                    .registers
                    .iter()
                    .filter(|r| r.name == "PC" || r.name.starts_with("FP"))
                    .collect(),
            }
        } else if is_n64 {
            match app.n64_reg_bank % 4 {
                0 => cache
                    .registers
                    .iter()
                    .filter(|r| {
                        r.name.starts_with('$') || matches!(r.name.as_ref(), "PC" | "HI" | "LO")
                    })
                    .collect(),
                1 => cache
                    .registers
                    .iter()
                    .filter(|r| r.name == "PC" || r.name.starts_with("COP0_"))
                    .collect(),
                2 => cache
                    .registers
                    .iter()
                    .filter(|r| {
                        matches!(
                            r.name.as_ref(),
                            "PC" | "FCR0"
                                | "FCR31"
                                | "MI_INTR"
                                | "MI_MASK"
                                | "VI_CTRL"
                                | "VI_ORIGIN"
                                | "VI_V_CURRENT"
                                | "AI_STATUS"
                                | "SI_STATUS"
                                | "CYC"
                        )
                    })
                    .collect(),
                _ => cache.registers.iter().collect(),
            }
        } else if is_dc {
            match app.dc_reg_bank % 4 {
                0 => cache
                    .registers
                    .iter()
                    .filter(|r| {
                        (r.name.starts_with('R') && !r.name.ends_with("_BANK"))
                            || matches!(
                                r.name.as_ref(),
                                "PC" | "PR" | "SR" | "GBR" | "VBR" | "MACH" | "MACL"
                            )
                    })
                    .collect(),
                1 => cache
                    .registers
                    .iter()
                    .filter(|r| {
                        r.name == "PC"
                            || matches!(r.name.as_ref(), "FPSCR" | "FPUL")
                            || r.name.starts_with("FR")
                            || r.name.starts_with("XF")
                    })
                    .collect(),
                2 => cache
                    .registers
                    .iter()
                    .filter(|r| {
                        matches!(
                            r.name.as_ref(),
                            "PC" | "MMUCR"
                                | "PTEH"
                                | "PTEL"
                                | "TTB"
                                | "TEA"
                                | "EXPEVT"
                                | "INTEVT"
                                | "QACR0"
                                | "QACR1"
                                | "SB_ISTNRM"
                                | "SB_ISTEXT"
                                | "SB_IML6NRM"
                                | "SB_IML4NRM"
                                | "SB_IML2NRM"
                        )
                    })
                    .collect(),
                _ => cache.registers.iter().collect(),
            }
        } else if is_pc98 {
            cache
                .registers
                .iter()
                .filter(|r| {
                    matches!(
                        r.name.as_ref(),
                        "EAX"
                            | "ECX"
                            | "EDX"
                            | "EBX"
                            | "ESP"
                            | "EBP"
                            | "ESI"
                            | "EDI"
                            | "EIP"
                            | "EFLAGS"
                            | "CS"
                            | "DS"
                            | "ES"
                            | "SS"
                            | "FS"
                            | "GS"
                    )
                })
                .collect()
        } else {
            cache.registers.iter().collect()
        };
        for r in filtered_regs {
            let w = ((r.bits as usize).max(4)).div_ceil(4);
            let label = format!("{}:", r.name);
            let val = format!("{:0w$X} ", r.value);
            let token_len = label.len() + val.len();
            if col_used > 0 && col_used + token_len > max_cols {
                lines.push(Line::from(std::mem::take(&mut reg_spans)));
                col_used = 0;
            }
            reg_spans.push(Span::styled(label, Style::default().fg(Color::Yellow)));
            reg_spans.push(Span::styled(
                val,
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ));
            col_used += token_len;
        }
        if !reg_spans.is_empty() {
            lines.push(Line::from(reg_spans));
        }
    }

    // On GB/GBC, decode SM83 Z/N/H/C flags & interrupt state cleanly.
    if is_gb && !cache.registers.is_empty() {
        let find_u32 = |name: &str| {
            cache
                .registers
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(name))
                .map(|r| r.value)
                .unwrap_or(0)
        };
        let f = find_u32("F");
        let z = usize::from((f & 0x80) != 0);
        let n = usize::from((f & 0x40) != 0);
        let h = usize::from((f & 0x20) != 0);
        let c = usize::from((f & 0x10) != 0);
        let ime = find_u32("IME");
        let ie = find_u32("IE");
        let if_reg = find_u32("IF");
        lines.push(Line::from(Span::styled(
            format!("Flags: Z:{z} N:{n} H:{h} C:{c} | IME:{ime} IE:${ie:02X} IF:${if_reg:02X}"),
            Style::default().fg(Color::LightCyan),
        )));
    }

    // On PCE / SuperGrafx, decode HuC6280 N/V/T/B/D/I/Z/C flags, clock speed, and MPR0..MPR7.
    if is_pce && !cache.registers.is_empty() {
        let find_u32 = |name: &str| {
            cache
                .registers
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(name))
                .map(|r| r.value)
                .unwrap_or(0)
        };
        let p = find_u32("P");
        let clk = if find_u32("SPD") != 0 {
            "7.16MHz"
        } else {
            "1.79MHz"
        };
        lines.push(Line::from(Span::styled(
            format!(
                "Flags: N:{} V:{} T:{} B:{} D:{} I:{} Z:{} C:{} | CLK:{clk}",
                usize::from((p & 0x80) != 0),
                usize::from((p & 0x40) != 0),
                usize::from((p & 0x20) != 0),
                usize::from((p & 0x10) != 0),
                usize::from((p & 0x08) != 0),
                usize::from((p & 0x04) != 0),
                usize::from((p & 0x02) != 0),
                usize::from((p & 0x01) != 0),
            ),
            Style::default().fg(Color::LightCyan),
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "MPR: 0:{:02X} 1:{:02X} 2:{:02X} 3:{:02X} 4:{:02X} 5:{:02X} 6:{:02X} 7:{:02X}",
                find_u32("MPR0") & 0xFF,
                find_u32("MPR1") & 0xFF,
                find_u32("MPR2") & 0xFF,
                find_u32("MPR3") & 0xFF,
                find_u32("MPR4") & 0xFF,
                find_u32("MPR5") & 0xFF,
                find_u32("MPR6") & 0xFF,
                find_u32("MPR7") & 0xFF,
            ),
            Style::default().fg(Color::LightGreen),
        )));
    }

    if is_psx && app.psx_reg_bank.is_multiple_of(3) {
        let find_r = |name: &str| {
            cache
                .registers
                .iter()
                .find(|r| r.name == name)
                .map(|r| r.value)
                .unwrap_or(0)
        };
        lines.push(Line::from(Span::styled(
            format!(
                "COP0: SR:{:08X} CAUSE:{:08X} EPC:{:08X} IRQ:{:04X}/{:04X}",
                find_r("COP0_SR"),
                find_r("COP0_CAUSE"),
                find_r("COP0_EPC"),
                find_r("I_STAT") & 0xFFFF,
                find_r("I_MASK") & 0xFFFF,
            ),
            Style::default().fg(Color::LightCyan),
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "GTE: SXY2:{:08X} OTZ:{:04X} MAC0:{:08X} FLAG:{:08X}",
                find_r("GTE_SXY2"),
                find_r("GTE_OTZ") & 0xFFFF,
                find_r("GTE_MAC0"),
                find_r("GTE_FLAG"),
            ),
            Style::default().fg(Color::LightGreen),
        )));
    }

    if is_psp && app.psp_reg_bank.is_multiple_of(3) {
        let find_r = |name: &str| {
            cache
                .registers
                .iter()
                .find(|r| r.name == name)
                .map(|r| r.value)
                .unwrap_or(0)
        };
        lines.push(Line::from(Span::styled(
            format!(
                "FPU: $f0:{:08X} $f1:{:08X} FCR31:{:08X} | VFPU: S000:{:.2} S001:{:.2} CC:{:02X}",
                find_r("$f0"),
                find_r("$f1"),
                find_r("FCR31"),
                f32::from_bits(find_r("S000")),
                f32::from_bits(find_r("S001")),
                find_r("VCR_CC") & 0x3F
            ),
            Style::default().fg(Color::LightCyan),
        )));
    }

    // On SNES, always show compact SPC700 + active coprocessor status lines when inspecting 65C816.
    if is_snes && cache.selected_cpu_id == 0 && !cache.spc_registers.is_empty() {
        let spc_summary: String = cache
            .spc_registers
            .iter()
            .take(6)
            .map(|r| {
                let w = ((r.bits as usize).max(4)).div_ceil(4);
                format!("{}:{:0w$X}", r.name, r.value)
            })
            .collect::<Vec<_>>()
            .join(" ");
        lines.push(Line::from(Span::styled(
            format!("SPC700: {spc_summary}"),
            Style::default().fg(Color::LightCyan),
        )));
    }
    if is_snes && cache.selected_cpu_id != 2 {
        if let Some(name) = &cache.coproc_name {
            let coproc_summary: String = cache
                .coproc_registers
                .iter()
                .take(5)
                .map(|r| {
                    let w = ((r.bits as usize).max(4)).div_ceil(4);
                    format!("{}:{:0w$X}", r.name, r.value)
                })
                .collect::<Vec<_>>()
                .join(" ");
            lines.push(Line::from(Span::styled(
                format!("Coproc [{name}]: {coproc_summary}"),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    if is_nds && cache.selected_cpu_id == 0 && !cache.arm7_registers.is_empty() {
        let find_a7 = |name: &str| {
            cache
                .arm7_registers
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(name))
                .map(|r| r.value)
                .unwrap_or(0)
        };
        lines.push(Line::from(Span::styled(
            format!(
                "ARM7TDMI: PC:{:08X} SP:{:08X} LR:{:08X} CPSR:{:08X} R0:{:08X}",
                find_a7("PC"),
                find_a7("SP"),
                find_a7("LR"),
                find_a7("CPSR"),
                find_a7("R0")
            ),
            Style::default().fg(Color::LightCyan),
        )));
    }

    if sys == SystemId::Pc88 && cache.selected_cpu_id == 0 && !cache.sub_z80_registers.is_empty() {
        let find_sub = |name: &str| {
            cache
                .sub_z80_registers
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(name))
                .map(|r| r.value)
                .unwrap_or(0)
        };
        lines.push(Line::from(Span::styled(
            format!(
                "Sub Z80: PC:{:04X} SP:{:04X} AF:{:04X} BC:{:04X} DE:{:04X} HL:{:04X}",
                find_sub("PC") & 0xFFFF,
                find_sub("SP") & 0xFFFF,
                find_sub("AF") & 0xFFFF,
                find_sub("BC") & 0xFFFF,
                find_sub("DE") & 0xFFFF,
                find_sub("HL") & 0xFFFF,
            ),
            Style::default().fg(Color::LightCyan),
        )));
    }

    if is_md && cache.selected_cpu_id == 0 && !cache.registers.is_empty() {
        let sr = cache
            .registers
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case("SR"))
            .map(|r| r.value)
            .unwrap_or(0);
        lines.push(Line::from(Span::styled(
            format!(
                "68k SR: T:{} S:{} IPL:{} X:{} N:{} Z:{} V:{} C:{}",
                usize::from((sr & 0x8000) != 0),
                usize::from((sr & 0x2000) != 0),
                (sr >> 8) & 7,
                usize::from((sr & 0x0010) != 0),
                usize::from((sr & 0x0008) != 0),
                usize::from((sr & 0x0004) != 0),
                usize::from((sr & 0x0002) != 0),
                usize::from((sr & 0x0001) != 0),
            ),
            Style::default().fg(Color::LightGreen),
        )));
        if !cache.md_z80_registers.is_empty() {
            let find_z = |name: &str| {
                cache
                    .md_z80_registers
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| r.value)
                    .unwrap_or(0)
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "Z80: PC:{:04X} SP:{:04X} AF:{:04X} BC:{:04X} DE:{:04X} HL:{:04X}",
                    find_z("PC") & 0xFFFF,
                    find_z("SP") & 0xFFFF,
                    find_z("AF") & 0xFFFF,
                    find_z("BC") & 0xFFFF,
                    find_z("DE") & 0xFFFF,
                    find_z("HL") & 0xFFFF,
                ),
                Style::default().fg(Color::LightCyan),
            )));
        }
    }

    if is_sms && !cache.registers.is_empty() {
        let af = cache
            .registers
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case("AF"))
            .map(|r| r.value)
            .unwrap_or(0);
        let f = af & 0xFF;
        lines.push(Line::from(Span::styled(
            format!(
                "Z80 Flags: S:{} Z:{} H:{} P/V:{} N:{} C:{}",
                usize::from((f & 0x80) != 0),
                usize::from((f & 0x40) != 0),
                usize::from((f & 0x10) != 0),
                usize::from((f & 0x04) != 0),
                usize::from((f & 0x02) != 0),
                usize::from((f & 0x01) != 0),
            ),
            Style::default().fg(Color::LightCyan),
        )));
    }

    if is_x68k && !cache.registers.is_empty() {
        let find_r = |name: &str| {
            cache
                .registers
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(name))
                .map(|r| r.value)
                .unwrap_or(0)
        };
        let sr = find_r("SR");
        lines.push(Line::from(Span::styled(
            format!(
                "68k SR: T:{} S:{} IPL:{} X:{} N:{} Z:{} V:{} C:{}",
                usize::from((sr & 0x8000) != 0),
                usize::from((sr & 0x2000) != 0),
                (sr >> 8) & 7,
                usize::from((sr & 0x0010) != 0),
                usize::from((sr & 0x0008) != 0),
                usize::from((sr & 0x0004) != 0),
                usize::from((sr & 0x0002) != 0),
                usize::from((sr & 0x0001) != 0),
            ),
            Style::default().fg(Color::LightGreen),
        )));
        if app.x68k_is_030 && app.x68k_reg_bank.is_multiple_of(3) {
            lines.push(Line::from(Span::styled(
                format!(
                    "PMMU: TC:{:08X} MMUSR:{:04X} VBR:{:08X} | FPU: FPCR:{:08X} FPSR:{:08X}",
                    find_r("TC"),
                    find_r("MMUSR") & 0xFFFF,
                    find_r("VBR"),
                    find_r("FPCR"),
                    find_r("FPSR"),
                ),
                Style::default().fg(Color::LightCyan),
            )));
        }
    }

    if is_pc98 && !cache.registers.is_empty() {
        let find_u32 = |name: &str| {
            cache
                .registers
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(name))
                .map(|r| r.value)
                .unwrap_or(0)
        };
        let fl = find_u32("EFLAGS");
        let cr0 = find_u32("CR0");
        let cr3 = find_u32("CR3");
        let fpu_sw = find_u32("FPU_SW") & 0xFFFF;
        let mode = match (cr0 & 1 != 0, cr0 & 0x8000_0000 != 0) {
            (false, _) => "REAL",
            (true, false) => "PM",
            (true, true) => "PM+PG",
        };
        lines.push(Line::from(Span::styled(
            format!(
                "x86 [{mode}]: OF:{} DF:{} IF:{} SF:{} ZF:{} AF:{} PF:{} CF:{} | CR0:{cr0:08X} CR3:{cr3:08X} FPU:{fpu_sw:04X}",
                usize::from((fl & 0x0800) != 0),
                usize::from((fl & 0x0400) != 0),
                usize::from((fl & 0x0200) != 0),
                usize::from((fl & 0x0080) != 0),
                usize::from((fl & 0x0040) != 0),
                usize::from((fl & 0x0010) != 0),
                usize::from((fl & 0x0004) != 0),
                usize::from((fl & 0x0001) != 0),
            ),
            Style::default().fg(Color::LightCyan),
        )));
    }

    if is_n64 {
        if let Some(cpu_sum) = &cache.n64_cpu_summary {
            lines.push(Line::from(Span::styled(
                format!("VR4300i: {cpu_sum}"),
                Style::default().fg(Color::LightCyan),
            )));
        }
    }

    if is_dc {
        if let Some(cpu_sum) = &cache.dc_cpu_summary {
            lines.push(Line::from(Span::styled(
                format!("SH-4: {cpu_sum}"),
                Style::default().fg(Color::LightCyan),
            )));
        }
        if cache.selected_cpu_id == 0 && !cache.dc_arm7_registers.is_empty() {
            let find_a = |name: &str| {
                cache
                    .dc_arm7_registers
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| r.value)
                    .unwrap_or(0)
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "ARM7DI AICA: PC:{:08X} SP:{:08X} CPSR:{:08X} RST:{} CH:{}",
                    find_a("PC"),
                    find_a("SP"),
                    find_a("CPSR"),
                    find_a("ARM_RESET"),
                    find_a("ACTIVE_CH"),
                ),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    if is_saturn {
        if let Some(cpu_sum) = &cache.saturn_cpu_summary {
            lines.push(Line::from(Span::styled(
                format!("Quad-CPU: {cpu_sum}"),
                Style::default().fg(Color::LightCyan),
            )));
        }
        if cache.selected_cpu_id == 0 && !cache.saturn_slave_registers.is_empty() {
            let find_r = |regs: &[wasmulator_core_api::RegisterEntry], name: &str| {
                regs.iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| r.value)
                    .unwrap_or(0)
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "SSH2:PC:{:08X} SR:{:04X} | DSP:PC:{:02X} | 68k:PC:{:06X} SLOTS:{}",
                    find_r(&cache.saturn_slave_registers, "PC"),
                    find_r(&cache.saturn_slave_registers, "SR") & 0xFFFF,
                    find_r(&cache.saturn_dsp_registers, "PC") & 0xFF,
                    find_r(&cache.saturn_m68k_registers, "PC") & 0x000F_FFFF,
                    find_r(&cache.saturn_m68k_registers, "ACTIVE_SLOTS"),
                ),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    if is_sega32x {
        if let Some(cpu_sum) = &cache.sega32x_cpu_summary {
            lines.push(Line::from(Span::styled(
                format!("Quad-CPU: {cpu_sum}"),
                Style::default().fg(Color::LightCyan),
            )));
        }
        if cache.selected_cpu_id == 0 && !cache.sega32x_msh2_registers.is_empty() {
            let find_r = |regs: &[wasmulator_core_api::RegisterEntry], name: &str| {
                regs.iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| r.value)
                    .unwrap_or(0)
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "Z80:PC:{:04X} | MSH2:PC:{:08X} SR:{:04X} | SSH2:PC:{:08X} SR:{:04X}",
                    find_r(&cache.sega32x_z80_registers, "PC") & 0xFFFF,
                    find_r(&cache.sega32x_msh2_registers, "PC"),
                    find_r(&cache.sega32x_msh2_registers, "SR") & 0xFFFF,
                    find_r(&cache.sega32x_ssh2_registers, "PC"),
                    find_r(&cache.sega32x_ssh2_registers, "SR") & 0xFFFF,
                ),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    if is_neogeo {
        if let Some(cpu_sum) = &cache.neogeo_cpu_summary {
            lines.push(Line::from(Span::styled(
                format!("Dual-CPU: {cpu_sum}"),
                Style::default().fg(Color::LightCyan),
            )));
        }
        if cache.selected_cpu_id == 0 && !cache.neogeo_z80_registers.is_empty() {
            let find_r = |regs: &[wasmulator_core_api::RegisterEntry], name: &str| {
                regs.iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| r.value)
                    .unwrap_or(0)
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "Z80A: PC:{:04X} AF:{:04X} BC:{:04X} DE:{:04X} HL:{:04X} SP:{:04X}",
                    find_r(&cache.neogeo_z80_registers, "PC") & 0xFFFF,
                    find_r(&cache.neogeo_z80_registers, "AF") & 0xFFFF,
                    find_r(&cache.neogeo_z80_registers, "BC") & 0xFFFF,
                    find_r(&cache.neogeo_z80_registers, "DE") & 0xFFFF,
                    find_r(&cache.neogeo_z80_registers, "HL") & 0xFFFF,
                    find_r(&cache.neogeo_z80_registers, "SP") & 0xFFFF,
                ),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    if is_cps {
        if let Some(cpu_sum) = &cache.cps_cpu_summary {
            lines.push(Line::from(Span::styled(
                format!("Dual-CPU: {cpu_sum}"),
                Style::default().fg(Color::LightCyan),
            )));
        }
        if cache.selected_cpu_id == 0 && !cache.cps_z80_registers.is_empty() {
            let find_r = |regs: &[wasmulator_core_api::RegisterEntry], name: &str| {
                regs.iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| r.value)
                    .unwrap_or(0)
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "Z80A: PC:{:04X} AF:{:04X} BC:{:04X} DE:{:04X} HL:{:04X} SP:{:04X}",
                    find_r(&cache.cps_z80_registers, "PC") & 0xFFFF,
                    find_r(&cache.cps_z80_registers, "AF") & 0xFFFF,
                    find_r(&cache.cps_z80_registers, "BC") & 0xFFFF,
                    find_r(&cache.cps_z80_registers, "DE") & 0xFFFF,
                    find_r(&cache.cps_z80_registers, "HL") & 0xFFFF,
                    find_r(&cache.cps_z80_registers, "SP") & 0xFFFF,
                ),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    if is_ws {
        if let Some(cpu_sum) = &cache.ws_cpu_summary {
            lines.push(Line::from(Span::styled(
                cpu_sum.clone(),
                Style::default().fg(Color::LightCyan),
            )));
        }
    }

    if is_ngp {
        if let Some(cpu_sum) = &cache.ngp_cpu_summary {
            lines.push(Line::from(Span::styled(
                format!("Dual-CPU: {cpu_sum}"),
                Style::default().fg(Color::LightCyan),
            )));
        }
        if cache.selected_cpu_id == 0 && !cache.ngp_z80_registers.is_empty() {
            let find_r = |regs: &[wasmulator_core_api::RegisterEntry], name: &str| {
                regs.iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| r.value)
                    .unwrap_or(0)
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "Z80A: PC:{:04X} AF:{:04X} BC:{:04X} DE:{:04X} HL:{:04X} SP:{:04X}",
                    find_r(&cache.ngp_z80_registers, "PC") & 0xFFFF,
                    find_r(&cache.ngp_z80_registers, "AF") & 0xFFFF,
                    find_r(&cache.ngp_z80_registers, "BC") & 0xFFFF,
                    find_r(&cache.ngp_z80_registers, "DE") & 0xFFFF,
                    find_r(&cache.ngp_z80_registers, "HL") & 0xFFFF,
                    find_r(&cache.ngp_z80_registers, "SP") & 0xFFFF,
                ),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    if is_vb {
        if let Some(cpu_sum) = &cache.vb_cpu_summary {
            lines.push(Line::from(Span::styled(
                cpu_sum.clone(),
                Style::default().fg(Color::LightRed),
            )));
        }
    }

    if is_dos {
        if let Some(cpu_sum) = &cache.dos_cpu_summary {
            lines.push(Line::from(Span::styled(
                cpu_sum.clone(),
                Style::default().fg(Color::LightCyan),
            )));
        }
    }

    if is_fmtowns {
        if let Some(cpu_sum) = &cache.fmtowns_cpu_summary {
            lines.push(Line::from(Span::styled(
                cpu_sum.clone(),
                Style::default().fg(Color::LightCyan),
            )));
        }
    }

    if is_mcd {
        if let Some(cpu_sum) = &cache.mcd_cpu_summary {
            lines.push(Line::from(Span::styled(
                format!("Triple-CPU: {cpu_sum}"),
                Style::default().fg(Color::LightCyan),
            )));
        }
        if cache.selected_cpu_id == 0 && !cache.mcd_sub68k_registers.is_empty() {
            let find_r = |regs: &[wasmulator_core_api::RegisterEntry], name: &str| {
                regs.iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| r.value)
                    .unwrap_or(0)
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "Sub68k:PC:{:06X} SR:{:04X} | Z80:PC:{:04X} AF:{:04X}",
                    find_r(&cache.mcd_sub68k_registers, "PC") & 0x00FF_FFFF,
                    find_r(&cache.mcd_sub68k_registers, "SR") & 0xFFFF,
                    find_r(&cache.mcd_z80_registers, "PC") & 0xFFFF,
                    find_r(&cache.mcd_z80_registers, "AF") & 0xFFFF,
                ),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    if is_c64 {
        if let Some(cpu_sum) = &cache.c64_cpu_summary {
            lines.push(Line::from(Span::styled(
                cpu_sum.clone(),
                Style::default().fg(Color::LightCyan),
            )));
        }
        if cache.selected_cpu_id == 0 && !cache.c64_1541_registers.is_empty() {
            let find_r = |regs: &[wasmulator_core_api::RegisterEntry], name: &str| {
                regs.iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| r.value)
                    .unwrap_or(0)
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "1541 6502: PC:{:04X} A:{:02X} X:{:02X} Y:{:02X} SP:{:02X} P:{:02X}",
                    find_r(&cache.c64_1541_registers, "PC") & 0xFFFF,
                    find_r(&cache.c64_1541_registers, "A") & 0xFF,
                    find_r(&cache.c64_1541_registers, "X") & 0xFF,
                    find_r(&cache.c64_1541_registers, "Y") & 0xFF,
                    find_r(&cache.c64_1541_registers, "SP") & 0xFF,
                    find_r(&cache.c64_1541_registers, "P") & 0xFF,
                ),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    if is_amiga {
        if let Some(cpu_sum) = &cache.amiga_cpu_summary {
            lines.push(Line::from(Span::styled(
                cpu_sum.clone(),
                Style::default().fg(Color::LightCyan),
            )));
        }
        if !cache.registers.is_empty() {
            let sr = cache
                .registers
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("SR"))
                .map(|r| r.value)
                .unwrap_or(0);
            lines.push(Line::from(Span::styled(
                format!(
                    "68k SR: T:{} S:{} IPL:{} X:{} N:{} Z:{} V:{} C:{}",
                    usize::from((sr & 0x8000) != 0),
                    usize::from((sr & 0x2000) != 0),
                    (sr >> 8) & 7,
                    usize::from((sr & 0x0010) != 0),
                    usize::from((sr & 0x0008) != 0),
                    usize::from((sr & 0x0004) != 0),
                    usize::from((sr & 0x0002) != 0),
                    usize::from((sr & 0x0001) != 0),
                ),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    let addr_w = if is_nds
        || is_psp
        || is_gba
        || is_psx
        || is_pc98
        || is_dc
        || is_saturn
        || is_vb
        || is_dos
        || is_fmtowns
        || (is_sega32x && matches!(cache.selected_cpu_id, 2 | 3))
        || (is_n64 && cache.selected_cpu_id == 0)
        || (is_x68k && app.x68k_is_030)
        || (is_amiga && app.amiga_is_a1200)
    {
        8
    } else if ((is_snes || is_md || is_sega32x || is_neogeo || is_cps || is_ngp)
        && cache.selected_cpu_id != 1)
        || (is_mcd && matches!(cache.selected_cpu_id, 0 | 1))
        || is_x68k
        || is_amiga
    {
        6
    } else {
        4
    };
    lines.push(Line::from(Span::styled(
        format!(
            "Breakpoints ({}) [b=toggle at PC]:",
            cache.breakpoints.len()
        ),
        Style::default().fg(Color::DarkGray),
    )));
    if !cache.breakpoints.is_empty() {
        let bp_list: Vec<String> = cache
            .breakpoints
            .iter()
            .take(6)
            .map(|bp| format!("#{}:${:0addr_w$X}", bp.id, bp.addr))
            .collect();
        lines.push(Line::from(Span::styled(
            format!("  {}", bp_list.join("  ")),
            Style::default().fg(Color::Red),
        )));
    }

    // Disassembly lines
    for dl in &cache.disassembly {
        let is_pc = dl.addr == cache.pc;
        let has_bp = cache
            .breakpoints
            .iter()
            .any(|bp| bp.cpu_id == cache.selected_cpu_id && bp.addr == dl.addr);
        let prefix = match (is_pc, has_bp) {
            (true, true) => "*>",
            (true, false) => "->",
            (false, true) => "* ",
            (false, false) => "  ",
        };
        let bytes_str: String = dl.bytes[..dl.byte_len as usize]
            .iter()
            .map(|b| format!("{b:02X}"))
            .collect::<Vec<_>>()
            .join(" ");
        let style = if is_pc {
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else if has_bp {
            Style::default().fg(Color::Red)
        } else {
            Style::default().fg(Color::Gray)
        };
        lines.push(Line::from(Span::styled(
            format!(
                "{prefix}${:0addr_w$X}  {:<11} {}",
                dl.addr, bytes_str, dl.text
            ),
            style,
        )));
    }

    frame.render_widget(Paragraph::new(lines), inner);
}

/// Panel 3: Memory Hex & Interactive RAM Cheat Search.
fn render_memory_cheat_panel(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let region_label = app
        .inspector_cache
        .regions
        .get(app.selected_region_idx)
        .map(|r| format!("{} (${:04X}, {}B)", r.name, r.base_addr, r.size))
        .unwrap_or_else(|| String::from("None"));
    let title = format!(
        " [3] Memory Hex ({region_label}) & Cheats ({}) ",
        app.cheats.table().entries().len()
    );
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Green));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let split = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(68), Constraint::Percentage(32)])
        .split(inner);

    // Left: Hex + ASCII rows
    let selected_region = app.inspector_cache.regions.get(app.selected_region_idx);
    let base_addr = selected_region
        .map(|r| r.base_addr.saturating_add(app.mem_scroll_offset))
        .unwrap_or(0);
    let addr_w =
        if selected_region.is_some_and(|r| r.base_addr > 0x00FF_FFFF || r.size > 0x0100_0000) {
            8
        } else if selected_region.is_some_and(|r| r.base_addr > 0xFFFF || r.size > 0x10000) {
            6
        } else {
            4
        };
    let mut hex_lines = Vec::new();
    for (row_idx, chunk) in app.inspector_cache.memory_slice.chunks(16).enumerate() {
        let addr = base_addr.saturating_add((row_idx * 16) as u32);
        let hex: String = chunk
            .iter()
            .map(|b| format!("{b:02X}"))
            .collect::<Vec<_>>()
            .join(" ");
        let ascii: String = chunk
            .iter()
            .map(|&b| {
                if (0x20..=0x7E).contains(&b) {
                    b as char
                } else {
                    '.'
                }
            })
            .collect();
        hex_lines.push(Line::from(vec![
            Span::styled(
                format!("{addr:0addr_w$X}: "),
                Style::default().fg(Color::Yellow),
            ),
            Span::raw(format!("{hex:<47} ")),
            Span::styled(ascii, Style::default().fg(Color::DarkGray)),
        ]));
    }
    frame.render_widget(Paragraph::new(hex_lines), split[0]);

    // Right: RAM Search & Active Cheats
    let mut cheat_lines = Vec::new();
    let cands = app.ram_searcher.candidates();
    cheat_lines.push(Line::from(Span::styled(
        format!("RAM Search ({} hits)", cands.len()),
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )));
    cheat_lines.push(Line::from(Span::styled(
        "0:rst =:eq +:inc -:dec !:chg",
        Style::default().fg(Color::DarkGray),
    )));
    for cand in cands.iter().take(5) {
        cheat_lines.push(Line::from(format!(
            "${:04X}: {:02X}->{:02X}",
            cand.offset, cand.previous, cand.current
        )));
    }
    cheat_lines.push(Line::from(Span::styled(
        format!("Cheats ({}) [c=add]", app.cheats.table().entries().len()),
        Style::default()
            .fg(Color::Magenta)
            .add_modifier(Modifier::BOLD),
    )));
    for entry in app.cheats.table().entries().iter().take(4) {
        let mark = if entry.enabled { "+" } else { "-" };
        cheat_lines.push(Line::from(format!("[{mark}] {}", entry.raw_code)));
    }
    frame.render_widget(Paragraph::new(cheat_lines), split[1]);
}

/// Panel 4: PPU / VDP / VRAM / Slots / Palette / OAM Viewer (`VideoDebugSnapshot`).
fn render_video_panel(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let v = &app.inspector_cache.video;
    let sys = app.machine.descriptor().id;
    let is_msx = sys == SystemId::Msx;
    let is_snes = sys == SystemId::Snes;
    let is_nds = sys == SystemId::Nds;
    let is_psp = sys == SystemId::Psp;
    let is_gba = sys == SystemId::Gba;
    let is_gb = sys == SystemId::Gb;
    let is_psx = sys == SystemId::Psx;
    let is_pce = sys == SystemId::Pce;
    let is_pc88 = sys == SystemId::Pc88;
    let is_md = sys == SystemId::Md;
    let is_sms = sys == SystemId::Sms;
    let is_x68k = sys == SystemId::X68k;
    let is_pc98 = sys == SystemId::Pc98;
    let is_n64 = sys == SystemId::N64;
    let is_dc = sys == SystemId::Dc;
    let is_saturn = sys == SystemId::Saturn;
    let is_sega32x = sys == SystemId::Sega32x;
    let is_neogeo = sys == SystemId::NeoGeo;
    let is_cps = sys == SystemId::Cps;
    let is_ws = sys == SystemId::Ws;
    let is_ngp = sys == SystemId::Ngp;
    let is_vb = sys == SystemId::Vb;
    let is_dos = sys == SystemId::Dos;
    let is_fmtowns = sys == SystemId::FmTowns;
    let is_mcd = sys == SystemId::Mcd;
    let is_c64 = sys == SystemId::C64;
    let is_amiga = sys == SystemId::Amiga;
    let is_coleco = sys == SystemId::Coleco;
    let is_atari = sys == SystemId::Atari;
    let is_lynx = sys == SystemId::Lynx;
    let title = if is_msx {
        format!(
            " [4] VDP / VRAM / Slots / Palette (SL:{:03} DOT:{:03}) ",
            v.scanline, v.dot
        )
    } else if is_x68k {
        format!(
            " [4] X68k CRTC / Vicon / Cynthia / OPM / CoW (SL:{:03}) [5-9=Layers] ",
            v.scanline
        )
    } else if is_md {
        format!(
            " [4] MD VDP / CRAM / YM2612 / PSG (SL:{:03} DOT:{:03}) ",
            v.scanline, v.dot
        )
    } else if is_sms {
        format!(
            " [4] SMS/GG VDP / CRAM / PSG / YM2413 (SL:{:03} DOT:{:03}) ",
            v.scanline, v.dot
        )
    } else if is_pc88 {
        format!(
            " [4] PC-88 GVRAM / TVRAM / ALU / OPN / FDD (SL:{:03}) ",
            v.scanline
        )
    } else if is_pc98 {
        String::from(" [4] PC-98 GDC / GRCG / EGC / PEGC / OPNA / CoW ")
    } else if is_n64 {
        format!(
            " [4] N64 VR4300i / COP0-TLB / RSP / RDP / VI / 4P-IO (SL:{:03}) ",
            v.scanline
        )
    } else if is_dc {
        format!(
            " [4] DC PVR2 TA / OIT / AICA / GD-ROM / VMU LCD 48x32 (SL:{:03}) ",
            v.scanline
        )
    } else if is_saturn {
        format!(
            " [4] Saturn VDP1 / VDP2 / SCSP / CD-Block / SCU (SL:{:03} DOT:{:03}) ",
            v.scanline, v.dot
        )
    } else if is_sega32x {
        format!(
            " [4] 32X MARS COMM / SuperVDP / MD VDP / PWM+YM2612 (SL:{:03}) ",
            v.scanline
        )
    } else if is_neogeo {
        format!(
            " [4] Neo Geo LSPC2 / Fix / Palette / YM2610 (SL:{:03}) ",
            v.scanline
        )
    } else if is_cps {
        format!(
            " [4] {} PPU / Scroll1-3 / Obj / Audio / EEPROM (SL:{:03}) ",
            app.cps_board_label, v.scanline
        )
    } else if is_ws {
        format!(
            " [4] WS PPU / Scr1-2 / Spr / 4Ch+HyperVoice / TATE (SL:{:03}) ",
            v.scanline
        )
    } else if is_ngp {
        format!(
            " [4] {} K1GE/K2GE / Plane1-2 / Spr / T6W28+DAC (SL:{:03}) ",
            app.ngp_model_label, v.scanline
        )
    } else if is_vb {
        format!(
            " [4] VB VIP 32-Worlds / Stereo / VSU 6-Ch (SL:{:03}) ",
            v.scanline
        )
    } else if is_dos {
        String::from(" [4] DOS CGA/EGA/VGA/VBE / OPL3+SB16 / CoW HDD / FDD ")
    } else if is_fmtowns {
        String::from(" [4] FM Towns CRTC / 1024-Spr / RF5C68+YM2612 / SCSI CoW / CMOS ")
    } else if is_mcd {
        format!(
            " [4] Mega-CD GateArray / ASIC / RF5C164 / BRAM (SL:{:03}) ",
            v.scanline
        )
    } else if is_c64 {
        format!(
            " [4] C64 VIC-II / SID {} / CIA1-2 / 1541 (SL:{:03}) ",
            app.c64_sid_label, v.scanline
        )
    } else if is_amiga {
        format!(
            " [4] {} Copper / Blitter / Denise-Lisa / Paula / CoW (SL:{:03}) ",
            app.amiga_model_label, v.scanline
        )
    } else if is_coleco {
        format!(
            " [4] ColecoVision TMS9918A / SN76489 / SGM / OS7 (SL:{:03}) ",
            v.scanline
        )
    } else if is_atari {
        format!(
            " [4] Atari {} {} / RIOT / POKEY (SL:{:03}) ",
            app.atari_model_label,
            if app.atari_is_7800 { "MARIA" } else { "TIA" },
            v.scanline
        )
    } else if is_lynx {
        format!(
            " [4] Atari Lynx Suzy SCB / Mikey LCD / Stereo (SL:{:03}) ",
            v.scanline
        )
    } else if is_snes {
        format!(
            " [4] S-PPU / VRAM / CGRAM / OAM (SL:{:03} DOT:{:03}) [5-9=BG/OBJ] ",
            v.scanline, v.dot
        )
    } else if is_nds {
        format!(
            " [4] NDS 2D/3D GX / VRAM / PAL / OAM (SL:{:03} DOT:{:03}) [5-9=BG/OBJ] ",
            v.scanline, v.dot
        )
    } else if is_psp {
        let vcnt = v
            .extra_registers
            .iter()
            .find(|r| r.name == "DISP_VCOUNT")
            .map(|r| r.value)
            .unwrap_or(0);
        format!(" [4] PSP GE 3D / Display / HLE Kernel (VCNT:{vcnt}) ")
    } else if is_psx {
        String::from(" [4] PSX GPU VRAM / SPU / CD-ROM / SIO0 ")
    } else if is_gba {
        format!(
            " [4] GBA PPU / VRAM / PAL / OAM (SL:{:03} DOT:{:03}) [5-9=BG/OBJ] ",
            v.scanline, v.dot
        )
    } else if is_gb {
        format!(
            " [4] GB/GBC PPU / VRAM / MBC / PAL / OAM (SL:{:03} DOT:{:03}) ",
            v.scanline, v.dot
        )
    } else if is_pce {
        let prefix = if app.pce_mode_label == "SuperGrafx" {
            "SGX VDC1+VDC2 / VPC / VCE / PSG / BRAM"
        } else {
            "PCE VDC / VCE / PSG / BRAM / CD-ROM2"
        };
        format!(" [4] {prefix} (SL:{:03}) ", v.scanline)
    } else {
        format!(
            " [4] PPU / VRAM / Palette / OAM (SL:{:03} DOT:{:03}) ",
            v.scanline, v.dot
        )
    };
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Magenta));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let mut lines = Vec::new();

    // PSX GPU VRAM, 24-ch SPU, CD-ROM drive, and SIO0 controller / Memory Card telemetry
    if is_psx {
        if let Some(vram) = &app.inspector_cache.psx_vram_summary {
            lines.push(Line::from(Span::styled(
                format!("VRAM: {vram}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(spu) = &app.inspector_cache.psx_spu_summary {
            lines.push(Line::from(Span::styled(
                format!("SPU : {spu}"),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(cd) = &app.inspector_cache.psx_cdrom_summary {
            lines.push(Line::from(Span::styled(
                format!("CD  : {cd}"),
                Style::default().fg(Color::Yellow),
            )));
        }
        if let Some(sio) = &app.inspector_cache.psx_sio_summary {
            lines.push(Line::from(Span::styled(
                format!("SIO0: {sio}"),
                Style::default().fg(Color::Cyan),
            )));
        }
    }

    // PCE / SuperGrafx VDC/VPC/VCE, 6-ch PSG, BRAM, and CD-ROM² SCSI telemetry
    if is_pce {
        if let Some(vdc) = &app.inspector_cache.pce_vdc_summary {
            lines.push(Line::from(Span::styled(
                vdc.clone(),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(psg) = &app.inspector_cache.pce_psg_summary {
            lines.push(Line::from(Span::styled(
                psg.clone(),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(cd) = &app.inspector_cache.pce_cdrom_summary {
            lines.push(Line::from(Span::styled(
                cd.clone(),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // PC-8801 GVRAM/TVRAM/Palette/ALU, OPN/OPNA Audio, and Dual FDD / Cassette telemetry
    if is_pc88 {
        if let Some(vid) = &app.inspector_cache.pc88_video_summary {
            lines.push(Line::from(Span::styled(
                format!("VID : {vid}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.pc88_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("OPN : {aud}"),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(sto) = &app.inspector_cache.pc88_storage_summary {
            lines.push(Line::from(Span::styled(
                format!("FDD : {sto}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // Mega Drive YM7101 VDP, YM2612 FM, SN76489 PSG, and Z80 Sound Bus telemetry
    if is_md {
        if let Some(vdp) = &app.inspector_cache.md_vdp_summary {
            lines.push(Line::from(Span::styled(
                vdp.clone(),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.md_audio_summary {
            lines.push(Line::from(Span::styled(
                aud.clone(),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            )));
        }
    }

    // SMS / Game Gear Mode 4 / TMS9918A VDP, SN76489 PSG, and YM2413 FM Sound Unit telemetry
    if is_sms {
        if let Some(vdp) = &app.inspector_cache.sms_vdp_summary {
            lines.push(Line::from(Span::styled(
                vdp.clone(),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.sms_audio_summary {
            lines.push(Line::from(Span::styled(
                aud.clone(),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            )));
        }
    }

    // Sharp X68000 / X68030 CRTC/Vicon/Cynthia, YM2151 OPM + MSM6258 ADPCM/DMAC, and FDD/CoW HDD telemetry
    if is_x68k {
        if let Some(vid) = &app.inspector_cache.x68k_video_summary {
            lines.push(Line::from(Span::styled(
                format!("VID : {vid}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        let on = |b: bool| if b { "ON" } else { "OFF" };
        lines.push(Line::from(Span::styled(
            format!(
                "Mask: 5:TXT[{}] 6:GVR[{}] 7:BG[{}] 8:SPR[{}] 9:128S[{}]",
                on(app.x68k_text_enabled),
                on(app.x68k_gvram_enabled),
                on(app.x68k_bg_enabled),
                on(app.x68k_sprites_enabled),
                on(app.x68k_extended_sprites),
            ),
            Style::default()
                .fg(Color::LightGreen)
                .add_modifier(Modifier::BOLD),
        )));
        if let Some(aud) = &app.inspector_cache.x68k_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("AUD : {aud}"),
                Style::default().fg(Color::Yellow),
            )));
        }
        if let Some(sto) = &app.inspector_cache.x68k_storage_summary {
            lines.push(Line::from(Span::styled(
                format!("STO : {sto}"),
                Style::default().fg(Color::Cyan),
            )));
        }
    }

    // NEC PC-9801 / PC-9821 GDC/GRCG/EGC/PEGC, OPN/86/CS4231 Audio, and FDD/CoW HDD/JIT telemetry
    if is_pc98 {
        if let Some(vid) = &app.inspector_cache.pc98_video_summary {
            lines.push(Line::from(Span::styled(
                format!("VID : {vid}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.pc98_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("SND : {aud}"),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(sto) = &app.inspector_cache.pc98_storage_summary {
            lines.push(Line::from(Span::styled(
                format!("STO : {sto}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // Nintendo 64 VR4300i/COP0-TLB, RCP (RSP/RDP), VI/AI/RDRAM, and 4P/Analog/Rumble/Save telemetry
    if is_n64 {
        if let Some(cpu) = &app.inspector_cache.n64_cpu_summary {
            lines.push(Line::from(Span::styled(
                format!("CPU : {cpu}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(rcp) = &app.inspector_cache.n64_rcp_summary {
            lines.push(Line::from(Span::styled(
                format!("RCP : {rcp}"),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(vi_ai) = &app.inspector_cache.n64_vi_ai_summary {
            lines.push(Line::from(Span::styled(
                format!("VI  : {vi_ai}"),
                Style::default().fg(Color::Yellow),
            )));
        }
        if let Some(io) = &app.inspector_cache.n64_io_summary {
            lines.push(Line::from(Span::styled(
                format!("IO  : {io}"),
                Style::default().fg(Color::Cyan),
            )));
        }
    }

    // Sega Dreamcast SH-4/TA/PVR2/AICA/GD-ROM/Maple telemetry + live 48×32 VMU LCD (display_id = 1)
    if is_dc {
        if let Some(pvr2) = &app.inspector_cache.dc_pvr2_summary {
            lines.push(Line::from(Span::styled(
                format!("PVR2: {pvr2}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aica_gd) = &app.inspector_cache.dc_aica_gdrom_summary {
            lines.push(Line::from(Span::styled(
                format!("SND : {aica_gd}"),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(maple) = &app.inspector_cache.dc_maple_vmu_summary {
            lines.push(Line::from(Span::styled(
                format!("IO  : {maple}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // Sega Saturn VDP1 Virtual RTT, VDP2 NBG0-3/RBG0-1, SCSP 32-ch, CD-Block & SCU telemetry
    if is_saturn {
        if let Some(vdp1) = &app.inspector_cache.saturn_vdp1_summary {
            lines.push(Line::from(Span::styled(
                format!("VDP1: {vdp1}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(vdp2) = &app.inspector_cache.saturn_vdp2_summary {
            lines.push(Line::from(Span::styled(
                format!("VDP2: {vdp2}"),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(scsp_cd) = &app.inspector_cache.saturn_scsp_cd_summary {
            lines.push(Line::from(Span::styled(
                format!("IO  : {scsp_cd}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // Sega 32X MARS COMM0-7/DREQ FIFO, SuperVDP/MD VDP compositor, and PWM+YM2612+PSG telemetry
    if is_sega32x {
        if let Some(mars) = &app.inspector_cache.sega32x_mars_comm_summary {
            lines.push(Line::from(Span::styled(
                format!("MARS: {mars}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(vdp) = &app.inspector_cache.sega32x_vdp_summary {
            lines.push(Line::from(Span::styled(
                format!("VDP : {vdp}"),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.sega32x_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("SND : {aud}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // SNK Neo Geo LSPC2 & YM2610 telemetry
    if is_neogeo {
        if let Some(lspc2) = &app.inspector_cache.neogeo_lspc2_summary {
            lines.push(Line::from(Span::styled(
                format!("VID : {lspc2}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.neogeo_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("SND : {aud}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // Capcom CPS-1 / CPS-2 PPU, TATE & Audio/EEPROM telemetry
    if is_cps {
        if let Some(ppu) = &app.inspector_cache.cps_ppu_summary {
            lines.push(Line::from(Span::styled(
                format!("VID : {ppu}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.cps_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("SND : {aud}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // Bandai WonderSwan / Color PPU, TATE & APU telemetry
    if is_ws {
        if let Some(ppu) = &app.inspector_cache.ws_ppu_summary {
            lines.push(Line::from(Span::styled(
                format!("VID : {ppu}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.ws_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("SND : {aud}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // SNK Neo Geo Pocket / Color K1GE/K2GE & T6W28/DAC telemetry
    if is_ngp {
        if let Some(ppu) = &app.inspector_cache.ngp_ppu_summary {
            lines.push(Line::from(Span::styled(
                format!("VID : {ppu}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.ngp_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("SND : {aud}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // Nintendo Virtual Boy VIP Stereoscopic & VSU telemetry
    if is_vb {
        if let Some(vip) = &app.inspector_cache.vb_vip_summary {
            lines.push(Line::from(Span::styled(
                format!("VIP : {vip}"),
                Style::default()
                    .fg(Color::LightRed)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(vsu) = &app.inspector_cache.vb_vsu_summary {
            lines.push(Line::from(Span::styled(
                format!("VSU : {vsu}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // IBM PC / MS-DOS VGA/VBE, OPL3/SB16 & CoW HDD/FDD telemetry
    if is_dos {
        if let Some(vid) = &app.inspector_cache.dos_video_summary {
            lines.push(Line::from(Span::styled(
                format!("VID : {vid}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.dos_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("SND : {aud}"),
                Style::default().fg(Color::Yellow),
            )));
        }
        if let Some(sto) = &app.inspector_cache.dos_storage_summary {
            lines.push(Line::from(Span::styled(
                format!("STO : {sto}"),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    // Fujitsu FM Towns CRTC/Sprites, RF5C68/YM2612 & SCSI CoW/CMOS telemetry
    if is_fmtowns {
        if let Some(vid) = &app.inspector_cache.fmtowns_video_summary {
            lines.push(Line::from(Span::styled(
                format!("VID : {vid}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.fmtowns_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("SND : {aud}"),
                Style::default().fg(Color::Yellow),
            )));
        }
        if let Some(sto) = &app.inspector_cache.fmtowns_storage_summary {
            lines.push(Line::from(Span::styled(
                format!("STO : {sto}"),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    // Sega Mega-CD Gate Array IPC / ASIC, RF5C164/YM2612 & BRAM telemetry
    if is_mcd {
        if let Some(asic) = &app.inspector_cache.mcd_asic_summary {
            lines.push(Line::from(Span::styled(
                format!("ASIC: {asic}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.mcd_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("SND : {aud}"),
                Style::default().fg(Color::Yellow),
            )));
        }
        if let Some(sto) = &app.inspector_cache.mcd_storage_summary {
            lines.push(Line::from(Span::styled(
                format!("BRAM: {sto}"),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    // Commodore 64 VIC-II, MOS 6581/8580 SID, CIA 6526 & 1541/EasyFlash/Tape telemetry
    if is_c64 {
        if let Some(vic) = &app.inspector_cache.c64_vic_summary {
            lines.push(Line::from(Span::styled(
                format!("VIC : {vic}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(sid) = &app.inspector_cache.c64_sid_summary {
            lines.push(Line::from(Span::styled(
                format!("SID : {sid}"),
                Style::default().fg(Color::Yellow),
            )));
        }
        if let Some(sto) = &app.inspector_cache.c64_storage_summary {
            lines.push(Line::from(Span::styled(
                format!("STO : {sto}"),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    // Commodore Amiga 500/1200 Agnus/Alice Copper+Blitter, Denise/Lisa, Paula & DF0-DF3/CoW HDD telemetry
    if is_amiga {
        if let Some(chip) = &app.inspector_cache.amiga_chipset_summary {
            lines.push(Line::from(Span::styled(
                format!("VID : {chip}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(paula) = &app.inspector_cache.amiga_paula_summary {
            lines.push(Line::from(Span::styled(
                format!("AUD : {paula}"),
                Style::default().fg(Color::Yellow),
            )));
        }
        if let Some(sto) = &app.inspector_cache.amiga_storage_summary {
            lines.push(Line::from(Span::styled(
                format!("STO : {sto}"),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    // ColecoVision TMS9918A VDP, SN76489 / SGM AY-3-8910 & MegaCart/EEPROM telemetry
    if is_coleco {
        if let Some(vdp) = &app.inspector_cache.coleco_vdp_summary {
            lines.push(Line::from(Span::styled(
                format!("VDP : {vdp}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.coleco_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("AUD : {aud}"),
                Style::default().fg(Color::Yellow),
            )));
        }
        if let Some(io) = &app.inspector_cache.coleco_io_summary {
            lines.push(Line::from(Span::styled(
                format!("I/O : {io}"),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    // Atari 2600/7800 TIA/MARIA, RIOT, POKEY & HSC/SaveKey telemetry
    if is_atari {
        if let Some(vid) = &app.inspector_cache.atari_video_summary {
            lines.push(Line::from(Span::styled(
                format!("VID : {vid}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(aud) = &app.inspector_cache.atari_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("AUD : {aud}"),
                Style::default().fg(Color::Yellow),
            )));
        }
        if let Some(io) = &app.inspector_cache.atari_io_summary {
            lines.push(Line::from(Span::styled(
                format!("I/O : {io}"),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    // Atari Lynx Suzy SCB blitter, Mikey 12-bit LCD/TATE & 4-ch stereo audio telemetry
    if is_lynx {
        if let Some(suzy) = &app.inspector_cache.lynx_suzy_summary {
            lines.push(Line::from(Span::styled(
                format!("SUZY: {suzy}"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        if let Some(mikey) = &app.inspector_cache.lynx_mikey_summary {
            lines.push(Line::from(Span::styled(
                format!("LCD : {mikey}"),
                Style::default().fg(Color::Yellow),
            )));
        }
        if let Some(aud) = &app.inspector_cache.lynx_audio_summary {
            lines.push(Line::from(Span::styled(
                format!("AUD : {aud}"),
                Style::default().fg(Color::LightGreen),
            )));
        }
    }

    // PSP GE 3D, Display, and HLE Kernel telemetry
    if is_psp {
        let find_u32 = |name: &str| {
            v.extra_registers
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(name))
                .map(|r| r.value)
                .unwrap_or(0)
        };
        let batches = find_u32("GE_BATCHES");
        let tris = find_u32("GE_TRIS");
        let verts = find_u32("GE_VERTS");
        let scale = find_u32("GE_3D_SCALE").max(1);
        let rtts = find_u32("GE_ACTIVE_RTTS");
        let threads = find_u32("HLE_THREADS");
        let syscalls = find_u32("HLE_SYSCALLS");
        let fbp = find_u32("DISP_FBP");
        let fbw = find_u32("DISP_FBW");
        let psm = find_u32("DISP_PSM");
        let jit_on = find_u32("CPU_USE_JIT") != 0;
        let jit_cnt = find_u32("CPU_JIT_COMPILED");
        let jit_lbl = if jit_on {
            format!("JIT:ON({jit_cnt})")
        } else {
            String::from("Stage1-IR")
        };
        lines.push(Line::from(Span::styled(
            format!(
                "GE3D: Batches:{batches} Tris:{tris} Verts:{verts} | {scale}x | RTTs:{rtts} | {jit_lbl}"
            ),
            Style::default()
                .fg(Color::LightCyan)
                .add_modifier(Modifier::BOLD),
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "DISP: FBP:${fbp:08X} FBW:{fbw} PSM:{psm} | HLE: Threads:{threads} Syscalls:{syscalls}"
            ),
            Style::default()
                .fg(Color::LightGreen)
                .add_modifier(Modifier::BOLD),
        )));
        if let Some(mod_sum) = &app.inspector_cache.psp_module_summary {
            lines.push(Line::from(Span::styled(
                format!("Module: {mod_sum}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // NDS 3D GX telemetry (polygons/vertices/WGP1 command bytes) & Main/Sub BG/OBJ layer toggles
    if is_nds {
        let find_u32 = |name: &str| {
            v.extra_registers
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(name))
                .map(|r| r.value)
                .unwrap_or(0)
        };
        let active_tris = find_u32("GX_ACTIVE_TRIS");
        let active_verts = find_u32("GX_ACTIVE_VERTS");
        let stg_tris = find_u32("GX_STAGING_TRIS");
        let stg_verts = find_u32("GX_STAGING_VERTS");
        let wgp1_cmds = find_u32("GX_WGP1_CMDS");
        let wgp1_bytes = find_u32("GX_WGP1_BYTES");
        let scale_3d = find_u32("GX_3D_SCALE").max(1);
        let depth_mode = if find_u32("GX_W_BUFFER") != 0 {
            "W-Buf"
        } else {
            "Z-Buf"
        };
        let backend_3d = if app.gpu_commands.is_some() || wgp1_cmds > 0 || wgp1_bytes > 0 {
            format!("WGP1:{wgp1_cmds} cmds ({wgp1_bytes} B)")
        } else {
            String::from("SW-3D")
        };
        lines.push(Line::from(Span::styled(
            format!(
                "GX3D: Poly:{active_tris} Vert:{active_verts} (Stg:{stg_tris}/{stg_verts}) | {backend_3d} | {scale_3d}x {depth_mode}"
            ),
            Style::default()
                .fg(Color::LightCyan)
                .add_modifier(Modifier::BOLD),
        )));

        let ma = app.nds_layer_mask_a;
        let mb = app.nds_layer_mask_b;
        let on = |mask: u8, bit: u8| if (mask & bit) != 0 { "ON" } else { "OFF" };
        let tgt = if app.nds_layer_target_sub {
            "Sub"
        } else {
            "Main"
        };
        lines.push(Line::from(Span::styled(
            format!(
                "Layers[5-9={tgt}]: A(BG0:{} 1:{} 2:{} 3:{} OBJ:{}) B(BG0:{} 1:{} 2:{} 3:{} OBJ:{})",
                on(ma, nds_layer_mask::BG0),
                on(ma, nds_layer_mask::BG1),
                on(ma, nds_layer_mask::BG2),
                on(ma, nds_layer_mask::BG3),
                on(ma, nds_layer_mask::OBJ),
                on(mb, nds_layer_mask::BG0),
                on(mb, nds_layer_mask::BG1),
                on(mb, nds_layer_mask::BG2),
                on(mb, nds_layer_mask::BG3),
                on(mb, nds_layer_mask::OBJ),
            ),
            Style::default()
                .fg(Color::LightGreen)
                .add_modifier(Modifier::BOLD),
        )));
    }

    // GBA BG0..BG3/OBJ live visibility toggle status & reflective LCD correction badge
    if is_gba {
        let m = app.gba_layer_mask;
        let flag = |bit: u8| if (m & bit) != 0 { "ON" } else { "OFF" };
        let lcd_lbl = if app.gba_lcd_color_correction {
            "LCD-CC:ON"
        } else {
            "LCD-CC:RAW"
        };
        lines.push(Line::from(Span::styled(
            format!(
                "Mask: 5:BG0[{}] 6:BG1[{}] 7:BG2[{}] 8:BG3[{}] 9:OBJ[{}] | {lcd_lbl}",
                flag(gba_layer_mask::BG0),
                flag(gba_layer_mask::BG1),
                flag(gba_layer_mask::BG2),
                flag(gba_layer_mask::BG3),
                flag(gba_layer_mask::OBJ),
            ),
            Style::default()
                .fg(Color::LightGreen)
                .add_modifier(Modifier::BOLD),
        )));
    }

    // GB / GBC MBC bank status, CGB LCD color-correction & DMG palette status
    if is_gb {
        let find_u32 = |name: &str| {
            v.extra_registers
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(name))
                .map(|r| r.value)
                .unwrap_or(0)
        };
        let mbc = if app.gb_mbc_label.is_empty() {
            "ROM"
        } else {
            app.gb_mbc_label.as_str()
        };
        let rom0 = find_u32("ROM0");
        let rom1 = find_u32("ROM1");
        let vbk = find_u32("VBK");
        let svbk = find_u32("SVBK");
        let lcd_lbl = if app.gb_color_correction {
            "LCD-CC:ON"
        } else {
            "LCD-CC:RAW"
        };
        lines.push(Line::from(Span::styled(
            format!(
                "MBC:{mbc} ROM0:${rom0:03X} ROM1:${rom1:03X} VBK:{vbk} SVBK:{svbk} | {lcd_lbl}"
            ),
            Style::default()
                .fg(Color::LightGreen)
                .add_modifier(Modifier::BOLD),
        )));
    }

    // SNES BG1..BG4/OBJ live visibility toggle status & active coprocessor badge
    if is_snes {
        let m = app.snes_layer_mask;
        let flag = |bit: u8| if (m & bit) != 0 { "ON" } else { "OFF" };
        let coproc_tag = app
            .inspector_cache
            .coproc_name
            .as_deref()
            .map(|c| format!(" | Coproc:{c}"))
            .unwrap_or_default();
        lines.push(Line::from(Span::styled(
            format!(
                "Mask: 5:BG1[{}] 6:BG2[{}] 7:BG3[{}] 8:BG4[{}] 9:OBJ[{}]{coproc_tag}",
                flag(snes_layer_mask::BG1),
                flag(snes_layer_mask::BG2),
                flag(snes_layer_mask::BG3),
                flag(snes_layer_mask::BG4),
                flag(snes_layer_mask::OBJ),
            ),
            Style::default()
                .fg(Color::LightGreen)
                .add_modifier(Modifier::BOLD),
        )));
    }

    // Decoded MSX Slot/Page Map & Memory Mapper summary when exposed by MsxMachine
    if is_msx {
        let find_reg = |name: &str| {
            v.extra_registers
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(name))
                .map(|r| r.value as u8)
        };
        if let Some(pri) = find_reg("PRI_SLOT") {
            let p0 = pri & 0x03;
            let p1 = (pri >> 2) & 0x03;
            let p2 = (pri >> 4) & 0x03;
            let p3 = (pri >> 6) & 0x03;
            let fc = find_reg("MAP_FC").unwrap_or(3);
            let fd = find_reg("MAP_FD").unwrap_or(2);
            let fe = find_reg("MAP_FE").unwrap_or(1);
            let ff = find_reg("MAP_FF").unwrap_or(0);
            lines.push(Line::from(Span::styled(
                format!(
                    "Slots: P0=S{p0} P1=S{p1} P2=S{p2} P3=S{p3} | Map: FC=${fc:02X} FD=${fd:02X} FE=${fe:02X} FF=${ff:02X}"
                ),
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            )));
        }
    }

    // Extra PPU / VDP registers
    if !v.extra_registers.is_empty() && !is_psp {
        let reg_line: String = v
            .extra_registers
            .iter()
            .filter(|r| {
                if is_msx {
                    !matches!(
                        r.name.as_ref(),
                        "PRI_SLOT" | "MAP_FC" | "MAP_FD" | "MAP_FE" | "MAP_FF"
                    )
                } else if is_nds {
                    !matches!(
                        r.name.as_ref(),
                        "GX_ACTIVE_TRIS"
                            | "GX_ACTIVE_VERTS"
                            | "GX_STAGING_TRIS"
                            | "GX_STAGING_VERTS"
                            | "GX_WGP1_CMDS"
                            | "GX_WGP1_BYTES"
                            | "GX_3D_SCALE"
                            | "GX_W_BUFFER"
                            | "LAYER_MASK_A"
                            | "LAYER_MASK_B"
                    )
                } else if is_gba {
                    !matches!(r.name.as_ref(), "LAYER_MASK" | "LCD_CORRECTION")
                } else if is_gb {
                    !matches!(r.name.as_ref(), "ROM0" | "ROM1" | "VBK" | "SVBK")
                } else {
                    true
                }
            })
            .map(|r| {
                let w = ((r.bits as usize).max(8)).div_ceil(4);
                format!("{}=${:0w$X}", r.name, r.value)
            })
            .collect::<Vec<_>>()
            .join("  ");
        if !reg_line.is_empty() {
            lines.push(Line::from(Span::styled(
                reg_line,
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    // Palette / CGRAM / CRAM color swatches
    if !v.palettes_rgba.is_empty() {
        let pal_label = if is_snes {
            format!("CGRAM ({} colors):", v.palettes_rgba.len())
        } else if is_pce {
            format!("VCE CRAM ({} colors):", v.palettes_rgba.len())
        } else if is_md || is_sms || is_sega32x || is_mcd {
            format!("CRAM ({} colors):", v.palettes_rgba.len())
        } else if is_x68k {
            format!("Vicon GRB555I ({} colors):", v.palettes_rgba.len())
        } else {
            format!("Palettes ({}):", v.palettes_rgba.len())
        };
        lines.push(Line::from(Span::styled(
            pal_label,
            Style::default().fg(Color::Cyan),
        )));
        let max_rows = if is_snes
            || is_nds
            || is_gba
            || is_gb
            || is_pce
            || is_md
            || is_pc98
            || is_sega32x
            || is_neogeo
            || is_cps
            || is_ws
            || is_ngp
            || is_vb
            || is_dos
            || is_fmtowns
            || is_mcd
            || is_c64
            || is_amiga
            || is_coleco
            || is_atari
            || is_lynx
        {
            4
        } else {
            2
        };
        for chunk in v.palettes_rgba.chunks(16).take(max_rows) {
            let mut spans = Vec::with_capacity(chunk.len() + 1);
            spans.push(Span::raw("  "));
            for &rgba in chunk {
                let (r, g, b) = if is_gb || is_pce || is_sms || is_x68k || is_neogeo || is_cps {
                    (
                        (rgba & 0xFF) as u8,
                        ((rgba >> 8) & 0xFF) as u8,
                        ((rgba >> 16) & 0xFF) as u8,
                    )
                } else {
                    (
                        ((rgba >> 24) & 0xFF) as u8,
                        ((rgba >> 16) & 0xFF) as u8,
                        ((rgba >> 8) & 0xFF) as u8,
                    )
                };
                spans.push(Span::styled("██", Style::default().fg(Color::Rgb(r, g, b))));
            }
            lines.push(Line::from(spans));
        }
    }

    // Layers summary
    if !v.layers.is_empty() {
        let layer_str: String = v
            .layers
            .iter()
            .map(|l| {
                format!(
                    "{}[{} {}x{}]",
                    l.name,
                    if l.enabled { "ON" } else { "OFF" },
                    l.width,
                    l.height
                )
            })
            .collect::<Vec<_>>()
            .join("  ");
        lines.push(Line::from(format!("Layers: {layer_str}")));
    }

    // OAM entries (or HLE Threads on PSP, SATB on PCE, Cynthia Sprites on X68k)
    let list_label = if is_psp {
        format!("HLE Threads ({}):", v.oam_summary.len())
    } else if is_pce {
        format!("SATB ({}):", v.oam_summary.len())
    } else if is_x68k {
        format!("Cynthia Sprites ({}):", v.oam_summary.len())
    } else {
        format!("OAM ({}):", v.oam_summary.len())
    };
    lines.push(Line::from(Span::styled(
        list_label,
        Style::default().fg(Color::Cyan),
    )));
    for entry in v.oam_summary.iter().take(6) {
        lines.push(Line::from(format!("  {entry}")));
    }
    if is_psp && !app.inspector_cache.psp_ram_blocks.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("SysMem ({}):", app.inspector_cache.psp_ram_blocks.len()),
            Style::default().fg(Color::Cyan),
        )));
        for blk in app.inspector_cache.psp_ram_blocks.iter().take(3) {
            lines.push(Line::from(format!("  {blk}")));
        }
    }

    if is_dc && inner.width >= 44 && inner.height >= 6 {
        let vmu_box_w = (inner.width / 3).clamp(18, 28);
        let split = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(24), Constraint::Length(vmu_box_w)])
            .split(inner);
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), split[0]);

        let vmu_block = Block::default()
            .title(" VMU 48x32 [d1] ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::LightGreen));
        let vmu_inner = vmu_block.inner(split[1]);
        frame.render_widget(vmu_block, split[1]);
        if vmu_inner.width > 0 && vmu_inner.height > 0 {
            if let Ok(Some(vmu_img)) = app.vmu_lcd_rgba() {
                frame.render_widget(
                    HalfBlockViewport::new(&vmu_img.pixels, vmu_img.width, vmu_img.height),
                    vmu_inner,
                );
            } else {
                frame.render_widget(
                    Paragraph::new("VMU LCD idle").style(Style::default().fg(Color::DarkGray)),
                    vmu_inner,
                );
            }
        }
    } else {
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
    }
}

fn render_footer(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let status = if app.prompt_mode.is_some() {
        format!("{}{}_", app.status_message, app.prompt_input)
    } else {
        app.status_message.clone()
    };
    let is_snes = app.machine.descriptor().id == SystemId::Snes;
    let is_nds = app.machine.descriptor().id == SystemId::Nds;
    let is_psp = app.machine.descriptor().id == SystemId::Psp;
    let is_gba = app.machine.descriptor().id == SystemId::Gba;
    let is_gb = app.machine.descriptor().id == SystemId::Gb;
    let is_psx = app.machine.descriptor().id == SystemId::Psx;
    let is_pce = app.machine.descriptor().id == SystemId::Pce;
    let is_pc88 = app.machine.descriptor().id == SystemId::Pc88;
    let is_md = app.machine.descriptor().id == SystemId::Md;
    let is_sms = app.machine.descriptor().id == SystemId::Sms;
    let is_x68k = app.machine.descriptor().id == SystemId::X68k;
    let is_pc98 = app.machine.descriptor().id == SystemId::Pc98;
    let is_n64 = app.machine.descriptor().id == SystemId::N64;
    let is_dc = app.machine.descriptor().id == SystemId::Dc;
    let is_saturn = app.machine.descriptor().id == SystemId::Saturn;
    let is_sega32x = app.machine.descriptor().id == SystemId::Sega32x;
    let is_neogeo = app.machine.descriptor().id == SystemId::NeoGeo;
    let is_cps = app.machine.descriptor().id == SystemId::Cps;
    let is_ws = app.machine.descriptor().id == SystemId::Ws;
    let is_ngp = app.machine.descriptor().id == SystemId::Ngp;
    let is_vb = app.machine.descriptor().id == SystemId::Vb;
    let is_dos = app.machine.descriptor().id == SystemId::Dos;
    let is_fmtowns = app.machine.descriptor().id == SystemId::FmTowns;
    let is_mcd = app.machine.descriptor().id == SystemId::Mcd;
    let is_c64 = app.machine.descriptor().id == SystemId::C64;
    let is_amiga = app.machine.descriptor().id == SystemId::Amiga;
    let is_coleco = app.machine.descriptor().id == SystemId::Coleco;
    let is_atari = app.machine.descriptor().id == SystemId::Atari;
    let is_lynx = app.machine.descriptor().id == SystemId::Lynx;
    let hints = if is_x68k && app.keyboard_capture {
        " [F6/Ctrl+K]Exit KB-Cap [F11]Intl/JIS [Alt]OPT.1 [Pause]BREAK [End]UNDO [PgUp/Dn]ROLL [F12]COPY [Ctrl+C]Quit"
    } else if is_x68k {
        " [Space]X68k-Space [p/F2]Pause [F6]KB-Cap [F3]M68k/PMMU/FPU [5-9]Layers [F8/S+F8]FDD0/1 [F5/F9]State [?]Help [q]Quit"
    } else if is_pc98 && app.keyboard_capture {
        " [F6/Ctrl+K]Exit KB-Cap [F11]Intl/JIS [Ctrl]CTRL [Alt]GRPH [Pause]Stop [PgUp/Dn]Roll [Ctrl+C]Quit"
    } else if is_pc98 {
        " [Space]PC98-Space [p/F2]Pause [F6]KB-Cap [F11]Layout [F8/S+F8]FDD0/1 [F12]Scan [F5/F9]State [?]Help [q]Quit"
    } else if is_dos && app.keyboard_capture {
        " [F6/Ctrl+K]Exit KB-Cap [Ctrl]CTRL [Alt]ALT [Pause]Break [Ctrl+C]Quit"
    } else if is_dos {
        " [Space]DOS-Space [p/F2]Pause [F6]KB-Cap [F8/S+F8]FDD-A/B [F12]CGA-Comp [F5/F9]State [?]Help [q]Quit"
    } else if is_fmtowns && app.keyboard_capture {
        " [F6/Ctrl+K]Exit KB-Cap [F11]Intl/JIS [Ctrl]CTRL [Alt]ALT [Ctrl+C]Quit"
    } else if is_fmtowns {
        " [Space]Towns-Space [p/F2]Pause [F6]KB-Cap [F11]Layout [F8/S+F8]FDD0/1 [F12]Scan [F5/F9]State [?]Help [q]Quit"
    } else if is_c64 && app.keyboard_capture {
        " [F6/Ctrl+K]Exit KB-Cap [Esc]RUN/STOP [PgUp/Pause]RESTORE-NMI [Alt]CBM [Ctrl]CTRL [Ctrl+C]Quit"
    } else if is_c64 {
        " [Space]C64-Space [p/F2]Pause [F6]KB-Cap [F3]6510/1541 [F8]DISK8 [F12]Bord [J]JoySwap [M]1351 [?]Help [q]Quit"
    } else if is_amiga && app.keyboard_capture {
        " [F6/Ctrl+K]Exit KB-Cap [Home/End]L/R-Amiga [Ins/PgDn]HELP [Del]DEL [Ctrl]CTRL [Alt]ALT [Ctrl+C]Quit"
    } else if is_amiga {
        " [Space]Amiga-Space [p/F2]Pause [F6]KB-Cap [F8/S+F8]DF0/1 [F12]Deint [T]Turbo [M]CD32 [F5/F9]State [?]Help [q]Quit"
    } else if is_pc88 && app.keyboard_capture {
        " [F6/Ctrl+K]Exit KB-Cap [F11]Layout [Alt+H]Kana [Alt+C]Caps [Pause/Alt+X]Stop [F12]Copy [Ctrl+C]Quit"
    } else if is_pc88 {
        " [Space]PC88-Space [p/F2]Pause [F6]KB-Cap [F3]Main/Sub [F8/S+F8]Drv1/2 [Ctrl+R/F]Tape [F12]Scan [?]Help [q]Quit"
    } else if app.has_keyboard && app.keyboard_capture {
        " [F6/Ctrl+K]Exit KB-Cap [F11]Layout [F12/Alt+H]Hangul/Code [Alt+C]Caps [Pause/Alt+X]Stop [End/Alt+S]Select [Ctrl+C]Quit"
    } else if app.has_keyboard {
        " [Space]MSX-Space [p/F2]Pause [F6]KB-Cap [F11]Layout [F8/S+F8]DiskA/B [Ctrl+R/F]Tape [F5/F9]State [?]Help [q]Quit"
    } else if is_snes && app.snes_mouse_mode {
        " [Arrows/z/x]SNES-Mouse [F6/M]Pad [F11]Port [F3]CPU [5-9]BG/OBJ [Space/p]Pause [F5/F9]State [?]Help [q]Quit"
    } else if is_snes {
        " [z/x/a/d/w/e]SNES-Pad [F6/M]Mouse [F3]CPU [5-9]BG/OBJ [Space/p]Pause [F5/F9]State [r/R]Rewind [?]Help [q]Quit"
    } else if is_nds {
        " [z/x/a/d/w/e]NDS-Pad [l]Lid [t]Touch [k/K]Mic [F6/L]Layout [F3]ARM9/7 [5-9]BG/OBJ [F5/F9]State [?]Help [q]Quit"
    } else if is_psp {
        " [z=E x=S a=N d=W w=L e=R h=Home H=Hold] [i/j/k/l|S+Arr]Stick [o]Center [F3]GPR/FPU/VFPU [F5/F9]State [?]Help [q]Quit"
    } else if is_psx {
        " [z=E x=S a=N d=W w/e=L1/R1 5/6=L2/R2 7/8=L3/R3] [i/j/k/l]Stick [F3]R3K/COP0/GTE [F6]PGXP [F11]Dith [F12]Scale [M]Pad [?]Help"
    } else if is_gba {
        " [z/x/w/e]GBA-Pad [F6]LCD-CC [5-9]BG/OBJ [Space/p]Pause [F5/F9]State [r/R]Rewind [1-4]Panels [?]Help [q]Quit"
    } else if is_gb {
        " [z/x/s/Enter]GB-Pad [F6]LCD-CC [F11]DMG-Pal [Space/p]Pause [F5/F9]State [r/R]Rewind [1-4]Panels [?]Help [q]Quit"
    } else if is_pce {
        " [z=I x=II d=III a=IV w=V e=VI s=Sel Ret=Run] [F6]RGB/Comp [F11]16Spr [F12]2B/6B [F5/F9]State [r/R]Rewind [?]Help"
    } else if is_md {
        " [z=A x=B e=C d=X a=Y w=Z s=Mode Ret=Start] [F3]68k/Z80 [F6]3B/6B [F11]SprLim [F12]Comp [F5/F9]State [?]Help [q]Quit"
    } else if is_sms {
        " [z=Btn1 x=Btn2 Ret=Pause/Start] [F6]FM-Mode [F11]SprLim [F12]GG-CC [Space/p]Pause [F5/F9]State [r/R]Rewind [?]Help"
    } else if is_n64 {
        " [z=A x=B a=Z w/e=L/R 5-8=C-Btns i/j/k/l=Stick o=Ctr] [F3]CPU/TLB/RSP [F6]RSP [F11]RDP [F12]Scale [M]Pak [?]Help"
    } else if is_dc {
        " [z=A x=B d=X a=Y w/e=LT/RT i/j/k/l=Stick o=Ctr] [F3]SH4/FPU/TLB/ARM7 [F6]OIT [F11]MV [F12]Scale [V]VMU [M]Maple [?]Help"
    } else if is_saturn {
        " [z=A x=B 5=C d=X a=Y 6=Z w/e=L/R i/j/k/l=3DStick] [F3]Quad-CPU [F6]Mesh [F11]Deint [F12]Scale [M]3D/6B [?]Help"
    } else if is_sega32x {
        " [z=A x=B e=C d=X a=Y w=Z s=Mode Ret=Start] [F3]Quad-CPU [F6]3B/6B [F12]Comp [F5/F9]State [r/R]Rewind [?]Help [q]Quit"
    } else if is_neogeo {
        " [z=A x=B a=C d=D Ret=Start s=Sel w=Coin e=Svc 5=Test] [F3]68k/Z80 [F6]Crop304 [F11]96Spr [F5/F9]State [r/R]Rewind [?]Help"
    } else if is_cps {
        " [z=LP x=MP e=HP a=LK s=MK d=HK Ret=Start w=Coin 5=Svc 6=Test] [F3]68k/Z80 [F6]TATE [F11]Echo [F5/F9]State [r/R]Rewind [?]Help"
    } else if is_ws {
        " [Arr=X1-4 w/d/s/a=Y1-4 z=A x=B Ret=Start] [F6]TATE/Ori [F11]MonoPal [F12]LCD-CC [F5/F9]State [r/R]Rewind [?]Help [q]Quit"
    } else if is_ngp {
        " [Arr=D-Pad z=A x=B Ret=Option] [F3]TLCS/Z80 [F6]LCD-CC [F11]MonoPal [F5/F9]State [r/R]Rewind [?]Help [q]Quit"
    } else if is_vb {
        " [Arr=L-Pad i/k/j/l=R-Pad z=A x=B w/e=L/R Ret=Start s=Sel] [F6]StereoMode [F11]Eye [F12]Parallax [F5/F9]State [?]Help [q]Quit"
    } else if is_mcd {
        " [z=A x=B e=C d=X a=Y w=Z s=Mode Ret=Start] [F3]M68k/S68k/Z80 [F6]3B/6B [F11]Deint [F12]Comp [F5/F9]State [?]Help [q]Quit"
    } else if is_coleco {
        " [Arr=Joy z/x=FireL/R a/d=SA-P/B 0-9/*/#:Keypad] [Alt+1-4]Panels [F6]Ctrl [F11]SprLim [F12]Overscan [?]Help [q]Quit"
    } else if is_atari {
        " [Arr=Joy z/x=FireL/R S=Sel G=Reset P=7800Pause] [F6]Ctrl [F11]Phos [F12]Art [B]Color/BW [L/D]Diff [?]Help [q]Quit"
    } else if is_lynx {
        " [Arr=D-Pad z=A x=B w/a=OPT1 e/s=OPT2 Ret=Pause] [F6]TATE/Ori [F11]Grid [F12]LCD-CC [F5/F9]State [?]Help [q]Quit"
    } else {
        " [Space/p]Play/Pause [F7]Step [F8]Frame [Tab]FF [F5/F9]Save/Load [r/R]Rewind [F10]Rec [1-4]Panels [?]Help [q]Quit"
    };

    let lines = vec![
        Line::from(Span::styled(
            format!(" {status}"),
            Style::default().fg(Color::White).bg(Color::Rgb(30, 36, 48)),
        )),
        Line::from(Span::styled(hints, Style::default().fg(Color::DarkGray))),
    ];
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_help_modal(frame: &mut Frame<'_>, area: Rect) {
    let w = area.width.min(82);
    let h = area.height.min(34);
    let modal = Rect::new(
        area.x + area.width.saturating_sub(w) / 2,
        area.y + area.height.saturating_sub(h) / 2,
        w,
        h,
    );
    frame.render_widget(Clear, modal);
    let text = "\
  Gamepad P1: Arrows=D-Pad  Z=A  X=B  Enter=Start  S=Select\n\
  SNES Pad  : A=Y  D=X  W=L  E=R  |  F6/M=Mouse Mode  F11=Mouse Port\n\
  SNES Debug: F3/C=Switch CPU (65816/SPC700/Coproc)  5-9=BG1..BG4/OBJ\n\
  NDS Pad/IO: A=Y  D=X  W=L  E=R  L(lower)=Lid Close\n\
              t=Touch Down/Up (Shift+Arrows/Mouse=Move)  k/F12=Mic Blow  K=Latch\n\
  NDS View  : F6/L(upper)=Stacked/Side-by-Side  F3/C=ARM9/ARM7\n\
              5-9=BG0..BG3/OBJ (F11=Main/Sub, Alt+1..5=Sub Engine B)\n\
  PSP Pad/IO: A=N  X=S  Z=E  D=W  W=L  E=R  Enter=Start  S=Select  h=Home  H=Hold\n\
              i/j/k/l=Analog Pulse  Shift+Arrows=Analog Nudge  o=Center Stick\n\
  PSP Debug : F3/C=Cycle Allegrex Bank (MIPS32 GPR / COP1 FPU / COP2 VFPU)\n\
  PSX Pad/IO: A=N  X=S  Z=E  D=W  W=L1  E=R1  5=L2  6=R2  7=L3  8=R3  M=DS/Dig\n\
              i/j/k/l=L-Stick Pulse  Shift+Arrows=L-Stick Nudge  o=Center\n\
  PSX Debug : F3/C=R3000A/COP0/GTE  F6=PGXP  F11=Dither  F12=Scale(1x-4x)\n\
  GBA Pad   : W=L  E=R  |  F6=Toggle LCD Color Correction  5-9=BG0..BG3/OBJ\n\
  GB / GBC  : F6=Toggle CGB LCD Color Correction  F11=Cycle DMG Palette\n\
  PCE / SGX : Z=I  X=II  D=III  A=IV  W=V  E=VI  S=Select  Enter=Run\n\
              F6=RGB/Composite  F11=16-Sprite Limit  F12=2-Button/6-Button Pad\n\
  MSX Normal: Arrows/Enter/Space -> MSX Matrix  p/F2=Play/Pause\n\
  MSX KB Cap: F6/Ctrl+K=Toggle Capture  F11=Layout (Intl/JIS/KR2B)\n\
              F12/Alt+Space/Alt+H=Hangul/Kana/Code  Alt+C=Caps\n\
              Pause/Alt+X=Stop  End/Alt+S=Select\n\
  MSX Media : F8=Swap/Eject Floppy A  Shift+F8/Alt+8=Swap/Eject Floppy B\n\
              Ctrl+R=Cassette Rewind  Ctrl+F=Cassette Fast-Forward\n\
  PC-8801   : Space/Arrows/Enter -> Matrix+Joypad  p/F2=Pause  F3/C=Main/Sub Z80\n\
              F6/Ctrl+K=12x8 KB Capture  F11=Intl/JIS  F12=200-line Scanlines\n\
              F8=Swap/Eject Drive 1  Shift+F8/Alt+8=Drive 2  Ctrl+R/F=Tape\n\
  Mega Drive: Z=A  X=B  E=C  D=X  A=Y  W=Z  S=Mode  Enter=Start  F3/C=68k/Z80\n\
              F6=3-Button/6-Button  F11=VDP Sprite Limit  F12=Composite Blend\n\
  SMS / GG  : Z=Button 1  X=Button 2  Enter=Pause/Start\n\
              F6=YM2413 FM (Auto/On/Off)  F11=Sprite Limit  F12=GG LCD Correction\n\
  X68k / 030: Space/Arrows/Enter -> Matrix+Joypad  p/F2=Pause  F3/C=M68k/PMMU/FPU\n\
              F6/Ctrl+K=X68k KB Capture  F11=Intl/JIS  5-9=TXT/GVR/BG/SPR/128S\n\
              F8=Swap/Eject FDD0  Shift+F8/Alt+8=Swap/Eject FDD1\n\
  PC-9801/21: Space/Arrows/Enter -> 16x8 Matrix+Joypad  p/F2=Pause\n\
              F6/Ctrl+K=16x8 KB Capture  F11=Intl/JIS  F12=24kHz Scanlines\n\
              F8=Swap/Eject FDD0  Shift+F8/Alt+8=Swap/Eject FDD1\n\
  N64 Pad/IO: Z=A  X=B  A=Z  W=L  E=R  5/6/7/8=C-U/D/L/R  Enter=Start  M=Pak\n\
              i/j/k/l=Stick Pulse  Shift+Arrows=Stick Nudge  o=Center Stick\n\
  N64 Debug : F3/C=GPR/COP0-TLB/FPU-HW/RSP  F6=RSP LLE/HLE  F11=RDP  F12=Scale\n\
  DC Pad/IO : Z=A  X=B  D=X  A=Y  W=LT  E=RT  Enter=Start  V=VMU LCD  M=Maple\n\
              i/j/k/l=Stick Pulse  Shift+Arrows=Stick Nudge  o=Center Stick\n\
  DC Debug  : F3/C=SH4/FPU/TLB/ARM7DI  F6=OIT  F11=ModVol  F12=Scale(1x-4x)\n\
  Saturn Pad: Z=A  X=B  5=C  D=X  A=Y  6=Z  W=L  E=R  Enter=Start  M=3D/6B\n\
              i/j/k/l=3D Stick Pulse  Shift+Arrows=Nudge  o=Center Stick\n\
  Saturn Dbg: F3/C=MSH2/SSH2/DSP/68k  F6=Mesh  F11=Bob/Weave  F12=Scale(1x-4x)\n\
  32X Pad   : Z=A  X=B  E=C  D=X  A=Y  W=Z  S=Mode  Enter=Start\n\
  32X Debug : F3/C=68k/Z80/MSH2/SSH2  F6=3B/6B Pad  F12=Composite Blend\n\
  Neo Geo   : Z=A  X=B  A=C  D=D  Enter=Start  S=Sel  W=Coin  E=Svc  5=Test\n\
              F3/C=68k/Z80  F6=Crop(320/304)  F11=96-Sprite Limit\n\
  CPS-1/2   : Z=LP X=MP E=HP A=LK S=MK D=HK Enter=Start W=Coin 5=Svc 6=Test\n\
              F3/C=68k/Z80  F6=TATE Rotation(0/CW/CCW)  F11=QSound Echo\n\
  WonderSwan: Arrows=X1-4  W/D/S/A=Y1-4  Z=A  X=B  Enter=Start\n\
              F6=Orientation(Auto/TATE/Yoko)  F11=MonoPal  F12=LCD-CC\n\
  NGP / NGPC: Arrows=D-Pad  Z=A  X=B  Enter=Option\n\
              F3/C=TLCS-900H/Z80A  F6=LCD-CC  F11=K1GE MonoPal\n\
  VirtualBoy: Arrows=L-Pad  I/K/J/L=R-Pad  Z=A  X=B  W/E=L/R  Ret=St  S=Sel\n\
              F6=StereoMode(Anaglyph/2D/SBS-3D)  F11=Left/Right Eye  F12=Parallax\n\
  IBM PC/DOS: Space/Arrows/Enter -> 16x8 AT KB+Gameport  p/F2=Pause\n\
              F6/Ctrl+K=AT KB Capture  F12=CGA Composite  F8/S+F8=FDD A/B\n\
  FM Towns  : Space/Arrows/Enter -> 16x8 Towns KB+6B Pad  p/F2=Pause\n\
              F6/Ctrl+K=Towns KB Capture  F11=Intl/JIS  F12=Scan(Off/15k/31k)  F8/S+F8=FDD0/1\n\
  Mega-CD   : Z=A  X=B  E=C  D=X  A=Y  W=Z  S=Mode  Enter=Start\n\
              F3/C=Main68k/Sub68k/Z80  F6=3B/6B Pad  F11=Bob/Weave  F12=Composite\n\
  C64       : Space/Arrows/Enter -> 8x8 CIA1 Matrix+Joy  p/F2=Pause  F3/C=6510/1541\n\
              F6/Ctrl+K=C64 KB Capture (PgUp/Pause=RESTORE NMI)  F8=DISK8  F12=Borders  J=JoySwap  M=1351\n\
  Amiga     : Space/Arrows/Enter -> CIAA RawKey+Joy/CD32  p/F2=Pause\n\
              F6/Ctrl+K=Amiga KB Capture (Ins/PgDn=HELP)  F8/S+F8=DF0/DF1  F12=Bob/Weave  T=Turbo  M=CD32\n\
  Coleco    : Arrows=Joy  Z/X=Fire L/R  A/D=Purple/Blue  0-9,*,#=Keypad  Enter=Key1  Alt+1-4=Panels\n\
              F6=Ctrl(Std/SA/Roller)  F11=SprLimit  F12=Overscan(288x216)\n\
  Atari     : Arrows=Joy  Z/X=Fire L/R  S=Select  G=Reset  P=7800 Pause  L/D=L/R Diff\n\
              F6=Ctrl(Joy/Paddle/ProLine)  F11=Phosphor  F12=Artifact  B=Color/B&W\n\
  Lynx      : Arrows=D-Pad  Z=A  X=B  W/A=OPT1  E/S=OPT2  Enter=Pause\n\
              F6=TATE/Ori(Normal/Left-90/Right-90)  F11=LCD-Grid  F12=LCD-CC\n\
  Execution : Space/p/F2=Play/Pause  F7/n=Step Instr  F8/.=Step Frame\n\
              Tab=Fast-Forward 4x  F4=Soft Reset\n\
  States    : F5=Save Slot  F9=Load Slot  [/]=Select Slot (0..9)\n\
  Rewind/Mov: r=Rewind 1f  R=Rewind 10f  F10=Toggle .wmov Recording\n\
  Panels    : 1=Viewport  2=CPU/Disasm  3=Memory/Cheats  4=PPU/VDP/GX3D/GE\n\
  Debugger  : b=Toggle Breakpoint at PC  v=Cycle Memory Region\n\
              PgUp/PgDn=Scroll Hex  g=Goto Hex Address\n\
  RAM Search: 0=Snapshot  ==Exact  +=Inc  -=Dec  !=Changed  c=Add Cheat\n\
  Audio/Exit: m=Mute/Unmute  ?/F1=Close Help  q/Esc/Ctrl+C=Quit";
    let widget = Paragraph::new(text)
        .block(
            Block::default()
                .title(" wasmulator TUI Hotkeys ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Yellow)),
        )
        .style(Style::default().bg(Color::Rgb(18, 22, 30)).fg(Color::White));
    frame.render_widget(widget, modal);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::MockMachine;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    use wasmulator_runtime::CheatEngine;

    #[test]
    fn tui_renders_all_4_panels_into_test_backend() {
        let mut app = TuiApp::new(
            Box::new(MockMachine::new()),
            String::from("mock.nes"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        app.step_frame().unwrap();

        let backend = TestBackend::new(120, 40);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut layout = UiLayoutMeta::default();
        terminal
            .draw(|f| {
                layout = draw_tui(f, &app);
            })
            .unwrap();

        assert!(layout.viewport_inner.is_some());
        let buf = terminal.backend().buffer();
        // Flatten buffer text to verify all 4 panels & header rendered.
        let mut screen = String::new();
        for y in 0..40 {
            for x in 0..120 {
                screen.push_str(buf.cell((x, y)).unwrap().symbol());
            }
            screen.push('\n');
        }
        assert!(screen.contains("[1] Display Viewport"));
        assert!(screen.contains("[2] CPU Registers"));
        assert!(screen.contains("[3] Memory Hex"));
        assert!(screen.contains("[4] PPU / VRAM"));
        assert!(screen.contains('▀'));

        // Verify toggling panels and help modal renders cleanly without panicking.
        app.panels_visible = [true, false, false, false];
        app.show_help = true;
        terminal
            .draw(|f| {
                let _ = draw_tui(f, &app);
            })
            .unwrap();
        let buf2 = terminal.backend().buffer();
        let mut screen2 = String::new();
        for y in 0..40 {
            for x in 0..120 {
                screen2.push_str(buf2.cell((x, y)).unwrap().symbol());
            }
        }
        assert!(screen2.contains("wasmulator TUI Hotkeys"));
    }

    #[test]
    fn tui_footer_adapts_dynamically_for_nes_vs_msx_and_capture_mode() {
        let render_screen = |app: &TuiApp| -> String {
            let mut terminal = Terminal::new(TestBackend::new(140, 30)).unwrap();
            terminal
                .draw(|f| {
                    let _ = draw_tui(f, app);
                })
                .unwrap();
            let buf = terminal.backend().buffer();
            let mut s = String::new();
            for y in 0..30 {
                for x in 0..140 {
                    s.push_str(buf.cell((x, y)).unwrap().symbol());
                }
                s.push('\n');
            }
            s
        };

        let nes_app = TuiApp::new(
            Box::new(MockMachine::new()),
            String::from("mock.nes"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        let nes_screen = render_screen(&nes_app);
        assert!(nes_screen.contains("[Space/p]Play/Pause"));
        assert!(!nes_screen.contains("[Space]MSX-Space"));

        #[cfg(feature = "sys-msx")]
        {
            use wasmulator_msx::{MsxConfig, MsxMachine, MsxProfile};

            let mut msx_app = TuiApp::new(
                Box::new(MsxMachine::with_config(MsxConfig::for_profile(
                    MsxProfile::KoreanMsx2,
                ))),
                String::from("kor.rom"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            let msx_normal = render_screen(&msx_app);
            assert!(msx_normal.contains("KB:KR2B"));
            assert!(msx_normal.contains("[Space]MSX-Space"));
            assert!(msx_normal.contains("[p/F2]Pause"));
            assert!(msx_normal.contains("[F8/S+F8]DiskA/B"));
            assert!(msx_normal.contains("[Ctrl+R/F]Tape"));

            msx_app.keyboard_capture = true;
            let msx_cap = render_screen(&msx_app);
            assert!(msx_cap.contains("KB:KR2B [CAP]"));
            assert!(msx_cap.contains("[F12/Alt+H]Hangul/Code"));
            assert!(msx_cap.contains("[Alt+C]Caps"));
            assert!(msx_cap.contains("[Pause/Alt+X]Stop"));
            assert!(msx_cap.contains("[End/Alt+S]Select"));
        }

        #[cfg(feature = "sys-snes")]
        {
            let mut snes_m = wasmulator_snes::SnesMachine::new();
            snes_m
                .load_rom_bytes(&crate::factory::build_snes_bench_smoke_rom())
                .unwrap();
            let mut snes_app = TuiApp::new(
                Box::new(snes_m),
                String::from("smoke.sfc"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            let snes_pad_screen = render_screen(&snes_app);
            assert!(snes_pad_screen.contains("CPU: 65C816"));
            assert!(snes_pad_screen.contains("[z/x/a/d/w/e]SNES-Pad"));
            assert!(snes_pad_screen.contains("[5-9]BG/OBJ"));

            snes_app.toggle_snes_mouse_mode();
            let snes_mouse_screen = render_screen(&snes_app);
            assert!(snes_mouse_screen.contains("MOUSE:P1"));
            assert!(snes_mouse_screen.contains("[Arrows/z/x]SNES-Mouse"));
        }

        #[cfg(feature = "sys-nds")]
        {
            let mut nds_m = wasmulator_nds::NdsMachine::new();
            nds_m
                .load_rom_bytes(crate::factory::build_nds_bench_smoke_rom())
                .unwrap();
            let mut nds_app = TuiApp::new(
                Box::new(nds_m),
                String::from("smoke.nds"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            nds_app.step_frame().unwrap();
            let nds_screen = render_screen(&nds_app);
            assert!(nds_screen.contains("CPU: ARM946E-S (1/2)"));
            assert!(nds_screen.contains("256x384 Stacked"));
            assert!(nds_screen.contains("GX3D:"));
            assert!(nds_screen.contains("SW-3D"));
            assert!(nds_screen.contains("[z/x/a/d/w/e]NDS-Pad"));
            assert!(nds_screen.contains("[l]Lid [t]Touch [k/K]Mic"));
        }

        #[cfg(feature = "sys-psp")]
        {
            let psp_m = wasmulator_psp::PspMachine::new();
            let mut psp_app = TuiApp::new(
                Box::new(psp_m),
                String::from("psp-synthetic-smoke.elf"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            psp_app.step_frame().unwrap();
            let psp_screen = render_screen(&psp_app);
            assert!(psp_screen.contains("CPU: Allegrex MIPS32 [GPR]"));
            assert!(psp_screen.contains("480x272 16:9"));
            assert!(psp_screen.contains("GE3D:"));
            assert!(psp_screen.contains("HLE Threads"));
            assert!(psp_screen.contains("[z=E x=S a=N d=W w=L e=R h=Home H=Hold]"));
        }

        #[cfg(feature = "sys-gba")]
        {
            let mut gba_m = wasmulator_gba::GbaMachine::new();
            gba_m
                .load_rom_bytes(crate::factory::build_gba_bench_smoke_rom())
                .unwrap();
            let mut gba_app = TuiApp::new(
                Box::new(gba_m),
                String::from("smoke.gba"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            gba_app.step_frame().unwrap();
            let gba_screen = render_screen(&gba_app);
            assert!(gba_screen.contains("CPU: ARM7TDMI"));
            assert!(gba_screen.contains("240x160"));
            assert!(gba_screen.contains("GBA PPU / VRAM / PAL / OAM"));
            assert!(gba_screen.contains("Mask: 5:BG0[ON]"));
            assert!(gba_screen.contains("[z/x/w/e]GBA-Pad"));
        }

        #[cfg(feature = "sys-gb")]
        {
            let mut gb_m = wasmulator_gb::GbMachine::new();
            gb_m.load_rom_bytes(&crate::factory::build_gb_bench_smoke_rom())
                .unwrap();
            let mut gb_app = TuiApp::new(
                Box::new(gb_m),
                String::from("smoke.gb"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            gb_app.step_frame().unwrap();
            let gb_screen = render_screen(&gb_app);
            assert!(gb_screen.contains("CPU: SM83"));
            assert!(gb_screen.contains("160x144"));
            assert!(gb_screen.contains("Flags: Z:"));
            assert!(gb_screen.contains("GB/GBC PPU / VRAM / MBC / PAL / OAM"));
            assert!(gb_screen.contains("MBC:ROM"));
            assert!(gb_screen.contains("[z/x/s/Enter]GB-Pad"));
        }

        #[cfg(feature = "sys-psx")]
        {
            let psx_m = wasmulator_psx::PsxMachine::new();
            let mut psx_app = TuiApp::new(
                Box::new(psx_m),
                String::from("psx-synthetic-smoke.psexe"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            psx_app.step_frame().unwrap();
            let psx_screen = render_screen(&psx_app);
            assert!(psx_screen.contains("CPU: MIPS R3000A [R3000A]"));
            assert!(psx_screen.contains("COP0: SR:"));
            assert!(psx_screen.contains("GTE: SXY2:"));
            assert!(psx_screen.contains("OTZ:"));
            assert!(psx_screen.contains("PSX GPU VRAM / SPU / CD-ROM / SIO0"));
            assert!(psx_screen.contains("VRAM: Disp:320x240"));
            assert!(psx_screen.contains("SPU : Voices:"));
            assert!(psx_screen.contains("CD  : Tray:"));
            assert!(psx_screen.contains("SIO0: Pad:"));
        }

        #[cfg(feature = "sys-pce")]
        {
            let mut pce_m = wasmulator_pce::PceMachine::new();
            pce_m
                .load_hucard_bytes(&crate::factory::build_pce_bench_smoke_rom())
                .unwrap();
            let mut pce_app = TuiApp::new(
                Box::new(pce_m),
                String::from("smoke.pce"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            pce_app.step_frame().unwrap();
            let pce_screen = render_screen(&pce_app);
            assert!(pce_screen.contains("CPU: HuC6280 (PCE)"));
            assert!(pce_screen.contains("Flags: N:"));
            assert!(pce_screen.contains("MPR: 0:"));
            assert!(pce_screen.contains("PCE VDC / VCE / PSG / BRAM / CD-ROM2"));
            assert!(pce_screen.contains("VCE:256x"));
            assert!(pce_screen.contains("PSG:"));
            assert!(pce_screen.contains("SCSI:"));
            assert!(pce_screen.contains("[F6]RGB/Comp"));
        }

        #[cfg(feature = "sys-pc88")]
        {
            use wasmulator_core_api::{Machine, MemoryBlockStorage, ResetKind};

            let mut pc88_m = wasmulator_pc88::Pc88Machine::new();
            pc88_m
                .mount_media(
                    0,
                    Box::new(MemoryBlockStorage::new_writable(
                        wasmulator_pc88::build_synthetic_smoke_d88(),
                    )),
                )
                .unwrap();
            pc88_m.reset(ResetKind::Hard);
            let mut pc88_app = TuiApp::new(
                Box::new(pc88_m),
                String::from("pc88-synthetic-smoke.d88"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            pc88_app.step_frame().unwrap();
            let pc88_screen = render_screen(&pc88_app);
            assert!(pc88_screen.contains("CPU: Main Z80 (1/2)"));
            assert!(pc88_screen.contains("Sub Z80: PC:"));
            assert!(pc88_screen.contains("640x400 4:3"));
            assert!(pc88_screen.contains("PC-88 GVRAM / TVRAM / ALU / OPN / FDD"));
            assert!(pc88_screen.contains("VID :"));
            assert!(pc88_screen.contains("OPN :"));
            assert!(pc88_screen.contains("FDD :"));
            assert!(pc88_screen.contains("[Space]PC88-Space"));
            assert!(pc88_screen.contains("[F8/S+F8]Drv1/2"));
        }

        #[cfg(feature = "sys-x68k")]
        {
            let x68k_m =
                wasmulator_x68k::X68kMachine::for_profile(wasmulator_x68k::X68kProfile::X68030);
            let mut x68k_app = TuiApp::new(
                Box::new(x68k_m),
                String::from("x68k-hle-standby"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            x68k_app.step_frame().unwrap();
            let x68k_screen = render_screen(&x68k_app);
            assert!(x68k_screen.contains("CPU: MC68030+FPU [M68k]"));
            assert!(x68k_screen.contains("68k SR:"));
            assert!(x68k_screen.contains("PMMU: TC:"));
            assert!(x68k_screen.contains("X68k CRTC / Vicon / Cynthia / OPM / CoW"));
            assert!(x68k_screen.contains("Mask: 5:TXT[ON]"));
            assert!(x68k_screen.contains("[Space]X68k-Space"));
        }

        #[cfg(feature = "sys-pc98")]
        {
            let pc98_m = wasmulator_pc98::Pc98Machine::new();
            let mut pc98_app = TuiApp::new(
                Box::new(pc98_m),
                String::from("pc98-hle-bios"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            pc98_app.step_frame().unwrap();
            let pc98_screen = render_screen(&pc98_app);
            assert!(pc98_screen.contains("CPU: 80386DX (pc9821)"));
            assert!(pc98_screen.contains("x86 [REAL]:"));
            assert!(pc98_screen.contains("640x400 4:3"));
            assert!(pc98_screen.contains("PC-98 GDC / GRCG / EGC / PEGC / OPNA / CoW"));
            assert!(pc98_screen.contains("VID :"));
            assert!(pc98_screen.contains("SND :"));
            assert!(pc98_screen.contains("STO :"));
            assert!(pc98_screen.contains("[Space]PC98-Space"));
            assert!(pc98_screen.contains("[F8/S+F8]FDD0/1"));
        }

        #[cfg(feature = "sys-n64")]
        {
            let n64_m = wasmulator_n64::N64Machine::new();
            let mut n64_app = TuiApp::new(
                Box::new(n64_m),
                String::from("n64-synthetic-smoke.z64"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            n64_app.step_frame().unwrap();
            let n64_screen = render_screen(&n64_app);
            assert!(n64_screen.contains("CPU: VR4300i MIPS64 [GPR]"));
            assert!(n64_screen.contains("VR4300i: SR:$"));
            assert!(n64_screen.contains("320x240 4:3"));
            assert!(n64_screen.contains("N64 VR4300i / COP0-TLB / RSP / RDP / VI / 4P-IO"));
            assert!(n64_screen.contains("RCP :"));
            assert!(n64_screen.contains("VI  :"));
            assert!(n64_screen.contains("IO  :"));
            assert!(n64_screen.contains("[F3]CPU/TLB/RSP"));

            // Cycle to RSP view (`F3` x 3) and verify RSP CPU panel renders cleanly
            n64_app.cycle_n64_reg_bank();
            n64_app.cycle_n64_reg_bank();
            n64_app.cycle_n64_reg_bank();
            let rsp_screen = render_screen(&n64_app);
            assert!(rsp_screen.contains("CPU: RCP RSP [RSP]"));
        }

        #[cfg(feature = "sys-dc")]
        {
            let dc_m = wasmulator_dc::DcMachine::new();
            let mut dc_app = TuiApp::new(
                Box::new(dc_m),
                String::from("dc-synthetic-smoke.bin"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            dc_app.step_frame().unwrap();
            let dc_screen = render_screen(&dc_app);
            assert!(dc_screen.contains("CPU: SH-4 (200 MHz) [GPR]"));
            assert!(dc_screen.contains("SH-4: SR:$"));
            assert!(dc_screen.contains("ARM7DI AICA:"));
            assert!(dc_screen.contains("640x480 4:3"));
            assert!(dc_screen.contains("DC PVR2 TA / OIT / AICA / GD-ROM / VMU LCD 48x32"));
            assert!(dc_screen.contains("PVR2:"));
            assert!(dc_screen.contains("SND :"));
            assert!(dc_screen.contains("IO  :"));
            assert!(dc_screen.contains("VMU 48x32 [d1]"));
            assert!(dc_screen.contains("[F3]SH4/FPU/TLB/ARM7"));

            // Cycle through FPU/SIMD -> MMU/TLB -> ARM7DI AICA (`F3` x 3)
            dc_app.cycle_dc_reg_bank();
            assert!(render_screen(&dc_app).contains("[FPU/SIMD]"));
            dc_app.cycle_dc_reg_bank();
            assert!(render_screen(&dc_app).contains("[MMU/TLB]"));
            dc_app.cycle_dc_reg_bank();
            assert!(render_screen(&dc_app).contains("CPU: ARM7DI (AICA) [ARM7DI]"));
        }

        #[cfg(feature = "sys-dos")]
        {
            let mut dos_app = TuiApp::new(
                Box::new(crate::factory::DosCliMachine(
                    wasmulator_dos::DosMachine::new(),
                )),
                String::from("dos.com"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            let normal = render_screen(&dos_app);
            assert!(normal.contains("[F12]CGA-Comp"));
            dos_app.keyboard_capture = true;
            let capture = render_screen(&dos_app);
            assert!(
                !capture.contains("[F12]CGA-Comp"),
                "DOS keyboard capture footer hint must omit [F12]CGA-Comp"
            );
        }

        #[cfg(feature = "sys-fmtowns")]
        {
            let mut ft_app = TuiApp::new(
                Box::new(crate::factory::FmTownsCliMachine(
                    wasmulator_fmtowns::FmTownsMachine::new(),
                )),
                String::from("fmtowns.iso"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            let normal = render_screen(&ft_app);
            assert!(normal.contains("[F12]Scan"));
            ft_app.keyboard_capture = true;
            let capture = render_screen(&ft_app);
            assert!(
                !capture.contains("[F12]Scan"),
                "FM Towns keyboard capture footer hint must omit [F12]Scan"
            );
        }

        #[cfg(feature = "sys-c64")]
        {
            let mut c64_app = TuiApp::new(
                Box::new(wasmulator_c64::C64Machine::new()),
                String::from("c64-synthetic-smoke.prg"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            c64_app.step_frame().unwrap();
            let normal = render_screen(&c64_app);
            assert!(normal.contains("CPU: MOS 6510"));
            assert!(normal.contains("384x272 4:3 PAL 6581"));
            assert!(normal.contains("C64 VIC-II / SID 6581 / CIA1-2 / 1541"));
            assert!(normal.contains("[Space]C64-Space"));
            assert!(normal.contains("[F12]Bord"));
            c64_app.keyboard_capture = true;
            let capture = render_screen(&c64_app);
            assert!(capture.contains("RESTORE-NMI"));
            assert!(
                !capture.contains("[F12]Bord"),
                "C64 keyboard capture footer hint must omit normal-mode [F12]Bord"
            );
        }

        #[cfg(feature = "sys-amiga")]
        {
            let mut am_app = TuiApp::new(
                Box::new(wasmulator_amiga::AmigaMachine::new()),
                String::from("amiga-synthetic-smoke.adf"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            am_app.step_frame().unwrap();
            let normal = render_screen(&am_app);
            assert!(normal.contains("CPU: MC68000 (OCS)"));
            assert!(normal.contains("A500 Copper / Blitter / Denise-Lisa / Paula / CoW"));
            assert!(normal.contains("[Space]Amiga-Space"));
            assert!(normal.contains("[F12]Deint"));
            am_app.keyboard_capture = true;
            let capture = render_screen(&am_app);
            assert!(capture.contains("[Ins/PgDn]HELP"));
            assert!(
                !capture.contains("[F12]Deint"),
                "Amiga keyboard capture footer hint must omit normal-mode [F12]Deint"
            );
        }

        #[cfg(feature = "sys-coleco")]
        {
            let mut app = TuiApp::new(
                Box::new(wasmulator_coleco::ColecoMachine::new()),
                String::from("coleco-synthetic-smoke.col"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            app.step_frame().unwrap();
            let s = render_screen(&app);
            assert!(s.contains("CPU: Z80A (Coleco)"));
            assert!(s.contains("256x192 4:3 NTSC"));
            assert!(s.contains("ColecoVision TMS9918A / SN76489 / SGM / OS7"));
            assert!(s.contains("VDP :"));
            assert!(s.contains("AUD :"));
            assert!(s.contains("[F12]Overscan"));
        }

        #[cfg(feature = "sys-atari")]
        {
            let mut app = TuiApp::new(
                Box::new(wasmulator_atari::AtariMachine::new()),
                String::from("atari2600-synthetic-smoke.a26"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            app.step_frame().unwrap();
            let s = render_screen(&app);
            assert!(s.contains("CPU: MOS 6507 (2600)"));
            assert!(s.contains("Atari 2600 TIA / RIOT / POKEY"));
            assert!(s.contains("VID :"));
            assert!(s.contains("AUD :"));
            assert!(s.contains("[B]Color/BW"));
        }

        #[cfg(feature = "sys-lynx")]
        {
            let mut app = TuiApp::new(
                Box::new(wasmulator_lynx::LynxMachine::new()),
                String::from("lynx-synthetic-smoke.lnx"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            app.step_frame().unwrap();
            let s = render_screen(&app);
            assert!(s.contains("CPU: WDC 65SC02 (Lynx)"));
            assert!(s.contains("160x102 YOKO Lynx2"));
            assert!(s.contains("Atari Lynx Suzy SCB / Mikey LCD / Stereo"));
            assert!(s.contains("SUZY:"));
            assert!(s.contains("LCD :"));
            assert!(s.contains("[F6]TATE/Ori"));
        }
    }
}
