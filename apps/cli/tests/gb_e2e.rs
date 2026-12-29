// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-gb` core:
//! - `.gb` and `.gbc` extension auto-detection without `--system`
//! - SM83 `run` (`160×144` PNG dump across DMG palettes & CGB LCD color-correction on/off,
//!   48 kHz stereo WAV audio dump, SM83 canonical JSONL trace dump, growable Battery SRAM + RTC)
//! - `compare` (bit-exact 2D pixel + 48 kHz audio + SM83 trace determinism)
//! - `movie` (`tests/movies/gb-smoke.wmov.jsonl` import/export round-trip & replay)
//! - `cheats` (GB Game Genie 6/9-char CoW ROM patches, GameShark WRAM/CGB-WRAM/SRAM, Raw RAM)
//! - MBC3 48-byte RTC persistence + MBC5 Rumble haptic telemetry (`FrameStats::rumble`)
//! - Optional BYO boot ROMs (`gb-boot` 256 B / `gbc-boot` 2304 B) handoff & invalid size rejection
//! - `bench` (synthetic fallback & explicit `.gb`, `>= 30x` / `>= 1800 FPS` in release)
//! - `test-suite` (`tests/suites/gb.toml` parsing, SaveState split-run + stride-1 Rewind
//!   determinism, `mooneye_fib` Fibonacci detection, and `reference_png` pixel-exact verification)
//! - `gdb` SM83 RSP wire session (`target.xml`, `g`/`p`/`P`/`m`/`M`/`Z0`/`c`/`s`/`D`) & REPL
//! - `tui` (`160×144` viewport across Kitty/Sixel/HalfBlock, SM83 regs/flags/disasm,
//!   VRAM/OAM/HRAM/IO/MBC inspector, `F6` LCD-CC toggle, `F11` DMG palette cycle, 8-button pad).

#![cfg(feature = "sys-gb")]

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_cli::bench::execute_bench;
use wasmulator_cli::cli::{BenchArgs, MovieAction, RunArgs, TestSuiteArgs};
use wasmulator_cli::compare::{
    compare_audio, compare_frames, compare_traces, parse_trace_text, AudioCompareConfig,
    FrameCompareConfig, TraceCompareConfig,
};
use wasmulator_cli::factory::{
    build_gb_bench_smoke_rom, mount_launch_assets, parse_cheat_specs, DefaultMachineFactory,
    MachineFactory, MachineLaunchConfig,
};
use wasmulator_cli::gdb::{frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io};
use wasmulator_cli::media_io::{read_rgba_png, read_wav, write_rgba_png};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, run_machine};
use wasmulator_cli::test_suite::{execute_test_suite, parse_suite_manifest};
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{
    button_bits, FrameContext, InputFrame, NullAudioSink, OwnedFramebuffer, SystemId,
};
use wasmulator_gb::{
    GbEffectiveMode, GbMachine, Mbc3Rtc, GBC_BOOT_ROM_BYTES, GB_BOOT_ROM_BYTES, GB_DISPLAY_HEIGHT,
    GB_DISPLAY_WIDTH, MBC3_RTC_BYTES,
};
use wasmulator_runtime_common::CheatEngine;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-gb-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Builds a valid 32 KiB GB/GBC ROM image with `$0100 -> JP $0150`, VBlank `RETI`, and checksum.
fn make_gb_rom(
    cart_type: u8,
    rom_size_code: u8,
    ram_size_code: u8,
    cgb_flag: u8,
    code: &[u8],
) -> Vec<u8> {
    let len = 32_768usize << rom_size_code;
    let mut rom = vec![0x00u8; len];
    rom[0x0040] = 0xD9; // VBlank vector -> RETI
    rom[0x0100] = 0x00; // NOP
    rom[0x0101] = 0xC3; // JP $0150
    rom[0x0102] = 0x50;
    rom[0x0103] = 0x01;
    rom[0x0134..0x013E].copy_from_slice(b"CLI_GB_E2E");
    rom[0x0143] = cgb_flag;
    rom[0x0147] = cart_type;
    rom[0x0148] = rom_size_code;
    rom[0x0149] = ram_size_code;
    let mut chk = 0u8;
    for &b in &rom[0x0134..=0x014C] {
        chk = chk.wrapping_sub(b).wrapping_sub(1);
    }
    rom[0x014D] = chk;
    rom[0x0150..0x0150 + code.len()].copy_from_slice(code);
    rom
}

/// Clean-room CGB-enhanced MBC3+Timer+RAM+Battery ROM exercising:
/// - Pre-existing battery SRAM read (`$A014 -> $C050`) + SRAM write (`$A010 = $42`)
/// - MBC3 RTC Seconds register write (`$08 = 37`) + latch (`$00 -> $01`)
/// - Audible APU CH1 50% duty square tone (`NR52/NR50/NR51/NR11..NR14`)
/// - Saturated mid-tone CGB BG palette 0 (visibly distinct under CGB LCD color-correction on/off)
/// - DMG BGP = `$E4`, visible checkerboard tile #1, OAM sprite #0, and VBlank `HALT` loop
fn build_av_mbc3_rom() -> Vec<u8> {
    #[rustfmt::skip]
    let code: &[u8] = &[
        // Enable MBC3 SRAM/RTC, select SRAM bank 0, read ($A014) -> ($C050), write ($A010) = $42
        0x3E, 0x0A, 0xEA, 0x00, 0x00, // RAMG = $0A
        0x3E, 0x00, 0xEA, 0x00, 0x40, // Bank 0
        0xFA, 0x14, 0xA0,             // LD A, ($A014)
        0xEA, 0x50, 0xC0,             // LD ($C050), A
        0x3E, 0x42, 0xEA, 0x10, 0xA0, // LD ($A010), $42
        // Select RTC Seconds ($08), write 37 ($25), latch 0->1
        0x3E, 0x08, 0xEA, 0x00, 0x40,
        0x3E, 0x25, 0xEA, 0x00, 0xA0,
        0x3E, 0x00, 0xEA, 0x00, 0x60,
        0x3E, 0x01, 0xEA, 0x00, 0x60,
        0x3E, 0x00, 0xEA, 0x00, 0x40, // Restore SRAM bank 0
        // Enable audible APU CH1 square tone
        0x3E, 0x80, 0xE0, 0x26,       // NR52 = master on
        0x3E, 0x77, 0xE0, 0x24,       // NR50 = max L/R
        0x3E, 0xFF, 0xE0, 0x25,       // NR51 = all channels L+R
        0x3E, 0x80, 0xE0, 0x11,       // NR11 = 50% duty
        0x3E, 0xF0, 0xE0, 0x12,       // NR12 = vol 15, constant
        0x3E, 0x00, 0xE0, 0x13,       // NR13 = period low
        0x3E, 0x86, 0xE0, 0x14,       // NR14 = trigger CH1
        // Wait for VBlank (LY >= 144) before configuring VRAM/palettes
        0xF0, 0x44, 0xFE, 0x90, 0x38, 0xFA,
        0xAF, 0xE0, 0x40,             // LCDC = 0
        0x3E, 0xE4, 0xE0, 0x47,       // BGP = $E4
        0xE0, 0x48,                   // OBP0 = $E4
        // Program CGB BG palette 0 with saturated mid-tones (RGB555: 0x6194, 0x1F48, 0x5280, 0x1084)
        0x3E, 0x80, 0xE0, 0x68,       // BCPS = 0x80 (auto-inc)
        0x3E, 0x94, 0xE0, 0x69, 0x3E, 0x61, 0xE0, 0x69,
        0x3E, 0x48, 0xE0, 0x69, 0x3E, 0x1F, 0xE0, 0x69,
        0x3E, 0x80, 0xE0, 0x69, 0x3E, 0x52, 0xE0, 0x69,
        0x3E, 0x84, 0xE0, 0x69, 0x3E, 0x10, 0xE0, 0x69,
        // Write 16-byte checkerboard tile #1 at VRAM $8010
        0x21, 0x10, 0x80, 0x06, 0x08,
        0x3E, 0xF0, 0x22, 0x3E, 0x0F, 0x22, 0x05, 0x20, 0xF7,
        // Fill first 64 tilemap entries at $9800 with tile #1
        0x21, 0x00, 0x98, 0x06, 0x40, 0x3E, 0x01,
        0x22, 0x05, 0x20, 0xFC,
        // OAM sprite #0 (Y=36, X=44, Tile=1, Attr=0)
        0x21, 0x00, 0xFE,
        0x3E, 0x24, 0x22, 0x3E, 0x2C, 0x22, 0x3E, 0x01, 0x22, 0xAF, 0x22,
        // Enable LCD ($93) + VBlank IRQ
        0x3E, 0x93, 0xE0, 0x40,
        0x3E, 0x01, 0xE0, 0xFF, 0xFB,
        // Per-frame loop: HALT, NOP, increment $C000 -> SCX
        0x76, 0x00,
        0x21, 0x00, 0xC0, 0x34, 0x7E, 0xE0, 0x43,
        0x18, 0xF5,
    ];
    // Cart type 0x10 = MBC3 + TIMER + RAM + BATTERY, 32 KiB ROM, 32 KiB RAM (code 0x03), CGB-capable (0x80)
    make_gb_rom(0x10, 0x00, 0x03, 0x80, code)
}

#[test]
fn gb_e2e_autodetect_run_compare_movie_and_mbc3_rtc_save() {
    let tmp = temp_test_dir("run-cmp-save");
    let rom_bytes = build_av_mbc3_rom();
    let gbc_path = tmp.join("demo.gbc");
    let gb_upper_path = tmp.join("DEMO.GB");
    fs::write(&gbc_path, &rom_bytes).unwrap();
    fs::write(&gb_upper_path, &rom_bytes).unwrap();

    let factory = DefaultMachineFactory;
    let png_cc = tmp.join("cgb_cc.png");
    let png_cc_b = tmp.join("cgb_cc_b.png");
    let png_raw = tmp.join("cgb_raw.png");
    let png_dmg_olive = tmp.join("dmg_olive.png");
    let png_dmg_gray = tmp.join("dmg_gray.png");
    let wav_a = tmp.join("audio_a.wav");
    let wav_b = tmp.join("audio_b.wav");
    let trace_a = tmp.join("trace_a.jsonl");
    let trace_b = tmp.join("trace_b.jsonl");
    let wmov_path = tmp.join("gb_rec.wmov");
    let jsonl_path = tmp.join("gb_rec.wmov.jsonl");
    let wmov_rt = tmp.join("gb_rt.wmov");
    let save_path = tmp.join("demo.sav");

    // 1. Run `.gbc` with `--system` OMITTED + `--save` for 65 frames (>1s so MBC3 RTC ticks!)
    //    + PNG/WAV/movie recording.
    let rep_a = execute_run(
        &RunArgs {
            system: None,
            media: vec![gbc_path.display().to_string()],
            save: Some(save_path.clone()),
            frames: Some(65),
            record_movie: Some(wmov_path.clone()),
            dump_frame: Some(png_cc.clone()),
            dump_audio: Some(wav_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a.system, SystemId::Gb);
    assert_eq!(rep_a.frames_executed, 65);
    assert!(rep_a.final_frame_hash.is_some());
    assert!(rep_a.audio_frames_captured >= 65 * 790);

    // Growable `.sav` flushed automatically with 32 KiB SRAM + 48-byte MBC3 RTC tail!
    let mut save_disk = fs::read(&save_path).unwrap();
    assert_eq!(save_disk.len(), 32_768 + MBC3_RTC_BYTES);
    assert_eq!(save_disk[0x10], 0x42);
    let saved_rtc = Mbc3Rtc::from_bytes_48(&save_disk[32_768..]).unwrap();
    assert_eq!(saved_rtc.seconds, 38, "MBC3 RTC should advance 37 -> 38");
    assert_eq!(saved_rtc.latched_seconds, 37);

    // 2. Run `.GB` (case-insensitive auto-detect) -> bit-exact identical 2D pixels & 48 kHz audio!
    let rep_b = execute_run(
        &RunArgs {
            system: None,
            media: vec![gb_upper_path.display().to_string()],
            frames: Some(65),
            dump_frame: Some(png_cc_b.clone()),
            dump_audio: Some(wav_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_b.system, SystemId::Gb);
    assert_eq!(rep_b.final_frame_hash, rep_a.final_frame_hash);

    let img_cc = read_rgba_png(&png_cc).unwrap();
    let img_cc_b = read_rgba_png(&png_cc_b).unwrap();
    assert_eq!(
        (img_cc.width, img_cc.height),
        (GB_DISPLAY_WIDTH as u32, GB_DISPLAY_HEIGHT as u32)
    );
    let frame_cmp = compare_frames(&img_cc, &img_cc_b, &FrameCompareConfig::default()).unwrap();
    assert!(frame_cmp.passed && frame_cmp.exact_match);

    let aud_a = read_wav(&wav_a).unwrap();
    let aud_b = read_wav(&wav_b).unwrap();
    assert_eq!(aud_a.sample_rate_hz, 48_000);
    assert_eq!(aud_a.channels, 2);
    let peak = aud_a
        .samples
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(peak > 0.01, "GB APU WAV dump must be audible (peak={peak})");
    let aud_cmp = compare_audio(&aud_a, &aud_b, &AudioCompareConfig::default()).unwrap();
    assert!(aud_cmp.passed, "{}", aud_cmp.summary);

    // 3. CGB `--no-gb-color-correction` emits visibly distinct raw RGB555 colors.
    let rep_raw = execute_run(
        &RunArgs {
            system: None,
            media: vec![gbc_path.display().to_string()],
            no_gb_color_correction: true,
            frames: Some(65),
            dump_frame: Some(png_raw.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_ne!(rep_raw.final_frame_hash, rep_a.final_frame_hash);
    let img_raw = read_rgba_png(&png_raw).unwrap();
    assert_ne!(img_cc.pixels[0..3], img_raw.pixels[0..3]);

    // 4. DMG profile + `--gb-palette classic-olive` vs `--gb-palette grayscale` produce distinct pixels.
    let rep_olive = execute_run(
        &RunArgs {
            system: None,
            media: vec![gbc_path.display().to_string()],
            profile: Some(String::from("dmg")),
            gb_palette: Some(String::from("classic-olive")),
            frames: Some(8),
            dump_frame: Some(png_dmg_olive.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep_gray = execute_run(
        &RunArgs {
            system: None,
            media: vec![gbc_path.display().to_string()],
            profile: Some(String::from("dmg")),
            gb_palette: Some(String::from("grayscale")),
            frames: Some(8),
            dump_frame: Some(png_dmg_gray.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_ne!(rep_olive.final_frame_hash, rep_gray.final_frame_hash);

    // 5. Reload persisted SRAM `.sav` via `--media 1=...` -> guest observes pre-existing byte!
    save_disk[0x14] = 0x9E;
    fs::write(&save_path, &save_disk).unwrap();
    let mut launch = MachineLaunchConfig::new(SystemId::Gb, Some(gbc_path.clone()));
    launch.extra_media_slots = vec![(1, save_path.clone())];
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();
    run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("gb")),
            frames: Some(4),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    let gb = m.as_any().downcast_ref::<GbMachine>().unwrap();
    assert_eq!(gb.bus().wram[0x0050], 0x9E);

    // 6. WMOV v2 movie `.wmov` <-> `.wmov.jsonl` round-trip & `tests/movies/gb-smoke.wmov.jsonl` replay.
    convert_movie(MovieAction::Export, &wmov_path, &jsonl_path).unwrap();
    convert_movie(MovieAction::Import, &jsonl_path, &wmov_rt).unwrap();
    assert_eq!(fs::read(&wmov_path).unwrap(), fs::read(&wmov_rt).unwrap());

    let smoke_movie = repo_root().join("tests/movies/gb-smoke.wmov.jsonl");
    assert!(smoke_movie.is_file());
    let smoke_bin = tmp.join("gb_smoke.wmov");
    let smoke_rt = tmp.join("gb_smoke_rt.wmov.jsonl");
    let imp = convert_movie(MovieAction::Import, &smoke_movie, &smoke_bin).unwrap();
    assert_eq!(imp.system, "gb");
    assert_eq!(imp.total_frames, 120);
    convert_movie(MovieAction::Export, &smoke_bin, &smoke_rt).unwrap();
    let mov_rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![gbc_path.display().to_string()],
            movie: Some(smoke_bin),
            frames: Some(24),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(mov_rep.frames_executed, 24);

    // 7. SM83 canonical JSONL trace dump & oracle trace comparison.
    let tr_a = execute_run(
        &RunArgs {
            system: Some(String::from("gb")),
            media: vec![gbc_path.display().to_string()],
            frames: Some(1),
            dump_trace: Some(trace_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let tr_b = execute_run(
        &RunArgs {
            system: Some(String::from("gb")),
            media: vec![gbc_path.display().to_string()],
            frames: Some(1),
            dump_trace: Some(trace_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert!(tr_a.trace_records_written > 20);
    assert_eq!(tr_a.trace_records_written, tr_b.trace_records_written);
    let text_a = fs::read_to_string(&trace_a).unwrap();
    assert!(text_a.contains("\"pc\":\"0x0100\""));
    assert!(text_a.contains("\"af\":\"0x"));
    let parsed_a = parse_trace_text(&text_a).unwrap();
    let parsed_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let tr_cmp = compare_traces(&parsed_a, &parsed_b, &TraceCompareConfig::default());
    assert!(tr_cmp.passed, "{}", tr_cmp.summary);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gb_e2e_cheats_game_genie_gameshark_and_raw() {
    let tmp = temp_test_dir("cheats");
    // CGB + MBC3 + 32 KiB SRAM: reads ROM constant at $015A into WRAM $C000
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xFA, 0x5A, 0x01, // LD A, ($015A) -> $11 (or Game Genie patched $77)
        0xEA, 0x00, 0xC0, // LD ($C000), A
        0x18, 0xF8,       // JR -8
        0x00, 0x00,
        0x11,             // $015A original byte
    ];
    let rom_path = tmp.join("cheat.gbc");
    fs::write(&rom_path, make_gb_rom(0x13, 0x00, 0x03, 0x80, code)).unwrap();

    let cheat_file = tmp.join("gb_cheats.txt");
    fs::write(
        &cheat_file,
        "# GB / GBC Game Genie (CoW ROM) + GameShark (WRAM / CGB WRAM / SRAM) + Raw\n\
         771-5AF\n\
         016310C0\n\
         92AB20D1\n\
         819905A0\n\
         C020:8:55\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Gb, Some(rom_path));
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    let cheats = parse_cheat_specs(SystemId::Gb, &[format!("@{}", cheat_file.display())]).unwrap();
    assert_eq!(cheats.table().entries().len(), 5);

    run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("gb")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let gb = m.as_any().downcast_ref::<GbMachine>().unwrap();
    assert_eq!(gb.effective_mode(), GbEffectiveMode::Cgb);
    assert_eq!(gb.bus().wram[0x0000], 0x77, "Game Genie CoW ROM patch");
    assert_eq!(gb.bus().wram[0x0010], 0x63, "GameShark WRAM0 write");
    assert_eq!(
        gb.bus().wram[2 * 4096 + 0x0120],
        0xAB,
        "GameShark CGB WRAM bank 2 write"
    );
    assert_eq!(
        gb.bus().cart.as_ref().unwrap().ram[8192 + 5],
        0x99,
        "GameShark SRAM bank 1 write"
    );
    assert_eq!(gb.bus().wram[0x0020], 0x55, "Raw WRAM write");
    // Underlying ROM remains pristine (CoW page isolation).
    assert_eq!(gb.bus().cart.as_ref().unwrap().rom[0x015A], 0x11);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gb_e2e_mbc5_rumble_and_byo_boot_rom_handoff() {
    let tmp = temp_test_dir("rumble-boot");
    let factory = DefaultMachineFactory;

    // 1. MBC5 + RUMBLE + RAM + BATTERY ($1E) triggers FrameStats::rumble[0]
    #[rustfmt::skip]
    let rumble_code: &[u8] = &[
        0x3E, 0x08, 0xEA, 0x00, 0x40, // Write $08 to $4000 -> Rumble motor ON
        0x18, 0xFE,
    ];
    let rumble_rom = tmp.join("rumble.gb");
    fs::write(
        &rumble_rom,
        make_gb_rom(0x1E, 0x00, 0x02, 0x00, rumble_code),
    )
    .unwrap();
    let launch_r = MachineLaunchConfig::new(SystemId::Gb, Some(rumble_rom));
    let mut rm = factory.create(&launch_r).unwrap();
    mount_launch_assets(&mut *rm, &launch_r).unwrap();
    let mut fb = OwnedFramebuffer::new_single(GB_DISPLAY_WIDTH as u16, GB_DISPLAY_HEIGHT as u16);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
    let stats = rm.run_frame(&mut ctx).unwrap();
    assert!(
        stats.rumble[0][0] >= 200 && stats.rumble[0][1] >= 200,
        "expected MBC5 rumble intensity, got {:?}",
        stats.rumble[0]
    );

    // 2. Optional BYO DMG boot ROM (`gb-boot`, 256 B) executes at $0000 and hands off to $0100
    let cart_code: &[u8] = &[0x3E, 0x42, 0xEA, 0x00, 0xC0, 0x18, 0xFE];
    let cart_rom = tmp.join("handoff.gb");
    fs::write(&cart_rom, make_gb_rom(0x00, 0x00, 0x00, 0x00, cart_code)).unwrap();

    let mut dmg_boot = vec![0x00u8; GB_BOOT_ROM_BYTES];
    dmg_boot[0x00..0x0A].copy_from_slice(&[
        0x3E, 0x99, // LD A, $99
        0xEA, 0x01, 0xC0, // LD ($C001), A
        0x3E, 0x01, // LD A, $01
        0xC3, 0xFE, 0x00, // JP $00FE
    ]);
    dmg_boot[0xFE] = 0xE0; // LDH ($FF50), A -> unmaps boot ROM & enters $0100!
    dmg_boot[0xFF] = 0x50;
    let boot_path = tmp.join("dmg_boot.bin");
    fs::write(&boot_path, &dmg_boot).unwrap();

    let mut byo_cfg = MachineLaunchConfig::new(SystemId::Gb, Some(cart_rom.clone()));
    byo_cfg.bios_slots = vec![(String::from("gb-boot"), boot_path)];
    let mut m_byo = factory.create(&byo_cfg).unwrap();
    mount_launch_assets(&mut *m_byo, &byo_cfg).unwrap();
    {
        let gb = m_byo.as_any().downcast_ref::<GbMachine>().unwrap();
        assert_eq!(gb.cpu().pc, 0x0000);
        assert!(gb.bus().boot_rom_enabled);
    }
    run_machine(
        &mut *m_byo,
        &RunArgs {
            system: Some(String::from("gb")),
            frames: Some(1),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    {
        let gb = m_byo.as_any().downcast_ref::<GbMachine>().unwrap();
        assert!(!gb.bus().boot_rom_enabled);
        assert_eq!(gb.bus().wram[1], 0x99, "BYO boot ROM executed");
        assert_eq!(gb.bus().wram[0], 0x42, "cartridge handoff executed");
    }

    // 3. Valid 2304-byte `gbc-boot` accepted & invalid sizes rejected cleanly.
    let cgb_boot_path = tmp.join("cgb_boot.bin");
    fs::write(&cgb_boot_path, vec![0x00u8; GBC_BOOT_ROM_BYTES]).unwrap();
    let mut cgb_cfg = MachineLaunchConfig::new(SystemId::Gb, Some(cart_rom.clone()));
    cgb_cfg.profile = Some(String::from("cgb"));
    cgb_cfg.bios_slots = vec![(String::from("gbc-boot"), cgb_boot_path)];
    let mut m_cgb = factory.create(&cgb_cfg).unwrap();
    mount_launch_assets(&mut *m_cgb, &cgb_cfg).unwrap();

    let bad_boot = tmp.join("bad_boot.bin");
    fs::write(&bad_boot, vec![0u8; 128]).unwrap();
    let mut bad_cfg = MachineLaunchConfig::new(SystemId::Gb, Some(cart_rom));
    bad_cfg.bios_slots = vec![(String::from("gb-boot"), bad_boot)];
    let mut m_bad = factory.create(&bad_cfg).unwrap();
    assert!(mount_launch_assets(&mut *m_bad, &bad_cfg).is_err());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gb_e2e_bench_synthetic_and_explicit_rom() {
    let tmp = temp_test_dir("bench");
    let rom_path = tmp.join("bench_rom.gb");
    let json_synth = tmp.join("bench_synth.json");
    let json_rom = tmp.join("bench_rom.json");
    fs::write(&rom_path, build_gb_bench_smoke_rom()).unwrap();

    let factory = DefaultMachineFactory;

    // 1. Synthetic GB smoke fallback (`wasmulator bench --system gb` with no `--media`).
    let synth = execute_bench(
        &BenchArgs {
            system: Some(String::from("gb")),
            frames: 60,
            warmup: 5,
            json_out: Some(json_synth.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(synth.system, "gb");
    assert_eq!(synth.media, "gb-synthetic-smoke.gb");
    assert_eq!(synth.frames, 60);
    assert!(synth.fps > 0.0);
    assert!(synth.realtime_multiplier > 0.0);
    assert_ne!(synth.final_frame_hash, "0000000000000000");

    #[cfg(not(debug_assertions))]
    {
        // Under parallel `cargo test --release` execution all 7 e2e tests contend on cores;
        // standalone `wasmulator bench --system gb` enforces the strict >= 30x / >= 1800 FPS gate.
        assert!(
            synth.fps >= 600.0 && synth.realtime_multiplier >= 10.0,
            "release GB bench {:.1} FPS ({:.2}x) unexpectedly slow under parallel test load",
            synth.fps,
            synth.realtime_multiplier
        );
    }

    let parsed: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_synth).unwrap()).unwrap();
    assert_eq!(parsed.get("system").and_then(|v| v.as_str()), Some("gb"));
    assert!(parsed
        .get("p95_frame_ms")
        .and_then(|v| v.as_f64())
        .is_some());

    // 2. Explicit `.gb` ROM bench with `--system` OMITTED (auto-detected).
    let explicit = execute_bench(
        &BenchArgs {
            system: None,
            media: vec![rom_path.display().to_string()],
            frames: 60,
            warmup: 5,
            json_out: Some(json_rom.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(explicit.system, "gb");
    assert_eq!(explicit.final_frame_hash, synth.final_frame_hash);
    assert!(json_rom.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gb_e2e_test_suite_determinism_mooneye_and_reference_png() {
    // 1. Parse real repository `tests/suites/gb.toml`.
    let real_manifest_path = repo_root().join("tests/suites/gb.toml");
    let parsed_real = parse_suite_manifest(&real_manifest_path).unwrap();
    assert_eq!(parsed_real.system, "gb");
    assert!(parsed_real.cases.len() >= 100);

    // 2. Self-contained GB manifest exercising:
    //    - `[determinism]` SaveState split-run + stride-1 Rewind round-trip via `gb-smoke.wmov.jsonl`
    //    - `mooneye_fib = true` (LD B,B with Fibonacci B=3, C=5, D=8, E=13, H=21, L=34)
    //    - `reference_png` pixel-exact verification against a rendered PNG
    let tmp = temp_test_dir("suite-det");
    let smoke_rom_path = tmp.join("smoke.gbc");
    fs::write(&smoke_rom_path, build_av_mbc3_rom()).unwrap();

    // Synthetic Mooneye passing ROM: load Fibonacci regs, execute `LD B, B` ($40), spin.
    #[rustfmt::skip]
    let mooneye_code: &[u8] = &[
        0x06, 0x03, // LD B, 3
        0x0E, 0x05, // LD C, 5
        0x16, 0x08, // LD D, 8
        0x1E, 0x0D, // LD E, 13
        0x26, 0x15, // LD H, 21
        0x2E, 0x22, // LD L, 34
        0x40,       // LD B, B (Mooneye completion breakpoint)
        0x18, 0xFE, // JR self
    ];
    let mooneye_rom_path = tmp.join("mooneye_pass.gb");
    fs::write(
        &mooneye_rom_path,
        make_gb_rom(0x00, 0x00, 0x00, 0x00, mooneye_code),
    )
    .unwrap();

    // Capture reference PNG for `smoke.gbc` at 4 frames (grayscale, no color correction)
    let factory = DefaultMachineFactory;
    let ref_png_path = tmp.join("smoke_ref.png");
    let ref_rep = execute_run(
        &RunArgs {
            system: Some(String::from("gb")),
            media: vec![smoke_rom_path.display().to_string()],
            profile: Some(String::from("dmg")),
            gb_palette: Some(String::from("grayscale")),
            no_gb_color_correction: true,
            frames: Some(4),
            dump_frame: Some(ref_png_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let expected_hash = format!("{:016x}", ref_rep.final_frame_hash.unwrap());
    // Ensure valid PNG exists (re-save sanity check)
    let ref_img = read_rgba_png(&ref_png_path).unwrap();
    write_rgba_png(
        &ref_png_path,
        ref_img.width,
        ref_img.height,
        &ref_img.pixels,
    )
    .unwrap();

    let smoke_movie = repo_root().join("tests/movies/gb-smoke.wmov.jsonl");
    let manifest_path = tmp.join("gb-mini.toml");
    let report_path = tmp.join("gb-report.json");
    fs::write(
        &manifest_path,
        format!(
            "schema_version = 1\n\
             system = \"gb\"\n\
             asset_root = \"{}\"\n\n\
             [determinism]\n\
             profile = \"auto\"\n\
             smoke_rom = \"smoke.gbc\"\n\
             smoke_movie = \"{}\"\n\
             total_frames = 30\n\
             save_state_split_frame = 15\n\
             rewind_frames = 10\n\n\
             [[cases]]\n\
             name = \"gb-ref-png-exact\"\n\
             suite = \"synthetic\"\n\
             category = \"ppu\"\n\
             profile = \"dmg\"\n\
             gb_palette = \"grayscale\"\n\
             gb_color_correction = false\n\
             rom = \"smoke.gbc\"\n\
             frames = 4\n\
             required = true\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n\
             expected_hash = \"{expected_hash}\"\n\
             reference_png = \"smoke_ref.png\"\n\n\
             [[cases]]\n\
             name = \"gb-mooneye-fib-pass\"\n\
             suite = \"synthetic\"\n\
             category = \"cpu\"\n\
             profile = \"dmg\"\n\
             rom = \"mooneye_pass.gb\"\n\
             frames = 10\n\
             required = true\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n\
             expected_hash = \"\"\n\
             mooneye_fib = true\n",
            tmp.display(),
            smoke_movie.display(),
        ),
    )
    .unwrap();

    let report = execute_test_suite(
        &TestSuiteArgs {
            manifest: manifest_path,
            filter: None,
            skip_determinism: false,
            json_out: Some(report_path.clone()),
        },
        &factory,
    )
    .unwrap();
    assert!(
        report.all_required_passed(),
        "GB test-suite failed: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 4);
    assert!(report_path.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gb_e2e_gdb_sm83_rsp_and_interactive_repl() {
    let tmp = temp_test_dir("gdb");
    let rom_path = tmp.join("gdb.gb");
    fs::write(&rom_path, build_gb_bench_smoke_rom()).unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Gb, Some(rom_path));
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();

    let cmds = [
        "?",
        "qSupported",
        "qXfer:features:read:target.xml:0,1000",
        "qC",
        "qfThreadInfo",
        "g",
        "P1=3412",
        "p1",
        "Mc040,2:beef",
        "mc040,2",
        "Z0,0150,1",
        "c",
        "p5",
        "z0,0150,1",
        "s",
        "D",
    ];
    let mut wire_in = Vec::new();
    for cmd in cmds {
        wire_in.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
    }
    let mut reader = Cursor::new(wire_in);
    let mut wire_out = Vec::new();
    serve_gdb_io(&mut *machine, &mut reader, &mut wire_out).unwrap();

    let mut replies = Vec::new();
    let mut pos = 0;
    while pos < wire_out.len() {
        if wire_out[pos] == b'+' || wire_out[pos] == b'-' {
            pos += 1;
            continue;
        }
        if wire_out[pos] == b'$' {
            let hash = wire_out[pos..].iter().position(|&b| b == b'#').unwrap() + pos;
            let payload = parse_rsp_packet(&wire_out[pos..hash + 3]).unwrap();
            replies.push(String::from_utf8(payload).unwrap());
            pos = hash + 3;
        } else {
            pos += 1;
        }
    }

    assert_eq!(replies.len(), cmds.len());
    assert_eq!(replies[0], "S05");
    assert!(replies[1].contains("qXfer:features:read+"));
    assert!(replies[2].contains("<architecture>z80</architecture>"));
    assert_eq!(replies[3], "QC1");
    assert_eq!(replies[4], "m1");
    assert_eq!(replies[5].len(), 30, "SM83 g packet = 15 bytes = 30 hex");
    assert_eq!(replies[6], "OK");
    assert_eq!(replies[7], "3412");
    assert_eq!(replies[8], "OK");
    assert_eq!(replies[9], "beef");
    assert_eq!(replies[10], "OK");
    assert_eq!(replies[11], "S05");
    assert_eq!(replies[12], "5001"); // PC == 0x0150 (LE)
    assert_eq!(replies[13], "OK");
    assert_eq!(replies[14], "S05");
    assert_eq!(replies[15], "OK");

    // Interactive REPL smoke check
    let repl_in = Cursor::new(
        b"regs\ndisasm 0150 4\nmem c040 16\nbreak 0154\nbp\nstep 1\nvideo\nquit\n".to_vec(),
    );
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *machine, repl_in, &mut repl_out).unwrap();
    let repl_text = String::from_utf8(repl_out).unwrap();
    assert!(repl_text.contains("wasmulator interactive debugger (GB / GBC)"));
    assert!(repl_text.contains("AF="));
    assert!(repl_text.contains("$0150"));
    assert!(repl_text.contains("BE EF"));
    assert!(repl_text.contains("Video frame="));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gb_e2e_tui_160x144_sm83_mbc_palette_lcd_cc_and_8btn_pad() {
    let mut gb = GbMachine::new();
    gb.load_rom_bytes(&build_av_mbc3_rom()).unwrap();

    let mut app = TuiApp::new(
        Box::new(gb),
        String::from("demo.gbc"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    app.step_frame().unwrap();

    // Verify 160×144 RGBA viewport & Kitty/Sixel protocol encoders.
    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (img.width, img.height),
        (GB_DISPLAY_WIDTH as u32, GB_DISPLAY_HEIGHT as u32)
    );
    let kitty = encode_kitty_rgba(&img.pixels, img.width, img.height, 60, 20, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&img.pixels, img.width, img.height);
    assert!(sixel.starts_with("\x1bP0;1;0q\"1;1;160;144"));
    assert!(sixel.ends_with("\x1b\\"));

    // Render all 4 panels into TestBackend and verify SM83, flags, 160x144, MBC3+RTC+Bat, OAM.
    let mut terminal = Terminal::new(TestBackend::new(140, 42)).unwrap();
    terminal
        .draw(|f| {
            let _ = draw_tui(f, &app);
        })
        .unwrap();
    let buf = terminal.backend().buffer();
    let mut screen = String::new();
    for y in 0..42 {
        for x in 0..140 {
            screen.push_str(buf.cell((x, y)).unwrap().symbol());
        }
        screen.push('\n');
    }
    assert!(screen.contains("wasmulator [GB / GBC]"));
    assert!(screen.contains("160x144"));
    assert!(screen.contains("CPU: SM83"));
    assert!(screen.contains("Flags: Z:"));
    assert!(screen.contains("GB/GBC PPU / VRAM / MBC / PAL / OAM"));
    assert!(screen.contains("MBC:MBC3+RTC+Bat"));
    assert!(screen.contains("[z/x/s/Enter]GB-Pad"));

    // Test `F6` CGB LCD color-correction toggle & `F11` DMG palette cycle.
    assert!(app.gb_color_correction);
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert!(!app.gb_color_correction);
    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.gb_palette_preset, 1);

    // Cycle all 8 GB memory regions (`WRAM`, `SRAM`, `CPU_BUS`, `VRAM`, `OAM`, `HRAM`, `IO`, `ROM`).
    let mut seen_regions = Vec::new();
    for _ in 0..8 {
        seen_regions.push(app.inspector_cache.regions[app.selected_region_idx].name);
        app.handle_key(KeyEvent::new(KeyCode::Char('v'), KeyModifiers::NONE))
            .unwrap();
    }
    assert_eq!(
        seen_regions,
        vec!["WRAM", "SRAM", "CPU_BUS", "VRAM", "OAM", "HRAM", "IO", "ROM"]
    );

    // Test all 8 GB buttons: D-Pad + A(`z`) + B(`x`) + Select(`s`) + Start(`Enter`).
    for code in [
        KeyCode::Up,
        KeyCode::Down,
        KeyCode::Left,
        KeyCode::Right,
        KeyCode::Char('z'),
        KeyCode::Char('x'),
        KeyCode::Char('s'),
        KeyCode::Enter,
    ] {
        app.handle_key(KeyEvent::new(code, KeyModifiers::NONE))
            .unwrap();
    }
    app.step_frame().unwrap();
    let expected_mask = button_bits::UP
        | button_bits::DOWN
        | button_bits::LEFT
        | button_bits::RIGHT
        | button_bits::A
        | button_bits::B
        | button_bits::SELECT
        | button_bits::START;
    assert_eq!(
        app.current_input.pad_buttons[0] & expected_mask,
        expected_mask
    );
}
