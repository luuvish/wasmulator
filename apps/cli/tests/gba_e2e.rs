// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-gba` core:
//! - `.gba` extension auto-detection without `--system`
//! - ARM7TDMI `run` (`240×160` PNG dump with/without `--gba-lcd-color-correction`, 48 kHz stereo
//!   WAV audio dump, ARM32 canonical JSONL trace dump, and battery SRAM `.sav` persistence)
//! - `movie` (`tests/movies/gba-smoke.wmov.jsonl` import/export round-trip & replay)
//! - `cheats` (GBA GameShark / Action Replay v1/v3 multi-line slide/conditional/patch + Raw RAM)
//! - Optional BYO `gba-bios` (16 KiB) override + invalid size rejection
//! - `bench` (synthetic fallback & explicit `.gba`, `>= 15x` / `>= 900 FPS` in release)
//! - `test-suite` (`tests/suites/gba.toml` parsing & SaveState split-run + stride-1 Rewind determinism)
//! - `gdb` ARM32 RSP wire session (`g`/`p`/`P`/`m`/`M`/`Z0`/`c`/`s`/`qXfer`) & interactive REPL
//! - `tui` (`240×160` viewport across Kitty/Sixel/HalfBlock, ARM7TDMI regs/disasm, VRAM/PAL/OAM,
//!   BG0..BG3/OBJ layer toggles, LCD color-correction toggle, and 10-button pad).

#![cfg(feature = "sys-gba")]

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
    build_gba_bench_smoke_rom, mount_launch_assets, parse_cheat_specs, DefaultMachineFactory,
    MachineFactory, MachineLaunchConfig,
};
use wasmulator_cli::gdb::{frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, run_machine};
use wasmulator_cli::test_suite::{execute_test_suite, parse_suite_manifest};
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{button_bits, SystemId};
use wasmulator_gba::{layer_mask, GbaMachine, GBA_BIOS_BYTES, SRAM_BYTES};
use wasmulator_runtime_common::CheatEngine;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-gba-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

// ---- Clean-Room Minimal ARMv4T Machine-Code Emitter ----

struct ArmAsm {
    base: u32,
    words: Vec<u32>,
    lit_patches: Vec<(usize, u32)>,
}

impl ArmAsm {
    fn new(base: u32) -> Self {
        Self {
            base,
            words: Vec::new(),
            lit_patches: Vec::new(),
        }
    }

    fn pc(&self) -> u32 {
        self.base + (self.words.len() as u32) * 4
    }

    fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    fn mov_imm(&mut self, rd: u32, imm8: u8) {
        self.emit(0xE3A0_0000 | (rd << 12) | u32::from(imm8));
    }

    fn ldr_lit(&mut self, rd: u32, val: u32) {
        let idx = self.words.len();
        self.lit_patches.push((idx, val));
        self.emit(0xE59F_0000 | (rd << 12));
    }

    fn add_imm(&mut self, rd: u32, rn: u32, imm8: u8) {
        self.emit(0xE280_0000 | (rn << 16) | (rd << 12) | u32::from(imm8));
    }

    fn str32(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE580_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    fn ldr32(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE590_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    fn str8(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE5C0_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    fn ldr8(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE5D0_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    fn str16(&mut self, rd: u32, rn: u32, off8: u8) {
        let hi = u32::from(off8 >> 4);
        let lo = u32::from(off8 & 0xF);
        self.emit(0xE1C0_00B0 | (rn << 16) | (rd << 12) | (hi << 8) | lo);
    }

    fn swi(&mut self, num: u8) {
        self.emit(0xEF00_0000 | (u32::from(num) << 16));
    }

    fn b(&mut self, target: u32) {
        let cur_pc = self.pc();
        let diff = (target as i64 - (cur_pc as i64 + 8)) >> 2;
        self.emit(0xEA00_0000 | ((diff as u32) & 0x00FF_FFFF));
    }

    fn bne(&mut self, target: u32) {
        let cur_pc = self.pc();
        let diff = (target as i64 - (cur_pc as i64 + 8)) >> 2;
        self.emit(0x1A00_0000 | ((diff as u32) & 0x00FF_FFFF));
    }

    fn finish(mut self) -> Vec<u8> {
        let patches = std::mem::take(&mut self.lit_patches);
        for (ins_idx, val) in patches {
            let lit_idx = self.words.len();
            self.words.push(val);
            let ins_pc = self.base + (ins_idx as u32) * 4 + 8;
            let lit_addr = self.base + (lit_idx as u32) * 4;
            let off = lit_addr - ins_pc;
            assert!(off < 4096, "literal pool offset overflow: {off}");
            self.words[ins_idx] |= off;
        }
        let mut bytes = Vec::with_capacity(self.words.len() * 4);
        for w in self.words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }
}

/// Builds a clean-room synthetic `.gba` ROM that exercises:
/// - Auto-detected `SRAM_V113` 32 KiB save backup: reads pre-existing SRAM byte `0x0E00_0014` into
///   EWRAM `0x0200_0050`, and writes `0x42` into SRAM `0x0E00_0010`
/// - Mode 3 `240×160` vibrant mid-tone color fills (distinct raw RGB555 vs reflective LCD LUT)
/// - Audible DMG PSG Channel 1 square tone via `SOUNDCNT_X` / `SOUNDCNT_L` / `SOUND1CNT_*`
/// - VBlank IRQ handler (`0x0300_7FFC`) + `SWI 0x05` (`VBlankIntrWait`) frame pacing
/// - Active OAM sprite #0 for TUI OAM inspector coverage
fn build_av_sram_rom() -> Vec<u8> {
    let entry_addr = 0x0800_00C0u32;
    let irq_addr = 0x0800_0500u32;
    let mut rom = vec![0u8; 0x8000];

    let entry_branch = 0xEA00_0000u32 | (((entry_addr - 0x0800_0008) >> 2) & 0x00FF_FFFF);
    rom[0..4].copy_from_slice(&entry_branch.to_le_bytes());

    rom[0xA0..0xAC].copy_from_slice(b"CLI_GBA_E2E\0");
    rom[0xAC..0xB0].copy_from_slice(b"WMLT");
    rom[0xB0..0xB2].copy_from_slice(b"00");
    rom[0xB2] = 0x96;
    let mut chk: u8 = 0;
    for &b in &rom[0xA0..0xBD] {
        chk = chk.wrapping_sub(b);
    }
    rom[0xBD] = chk.wrapping_sub(0x19);

    // Embed standard Nintendo SDK save-type marker so GbaCartridge auto-detects 32 KiB SRAM.
    rom[0x1000..0x1009].copy_from_slice(b"SRAM_V113");

    let mut a = ArmAsm::new(entry_addr);

    // 1. Read pre-existing SRAM[0x14] -> EWRAM[0x50]; write 0x42 to SRAM[0x10].
    a.ldr_lit(4, 0x0E00_0000);
    a.ldr8(1, 4, 0x14);
    a.ldr_lit(5, 0x0200_0000);
    a.str32(1, 5, 0x50);
    a.mov_imm(2, 0x42);
    a.str8(2, 4, 0x10);

    // 2. Enable audible DMG PSG Channel 1 square wave (master on + L/R max vol + 100% PSG mix).
    a.ldr_lit(4, 0x0400_0060);
    a.mov_imm(1, 0x80);
    a.str16(1, 4, 0x24); // SOUNDCNT_X (0x0400_0084) = master enable
    a.ldr_lit(1, 0xFF77);
    a.str16(1, 4, 0x20); // SOUNDCNT_L (0x0400_0080) = all PSG L/R max
    a.mov_imm(1, 0x02);
    a.str16(1, 4, 0x22); // SOUNDCNT_H (0x0400_0082) = 100% PSG ratio
    a.mov_imm(1, 0x00);
    a.str16(1, 4, 0x00); // SOUND1CNT_L = no sweep
    a.ldr_lit(1, 0xF080);
    a.str16(1, 4, 0x02); // SOUND1CNT_H = vol 15, 50% duty
    a.ldr_lit(1, 0x8600);
    a.str16(1, 4, 0x04); // SOUND1CNT_X = trigger at audible pitch

    // 3. Program BG palette[0] and an active OAM entry #0 so TUI palette/OAM inspector sees them.
    a.ldr_lit(0, 0x0500_0000);
    a.ldr_lit(1, 0x0294);
    a.str16(1, 0, 0);
    a.ldr_lit(0, 0x0700_0000);
    a.mov_imm(1, 0x20); // Y=32, regular OBJ enabled
    a.str16(1, 0, 0);
    a.mov_imm(1, 0x30); // X=48
    a.str16(1, 0, 2);
    a.mov_imm(1, 0x01); // Tile #1
    a.str16(1, 0, 4);

    // 4. Fill Mode 3 VRAM with a saturated mid-tone RGB555 color (`R=20, G=12, B=24` -> `0x6194`)
    //    so raw RGB555 vs reflective LCD color correction produces visibly distinct pixels.
    a.ldr_lit(0, 0x0400_0000);
    a.ldr_lit(1, 0x1403); // Mode 3 | BG2 | OBJ
    a.str16(1, 0, 0);
    a.mov_imm(1, 1 << 3);
    a.str16(1, 0, 4); // DISPSTAT VBlank IRQ enable

    a.ldr_lit(4, 0x0600_0000);
    a.ldr_lit(1, 0x6194_6194);
    a.mov_imm(2, 240);
    let fill = a.pc();
    a.str32(1, 4, 0);
    a.add_imm(4, 4, 4);
    a.emit(0xE252_2001); // SUBS R2, R2, #1
    a.bne(fill);

    // 5. Install VBlank IRQ handler + enable IE/IME.
    a.ldr_lit(0, 0x0300_7FFC);
    a.ldr_lit(1, irq_addr);
    a.str32(1, 0, 0);
    a.ldr_lit(0, 0x0400_0200);
    a.mov_imm(1, 1);
    a.str16(1, 0, 0); // IE = VBlank
    a.str16(1, 0, 8); // IME = 1

    // 6. Frame loop: increment frame counter at EWRAM `0x0200_0000`, call VBlankIntrWait.
    let loop_pc = a.pc();
    a.ldr32(1, 5, 0);
    a.add_imm(1, 1, 1);
    a.str32(1, 5, 0);
    a.swi(0x05);
    a.b(loop_pc);

    let main_bytes = a.finish();
    rom[0xC0..0xC0 + main_bytes.len()].copy_from_slice(&main_bytes);

    let mut irq = ArmAsm::new(irq_addr);
    irq.ldr_lit(0, 0x0400_0202);
    irq.mov_imm(1, 1);
    irq.str16(1, 0, 0); // Ack IF VBlank
    irq.ldr_lit(0, 0x0300_7FF8);
    irq.str16(1, 0, 0); // Mark BIOS IntrCheckFlags VBlank
    irq.emit(0xE12F_FF1E); // BX LR
    let irq_bytes = irq.finish();
    rom[0x500..0x500 + irq_bytes.len()].copy_from_slice(&irq_bytes);

    rom
}

fn read_ewram_u32(gba: &GbaMachine, addr: u32) -> u32 {
    let off = (addr as usize) & 0x3_FFFF;
    let ram = &gba.bus().ewram;
    u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]])
}

fn read_iwram_u32(gba: &GbaMachine, addr: u32) -> u32 {
    let off = (addr as usize) & 0x7FFF;
    let ram = &gba.bus().iwram;
    u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]])
}

#[test]
fn gba_e2e_autodetect_run_compare_movie_and_sram_save() {
    let tmp = temp_test_dir("run-cmp-save");
    let rom_bytes = build_av_sram_rom();
    let gba_path = tmp.join("demo.gba");
    let upper_path = tmp.join("DEMO.GBA");
    fs::write(&gba_path, &rom_bytes).unwrap();
    fs::write(&upper_path, &rom_bytes).unwrap();

    let factory = DefaultMachineFactory;
    let png_raw = tmp.join("raw.png");
    let png_raw_b = tmp.join("raw_b.png");
    let png_cc = tmp.join("lcd_cc.png");
    let wav_a = tmp.join("audio_a.wav");
    let wav_b = tmp.join("audio_b.wav");
    let trace_a = tmp.join("trace_a.jsonl");
    let trace_b = tmp.join("trace_b.jsonl");
    let wmov_path = tmp.join("gba_rec.wmov");
    let jsonl_path = tmp.join("gba_rec.wmov.jsonl");
    let wmov_rt = tmp.join("gba_rt.wmov");
    let save_path = tmp.join("demo.sav");

    // 1. Run `.gba` with `--system` OMITTED + `--save` + PNG/WAV/movie recording.
    let rep_a = execute_run(
        &RunArgs {
            system: None,
            media: vec![gba_path.display().to_string()],
            save: Some(save_path.clone()),
            frames: Some(6),
            record_movie: Some(wmov_path.clone()),
            dump_frame: Some(png_raw.clone()),
            dump_audio: Some(wav_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a.system, SystemId::Gba);
    assert_eq!(rep_a.frames_executed, 6);
    assert!(rep_a.final_frame_hash.is_some());
    assert!(rep_a.audio_frames_captured >= 6 * 790);

    // SRAM save file was created and auto-flushed on exit with ARM7TDMI's 0x42 write!
    let mut save_disk = fs::read(&save_path).unwrap();
    assert_eq!(save_disk.len(), SRAM_BYTES);
    assert_eq!(save_disk[0x10], 0x42);

    // 2. Run `.GBA` (case-insensitive auto-detect) -> identical PNG & audio!
    let rep_b = execute_run(
        &RunArgs {
            system: None,
            media: vec![upper_path.display().to_string()],
            frames: Some(6),
            dump_frame: Some(png_raw_b.clone()),
            dump_audio: Some(wav_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_b.system, SystemId::Gba);
    assert_eq!(rep_b.final_frame_hash, rep_a.final_frame_hash);

    // 3. Run with `--gba-lcd-color-correction` -> distinct reflective LCD gamma-corrected PNG!
    let rep_cc = execute_run(
        &RunArgs {
            system: None,
            media: vec![gba_path.display().to_string()],
            gba_lcd_color_correction: true,
            frames: Some(6),
            dump_frame: Some(png_cc.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_ne!(rep_cc.final_frame_hash, rep_a.final_frame_hash);

    let img_a = read_rgba_png(&png_raw).unwrap();
    let img_b = read_rgba_png(&png_raw_b).unwrap();
    let img_cc = read_rgba_png(&png_cc).unwrap();
    assert_eq!((img_a.width, img_a.height), (240, 160));
    assert_eq!((img_cc.width, img_cc.height), (240, 160));
    assert_ne!(img_a.pixels[0..3], img_cc.pixels[0..3]);

    let frame_cmp = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(frame_cmp.passed && frame_cmp.exact_match);

    let aud_a = read_wav(&wav_a).unwrap();
    let aud_b = read_wav(&wav_b).unwrap();
    assert_eq!(aud_a.sample_rate_hz, 48_000);
    assert_eq!(aud_a.channels, 2);
    let peak = aud_a
        .samples
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(
        peak > 0.01,
        "GBA PSG WAV dump must be audible (peak={peak})"
    );
    let aud_cmp = compare_audio(&aud_a, &aud_b, &AudioCompareConfig::default()).unwrap();
    assert!(aud_cmp.passed, "{}", aud_cmp.summary);

    // 4. Reload persisted SRAM `.sav` via `--media 1=...` and verify guest reads updated byte!
    save_disk[0x14] = 0x9E;
    fs::write(&save_path, &save_disk).unwrap();
    let mut launch = MachineLaunchConfig::new(SystemId::Gba, Some(gba_path.clone()));
    launch.extra_media_slots = vec![(1, save_path.clone())];
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();
    run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("gba")),
            frames: Some(2),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    let gba = m.as_any().downcast_ref::<GbaMachine>().unwrap();
    assert_eq!(read_ewram_u32(gba, 0x0200_0050), 0x9E);

    // 5. Movie `.wmov` <-> `.wmov.jsonl` round-trip & repo `tests/movies/gba-smoke.wmov.jsonl` replay.
    convert_movie(MovieAction::Export, &wmov_path, &jsonl_path).unwrap();
    convert_movie(MovieAction::Import, &jsonl_path, &wmov_rt).unwrap();
    assert_eq!(fs::read(&wmov_path).unwrap(), fs::read(&wmov_rt).unwrap());

    let smoke_movie = repo_root().join("tests/movies/gba-smoke.wmov.jsonl");
    assert!(smoke_movie.is_file());
    let smoke_bin = tmp.join("gba_smoke.wmov");
    let smoke_rt = tmp.join("gba_smoke_rt.wmov.jsonl");
    let imp = convert_movie(MovieAction::Import, &smoke_movie, &smoke_bin).unwrap();
    assert_eq!(imp.system, "gba");
    assert_eq!(imp.total_frames, 120);
    convert_movie(MovieAction::Export, &smoke_bin, &smoke_rt).unwrap();
    let mov_rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![gba_path.display().to_string()],
            movie: Some(smoke_bin),
            frames: Some(24),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(mov_rep.frames_executed, 24);

    // 6. ARM7TDMI canonical JSONL trace dump & oracle trace comparison.
    let tr_a = execute_run(
        &RunArgs {
            system: Some(String::from("gba")),
            media: vec![gba_path.display().to_string()],
            frames: Some(1),
            dump_trace: Some(trace_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let tr_b = execute_run(
        &RunArgs {
            system: Some(String::from("gba")),
            media: vec![gba_path.display().to_string()],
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
    assert!(text_a.contains("\"pc\":\"0x08000000\""));
    assert!(text_a.contains("\"r0\":\"0x"));
    let parsed_a = parse_trace_text(&text_a).unwrap();
    let parsed_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let tr_cmp = compare_traces(&parsed_a, &parsed_b, &TraceCompareConfig::default());
    assert!(tr_cmp.passed, "{}", tr_cmp.summary);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gba_e2e_cheats_gameshark_ar_and_raw() {
    let tmp = temp_test_dir("cheats");
    let rom_path = tmp.join("cheat.gba");
    fs::write(&rom_path, build_gba_bench_smoke_rom()).unwrap();

    let cheat_file = tmp.join("gba_cheats.txt");
    fs::write(
        &cheat_file,
        "# GBA GameShark / Action Replay v1/v3 multi-line cheats\n\
         22000300 1337C0DE\n\
         13000100 0000BEEF\n\
         02000304 0000005A\n\
         \n\
         # 0x4 slide: 2 halfwords at 0x02000400 (+2 step, 0x0010, +5)\n\
         42000400 00000010\n\
         00020002 00000005\n\
         \n\
         # 0x8 conditional match + D0 terminator\n\
         82000304 0000005A\n\
         02000304 00000077\n\
         D0000000 00000000\n\
         \n\
         # Raw 32-bit EWRAM freeze\n\
         02000310:32:DEADBEEF\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Gba, Some(rom_path));
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    let cheats = parse_cheat_specs(
        SystemId::Gba,
        &[
            format!("@{}", cheat_file.display()),
            String::from("02000314:8:99"),
        ],
    )
    .unwrap();
    assert_eq!(cheats.table().entries().len(), 8);

    run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("gba")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let gba = m.as_any().downcast_ref::<GbaMachine>().unwrap();
    assert_eq!(read_ewram_u32(gba, 0x0200_0300), 0x1337_C0DE);
    assert_eq!(read_iwram_u32(gba, 0x0300_0100) & 0xFFFF, 0xBEEF);
    assert_eq!(read_ewram_u32(gba, 0x0200_0304) & 0xFF, 0x77);
    assert_eq!(read_ewram_u32(gba, 0x0200_0400) & 0xFFFF, 0x0010);
    assert_eq!((read_ewram_u32(gba, 0x0200_0400) >> 16) & 0xFFFF, 0x0015);
    assert_eq!(read_ewram_u32(gba, 0x0200_0310), 0xDEAD_BEEF);
    assert_eq!(read_ewram_u32(gba, 0x0200_0314) & 0xFF, 0x99);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gba_e2e_byo_firmware_and_invalid_size_rejection() {
    let tmp = temp_test_dir("byo-fw");
    let rom_path = tmp.join("smoke.gba");
    fs::write(&rom_path, build_gba_bench_smoke_rom()).unwrap();

    let bios_path = tmp.join("gba_bios.bin");
    fs::write(&bios_path, vec![0u8; GBA_BIOS_BYTES]).unwrap();

    let factory = DefaultMachineFactory;

    // 1. Default clean-room HLE BIOS boots without any firmware file.
    let hle_cfg = MachineLaunchConfig::new(SystemId::Gba, Some(rom_path.clone()));
    let mut m_hle = factory.create(&hle_cfg).unwrap();
    mount_launch_assets(&mut *m_hle, &hle_cfg).unwrap();
    let gba_hle = m_hle.as_any().downcast_ref::<GbaMachine>().unwrap();
    assert!(gba_hle.bus().byo_bios.is_none());

    // 2. Mounting local BYO 16 KiB `gba-bios` overrides HLE cleanly.
    let mut byo_cfg = MachineLaunchConfig::new(SystemId::Gba, Some(rom_path.clone()));
    byo_cfg.bios_slots = vec![(String::from("gba-bios"), bios_path)];
    let mut m_byo = factory.create(&byo_cfg).unwrap();
    mount_launch_assets(&mut *m_byo, &byo_cfg).unwrap();
    let gba_byo = m_byo.as_any().downcast_ref::<GbaMachine>().unwrap();
    assert!(gba_byo.bus().byo_bios.is_some());

    // 3. Invalid BIOS size rejected cleanly.
    let bad_bios = tmp.join("bad_bios.bin");
    fs::write(&bad_bios, vec![0u8; 256]).unwrap();
    let mut bad_cfg = MachineLaunchConfig::new(SystemId::Gba, Some(rom_path));
    bad_cfg.bios_slots = vec![(String::from("gba-bios"), bad_bios)];
    let mut m_bad = factory.create(&bad_cfg).unwrap();
    assert!(mount_launch_assets(&mut *m_bad, &bad_cfg).is_err());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gba_e2e_bench_synthetic_and_explicit_rom() {
    let tmp = temp_test_dir("bench");
    let rom_path = tmp.join("bench_rom.gba");
    let json_synth = tmp.join("bench_synth.json");
    let json_rom = tmp.join("bench_rom.json");
    fs::write(&rom_path, build_gba_bench_smoke_rom()).unwrap();

    let factory = DefaultMachineFactory;

    // 1. Synthetic GBA smoke fallback (`wasmulator bench --system gba` with no `--media`).
    let synth = execute_bench(
        &BenchArgs {
            system: Some(String::from("gba")),
            frames: 60,
            warmup: 5,
            json_out: Some(json_synth.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(synth.system, "gba");
    assert_eq!(synth.media, "gba-synthetic-smoke.gba");
    assert_eq!(synth.frames, 60);
    assert!(synth.fps > 0.0);
    assert!(synth.realtime_multiplier > 0.0);
    assert_ne!(synth.final_frame_hash, "0000000000000000");

    #[cfg(not(debug_assertions))]
    {
        assert!(
            synth.fps >= 900.0 && synth.realtime_multiplier >= 15.0,
            "release GBA bench {:.1} FPS ({:.2}x) fell below >= 15x / >= 900 FPS target",
            synth.fps,
            synth.realtime_multiplier
        );
    }

    let parsed: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_synth).unwrap()).unwrap();
    assert_eq!(parsed.get("system").and_then(|v| v.as_str()), Some("gba"));
    assert!(parsed
        .get("p95_frame_ms")
        .and_then(|v| v.as_f64())
        .is_some());

    // 2. Explicit `.gba` ROM bench with `--system` OMITTED (auto-detected).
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
    assert_eq!(explicit.system, "gba");
    assert_eq!(explicit.final_frame_hash, synth.final_frame_hash);
    assert!(json_rom.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gba_e2e_test_suite_manifest_and_determinism() {
    // 1. Parse real repository `tests/suites/gba.toml`.
    let real_manifest_path = repo_root().join("tests/suites/gba.toml");
    let parsed_real = parse_suite_manifest(&real_manifest_path).unwrap();
    assert_eq!(parsed_real.system, "gba");
    assert_eq!(parsed_real.cases.len(), 2);
    let det = parsed_real.determinism.as_ref().unwrap();
    assert_eq!(det.total_frames, 120);
    assert_eq!(det.save_state_split_frame, 60);
    assert_eq!(det.rewind_frames, 30);

    // 2. Execute self-contained GBA manifest verifying SaveState split-run + stride-1 Rewind
    //    determinism with `tests/movies/gba-smoke.wmov.jsonl`.
    let tmp = temp_test_dir("suite-det");
    let rom_path = tmp.join("smoke.gba");
    fs::write(&rom_path, build_av_sram_rom()).unwrap();
    let smoke_movie = repo_root().join("tests/movies/gba-smoke.wmov.jsonl");
    let manifest_path = tmp.join("gba-mini.toml");
    let report_path = tmp.join("gba-report.json");
    fs::write(
        &manifest_path,
        format!(
            "schema_version = 1\n\
             system = \"gba\"\n\
             asset_root = \"{}\"\n\n\
             [determinism]\n\
             smoke_rom = \"smoke.gba\"\n\
             smoke_movie = \"{}\"\n\
             total_frames = 30\n\
             save_state_split_frame = 15\n\
             rewind_frames = 10\n\n\
             [[cases]]\n\
             name = \"gba-smoke-10f\"\n\
             suite = \"synthetic\"\n\
             category = \"smoke\"\n\
             rom = \"smoke.gba\"\n\
             frames = 10\n\
             required = true\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n\
             expected_hash = \"\"\n",
            tmp.display(),
            smoke_movie.display(),
        ),
    )
    .unwrap();

    let factory = DefaultMachineFactory;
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
        "GBA test-suite determinism failed: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 3);
    assert!(report_path.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gba_e2e_gdb_arm32_rsp_and_interactive_repl() {
    let tmp = temp_test_dir("gdb");
    let rom_path = tmp.join("gdb.gba");
    fs::write(&rom_path, build_gba_bench_smoke_rom()).unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Gba, Some(rom_path));
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();

    // Build wire GDB RSP packet sequence:
    // `?`, `qSupported`, `qXfer:features:read:target.xml:0,1000`, `qC`, `qfThreadInfo`,
    // `g`, `P0=78563412`, `p0`, `M02000040,4:efbeadde`, `m02000040,4`,
    // `Z0,080000c0,4`, `c`, `p f`, `z0,080000c0,4`, `s`, `D`.
    let cmds = [
        "?",
        "qSupported",
        "qXfer:features:read:target.xml:0,1000",
        "qC",
        "qfThreadInfo",
        "g",
        "P0=78563412",
        "p0",
        "M02000040,4:efbeadde",
        "m02000040,4",
        "Z0,080000c0,4",
        "c",
        "pf",
        "z0,080000c0,4",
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

    // Decode all framed reply packets.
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
    assert!(replies[2].contains("<architecture>arm</architecture>"));
    assert!(replies[2].contains("org.gnu.gdb.arm.core"));
    assert_eq!(replies[3], "QC1");
    assert_eq!(replies[4], "m1");
    assert_eq!(replies[5].len(), 17 * 8, "ARM32 g packet = 17x32-bit regs");
    assert_eq!(replies[6], "OK");
    assert_eq!(replies[7], "78563412");
    assert_eq!(replies[8], "OK");
    assert_eq!(replies[9], "efbeadde");
    assert_eq!(replies[10], "OK");
    assert_eq!(replies[11], "S05");
    assert_eq!(replies[12], "c0000008"); // PC == 0x0800_00C0 (LE)
    assert_eq!(replies[13], "OK");
    assert_eq!(replies[14], "S05");
    assert_eq!(replies[15], "OK");

    // Interactive REPL smoke check
    let repl_in = Cursor::new(
        b"regs\ndisasm 080000c0 4\nmem 02000040 16\nbreak 080000c4\nbp\nstep 1\nvideo\nquit\n"
            .to_vec(),
    );
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *machine, repl_in, &mut repl_out).unwrap();
    let repl_text = String::from_utf8(repl_out).unwrap();
    assert!(repl_text.contains("wasmulator interactive debugger (GBA)"));
    assert!(repl_text.contains("CPSR="));
    assert!(repl_text.contains("$080000C0"));
    assert!(repl_text.contains("EF BE AD DE"));
    assert!(repl_text.contains("Video frame="));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gba_e2e_tui_240x160_arm7tdmi_layers_lcd_cc_and_10btn_pad() {
    let mut gba = GbaMachine::new();
    gba.load_rom_bytes(build_av_sram_rom()).unwrap();

    let mut app = TuiApp::new(
        Box::new(gba),
        String::from("demo.gba"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    app.step_frame().unwrap();

    // Verify 240×160 RGBA viewport & Kitty/Sixel protocol encoders.
    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((img.width, img.height), (240, 160));
    let kitty = encode_kitty_rgba(&img.pixels, img.width, img.height, 60, 20, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&img.pixels, img.width, img.height);
    assert!(sixel.starts_with("\x1bP0;1;0q\"1;1;240;160"));
    assert!(sixel.ends_with("\x1b\\"));

    // Render all 4 panels into TestBackend and verify ARM7TDMI, 240x160, VRAM/PAL/OAM content.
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
    assert!(screen.contains("wasmulator [GBA]"));
    assert!(screen.contains("240x160"));
    assert!(screen.contains("CPU: ARM7TDMI"));
    assert!(screen.contains("GBA PPU / VRAM / PAL / OAM"));
    assert!(screen.contains("OBJ#000"));
    assert!(screen.contains("Mask: 5:BG0[ON]"));
    assert!(screen.contains("[z/x/w/e]GBA-Pad"));

    // Test BG2 (key `7`) & OBJ (key `9`) layer toggles + `F6` LCD color correction toggle.
    app.handle_key(KeyEvent::new(KeyCode::Char('7'), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.gba_layer_mask & layer_mask::BG2, 0);
    app.handle_key(KeyEvent::new(KeyCode::Char('9'), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.gba_layer_mask & layer_mask::OBJ, 0);
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert!(app.gba_lcd_color_correction);

    // Test all 10 GBA buttons: D-Pad + A(`z`) + B(`x`) + L(`w`) + R(`e`) + Select(`s`) + Start(`Enter`).
    for code in [
        KeyCode::Up,
        KeyCode::Down,
        KeyCode::Left,
        KeyCode::Right,
        KeyCode::Char('z'),
        KeyCode::Char('x'),
        KeyCode::Char('w'),
        KeyCode::Char('e'),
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
        | button_bits::L
        | button_bits::R
        | button_bits::SELECT
        | button_bits::START;
    assert_eq!(
        app.current_input.pad_buttons[0] & expected_mask,
        expected_mask
    );
}
