// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-snes` core:
//! - Headless `run` (`.sfc`/`.smc`/`.fig`/`.swc` auto-detection, NTSC/PAL, Pseudo-HiRes, Bob/Weave, Mouse port,
//!   PNG/WAV/65C816 trace dumps, SaveState WMLT split-run, writable Battery SRAM `.srm` persistence)
//! - BYO uPD77C25 DSP firmware flags (`snes-dsp1`, `snes-dsp1b`, `snes-dsp2`, `snes-dsp3`,
//!   `snes-dsp4`, `snes-dsp-lle`)
//! - `compare` (`frame`, `audio`, `trace`), `movie` (`tests/movies/snes-smoke.wmov.jsonl`)
//! - Cheats (Raw RAM freeze, Pro Action Replay `AAAAVV`/`7Exxxx:vv`/`AAAAAAVV`, SNES Game Genie)
//! - `bench` (synthetic smoke ROM fallback & explicit ROM), `test-suite` (`tests/suites/snes.toml`)
//! - `gdb` 65C816 RSP wire session & REPL, and Full Terminal `tui` (dynamic 256x224 / 256x239 /
//!   512x224 / 512x448 across Kitty/Sixel/HalfBlock, 65816+SPC700+SA-1 panels, BG/OBJ layer toggles,
//!   12-button SNES pad, and SNES Mouse mode).

#![cfg(feature = "sys-snes")]

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_cli::bench::execute_bench;
use wasmulator_cli::cli::{BenchArgs, MovieAction, RunArgs, TestSuiteArgs};
use wasmulator_cli::compare::{
    compare_audio, compare_frames, compare_traces, parse_trace_text, AudioCompareConfig,
    FrameCompareConfig, TraceCompareConfig,
};
use wasmulator_cli::factory::{
    build_snes_bench_smoke_rom, mount_launch_assets, parse_cheat_specs, DefaultMachineFactory,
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
use wasmulator_core_api::{button_bits, pointer_flags, SystemId};
use wasmulator_runtime_common::CheatEngine;
use wasmulator_snes::{compute_snes_checksum, layer_mask, MappingMode, SnesMachine};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("wasmulator-snes-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Clean-room synthetic SNES LoROM/HiROM builder for CLI E2E tests.
struct SnesRomBuilder {
    rom: Vec<u8>,
    mapping: MappingMode,
}

impl SnesRomBuilder {
    fn new_lorom(size: usize, title: &str, map_mode: u8, chipset: u8, sram_size_byte: u8) -> Self {
        Self::new_with(
            size,
            MappingMode::LoRom,
            title,
            map_mode,
            chipset,
            sram_size_byte,
            0x01,
            0x00,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with(
        size: usize,
        mapping: MappingMode,
        title: &str,
        map_mode: u8,
        chipset: u8,
        sram_size_byte: u8,
        country: u8,
        dev_id: u8,
    ) -> Self {
        let mut rom = vec![0xEAu8; size];
        let base = mapping.header_offset();
        let mut title_buf = [b' '; 21];
        let tb = title.as_bytes();
        let copy_len = tb.len().min(21);
        title_buf[..copy_len].copy_from_slice(&tb[..copy_len]);
        rom[base..base + 21].copy_from_slice(&title_buf);

        rom[base + 0x15] = map_mode;
        rom[base + 0x16] = chipset;
        rom[base + 0x17] = ((size / 1024).trailing_zeros() as u8).max(5);
        rom[base + 0x18] = sram_size_byte;
        rom[base + 0x19] = country;
        rom[base + 0x1A] = dev_id;
        rom[base + 0x1B] = 0x00;

        // Reset -> $8000, NMI -> $8100, IRQ -> $8140
        rom[base + 0x3C..base + 0x3E].copy_from_slice(&0x8000u16.to_le_bytes());
        for off in [0x2A, 0x3A] {
            rom[base + off..base + off + 2].copy_from_slice(&0x8100u16.to_le_bytes());
        }
        for off in [0x2E, 0x3E] {
            rom[base + off..base + off + 2].copy_from_slice(&0x8140u16.to_le_bytes());
        }

        let mut b = Self { rom, mapping };
        b.write_at(0x00_8100, &[0x40]); // RTI
        b.write_at(0x00_8140, &[0x40]); // RTI
        b
    }

    fn write_at(&mut self, snes_addr: u32, data: &[u8]) {
        let bank = ((snes_addr >> 16) & 0xFF) as usize;
        let off = (snes_addr & 0xFFFF) as usize;
        let flat = match self.mapping {
            MappingMode::LoRom => ((bank & 0x7F) << 15) | (off & 0x7FFF),
            MappingMode::HiRom => ((bank & 0x3F) << 16) | off,
            MappingMode::ExHiRom => {
                (usize::from((bank & 0x80) == 0) << 22) | ((bank & 0x3F) << 16) | off
            }
        };
        self.rom[flat..flat + data.len()].copy_from_slice(data);
    }

    fn finish(mut self) -> Vec<u8> {
        let base = self.mapping.header_offset();
        self.rom[base + 0x1C] = 0xFF;
        self.rom[base + 0x1D] = 0xFF;
        self.rom[base + 0x1E] = 0x00;
        self.rom[base + 0x1F] = 0x00;
        let sum = compute_snes_checksum(&self.rom);
        let comp = !sum;
        self.rom[base + 0x1C..base + 0x1E].copy_from_slice(&comp.to_le_bytes());
        self.rom[base + 0x1E..base + 0x20].copy_from_slice(&sum.to_le_bytes());
        self.rom
    }
}

/// Builds a synthetic LoROM SNES cartridge with 8 KiB Battery SRAM, PPU Mode 0 BG1 rendering,
/// audible SPC700/S-DSP BRR stereo tone upload via IPL, and SRAM read/write persistence hooks.
fn build_av_sram_test_rom() -> Vec<u8> {
    let mut rb = SnesRomBuilder::new_lorom(0x10000, "CLI AV SRAM TEST", 0x30, 0x02, 0x03);

    // SPC700 sound program uploaded to ARAM $0200 (plays stereo BRR square wave via Voice 0)
    #[rustfmt::skip]
    let spc_prog: &[u8] = &[
        0x8F, 0x6C, 0xF2, 0x8F, 0x00, 0xF3, // FLG = unmute
        0x8F, 0x0C, 0xF2, 0x8F, 0x7F, 0xF3, // MVOLL = +127
        0x8F, 0x1C, 0xF2, 0x8F, 0x7F, 0xF3, // MVOLR = +127
        0x8F, 0x5D, 0xF2, 0x8F, 0x03, 0xF3, // DIR = $0300
        0x8F, 0x00, 0xF2, 0x8F, 0x7F, 0xF3, // V0 VOLL = +127
        0x8F, 0x01, 0xF2, 0x8F, 0x50, 0xF3, // V0 VOLR = +80
        0x8F, 0x02, 0xF2, 0x8F, 0x00, 0xF3, // V0 PITCHL = 0
        0x8F, 0x03, 0xF2, 0x8F, 0x10, 0xF3, // V0 PITCHH = $10
        0x8F, 0x04, 0xF2, 0x8F, 0x00, 0xF3, // V0 SRCN = 0
        0x8F, 0x05, 0xF2, 0x8F, 0x00, 0xF3, // V0 ADSR1 = 0 (GAIN)
        0x8F, 0x07, 0xF2, 0x8F, 0x7F, 0xF3, // V0 GAIN = 127
        // Sample dir at $0300 -> $0400
        0xE8, 0x00, 0xC5, 0x00, 0x03, 0xC5, 0x02, 0x03,
        0xE8, 0x04, 0xC5, 0x01, 0x03, 0xC5, 0x03, 0x03,
        // 9-byte looping BRR block at $0400
        0xE8, 0xC3, 0xC5, 0x00, 0x04,
        0xE8, 0x77, 0xC5, 0x01, 0x04, 0xC5, 0x02, 0x04, 0xC5, 0x03, 0x04, 0xC5, 0x04, 0x04,
        0xE8, 0x88, 0xC5, 0x05, 0x04, 0xC5, 0x06, 0x04, 0xC5, 0x07, 0x04, 0xC5, 0x08, 0x04,
        // Trigger Voice 0 KON & signal $55 on port 0
        0x8F, 0x4C, 0xF2, 0x8F, 0x01, 0xF3,
        0x8F, 0x55, 0xF4,
        0x2F, 0xFE,
    ];
    rb.write_at(0x00_9000, spc_prog);
    let spc_len = spc_prog.len() as u8;

    // 2bpp tile at $00:9100 & palette at $00:9120
    rb.write_at(
        0x00_9100,
        &[
            0xF0, 0x0F, 0xF0, 0x0F, 0xF0, 0x0F, 0xF0, 0x0F, 0x0F, 0xF0, 0x0F, 0xF0, 0x0F, 0xF0,
            0x0F, 0xF0,
        ],
    );
    rb.write_at(0x00_9120, &[0x00, 0x04, 0x1F, 0x00, 0xE0, 0x03, 0xFF, 0x7F]);

    let mut code = Vec::new();
    // SEI; CLC; XCE; SEP #$30
    code.extend_from_slice(&[0x78, 0x18, 0xFB, 0xE2, 0x30]);
    // Copy pre-existing SRAM[4] ($70:0004) -> WRAM $40, then write persistence markers to SRAM[0..2]
    code.extend_from_slice(&[
        0xAF, 0x04, 0x00, 0x70, 0x85, 0x40, // LDA $700004; STA $40
        0xA9, 0x5C, 0x8F, 0x00, 0x00, 0x70, // SRAM[0] = 0x5C
        0xA9, 0xA3, 0x8F, 0x01, 0x00, 0x70, // SRAM[1] = 0xA3
    ]);
    // PPU Mode 0 BG1 setup + GDMA tile & palette upload
    code.extend_from_slice(&[
        0xA9, 0x80, 0x8D, 0x00, 0x21, // INIDISP = forced blank
        0x9C, 0x05, 0x21, // BGMODE = 0
        0xA9, 0x04, 0x8D, 0x07, 0x21, // BG1SC = $04
        0x9C, 0x0B, 0x21, // BG12NBA = 0
        0xA9, 0x01, 0x8D, 0x2C, 0x21, // TM = BG1
        0xA9, 0x80, 0x8D, 0x15, 0x21, // VMAIN = $80
        0x9C, 0x16, 0x21, 0x9C, 0x17, 0x21, 0xA9, 0x01, 0x8D, 0x00, 0x43, 0xA9, 0x18, 0x8D, 0x01,
        0x43, 0x9C, 0x02, 0x43, 0xA9, 0x91, 0x8D, 0x03, 0x43, 0x9C, 0x04, 0x43, 0xA9, 0x10, 0x8D,
        0x05, 0x43, 0x9C, 0x06, 0x43, 0xA9, 0x01, 0x8D, 0x0B, 0x42, 0x9C, 0x21, 0x21, 0x9C, 0x00,
        0x43, 0xA9, 0x22, 0x8D, 0x01, 0x43, 0xA9, 0x20, 0x8D, 0x02, 0x43, 0xA9, 0x91, 0x8D, 0x03,
        0x43, 0x9C, 0x04, 0x43, 0xA9, 0x08, 0x8D, 0x05, 0x43, 0x9C, 0x06, 0x43, 0xA9, 0x01, 0x8D,
        0x0B, 0x42, 0xA9, 0x0F, 0x8D, 0x00, 0x21, // INIDISP = full brightness
    ]);
    // SPC700 IPL upload handshake
    let term_kick = spc_len.wrapping_add(2);
    code.extend_from_slice(&[
        0xAD, 0x40, 0x21, 0xC9, 0xAA, 0xD0, 0xF9, 0xAD, 0x41, 0x21, 0xC9, 0xBB, 0xD0, 0xF9, 0x9C,
        0x42, 0x21, 0xA9, 0x02, 0x8D, 0x43, 0x21, 0xA9, 0x01, 0x8D, 0x41, 0x21, 0xA9, 0xCC, 0x8D,
        0x40, 0x21, 0xAD, 0x40, 0x21, 0xC9, 0xCC, 0xD0, 0xF9, 0xA2, 0x00, 0xBD, 0x00, 0x90, 0x8D,
        0x41, 0x21, 0x8E, 0x40, 0x21, 0xEC, 0x40, 0x21, 0xD0, 0xFB, 0xE8, 0xE0, spc_len, 0xD0,
        0xED, 0x9C, 0x42, 0x21, 0xA9, 0x02, 0x8D, 0x43, 0x21, 0x9C, 0x41, 0x21, 0xA9, term_kick,
        0x8D, 0x40, 0x21, 0xAD, 0x40, 0x21, 0xC9, 0x55, 0xD0, 0xF9, 0xA9, 0x81, 0x8D, 0x00,
        0x42, // NMITIMEN = NMI + Auto-Joypad
        0xCB, // WAI
        0x80, 0xFD,
    ]);
    rb.write_at(0x00_8000, &code);

    // NMI: ack RDNMI, increment WRAM $00, scroll BG1HOFS, mirror frame counter to SRAM[2]
    #[rustfmt::skip]
    let nmi: &[u8] = &[
        0xAD, 0x10, 0x42, // RDNMI
        0xE6, 0x00,       // INC $00
        0xA5, 0x00,
        0x8F, 0x02, 0x00, 0x70, // SRAM[2] = counter
        0x8D, 0x0D, 0x21, 0x9C, 0x0D, 0x21,
        0x40,
    ];
    rb.write_at(0x00_8100, nmi);
    rb.finish()
}

/// Builds a synthetic SNES ROM rendering a specific PPU resolution (`BGMODE` + `SETINI`).
fn build_display_mode_rom(bgmode: u8, setini: u8, chipset: u8, map_mode: u8) -> Vec<u8> {
    let mut rb = SnesRomBuilder::new_lorom(0x10000, "SNES DISPLAY MODE", map_mode, chipset, 0x03);
    rb.write_at(0x00_9000, &[0xFF; 32]); // 4bpp tile 0 solid
    rb.write_at(0x00_9020, &[0x00, 0x04, 0x1F, 0x00, 0xE0, 0x03, 0xFF, 0x7F]);
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x78, 0x18, 0xFB, 0xE2, 0x30,
        0xA9, 0x80, 0x8D, 0x00, 0x21, // forced blank
        0xA9, bgmode, 0x8D, 0x05, 0x21, // BGMODE
        0xA9, setini, 0x8D, 0x33, 0x21, // SETINI (interlace / overscan / pseudo-hires)
        0xA9, 0x04, 0x8D, 0x07, 0x21, // BG1SC
        0x9C, 0x0B, 0x21,             // BG12NBA
        0xA9, 0x01, 0x8D, 0x2C, 0x21, // TM = BG1
        0xA9, 0x01, 0x8D, 0x2D, 0x21, // TS = BG1
        // GDMA 32B tile -> VRAM $0000
        0xA9, 0x80, 0x8D, 0x15, 0x21,
        0x9C, 0x16, 0x21, 0x9C, 0x17, 0x21,
        0xA9, 0x01, 0x8D, 0x00, 0x43, 0xA9, 0x18, 0x8D, 0x01, 0x43,
        0x9C, 0x02, 0x43, 0xA9, 0x90, 0x8D, 0x03, 0x43, 0x9C, 0x04, 0x43,
        0xA9, 0x20, 0x8D, 0x05, 0x43, 0x9C, 0x06, 0x43, 0xA9, 0x01, 0x8D, 0x0B, 0x42,
        // GDMA 8B palette -> CGRAM $00
        0x9C, 0x21, 0x21, 0x9C, 0x00, 0x43, 0xA9, 0x22, 0x8D, 0x01, 0x43,
        0xA9, 0x20, 0x8D, 0x02, 0x43, 0xA9, 0x90, 0x8D, 0x03, 0x43, 0x9C, 0x04, 0x43,
        0xA9, 0x08, 0x8D, 0x05, 0x43, 0x9C, 0x06, 0x43, 0xA9, 0x01, 0x8D, 0x0B, 0x42,
        0xA9, 0x0F, 0x8D, 0x00, 0x21, // INIDISP = full brightness
        0xA9, 0x81, 0x8D, 0x00, 0x42, // NMITIMEN = NMI + Auto-Joypad
        0xCB,
        0x80, 0xFD,
    ];
    rb.write_at(0x00_8000, code);
    rb.finish()
}

#[test]
fn snes_e2e_run_compare_movie_savestate_and_sram_persistence() {
    let tmp = temp_test_dir("run-cmp-sram");
    let rom_bytes = build_av_sram_test_rom();
    let sfc_path = tmp.join("demo.sfc");
    fs::write(&sfc_path, &rom_bytes).unwrap();

    // Also build a 512-byte copier-headered `.smc` variant to test `.smc` auto-detection!
    let mut smc_bytes = vec![0u8; 512];
    smc_bytes.extend_from_slice(&rom_bytes);
    let smc_path = tmp.join("demo_copier.smc");
    fs::write(&smc_path, &smc_bytes).unwrap();

    let factory = DefaultMachineFactory;
    let png_a = tmp.join("frame_a.png");
    let png_b = tmp.join("frame_b.png");
    let wav_a = tmp.join("audio_a.wav");
    let wav_b = tmp.join("audio_b.wav");
    let trace_a = tmp.join("trace_a.jsonl");
    let trace_b = tmp.join("trace_b.jsonl");
    let wmov_path = tmp.join("snes_rec.wmov");
    let jsonl_path = tmp.join("snes_rec.wmov.jsonl");
    let wmov_rt = tmp.join("snes_rt.wmov");
    let save_path = tmp.join("battery.srm");

    // 1. Run with `--system` OMITTED (auto-detected from `.sfc`) + `--save` (brand-new file)
    let rep_a = execute_run(
        &RunArgs {
            system: None,
            media: vec![sfc_path.display().to_string()],
            save: Some(save_path.clone()),
            snes_pseudo_hires: true,
            snes_deinterlace: Some(String::from("bob")),
            snes_mouse_port: Some(-1),
            frames: Some(8),
            record_movie: Some(wmov_path.clone()),
            dump_frame: Some(png_a.clone()),
            dump_audio: Some(wav_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a.system, SystemId::Snes);
    assert_eq!(rep_a.frames_executed, 8);
    assert!(rep_a.final_frame_hash.is_some());
    assert!(rep_a.audio_frames_captured >= 8 * 780);

    // Battery SRAM was created and auto-flushed on exit!
    let mut sram_disk = fs::read(&save_path).unwrap();
    assert_eq!(sram_disk.len(), 8192);
    assert_eq!(sram_disk[0], 0x5C);
    assert_eq!(sram_disk[1], 0xA3);
    assert!(sram_disk[2] > 0, "NMI frame counter should persist in SRAM");

    // 2. Run `.smc` copier-headered ROM with `--system` OMITTED -> identical framebuffer & audio!
    let rep_b = execute_run(
        &RunArgs {
            system: None,
            media: vec![smc_path.display().to_string()],
            snes_pseudo_hires: true,
            snes_deinterlace: Some(String::from("bob")),
            frames: Some(8),
            dump_frame: Some(png_b.clone()),
            dump_audio: Some(wav_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_b.system, SystemId::Snes);
    assert_eq!(rep_a.final_frame_hash, rep_b.final_frame_hash);

    // Verify 256x224 PNG & exact frame comparison
    let img_a = read_rgba_png(&png_a).unwrap();
    let img_b = read_rgba_png(&png_b).unwrap();
    assert_eq!((img_a.width, img_a.height), (256, 224));
    let frame_cmp = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(frame_cmp.passed, "{}", frame_cmp.summary);
    assert!(frame_cmp.exact_match);

    // Verify audible 48 kHz stereo S-DSP WAV & audio comparison
    let aud_a = read_wav(&wav_a).unwrap();
    let aud_b = read_wav(&wav_b).unwrap();
    assert_eq!(aud_a.sample_rate_hz, 48_000);
    assert_eq!(aud_a.channels, 2);
    let peak = aud_a
        .samples
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(peak > 0.05, "SNES S-DSP BRR WAV dump must be audible");
    let aud_cmp = compare_audio(&aud_a, &aud_b, &AudioCompareConfig::default()).unwrap();
    assert!(aud_cmp.passed, "{}", aud_cmp.summary);

    // 3. Reload persisted Battery SRAM via `--media 1=...` and verify 65C816 reads it into WRAM $40
    sram_disk[4] = 0x77;
    fs::write(&save_path, &sram_disk).unwrap();
    {
        let mut launch = MachineLaunchConfig::new(SystemId::Snes, Some(sfc_path.clone()));
        launch.extra_media_slots = vec![(1, save_path.clone())];
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        let args = RunArgs {
            system: Some(String::from("snes")),
            frames: Some(3),
            ..Default::default()
        };
        run_machine(&mut *m, &args, &CheatEngine::new()).unwrap();
        let mut wram_byte = [0u8; 1];
        m.inspector()
            .unwrap()
            .read_memory(0, 0x0040, &mut wram_byte);
        assert_eq!(
            wram_byte[0], 0x77,
            "persisted Battery SRAM loaded via slot 1 must be readable by 65C816"
        );
    }

    // Also test `--media game.sfc --media 1=battery.srm` directly via `execute_run`
    let rep_slot1 = execute_run(
        &RunArgs {
            system: None,
            media: vec![
                sfc_path.display().to_string(),
                format!("1={}", save_path.display()),
            ],
            region: Some(String::from("pal")),
            frames: Some(3),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_slot1.frames_executed, 3);

    // 4. Movie bidirectional `.wmov` <-> `.wmov.jsonl` round-trip & repo smoke movie replay
    convert_movie(MovieAction::Export, &wmov_path, &jsonl_path).unwrap();
    convert_movie(MovieAction::Import, &jsonl_path, &wmov_rt).unwrap();
    assert_eq!(fs::read(&wmov_path).unwrap(), fs::read(&wmov_rt).unwrap());

    let smoke_movie = repo_root().join("tests/movies/snes-smoke.wmov.jsonl");
    assert!(smoke_movie.is_file());
    let smoke_bin = tmp.join("snes_smoke_imported.wmov");
    let smoke_rt_jsonl = tmp.join("snes_smoke_exported.wmov.jsonl");
    convert_movie(MovieAction::Import, &smoke_movie, &smoke_bin).unwrap();
    convert_movie(MovieAction::Export, &smoke_bin, &smoke_rt_jsonl).unwrap();
    let movie_rep = execute_run(
        &RunArgs {
            system: Some(String::from("snes")),
            media: vec![sfc_path.display().to_string()],
            movie: Some(smoke_bin),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(movie_rep.frames_executed, 30);

    // 5. 65C816 canonical JSONL trace dump & oracle trace comparison
    let tr_a = execute_run(
        &RunArgs {
            system: Some(String::from("snes")),
            media: vec![sfc_path.display().to_string()],
            frames: Some(1),
            dump_trace: Some(trace_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let tr_b = execute_run(
        &RunArgs {
            system: Some(String::from("snes")),
            media: vec![sfc_path.display().to_string()],
            frames: Some(1),
            dump_trace: Some(trace_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert!(tr_a.trace_records_written > 100);
    assert_eq!(tr_a.trace_records_written, tr_b.trace_records_written);
    let trace_text_a = fs::read_to_string(&trace_a).unwrap();
    assert!(trace_text_a.contains("\"pc\":\"0x008000\""));
    assert!(trace_text_a.contains("\"pbr\":\"0x"));
    assert!(trace_text_a.contains("\"dbr\":\"0x"));
    let parsed_a = parse_trace_text(&trace_text_a).unwrap();
    let parsed_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let trace_cmp = compare_traces(&parsed_a, &parsed_b, &TraceCompareConfig::default());
    assert!(trace_cmp.passed, "{}", trace_cmp.summary);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn snes_e2e_cheats_raw_par_and_game_genie() {
    let tmp = temp_test_dir("cheats");
    let mut rb = SnesRomBuilder::new_lorom(0x10000, "SNES CHEAT TEST", 0x20, 0x00, 0x00);
    // Byte at $80:8000 is 0x78 (SEI); SNES Game Genie `3C6D-4DDD` patches $80:8000 -> 0xEA (NOP).
    // The ROM reads $80:8000 into WRAM $20 and spins.
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x78, // $80:8000
        0x18, 0xFB, 0xE2, 0x30,
        0xAF, 0x00, 0x80, 0x80, 0x85, 0x20, // LDA $808000; STA $20
        0x80, 0xFE,
    ];
    rb.write_at(0x00_8000, code);
    let rom_path = tmp.join("cheat.sfc");
    fs::write(&rom_path, rb.finish()).unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Snes, Some(rom_path.clone()));
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    // Raw RAM freeze + 6-hex PAR (`AAAAVV`) + `7Exxxx:vv` + 8-hex PAR (`AAAAAAVV`) + SNES Game Genie (`XXXX-XXXX`)
    let cheats = parse_cheat_specs(
        SystemId::Snes,
        &[String::from(
            "0010:8:77,001166,7E0012:55,7E001344,3C6D-4DDD",
        )],
    )
    .unwrap();
    let args = RunArgs {
        system: Some(String::from("snes")),
        frames: Some(3),
        ..Default::default()
    };
    run_machine(&mut *m, &args, &cheats).unwrap();

    let mut wram = [0u8; 0x30];
    m.inspector().unwrap().read_memory(0, 0x0000, &mut wram);
    assert_eq!(wram[0x10], 0x77, "Raw WRAM freeze failed");
    assert_eq!(wram[0x11], 0x66, "PAR AAAAVV shorthand failed");
    assert_eq!(wram[0x12], 0x55, "PAR 7Exxxx:vv failed");
    assert_eq!(wram[0x13], 0x44, "PAR AAAAAAVV failed");
    assert_eq!(wram[0x20], 0xEA, "SNES Game Genie CoW ROM patch failed");

    // Underlying cartridge ROM remains completely unmodified (Copy-on-Write)
    let snes = m.as_any().downcast_ref::<SnesMachine>().unwrap();
    assert_eq!(snes.bus().cart.as_ref().unwrap().rom()[0], 0x78);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn snes_e2e_byo_dsp_firmware_flags() {
    let tmp = temp_test_dir("dsp-fw");
    let fw_path = tmp.join("upd77c25.bin");
    // Valid clean-room 8192-byte zeroed uPD77C25 program+data image
    fs::write(&fw_path, vec![0u8; 8192]).unwrap();

    let factory = DefaultMachineFactory;
    let cases = [
        ("snes-dsp1", "DSP1 TEST", 0x20u8, 0x03u8, 0x00u8),
        ("snes-dsp1b", "DSP1B TEST", 0x20, 0x03, 0x00),
        ("snes-dsp2", "DSP2 TEST", 0x20, 0x05, 0x00),
        ("snes-dsp3", "DSP3 TEST", 0x20, 0x05, 0x00),
        ("snes-dsp4", "DSP4 TEST", 0x20, 0x05, 0x00),
        ("snes-dsp-lle", "DSP1 LLE ALIAS", 0x20, 0x03, 0x00),
    ];

    for (idx, (slot_id, title, map_mode, chipset, dev_id)) in cases.iter().enumerate() {
        let rb = SnesRomBuilder::new_with(
            0x10000,
            MappingMode::LoRom,
            title,
            *map_mode,
            *chipset,
            0x00,
            0x01,
            *dev_id,
        );
        let rom_path = tmp.join(format!("dsp_{idx}.sfc"));
        fs::write(&rom_path, rb.finish()).unwrap();

        let mut launch = MachineLaunchConfig::new(SystemId::Snes, Some(rom_path));
        launch.bios_slots = vec![((*slot_id).to_string(), fw_path.clone())];
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        let snes = m.as_any().downcast_ref::<SnesMachine>().unwrap();
        assert!(
            snes.bus().coproc.is_lle_active(),
            "expected BYO LLE active for {slot_id} (coproc={})",
            snes.bus().coproc.name()
        );
    }

    // Invalid firmware size must fail cleanly
    let bad_fw = tmp.join("bad_fw.bin");
    fs::write(&bad_fw, vec![0u8; 64]).unwrap();
    let smoke_path = tmp.join("smoke.sfc");
    fs::write(&smoke_path, build_snes_bench_smoke_rom()).unwrap();
    let mut bad_launch = MachineLaunchConfig::new(SystemId::Snes, Some(smoke_path));
    bad_launch.bios_slots = vec![(String::from("snes-dsp1"), bad_fw)];
    let mut bad_m = factory.create(&bad_launch).unwrap();
    assert!(mount_launch_assets(&mut *bad_m, &bad_launch).is_err());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn snes_e2e_bench_synthetic_and_rom() {
    let tmp = temp_test_dir("bench");
    let rom_path = tmp.join("bench_rom.sfc");
    let json_synth = tmp.join("bench_synth.json");
    let json_rom = tmp.join("bench_rom.json");
    fs::write(&rom_path, build_snes_bench_smoke_rom()).unwrap();

    let factory = DefaultMachineFactory;

    // 1. Synthetic smoke ROM fallback (`wasmulator bench --system snes` with no `--media`)
    let synth = execute_bench(
        &BenchArgs {
            system: Some(String::from("snes")),
            frames: 20,
            warmup: 3,
            json_out: Some(json_synth.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(synth.system, "snes");
    assert_eq!(synth.media, "snes-synthetic-smoke.sfc");
    assert_eq!(synth.frames, 20);
    assert!(synth.fps > 0.0);
    assert!(synth.realtime_multiplier > 0.0);
    let parsed: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_synth).unwrap()).unwrap();
    assert_eq!(parsed.get("system").and_then(|v| v.as_str()), Some("snes"));
    assert!(parsed
        .get("p95_frame_ms")
        .and_then(|v| v.as_f64())
        .is_some());

    // 2. Explicit ROM path with `--system` OMITTED (auto-detected via `.sfc`)
    let explicit = execute_bench(
        &BenchArgs {
            system: None,
            media: vec![rom_path.display().to_string()],
            frames: 20,
            warmup: 3,
            json_out: Some(json_rom.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(explicit.system, "snes");
    assert_eq!(explicit.final_frame_hash, synth.final_frame_hash);
    assert!(json_rom.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn snes_e2e_test_suite_manifest_and_determinism() {
    // 1. Verify real repository `tests/suites/snes.toml` parses cleanly (14 cases + determinism)
    let real_manifest_path = repo_root().join("tests/suites/snes.toml");
    let parsed_real = parse_suite_manifest(&real_manifest_path).unwrap();
    assert_eq!(parsed_real.system, "snes");
    assert_eq!(parsed_real.cases.len(), 14);
    let det = parsed_real.determinism.as_ref().unwrap();
    assert_eq!(det.total_frames, 120);
    assert_eq!(det.save_state_split_frame, 60);
    assert_eq!(det.rewind_frames, 30);

    // 2. Execute a self-contained declarative SNES suite manifest (NTSC + PAL + determinism with
    //    real `tests/movies/snes-smoke.wmov.jsonl`)
    let tmp = temp_test_dir("suite");
    let rom_path = tmp.join("smoke.sfc");
    fs::write(&rom_path, build_av_sram_test_rom()).unwrap();
    let manifest_path = tmp.join("snes_local.toml");
    let report_json = tmp.join("suite_report.json");
    let smoke_movie = repo_root().join("tests/movies/snes-smoke.wmov.jsonl");

    fs::write(
        &manifest_path,
        format!(
            "schema_version = 1\n\
             system = \"snes\"\n\
             asset_root = \"{}\"\n\n\
             [determinism]\n\
             region = \"ntsc\"\n\
             smoke_rom = \"smoke.sfc\"\n\
             smoke_movie = \"{}\"\n\
             total_frames = 24\n\
             save_state_split_frame = 12\n\
             rewind_frames = 8\n\n\
             [[cases]]\n\
             name = \"snes-smoke-ntsc\"\n\
             suite = \"snes-synth\"\n\
             category = \"cpu\"\n\
             rom = \"smoke.sfc\"\n\
             region = \"ntsc\"\n\
             frames = 10\n\
             required = true\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n\
             expected_hash = \"\"\n\n\
             [[cases]]\n\
             name = \"snes-smoke-pal\"\n\
             suite = \"snes-synth\"\n\
             category = \"boot\"\n\
             rom = \"smoke.sfc\"\n\
             region = \"pal\"\n\
             frames = 10\n\
             required = true\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n\
             expected_hash = \"\"\n",
            tmp.display(),
            smoke_movie.display()
        ),
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let report = execute_test_suite(
        &TestSuiteArgs {
            manifest: manifest_path,
            filter: None,
            skip_determinism: false,
            json_out: Some(report_json.clone()),
        },
        &factory,
    )
    .unwrap();
    // 2 determinism invariants + 2 ROM cases = 4 required checks
    assert_eq!(report.total_cases, 4);
    assert!(
        report.all_required_passed(),
        "SNES test-suite failed: {:?}",
        report.outcomes
    );
    assert!(report_json.is_file());

    // 3. If real Tier 2 SNES ROMs are fetched into `local/test-suites/snes`, run `tests/suites/snes.toml` live!
    let real_cputest =
        repo_root().join("local/test-suites/snes/gilyon-snes-tests/cputest/cputest-basic.sfc");
    if real_cputest.is_file() {
        let real_report = execute_test_suite(
            &TestSuiteArgs {
                manifest: real_manifest_path,
                filter: None,
                skip_determinism: false,
                json_out: None,
            },
            &factory,
        )
        .unwrap();
        assert_eq!(real_report.total_cases, 16);
        assert!(
            real_report.all_required_passed(),
            "Real SNES suite failed: {:?}",
            real_report.outcomes
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn snes_e2e_gdb_65816_wire_session_and_repl() {
    let tmp = temp_test_dir("gdb");
    let mut rb = SnesRomBuilder::new_lorom(0x10000, "SNES GDB TEST", 0x20, 0x00, 0x00);
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x78,                   // $00:8000: SEI
        0x18,                   // $00:8001: CLC
        0xFB,                   // $00:8002: XCE
        0xE2, 0x30,             // $00:8003: SEP #$30
        0xA9, 0x42,             // $00:8005: LDA #$42
        0x8F, 0x42, 0x00, 0x7E, // $00:8007: STA $7E0042
        0x80, 0xFE,             // $00:800B: BRA -2
    ];
    rb.write_at(0x00_8000, code);
    let rom_path = tmp.join("gdb.sfc");
    fs::write(&rom_path, rb.finish()).unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Snes, Some(rom_path));
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    let mut wire = Vec::new();
    for cmd in [
        "?",
        "qSupported",
        "qXfer:features:read:target.xml:0,1000",
        "g",
        "m008000,5",
        "M7e0010,2:beef",
        "m7e0010,2",
        "Z0,008005,1",
        "c",
        "p5",
        "z0,008005,1",
        "Z2,7e0042,1",
        "c",
        "z2,7e0042,1",
        "s",
        "D",
    ] {
        wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
    }
    let mut reader = Cursor::new(wire);
    let mut out = Vec::new();
    serve_gdb_io(&mut *m, &mut reader, &mut out).unwrap();

    let mut replies = Vec::new();
    let mut idx = 0;
    while idx < out.len() {
        if out[idx] == b'$' {
            let end = out[idx..]
                .iter()
                .position(|&b| b == b'#')
                .map(|off| idx + off + 3)
                .unwrap();
            replies.push(String::from_utf8(parse_rsp_packet(&out[idx..end]).unwrap()).unwrap());
            idx = end;
        } else {
            idx += 1;
        }
    }

    assert_eq!(replies.len(), 16);
    assert_eq!(replies[0], "S05");
    assert!(replies[1].contains("swbreak+"));
    assert!(replies[2].contains("<architecture>w65816</architecture>"));
    assert_eq!(replies[3].len(), 32); // 16 bytes of 65C816 regs
    assert_eq!(replies[4], "7818fbe230");
    assert_eq!(replies[5], "OK");
    assert_eq!(replies[6], "beef");
    assert_eq!(replies[7], "OK");
    assert_eq!(replies[8], "S05"); // Hit execute breakpoint at $00:8005
    assert_eq!(replies[9], "0580"); // PC == 0x8005 LE
    assert_eq!(replies[11], "OK");
    assert_eq!(replies[12], "S05"); // Hit write watchpoint at $7E:0042
    assert_eq!(replies[14], "S05");
    assert_eq!(replies[15], "OK");

    // Interactive REPL smoke on 65C816
    let script = "regs\ndisasm 008000 3\nmem 7E0042 4\nbreak 00800B\nstep 1\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *m, Cursor::new(script), &mut repl_out).unwrap();
    let repl_text = String::from_utf8(repl_out).unwrap();
    assert!(repl_text.contains("PBR="));
    assert!(repl_text.contains("$008000:"));
    assert!(repl_text.contains("Breakpoint #"));
    assert!(repl_text.contains("Video frame="));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn snes_e2e_tui_panels_dynamic_hires_layers_12btn_pad_and_mouse() {
    let tmp = temp_test_dir("tui");
    let rom_256x224 = tmp.join("lores_256x224.sfc");
    let rom_256x239 = tmp.join("overscan_256x239.sfc");
    let rom_512x224 = tmp.join("hires_512x224.sfc");
    let rom_512x448 = tmp.join("interlace_512x448.sfc");

    // 1. Standard 256x224 (Mode 0, SETINI=0x00) with SA-1 coprocessor (`map_mode=0x23, chipset=0x35`)
    //    so we also test 3-CPU cycling (`65C816 -> SPC700 -> SA-1`)!
    fs::write(&rom_256x224, build_display_mode_rom(0x00, 0x00, 0x35, 0x23)).unwrap();
    // 2. Overscan 256x239 (Mode 0, SETINI=0x04)
    fs::write(&rom_256x239, build_display_mode_rom(0x00, 0x04, 0x00, 0x20)).unwrap();
    // 3. Hi-Res 512x224 (Mode 5, SETINI=0x00)
    fs::write(&rom_512x224, build_display_mode_rom(0x05, 0x00, 0x00, 0x20)).unwrap();
    // 4. Hi-Res Interlaced 512x448 (Mode 5, SETINI=0x01)
    fs::write(&rom_512x448, build_display_mode_rom(0x05, 0x01, 0x00, 0x20)).unwrap();

    let factory = DefaultMachineFactory;
    let render_screen = |app: &TuiApp| -> String {
        let mut terminal = Terminal::new(TestBackend::new(150, 46)).unwrap();
        terminal
            .draw(|f| {
                let ui_meta = draw_tui(f, app);
                assert!(ui_meta.viewport_inner.is_some());
            })
            .unwrap();
        let buf = terminal.backend().buffer();
        let mut screen = String::new();
        for y in 0..46 {
            for x in 0..150 {
                screen.push_str(buf.cell((x, y)).unwrap().symbol());
            }
            screen.push('\n');
        }
        screen
    };

    // Verify all 4 dynamic SNES resolutions across Kitty, Sixel, and HalfBlock tiers!
    for (rom, expected_dims) in [
        (&rom_256x224, (256u16, 224u16)),
        (&rom_256x239, (256u16, 239u16)),
        (&rom_512x224, (512u16, 224u16)),
        (&rom_512x448, (512u16, 448u16)),
    ] {
        let launch = MachineLaunchConfig::new(SystemId::Snes, Some(rom.clone()));
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();

        let mut app = TuiApp::new(
            m,
            rom.file_name().unwrap().to_str().unwrap().to_string(),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        assert!(app.has_snes_mouse);
        assert!(!app.has_keyboard);

        for _ in 0..3 {
            app.step_frame().unwrap();
        }
        let meta = app.framebuffer.meta(0).unwrap();
        assert_eq!((meta.width, meta.height), expected_dims);

        // Verify Kitty + Sixel encoders handle exact dynamic SNES dimensions
        let raw = app.framebuffer.presented_pixels(0).unwrap();
        let kitty = encode_kitty_rgba(raw, meta.width as u32, meta.height as u32, 64, 24, true);
        assert!(kitty.starts_with("\x1b_Ga=T,f=32,"));
        assert!(kitty.contains(&format!("s={},v={}", expected_dims.0, expected_dims.1)));
        let sixel = encode_sixel_rgba(raw, meta.width as u32, meta.height as u32);
        assert!(sixel.starts_with("\x1bP0;1;0q"));
        assert!(sixel.contains(&format!("\"1;1;{};{}", expected_dims.0, expected_dims.1)));

        // Verify HalfBlock Ratatui 4-panel dashboard renders cleanly
        let screen = render_screen(&app);
        assert!(screen.contains(&format!("{}x{}", expected_dims.0, expected_dims.1)));
        assert!(screen.contains("[4] S-PPU / VRAM / CGRAM / OAM"));
        assert!(screen.contains("CGRAM (256 colors)"));
        assert!(screen.contains("SPC700:"));
        assert!(screen.contains('▀'));
    }

    // Deep interactive TUI feature verification on the SA-1 ROM (3 CPUs, 7 memory regions,
    // BG1..BG4/OBJ layer toggles, 12-button SNES pad, Mouse mode, SaveState & Rewind)
    let launch = MachineLaunchConfig::new(SystemId::Snes, Some(rom_256x224));
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();
    let mut app = TuiApp::new(
        m,
        String::from("sa1.sfc"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    for _ in 0..3 {
        app.step_frame().unwrap();
    }

    // 1. CPU panel cycling via F3: 65C816 (0) -> SPC700 (1) -> SA-1 (2) -> 65C816 (0)
    assert_eq!(app.inspector_cache.cpu_count, 3);
    assert_eq!(app.inspector_cache.cpu_label, "65C816");
    let screen_65816 = render_screen(&app);
    assert!(screen_65816.contains("CPU: 65C816 (1/3)"));
    assert!(screen_65816.contains("PBR:"));
    assert!(screen_65816.contains("DBR:"));
    assert!(screen_65816.contains("Coproc [SA-1]:"));

    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.selected_cpu_id, 1);
    assert_eq!(app.inspector_cache.cpu_label, "SPC700");
    assert!(!app.inspector_cache.disassembly.is_empty());
    let screen_spc = render_screen(&app);
    assert!(screen_spc.contains("CPU: SPC700 (2/3)"));
    assert!(screen_spc.contains("PSW:"));

    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.selected_cpu_id, 2);
    assert_eq!(app.inspector_cache.cpu_label, "SA-1");
    assert!(!app.inspector_cache.registers.is_empty());
    assert!(!app.inspector_cache.disassembly.is_empty());
    let screen_sa1 = render_screen(&app);
    assert!(screen_sa1.contains("CPU: SA-1 (3/3)"));

    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.selected_cpu_id, 0);

    // 2. Memory regions cycle through WRAM -> VRAM -> CGRAM -> OAM -> ARAM -> SRAM -> BUS24
    let expected_regions = ["WRAM", "VRAM", "CGRAM", "OAM", "ARAM", "SRAM", "BUS24"];
    for expected_name in expected_regions {
        assert_eq!(
            app.inspector_cache.regions[app.selected_region_idx].name,
            expected_name
        );
        app.handle_key(KeyEvent::from(KeyCode::Char('v'))).unwrap();
    }

    // 3. BG1..BG4 and OBJ layer visibility toggles (`5..9`)
    assert_eq!(app.snes_layer_mask, layer_mask::ALL);
    for (ch, bit) in [
        ('5', layer_mask::BG1),
        ('6', layer_mask::BG2),
        ('7', layer_mask::BG3),
        ('8', layer_mask::BG4),
        ('9', layer_mask::OBJ),
    ] {
        app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
        assert_eq!(app.snes_layer_mask & bit, 0);
        app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
        assert_ne!(app.snes_layer_mask & bit, 0);
    }

    // 4. All 12 SNES gamepad buttons mapped cleanly
    let pad_keys = [
        (KeyCode::Up, button_bits::UP),
        (KeyCode::Down, button_bits::DOWN),
        (KeyCode::Left, button_bits::LEFT),
        (KeyCode::Right, button_bits::RIGHT),
        (KeyCode::Char('z'), button_bits::A),
        (KeyCode::Char('x'), button_bits::B),
        (KeyCode::Char('a'), button_bits::Y),
        (KeyCode::Char('d'), button_bits::X),
        (KeyCode::Char('w'), button_bits::L),
        (KeyCode::Char('e'), button_bits::R),
        (KeyCode::Char('s'), button_bits::SELECT),
        (KeyCode::Enter, button_bits::START),
    ];
    for (code, expected_bit) in pad_keys {
        app.handle_key(KeyEvent::from(code)).unwrap();
        app.step_frame().unwrap();
        assert_ne!(
            app.current_input.pad_buttons[0] & expected_bit,
            0,
            "SNES pad button bit 0x{expected_bit:X} must activate for key {code:?}"
        );
    }

    // 5. SNES Mouse mode toggle (`F6`), port toggle (`F11`), keyboard + terminal MouseEvent input
    assert!(!app.snes_mouse_mode);
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(app.snes_mouse_mode);
    assert_eq!(app.snes_mouse_port, 0);
    let screen_mouse = render_screen(&app);
    assert!(screen_mouse.contains("MOUSE:P1"));

    app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
    assert_eq!(app.snes_mouse_port, 1);

    app.handle_key(KeyEvent::from(KeyCode::Right)).unwrap();
    app.handle_key(KeyEvent::from(KeyCode::Up)).unwrap();
    app.handle_key(KeyEvent::from(KeyCode::Char('z'))).unwrap();
    app.step_frame().unwrap();
    assert_eq!(
        app.current_input.pointer_flags,
        pointer_flags::ACTIVE | pointer_flags::RELATIVE
    );
    assert_eq!(app.current_input.pointer_x, 8);
    assert_eq!(app.current_input.pointer_y, -8);
    assert_eq!(app.current_input.pointer_buttons, 0x01);

    // Terminal MouseEvent right click & drag
    app.handle_mouse(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Right),
        column: 10,
        row: 10,
        modifiers: KeyModifiers::NONE,
    });
    app.handle_mouse(MouseEvent {
        kind: MouseEventKind::Moved,
        column: 13,
        row: 11,
        modifiers: KeyModifiers::NONE,
    });
    app.step_frame().unwrap();
    assert_eq!(app.current_input.pointer_x, 12);
    assert_eq!(app.current_input.pointer_y, 8);
    assert_ne!(app.current_input.pointer_buttons & 0x02, 0);

    // Disable Mouse mode (`M`)
    app.handle_key(KeyEvent::from(KeyCode::Char('M'))).unwrap();
    assert!(!app.snes_mouse_mode);

    // 6. SaveState (`F5`/`F9`) & Rewind (`r`) on real SnesMachine
    app.handle_key(KeyEvent::from(KeyCode::F(5))).unwrap();
    assert!(app.save_slots[0].is_some());
    app.step_frame().unwrap();
    let f_before = app.total_frames;
    app.handle_key(KeyEvent::from(KeyCode::Char('r'))).unwrap();
    assert_eq!(app.total_frames, f_before - 1);
    app.handle_key(KeyEvent::from(KeyCode::F(9))).unwrap();
    assert!(app.status_message.contains("Loaded state"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn snes_e2e_fig_and_swc_auto_detection_and_boot() {
    let tmp = temp_test_dir("fig-swc");
    let rom_bytes = build_av_sram_test_rom();

    // Baseline unheadered `.sfc`
    let sfc_path = tmp.join("baseline.sfc");
    fs::write(&sfc_path, &rom_bytes).unwrap();

    // 512-byte Pro Fighter copier-headered `.fig` (with realistic non-zero copier header bytes)
    let mut fig_headered = vec![0u8; 512];
    fig_headered[0..6].copy_from_slice(&[0x80, 0x01, 0x00, 0x80, 0xDD, 0x82]);
    fig_headered.extend_from_slice(&rom_bytes);
    let fig_copier_path = tmp.join("profighter_copier.fig");
    fs::write(&fig_copier_path, &fig_headered).unwrap();

    // Unheadered uppercase `.FIG` (case-insensitive detection)
    let fig_upper_path = tmp.join("UNHEADERED.FIG");
    fs::write(&fig_upper_path, &rom_bytes).unwrap();

    // 512-byte Super WildCard copier-headered `.swc`
    let mut swc_headered = vec![0u8; 512];
    swc_headered[0..4].copy_from_slice(&[0x08, 0x00, 0x00, 0xAA]);
    swc_headered[8..10].copy_from_slice(&[0xAA, 0xBB]);
    swc_headered.extend_from_slice(&rom_bytes);
    let swc_copier_path = tmp.join("wildcard_copier.swc");
    fs::write(&swc_copier_path, &swc_headered).unwrap();

    // Unheadered uppercase `.SWC` (case-insensitive detection)
    let swc_upper_path = tmp.join("UNHEADERED.SWC");
    fs::write(&swc_upper_path, &rom_bytes).unwrap();

    let factory = DefaultMachineFactory;
    let baseline_png = tmp.join("baseline.png");
    let baseline_wav = tmp.join("baseline.wav");

    let baseline = execute_run(
        &RunArgs {
            system: None,
            media: vec![sfc_path.display().to_string()],
            frames: Some(8),
            dump_frame: Some(baseline_png.clone()),
            dump_audio: Some(baseline_wav.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(baseline.system, SystemId::Snes);
    assert_eq!(baseline.frames_executed, 8);
    assert!(baseline.final_frame_hash.is_some());
    assert!(baseline.audio_frames_captured >= 8 * 780);

    let baseline_img = read_rgba_png(&baseline_png).unwrap();
    let baseline_aud = read_wav(&baseline_wav).unwrap();

    // Run each `.fig` / `.swc` variant with `--system` OMITTED and verify deterministic boot
    let fig_save_path = tmp.join("profighter.srm");
    for (label, rom_path, save_opt) in [
        ("fig-copier", &fig_copier_path, Some(fig_save_path.clone())),
        ("fig-upper", &fig_upper_path, None),
        ("swc-copier", &swc_copier_path, None),
        ("swc-upper", &swc_upper_path, None),
    ] {
        let png_path = tmp.join(format!("{label}.png"));
        let wav_path = tmp.join(format!("{label}.wav"));
        let rep = execute_run(
            &RunArgs {
                system: None,
                media: vec![rom_path.display().to_string()],
                save: save_opt,
                frames: Some(8),
                dump_frame: Some(png_path.clone()),
                dump_audio: Some(wav_path.clone()),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();

        assert_eq!(
            rep.system,
            SystemId::Snes,
            "{label} must auto-detect as SystemId::Snes"
        );
        assert_eq!(rep.frames_executed, 8);
        assert_eq!(
            rep.final_frame_hash, baseline.final_frame_hash,
            "{label} must produce identical framebuffer hash to baseline .sfc"
        );
        assert!(rep.audio_frames_captured >= 8 * 780);

        let img = read_rgba_png(&png_path).unwrap();
        let frame_cmp =
            compare_frames(&baseline_img, &img, &FrameCompareConfig::default()).unwrap();
        assert!(
            frame_cmp.passed && frame_cmp.exact_match,
            "{label}: {}",
            frame_cmp.summary
        );

        let aud = read_wav(&wav_path).unwrap();
        let aud_cmp = compare_audio(&baseline_aud, &aud, &AudioCompareConfig::default()).unwrap();
        assert!(aud_cmp.passed, "{label}: {}", aud_cmp.summary);
    }

    // Verify Battery SRAM flushed cleanly for the 512-byte copier-headered `.fig` run
    let fig_sram = fs::read(&fig_save_path).unwrap();
    assert_eq!(fig_sram.len(), 8192);
    assert_eq!(fig_sram[0], 0x5C);
    assert_eq!(fig_sram[1], 0xA3);
    assert!(fig_sram[2] > 0);

    // Verify `bench` also auto-detects `.fig` and `.swc` with `--system` OMITTED
    let baseline_bench = execute_bench(
        &BenchArgs {
            system: None,
            media: vec![sfc_path.display().to_string()],
            frames: 6,
            warmup: 2,
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    for rom_path in [&fig_copier_path, &swc_copier_path] {
        let bench_rep = execute_bench(
            &BenchArgs {
                system: None,
                media: vec![rom_path.display().to_string()],
                frames: 6,
                warmup: 2,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(bench_rep.system, "snes");
        assert_eq!(bench_rep.frames, 6);
        assert_eq!(bench_rep.final_frame_hash, baseline_bench.final_frame_hash);
    }

    let _ = fs::remove_dir_all(&tmp);
}
