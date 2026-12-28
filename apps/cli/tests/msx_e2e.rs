// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-msx` core
//! (headless `run`, `bench`, `compare`, `movie`, writable `.dsk` persistence, multi-slot media,
//! GDB RSP Z80 stub, Full Terminal TUI, and C-BIOS declarative `test-suite`).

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
    mount_launch_assets, DefaultMachineFactory, MachineFactory, MachineLaunchConfig,
};
use wasmulator_cli::gdb::{frame_rsp_packet, parse_rsp_packet, serve_gdb_io};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::execute_run;
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{KeyboardLayout, SystemId};
use wasmulator_msx::cassette::CAS_HEADER;
use wasmulator_msx::ppi::MsxKey;
use wasmulator_runtime_common::CheatEngine;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-msx-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Minimal clean-room Z80 assembler for self-contained MSX CLI E2E test ROMs/BIOSes.
struct Z80Asm {
    code: Vec<u8>,
}

impl Z80Asm {
    fn new() -> Self {
        Self { code: Vec::new() }
    }

    fn pos(&self) -> u16 {
        self.code.len() as u16
    }

    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    fn pad_to(&mut self, addr: u16, fill: u8) {
        while self.code.len() < usize::from(addr) {
            self.code.push(fill);
        }
    }

    fn di(&mut self) {
        self.emit(&[0xF3]);
    }
    fn ei(&mut self) {
        self.emit(&[0xFB]);
    }
    fn im1(&mut self) {
        self.emit(&[0xED, 0x56]);
    }
    fn halt(&mut self) {
        self.emit(&[0x76]);
    }
    fn reti(&mut self) {
        self.emit(&[0xED, 0x4D]);
    }
    fn push_af(&mut self) {
        self.emit(&[0xF5]);
    }
    fn pop_af(&mut self) {
        self.emit(&[0xF1]);
    }
    fn ld_a(&mut self, n: u8) {
        self.emit(&[0x3E, n]);
    }
    fn ld_b(&mut self, n: u8) {
        self.emit(&[0x06, n]);
    }
    fn ld_c(&mut self, n: u8) {
        self.emit(&[0x0E, n]);
    }
    fn ld_sp(&mut self, nn: u16) {
        self.emit(&[0x31, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_de(&mut self, nn: u16) {
        self.emit(&[0x11, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_hl(&mut self, nn: u16) {
        self.emit(&[0x21, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_bc(&mut self, nn: u16) {
        self.emit(&[0x01, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_mem_a(&mut self, nn: u16) {
        self.emit(&[0x32, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_a_mem(&mut self, nn: u16) {
        self.emit(&[0x3A, nn as u8, (nn >> 8) as u8]);
    }
    fn inc_a(&mut self) {
        self.emit(&[0x3C]);
    }
    fn inc_hl(&mut self) {
        self.emit(&[0x23]);
    }
    fn ld_hl_ind_a(&mut self) {
        self.emit(&[0x77]);
    }
    fn out_n_a(&mut self, port: u8) {
        self.emit(&[0xD3, port]);
    }
    fn in_a_n(&mut self, port: u8) {
        self.emit(&[0xDB, port]);
    }
    fn jp(&mut self, nn: u16) {
        self.emit(&[0xC3, nn as u8, (nn >> 8) as u8]);
    }
    fn djnz(&mut self, rel: i8) {
        self.emit(&[0x10, rel as u8]);
    }

    fn vdp_reg(&mut self, reg: u8, val: u8) {
        self.ld_a(val);
        self.out_n_a(0x99);
        self.ld_a(0x80 | (reg & 0x3F));
        self.out_n_a(0x99);
    }

    fn vdp_set_write_addr(&mut self, addr: u32) {
        self.vdp_reg(14, ((addr >> 14) & 0x07) as u8);
        self.ld_a((addr & 0xFF) as u8);
        self.out_n_a(0x99);
        self.ld_a(0x40 | (((addr >> 8) & 0x3F) as u8));
        self.out_n_a(0x99);
    }

    fn psg_reg(&mut self, reg: u8, val: u8) {
        self.ld_a(reg);
        self.out_n_a(0xA0);
        self.ld_a(val);
        self.out_n_a(0xA1);
    }

    fn opll_reg(&mut self, reg: u8, val: u8) {
        self.ld_a(reg);
        self.out_n_a(0x7C);
        self.ld_a(val);
        self.out_n_a(0x7D);
    }

    fn into_bios_32k(mut self) -> Vec<u8> {
        self.code.resize(32 * 1024, 0x00);
        self.code
    }
}

/// Builds a synthetic MSX Main BIOS that jumps into Cartridge Slot A (`$4000`, `AB` header)
/// after enabling Page 1 = Slot 1 and Page 3 = Slot 3 (RAM).
fn build_cart_trampoline_bios() -> Vec<u8> {
    let mut asm = Z80Asm::new();
    asm.di();
    asm.jp(0x0100);
    asm.pad_to(0x0038, 0x00);
    // IM 1 VBlank handler: ack VDP S#0, increment $C000, scroll R#23, copy $C010 -> $C011 (cheat target)
    asm.push_af();
    asm.vdp_reg(15, 0);
    asm.in_a_n(0x99);
    asm.ld_a_mem(0xC000);
    asm.inc_a();
    asm.ld_mem_a(0xC000);
    asm.out_n_a(0x99);
    asm.ld_a(0x80 | 23);
    asm.out_n_a(0x99);
    asm.ld_a_mem(0xC010);
    asm.ld_mem_a(0xC011);
    asm.pop_af();
    asm.ei();
    asm.reti();

    asm.pad_to(0x0100, 0x00);
    asm.ld_sp(0xE000);
    // Map Page 0 = Slot 0 (BIOS), Page 1 = Slot 1 (Cart A), Page 3 = Slot 3 (RAM): $A8 = 0xC4
    asm.ld_a(0xC4);
    asm.out_n_a(0xA8);
    // Jump to cartridge entry point at $4010
    asm.jp(0x4010);
    asm.into_bios_32k()
}

/// Builds a 16 KiB MSX cartridge ROM (`AB` header at `$4000`, code at `$4010`) that initializes
/// VDP Screen 5 (256x212) or Screen 7 (512x212 / 512x424 interlaced) and plays PSG + OPLL tones.
fn build_synthetic_msx_cart_rom(r0: u8, r9: u8) -> Vec<u8> {
    let mut asm = Z80Asm::new();
    // Standard MSX cartridge header at $4000: "AB", init=$4010
    asm.emit(b"AB");
    asm.emit(&0x4010u16.to_le_bytes());
    asm.pad_to(0x0010, 0x00);

    // Code runs at $4010..
    asm.ld_a(0);
    asm.ld_mem_a(0xC000);
    asm.ld_mem_a(0xC010);
    asm.ld_mem_a(0xC011);

    // Configure VDP display mode & fill striped VRAM pattern
    asm.vdp_reg(0, r0);
    asm.vdp_reg(1, 0x60); // BL=1, IE0=1
    asm.vdp_reg(9, r9);
    asm.vdp_set_write_addr(0);
    asm.ld_b(0);
    let fill_off = asm.pos();
    asm.emit(&[0x78]); // LD A, B
    asm.out_n_a(0x98);
    asm.djnz((fill_off as i32 - (asm.pos() as i32 + 2)) as i8);

    // Start PSG Channel A + OPLL Channel 0 tones
    asm.psg_reg(0, 0x90);
    asm.psg_reg(1, 0x00);
    asm.psg_reg(7, 0x3E);
    asm.psg_reg(8, 0x0D);
    asm.opll_reg(0x30, 0x30);
    asm.opll_reg(0x10, 0xAC);
    asm.opll_reg(0x20, 0x19);

    asm.im1();
    asm.ei();
    let spin_addr = 0x4000 + asm.pos();
    asm.halt();
    asm.jp(spin_addr);

    let mut rom = asm.code;
    rom.resize(16 * 1024, 0x00);
    rom
}

fn make_720k_dsk(magic: &[u8]) -> Vec<u8> {
    let mut dsk = vec![0u8; 720 * 1024];
    dsk[0] = 0xEB;
    dsk[1] = 0xFE;
    dsk[2] = 0x90;
    dsk[11..13].copy_from_slice(&512u16.to_le_bytes());
    dsk[13] = 2;
    dsk[14..16].copy_from_slice(&1u16.to_le_bytes());
    dsk[16] = 2;
    dsk[17..19].copy_from_slice(&112u16.to_le_bytes());
    dsk[19..21].copy_from_slice(&1440u16.to_le_bytes());
    dsk[21] = 0xF9;
    dsk[22..24].copy_from_slice(&3u16.to_le_bytes());
    dsk[24..26].copy_from_slice(&9u16.to_le_bytes());
    dsk[26..28].copy_from_slice(&2u16.to_le_bytes());
    dsk[512] = 0xF9;
    let n = magic.len().min(64);
    dsk[64..64 + n].copy_from_slice(&magic[..n]);
    dsk
}

/// Builds a synthetic BIOS that reads Sector 1 and writes Sector 2 (all `0x5A`) via WD2793 FDC.
fn build_wd2793_writer_bios() -> Vec<u8> {
    let mut asm = Z80Asm::new();
    asm.di();
    asm.ld_sp(0xE000);
    // Slot 3 subslot 2 = Disk/FDC in Page 1, Slot 3 subslot 0 = RAM in Page 3
    asm.ld_a(0xC0);
    asm.out_n_a(0xA8);
    asm.ld_a(0x08);
    asm.ld_mem_a(0xFFFF);
    asm.ld_a(0xCC);
    asm.out_n_a(0xA8);

    // Select Drive A (0), Motor ON ($7FFD = 0x80), Side 0 ($7FFC = 0x00)
    asm.ld_a(0x80);
    asm.ld_mem_a(0x7FFD);
    asm.ld_a(0x00);
    asm.ld_mem_a(0x7FFC);

    // Read Sector 1, Track 0 into $C200..$C3FF
    asm.ld_a(0);
    asm.ld_mem_a(0x7FF9);
    asm.ld_a(1);
    asm.ld_mem_a(0x7FFA);
    asm.ld_a(0x80);
    asm.ld_mem_a(0x7FF8);

    asm.ld_de(0x7FFF);
    asm.ld_bc(0x7FFB);
    asm.ld_hl(0xC200);
    let rd_poll = asm.pos();
    asm.emit(&[0x1A, 0x87]); // LD A,(DE); ADD A,A
    let rd_done_patch = asm.pos();
    asm.emit(&[0xF2, 0x00, 0x00]); // JP P, rd_done
    asm.emit(&[0x38, (rd_poll as i32 - (asm.pos() as i32 + 2)) as u8]);
    asm.emit(&[0x0A]); // LD A,(BC)
    asm.ld_hl_ind_a();
    asm.inc_hl();
    asm.emit(&[0x18, (rd_poll as i32 - (asm.pos() as i32 + 2)) as u8]);
    let rd_done = asm.pos();
    asm.code[rd_done_patch as usize + 1] = rd_done as u8;
    asm.code[rd_done_patch as usize + 2] = (rd_done >> 8) as u8;
    asm.ld_a_mem(0x7FF8);

    // Write Sector 2, Track 0 with 512 bytes of 0x5A
    asm.ld_a(2);
    asm.ld_mem_a(0x7FFA);
    asm.ld_a(0xA0);
    asm.ld_mem_a(0x7FF8);

    asm.ld_de(0x7FFF);
    asm.ld_hl(0x7FFB);
    asm.ld_c(0x5A);
    let wr_poll = asm.pos();
    asm.emit(&[0x1A, 0x87]);
    let wr_done_patch = asm.pos();
    asm.emit(&[0xF2, 0x00, 0x00]);
    asm.emit(&[0x38, (wr_poll as i32 - (asm.pos() as i32 + 2)) as u8]);
    asm.emit(&[0x71]); // LD (HL), C
    asm.emit(&[0x18, (wr_poll as i32 - (asm.pos() as i32 + 2)) as u8]);
    let wr_done = asm.pos();
    asm.code[wr_done_patch as usize + 1] = wr_done as u8;
    asm.code[wr_done_patch as usize + 2] = (wr_done >> 8) as u8;
    asm.ld_a_mem(0x7FF8);
    asm.ld_a(0x99);
    asm.ld_mem_a(0xC000);
    asm.halt();

    asm.into_bios_32k()
}

#[test]
fn msx_e2e_run_compare_movie_cheats_trace_and_bench() {
    let tmp = temp_test_dir("run-cmp-bench");
    let bios_path = tmp.join("bios_main.rom");
    let rom_path = tmp.join("demo.rom");
    fs::write(&bios_path, build_cart_trampoline_bios()).unwrap();
    // Screen 5 (256x212): R#0 = 0x06, R#9 = 0x80
    fs::write(&rom_path, build_synthetic_msx_cart_rom(0x06, 0x80)).unwrap();

    let factory = DefaultMachineFactory;
    let png_a = tmp.join("frame_a.png");
    let png_b = tmp.join("frame_b.png");
    let wav_a = tmp.join("audio_a.wav");
    let wav_b = tmp.join("audio_b.wav");
    let trace_a = tmp.join("trace_a.jsonl");
    let trace_b = tmp.join("trace_b.jsonl");
    let wmov_path = tmp.join("msx_rec.wmov");
    let jsonl_path = tmp.join("msx_rec.wmov.jsonl");
    let wmov_rt = tmp.join("msx_rt.wmov");
    let bench_json = tmp.join("bench.json");

    let base_args = |png: Option<PathBuf>,
                     wav: Option<PathBuf>,
                     trace: Option<PathBuf>,
                     rec: Option<PathBuf>,
                     movie: Option<PathBuf>,
                     frames: Option<u64>,
                     cheats: Vec<String>| RunArgs {
        system: String::from("msx"),
        media: Some(rom_path.clone()),
        cart_b: None,
        floppy_a: None,
        floppy_b: None,
        cassette: None,
        bios: vec![format!("main={}", bios_path.display())],
        profile: Some(String::from("msx2plus")),
        region: Some(String::from("ntsc")),
        mapper: None,
        msx_audio: false,
        moonsound: false,
        frames,
        movie,
        record_movie: rec,
        dump_frame: png,
        dump_audio: wav,
        dump_trace: trace,
        cheats,
    };

    // 1. Two independent deterministic runs with PNG + WAV + WMOV + Cheats
    let rep_a = execute_run(
        &base_args(
            Some(png_a.clone()),
            Some(wav_a.clone()),
            None,
            Some(wmov_path.clone()),
            None,
            Some(12),
            vec![String::from("0010:8:77")],
        ),
        &factory,
    )
    .unwrap();
    let rep_b = execute_run(
        &base_args(
            Some(png_b.clone()),
            Some(wav_b.clone()),
            None,
            None,
            None,
            Some(12),
            vec![String::from("0010:8:77")],
        ),
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a.system, SystemId::Msx);
    assert_eq!(rep_a.frames_executed, 12);
    assert_eq!(rep_a.final_frame_hash, rep_b.final_frame_hash);
    assert!(rep_a.audio_frames_captured >= 12 * 790);

    // Verify 256x212 PNG and exact 2D frame comparison
    let img_a = read_rgba_png(&png_a).unwrap();
    let img_b = read_rgba_png(&png_b).unwrap();
    assert_eq!((img_a.width, img_a.height), (256, 212));
    let frame_cmp = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(frame_cmp.passed, "{}", frame_cmp.summary);
    assert!(frame_cmp.exact_match);

    // Verify 48 kHz stereo WAV and audio oracle comparison
    let aud_a = read_wav(&wav_a).unwrap();
    let aud_b = read_wav(&wav_b).unwrap();
    assert_eq!(aud_a.sample_rate_hz, 48_000);
    assert_eq!(aud_a.channels, 2);
    let peak = aud_a
        .samples
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(peak > 0.02, "MSX PSG/OPLL WAV dump must be audible");
    let aud_cmp = compare_audio(&aud_a, &aud_b, &AudioCompareConfig::default()).unwrap();
    assert!(aud_cmp.passed, "{}", aud_cmp.summary);

    // Verify .wmov <-> .wmov.jsonl round-trip
    convert_movie(MovieAction::Export, &wmov_path, &jsonl_path).unwrap();
    convert_movie(MovieAction::Import, &jsonl_path, &wmov_rt).unwrap();
    assert_eq!(fs::read(&wmov_path).unwrap(), fs::read(&wmov_rt).unwrap());

    // 2. Replay repository `tests/movies/msx-smoke.wmov.jsonl` cleanly on MSX2+
    let smoke_movie = repo_root().join("tests/movies/msx-smoke.wmov.jsonl");
    assert!(smoke_movie.is_file());
    let movie_rep = execute_run(
        &base_args(None, None, None, None, Some(smoke_movie), Some(30), vec![]),
        &factory,
    )
    .unwrap();
    assert_eq!(movie_rep.frames_executed, 30);

    // 3. Z80 canonical JSONL trace dump & trace oracle comparison
    let tr_a = execute_run(
        &base_args(
            None,
            None,
            Some(trace_a.clone()),
            None,
            None,
            Some(2),
            vec![],
        ),
        &factory,
    )
    .unwrap();
    let tr_b = execute_run(
        &base_args(
            None,
            None,
            Some(trace_b.clone()),
            None,
            None,
            Some(2),
            vec![],
        ),
        &factory,
    )
    .unwrap();
    assert!(tr_a.trace_records_written > 50);
    assert_eq!(tr_a.trace_records_written, tr_b.trace_records_written);
    let trace_text_a = fs::read_to_string(&trace_a).unwrap();
    assert!(trace_text_a.contains("\"af\":\"0x"));
    assert!(trace_text_a.contains("\"ix\":\"0x"));
    assert!(trace_text_a.contains("\"wz\":\"0x"));
    let parsed_a = parse_trace_text(&trace_text_a).unwrap();
    let parsed_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let trace_cmp = compare_traces(&parsed_a, &parsed_b, &TraceCompareConfig::default());
    assert!(trace_cmp.passed, "{}", trace_cmp.summary);

    // 4. Verify cheat RAM write took effect inside MsxMachine
    {
        let mut launch = MachineLaunchConfig::new(SystemId::Msx, Some(rom_path.clone()));
        launch.bios_slots = vec![(String::from("main"), bios_path.clone())];
        launch.profile = Some(String::from("msx2plus"));
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        let mut cheats = CheatEngine::new();
        cheats
            .parse_and_add(SystemId::Msx, "FreezeC010", "0010:8:77")
            .unwrap();
        let args = base_args(None, None, None, None, None, Some(3), vec![]);
        wasmulator_cli::run::run_machine(&mut *m, &args, &cheats).unwrap();
        let mut out = [0u8; 2];
        m.inspector().unwrap().read_memory(0, 0x0010, &mut out);
        assert_eq!(out, [0x77, 0x77], "CheatEngine RAM write observed by Z80");
    }

    // 5. `bench --system msx` JSON schema & throughput check
    let bench = execute_bench(
        &BenchArgs {
            system: String::from("msx"),
            media: Some(rom_path.clone()),
            cart_b: None,
            floppy_a: None,
            floppy_b: None,
            cassette: None,
            bios: vec![format!("main={}", bios_path.display())],
            profile: Some(String::from("msx2plus")),
            region: Some(String::from("ntsc")),
            mapper: None,
            msx_audio: false,
            moonsound: false,
            frames: 30,
            warmup: 5,
            json_out: Some(bench_json.clone()),
        },
        &factory,
    )
    .unwrap();
    assert_eq!(bench.system, "msx");
    assert_eq!(bench.frames, 30);
    assert!(bench.fps > 0.0);
    assert!(bench.realtime_multiplier > 0.0);
    let json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&bench_json).unwrap()).unwrap();
    assert_eq!(json.get("system").and_then(|v| v.as_str()), Some("msx"));
    assert!(json.get("fps").and_then(|v| v.as_f64()).is_some());
    assert!(json.get("p95_frame_ms").and_then(|v| v.as_f64()).is_some());
    assert!(json.get("p99_frame_ms").and_then(|v| v.as_f64()).is_some());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn msx_e2e_writable_dsk_persistence_and_multi_slot_media() {
    let tmp = temp_test_dir("dsk-multislot");
    let bios_path = tmp.join("wd2793_bios.rom");
    let dsk_a_path = tmp.join("drive_a.dsk");
    let dsk_b_path = tmp.join("drive_b.dsk");
    let cart_b_path = tmp.join("cart_b.rom");
    let cas_path = tmp.join("tape.cas");

    fs::write(&bios_path, build_wd2793_writer_bios()).unwrap();
    fs::write(&dsk_a_path, make_720k_dsk(b"CLIDSKOK")).unwrap();
    fs::write(&dsk_b_path, make_720k_dsk(b"DRIVEBOK")).unwrap();
    fs::write(&cart_b_path, build_synthetic_msx_cart_rom(0x06, 0x80)).unwrap();

    let mut cas = Vec::new();
    cas.extend_from_slice(&CAS_HEADER);
    cas.extend_from_slice(&[0xD0; 10]);
    cas.extend_from_slice(b"CLICAS");
    cas.extend_from_slice(&CAS_HEADER);
    cas.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    fs::write(&cas_path, &cas).unwrap();

    let factory = DefaultMachineFactory;

    // 1. Mount writable `--floppy-a` alongside `--cart-b`, `--floppy-b`, `--cassette` (no `--media`)
    let rep = execute_run(
        &RunArgs {
            system: String::from("msx"),
            media: None,
            cart_b: Some(cart_b_path.clone()),
            floppy_a: Some(dsk_a_path.clone()),
            floppy_b: Some(dsk_b_path.clone()),
            cassette: Some(cas_path.clone()),
            bios: vec![format!("main={}", bios_path.display())],
            profile: Some(String::from("msx2plus")),
            region: Some(String::from("ntsc")),
            mapper: None,
            msx_audio: false,
            moonsound: false,
            frames: Some(10),
            movie: None,
            record_movie: None,
            dump_frame: None,
            dump_audio: None,
            dump_trace: None,
            cheats: vec![],
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.frames_executed, 10);

    // Verify sector 2 (bytes 512..1024) was written & flushed back to `drive_a.dsk` on disk!
    let persisted = fs::read(&dsk_a_path).unwrap();
    assert_eq!(persisted.len(), 720 * 1024);
    assert!(
        persisted[512..1024].iter().all(|&b| b == 0x5A),
        "writable .dsk sector 2 writes must persist to disk via flush_persistent_storage()"
    );

    // 2. Verify `--media foo.dsk` routes cleanly to Floppy A (slot 2) and persists writes!
    let dsk_media_path = tmp.join("direct_media.dsk");
    fs::write(&dsk_media_path, make_720k_dsk(b"DIRECTOK")).unwrap();
    execute_run(
        &RunArgs {
            system: String::from("msx"),
            media: Some(dsk_media_path.clone()),
            cart_b: None,
            floppy_a: None,
            floppy_b: None,
            cassette: None,
            bios: vec![format!("main={}", bios_path.display())],
            profile: Some(String::from("msx2plus")),
            region: Some(String::from("ntsc")),
            mapper: None,
            msx_audio: false,
            moonsound: false,
            frames: Some(10),
            movie: None,
            record_movie: None,
            dump_frame: None,
            dump_audio: None,
            dump_trace: None,
            cheats: vec![],
        },
        &factory,
    )
    .unwrap();
    let persisted_direct = fs::read(&dsk_media_path).unwrap();
    assert!(persisted_direct[512..1024].iter().all(|&b| b == 0x5A));

    // 3. Verify `--media tape.cas` routes cleanly to Cassette (slot 4) and BIOS-only boot works!
    let simple_bios = tmp.join("simple_bios.rom");
    fs::write(&simple_bios, build_cart_trampoline_bios()).unwrap();
    execute_run(
        &RunArgs {
            system: String::from("msx"),
            media: Some(cas_path),
            cart_b: None,
            floppy_a: None,
            floppy_b: None,
            cassette: None,
            bios: vec![format!("main={}", simple_bios.display())],
            profile: Some(String::from("msx2")),
            region: Some(String::from("pal")),
            mapper: None,
            msx_audio: false,
            moonsound: false,
            frames: Some(3),
            movie: None,
            record_movie: None,
            dump_frame: None,
            dump_audio: None,
            dump_trace: None,
            cheats: vec![],
        },
        &factory,
    )
    .unwrap();

    // 4. Verify all 10 MSX firmware slots mount cleanly through `--bios slot=path`
    let f16 = tmp.join("fw16k.rom");
    let f128 = tmp.join("fw128k.rom");
    let wave = tmp.join("wave.bin");
    fs::write(&f16, vec![0xAAu8; 16 * 1024]).unwrap();
    fs::write(&f128, vec![0xBBu8; 128 * 1024]).unwrap();
    fs::write(&wave, vec![0x00u8; 4096]).unwrap();
    execute_run(
        &RunArgs {
            system: String::from("msx"),
            media: None,
            cart_b: None,
            floppy_a: None,
            floppy_b: None,
            cassette: None,
            bios: vec![
                format!("cbios_main={}", simple_bios.display()),
                format!("cbios_logo={}", f16.display()),
                format!("cbios_sub={}", f16.display()),
                format!("main={}", simple_bios.display()),
                format!("sub={}", f16.display()),
                format!("disk={}", f16.display()),
                format!("fmpac={}", f16.display()),
                format!("kanji={}", f128.display()),
                format!("hangul={}", f128.display()),
                format!("opl4_wavebank={}", wave.display()),
            ],
            profile: Some(String::from("korean-msx2plus")),
            region: Some(String::from("ntsc")),
            mapper: None,
            msx_audio: false,
            moonsound: false,
            frames: Some(2),
            movie: None,
            record_movie: None,
            dump_frame: None,
            dump_audio: None,
            dump_trace: None,
            cheats: vec![],
        },
        &factory,
    )
    .unwrap();

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn msx_e2e_gdb_z80_and_tui_panels_dynamic_resolutions() {
    let tmp = temp_test_dir("gdb-tui");
    let bios_path = tmp.join("bios.rom");
    let rom_256 = tmp.join("scr5_256x212.rom");
    let rom_512 = tmp.join("scr7_512x212.rom");
    let rom_512i = tmp.join("scr7_512x424.rom");

    fs::write(&bios_path, build_cart_trampoline_bios()).unwrap();
    // Screen 5 (256x212): R#0 = 0x06, R#9 = 0x80
    fs::write(&rom_256, build_synthetic_msx_cart_rom(0x06, 0x80)).unwrap();
    // Screen 7 (512x212): R#0 = 0x0A, R#9 = 0x80
    fs::write(&rom_512, build_synthetic_msx_cart_rom(0x0A, 0x80)).unwrap();
    // Screen 7 Interlaced (512x424): R#0 = 0x0A, R#9 = 0x88 (IL=1, LN=1)
    fs::write(&rom_512i, build_synthetic_msx_cart_rom(0x0A, 0x88)).unwrap();

    let factory = DefaultMachineFactory;

    // 1. Real MSX GDB RSP wire session over `serve_gdb_io`
    {
        let mut launch = MachineLaunchConfig::new(SystemId::Msx, Some(rom_256.clone()));
        launch.bios_slots = vec![(String::from("main"), bios_path.clone())];
        launch.profile = Some(String::from("msx2plus"));
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();

        let mut wire = Vec::new();
        for cmd in [
            "?",
            "qSupported",
            "qXfer:features:read:target.xml:0,1000",
            "g",
            "m0,4",
            "Z0,4010,1",
            "c",
            "p5",
            "z0,4010,1",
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
        assert_eq!(replies.len(), 11);
        assert_eq!(replies[0], "S05");
        assert!(replies[2].contains("<architecture>z80</architecture>"));
        assert_eq!(replies[3].len(), 62); // 31 bytes of Z80 regs
        assert_eq!(replies[5], "OK");
        assert_eq!(replies[6], "S05"); // Hit breakpoint at cart entry $4010
        assert_eq!(replies[7], "1040"); // PC == 0x4010 LE
        assert_eq!(replies[10], "OK");
    }

    // 2. Full TUI headless state, 4 panels, Z80 regs, SLOTS/VRAM regions, SaveState/Rewind,
    //    MSX Keyboard Capture + Layout cycling + Gamepad, and dynamic 256x212 / 512x212 / 512x424
    for (rom, expected_dims) in [
        (&rom_256, (256u16, 212u16)),
        (&rom_512, (512u16, 212u16)),
        (&rom_512i, (512u16, 424u16)),
    ] {
        let mut launch = MachineLaunchConfig::new(SystemId::Msx, Some(rom.clone()));
        launch.bios_slots = vec![(String::from("main"), bios_path.clone())];
        launch.profile = Some(String::from("msx2plus"));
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
        assert!(app.has_keyboard);

        // Step 3 frames so VDP finishes setup and renders active mode
        for _ in 0..3 {
            app.step_frame().unwrap();
        }
        let meta = app.framebuffer.meta(0).unwrap();
        assert_eq!((meta.width, meta.height), expected_dims);

        // Verify Kitty and Sixel encoders handle dynamic MSX framebuffer cleanly
        let raw = app.framebuffer.presented_pixels(0).unwrap();
        let kitty = encode_kitty_rgba(raw, meta.width as u32, meta.height as u32, 60, 20, true);
        assert!(kitty.starts_with("\x1b_Ga=T,f=32,"));
        let sixel = encode_sixel_rgba(raw, meta.width as u32, meta.height as u32);
        assert!(sixel.starts_with("\x1bP0;1;0q"));

        // Render all 4 panels into Ratatui TestBackend
        let mut terminal = Terminal::new(TestBackend::new(140, 44)).unwrap();
        terminal
            .draw(|f| {
                let ui_meta = draw_tui(f, &app);
                assert!(ui_meta.viewport_inner.is_some());
            })
            .unwrap();
        let buf = terminal.backend().buffer();
        let mut screen = String::new();
        for y in 0..44 {
            for x in 0..140 {
                screen.push_str(buf.cell((x, y)).unwrap().symbol());
            }
            screen.push('\n');
        }

        // Verify Z80 registers, Slot/Page map, VDP panel, resolution label, and HalfBlock viewport
        for token in [
            "AF:",
            "BC:",
            "DE:",
            "HL:",
            "IX:",
            "IY:",
            "SP:",
            "PC:",
            "I:",
            "R:",
            "IM:",
            "IFF1:",
            "IFF2:",
            "WZ:",
            "Slots: P0=S",
            "[4] VDP / VRAM",
        ] {
            assert!(screen.contains(token), "TUI screen missing '{token}'");
        }
        assert!(screen.contains(&format!("{}x{}", expected_dims.0, expected_dims.1)));
        assert!(screen.contains('▀'));

        // Cycle memory region (`v`) to SLOTS and VRAM
        app.handle_key(KeyEvent::from(KeyCode::Char('v'))).unwrap();
        assert_eq!(
            app.inspector_cache.regions[app.selected_region_idx].name,
            "SLOTS"
        );
        app.handle_key(KeyEvent::from(KeyCode::Char('v'))).unwrap();
        assert_eq!(
            app.inspector_cache.regions[app.selected_region_idx].name,
            "VRAM"
        );

        // Breakpoint toggle (`b`), SaveState (`F5`), Rewind (`r`), LoadState (`F9`)
        app.handle_key(KeyEvent::from(KeyCode::Char('b'))).unwrap();
        assert_eq!(app.inspector_cache.breakpoints.len(), 1);
        app.handle_key(KeyEvent::from(KeyCode::F(5))).unwrap();
        assert!(app.save_slots[0].is_some());
        app.step_frame().unwrap();
        let f_before = app.total_frames;
        app.handle_key(KeyEvent::from(KeyCode::Char('r'))).unwrap();
        assert_eq!(app.total_frames, f_before - 1);
        app.handle_key(KeyEvent::from(KeyCode::F(9))).unwrap();
        assert!(app.status_message.contains("Loaded state"));

        // MSX Keyboard Capture (`F6`) + Layout cycling (`F11`) + matrix routing
        app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
        assert_eq!(app.keyboard_layout, KeyboardLayout::Jis);
        app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
        assert_eq!(app.keyboard_layout, KeyboardLayout::Korean2Bulsik);
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(app.keyboard_capture);
        app.handle_key(KeyEvent::new(KeyCode::Char('A'), KeyModifiers::SHIFT))
            .unwrap();
        app.step_frame().unwrap();
        let (a_r, a_c) = MsxKey::A.matrix_position(KeyboardLayout::Korean2Bulsik);
        let (s_r, s_c) = MsxKey::Shift.matrix_position(KeyboardLayout::Korean2Bulsik);
        assert!(app.current_input.matrix_key_pressed(a_r, a_c));
        assert!(app.current_input.matrix_key_pressed(s_r, s_c));
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(!app.keyboard_capture);
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn msx_e2e_real_cbios_test_suite_and_determinism() {
    let cbios = repo_root().join("local/test-suites/msx/cbios/cbios_main_msx2+.rom");
    let diag = repo_root().join("local/test-suites/msx/msx-diagnostics-v2/msxdiag.rom");
    if !cbios.is_file() || !diag.is_file() {
        return;
    }

    let manifest = repo_root().join("tests/suites/msx.toml");
    let factory = DefaultMachineFactory;
    let report = execute_test_suite(
        &TestSuiteArgs {
            manifest,
            filter: None,
            skip_determinism: false,
            json_out: None,
        },
        &factory,
    )
    .unwrap();

    // 2 determinism invariants + 6 profile cases = 8 required cases
    assert_eq!(report.total_cases, 8);
    assert!(
        report.all_required_passed(),
        "MSX suite failed: {:?}",
        report.outcomes
    );
}

#[test]
fn msx_e2e_cli_mapper_override_and_expansion_audio_flags() {
    use wasmulator_msx::megarom::MapperKind;
    use wasmulator_msx::MsxMachine;

    let tmp = temp_test_dir("mapper-audio-flags");

    // Synthetic BIOS that probes Y8950 status ($C0 -> $C000) and OPL4 status ($C4 -> $C001),
    // then halts cleanly.
    let mut asm = Z80Asm::new();
    asm.di();
    asm.ld_a(0xC0); // Page 3 = Slot 3 (RAM)
    asm.out_n_a(0xA8);
    asm.in_a_n(0xC0);
    asm.ld_mem_a(0xC000);
    asm.in_a_n(0xC4);
    asm.ld_mem_a(0xC001);
    asm.halt();
    let bios_path = tmp.join("probe_audio_bios.rom");
    fs::write(&bios_path, asm.into_bios_32k()).unwrap();

    // 64 KiB ROM with "AB" header at +0x0000 (auto-detect would choose Plain/Linear).
    let mut rom = vec![0u8; 64 * 1024];
    rom[0] = b'A';
    rom[1] = b'B';
    let rom_path = tmp.join("override_test.rom");
    fs::write(&rom_path, &rom).unwrap();

    let factory = DefaultMachineFactory;

    // 1. Without --msx-audio / --moonsound, ports $C0 and $C4 read 0xFF (absent).
    {
        let mut launch = MachineLaunchConfig::new(SystemId::Msx, Some(rom_path.clone()));
        launch.bios_slots = vec![(String::from("main"), bios_path.clone())];
        launch.profile = Some(String::from("msx2plus"));
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        let args = RunArgs {
            system: String::from("msx"),
            media: Some(rom_path.clone()),
            cart_b: None,
            floppy_a: None,
            floppy_b: None,
            cassette: None,
            bios: vec![],
            profile: Some(String::from("msx2plus")),
            mapper: None,
            msx_audio: false,
            moonsound: false,
            frames: Some(2),
            movie: None,
            record_movie: None,
            dump_frame: None,
            dump_audio: None,
            dump_trace: None,
            cheats: vec![],
            region: None,
        };
        wasmulator_cli::run::run_machine(&mut *m, &args, &CheatEngine::new()).unwrap();
        let mut out = [0u8; 2];
        m.inspector().unwrap().read_memory(0, 0x0000, &mut out);
        assert_eq!(out, [0xFF, 0xFF], "Y8950 & OPL4 must be absent by default");
    }

    // 2. With --mapper ascii8 --msx-audio --moonsound, mapper is forced to Ascii8 and both
    //    Y8950 ($C0) and OPL4 ($C4) respond active (!= 0xFF) without needing a wavebank ROM.
    {
        let mut launch = MachineLaunchConfig::new(SystemId::Msx, Some(rom_path.clone()));
        launch.bios_slots = vec![(String::from("main"), bios_path.clone())];
        launch.profile = Some(String::from("msx2plus"));
        launch.mapper = Some(String::from("ascii8"));
        launch.msx_audio = true;
        launch.moonsound = true;
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        {
            let msx = m.as_any().downcast_ref::<MsxMachine>().unwrap();
            assert_eq!(
                msx.bus().slots.cartridge_a().unwrap().mapper(),
                MapperKind::Ascii8
            );
            assert!(msx.config().enable_msx_audio);
            assert!(msx.config().enable_moonsound);
        }
        let args = RunArgs {
            system: String::from("msx"),
            media: Some(rom_path.clone()),
            cart_b: None,
            floppy_a: None,
            floppy_b: None,
            cassette: None,
            bios: vec![],
            profile: Some(String::from("msx2plus")),
            mapper: Some(String::from("ascii8")),
            msx_audio: true,
            moonsound: true,
            frames: Some(2),
            movie: None,
            record_movie: None,
            dump_frame: None,
            dump_audio: None,
            dump_trace: None,
            cheats: vec![],
            region: None,
        };
        wasmulator_cli::run::run_machine(&mut *m, &args, &CheatEngine::new()).unwrap();
        let mut out = [0u8; 2];
        m.inspector().unwrap().read_memory(0, 0x0000, &mut out);
        assert_ne!(out[0], 0xFF, "Y8950 port $C0 must respond with --msx-audio");
        assert_ne!(
            out[1], 0xFF,
            "OPL4 port $C4 must respond with --moonsound (FM+SRAM without wavebank)"
        );
    }

    // 3. Invalid --mapper fails cleanly with valid slug list.
    let err = execute_run(
        &RunArgs {
            system: String::from("msx"),
            media: Some(rom_path),
            cart_b: None,
            floppy_a: None,
            floppy_b: None,
            cassette: None,
            bios: vec![format!("main={}", bios_path.display())],
            profile: Some(String::from("msx2plus")),
            mapper: Some(String::from("invalid_mapper")),
            msx_audio: false,
            moonsound: false,
            frames: Some(1),
            movie: None,
            record_movie: None,
            dump_frame: None,
            dump_audio: None,
            dump_trace: None,
            cheats: vec![],
            region: None,
        },
        &factory,
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("unknown MSX mapper"));
    assert!(msg.contains("ascii8"));
    assert!(msg.contains("konamiscc"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn msx_e2e_tui_korean_profile_space_floppy_hotswap_and_cassette_controls() {
    use wasmulator_msx::MsxMachine;

    let tmp = temp_test_dir("tui-msx-ux");
    let bios_path = tmp.join("bios.rom");
    let rom_path = tmp.join("scr5.rom");
    let dsk_a1 = tmp.join("disk_a1.dsk");
    let dsk_a2 = tmp.join("disk_a2.dsk");
    let dsk_b1 = tmp.join("disk_b1.dsk");
    let cas_path = tmp.join("multi.cas");

    fs::write(&bios_path, build_cart_trampoline_bios()).unwrap();
    fs::write(&rom_path, build_synthetic_msx_cart_rom(0x06, 0x80)).unwrap();
    fs::write(&dsk_a1, make_720k_dsk(b"DISKA_1")).unwrap();
    fs::write(&dsk_a2, make_720k_dsk(b"DISKA_2")).unwrap();
    fs::write(&dsk_b1, make_720k_dsk(b"DISKB_1")).unwrap();

    let mut cas = Vec::new();
    cas.extend_from_slice(&CAS_HEADER);
    cas.extend_from_slice(&[0xD0; 10]);
    cas.extend_from_slice(b"DEMO1 ");
    cas.extend_from_slice(&CAS_HEADER);
    cas.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    fs::write(&cas_path, &cas).unwrap();

    let factory = DefaultMachineFactory;
    let mut launch = MachineLaunchConfig::new(SystemId::Msx, Some(rom_path.clone()));
    launch.bios_slots = vec![(String::from("main"), bios_path.clone())];
    launch.extra_media_slots = vec![(2, dsk_a1.clone()), (4, cas_path.clone())];
    launch.profile = Some(String::from("korean-msx2"));
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    let mut app = TuiApp::new(
        m,
        String::from("scr5.rom"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();

    // TUI-4: korean-msx2 initializes automatically to Korean2Bulsik.
    assert_eq!(app.keyboard_layout, KeyboardLayout::Korean2Bulsik);

    for _ in 0..4 {
        app.step_frame().unwrap();
    }
    let counter_before_swap = {
        let mut b = [0u8; 1];
        app.machine
            .inspector()
            .unwrap()
            .read_memory(0, 0x0000, &mut b);
        b[0]
    };
    assert!(counter_before_swap > 0);

    // TUI-1: Space passes through to MSX Space (no pause); `p` toggles pause.
    app.handle_key(KeyEvent::from(KeyCode::Char(' '))).unwrap();
    assert!(app.running);
    app.step_frame().unwrap();
    let (sp_r, sp_c) = MsxKey::Space.matrix_position(KeyboardLayout::Korean2Bulsik);
    assert!(app.current_input.matrix_key_pressed(sp_r, sp_c));
    app.handle_key(KeyEvent::from(KeyCode::Char('p'))).unwrap();
    assert!(!app.running);
    app.handle_key(KeyEvent::from(KeyCode::Char('p'))).unwrap();
    assert!(app.running);

    // TUI-2: Runtime Floppy A hot-swap (`F8`) and Floppy B hot-swap (`Shift+F8`) preserve RAM (no reset!).
    let frames_before_swap = app.total_frames;
    app.handle_key(KeyEvent::from(KeyCode::F(8))).unwrap();
    for ch in dsk_a2.to_str().unwrap().chars() {
        app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
    }
    app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
    assert!(app.status_message.contains("Swapped Floppy A"));

    app.handle_key(KeyEvent::new(KeyCode::F(8), KeyModifiers::SHIFT))
        .unwrap();
    for ch in dsk_b1.to_str().unwrap().chars() {
        app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
    }
    app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
    assert!(app.status_message.contains("Swapped Floppy B"));

    let counter_after_swap = {
        let mut b = [0u8; 1];
        app.machine
            .inspector()
            .unwrap()
            .read_memory(0, 0x0000, &mut b);
        b[0]
    };
    assert_eq!(app.total_frames, frames_before_swap);
    assert!(
        counter_after_swap >= counter_before_swap,
        "Floppy hot-swap must NOT reset guest RAM or CPU"
    );
    {
        let msx = app.machine.as_any().downcast_ref::<MsxMachine>().unwrap();
        assert!(msx.bus().fdc.is_disk_mounted(0));
        assert!(msx.bus().fdc.is_disk_mounted(1));
    }

    // TUI-2: Cassette Fast-Forward (`Ctrl+F`) & Rewind (`Ctrl+R`)
    app.handle_key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL))
        .unwrap();
    {
        let msx = app.machine.as_any().downcast_ref::<MsxMachine>().unwrap();
        assert_eq!(msx.bus().cassette.current_block_index(), 1);
    }
    app.handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL))
        .unwrap();
    {
        let msx = app.machine.as_any().downcast_ref::<MsxMachine>().unwrap();
        assert_eq!(msx.bus().cassette.current_block_index(), 0);
    }

    // TUI-3 & TUI-5: Enter capture mode, toggle Hangul via F12, switch to JIS, and type '"' & ':'.
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
    app.step_frame().unwrap();
    let (h_r, h_c) = MsxKey::CodeKanaHangul.matrix_position(KeyboardLayout::Korean2Bulsik);
    assert!(app.current_input.matrix_key_pressed(h_r, h_c));

    // Cycle Korean2Bulsik -> Intl -> JIS via F11 twice.
    app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
    app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
    assert_eq!(app.keyboard_layout, KeyboardLayout::Jis);

    for _ in 0..8 {
        app.step_frame().unwrap();
    }
    app.handle_key(KeyEvent::new(KeyCode::Char('"'), KeyModifiers::SHIFT))
        .unwrap();
    app.step_frame().unwrap();
    let (d2_r, d2_c) = MsxKey::Digit2.matrix_position(KeyboardLayout::Jis);
    let (sh_r, sh_c) = MsxKey::Shift.matrix_position(KeyboardLayout::Jis);
    assert!(app.current_input.matrix_key_pressed(d2_r, d2_c));
    assert!(app.current_input.matrix_key_pressed(sh_r, sh_c));

    let _ = fs::remove_dir_all(&tmp);
}
