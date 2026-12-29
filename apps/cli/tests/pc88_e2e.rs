// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-pc88` core
//! (headless `run`, 640x400 PNG, 48 kHz WAV, Z80 trace JSONL, `bench`, `compare`, `movie` WMOV v2,
//! writable `.d88` dirty-flush persistence, multi-slot drives/cassette, Raw RAM cheats, profiles
//! `mk2sr` vs `ma`, boot modes, 200-line scanlines, BYO firmware slots, Dual-Z80 GDB RSP + REPL,
//! SaveState/Rewind determinism, and Full Terminal TUI).

#![cfg(feature = "sys-pc88")]

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_cli::bench::execute_bench;
use wasmulator_cli::cli::{BenchArgs, MovieAction, RunArgs};
use wasmulator_cli::compare::{
    compare_audio, compare_frames, compare_traces, parse_trace_text, AudioCompareConfig,
    FrameCompareConfig, TraceCompareConfig,
};
use wasmulator_cli::factory::{
    mount_launch_assets, DefaultMachineFactory, MachineFactory, MachineLaunchConfig,
};
use wasmulator_cli::gdb::{frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, run_machine};
use wasmulator_cli::test_suite::run_determinism_checks;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{
    button_bits, pointer_flags, InputFrame, KeyboardLayout, Machine, MemoryBlockStorage, SystemId,
};
use wasmulator_pc88::sub_cpu::ppi_bits;
use wasmulator_pc88::{
    build_synthetic_smoke_d88, build_t88_image, smoke_addrs, HleSubDiskBios, Pc88BootMode,
    Pc88Machine, Pc88Profile,
};
use wasmulator_runtime_common::{CheatEngine, WmovMovie};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("wasmulator-pc88-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Minimal clean-room Z80 assembler for self-contained PC-8801 CLI E2E disk/BIOS tests.
struct Z80Asm {
    org: u16,
    code: Vec<u8>,
}

impl Z80Asm {
    fn new(org: u16) -> Self {
        Self {
            org,
            code: Vec::new(),
        }
    }

    fn pc(&self) -> u16 {
        self.org.wrapping_add(self.code.len() as u16)
    }

    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    fn di(&mut self) {
        self.emit(&[0xF3]);
    }
    fn halt(&mut self) {
        self.emit(&[0x76]);
    }
    fn ret(&mut self) {
        self.emit(&[0xC9]);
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
    fn ld_sp(&mut self, nn: u16) {
        self.emit(&[0x31, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_mem_a(&mut self, nn: u16) {
        self.emit(&[0x32, nn as u8, (nn >> 8) as u8]);
    }
    fn ld_a_mem(&mut self, nn: u16) {
        self.emit(&[0x3A, nn as u8, (nn >> 8) as u8]);
    }
    fn and_n(&mut self, n: u8) {
        self.emit(&[0xE6, n]);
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
    fn jp_z(&mut self, nn: u16) {
        self.emit(&[0xCA, nn as u8, (nn >> 8) as u8]);
    }
    fn jp_nz(&mut self, nn: u16) {
        self.emit(&[0xC2, nn as u8, (nn >> 8) as u8]);
    }
    fn call(&mut self, nn: u16) {
        self.emit(&[0xCD, nn as u8, (nn >> 8) as u8]);
    }
    fn djnz_to(&mut self, target: u16) {
        let next = self.pc().wrapping_add(2);
        let rel = (target.wrapping_sub(next) as i16) as i8;
        self.emit(&[0x10, rel as u8]);
    }
    fn out_const(&mut self, port: u8, val: u8) {
        self.ld_a(val);
        self.out_n_a(port);
    }
}

/// Builds a clean-room `.d88` IPL disk image whose Track 0 Sector 1 (`$C000`) executes a real
/// `i8255` PPI (`$FC..=$FF`) command `0x01` (Write Data) writing 256 bytes of `fill_byte` into
/// Track 0 Sector 5 of Drive 0, then stores `0x99` at Main RAM `$B0F0` and halts.
fn build_d88_sector5_writer_disk(fill_byte: u8) -> Vec<u8> {
    let mut s1 = Z80Asm::new(0xC000);
    s1.di();
    s1.ld_sp(0xBFE0);
    s1.out_const(0xFF, 0x91); // Authentic PC-8801 i8255 Mode 0 ($91)

    let jp_patch = s1.code.len() + 1;
    s1.jp(0x0000);

    // Helper: ppi_send_cmd (A = cmd, authentic ATN $0F -> RFD -> $0E -> $FD -> DAV $09/$08)
    let fn_send_cmd = s1.pc();
    s1.push_af();
    s1.out_const(0xFF, 0x0F); // ATN = 1
    let w_rfd1 = s1.pc();
    s1.in_a_n(0xFE);
    s1.and_n(ppi_bits::IN_RFD);
    s1.jp_z(w_rfd1);
    s1.out_const(0xFF, 0x0E); // ATN = 0
    s1.pop_af();

    // Helper: ppi_send_data (A = byte, Port B $FD, DAV $09/$08)
    let fn_send_data = s1.pc();
    s1.push_af();
    let w_rfd2 = s1.pc();
    s1.in_a_n(0xFE);
    s1.and_n(ppi_bits::IN_RFD);
    s1.jp_z(w_rfd2);
    s1.pop_af();
    s1.out_n_a(0xFD); // Port B ($FD)
    s1.out_const(0xFF, 0x09); // DAV = 1
    let w_dac2 = s1.pc();
    s1.in_a_n(0xFE);
    s1.and_n(ppi_bits::IN_DAC);
    s1.jp_z(w_dac2);
    s1.out_const(0xFF, 0x08); // DAV = 0
    let w_dac2_lo = s1.pc();
    s1.in_a_n(0xFE);
    s1.and_n(ppi_bits::IN_DAC);
    s1.jp_nz(w_dac2_lo);
    s1.ret();

    let body = s1.pc();
    s1.code[jp_patch..jp_patch + 2].copy_from_slice(&body.to_le_bytes());

    // Command 0x01 (Write Data): 1 sector, Drive 0, Track 0, Sector 5
    s1.ld_a(0x01);
    s1.call(fn_send_cmd);
    s1.ld_a(1);
    s1.call(fn_send_data);
    s1.ld_a(0);
    s1.call(fn_send_data);
    s1.ld_a(0);
    s1.call(fn_send_data);
    s1.ld_a(5);
    s1.call(fn_send_data);

    // Stream 256 bytes of `fill_byte` (`B = 0` loops 256 times via DJNZ)
    s1.ld_b(0);
    let wr_loop = s1.pc();
    s1.ld_a(fill_byte);
    s1.call(fn_send_data);
    s1.djnz_to(wr_loop);

    s1.ld_a(0x99);
    s1.ld_mem_a(0xB0F0);
    let done = s1.pc();
    s1.halt();
    s1.jp(done);

    assert!(s1.code.len() <= 256);
    s1.code.resize(256, 0x00);

    // Mount a fresh smoke `.d88`, overwrite Track 0 Sector 1 with our IPL writer, and export.
    let mut pc88 = Pc88Machine::new();
    pc88.mount_media(
        0,
        Box::new(MemoryBlockStorage::new_writable(build_synthetic_smoke_d88())),
    )
    .unwrap();
    let st = HleSubDiskBios::fdc_write_sectors(&mut pc88.bus_mut().sub.fdc, 0, 0, 1, 1, &s1.code);
    assert_eq!(st, 0);
    pc88.export_media_bytes(0)
}

#[test]
fn pc88_e2e_run_png_wav_trace_compare_and_bench() {
    let tmp = temp_test_dir("run-cmp-bench");
    let factory = DefaultMachineFactory;

    let png_a = tmp.join("frame_a.png");
    let png_b = tmp.join("frame_b.png");
    let wav_a = tmp.join("audio_a.wav");
    let wav_b = tmp.join("audio_b.wav");
    let trace_a = tmp.join("trace_a.jsonl");
    let trace_b = tmp.join("trace_b.jsonl");
    let bench_json = tmp.join("bench.json");
    let smoke_path = tmp.join("smoke.d88");
    fs::write(&smoke_path, build_synthetic_smoke_d88()).unwrap();

    // 1. Two independent runs with synthetic smoke `.d88`
    let make_args =
        |png: Option<PathBuf>, wav: Option<PathBuf>, trace: Option<PathBuf>, frames: u64| RunArgs {
            system: Some(String::from("pc88")),
            media: vec![smoke_path.display().to_string()],
            profile: Some(String::from("pc8801ma")),
            pc88_mode: Some(String::from("v2")),
            frames: Some(frames),
            dump_frame: png,
            dump_audio: wav,
            dump_trace: trace,
            ..Default::default()
        };

    let rep_a = execute_run(
        &make_args(Some(png_a.clone()), Some(wav_a.clone()), None, 10),
        &factory,
    )
    .unwrap();
    let rep_b = execute_run(
        &make_args(Some(png_b.clone()), Some(wav_b.clone()), None, 10),
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a.system, SystemId::Pc88);
    assert_eq!(rep_a.frames_executed, 10);
    assert_eq!(rep_a.final_frame_hash, rep_b.final_frame_hash);
    assert!(rep_a.audio_frames_captured >= 10 * 800);

    // Verify 640x400 non-blank PNG and 2D exact frame oracle comparison
    let img_a = read_rgba_png(&png_a).unwrap();
    let img_b = read_rgba_png(&png_b).unwrap();
    assert_eq!((img_a.width, img_a.height), (640, 400));
    let first_px = &img_a.pixels[0..4];
    assert!(
        img_a.pixels.chunks_exact(4).any(|px| px != first_px),
        "PC-88 640x400 smoke PNG must be non-blank with multiple colors"
    );
    let frame_cmp = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(frame_cmp.passed, "{}", frame_cmp.summary);
    assert!(frame_cmp.exact_match);

    // Verify 48 kHz stereo WAV audio is audible and passes audio oracle comparison
    let aud_a = read_wav(&wav_a).unwrap();
    let aud_b = read_wav(&wav_b).unwrap();
    assert_eq!(aud_a.sample_rate_hz, 48_000);
    assert_eq!(aud_a.channels, 2);
    let peak = aud_a
        .samples
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(peak > 0.02, "PC-88 OPN/OPNA WAV dump must be audible");
    let aud_cmp = compare_audio(&aud_a, &aud_b, &AudioCompareConfig::default()).unwrap();
    assert!(aud_cmp.passed, "{}", aud_cmp.summary);

    // 2. Z80 CPU trace JSONL dump & trace oracle comparison
    let tr_a = execute_run(&make_args(None, None, Some(trace_a.clone()), 2), &factory).unwrap();
    let tr_b = execute_run(&make_args(None, None, Some(trace_b.clone()), 2), &factory).unwrap();
    assert!(tr_a.trace_records_written > 50);
    assert_eq!(tr_a.trace_records_written, tr_b.trace_records_written);
    let text_a = fs::read_to_string(&trace_a).unwrap();
    assert!(text_a.contains("\"af\":\"0x"));
    assert!(text_a.contains("\"ix\":\"0x"));
    assert!(text_a.contains("\"wz\":\"0x"));
    let parsed_a = parse_trace_text(&text_a).unwrap();
    let parsed_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let trace_cmp = compare_traces(&parsed_a, &parsed_b, &TraceCompareConfig::default());
    assert!(trace_cmp.passed, "{}", trace_cmp.summary);

    // 3. `bench --system pc88` JSON output schema & synthetic smoke fallback
    let bench = execute_bench(
        &BenchArgs {
            system: Some(String::from("pc88")),
            profile: Some(String::from("mk2sr")),
            frames: 30,
            warmup: 5,
            json_out: Some(bench_json.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(bench.system, "pc88");
    assert_eq!(bench.media, "pc88-synthetic-smoke.d88");
    assert_eq!(bench.frames, 30);
    assert!(bench.fps > 0.0);
    assert!(bench.realtime_multiplier > 0.0);
    assert_ne!(bench.final_frame_hash, "0000000000000000");

    let json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&bench_json).unwrap()).unwrap();
    assert_eq!(json.get("system").and_then(|v| v.as_str()), Some("pc88"));
    assert!(json.get("fps").and_then(|v| v.as_f64()).is_some());
    assert!(json
        .get("realtime_multiplier")
        .and_then(|v| v.as_f64())
        .is_some());
    assert!(json.get("p95_frame_ms").and_then(|v| v.as_f64()).is_some());
    assert!(json.get("p99_frame_ms").and_then(|v| v.as_f64()).is_some());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pc88_e2e_movie_roundtrip_inputs_and_determinism() {
    let tmp = temp_test_dir("movie-det");
    let wmov_in = tmp.join("pc88.wmov");
    let jsonl_mid = tmp.join("pc88.wmov.jsonl");
    let wmov_out = tmp.join("pc88_rt.wmov");

    // 1. Construct WMOV v2 movie exercising 12x8 keyboard matrix + OPN joypad + bus mouse
    let mut movie = WmovMovie::new(SystemId::Pc88, [0x88u8; 32]);
    movie.push_run(4, InputFrame::neutral());

    let mut active = InputFrame::neutral();
    active.set_matrix_key(2, 1, true); // Row 2 Col 1 = 'A'
    active.set_matrix_key(9, 6, true); // Row 9 Col 6 = SPACE
    active.pad_buttons[0] = button_bits::UP | button_bits::A | button_bits::B;
    movie.push_run(8, active);

    let mut mouse_frame = InputFrame::neutral();
    mouse_frame.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    mouse_frame.pointer_x = 10;
    mouse_frame.pointer_y = -6;
    mouse_frame.pointer_buttons = 1;
    movie.push_run(4, mouse_frame);

    let orig_bytes = movie.encode().unwrap();
    fs::write(&wmov_in, &orig_bytes).unwrap();

    // 2. Round-trip .wmov <-> .wmov.jsonl byte-identically
    let exp = convert_movie(MovieAction::Export, &wmov_in, &jsonl_mid).unwrap();
    assert_eq!(exp.system, "pc88");
    assert_eq!(exp.total_frames, 16);
    let imp = convert_movie(MovieAction::Import, &jsonl_mid, &wmov_out).unwrap();
    assert_eq!(imp.total_frames, 16);
    assert_eq!(fs::read(&wmov_out).unwrap(), orig_bytes);

    // 3. Replay frames 0..10 (landing inside active keyboard+joypad run) and verify guest RAM
    let smoke_path = tmp.join("smoke.d88");
    fs::write(&smoke_path, build_synthetic_smoke_d88()).unwrap();
    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Pc88, Some(smoke_path.clone()));
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();

    let run_args = RunArgs {
        system: Some(String::from("pc88")),
        movie: Some(wmov_out.clone()),
        frames: Some(10),
        ..Default::default()
    };
    run_machine(&mut *machine, &run_args, &CheatEngine::new()).unwrap();

    let insp = machine.inspector().unwrap();
    let mut probe = [0u8; 8];
    insp.read_memory(0, u32::from(smoke_addrs::ALU_COMPARE_OK), &mut probe);
    assert_eq!(probe[0], 0xFF, "Hardware ALU color compare must succeed");
    assert_ne!(probe[1], 0x00, "JIS Kanji L1 checksum must be non-zero");
    assert_ne!(probe[2], 0x00, "JIS Kanji L2 checksum must be non-zero");
    assert_eq!(probe[3], 0x88, "Stage 2 IPL boot signature must be 0x88");
    assert_eq!(
        probe[4] & (1 << 1),
        0,
        "Row 2 Col 1 ('A') must be active-low (0)"
    );
    assert_eq!(
        probe[5] & (1 << 6),
        0,
        "Row 9 Col 6 (SPACE) must be active-low (0)"
    );
    assert_eq!(
        probe[6] & (1 << 0),
        0,
        "OPN Joypad UP must be active-low (0)"
    );
    assert_eq!(
        probe[7] & 0x03,
        0,
        "OPN Joypad Trigger A & B must be active-low (0)"
    );

    // 4. Automated SaveState split-run + Rewind round-trip determinism on both profiles
    let mut inputs = Vec::with_capacity(24);
    for i in 0..24u64 {
        inputs.push(movie.frame_at(i).unwrap_or_else(InputFrame::neutral));
    }
    for profile in ["pc8801mk2sr", "pc8801ma"] {
        let mut det_launch = MachineLaunchConfig::new(SystemId::Pc88, Some(smoke_path.clone()));
        det_launch.profile = Some(profile.to_string());
        det_launch.writable_file_backing = false;
        let outcomes = run_determinism_checks(&factory, &det_launch, &inputs, 24, 12, 6).unwrap();
        assert_eq!(outcomes.len(), 2);
        for o in &outcomes {
            assert!(
                o.passed,
                "PC-88 ({profile}) determinism '{}' failed: {}",
                o.name, o.detail
            );
        }
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pc88_e2e_debug_dual_z80_gdb_rsp_and_repl() {
    let tmp = temp_test_dir("gdb-repl");
    let smoke_path = tmp.join("smoke.d88");
    fs::write(&smoke_path, build_synthetic_smoke_d88()).unwrap();
    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Pc88, Some(smoke_path));
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();

    // 1. Full Dual-Z80 GDB RSP wire session over `serve_gdb_io`
    let mut wire = Vec::new();
    for cmd in [
        "?",
        "qSupported",
        "qfThreadInfo",
        "qC",
        "qXfer:features:read:target.xml:0,1000",
        "g",
        "p5",
        "P6=3412",
        "Mb080,2:beef",
        "mb080,2",
        "Hg2",
        "qC",
        "M4010,2:cafe",
        "m4010,2",
        "Hg1",
        "Z0,c000,1",
        "c",
        "p5",
        "z0,c000,1",
        "s",
        "D",
    ] {
        wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
    }
    let mut reader = Cursor::new(wire);
    let mut out = Vec::new();
    serve_gdb_io(&mut *machine, &mut reader, &mut out).unwrap();

    let mut replies = Vec::new();
    let mut idx = 0usize;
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
    assert_eq!(replies.len(), 21);
    assert_eq!(replies[0], "S05");
    assert!(replies[1].contains("swbreak+"));
    assert_eq!(replies[2], "m1,2");
    assert_eq!(replies[3], "QC1");
    assert!(replies[4].contains("<architecture>z80</architecture>"));
    assert_eq!(replies[5].len(), 62); // 31 bytes of Z80 registers
    assert_eq!(replies[6], "0000"); // Reset PC = $0000
    assert_eq!(replies[7], "OK");
    assert_eq!(replies[8], "OK");
    assert_eq!(replies[9], "beef");
    assert_eq!(replies[10], "OK"); // Hg2 -> Sub Z80
    assert_eq!(replies[11], "QC2");
    assert_eq!(replies[12], "OK");
    assert_eq!(replies[13], "cafe");
    assert_eq!(replies[14], "OK"); // Hg1 -> Main Z80
    assert_eq!(replies[15], "OK"); // Z0,$C000
    assert_eq!(replies[16], "S05"); // Hit IPL entry breakpoint
    assert_eq!(replies[17], "00c0"); // PC == 0xC000 LE
    assert_eq!(replies[18], "OK");
    assert_eq!(replies[19], "S05"); // Stepped 1 instruction ($C000 -> $C001)
    assert_eq!(replies[20], "OK"); // Detached cleanly

    let pc88 = machine.as_any().downcast_ref::<Pc88Machine>().unwrap();
    assert_eq!(pc88.main_cpu().pc, 0xC001);
    assert_eq!(pc88.main_cpu().ix, 0x1234);

    // 2. Dual-Z80 Interactive REPL commands (`cpu`, `cpu sub`, `regs all`, `disasm`, `video`)
    let script = "cpu\nregs all\ncpu sub\ndisasm 0000 3\ncpu main\nstep 2\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *machine, Cursor::new(script), &mut repl_out).unwrap();
    let repl_text = String::from_utf8(repl_out).unwrap();
    assert!(repl_text.contains("Active CPU: #0 [Main Z80] (of 2)"));
    assert!(repl_text.contains("[CPU #0]"));
    assert!(repl_text.contains("[CPU #1]"));
    assert!(repl_text.contains("Selected CPU #1 [Sub Z80 (FDD)]"));
    assert!(repl_text.contains("Selected CPU #0 [Main Z80]"));
    assert!(repl_text.contains("Video frame="));
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pc88_e2e_writable_d88_dirty_flush_persistence_and_multislot_media() {
    let tmp = temp_test_dir("d88-persist");
    let d88_path = tmp.join("persist_drv1.d88");
    let d88_drv2 = tmp.join("extra_drv2.d88");
    let t88_path = tmp.join("demo_tape.t88");

    let initial_d88 = build_d88_sector5_writer_disk(0x5A);
    fs::write(&d88_path, &initial_d88).unwrap();
    fs::write(&d88_drv2, build_synthetic_smoke_d88()).unwrap();
    fs::write(&t88_path, build_t88_image(&[b"TAPEBLOCK0", b"TAPEBLOCK1"])).unwrap();

    let factory = DefaultMachineFactory;

    // 1. Run WITHOUT `--system` (auto-infers SystemId::Pc88 from `.d88`) + Drive 2 + Cassette
    let rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![
                d88_path.display().to_string(),
                format!("1={}", d88_drv2.display()),
            ],
            cassette: Some(t88_path.clone()),
            frames: Some(5),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, SystemId::Pc88);
    assert_eq!(rep.frames_executed, 5);

    // 2. Reload `persist_drv1.d88` from disk into a fresh Pc88Machine and verify Track 0 Sector 5 == 0x5A!
    let persisted_bytes = fs::read(&d88_path).unwrap();
    assert_ne!(
        persisted_bytes, initial_d88,
        "dirty .d88 bytes must be flushed back to disk on exit"
    );
    let mut verify_machine = Pc88Machine::new();
    verify_machine
        .mount_media(
            0,
            Box::new(MemoryBlockStorage::new_read_only(persisted_bytes)),
        )
        .unwrap();
    let mut sec5 = [0u8; 256];
    let (st, n) = HleSubDiskBios::fdc_read_sectors(
        &mut verify_machine.bus_mut().sub.fdc,
        0,
        0,
        5,
        1,
        &mut sec5,
    );
    assert_eq!(st, 0);
    assert_eq!(n, 256);
    assert!(
        sec5.iter().all(|&b| b == 0x5A),
        "Track 0 Sector 5 written via PPI+uPD765A must persist to disk"
    );

    // 3. Also verify `--floppy-a` + `--floppy-b` + `--cassette` routing on PC-88 (slots 0, 1, 2)
    let d88_named = tmp.join("named_drv1.d88");
    fs::write(&d88_named, build_d88_sector5_writer_disk(0xA5)).unwrap();
    execute_run(
        &RunArgs {
            system: Some(String::from("pc88")),
            floppy_a: Some(d88_named.clone()),
            floppy_b: Some(d88_drv2.clone()),
            cassette: Some(t88_path.clone()),
            frames: Some(5),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let mut verify2 = Pc88Machine::new();
    verify2
        .mount_media(
            0,
            Box::new(MemoryBlockStorage::new_read_only(
                fs::read(&d88_named).unwrap(),
            )),
        )
        .unwrap();
    let mut sec5_b = [0u8; 256];
    let (st2, _) =
        HleSubDiskBios::fdc_read_sectors(&mut verify2.bus_mut().sub.fdc, 0, 0, 5, 1, &mut sec5_b);
    assert_eq!(st2, 0);
    assert!(sec5_b.iter().all(|&b| b == 0xA5));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pc88_e2e_cheats_profiles_modes_scanlines_and_byo_firmware() {
    let tmp = temp_test_dir("profiles-cheats-byo");
    let factory = DefaultMachineFactory;

    // 1. Raw RAM cheat (`B050:8:77,B052:16:CAFE`) observed in Pc88Machine MAIN_RAM
    {
        let launch = MachineLaunchConfig::new(SystemId::Pc88, None);
        let mut machine = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *machine, &launch).unwrap();
        let mut cheats = CheatEngine::new();
        cheats
            .parse_and_add(SystemId::Pc88, "ByteCheat", "B050:8:77")
            .unwrap();
        cheats
            .parse_and_add(SystemId::Pc88, "WordCheat", "B052:16:CAFE")
            .unwrap();
        let args = RunArgs {
            system: Some(String::from("pc88")),
            frames: Some(3),
            ..Default::default()
        };
        run_machine(&mut *machine, &args, &cheats).unwrap();
        let mut ram = [0u8; 4];
        machine
            .inspector()
            .unwrap()
            .read_memory(0, 0xB050, &mut ram);
        assert_eq!(ram[0], 0x77);
        assert_eq!(ram[2], 0xFE);
        assert_eq!(ram[3], 0xCA);
    }

    // 2. Profile switching (`mk2sr` vs `ma`), boot mode (`n` = 15 kHz 60.05 Hz), and `--pc88-scanlines`
    {
        let mut cfg_sr = MachineLaunchConfig::new(SystemId::Pc88, None);
        cfg_sr.profile = Some(String::from("mk2sr"));
        cfg_sr.pc88_mode = Some(String::from("v2"));
        let m_sr = factory.create(&cfg_sr).unwrap();
        assert_eq!(m_sr.descriptor().display_name, "PC-8801mkII SR");
        assert_eq!(m_sr.descriptor().native_fps_num, 5542);
        let sr_ref = m_sr.as_any().downcast_ref::<Pc88Machine>().unwrap();
        assert_eq!(sr_ref.config().profile, Pc88Profile::Mk2Sr);

        let mut cfg_ma = MachineLaunchConfig::new(SystemId::Pc88, None);
        cfg_ma.profile = Some(String::from("ma"));
        cfg_ma.pc88_mode = Some(String::from("n"));
        let m_ma = factory.create(&cfg_ma).unwrap();
        assert_eq!(m_ma.descriptor().display_name, "PC-8801MA");
        assert_eq!(m_ma.descriptor().native_fps_num, 6005);
        let ma_ref = m_ma.as_any().downcast_ref::<Pc88Machine>().unwrap();
        assert_eq!(ma_ref.config().profile, Pc88Profile::Ma);
        assert_eq!(ma_ref.config().mode, Pc88BootMode::N);

        let smoke_scan = tmp.join("smoke_scan.d88");
        fs::write(&smoke_scan, build_synthetic_smoke_d88()).unwrap();
        let rep_plain = execute_run(
            &RunArgs {
                system: Some(String::from("pc88")),
                media: vec![smoke_scan.display().to_string()],
                profile: Some(String::from("mk2sr")),
                pc88_scanlines: false,
                frames: Some(4),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        let rep_scan = execute_run(
            &RunArgs {
                system: Some(String::from("pc88")),
                media: vec![smoke_scan.display().to_string()],
                profile: Some(String::from("mk2sr")),
                pc88_scanlines: true,
                frames: Some(4),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_ne!(
            rep_plain.final_frame_hash, rep_scan.final_frame_hash,
            "--pc88-scanlines must produce distinct 640x400 scanline output"
        );
    }

    // 2b. Diskless `run --system pc88` stays diskless (HLE N88-BASIC banner, Drive 1 empty)
    //     and `--pc88-disk-index` selects sub-disk in a concatenated multi-disk `.d88`!
    {
        let diskless_rep = execute_run(
            &RunArgs {
                system: Some(String::from("pc88")),
                frames: Some(3),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(diskless_rep.system, SystemId::Pc88);
        assert_eq!(diskless_rep.frames_executed, 3);

        let mut d0 = build_synthetic_smoke_d88();
        d0[0..17].fill(0);
        d0[0..6].copy_from_slice(b"B DISK");
        let mut d1 = build_synthetic_smoke_d88();
        d1[0..17].fill(0);
        d1[0..6].copy_from_slice(b"A DISK");
        d0.extend_from_slice(&d1);
        let multi_path = tmp.join("multi.d88");
        fs::write(&multi_path, &d0).unwrap();
        let mut multi_cfg = MachineLaunchConfig::new(SystemId::Pc88, Some(multi_path));
        multi_cfg.pc88_disk_index = Some(1);
        let mut multi_m = factory.create(&multi_cfg).unwrap();
        mount_launch_assets(&mut *multi_m, &multi_cfg).unwrap();
        let pc88 = multi_m.as_any().downcast_ref::<Pc88Machine>().unwrap();
        assert_eq!(pc88.disk_count(0), 2);
        assert_eq!(pc88.current_disk(0), 1);
        assert_eq!(pc88.disk_names_json(0), "[\"B DISK\",\"A DISK\"]");
    }

    // 3. BYO Firmware loading across ALL 7 PC-88 slots (`pc88-n88`, `pc88-n88-0..3`, `pc88-disk`, `pc88-kanji`)
    {
        let mut n88_asm = Z80Asm::new(0x0000);
        n88_asm.di();
        n88_asm.ld_sp(0xBFE0);
        // Enable Ext ROM 0 at $6000..=$7FFF (`$71 = $FE`, `$32 = $00`) and read `$6000` -> `$B080`
        n88_asm.out_const(0x32, 0x00);
        n88_asm.out_const(0x71, 0xFE);
        n88_asm.ld_a_mem(0x6000);
        n88_asm.ld_mem_a(0xB080);
        // Fetch BYO Kanji word address 1 via `$E8/$E9/$EA` -> store left (`$E9`) at `$B081`, right (`$E8`) at `$B082`
        n88_asm.out_const(0xE8, 0x01);
        n88_asm.out_const(0xE9, 0x00);
        n88_asm.out_const(0xEA, 0x00);
        n88_asm.in_a_n(0xE9);
        n88_asm.ld_mem_a(0xB081);
        n88_asm.in_a_n(0xE8);
        n88_asm.ld_mem_a(0xB082);
        // Write BYO boot sentinel `0x42` at `$B083` and halt
        n88_asm.ld_a(0x42);
        n88_asm.ld_mem_a(0xB083);
        let spin = n88_asm.pc();
        n88_asm.halt();
        n88_asm.jp(spin);
        let mut byo_n88 = n88_asm.code;
        byo_n88.resize(32_768, 0x00);

        let mut byo_ext0 = vec![0x00u8; 8_192];
        byo_ext0[0] = 0xAA;
        let byo_ext1 = vec![0x11u8; 8_192];
        let byo_ext2 = vec![0x22u8; 8_192];
        let byo_ext3 = vec![0x33u8; 8_192];
        // Clean-room Sub-CPU Disk BIOS stub (`DI; NOP; JR -3`)
        let mut byo_disk = vec![0x00u8; 2_048];
        byo_disk[0..4].copy_from_slice(&[0xF3, 0x00, 0x18, 0xFD]);
        let mut byo_kanji = vec![0x00u8; 262_144];
        byo_kanji[2] = 0x12; // word_addr=1 left byte
        byo_kanji[3] = 0x34; // word_addr=1 right byte

        let p_n88 = tmp.join("n88.rom");
        let p_e0 = tmp.join("n88_0.rom");
        let p_e1 = tmp.join("n88_1.rom");
        let p_e2 = tmp.join("n88_2.rom");
        let p_e3 = tmp.join("n88_3.rom");
        let p_disk = tmp.join("disk.rom");
        let p_kanji = tmp.join("kanji.rom");
        fs::write(&p_n88, &byo_n88).unwrap();
        fs::write(&p_e0, &byo_ext0).unwrap();
        fs::write(&p_e1, &byo_ext1).unwrap();
        fs::write(&p_e2, &byo_ext2).unwrap();
        fs::write(&p_e3, &byo_ext3).unwrap();
        fs::write(&p_disk, &byo_disk).unwrap();
        fs::write(&p_kanji, &byo_kanji).unwrap();

        let mut launch = MachineLaunchConfig::new(SystemId::Pc88, None);
        launch.bios_slots = vec![
            (String::from("pc88-n88"), p_n88),
            (String::from("pc88-n88-0"), p_e0),
            (String::from("pc88-n88-1"), p_e1),
            (String::from("pc88-n88-2"), p_e2),
            (String::from("pc88-n88-3"), p_e3),
            (String::from("pc88-disk"), p_disk),
            (String::from("pc88-kanji"), p_kanji),
        ];
        let mut machine = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *machine, &launch).unwrap();
        {
            let pc88 = machine.as_any().downcast_ref::<Pc88Machine>().unwrap();
            assert!(!pc88.bus().using_hle_main_rom());
            assert!(!pc88.bus().sub.using_hle_disk_bios());
            assert!(pc88.bus().byo_kanji.is_some());
        }
        let args = RunArgs {
            system: Some(String::from("pc88")),
            frames: Some(2),
            ..Default::default()
        };
        run_machine(&mut *machine, &args, &CheatEngine::new()).unwrap();
        let mut out = [0u8; 4];
        machine
            .inspector()
            .unwrap()
            .read_memory(0, 0xB080, &mut out);
        assert_eq!(
            out,
            [0xAA, 0x12, 0x34, 0x42],
            "BYO N88, Ext0, and Kanji ROMs must execute and override HLE seamlessly"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pc88_e2e_tui_4_panels_dual_z80_graphics_and_controls() {
    let tmp = temp_test_dir("tui-e2e");
    let d88_a = tmp.join("swap_d1.d88");
    let d88_b = tmp.join("swap_d2.d88");
    let t88 = tmp.join("tape.t88");
    fs::write(&d88_a, build_synthetic_smoke_d88()).unwrap();
    fs::write(&d88_b, build_synthetic_smoke_d88()).unwrap();
    fs::write(&t88, build_t88_image(&[b"TAPE_BLK_0", b"TAPE_BLK_1"])).unwrap();

    let factory = DefaultMachineFactory;
    let mut launch = MachineLaunchConfig::new(SystemId::Pc88, Some(d88_a.clone()));
    launch.profile = Some(String::from("pc8801ma"));
    launch.extra_media_slots = vec![(2, t88.clone())];
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();

    let mut app = TuiApp::new(
        machine,
        String::from("swap_d1.d88"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();

    for _ in 0..4 {
        app.step_frame().unwrap();
    }

    // Verify 640x400 framebuffer + Kitty/Sixel encoders
    let meta = app.framebuffer.meta(0).unwrap();
    assert_eq!((meta.width, meta.height), (640, 400));
    let raw = app.framebuffer.presented_pixels(0).unwrap();
    let kitty = encode_kitty_rgba(raw, 640, 400, 60, 20, true);
    assert!(kitty.starts_with("\x1b_Ga=T,f=32,"));
    let sixel = encode_sixel_rgba(raw, 640, 400);
    assert!(sixel.starts_with("\x1bP0;1;0q"));

    // Render all 4 panels into Ratatui TestBackend
    let mut terminal = Terminal::new(TestBackend::new(150, 44)).unwrap();
    terminal
        .draw(|f| {
            let ui_meta = draw_tui(f, &app);
            assert!(ui_meta.viewport_inner.is_some());
        })
        .unwrap();
    let buf = terminal.backend().buffer();
    let mut screen = String::new();
    for y in 0..44 {
        for x in 0..150 {
            screen.push_str(buf.cell((x, y)).unwrap().symbol());
        }
        screen.push('\n');
    }
    for token in [
        "640x400 4:3",
        "CPU: Main Z80 (1/2)",
        "Sub Z80: PC:",
        "AF:",
        "BC:",
        "IX:",
        "PC-88 GVRAM / TVRAM / ALU / OPN / FDD",
        "VID :",
        "OPN :",
        "FDD :",
        "YM2608 OPNA 8MHz",
        "[Space]PC88-Space",
    ] {
        assert!(screen.contains(token), "PC-88 TUI screen missing '{token}'");
    }
    assert!(screen.contains('▀'));

    // Switch CPU view to Sub Z80 (`F3`), cycle memory regions (`v`), SaveState (`F5`), Rewind (`r`),
    // LoadState (`F9`), 12x8 KB capture (`F6`), layout (`F11`), Drive 2 hot-swap (`Shift+F8`), and Cassette (`Ctrl+F`/`Ctrl+R`)
    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.inspector_cache.cpu_label, "Sub Z80 (FDD)");
    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.inspector_cache.cpu_label, "Main Z80");

    app.handle_key(KeyEvent::from(KeyCode::Char('v'))).unwrap();
    assert_eq!(
        app.inspector_cache.regions[app.selected_region_idx].name,
        "BUS_MAIN"
    );
    app.handle_key(KeyEvent::from(KeyCode::Char('v'))).unwrap();
    assert_eq!(
        app.inspector_cache.regions[app.selected_region_idx].name,
        "GVRAM"
    );

    app.handle_key(KeyEvent::from(KeyCode::F(5))).unwrap();
    assert!(app.save_slots[0].is_some());
    app.step_frame().unwrap();
    let f_before = app.total_frames;
    app.handle_key(KeyEvent::from(KeyCode::Char('r'))).unwrap();
    assert_eq!(app.total_frames, f_before - 1);
    app.handle_key(KeyEvent::from(KeyCode::F(9))).unwrap();
    assert!(app.status_message.contains("Loaded state"));

    app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
    assert_eq!(app.keyboard_layout, KeyboardLayout::Jis);
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(app.keyboard_capture);
    app.handle_key(KeyEvent::from(KeyCode::Char('z'))).unwrap();
    app.step_frame().unwrap();
    assert!(app.current_input.matrix_key_pressed(5, 2)); // 'Z' = Row 5 Col 2
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(!app.keyboard_capture);

    app.handle_key(KeyEvent::new(KeyCode::F(8), KeyModifiers::SHIFT))
        .unwrap();
    for ch in d88_b.to_str().unwrap().chars() {
        app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
    }
    app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
    assert!(app.status_message.contains("Swapped Drive 2"));

    app.handle_key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL))
        .unwrap();
    assert!(app.status_message.contains("Cassette FF: block 1/2"));
    app.handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL))
        .unwrap();
    assert!(app.status_message.contains("Cassette rewound: block 0/2"));

    let _ = fs::remove_dir_all(&tmp);
}
