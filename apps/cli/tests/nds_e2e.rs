// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-nds` core:
//! - `.nds`/`.srl`/`.ids` auto-detection without `--system`
//! - Dual-CPU ARM9+ARM7 `run` (stacked `256×384` dual-screen PNG dump, 48 kHz WAV audio,
//!   `WGP1` `GpuCommandBuffer` dump, ARM9 JSONL trace, WMLT SaveState, SPI `.sav`/`.dsv` persistence)
//! - Optional BYO firmware (`nds-bios7`, `nds-bios9`, `nds-firmware`) & clean-room encrypted ROM gate
//! - `compare` (exact audio, bit-exact `WGP1` `GpuCommandBuffer`, 2D exact + 3D PSNR frame check)
//! - `movie` (`tests/movies/nds-smoke.wmov.jsonl` import/export/replay)
//! - `cheats` (Action Replay DS multi-line/offset/conditional/patch + Raw RAM + `@file`)
//! - `bench` (synthetic ARM9+ARM7 fallback & explicit `.nds`, `>= 5x` / `>= 300 FPS` in release)
//! - `test-suite` (`tests/suites/nds.toml` parsing & 3D Dual Determinism split-run + stride-6 rewind)
//! - `gdb` ARM32 dual-CPU (ARM9/ARM7) RSP wire session & interactive REPL
//! - `tui` dual-screen Stacked/Side-by-Side across Kitty/Sixel/HalfBlock, ARM9/ARM7 `F3` switch,
//!   3D GX telemetry, Main/Sub BG/OBJ layer toggles, 13-button pad (incl. Lid), Touch & Mic Blow
//! - >64 MiB (96 MiB sparse) chunked `FileBlockStorage` streaming through 64 KiB LRU without OOM.

#![cfg(feature = "sys-nds")]

use std::fs::{self, OpenOptions};
use std::io::{Cursor, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_cli::bench::execute_bench;
use wasmulator_cli::cli::{
    BenchArgs, CompareArgs, CompareMode, MovieAction, RunArgs, TestSuiteArgs,
};
use wasmulator_cli::compare::{
    compare_audio, compare_frames, compare_gpu_commands, compare_traces, execute_compare,
    parse_trace_text, AudioCompareConfig, FrameCompareConfig, TraceCompareConfig,
};
use wasmulator_cli::factory::{
    build_nds_bench_smoke_rom, mount_launch_assets, parse_cheat_specs, DefaultMachineFactory,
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
use wasmulator_core_api::{button_bits, mic_flags, pointer_flags, CoreError, SystemId};
use wasmulator_nds::{
    crc16_nds, layer_mask, NdsMachine, BIOS7_BYTES, BIOS9_BYTES, MAIN_RAM_BYTES, NDS_HEADER_BYTES,
    VIRTUAL_FIRMWARE_BYTES,
};
use wasmulator_runtime_common::CheatEngine;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-nds-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

// ---- Clean-Room Minimal ARMv4T/ARMv5TE Machine-Code Emitter ----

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

    fn and_imm(&mut self, rd: u32, rn: u32, imm8: u8) {
        self.emit(0xE200_0000 | (rn << 16) | (rd << 12) | u32::from(imm8));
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

fn build_nds_rom(
    title: &str,
    arm9_addr: u32,
    arm9_code: &[u8],
    arm7_addr: u32,
    arm7_code: &[u8],
) -> Vec<u8> {
    let arm9_off: usize = 0x8000;
    let arm7_off: usize = ((arm9_off + arm9_code.len() + 0x1FF) & !0x1FF).max(0xA000);
    let total_len = ((arm7_off + arm7_code.len() + 0x1FF) & !0x1FF).max(0x10000);
    let mut rom = vec![0u8; total_len];

    let tb = title.as_bytes();
    let tlen = tb.len().min(12);
    rom[0..tlen].copy_from_slice(&tb[..tlen]);
    rom[0x00C..0x010].copy_from_slice(b"WMLT");
    rom[0x010..0x012].copy_from_slice(b"00");
    rom[0x014] = 1; // 256 KiB nominal chip

    rom[0x020..0x024].copy_from_slice(&(arm9_off as u32).to_le_bytes());
    rom[0x024..0x028].copy_from_slice(&arm9_addr.to_le_bytes());
    rom[0x028..0x02C].copy_from_slice(&arm9_addr.to_le_bytes());
    rom[0x02C..0x030].copy_from_slice(&(arm9_code.len() as u32).to_le_bytes());

    rom[0x030..0x034].copy_from_slice(&(arm7_off as u32).to_le_bytes());
    rom[0x034..0x038].copy_from_slice(&arm7_addr.to_le_bytes());
    rom[0x038..0x03C].copy_from_slice(&arm7_addr.to_le_bytes());
    rom[0x03C..0x040].copy_from_slice(&(arm7_code.len() as u32).to_le_bytes());

    rom[0x080..0x084].copy_from_slice(&(total_len as u32).to_le_bytes());
    rom[0x084..0x088].copy_from_slice(&(NDS_HEADER_BYTES as u32).to_le_bytes());

    let crc = crc16_nds(0xFFFF, &rom[0..0x15E]);
    rom[0x15E..0x160].copy_from_slice(&crc.to_le_bytes());

    rom[arm9_off..arm9_off + arm9_code.len()].copy_from_slice(arm9_code);
    rom[arm7_off..arm7_off + arm7_code.len()].copy_from_slice(arm7_code);
    rom
}

fn read_main_u32(nds: &NdsMachine, addr: u32) -> u32 {
    let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
    let ram = &nds.bus().main_ram;
    u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]])
}

/// Builds a synthetic dual-CPU ARM9+ARM7 NDS ROM that exercises:
/// - Distinct Engine A (Top = blue) and Engine B (Bottom = green) 2D displays
/// - GX 3D triangle submission (`WGP1` `SHADER_NDS_3D` stream every frame)
/// - Audible 48 kHz stereo ARM7 PCM16 looping audio channel
/// - SPI Save Backup Flash read (addr `0x000014` -> Main RAM `0x0210_0050`) and write (addr `0x000010` = `0x42`)
fn build_av_3d_save_rom() -> Vec<u8> {
    let arm9_base = 0x0200_0000u32;
    let arm7_base = 0x0238_0000u32;

    let mut a9 = ArmAsm::new(arm9_base);

    // 1. Read pre-existing SPI Flash save byte at 0x000014 -> store at Main RAM 0x0210_0050
    a9.ldr_lit(4, 0x0400_01A0);
    a9.ldr_lit(1, (1 << 15) | (1 << 13) | (1 << 6)); // Slot enable | SPI mode | Hold CS
    a9.str16(1, 4, 0x00);
    a9.mov_imm(2, 0x03); // READ
    a9.str8(2, 4, 0x02);
    a9.mov_imm(2, 0x00);
    a9.str8(2, 4, 0x02);
    a9.str8(2, 4, 0x02);
    a9.mov_imm(2, 0x14);
    a9.str8(2, 4, 0x02);
    a9.ldr_lit(1, (1 << 15) | (1 << 13)); // Release CS on final byte
    a9.str16(1, 4, 0x00);
    a9.mov_imm(2, 0x00);
    a9.str8(2, 4, 0x02);
    a9.ldr8(3, 4, 0x02);
    a9.ldr_lit(6, 0x0210_0000);
    a9.str32(3, 6, 0x50); // [0x0210_0050] = pre-existing SPI save[0x14]

    // 2. Write 0x42 to SPI Save Flash at 0x000010 (WREN 0x06 + PW 0x0A)
    a9.ldr_lit(1, (1 << 15) | (1 << 13));
    a9.str16(1, 4, 0x00);
    a9.mov_imm(2, 0x06); // WREN
    a9.str8(2, 4, 0x02);
    a9.ldr_lit(1, (1 << 15) | (1 << 13) | (1 << 6)); // Hold CS
    a9.str16(1, 4, 0x00);
    a9.mov_imm(2, 0x0A); // Page Write
    a9.str8(2, 4, 0x02);
    a9.mov_imm(2, 0x00);
    a9.str8(2, 4, 0x02);
    a9.str8(2, 4, 0x02);
    a9.mov_imm(2, 0x10);
    a9.str8(2, 4, 0x02);
    a9.ldr_lit(1, (1 << 15) | (1 << 13)); // Release CS
    a9.str16(1, 4, 0x00);
    a9.mov_imm(2, 0x42);
    a9.str8(2, 4, 0x02);

    // 3. Configure dual 2D screens: Engine A backdrop = blue (0x7C00), Engine B = green (0x03E0)
    a9.ldr_lit(0, 0x0500_0000);
    a9.ldr_lit(1, 0x7C00);
    a9.str16(1, 0, 0);
    a9.ldr_lit(0, 0x0500_0400);
    a9.ldr_lit(1, 0x03E0);
    a9.str16(1, 0, 0);

    // DISPCNT_A = Mode 0 | BG0 | BG0_3D (`0x0001_0108`), DISPCNT_B = Mode 0 (`0x0001_0000`)
    a9.ldr_lit(0, 0x0400_0000);
    a9.ldr_lit(1, 0x0001_0108);
    a9.str32(1, 0, 0);
    a9.mov_imm(1, 1 << 3);
    a9.str16(1, 0, 4); // DISPSTAT9 VBlank IRQ
    a9.ldr_lit(0, 0x0400_1000);
    a9.ldr_lit(1, 0x0001_0000);
    a9.str32(1, 0, 0);
    a9.ldr_lit(0, 0x0400_0210);
    a9.mov_imm(1, 1);
    a9.str32(1, 0, 0); // IE9 = VBlank

    // 4. Configure GX 3D projection/modelview identity + 256×192 viewport
    a9.ldr_lit(4, 0x0400_0400);
    a9.mov_imm(2, 0);
    a9.str32(2, 4, 0x10 << 2);
    a9.str32(2, 4, 0x15 << 2);
    a9.mov_imm(1, 2);
    a9.str32(1, 4, 0x10 << 2);
    a9.str32(2, 4, 0x15 << 2);
    a9.ldr_lit(1, (191 << 24) | (255 << 16));
    a9.str32(1, 4, 0x60 << 2);

    // 5. Frame loop: increment counter, submit GX 3D triangle, SWAP_BUFFERS, VBlankIntrWait
    let loop9 = a9.pc();
    a9.ldr32(5, 6, 0x00);
    a9.add_imm(5, 5, 1);
    a9.str32(5, 6, 0x00);

    a9.str32(2, 4, 0x40 << 2); // BEGIN_VTXS
    a9.and_imm(3, 5, 0x1F);
    a9.str32(3, 4, 0x20 << 2); // COLOR
    a9.ldr_lit(3, (31 << 16) | (3 << 6)); // POLYGON_ATTR
    a9.str32(3, 4, 0x29 << 2);
    a9.ldr_lit(
        3,
        ((-2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
    );
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(
        3,
        ((2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
    );
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(3, ((2048i16 as u16) as u32) << 16);
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.str32(2, 4, 0x41 << 2); // END_VTXS
    a9.str32(2, 4, 0x50 << 2); // SWAP_BUFFERS
    a9.swi(0x05); // VBlankIntrWait
    a9.b(loop9);

    // ---- ARM7: audible PCM16 looping tone + per-frame counter ----
    let mut a7 = ArmAsm::new(arm7_base);
    a7.ldr_lit(0, 0x0210_0100);
    a7.ldr_lit(1, 0x3E80_3E80);
    a7.str32(1, 0, 0);
    a7.ldr_lit(1, 0xC180_C180);
    a7.str32(1, 0, 4);

    a7.ldr_lit(4, 0x0400_0400);
    a7.ldr_lit(1, 0x807F);
    a7.str32(1, 4, 0x100); // SOUNDCNT master enable
    a7.str32(0, 4, 0x04); // SOUND0SAD = 0x0210_0100
    a7.ldr_lit(1, 0x0000_FC00);
    a7.str32(1, 4, 0x08); // timer=0xFC00, pnt=0
    a7.mov_imm(1, 2);
    a7.str32(1, 4, 0x0C); // len = 2 words (4 samples)
    a7.ldr_lit(1, (1 << 31) | (1 << 29) | (1 << 27) | (64 << 16) | 127);
    a7.str32(1, 4, 0x00); // SOUND0CNT start!

    a7.ldr_lit(0, 0x0400_0004);
    a7.mov_imm(1, 1 << 3);
    a7.str16(1, 0, 0);
    a7.ldr_lit(0, 0x0400_0210);
    a7.mov_imm(1, 1);
    a7.str32(1, 0, 0);

    let loop7 = a7.pc();
    a7.ldr_lit(6, 0x0210_0004);
    a7.ldr32(1, 6, 0);
    a7.add_imm(1, 1, 1);
    a7.str32(1, 6, 0);
    a7.swi(0x05);
    a7.b(loop7);

    build_nds_rom(
        "CLI_NDS_E2E",
        arm9_base,
        &a9.finish(),
        arm7_base,
        &a7.finish(),
    )
}

#[test]
fn nds_e2e_autodetect_run_compare_movie_savestate_and_spi_save() {
    let tmp = temp_test_dir("run-cmp-save");
    let rom_bytes = build_av_3d_save_rom();
    let nds_path = tmp.join("demo.nds");
    let srl_path = tmp.join("DEMO.SRL");
    let ids_path = tmp.join("homebrew.ids");
    fs::write(&nds_path, &rom_bytes).unwrap();
    fs::write(&srl_path, &rom_bytes).unwrap();
    fs::write(&ids_path, &rom_bytes).unwrap();

    let factory = DefaultMachineFactory;
    let png_a = tmp.join("dual_a.png");
    let png_b = tmp.join("dual_b.png");
    let wav_a = tmp.join("audio_a.wav");
    let wav_b = tmp.join("audio_b.wav");
    let gpu_a = tmp.join("frame_a.wgp1");
    let gpu_b = tmp.join("frame_b.wgp1");
    let trace_a = tmp.join("trace_a.jsonl");
    let trace_b = tmp.join("trace_b.jsonl");
    let wmov_path = tmp.join("nds_rec.wmov");
    let jsonl_path = tmp.join("nds_rec.wmov.jsonl");
    let wmov_rt = tmp.join("nds_rt.wmov");
    let save_path = tmp.join("backup.sav");

    // 1. Run `.nds` with `--system` OMITTED + `--save` + `--nds-3d-scale 2` + `--nds-lcd-correction`
    let rep_a = execute_run(
        &RunArgs {
            system: None,
            media: vec![nds_path.display().to_string()],
            save: Some(save_path.clone()),
            nds_3d_scale: Some(2),
            nds_lcd_correction: true,
            frames: Some(6),
            record_movie: Some(wmov_path.clone()),
            dump_frame: Some(png_a.clone()),
            dump_audio: Some(wav_a.clone()),
            dump_gpu: Some(gpu_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a.system, SystemId::Nds);
    assert_eq!(rep_a.frames_executed, 6);
    assert!(rep_a.final_frame_hash.is_some());
    assert!(rep_a.final_gpu_hash.is_some());
    assert!(rep_a.gpu_command_bytes > 0);
    assert!(rep_a.audio_frames_captured >= 6 * 790);

    // SPI Save Backup `.sav` was created and auto-flushed on exit with ARM9's 0x42 write!
    let mut save_disk = fs::read(&save_path).unwrap();
    assert_eq!(save_disk.len(), 512 * 1024);
    assert_eq!(save_disk[0x10], 0x42);

    // 2. Run `.SRL` & `.ids` without `--system` -> identical dual-screen PNG, audio, and WGP1 GPU commands!
    let rep_srl = execute_run(
        &RunArgs {
            system: None,
            media: vec![srl_path.display().to_string()],
            nds_3d_scale: Some(2),
            nds_lcd_correction: true,
            frames: Some(6),
            dump_frame: Some(png_b.clone()),
            dump_audio: Some(wav_b.clone()),
            dump_gpu: Some(gpu_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_srl.system, SystemId::Nds);
    assert_eq!(rep_srl.final_frame_hash, rep_a.final_frame_hash);
    assert_eq!(rep_srl.final_gpu_hash, rep_a.final_gpu_hash);

    let gpu_ids = tmp.join("frame_ids.wgp1");
    let rep_ids = execute_run(
        &RunArgs {
            system: None,
            media: vec![ids_path.display().to_string()],
            nds_3d_scale: Some(2),
            nds_lcd_correction: true,
            frames: Some(6),
            dump_gpu: Some(gpu_ids),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_ids.system, SystemId::Nds);
    assert_eq!(rep_ids.final_frame_hash, rep_a.final_frame_hash);
    assert_eq!(rep_ids.final_gpu_hash, rep_a.final_gpu_hash);

    // Verify stacked 256×384 dual-screen PNG (Top = blue, Bottom = green)
    let img_a = read_rgba_png(&png_a).unwrap();
    let img_b = read_rgba_png(&png_b).unwrap();
    assert_eq!((img_a.width, img_a.height), (256, 384));
    // Top screen (0, 0) has dominant blue; Bottom screen (0, 192) has dominant green
    let top_px = &img_a.pixels[0..4];
    let bot_px = &img_a.pixels[(192 * 256) * 4..(192 * 256) * 4 + 4];
    assert!(top_px[2] > top_px[0] && top_px[2] > top_px[1]);
    assert!(bot_px[1] > bot_px[0] && bot_px[1] > bot_px[2]);

    // 3. `compare`: exact frame + 3D perceptual PSNR check + exact audio + exact WGP1 GPU commands
    let exact_frame = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(exact_frame.passed && exact_frame.exact_match);

    let mut tweaked = img_b.clone();
    tweaked.pixels[0] = tweaked.pixels[0].saturating_add(2);
    let psnr_cfg = FrameCompareConfig {
        perceptual: true,
        min_psnr_db: 40.0,
        max_channel_delta: 4,
        max_diff_pct: 1.0,
        ..FrameCompareConfig::default()
    };
    let psnr_cmp = compare_frames(&img_a, &tweaked, &psnr_cfg).unwrap();
    assert!(psnr_cmp.passed, "{}", psnr_cmp.summary);

    let aud_a = read_wav(&wav_a).unwrap();
    let aud_b = read_wav(&wav_b).unwrap();
    assert_eq!(aud_a.sample_rate_hz, 48_000);
    assert_eq!(aud_a.channels, 2);
    let peak = aud_a
        .samples
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(peak > 0.15, "NDS ARM7 PCM16 WAV dump must be audible");
    let aud_cmp = compare_audio(&aud_a, &aud_b, &AudioCompareConfig::default()).unwrap();
    assert!(aud_cmp.passed, "{}", aud_cmp.summary);

    let gpu_cmp =
        compare_gpu_commands(&fs::read(&gpu_a).unwrap(), &fs::read(&gpu_b).unwrap()).unwrap();
    assert!(gpu_cmp.passed && gpu_cmp.exact_match);
    assert!(gpu_cmp.actual_commands >= 10);
    let gpu_cli_summary = execute_compare(&CompareArgs {
        mode: CompareMode::Gpu,
        actual: gpu_a.clone(),
        oracle: gpu_b.clone(),
        tolerance: None,
        diff_out: None,
        json: false,
    })
    .unwrap();
    assert!(gpu_cli_summary.contains("GPU PASS"));

    // 4. Reload persisted SPI `.sav` (and `.dsv` footer variant) via `--media 1=...` and verify ARM9 reads it!
    save_disk[0x14] = 0x9E;
    fs::write(&save_path, &save_disk).unwrap();
    let dsv_path = tmp.join("backup.dsv");
    let mut dsv_bytes = save_disk.clone();
    dsv_bytes.extend_from_slice(b"|<--Snip Above Here to create a raw sav");
    fs::write(&dsv_path, &dsv_bytes).unwrap();

    for reload_path in [&save_path, &dsv_path] {
        let mut launch = MachineLaunchConfig::new(SystemId::Nds, Some(nds_path.clone()));
        launch.extra_media_slots = vec![(1, reload_path.clone())];
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        let args = RunArgs {
            system: Some(String::from("nds")),
            frames: Some(2),
            ..Default::default()
        };
        run_machine(&mut *m, &args, &CheatEngine::new()).unwrap();
        let nds = m.as_any().downcast_ref::<NdsMachine>().unwrap();
        assert_eq!(
            read_main_u32(nds, 0x0210_0050),
            0x9E,
            "persisted SPI save ({}) must be readable by ARM9",
            reload_path.display()
        );
    }

    // 5. Movie `.wmov` <-> `.wmov.jsonl` round-trip & repo `tests/movies/nds-smoke.wmov.jsonl` replay
    convert_movie(MovieAction::Export, &wmov_path, &jsonl_path).unwrap();
    convert_movie(MovieAction::Import, &jsonl_path, &wmov_rt).unwrap();
    assert_eq!(fs::read(&wmov_path).unwrap(), fs::read(&wmov_rt).unwrap());

    let smoke_movie = repo_root().join("tests/movies/nds-smoke.wmov.jsonl");
    assert!(smoke_movie.is_file());
    let smoke_bin = tmp.join("nds_smoke.wmov");
    let smoke_rt = tmp.join("nds_smoke_rt.wmov.jsonl");
    let imp = convert_movie(MovieAction::Import, &smoke_movie, &smoke_bin).unwrap();
    assert_eq!(imp.system, "nds");
    assert_eq!(imp.total_frames, 120);
    convert_movie(MovieAction::Export, &smoke_bin, &smoke_rt).unwrap();
    let mov_rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![nds_path.display().to_string()],
            movie: Some(smoke_bin),
            frames: Some(24),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(mov_rep.frames_executed, 24);

    // 6. ARM9 canonical JSONL trace dump & oracle trace comparison
    let tr_a = execute_run(
        &RunArgs {
            system: Some(String::from("nds")),
            media: vec![nds_path.display().to_string()],
            frames: Some(1),
            dump_trace: Some(trace_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let tr_b = execute_run(
        &RunArgs {
            system: Some(String::from("nds")),
            media: vec![nds_path.display().to_string()],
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
    assert!(text_a.contains("\"pc\":\"0x02000000\""));
    assert!(text_a.contains("\"r0\":\"0x"));
    let parsed_a = parse_trace_text(&text_a).unwrap();
    let parsed_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let tr_cmp = compare_traces(&parsed_a, &parsed_b, &TraceCompareConfig::default());
    assert!(tr_cmp.passed, "{}", tr_cmp.summary);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn nds_e2e_cheats_ards_and_raw() {
    let tmp = temp_test_dir("cheats");
    let rom_path = tmp.join("cheat.nds");
    fs::write(&rom_path, build_nds_bench_smoke_rom()).unwrap();

    // Test multi-line ARDS + Raw file (`@file`) AND inline `--cheats`
    let cheat_file = tmp.join("ards_bundle.txt");
    fs::write(
        &cheat_file,
        "# Action Replay DS multi-line block with offset, conditional & patch\n\
         02100300 1337C0DE\n\
         D3000000 02100300\n\
         10000004 0000BEEF\n\
         20000006 0000005A\n\
         D2000000 00000000\n\
         \n\
         52100300 1337C0DE\n\
         02100308 CAFEBABE\n\
         D2000000 00000000\n\
         \n\
         # Raw 32-bit Main RAM freeze\n\
         02100310:32:DEADBEEF\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Nds, Some(rom_path));
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    let cheats = parse_cheat_specs(
        SystemId::Nds,
        &[
            format!("@{}", cheat_file.display()),
            String::from("02100314:8:77"),
        ],
    )
    .unwrap();
    assert_eq!(cheats.table().entries().len(), 6);

    run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("nds")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let nds = m.as_any().downcast_ref::<NdsMachine>().unwrap();
    assert_eq!(read_main_u32(nds, 0x0210_0300), 0x1337_C0DE);
    assert_eq!(read_main_u32(nds, 0x0210_0304) & 0xFFFF, 0xBEEF);
    assert_eq!((read_main_u32(nds, 0x0210_0304) >> 16) & 0xFF, 0x5A);
    assert_eq!(read_main_u32(nds, 0x0210_0308), 0xCAFE_BABE);
    assert_eq!(read_main_u32(nds, 0x0210_0310), 0xDEAD_BEEF);
    assert_eq!(read_main_u32(nds, 0x0210_0314) & 0xFF, 0x77);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn nds_e2e_byo_firmware_and_encrypted_secure_area_gate() {
    let tmp = temp_test_dir("byo-fw");
    let bios7_path = tmp.join("bios7.bin");
    let bios9_path = tmp.join("bios9.bin");
    let fw_path = tmp.join("firmware.bin");
    fs::write(&bios7_path, vec![0u8; BIOS7_BYTES]).unwrap();
    fs::write(&bios9_path, vec![0u8; BIOS9_BYTES]).unwrap();
    fs::write(&fw_path, vec![0u8; VIRTUAL_FIRMWARE_BYTES]).unwrap();

    // Encrypted Secure Area dummy ROM (zero Blowfish keytables!)
    let mut enc_rom = vec![0u8; 0x10000];
    enc_rom[0x020..0x024].copy_from_slice(&0x4000u32.to_le_bytes());
    enc_rom[0x06C..0x06E].copy_from_slice(&0x1234u16.to_le_bytes());
    enc_rom[0x4000..0x4008].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04]);
    let enc_path = tmp.join("encrypted.nds");
    fs::write(&enc_path, &enc_rom).unwrap();

    let factory = DefaultMachineFactory;

    // 1. Default clean-room HLE BIOS rejects encrypted Secure Area ROM cleanly.
    let no_bios = MachineLaunchConfig::new(SystemId::Nds, Some(enc_path.clone()));
    let mut m_hle = factory.create(&no_bios).unwrap();
    let err = mount_launch_assets(&mut *m_hle, &no_bios).unwrap_err();
    assert!(
        matches!(
            err,
            wasmulator_cli::error::CliError::Core(CoreError::EncryptedMediaUnsupported(_))
        ),
        "expected EncryptedMediaUnsupported, got {err:?}"
    );

    // 2. Providing local BYO `nds-bios7`, `nds-bios9`, and `nds-firmware` mounts cleanly.
    let mut with_fw = MachineLaunchConfig::new(SystemId::Nds, Some(enc_path));
    with_fw.bios_slots = vec![
        (String::from("nds-bios7"), bios7_path),
        (String::from("nds-bios9"), bios9_path),
        (String::from("nds-firmware"), fw_path),
    ];
    let mut m_byo = factory.create(&with_fw).unwrap();
    mount_launch_assets(&mut *m_byo, &with_fw).unwrap();
    let nds = m_byo.as_any().downcast_ref::<NdsMachine>().unwrap();
    assert!(nds.bus().bios7.is_some());
    assert!(nds.bus().bios9.is_some());
    assert!(nds.bus().byo_firmware.is_some());

    // 3. Invalid firmware size is rejected cleanly.
    let bad_fw = tmp.join("bad_bios9.bin");
    fs::write(&bad_fw, vec![0u8; 64]).unwrap();
    let smoke_path = tmp.join("smoke.nds");
    fs::write(&smoke_path, build_nds_bench_smoke_rom()).unwrap();
    let mut bad_cfg = MachineLaunchConfig::new(SystemId::Nds, Some(smoke_path));
    bad_cfg.bios_slots = vec![(String::from("nds-bios9"), bad_fw)];
    let mut bad_m = factory.create(&bad_cfg).unwrap();
    assert!(mount_launch_assets(&mut *bad_m, &bad_cfg).is_err());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn nds_e2e_bench_synthetic_and_explicit_rom() {
    let tmp = temp_test_dir("bench");
    let rom_path = tmp.join("bench_rom.nds");
    let json_synth = tmp.join("bench_synth.json");
    let json_rom = tmp.join("bench_rom.json");
    fs::write(&rom_path, build_nds_bench_smoke_rom()).unwrap();

    let factory = DefaultMachineFactory;

    // 1. Synthetic ARM9+ARM7 NDS smoke fallback (`wasmulator bench --system nds` with no `--media`)
    let synth = execute_bench(
        &BenchArgs {
            system: Some(String::from("nds")),
            frames: 60,
            warmup: 5,
            json_out: Some(json_synth.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(synth.system, "nds");
    assert_eq!(synth.media, "nds-synthetic-smoke.nds");
    assert_eq!(synth.frames, 60);
    assert!(synth.fps > 0.0);
    assert!(synth.realtime_multiplier > 0.0);
    assert_ne!(synth.final_frame_hash, "0000000000000000");

    #[cfg(not(debug_assertions))]
    {
        assert!(
            synth.fps >= 300.0 && synth.realtime_multiplier >= 5.0,
            "release NDS bench {:.1} FPS ({:.2}x) fell below >= 5x / >= 300 FPS target",
            synth.fps,
            synth.realtime_multiplier
        );
    }

    let parsed: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_synth).unwrap()).unwrap();
    assert_eq!(parsed.get("system").and_then(|v| v.as_str()), Some("nds"));
    assert!(parsed
        .get("p95_frame_ms")
        .and_then(|v| v.as_f64())
        .is_some());

    // 2. Explicit `.nds` ROM bench with `--system` OMITTED (auto-detected)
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
    assert_eq!(explicit.system, "nds");
    assert_eq!(explicit.final_frame_hash, synth.final_frame_hash);
    assert!(json_rom.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn nds_e2e_test_suite_manifest_and_3d_dual_determinism() {
    // 1. Parse real repository `tests/suites/nds.toml`
    let real_manifest_path = repo_root().join("tests/suites/nds.toml");
    let parsed_real = parse_suite_manifest(&real_manifest_path).unwrap();
    assert_eq!(parsed_real.system, "nds");
    assert_eq!(parsed_real.cases.len(), 2);
    let det = parsed_real.determinism.as_ref().unwrap();
    assert_eq!(det.total_frames, 120);
    assert_eq!(det.save_state_split_frame, 60);
    assert_eq!(det.rewind_frames, 30);

    // 2. Execute self-contained NDS manifest exercising BOTH displays + WGP1 GpuCommandBuffer
    //    3D Dual Determinism (SaveState split-run + stride-6 Rewind) with `tests/movies/nds-smoke.wmov.jsonl`
    let tmp = temp_test_dir("suite");
    let rom_path = tmp.join("smoke.nds");
    fs::write(&rom_path, build_av_3d_save_rom()).unwrap();
    let manifest_path = tmp.join("nds_local.toml");
    let report_json = tmp.join("suite_report.json");
    let smoke_movie = repo_root().join("tests/movies/nds-smoke.wmov.jsonl");

    fs::write(
        &manifest_path,
        format!(
            "schema_version = 1\n\
             system = \"nds\"\n\
             asset_root = \"{}\"\n\n\
             [determinism]\n\
             smoke_rom = \"smoke.nds\"\n\
             smoke_movie = \"{}\"\n\
             nds_3d_scale = 2\n\
             total_frames = 36\n\
             save_state_split_frame = 18\n\
             rewind_frames = 12\n\n\
             [[cases]]\n\
             name = \"nds-smoke-1x\"\n\
             suite = \"nds-synth\"\n\
             category = \"boot\"\n\
             rom = \"smoke.nds\"\n\
             frames = 8\n\
             required = true\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n\
             expected_hash = \"\"\n\n\
             [[cases]]\n\
             name = \"nds-smoke-2x-lcd\"\n\
             suite = \"nds-synth\"\n\
             category = \"gx3d\"\n\
             rom = \"smoke.nds\"\n\
             nds_3d_scale = 2\n\
             nds_lcd_correction = true\n\
             frames = 8\n\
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
    assert_eq!(report.total_cases, 4);
    assert!(
        report.all_required_passed(),
        "NDS test-suite failed: {:?}",
        report.outcomes
    );
    assert!(report.outcomes[0].detail.contains("gpu="));
    assert!(report.outcomes[1].detail.contains("stride=6"));
    assert!(report.outcomes[1].detail.contains("gpu="));
    assert!(report.outcomes[2].detail.contains("gpu_xxhash64="));
    assert!(report_json.is_file());

    // 3. If real `polyrastertest.nds` is present in `local/test-suites`, run `tests/suites/nds.toml` live!
    let real_rom = repo_root().join("local/test-suites/nds/polyrastertest/polyrastertest.nds");
    if real_rom.is_file() {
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
        assert_eq!(real_report.total_cases, 4);
        assert!(
            real_report.all_required_passed(),
            "Real NDS test-suite failed: {:?}",
            real_report.outcomes
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn nds_e2e_gdb_arm_dual_cpu_wire_session_and_repl() {
    let tmp = temp_test_dir("gdb");
    let rom_path = tmp.join("gdb.nds");
    fs::write(&rom_path, build_nds_bench_smoke_rom()).unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Nds, Some(rom_path));
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    let mut wire = Vec::new();
    for cmd in [
        "?",
        "qSupported",
        "qfThreadInfo",
        "qXfer:features:read:target.xml:0,1000",
        "g",
        "Hg2",
        "qC",
        "pf",
        "Hg1",
        "M02100080,4:deadbeef",
        "m02100080,4",
        "Z0,0200000c,4",
        "c",
        "pf",
        "z0,0200000c,4",
        "s",
        "D",
    ] {
        wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
    }

    let mut reader = Cursor::new(wire);
    let mut out = Vec::new();
    serve_gdb_io(&mut *m, &mut reader, &mut out).unwrap();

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

    assert_eq!(replies.len(), 17);
    assert_eq!(replies[0], "S05");
    assert!(replies[1].contains("swbreak+"));
    assert_eq!(replies[2], "m1,2");
    assert!(replies[3].contains("<architecture>arm</architecture>"));
    assert_eq!(replies[4].len(), 136); // 17 * 4 bytes = 68 bytes = 136 hex chars
    assert_eq!(replies[5], "OK");
    assert_eq!(replies[6], "QC2");
    assert_eq!(replies[7], "00003802"); // ARM7 PC = 0x0238_0000 LE
    assert_eq!(replies[8], "OK");
    assert_eq!(replies[9], "OK");
    assert_eq!(replies[10], "deadbeef");
    assert_eq!(replies[11], "OK");
    assert_eq!(replies[12], "S05"); // Hit ARM9 breakpoint at 0x0200_000C
    assert_eq!(replies[13], "0c000002"); // PC = 0x0200_000C LE
    assert_eq!(replies[14], "OK");
    assert_eq!(replies[15], "S05"); // Stepped to 0x0200_0010
    assert_eq!(replies[16], "OK");

    // Interactive REPL smoke: switch between ARM9 and ARM7, disasm, mem, breakpoint, video
    let script = "regs\ncpu 1\nregs\ncpu 0\ndisasm 02000000 3\nmem 02100080 4\nbreak 02000014\nstep 1\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *m, Cursor::new(script), &mut repl_out).unwrap();
    let repl_text = String::from_utf8(repl_out).unwrap();
    assert!(repl_text.contains("CP15_CTRL="));
    assert!(repl_text.contains("Selected CPU #1"));
    assert!(repl_text.contains("$02000000:"));
    assert!(repl_text.contains("DE AD BE EF"));
    assert!(repl_text.contains("Breakpoint #"));
    assert!(repl_text.contains("Video frame="));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn nds_e2e_tui_dual_screen_arm9_arm7_3d_telemetry_layers_and_inputs() {
    let tmp = temp_test_dir("tui");
    let rom_path = tmp.join("tui.nds");
    fs::write(&rom_path, build_av_3d_save_rom()).unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Nds, Some(rom_path));
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    let mut app = TuiApp::new(
        m,
        String::from("tui.nds"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    for _ in 0..3 {
        app.step_frame().unwrap();
    }

    let render_screen = |app: &mut TuiApp| -> String {
        let mut terminal = Terminal::new(TestBackend::new(150, 46)).unwrap();
        let mut vp = None;
        terminal
            .draw(|f| {
                let ui_meta = draw_tui(f, app);
                vp = ui_meta.viewport_inner;
            })
            .unwrap();
        assert!(vp.is_some());
        app.last_viewport_rect = vp;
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

    // 1. Stacked (`256×384`) & Side-by-Side (`512×192`) dual-screen compositing across Kitty/Sixel/HalfBlock
    let stacked = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((stacked.width, stacked.height), (256, 384));
    // Verify TUI viewport composites deterministic software 3D on Engine A (Display 0):
    // corner (0, 0) stays blue 2D backdrop while center (128, 96) contains the red 3D triangle!
    let tui_top_corner = &stacked.pixels[0..4];
    let tui_top_center = &stacked.pixels[(96 * 256 + 128) * 4..(96 * 256 + 128) * 4 + 4];
    assert!(
        tui_top_corner[2] > 240 && tui_top_corner[0] == 0 && tui_top_corner[1] == 0,
        "expected Engine A blue 2D backdrop at corner, got {tui_top_corner:?}"
    );
    assert!(
        tui_top_center[0] > 0 && tui_top_center[1] == 0 && tui_top_center[2] == 0,
        "expected software 3D triangle red pixel at TUI center, got {tui_top_center:?}"
    );
    let kitty_s = encode_kitty_rgba(&stacked.pixels, stacked.width, stacked.height, 64, 24, true);
    assert!(kitty_s.contains("s=256,v=384"));
    let sixel_s = encode_sixel_rgba(&stacked.pixels, stacked.width, stacked.height);
    assert!(sixel_s.contains("\"1;1;256;384"));

    let screen_stacked = render_screen(&mut app);
    assert!(screen_stacked.contains("256x384 Stacked"));
    assert!(screen_stacked.contains("CPU: ARM946E-S (1/2)"));
    assert!(screen_stacked.contains("ARM7TDMI: PC:"));
    assert!(screen_stacked.contains("GX3D: Poly:1 Vert:3"));
    assert!(screen_stacked.contains("SW-3D"));
    assert!(screen_stacked.contains('▀'));

    // Toggle Side-by-Side via `F6`
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(app.nds_side_by_side);
    let sbs = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((sbs.width, sbs.height), (512, 192));
    let kitty_sbs = encode_kitty_rgba(&sbs.pixels, sbs.width, sbs.height, 64, 24, true);
    assert!(kitty_sbs.contains("s=512,v=192"));
    let sixel_sbs = encode_sixel_rgba(&sbs.pixels, sbs.width, sbs.height);
    assert!(sixel_sbs.contains("\"1;1;512;192"));
    let screen_sbs = render_screen(&mut app);
    assert!(screen_sbs.contains("512x192 Side-by-Side"));

    // Toggle back to Stacked via `L`
    app.handle_key(KeyEvent::from(KeyCode::Char('L'))).unwrap();
    assert!(!app.nds_side_by_side);

    // 2. Dual-CPU ARM946E-S / ARM7TDMI switching via `F3`
    assert_eq!(app.inspector_cache.cpu_count, 2);
    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.selected_cpu_id, 1);
    assert_eq!(app.inspector_cache.cpu_label, "ARM7TDMI");
    assert!(!app.inspector_cache.disassembly.is_empty());
    let screen_a7 = render_screen(&mut app);
    assert!(screen_a7.contains("CPU: ARM7TDMI (2/2)"));
    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.selected_cpu_id, 0);

    // 3. All 10 NDS memory regions cycle cleanly via `v`
    let expected_regions = [
        "MAIN_RAM",
        "ITCM",
        "DTCM",
        "SH_WRAM",
        "ARM7_WRAM",
        "VRAM",
        "PALETTE",
        "OAM",
        "ARM9_BUS",
        "ARM7_BUS",
    ];
    for expected in expected_regions {
        assert_eq!(
            app.inspector_cache.regions[app.selected_region_idx].name,
            expected
        );
        app.handle_key(KeyEvent::from(KeyCode::Char('v'))).unwrap();
    }

    // 4. Main Engine A (`5..9`) & Sub Engine B (`Alt+1..Alt+5` & `F11`) BG0..BG3/OBJ layer toggles
    assert_eq!(app.nds_layer_mask_a, layer_mask::ALL);
    assert_eq!(app.nds_layer_mask_b, layer_mask::ALL);
    for (ch, bit) in [
        ('5', layer_mask::BG0),
        ('6', layer_mask::BG1),
        ('7', layer_mask::BG2),
        ('8', layer_mask::BG3),
        ('9', layer_mask::OBJ),
    ] {
        app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
        assert_eq!(app.nds_layer_mask_a & bit, 0);
        app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
        assert_ne!(app.nds_layer_mask_a & bit, 0);
    }
    app.handle_key(KeyEvent::new(KeyCode::Char('1'), KeyModifiers::ALT))
        .unwrap();
    assert_eq!(app.nds_layer_mask_b & layer_mask::BG0, 0);
    app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
    assert!(app.nds_layer_target_sub);
    app.handle_key(KeyEvent::from(KeyCode::Char('5'))).unwrap();
    assert_ne!(app.nds_layer_mask_b & layer_mask::BG0, 0);

    // 5. All 13 NDS pad buttons (incl. `l` Lid Close) + Synthetic Touch (`t` + Shift+Arrows + Mouse) + Mic Blow (`k`/`K`)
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
            "NDS pad bit 0x{expected_bit:X} must activate for {code:?}"
        );
    }

    // 13th button: Lid Close (`l`)
    app.handle_key(KeyEvent::from(KeyCode::Char('l'))).unwrap();
    app.step_frame().unwrap();
    assert_ne!(app.current_input.pad_buttons[0] & button_bits::LID, 0);
    app.handle_key(KeyEvent::from(KeyCode::Char('l'))).unwrap();
    app.step_frame().unwrap();
    assert_eq!(app.current_input.pad_buttons[0] & button_bits::LID, 0);

    // Synthetic Touch (`t` + `Shift+Right` / `Shift+Down`)
    app.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::SHIFT))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::SHIFT))
        .unwrap();
    app.handle_key(KeyEvent::from(KeyCode::Char('t'))).unwrap();
    app.step_frame().unwrap();
    assert_eq!(
        app.current_input.pointer_flags,
        pointer_flags::ACTIVE | (1 << pointer_flags::DISPLAY_ID_SHIFT)
    );
    assert_eq!(app.current_input.pointer_x, 136);
    assert_eq!(app.current_input.pointer_y, 104);
    assert_eq!(app.current_input.pointer_buttons, 1);

    // Terminal MouseEvent on lower half of stacked viewport updates NDS Touch coordinates
    let _ = render_screen(&mut app);
    let vp = app.last_viewport_rect.unwrap();
    app.handle_mouse(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: vp.x + vp.width / 2,
        row: vp.y + (vp.height * 3) / 4,
        modifiers: KeyModifiers::NONE,
    });
    assert!(app.nds_touch_active);
    app.handle_mouse(MouseEvent {
        kind: MouseEventKind::Up(MouseButton::Left),
        column: vp.x + vp.width / 2,
        row: vp.y + (vp.height * 3) / 4,
        modifiers: KeyModifiers::NONE,
    });
    assert!(!app.nds_touch_active);

    // Synthetic Mic Blow pulse (`k`) & latch (`K`)
    app.handle_key(KeyEvent::from(KeyCode::Char('k'))).unwrap();
    app.step_frame().unwrap();
    assert_eq!(app.current_input.mic_flags, mic_flags::SYNTHETIC_BLOW);
    assert_eq!(app.current_input.mic_level, 200);
    app.handle_key(KeyEvent::from(KeyCode::Char('K'))).unwrap();
    assert!(app.nds_mic_blow_latched);
    app.handle_key(KeyEvent::from(KeyCode::Char('K'))).unwrap();
    assert!(!app.nds_mic_blow_latched);

    // 6. SaveState (`F5`/`F9`) & stride-6 Rewind (`r`) in TUI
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
fn nds_e2e_large_rom_over_64mib_chunked_file_streaming_without_oom() {
    let tmp = temp_test_dir("stream-96mib");
    let big_rom_path = tmp.join("big_96mib.nds");

    let arm9_base = 0x0200_0000u32;
    let arm7_base = 0x0238_0000u32;

    // ARM9 issues Gamecard `0xB7` read at 80 MiB (`0x0500_0000`) -> stores 32-bit word at `0x0210_0400`
    let mut a9 = ArmAsm::new(arm9_base);
    a9.ldr_lit(4, 0x0400_01A0);
    a9.ldr_lit(1, 0x8000);
    a9.str16(1, 4, 0x00); // AUXSPICNT = Slot Enable
                          // Command `0xB7 05 00 00 00 00 00 00` -> little-endian lo = `0x0000_05B7`, hi = 0
    a9.ldr_lit(1, 0x0000_05B7);
    a9.str32(1, 4, 0x08);
    a9.mov_imm(1, 0);
    a9.str32(1, 4, 0x0C);
    a9.ldr_lit(1, (1 << 31) | (1 << 24)); // Start | 512 bytes
    a9.str32(1, 4, 0x04);
    a9.ldr_lit(5, 0x0410_0010); // GAMECARD_DATA
    a9.ldr32(2, 5, 0);
    a9.ldr_lit(6, 0x0210_0400);
    a9.str32(2, 6, 0);
    let h9 = a9.pc();
    a9.swi(0x06);
    a9.b(h9);

    let mut a7 = ArmAsm::new(arm7_base);
    let h7 = a7.pc();
    a7.swi(0x06);
    a7.b(h7);

    let mut base_rom = build_nds_rom(
        "BIG_96MIB",
        arm9_base,
        &a9.finish(),
        arm7_base,
        &a7.finish(),
    );
    // Update nominal chip size byte (128 KiB << 10 = 128 MiB) & recompute CRC-16
    base_rom[0x014] = 10;
    let crc = crc16_nds(0xFFFF, &base_rom[0..0x15E]);
    base_rom[0x15E..0x160].copy_from_slice(&crc.to_le_bytes());

    // Create a 96 MiB sparse file on disk without allocating 96 MiB in RAM!
    let total_size = 96u64 * 1024 * 1024;
    let deep_offset = 0x0500_0000u64; // 80 MiB
    let deep_magic = 0x574D_4C54u32; // "TLMW" LE
    {
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&big_rom_path)
            .unwrap();
        f.write_all(&base_rom).unwrap();
        f.set_len(total_size).unwrap();
        f.seek(SeekFrom::Start(deep_offset)).unwrap();
        f.write_all(&deep_magic.to_le_bytes()).unwrap();
        f.flush().unwrap();
    }
    assert_eq!(fs::metadata(&big_rom_path).unwrap().len(), total_size);

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Nds, Some(big_rom_path));
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("nds")),
            frames: Some(2),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();

    let nds = m.as_any().downcast_ref::<NdsMachine>().unwrap();
    assert_eq!(
        read_main_u32(nds, 0x0210_0400),
        deep_magic,
        "80 MiB offset word must stream cleanly via FileBlockStorage + 64 KiB LRU"
    );
    let cart = nds.bus().cart.as_ref().unwrap();
    assert_eq!(cart.rom_len(), total_size);
    assert!(
        cart.cache_stats().resident_blocks <= 16,
        "96 MiB ROM must only page in touched 64 KiB blocks (got {} resident blocks)",
        cart.cache_stats().resident_blocks
    );

    let _ = fs::remove_dir_all(&tmp);
}

/// Builds a minimal NDS ROM that sets `POWCNT1` (`0x0400_0304`), paints Engine A blue (`0x7C00`)
/// and Engine B green (`0x03E0`), and submits a bright red (`0x001F`) opaque GX 3D triangle
/// covering the center `(128, 96)` of Engine A's target display.
fn build_3d_target_display_rom(powcnt1: u16) -> Vec<u8> {
    let arm9_base = 0x0200_0000u32;
    let arm7_base = 0x0238_0000u32;

    let mut a9 = ArmAsm::new(arm9_base);

    // 1. POWCNT1 (bit 15 = 1 -> Engine A + 3D on Display 0 Top; bit 15 = 0 -> Display 1 Bottom)
    a9.ldr_lit(0, 0x0400_0304);
    a9.ldr_lit(1, u32::from(powcnt1));
    a9.str16(1, 0, 0);

    // 2. Engine A backdrop = blue (0x7C00), Engine B backdrop = green (0x03E0)
    a9.ldr_lit(0, 0x0500_0000);
    a9.ldr_lit(1, 0x7C00);
    a9.str16(1, 0, 0);
    a9.ldr_lit(0, 0x0500_0400);
    a9.ldr_lit(1, 0x03E0);
    a9.str16(1, 0, 0);

    // 3. DISPCNT_A = Mode 1 | BG0 | BG0_3D (0x0001_0108), DISPCNT_B = Mode 1 (0x0001_0000)
    a9.ldr_lit(0, 0x0400_0000);
    a9.ldr_lit(1, 0x0001_0108);
    a9.str32(1, 0, 0);
    a9.mov_imm(1, 1 << 3);
    a9.str16(1, 0, 4); // DISPSTAT9 VBlank IRQ
    a9.ldr_lit(0, 0x0400_1000);
    a9.ldr_lit(1, 0x0001_0000);
    a9.str32(1, 0, 0);
    a9.ldr_lit(0, 0x0400_0210);
    a9.mov_imm(1, 1);
    a9.str32(1, 0, 0); // IE9 = VBlank

    // 4. GX 3D identity matrices + full 256×192 viewport
    a9.ldr_lit(4, 0x0400_0400);
    a9.mov_imm(2, 0);
    a9.str32(2, 4, 0x10 << 2); // MTX_MODE = Projection
    a9.str32(2, 4, 0x15 << 2); // MTX_IDENTITY
    a9.mov_imm(1, 2);
    a9.str32(1, 4, 0x10 << 2); // MTX_MODE = Position+Vector
    a9.str32(2, 4, 0x15 << 2); // MTX_IDENTITY
    a9.ldr_lit(1, (191 << 24) | (255 << 16));
    a9.str32(1, 4, 0x60 << 2); // VIEWPORT (0, 0, 255, 191)

    // 5. Per-frame bright red opaque triangle covering center (128, 96)
    let loop9 = a9.pc();
    a9.str32(2, 4, 0x40 << 2); // BEGIN_VTXS
    a9.mov_imm(3, 0x1F);
    a9.str32(3, 4, 0x20 << 2); // COLOR = bright red (RGB555 0x001F)
    a9.ldr_lit(3, (31 << 16) | (3 << 6)); // POLYGON_ATTR: alpha=31, front+back faces
    a9.str32(3, 4, 0x29 << 2);
    a9.ldr_lit(
        3,
        ((-2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
    );
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(
        3,
        ((2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
    );
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(3, ((2048i16 as u16) as u32) << 16);
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.str32(2, 4, 0x41 << 2); // END_VTXS
    a9.str32(2, 4, 0x50 << 2); // SWAP_BUFFERS
    a9.swi(0x05); // VBlankIntrWait
    a9.b(loop9);

    let mut a7 = ArmAsm::new(arm7_base);
    let h7 = a7.pc();
    a7.swi(0x06);
    a7.b(h7);

    build_nds_rom(
        "CLI_NDS_3D",
        arm9_base,
        &a9.finish(),
        arm7_base,
        &a7.finish(),
    )
}

#[test]
fn nds_e2e_run_dump_frame_renders_software_3d_and_dump_gpu_writes_wgp1() {
    let tmp = temp_test_dir("sw3d-and-wgp1");
    let rom_top_path = tmp.join("3d_top.nds");
    let rom_bot_path = tmp.join("3d_bottom.nds");
    fs::write(&rom_top_path, build_3d_target_display_rom(0x820F)).unwrap();
    fs::write(&rom_bot_path, build_3d_target_display_rom(0x020F)).unwrap();

    let factory = DefaultMachineFactory;
    let png_top = tmp.join("top_sw3d.png");
    let png_bot = tmp.join("bottom_sw3d.png");
    let gpu_a = tmp.join("stream_a.wgp1");
    let gpu_b = tmp.join("stream_b.wgp1");

    // 1. `--dump-frame` WITHOUT `--dump-gpu` renders software 3D on Display 0 (POWCNT1 bit 15 = 1)
    let rep_top = execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_top_path.display().to_string()],
            frames: Some(4),
            dump_frame: Some(png_top.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_top.system, SystemId::Nds);
    assert!(rep_top.final_gpu_hash.is_none());
    assert_eq!(rep_top.gpu_command_bytes, 0);

    let img_top = read_rgba_png(&png_top).unwrap();
    assert_eq!((img_top.width, img_top.height), (256, 384));
    let px = |img: &wasmulator_cli::media_io::RgbaImage, x: usize, y: usize| -> [u8; 4] {
        let off = (y * (img.width as usize) + x) * 4;
        [
            img.pixels[off],
            img.pixels[off + 1],
            img.pixels[off + 2],
            img.pixels[off + 3],
        ]
    };
    let top_corner = px(&img_top, 0, 0);
    let top_center = px(&img_top, 128, 96);
    let bot_center = px(&img_top, 128, 192 + 96);
    assert!(
        top_corner[0] == 0 && top_corner[1] == 0 && top_corner[2] > 240,
        "expected Engine A blue 2D backdrop at top corner, got {top_corner:?}"
    );
    assert!(
        top_center[0] > 240 && top_center[1] == 0 && top_center[2] == 0,
        "expected bright red software-3D triangle at top center, got {top_center:?}"
    );
    assert!(
        bot_center[0] == 0 && bot_center[1] > 240 && bot_center[2] == 0,
        "expected Engine B green 2D backdrop at bottom center, got {bot_center:?}"
    );

    // 2. `--dump-frame` WITHOUT `--dump-gpu` honors POWCNT1 bit 15 = 0 (3D on Display 1 Bottom)
    let rep_bot = execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_bot_path.display().to_string()],
            frames: Some(4),
            dump_frame: Some(png_bot.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_bot.system, SystemId::Nds);
    assert!(rep_bot.final_gpu_hash.is_none());
    assert_eq!(rep_bot.gpu_command_bytes, 0);

    let img_bot = read_rgba_png(&png_bot).unwrap();
    assert_eq!((img_bot.width, img_bot.height), (256, 384));
    let swapped_top_center = px(&img_bot, 128, 96);
    let swapped_bot_corner = px(&img_bot, 0, 192);
    let swapped_bot_center = px(&img_bot, 128, 192 + 96);
    assert!(
        swapped_top_center[0] == 0 && swapped_top_center[1] > 240 && swapped_top_center[2] == 0,
        "expected Engine B green 2D backdrop on top screen when POWCNT1 bit 15 = 0, got {swapped_top_center:?}"
    );
    assert!(
        swapped_bot_corner[0] == 0 && swapped_bot_corner[1] == 0 && swapped_bot_corner[2] > 240,
        "expected Engine A blue 2D backdrop at bottom corner when POWCNT1 bit 15 = 0, got {swapped_bot_corner:?}"
    );
    assert!(
        swapped_bot_center[0] > 240 && swapped_bot_center[1] == 0 && swapped_bot_center[2] == 0,
        "expected bright red software-3D triangle on bottom screen when POWCNT1 bit 15 = 0, got {swapped_bot_center:?}"
    );

    // 3. `--dump-gpu` continues emitting the deterministic, bit-exact `WGP1` binary stream
    let rep_gpu_a = execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_top_path.display().to_string()],
            frames: Some(4),
            dump_gpu: Some(gpu_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep_gpu_b = execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_top_path.display().to_string()],
            frames: Some(4),
            dump_gpu: Some(gpu_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert!(rep_gpu_a.final_gpu_hash.is_some());
    assert!(rep_gpu_a.gpu_command_bytes > 0);
    assert_eq!(rep_gpu_a.final_gpu_hash, rep_gpu_b.final_gpu_hash);
    assert_ne!(
        rep_top.final_frame_hash, rep_gpu_a.final_frame_hash,
        "software 3D frame hash without --dump-gpu must differ from 2D-only --dump-gpu capture"
    );

    let bytes_a = fs::read(&gpu_a).unwrap();
    let bytes_b = fs::read(&gpu_b).unwrap();
    assert!(bytes_a.starts_with(b"WGP1"));
    let cmp = compare_gpu_commands(&bytes_a, &bytes_b).unwrap();
    assert!(cmp.passed && cmp.exact_match, "{}", cmp.summary);
    assert!(cmp.actual_commands >= 10);

    let _ = fs::remove_dir_all(&tmp);
}
