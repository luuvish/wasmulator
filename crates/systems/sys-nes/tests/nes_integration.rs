// SPDX-License-Identifier: MIT
//! Comprehensive integration & verification test suite for `wasmulator-nes`:
//! - Real `nestest.nes` + `nestest.log` (all 8,991 instructions, PC/OP/A/X/Y/P/SP/CYC)
//! - Real Blargg CPU / PPU / APU / MMC3 open test ROM suites in `local/test-suites/`
//! - Unit tests for EVERY ONE of the 20+ v1 mappers (banking, mirroring, IRQs, expansion audio)
//! - Copy-on-Write Game Genie ROM cheat patching
//! - SaveState split-run determinism & Rewind round-trip determinism (video + audio + state)
//! - DebugInspector, PAL timing, overscan crop, custom `.pal`, WasmulatorNes Hybrid ABI
//! - Native release throughput benchmark check (>= 20x realtime = >= 1200 FPS)

use std::path::{Path, PathBuf};
use std::time::Instant;

use wasmulator_core_api::{
    button_bits, BreakpointKind, CheatEntry, CheatKind, CheatTable, CpuTraceRecord, DebugProbe,
    FrameContext, InputFrame, Machine, MemoryBlockStorage, NullAudioSink, OwnedFramebuffer,
    ResetKind, VecAudioSink,
};
use wasmulator_nes::cartridge::{Mirroring, INES_MAGIC};
use wasmulator_nes::mappers::{Cartridge, Mapper, PrgPageMapping};
use wasmulator_nes::{NesConfig, NesMachine, NesRegion, WasmulatorNes, NES_SCHEMA_VERSION};
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy,
};

fn test_suites_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local/test-suites/nes")
}

/// Builds a synthetic valid iNES 1.0 (or NES 2.0 when `submapper.is_some()`) ROM image.
fn build_synthetic_ines(
    mapper_id: u16,
    submapper: Option<u8>,
    prg_16k_banks: usize,
    chr_8k_banks: usize,
    vertical_mirroring: bool,
    has_battery: bool,
) -> Vec<u8> {
    let mut rom = Vec::new();
    let mut header = [0u8; 16];
    header[0..4].copy_from_slice(&INES_MAGIC);
    header[4] = (prg_16k_banks & 0xFF) as u8;
    header[5] = (chr_8k_banks & 0xFF) as u8;
    header[6] = ((mapper_id as u8 & 0x0F) << 4)
        | if vertical_mirroring { 0x01 } else { 0x00 }
        | if has_battery { 0x02 } else { 0x00 };
    header[7] = (mapper_id as u8 & 0xF0) | if submapper.is_some() { 0x08 } else { 0x00 };
    if let Some(sub) = submapper {
        header[8] = ((sub & 0x0F) << 4) | (((mapper_id >> 8) as u8) & 0x0F);
        header[10] = 0x70; // 8 KiB PRG-NVRAM
    }
    rom.extend_from_slice(&header);

    // Fill each 8 KiB PRG slice with a unique recognizable tag byte (`bank8_idx as u8`).
    let total_prg = prg_16k_banks * 16 * 1024;
    let mut prg = vec![0xEAu8; total_prg]; // NOP
    for bank8 in 0..(total_prg / 8192) {
        let base = bank8 * 8192;
        prg[base] = (bank8 as u8) ^ 0xA0;
        prg[base + 1] = bank8 as u8;
    }
    // Reset vector -> $8000 (infinite JMP $8000 at last bank if desired; place JMP $FF00 at end)
    if total_prg >= 6 {
        let end = total_prg;
        prg[end - 6] = 0x00;
        prg[end - 5] = 0x80; // NMI
        prg[end - 4] = 0x00;
        prg[end - 3] = 0x80; // RESET -> $8000
        prg[end - 2] = 0x00;
        prg[end - 1] = 0x80; // IRQ
    }
    rom.extend_from_slice(&prg);

    // Fill each 1 KiB CHR slice with its 1 KiB bank index tag.
    let total_chr = chr_8k_banks * 8 * 1024;
    let mut chr = vec![0u8; total_chr];
    for bank1 in 0..(total_chr / 1024) {
        let base = bank1 * 1024;
        chr[base] = (bank1 as u8) ^ 0x50;
        chr[base + 1] = bank1 as u8;
    }
    rom.extend_from_slice(&chr);
    rom
}

struct TraceCapture {
    last: Option<CpuTraceRecord>,
}

impl DebugProbe for TraceCapture {
    fn on_cpu_trace(&mut self, record: &CpuTraceRecord) {
        self.last = Some(*record);
    }
}

fn read_cpu_byte(m: &mut NesMachine, addr: u16) -> u8 {
    let mut b = [0u8; 1];
    m.inspector()
        .unwrap()
        .read_memory(2, u32::from(addr), &mut b);
    b[0]
}

fn read_cpu_cstr(m: &mut NesMachine, addr: u16) -> String {
    let mut buf = [0u8; 2048];
    let n = m
        .inspector()
        .unwrap()
        .read_memory(2, u32::from(addr), &mut buf);
    let end = buf[..n].iter().position(|&c| c == 0).unwrap_or(n);
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn read_nametable_ascii(m: &mut NesMachine) -> String {
    let mut buf = [0u8; 2048];
    let n = m.inspector().unwrap().read_memory(3, 0, &mut buf);
    let mut s = String::with_capacity(n);
    for &b in &buf[..n] {
        if (0x20..=0x7E).contains(&b) {
            s.push(b as char);
        } else {
            s.push(' ');
        }
    }
    s
}

/// Runs a Blargg `$6000`-protocol ROM and returns `(passed, status, message)`.
fn run_blargg_6000(rom_path: &Path, max_frames: u32) -> (bool, u8, String) {
    let rom = std::fs::read(rom_path).expect("read test ROM");
    let mut m = NesMachine::new();
    m.load_rom_bytes(&rom).expect("mount ROM");

    let mut fb = OwnedFramebuffer::new_single(256, 240);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    let mut sig_seen = false;
    let mut reset_countdown: Option<u32> = None;

    for frame in 1..=max_frames {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        m.run_frame(&mut ctx).unwrap();

        if let Some(rem) = reset_countdown.as_mut() {
            if *rem <= 1 {
                reset_countdown = None;
                m.reset(ResetKind::Soft);
            } else {
                *rem -= 1;
            }
            continue;
        }

        let s1 = read_cpu_byte(&mut m, 0x6001);
        let s2 = read_cpu_byte(&mut m, 0x6002);
        let s3 = read_cpu_byte(&mut m, 0x6003);
        if [s1, s2, s3] == [0xDE, 0xB0, 0x61] {
            sig_seen = true;
        }
        if !sig_seen {
            continue;
        }

        let status = read_cpu_byte(&mut m, 0x6000);
        if status == 0x80 {
            continue;
        }
        if status == 0x81 {
            reset_countdown = Some(6);
            continue;
        }
        let text = read_cpu_cstr(&mut m, 0x6004);
        let passed = status == 0x00 && text.to_ascii_lowercase().contains("passed");
        return (
            passed,
            status,
            format!(
                "frame {frame}: status=0x{status:02X} text={:?}",
                text.trim()
            ),
        );
    }

    let text = read_cpu_cstr(&mut m, 0x6004);
    let nt = read_nametable_ascii(&mut m);
    let nt_short: String = nt
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(120)
        .collect();
    let pc = m
        .inspector()
        .unwrap()
        .read_registers(0)
        .into_iter()
        .find(|r| r.name == "PC")
        .map_or(0, |r| r.value);
    (
        false,
        0xFF,
        format!(
            "TIMEOUT after {max_frames} frames (pc=${pc:04X}, sig={sig_seen}, status=0x{:02X}, text={:?}, nt={:?})",
            read_cpu_byte(&mut m, 0x6000),
            text.trim(),
            nt_short
        ),
    )
}

/// Runs a legacy 2005 Blargg screen-rendered ROM and checks nametable ASCII text.
fn run_blargg_screen(rom_path: &Path, frames: u32, needle: &str) -> (bool, String) {
    let rom = std::fs::read(rom_path).expect("read screen test ROM");
    let mut m = NesMachine::new();
    m.load_rom_bytes(&rom).expect("mount ROM");

    let mut fb = OwnedFramebuffer::new_single(256, 240);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    for f in 0..frames {
        fb.begin_frame();
        let mut ctx =
            FrameContext::new(&input, &mut fb, &mut audio).with_present_video(f + 1 == frames);
        m.run_frame(&mut ctx).unwrap();
    }

    let text = read_nametable_ascii(&mut m);
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (text.contains(needle), collapsed)
}

#[test]
fn nestest_golden_log_full_8991_lines() {
    let root = test_suites_root();
    let rom_path = root.join("nestest/nestest.nes");
    let log_path = root.join("nestest/nestest.log");
    if !rom_path.is_file() || !log_path.is_file() {
        return;
    }

    let rom = std::fs::read(&rom_path).unwrap();
    let log = std::fs::read_to_string(&log_path).unwrap();

    let mut m = NesMachine::new();
    m.load_rom_bytes(&rom).unwrap();
    assert!(m.inspector().unwrap().write_register(0, "PC", 0xC000));

    let mut fb = OwnedFramebuffer::new_single(256, 240);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    let mut lines_checked = 0usize;
    for (idx, line) in log.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let exp_pc = u32::from_str_radix(&line[0..4], 16).unwrap();
        let exp_op = u32::from_str_radix(&line[6..8], 16).unwrap();
        let a_pos = line.find("A:").unwrap();
        let exp_a = u32::from_str_radix(&line[a_pos + 2..a_pos + 4], 16).unwrap();
        let x_pos = line.find("X:").unwrap();
        let exp_x = u32::from_str_radix(&line[x_pos + 2..x_pos + 4], 16).unwrap();
        let y_pos = line.find("Y:").unwrap();
        let exp_y = u32::from_str_radix(&line[y_pos + 2..y_pos + 4], 16).unwrap();
        let p_pos = line.find("P:").unwrap();
        let exp_p = u32::from_str_radix(&line[p_pos + 2..p_pos + 4], 16).unwrap();
        let sp_pos = line.find("SP:").unwrap();
        let exp_sp = u32::from_str_radix(&line[sp_pos + 3..sp_pos + 5], 16).unwrap();
        let cyc_pos = line.find("CYC:").unwrap();
        let exp_cyc: u64 = line[cyc_pos + 4..].trim().parse().unwrap();

        let mut probe = TraceCapture { last: None };
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        m.step_instruction(&mut ctx, Some(&mut probe)).unwrap();
        let act = probe.last.expect("trace emitted");

        assert_eq!(
            (
                act.pc,
                act.opcode,
                act.regs[0],
                act.regs[1],
                act.regs[2],
                act.flags,
                act.regs[3],
                act.cycle
            ),
            (exp_pc, exp_op, exp_a, exp_x, exp_y, exp_p, exp_sp, exp_cyc),
            "nestest divergence at line {}: {line}",
            idx + 1
        );
        lines_checked += 1;
    }

    assert_eq!(lines_checked, 8991);
    assert_eq!(read_cpu_byte(&mut m, 0x0002), 0x00, "nestest $0002 status");
    assert_eq!(read_cpu_byte(&mut m, 0x0003), 0x00, "nestest $0003 status");
}

#[test]
fn blargg_cpu_ppu_apu_mmc3_suites() {
    let root = test_suites_root();
    if !root.is_dir() {
        return;
    }

    let cases_6000: &[(&str, &str, u32)] = &[
        // CPU
        (
            "instr_test-v5 official",
            "blargg-cpu/instr_test-v5/official_only.nes",
            2400,
        ),
        (
            "instr_test-v5 all",
            "blargg-cpu/instr_test-v5/all_instrs.nes",
            3000,
        ),
        (
            "instr_timing",
            "blargg-cpu/instr_timing/instr_timing.nes",
            1800,
        ),
        (
            "cpu_interrupts_v2",
            "blargg-cpu/cpu_interrupts_v2/cpu_interrupts.nes",
            1200,
        ),
        // PPU VBL/NMI
        (
            "ppu 01-vbl_basics",
            "blargg-ppu/ppu_vbl_nmi/01-vbl_basics.nes",
            600,
        ),
        (
            "ppu 02-vbl_set_time",
            "blargg-ppu/ppu_vbl_nmi/02-vbl_set_time.nes",
            600,
        ),
        (
            "ppu 03-vbl_clear_time",
            "blargg-ppu/ppu_vbl_nmi/03-vbl_clear_time.nes",
            600,
        ),
        (
            "ppu 04-nmi_control",
            "blargg-ppu/ppu_vbl_nmi/04-nmi_control.nes",
            600,
        ),
        (
            "ppu 05-nmi_timing",
            "blargg-ppu/ppu_vbl_nmi/05-nmi_timing.nes",
            600,
        ),
        (
            "ppu_vbl_nmi combined",
            "blargg-ppu/ppu_vbl_nmi/ppu_vbl_nmi.nes",
            1800,
        ),
        // APU
        ("apu 1-len_ctr", "blargg-apu/apu_test/1-len_ctr.nes", 600),
        (
            "apu 2-len_table",
            "blargg-apu/apu_test/2-len_table.nes",
            600,
        ),
        ("apu 3-irq_flag", "blargg-apu/apu_test/3-irq_flag.nes", 600),
        ("apu 4-jitter", "blargg-apu/apu_test/4-jitter.nes", 600),
        (
            "apu 5-len_timing",
            "blargg-apu/apu_test/5-len_timing.nes",
            600,
        ),
        (
            "apu 6-irq_flag_timing",
            "blargg-apu/apu_test/6-irq_flag_timing.nes",
            600,
        ),
        (
            "apu 7-dmc_basics",
            "blargg-apu/apu_test/7-dmc_basics.nes",
            600,
        ),
        (
            "apu 8-dmc_rates",
            "blargg-apu/apu_test/8-dmc_rates.nes",
            600,
        ),
        (
            "apu_test combined",
            "blargg-apu/apu_test/apu_test.nes",
            1800,
        ),
        // MMC3
        ("mmc3 1-clocking", "blargg-mmc3/1-clocking.nes", 600),
        ("mmc3 2-details", "blargg-mmc3/2-details.nes", 600),
        ("mmc3 3-A12_clocking", "blargg-mmc3/3-A12_clocking.nes", 600),
        (
            "mmc3 4-scanline_timing",
            "blargg-mmc3/4-scanline_timing.nes",
            600,
        ),
        ("mmc3 5-MMC3 (Rev B)", "blargg-mmc3/5-MMC3.nes", 600),
    ];

    let cases_screen: &[(&str, &str, u32, &str)] = &[
        (
            "cpu_dummy_reads",
            "blargg-cpu/cpu_dummy_reads/cpu_dummy_reads.nes",
            300,
            "Passed",
        ),
        (
            "branch 1.Basics",
            "blargg-cpu/branch_timing_tests/1.Branch_Basics.nes",
            180,
            "PASSED",
        ),
        (
            "branch 2.Backward",
            "blargg-cpu/branch_timing_tests/2.Backward_Branch.nes",
            180,
            "PASSED",
        ),
        (
            "branch 3.Forward",
            "blargg-cpu/branch_timing_tests/3.Forward_Branch.nes",
            180,
            "PASSED",
        ),
        (
            "ppu2005 palette_ram",
            "blargg-ppu/ppu_2005/palette_ram.nes",
            180,
            "$01",
        ),
        (
            "ppu2005 sprite_ram",
            "blargg-ppu/ppu_2005/sprite_ram.nes",
            180,
            "$01",
        ),
        (
            "ppu2005 vbl_clear_time",
            "blargg-ppu/ppu_2005/vbl_clear_time.nes",
            180,
            "$01",
        ),
        (
            "ppu2005 vram_access",
            "blargg-ppu/ppu_2005/vram_access.nes",
            180,
            "$01",
        ),
        (
            "sprite_hit 01.basics",
            "blargg-ppu/sprite_hit/01.basics.nes",
            180,
            "PASSED",
        ),
        (
            "sprite_hit 02.alignment",
            "blargg-ppu/sprite_hit/02.alignment.nes",
            180,
            "PASSED",
        ),
        (
            "sprite_hit 05.left_clip",
            "blargg-ppu/sprite_hit/05.left_clip.nes",
            180,
            "PASSED",
        ),
        (
            "sprite_hit 06.right_edge",
            "blargg-ppu/sprite_hit/06.right_edge.nes",
            180,
            "PASSED",
        ),
        (
            "sprite_hit 09.timing_basics",
            "blargg-ppu/sprite_hit/09.timing_basics.nes",
            180,
            "PASSED",
        ),
        (
            "sprite_overflow 1.Basics",
            "blargg-ppu/sprite_overflow/1.Basics.nes",
            180,
            "PASSED",
        ),
    ];

    let mut failures = Vec::new();
    for &(name, rel, frames) in cases_6000 {
        let path = root.join(rel);
        if !path.is_file() {
            continue;
        }
        let (ok, _status, detail) = run_blargg_6000(&path, frames);
        if !ok {
            failures.push(format!("FAIL [{name}]: {detail}"));
        }
    }
    for &(name, rel, frames, needle) in cases_screen {
        let path = root.join(rel);
        if !path.is_file() {
            continue;
        }
        let (ok, text) = run_blargg_screen(&path, frames, needle);
        if !ok {
            failures.push(format!("FAIL [{name}]: expected {needle:?}, got {text:?}"));
        }
    }

    assert!(
        failures.is_empty(),
        "Blargg suite failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn all_20_plus_v1_mappers_unit_coverage() {
    let ciram = vec![0u8; 4096];

    // 0: NROM (16 KiB mirrored)
    {
        let rom = build_synthetic_ines(0, None, 1, 1, true, false);
        let cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        assert_eq!(cart.mapper.mirroring(), Mirroring::Vertical);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(0)
        );
        assert_eq!(
            cart.mapper
                .prg_page_mapping(12, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(0)
        );
    }

    // 1: MMC1 (SxROM: serial shift, consecutive-cycle ignore, mirroring, PRG/CHR modes)
    {
        let rom = build_synthetic_ines(1, None, 8, 4, false, true);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        let write_mmc1 = |cart: &mut Cartridge, addr: u16, val: u8, cyc: &mut u64| {
            for bit in 0..5 {
                *cyc += 4;
                cart.cpu_write(addr, (val >> bit) & 1, *cyc);
            }
        };
        let mut cyc = 10u64;
        // Write control = 0x1E (4K CHR, PRG mode 3, Vertical mirroring = 2)
        write_mmc1(&mut cart, 0x8000, 0x1E, &mut cyc);
        assert_eq!(cart.mapper.mirroring(), Mirroring::Vertical);
        // Test consecutive-cycle write ignore
        cyc += 1;
        cart.cpu_write(0x8000, 0x80, cyc); // ignored because delta == 1!
        assert_eq!(cart.mapper.mirroring(), Mirroring::Vertical);
        // Select PRG bank 3 at $8000
        write_mmc1(&mut cart, 0xE000, 3, &mut cyc);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(3 * 16384)
        );
        // Select CHR0 = 2, CHR1 = 5
        write_mmc1(&mut cart, 0xA000, 2, &mut cyc);
        write_mmc1(&mut cart, 0xC000, 5, &mut cyc);
        assert_eq!(cart.peek_chr(0x0001, &ciram, false), 8); // 2 * 4K = bank1 #8
        assert_eq!(cart.peek_chr(0x1001, &ciram, false), 20); // 5 * 4K = bank1 #20
    }

    // 2: UxROM
    {
        let rom = build_synthetic_ines(2, None, 8, 0, true, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 5, 10);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(5 * 16384)
        );
        assert_eq!(
            cart.mapper
                .prg_page_mapping(12, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(7 * 16384)
        );
    }

    // 3: CNROM
    {
        let rom = build_synthetic_ines(3, None, 2, 4, false, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 2, 10);
        assert_eq!(cart.peek_chr(0x0001, &ciram, false), 16); // bank8 #2 -> bank1 #16
    }

    // 4: MMC3 (banking + A12 IRQ)
    {
        let rom = build_synthetic_ines(4, None, 8, 4, true, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 6, 10);
        cart.cpu_write(0x8001, 5, 14);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(5 * 8192)
        );
        cart.cpu_write(0xC000, 1, 20); // latch = 1
        cart.cpu_write(0xC001, 0, 24); // reload
        cart.cpu_write(0xE001, 0, 28); // enable IRQ
                                       // Pulse A12 with >= 10 dots low between edges
        cart.mapper.observe_ppu_addr(0x0000, 100);
        cart.mapper.observe_ppu_addr(0x1000, 120); // reloads 1 -> not 0 yet
        assert!(!cart.mapper.irq_pending());
        cart.mapper.observe_ppu_addr(0x0000, 125);
        cart.mapper.observe_ppu_addr(0x1000, 140); // decrements 1 -> 0 -> IRQ!
        assert!(cart.mapper.irq_pending());
        cart.cpu_write(0xE000, 0, 40);
        assert!(!cart.mapper.irq_pending());
    }

    // 5: MMC5 (multiplier, ExRAM, PRG/CHR banking, scanline IRQ, expansion audio)
    {
        let rom = build_synthetic_ines(5, None, 8, 8, true, true);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        // Hardware 8x8 multiplier: 25 * 13 = 325 (0x0145)
        cart.cpu_write(0x5205, 25, 10);
        cart.cpu_write(0x5206, 13, 14);
        assert_eq!(cart.cpu_read_low(0x5205, 0), 0x45);
        assert_eq!(cart.cpu_read_low(0x5206, 0), 0x01);
        // ExRAM mode 2 CPU read/write
        cart.cpu_write(0x5104, 2, 18);
        cart.cpu_write(0x5C10, 0x7B, 22);
        assert_eq!(cart.cpu_read_low(0x5C10, 0), 0x7B);
        // Scanline IRQ at scanline 3
        cart.cpu_write(0x5203, 3, 26);
        cart.cpu_write(0x5204, 0x80, 30);
        for sl in 0..=3 {
            cart.mapper.notify_scanline(sl, true);
        }
        assert!(cart.mapper.irq_pending());
        assert_eq!(cart.cpu_read_low(0x5204, 0) & 0xC0, 0xC0); // IRQ pending + in-frame
        assert!(!cart.mapper.irq_pending()); // cleared by $5204 read
                                             // Expansion audio (PCM + pulse)
        cart.cpu_write(0x5015, 0x03, 40);
        cart.cpu_write(0x5000, 0xBF, 44);
        cart.cpu_write(0x5002, 0x20, 48);
        cart.cpu_write(0x5003, 0x08, 52);
        cart.cpu_write(0x5011, 0x80, 56);
        cart.mapper.step_cpu_cycles(200);
        assert!(cart.mapper.expansion_audio_sample() > 0.0);
    }

    // 7: AxROM
    {
        let rom = build_synthetic_ines(7, None, 8, 0, false, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 0x12, 10); // bank 2 + Upper single-screen
        assert_eq!(cart.mapper.mirroring(), Mirroring::SingleScreenUpper);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(2 * 32768)
        );
    }

    // 9: MMC2 & 10: MMC4 (CHR $FD/$FE auto-latch)
    for mapper_id in [9u16, 10u16] {
        let rom = build_synthetic_ines(mapper_id, None, 8, 8, true, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0xA000, 2, 10);
        cart.cpu_write(0xB000, 1, 14); // CHR0 FD = 1
        cart.cpu_write(0xC000, 3, 18); // CHR0 FE = 3
        cart.cpu_write(0xF000, 1, 22); // Horizontal
        assert_eq!(cart.mapper.mirroring(), Mirroring::Horizontal);
        assert_eq!(cart.peek_chr(0x0001, &ciram, false), 12); // starts FE (bank 3 * 4 = 12)
        let _ = cart.read_chr(0x0FD8, &ciram, false, true); // triggers FD latch!
        assert_eq!(cart.peek_chr(0x0001, &ciram, false), 4); // now FD (bank 1 * 4 = 4)
        let _ = cart.read_chr(0x0FE8, &ciram, false, true); // triggers FE latch!
        assert_eq!(cart.peek_chr(0x0001, &ciram, false), 12);
    }

    // 11: Color Dreams
    {
        let rom = build_synthetic_ines(11, None, 8, 8, false, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 0x31, 10); // PRG 1, CHR 3
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(32768)
        );
        assert_eq!(cart.peek_chr(0x0001, &ciram, false), 24);
    }

    // 19: Namco 163 (CHR/NT banking, 15-bit IRQ, wavetable expansion audio)
    {
        let rom = build_synthetic_ines(19, None, 8, 8, false, true);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        // Cycle IRQ
        cart.cpu_write(0x5000, 0xF0, 10);
        cart.cpu_write(0x5800, 0xFF, 14); // 0x7FF0, enabled -> fires in 15 cycles
        cart.mapper.step_cpu_cycles(20);
        assert!(cart.mapper.irq_pending());
        // Wavetable audio: load non-zero wave into sound RAM & enable 1 channel (ch 7 at $78..$7F)
        cart.cpu_write(0xF800, 0x80, 20); // addr=0, auto-inc
        for _ in 0..16 {
            cart.cpu_write(0x4800, 0xF0, 24);
        }
        cart.cpu_write(0xF800, 0xF8, 30); // addr=$78, auto-inc
        cart.cpu_write(0x4800, 0x00, 32); // freq lo
        cart.cpu_write(0x4800, 0x00, 34); // phase lo
        cart.cpu_write(0x4800, 0x40, 36); // freq mid
        cart.cpu_write(0x4800, 0x00, 38); // phase mid
        cart.cpu_write(0x4800, 0xE0, 40); // wave len = 32
        cart.cpu_write(0x4800, 0x00, 42); // phase hi
        cart.cpu_write(0x4800, 0x00, 44); // wave offset = 0
        cart.cpu_write(0x4800, 0x0F, 46); // 1 channel, max vol 15
        let mut saw_nonzero = false;
        for _ in 0..100 {
            cart.mapper.step_cpu_cycles(15);
            if cart.mapper.expansion_audio_sample().abs() > 0.01 {
                saw_nonzero = true;
                break;
            }
        }
        assert!(
            saw_nonzero,
            "Namco 163 expansion audio must synthesize waveform"
        );
    }

    // 21, 22, 23, 25: VRC2 / VRC4
    for mapper_id in [21u16, 22, 23, 25] {
        let rom = build_synthetic_ines(mapper_id, None, 8, 8, false, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 3, 10);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(3 * 8192)
        );
        if mapper_id != 22 {
            // Test VRC4 cycle-mode IRQ
            cart.cpu_write(0xF000, 0x0E, 14);
            let hi_addr = match mapper_id {
                21 => 0xF002,
                23 => 0xF001,
                _ => 0xF002,
            };
            let ctrl_addr = match mapper_id {
                21 => 0xF004,
                23 => 0xF002,
                _ => 0xF001,
            };
            cart.cpu_write(hi_addr, 0x0F, 18); // latch = 0xFE
            cart.cpu_write(ctrl_addr, 0x06, 22); // cycle mode + enable
            cart.mapper.step_cpu_cycles(4);
            assert!(cart.mapper.irq_pending(), "VRC4 mapper {mapper_id} IRQ");
        }
    }

    // 24 & 26: VRC6 (VRC6a / VRC6b banking, IRQ, 3-ch pulse+saw audio)
    for mapper_id in [24u16, 26] {
        let rom = build_synthetic_ines(mapper_id, None, 8, 8, false, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 2, 10);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(2 * 16384)
        );
        // Enable VRC6 Pulse 1 in constant-mode DAC ($9000 = $8F, $9002 = $80)
        let reg2 = if mapper_id == 26 { 0x9001 } else { 0x9002 };
        cart.cpu_write(0x9000, 0x8F, 14);
        cart.cpu_write(reg2, 0x80, 18);
        cart.mapper.step_cpu_cycles(32);
        assert!(cart.mapper.expansion_audio_sample() > 0.0);
    }

    // 34: BNROM & NINA-001
    {
        let bnrom = build_synthetic_ines(34, Some(2), 8, 0, true, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&bnrom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 2, 10);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(2 * 32768)
        );

        let nina = build_synthetic_ines(34, Some(1), 4, 4, true, false);
        let mut cart2 = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&nina).unwrap(),
        )
        .unwrap();
        cart2.cpu_write(0x7FFD, 1, 10);
        cart2.cpu_write(0x7FFE, 3, 14);
        assert_eq!(
            cart2
                .mapper
                .prg_page_mapping(8, cart2.prg_rom.len(), cart2.prg_ram.len()),
            PrgPageMapping::Rom(32768)
        );
        assert_eq!(cart2.peek_chr(0x0001, &ciram, false), 12);
    }

    // 66: GxROM
    {
        let rom = build_synthetic_ines(66, None, 8, 4, true, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 0x23, 10); // PRG 2, CHR 3
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(2 * 32768)
        );
        assert_eq!(cart.peek_chr(0x0001, &ciram, false), 24);
    }

    // 69: Sunsoft FME-7 / 5B (banking, IRQ, `sound-psg` audio)
    {
        let rom = build_synthetic_ines(69, None, 8, 8, false, true);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 9, 10);
        cart.cpu_write(0xA000, 4, 14);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(4 * 8192)
        );
        // Cycle IRQ countdown
        cart.cpu_write(0x8000, 14, 18);
        cart.cpu_write(0xA000, 5, 22);
        cart.cpu_write(0x8000, 15, 26);
        cart.cpu_write(0xA000, 0, 30);
        cart.cpu_write(0x8000, 13, 34);
        cart.cpu_write(0xA000, 0x81, 38);
        cart.mapper.step_cpu_cycles(10);
        assert!(cart.mapper.irq_pending());
        // Sunsoft 5B PSG audio (Channel A DC max volume)
        cart.cpu_write(0xC000, 7, 42);
        cart.cpu_write(0xE000, 0x3F, 46); // tone+noise disabled -> DC high
        cart.cpu_write(0xC000, 8, 50);
        cart.cpu_write(0xE000, 0x0F, 54); // max volume
        cart.mapper.step_cpu_cycles(32);
        assert!(cart.mapper.expansion_audio_sample() > 0.0);
    }

    // 71: Camerica
    {
        let rom = build_synthetic_ines(71, Some(1), 8, 0, false, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x9000, 0x10, 10);
        assert_eq!(cart.mapper.mirroring(), Mirroring::SingleScreenUpper);
        cart.cpu_write(0xC000, 4, 14);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(4 * 16384)
        );
    }

    // 85: VRC7 (banking, IRQ, `sound-opll` VRC7 FM audio)
    {
        let rom = build_synthetic_ines(85, None, 8, 8, false, true);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 5, 10);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(5 * 8192)
        );
        // Key-on VRC7 FM channel 0 with preset instrument 1
        cart.cpu_write(0x9010, 0x30, 14);
        cart.cpu_write(0x9030, 0x10, 18); // inst 1, max vol 0
        cart.cpu_write(0x9010, 0x10, 22);
        cart.cpu_write(0x9030, 0xAC, 26); // F-Num low
        cart.cpu_write(0x9010, 0x20, 30);
        cart.cpu_write(0x9030, 0x18, 34); // key-on, block 4
        let mut peak = 0.0f32;
        for _ in 0..800 {
            cart.mapper.step_cpu_cycles(36);
            peak = peak.max(cart.mapper.expansion_audio_sample().abs());
        }
        assert!(
            peak > 0.005,
            "VRC7 OPLL FM audio must produce waveform, peak={peak}"
        );
    }

    // 118: TxSROM (CHR bit 7 nametable mirroring)
    {
        let rom = build_synthetic_ines(118, None, 8, 8, false, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 0, 10);
        cart.cpu_write(0x8001, 0x80, 14); // R0 bit 7 = 1 -> NT 0/1 map to table 1
        cart.cpu_write(0x8000, 1, 18);
        cart.cpu_write(0x8001, 0x00, 22); // R1 bit 7 = 0 -> NT 2/3 map to table 0
        if let Mapper::Mmc3(m) = &cart.mapper {
            assert_eq!(m.map_nametable_addr(0x2005), 0x0405);
            assert_eq!(m.map_nametable_addr(0x2805), 0x0005);
        } else {
            panic!("expected Mmc3 TxSROM");
        }
    }

    // 119: TQROM (mixed CHR-ROM and 8 KiB CHR-RAM via bit 6)
    {
        let rom = build_synthetic_ines(119, None, 8, 8, true, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        let mut ciram_mut = vec![0u8; 4096];
        cart.cpu_write(0x8000, 2, 10);
        cart.cpu_write(0x8001, 0x42, 14); // bit 6 = 1 -> CHR-RAM bank 2 at $1000
        cart.write_chr(0x1005, 0x99, &mut ciram_mut);
        assert_eq!(cart.peek_chr(0x1005, &ciram_mut, false), 0x99);
    }

    // 206: DxROM / Namco 108
    {
        let rom = build_synthetic_ines(206, None, 8, 4, true, false);
        let mut cart = Cartridge::from_data(
            wasmulator_nes::cartridge::CartridgeData::from_ines_bytes(&rom).unwrap(),
        )
        .unwrap();
        cart.cpu_write(0x8000, 6, 10);
        cart.cpu_write(0x8001, 3, 14);
        assert_eq!(
            cart.mapper
                .prg_page_mapping(8, cart.prg_rom.len(), cart.prg_ram.len()),
            PrgPageMapping::Rom(3 * 8192)
        );
    }
}

#[test]
fn cow_game_genie_rom_cheat_patching_and_restore() {
    let rom = build_synthetic_ines(0, None, 2, 1, true, false);
    let mut m = NesMachine::new();
    m.load_rom_bytes(&rom).unwrap();

    // Decode a real 6-char NES Game Genie code ("GOSSIP" -> addr $D1DD, val $14)
    let mut engine = CheatEngine::new();
    let id = engine
        .parse_and_add(wasmulator_core_api::SystemId::Nes, "GG6", "GOSSIP")
        .unwrap();
    let (addr, new_val) = match engine.table().entries()[0].kind {
        CheatKind::RomCompareReplace { addr, value, .. } => (addr as u16, value),
        _ => panic!("expected RomCompareReplace"),
    };
    let orig = read_cpu_byte(&mut m, addr);
    assert_ne!(orig, new_val);

    // Sync cheat -> CoW page serves patched byte while underlying ROM stays untouched!
    m.sync_cheats(engine.table());
    assert_eq!(read_cpu_byte(&mut m, addr), new_val);

    // Disable cheat -> original byte seamlessly restored!
    engine.table_mut().set_enabled(id, false);
    m.sync_cheats(engine.table());
    assert_eq!(read_cpu_byte(&mut m, addr), orig);

    // Also verify 8-char compare-replace cheat respects compare byte.
    let mut table = CheatTable::new();
    table.add(CheatEntry {
        id: 0,
        name: String::from("Mismatch"),
        raw_code: String::from("RAW"),
        enabled: true,
        kind: CheatKind::RomCompareReplace {
            addr: u32::from(addr),
            value: 0x77,
            compare: Some(orig.wrapping_add(1)),
        },
    });
    m.sync_cheats(&table);
    assert_eq!(read_cpu_byte(&mut m, addr), orig);
}

#[test]
fn savestate_split_run_and_rewind_roundtrip_determinism() {
    let rom_path = test_suites_root().join("nestest/nestest.nes");
    let rom = if rom_path.is_file() {
        std::fs::read(&rom_path).unwrap()
    } else {
        build_synthetic_ines(0, None, 1, 1, true, false)
    };

    let inputs: Vec<InputFrame> = (0..60)
        .map(|i| {
            let mut f = InputFrame::neutral();
            if (10..20).contains(&i) {
                f.pad_buttons[0] = button_bits::DOWN;
            } else if i == 25 {
                f.pad_buttons[0] = button_bits::START;
            }
            f
        })
        .collect();

    // 1. SaveState split-run determinism (video + 48 kHz audio + final state)
    let mut m_full = NesMachine::new();
    m_full.load_rom_bytes(&rom).unwrap();
    let mut fb_full = OwnedFramebuffer::new_single(256, 240);
    let mut audio_full = VecAudioSink::with_capacity_frames(65_536);
    let mut null_audio = NullAudioSink::new();

    for (f, inp) in inputs.iter().enumerate() {
        fb_full.begin_frame();
        if f >= 30 {
            let mut ctx = FrameContext::new(inp, &mut fb_full, &mut audio_full);
            m_full.run_frame(&mut ctx).unwrap();
        } else {
            let mut ctx =
                FrameContext::new(inp, &mut fb_full, &mut null_audio).with_present_video(false);
            m_full.run_frame(&mut ctx).unwrap();
        }
    }
    let full_vid = xxhash64(fb_full.presented_pixels(0).unwrap(), 0);
    let full_aud: Vec<u32> = audio_full.samples().iter().map(|x| x.to_bits()).collect();
    let full_st = save_machine_state(&m_full, NES_SCHEMA_VERSION, false).unwrap();

    let mut m_split = NesMachine::new();
    m_split.load_rom_bytes(&rom).unwrap();
    let mut fb_split = OwnedFramebuffer::new_single(256, 240);
    for inp in &inputs[..30] {
        fb_split.begin_frame();
        let mut ctx =
            FrameContext::new(inp, &mut fb_split, &mut null_audio).with_present_video(false);
        m_split.run_frame(&mut ctx).unwrap();
    }
    let saved = save_machine_state(&m_split, NES_SCHEMA_VERSION, true).unwrap();

    let mut m_resumed = NesMachine::new();
    m_resumed.load_rom_bytes(&rom).unwrap();
    load_machine_state(
        &mut m_resumed,
        &saved,
        NES_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    let mut audio_split = VecAudioSink::with_capacity_frames(65_536);
    for inp in &inputs[30..] {
        fb_split.begin_frame();
        let mut ctx = FrameContext::new(inp, &mut fb_split, &mut audio_split);
        m_resumed.run_frame(&mut ctx).unwrap();
    }
    let split_vid = xxhash64(fb_split.presented_pixels(0).unwrap(), 0);
    let split_aud: Vec<u32> = audio_split.samples().iter().map(|x| x.to_bits()).collect();
    let split_st = save_machine_state(&m_resumed, NES_SCHEMA_VERSION, false).unwrap();

    assert_eq!(full_vid, split_vid, "SaveState split-run video mismatch");
    assert_eq!(
        full_aud, split_aud,
        "SaveState split-run 48kHz audio mismatch"
    );
    assert_eq!(
        full_st, split_st,
        "SaveState split-run final state mismatch"
    );

    // 2. Rewind round-trip determinism (1-frame stride XOR+lz4)
    let mut m_rw = NesMachine::new();
    m_rw.load_rom_bytes(&rom).unwrap();
    let mut fb_rw = OwnedFramebuffer::new_single(256, 240);
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        schema_version: NES_SCHEMA_VERSION,
        ..RewindConfig::default()
    });
    rewind
        .record_machine_frame(&mut m_rw, 0, InputFrame::neutral())
        .unwrap();
    let mut ref_aud = VecAudioSink::with_capacity_frames(32_768);
    for (f, inp) in inputs.iter().enumerate() {
        fb_rw.begin_frame();
        if f >= 45 {
            let mut ctx = FrameContext::new(inp, &mut fb_rw, &mut ref_aud);
            m_rw.run_frame(&mut ctx).unwrap();
        } else {
            let mut ctx =
                FrameContext::new(inp, &mut fb_rw, &mut null_audio).with_present_video(false);
            m_rw.run_frame(&mut ctx).unwrap();
        }
        rewind
            .record_machine_frame(&mut m_rw, (f + 1) as u64, *inp)
            .unwrap();
    }
    let ref_vid = xxhash64(fb_rw.presented_pixels(0).unwrap(), 0);
    let ref_st = save_machine_state(&m_rw, NES_SCHEMA_VERSION, false).unwrap();

    let landed = rewind.rewind_frames(15, &mut m_rw, &mut fb_rw).unwrap();
    assert_eq!(landed, 45);
    let mut rep_aud = VecAudioSink::with_capacity_frames(32_768);
    for inp in &inputs[45..] {
        fb_rw.begin_frame();
        let mut ctx = FrameContext::new(inp, &mut fb_rw, &mut rep_aud);
        m_rw.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(xxhash64(fb_rw.presented_pixels(0).unwrap(), 0), ref_vid);
    assert_eq!(
        rep_aud
            .samples()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        ref_aud
            .samples()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        save_machine_state(&m_rw, NES_SCHEMA_VERSION, false).unwrap(),
        ref_st
    );
}

#[test]
fn debug_inspector_pal_overscan_battery_and_wasm_bridge() {
    // PAL + overscan crop (256x224) + battery save persistence
    let rom = build_synthetic_ines(0, None, 1, 1, true, true);
    let mut m = NesMachine::with_config(NesConfig {
        region: NesRegion::Pal,
        overscan_crop: true,
    });
    m.mount_media(0, Box::new(MemoryBlockStorage::new_read_only(rom.clone())))
        .unwrap();
    m.mount_media(1, Box::new(MemoryBlockStorage::new_zeroed(8192, true)))
        .unwrap();

    // DebugInspector checks
    {
        let insp = m.inspector().unwrap();
        assert_eq!(insp.cpu_count(), 1);
        assert!(insp.read_registers(0).iter().any(|r| r.name == "PC"));
        let dis = insp.disassemble(0, 0x8000, 4);
        assert_eq!(dis.len(), 4);
        assert_eq!(insp.write_memory(1, 0, &[0xAB, 0xCD]), 2);
        let snap = insp.inspect_video_state();
        assert_eq!(snap.palettes_rgba.len(), 32);
        assert_eq!(snap.tile_atlas_rgba.len(), 256 * 128 * 4);
        assert_eq!(snap.oam_summary.len(), 64);
        let bp = insp.set_breakpoint(0, 0x8002, BreakpointKind::Execute);
        assert_eq!(insp.list_breakpoints().len(), 1);
        insp.clear_breakpoint(bp);
        assert!(insp.list_breakpoints().is_empty());
    }

    let mut fb = OwnedFramebuffer::new_single(256, 240);
    let mut audio = VecAudioSink::default();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
    let stats = m.run_frame(&mut ctx).unwrap();
    assert!(stats.persistent_dirty);
    assert_eq!(fb.meta(0).unwrap().height, 224);
    m.flush_persistent_storage().unwrap();

    // Custom .pal loader
    let pal192 = vec![0x44u8; 192];
    m.load_palette(Some(&pal192)).unwrap();
    m.load_palette(None).unwrap();

    // WasmulatorNes Hybrid ABI wrapper smoke test
    let mut wasm = WasmulatorNes::new();
    assert!(wasm.descriptor_json().contains("\"NES\""));
    wasm.mount_media(0, &rom, false).unwrap();
    let frames = wasm.run_frame(0.5, true).unwrap();
    assert!(
        frames > 700 && frames < 900,
        "expected ~800 48kHz audio frames, got {frames}"
    );
    assert_eq!(wasm.video_width(0), 256);
    assert_eq!(wasm.video_height(0), 240);
    let st = wasm.save_state(true).unwrap();
    wasm.load_state(&st, true).unwrap();
}

#[test]
fn native_throughput_benchmark_release_gate() {
    let rom_path = test_suites_root().join("nestest/nestest.nes");
    let rom = if rom_path.is_file() {
        std::fs::read(&rom_path).unwrap()
    } else {
        build_synthetic_ines(0, None, 1, 1, true, false)
    };

    let mut m = NesMachine::new();
    m.load_rom_bytes(&rom).unwrap();
    let mut fb = OwnedFramebuffer::new_single(256, 240);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    // Warmup
    for _ in 0..30 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }

    let bench_frames = if cfg!(debug_assertions) { 60 } else { 600 };
    let t0 = Instant::now();
    for _ in 0..bench_frames {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let fps = f64::from(bench_frames) / elapsed;
    eprintln!(
        "[NES bench] {bench_frames} frames in {:.2} ms => {:.1} FPS ({:.1}x realtime)",
        elapsed * 1000.0,
        fps,
        fps / 60.0988
    );
    if !cfg!(debug_assertions) {
        assert!(
            fps >= 1200.0,
            "release NES throughput {fps:.1} FPS below 20x realtime (1200 FPS) budget!"
        );
    }
}
