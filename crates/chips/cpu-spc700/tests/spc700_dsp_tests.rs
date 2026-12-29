// SPDX-License-Identifier: MIT
//! Comprehensive unit tests, clean-room IPL boot verification, S-DSP audio tests,
//! SaveState section round-trip tests, and SingleStepTests/spc700 JSON runner.

use std::path::{Path, PathBuf};

use wasmulator_cpu_spc700::sdsp::{decode_brr_sample, gaussian_interpolate, reg};
use wasmulator_cpu_spc700::{
    disassemble_at, flags, BusSpc700, EnvMode, SDsp, SnesApu, Spc700, GAUSS_TABLE, IPL_ROM,
};

/// Flat 64 KiB SPC700 bus with bus-activity trace recording for unit & SingleStepTests.
struct FlatBus {
    ram: [u8; 65536],
    reads: Vec<u16>,
    writes: Vec<(u16, u8)>,
    idles: usize,
}

impl FlatBus {
    fn new() -> Self {
        Self {
            ram: [0u8; 65536],
            reads: Vec::new(),
            writes: Vec::new(),
            idles: 0,
        }
    }

    fn load(&mut self, addr: u16, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.ram[addr.wrapping_add(i as u16) as usize] = b;
        }
    }

    fn clear_log(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.idles = 0;
    }

    fn total_bus_cycles(&self) -> usize {
        self.reads.len() + self.writes.len() + self.idles
    }
}

impl BusSpc700 for FlatBus {
    fn read(&mut self, addr: u16) -> u8 {
        self.reads.push(addr);
        self.ram[addr as usize]
    }

    fn write(&mut self, addr: u16, val: u8) {
        self.writes.push((addr, val));
        self.ram[addr as usize] = val;
    }

    fn peek(&self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    fn idle(&mut self) {
        self.idles += 1;
    }
}

// ============================================================================
// 1. SPC700 CPU Instruction, Flag, Timing & Quirk Tests
// ============================================================================

#[test]
fn spc700_alu_flags_word_ops_and_direct_page_wrapping() {
    let mut bus = FlatBus::new();
    let mut cpu = Spc700::new();
    cpu.pc = 0x0200;
    cpu.sp = 0xEF;
    cpu.psw = 0;

    // Direct page P=1 maps dp $FF to $01FF and wraps dp+1 to $0100.
    bus.ram[0x01FF] = 0xFF;
    bus.ram[0x0100] = 0x0F;
    bus.ram[0x0110] = 0x34;
    bus.ram[0x0111] = 0x12;

    bus.load(
        0x0200,
        &[
            0x40, // SETP (2) -> P=1
            0x3A, 0xFF, // INCW $FF (6) -> $01FF/$0100: $0FFF -> $1000
            0xBA, 0xFF, // MOVW YA, $FF (5) -> YA=$1000
            0x7A, 0x10, // ADDW YA, $10 (5) -> $1000 + $1234 = $2234, H=0, V=0, C=0
            0x9A, 0x10, // SUBW YA, $10 (5) -> $2234 - $1234 = $1000, C=1, H=1
            0x5A, 0xFF, // CMPW YA, $FF (4) -> $1000 == $1000, Z=1, C=1
            0x1A, 0xFF, // DECW $FF (6) -> $1000 -> $0FFF
            0xDA, 0x20, // MOVW $20, YA (5) -> $0120=$00, $0121=$10
            0x20, // CLRP (2) -> P=0
        ],
    );

    assert_eq!(cpu.step(&mut bus), 2); // SETP
    assert!(cpu.get_flag(flags::P));

    assert_eq!(cpu.step(&mut bus), 6); // INCW $FF
    assert_eq!(bus.ram[0x01FF], 0x00);
    assert_eq!(bus.ram[0x0100], 0x10);
    assert!(!cpu.get_flag(flags::Z) && !cpu.get_flag(flags::N));

    assert_eq!(cpu.step(&mut bus), 5); // MOVW YA, $FF
    assert_eq!(cpu.ya(), 0x1000);

    assert_eq!(cpu.step(&mut bus), 5); // ADDW YA, $10
    assert_eq!(cpu.ya(), 0x2234);
    assert!(!cpu.get_flag(flags::H) && !cpu.get_flag(flags::V) && !cpu.get_flag(flags::C));

    assert_eq!(cpu.step(&mut bus), 5); // SUBW YA, $10
    assert_eq!(cpu.ya(), 0x1000);
    assert!(cpu.get_flag(flags::C) && cpu.get_flag(flags::H));

    assert_eq!(cpu.step(&mut bus), 4); // CMPW YA, $FF
    assert!(cpu.get_flag(flags::Z) && cpu.get_flag(flags::C));

    assert_eq!(cpu.step(&mut bus), 6); // DECW $FF
    assert_eq!(bus.ram[0x01FF], 0xFF);
    assert_eq!(bus.ram[0x0100], 0x0F);

    assert_eq!(cpu.step(&mut bus), 5); // MOVW $20, YA
    assert_eq!(bus.ram[0x0120], 0x00);
    assert_eq!(bus.ram[0x0121], 0x10);

    assert_eq!(cpu.step(&mut bus), 2); // CLRP
    assert!(!cpu.get_flag(flags::P));

    // Verify ADDW high-byte half-carry (bit 11 -> bit 12) and SUBW half-borrow.
    bus.ram[0x0030] = 0x01;
    bus.ram[0x0031] = 0x01;
    bus.load(0x0300, &[0x7A, 0x30, 0x9A, 0x30]);
    cpu.pc = 0x0300;
    cpu.set_ya(0x0FFF); // $0FFF + $0101 = $1100 (low byte carries into bit 8, bit 11 carries into bit 12 -> H=1)
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(cpu.ya(), 0x1100);
    assert!(cpu.get_flag(flags::H));
    // Now $1100 - $0101 = $0FFF (low byte borrows -> high byte $11 - $01 - 1 = $0F -> half-borrow -> H=0)
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(cpu.ya(), 0x0FFF);
    assert!(!cpu.get_flag(flags::H));
    assert!(cpu.get_flag(flags::C));
}

#[test]
fn spc700_mul_and_div_exhaustive_edge_cases() {
    let mut bus = FlatBus::new();
    let mut cpu = Spc700::new();

    // 1. MUL YA: N and Z reflect Y ONLY (not 16-bit YA!).
    bus.load(0x0200, &[0xCF, 0xCF, 0xCF]);
    cpu.pc = 0x0200;
    cpu.y = 0x01;
    cpu.a = 0x05; // 1 * 5 = 0x0005 -> Y = 0, A = 5 -> Z MUST be 1!
    assert_eq!(cpu.step(&mut bus), 9);
    assert_eq!((cpu.y, cpu.a), (0x00, 0x05));
    assert!(cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::N));

    cpu.y = 0xFF;
    cpu.a = 0xFF; // 255 * 255 = 65025 = 0xFE01 -> Y = 0xFE (N=1, Z=0), A = 0x01
    assert_eq!(cpu.step(&mut bus), 9);
    assert_eq!((cpu.y, cpu.a), (0xFE, 0x01));
    assert!(cpu.get_flag(flags::N));
    assert!(!cpu.get_flag(flags::Z));

    cpu.y = 0x00;
    cpu.a = 0x00;
    assert_eq!(cpu.step(&mut bus), 9);
    assert_eq!(cpu.ya(), 0);
    assert!(cpu.get_flag(flags::Z));

    // 2. DIV YA, X: Verify against exact SNES hardware closed-form formulas across normal,
    //    overflow (Y >= X, Y >= 2*X), and divide-by-zero (X == 0) cases.
    bus.ram[0x0300] = 0x9E; // DIV YA, X
    let test_x_vals: &[u8] = &[0, 1, 2, 3, 7, 15, 16, 64, 127, 128, 254, 255];
    let test_y_vals: &[u8] = &[0, 1, 2, 6, 7, 14, 15, 16, 127, 128, 200, 254, 255];
    let test_a_vals: &[u8] = &[0, 1, 0x34, 0x7F, 0x80, 0xFE, 0xFF];

    for &x in test_x_vals {
        for &y in test_y_vals {
            for &a in test_a_vals {
                cpu.pc = 0x0300;
                cpu.y = y;
                cpu.a = a;
                cpu.x = x;
                cpu.psw = flags::C; // DIV must preserve C!
                let cyc = cpu.step(&mut bus);
                assert_eq!(cyc, 12);

                let ya = (u32::from(y) << 8) | u32::from(a);
                let x32 = u32::from(x);
                let (exp_a, exp_y) = if u32::from(y) < x32 * 2 {
                    ((ya / x32) as u8, (ya % x32) as u8)
                } else {
                    let num = ya.wrapping_sub(x32 << 9);
                    let den = 256 - x32;
                    ((255 - (num / den)) as u8, (x32 + (num % den)) as u8)
                };
                let exp_v = y >= x;
                let exp_h = (y & 0x0F) >= (x & 0x0F);

                assert_eq!(
                    (cpu.a, cpu.y),
                    (exp_a, exp_y),
                    "DIV YA={ya:#06X} X={x:#04X}: got A={:#04X} Y={:#04X}, expected A={exp_a:#04X} Y={exp_y:#04X}",
                    cpu.a,
                    cpu.y
                );
                assert_eq!(
                    cpu.get_flag(flags::V),
                    exp_v,
                    "V mismatch for {ya:#06X}/{x:#04X}"
                );
                assert_eq!(
                    cpu.get_flag(flags::H),
                    exp_h,
                    "H mismatch for {ya:#06X}/{x:#04X}"
                );
                assert_eq!(cpu.get_flag(flags::Z), exp_a == 0);
                assert_eq!(cpu.get_flag(flags::N), (exp_a & 0x80) != 0);
                assert!(cpu.get_flag(flags::C), "DIV must preserve C");
            }
        }
    }
}

#[test]
fn spc700_exhaustive_bcd_daa_and_das() {
    let mut bus = FlatBus::new();
    // $0200: ADC A, $10; DAA A
    bus.load(0x0200, &[0x84, 0x10, 0xDF]);
    // $0210: SBC A, $10; DAS A
    bus.load(0x0210, &[0xA4, 0x10, 0xBE]);

    let mut cpu = Spc700::new();
    let to_bcd = |n: u8| ((n / 10) << 4) | (n % 10);

    for a_dec in 0u8..100 {
        for b_dec in 0u8..100 {
            for carry_in in 0u8..=1 {
                // DAA after ADC
                bus.ram[0x0010] = to_bcd(b_dec);
                cpu.pc = 0x0200;
                cpu.a = to_bcd(a_dec);
                cpu.psw = carry_in; // C = carry_in
                assert_eq!(cpu.step(&mut bus), 3);
                assert_eq!(cpu.step(&mut bus), 3);
                let sum = u16::from(a_dec) + u16::from(b_dec) + u16::from(carry_in);
                assert_eq!(cpu.a, to_bcd((sum % 100) as u8));
                assert_eq!(cpu.get_flag(flags::C), sum >= 100);
                assert_eq!(cpu.get_flag(flags::Z), cpu.a == 0);
                assert_eq!(cpu.get_flag(flags::N), (cpu.a & 0x80) != 0);

                // DAS after SBC (on SPC700, C=1 means no borrow, C=0 means borrow)
                cpu.pc = 0x0210;
                cpu.a = to_bcd(a_dec);
                cpu.psw = carry_in;
                assert_eq!(cpu.step(&mut bus), 3);
                assert_eq!(cpu.step(&mut bus), 3);
                let borrow_in = 1 - i16::from(carry_in);
                let diff = i16::from(a_dec) - i16::from(b_dec) - borrow_in;
                let expected = to_bcd(diff.rem_euclid(100) as u8);
                assert_eq!(cpu.a, expected);
                assert_eq!(cpu.get_flag(flags::C), diff >= 0);
                assert_eq!(cpu.get_flag(flags::Z), cpu.a == 0);
                assert_eq!(cpu.get_flag(flags::N), (cpu.a & 0x80) != 0);
            }
        }
    }
}

#[test]
fn spc700_bit_ops_tset1_tclr1_branches_calls_and_dummy_reads() {
    let mut bus = FlatBus::new();
    let mut cpu = Spc700::new();
    cpu.sp = 0xEF;
    cpu.psw = 0;

    // 1. TSET1 / TCLR1: N and Z come from (A - [abs]), NOT (A & [abs])!
    //    Suppose A = $05, [$1234] = $0A -> A & v = $00 (would be Z=1, N=0),
    //    whereas A - v = $FB (Z=0, N=1)!
    bus.ram[0x1234] = 0x0A;
    bus.load(
        0x0200,
        &[
            0xE8, 0x05, // MOV A, #$05 (2)
            0x0E, 0x34, 0x12, // TSET1 !$1234 (6) -> [$1234] = $0F, N=1, Z=0
            0x4E, 0x34,
            0x12, // TCLR1 !$1234 (6) -> A=$05, v=$0F -> A-v=$F6 (N=1, Z=0), [$1234]=$0A
        ],
    );
    cpu.pc = 0x0200;
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.step(&mut bus), 6);
    assert_eq!(bus.ram[0x1234], 0x0F);
    assert!(cpu.get_flag(flags::N) && !cpu.get_flag(flags::Z));

    assert_eq!(cpu.step(&mut bus), 6);
    assert_eq!(bus.ram[0x1234], 0x0A);
    assert!(cpu.get_flag(flags::N) && !cpu.get_flag(flags::Z));

    // 2. 1-bit Carry/Mem ops & exact 4/5/6 cycle counts (13-bit addr + 3-bit bit index).
    //    Target: addr $0345, bit 5 -> word = (5 << 13) | $0345 = $A345
    bus.ram[0x0345] = 0b0010_0000;
    bus.load(
        0x0220,
        &[
            0x60, // CLRC (2)
            0x0A, 0x45, 0xA3, // OR1 C, $0345.5 (5) -> C=1
            0x4A, 0x45, 0xA3, // AND1 C, $0345.5 (4) -> C=1
            0x6A, 0x45, 0xA3, // AND1 C, /$0345.5 (4) -> C=0
            0x2A, 0x45, 0x83, // OR1 C, /$0345.4 (5) -> bit 4 is 0 -> C=1
            0x8A, 0x45, 0xA3, // EOR1 C, $0345.5 (5) -> C=0
            0xAA, 0x45, 0xA3, // MOV1 C, $0345.5 (4) -> C=1
            0xEA, 0x45, 0xA3, // NOT1 $0345.5 (5) -> bit 5 cleared ($00)
            0xCA, 0x45, 0xA3, // MOV1 $0345.5, C (6) -> bit 5 set ($20)
            0xED, // NOTC (3) -> C=0
        ],
    );
    cpu.pc = 0x0220;
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.step(&mut bus), 5);
    assert!(cpu.get_flag(flags::C));
    assert_eq!(cpu.step(&mut bus), 4);
    assert!(cpu.get_flag(flags::C));
    assert_eq!(cpu.step(&mut bus), 4);
    assert!(!cpu.get_flag(flags::C));
    assert_eq!(cpu.step(&mut bus), 5);
    assert!(cpu.get_flag(flags::C));
    assert_eq!(cpu.step(&mut bus), 5);
    assert!(!cpu.get_flag(flags::C));
    assert_eq!(cpu.step(&mut bus), 4);
    assert!(cpu.get_flag(flags::C));
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(bus.ram[0x0345], 0x00);
    assert_eq!(cpu.step(&mut bus), 6);
    assert_eq!(bus.ram[0x0345], 0x20);
    assert_eq!(cpu.step(&mut bus), 3);
    assert!(!cpu.get_flag(flags::C));

    // 3. SET1/CLR1/BBS/BBC/CBNE/DBNZ
    bus.ram[0x0040] = 0x00;
    bus.load(
        0x0250,
        &[
            0x62, 0x40, // SET1 $40.3 (4) -> $08
            0x63, 0x40, 0x02, // BBS $40.3, +2 (7 taken -> $0257)
            0x00, 0x00, // skipped
            0x72, 0x40, // CLR1 $40.3 (4) -> $00
            0x73, 0x40, 0x00, // BBC $40.3, +0 (7 taken)
            0xE8, 0x01, // MOV A, #$01 (2)
            0x2E, 0x40, 0x01, // CBNE $40, +1 (7 taken since 1 != 0 -> $0262)
            0x00, // skipped
            0x8D, 0x02, // MOV Y, #$02 (2)
            0xFE, 0xFE, // DBNZ Y, -2 (6 taken first time, 4 second time)
        ],
    );
    cpu.pc = 0x0250;
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(bus.ram[0x0040], 0x08);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0x0257);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(bus.ram[0x0040], 0x00);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0x0262);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.step(&mut bus), 6); // Y: 2 -> 1 (taken)
    assert_eq!(cpu.step(&mut bus), 4); // Y: 1 -> 0 (not taken)

    // 4. TCALL 0..15, PCALL, BRK (pushes OLD PSW before setting B=1, I=0), RETI, EI/DI, CLRV.
    bus.ram[0xFFDE] = 0x00;
    bus.ram[0xFFDF] = 0x05; // BRK / TCALL 0 vector = $0500
    bus.ram[0xFFC0] = 0x10;
    bus.ram[0xFFC1] = 0x05; // TCALL 15 vector = $0510
    bus.load(0x0500, &[0x7F]); // RETI (6)
    bus.load(0x0510, &[0x6F]); // RET (5)
    bus.load(0xFF42, &[0x6F]); // RET at PCALL $42 target
    bus.load(
        0x0400,
        &[
            0xA0, // EI (3) -> I=1
            0x0F, // BRK (8) -> pushes PSW with I=1, B=0; sets B=1, I=0; PC=$0500
            0xF1, // TCALL 15 (8) -> PC=$0510
            0x4F, 0x42, // PCALL $42 (6) -> PC=$FF42
            0xC0, // DI (3)
            0xE0, // CLRV (2) -> clears V and H
            0x9F, // XCN A (5)
            0xEF, // SLEEP (3)
        ],
    );
    cpu.pc = 0x0400;
    cpu.sp = 0xEF;
    cpu.psw = flags::V | flags::H;
    cpu.a = 0x3C;

    assert_eq!(cpu.step(&mut bus), 3); // EI
    assert!(cpu.get_flag(flags::I));

    assert_eq!(cpu.step(&mut bus), 8); // BRK
    assert_eq!(cpu.pc, 0x0500);
    assert!(cpu.get_flag(flags::B) && !cpu.get_flag(flags::I));
    // Verify OLD PSW (I=1, B=0) was pushed onto stack!
    let pushed_psw = bus.ram[0x0100 | usize::from(cpu.sp.wrapping_add(1))];
    assert_eq!(pushed_psw, flags::V | flags::H | flags::I);

    assert_eq!(cpu.step(&mut bus), 6); // RETI restores I=1, B=0, PC=$0402
    assert_eq!(cpu.pc, 0x0402);
    assert!(cpu.get_flag(flags::I) && !cpu.get_flag(flags::B));

    assert_eq!(cpu.step(&mut bus), 8); // TCALL 15
    assert_eq!(cpu.pc, 0x0510);
    assert_eq!(cpu.step(&mut bus), 5); // RET
    assert_eq!(cpu.pc, 0x0403);

    assert_eq!(cpu.step(&mut bus), 6); // PCALL $42
    assert_eq!(cpu.pc, 0xFF42);
    assert_eq!(cpu.step(&mut bus), 5); // RET
    assert_eq!(cpu.pc, 0x0405);

    assert_eq!(cpu.step(&mut bus), 3); // DI
    assert!(!cpu.get_flag(flags::I));

    assert_eq!(cpu.step(&mut bus), 2); // CLRV clears BOTH V and H!
    assert!(!cpu.get_flag(flags::V) && !cpu.get_flag(flags::H));

    assert_eq!(cpu.step(&mut bus), 5); // XCN A
    assert_eq!(cpu.a, 0xC3);

    assert_eq!(cpu.step(&mut bus), 3); // SLEEP
    assert!(cpu.sleeping && cpu.is_halted());
    assert_eq!(cpu.step(&mut bus), 2); // Sleeping idles 2 cycles without advancing PC
    assert_eq!(cpu.pc, 0x0409);

    // 5. Verify MOV (X)+, A (0xAF) has NO dummy read of destination, while MOV dp, A (0xC4) DOES.
    cpu.sleeping = false;
    cpu.psw = 0;
    cpu.x = 0x50;
    cpu.a = 0x77;
    bus.load(0x0600, &[0xAF, 0xC4, 0x51]);
    cpu.pc = 0x0600;
    bus.clear_log();
    assert_eq!(cpu.step(&mut bus), 4); // MOV (X)+, A
    assert_eq!(bus.total_bus_cycles(), 4);
    assert!(
        !bus.reads.contains(&0x0050),
        "MOV (X)+, A must NOT dummy-read destination"
    );
    assert_eq!(bus.ram[0x0050], 0x77);
    assert_eq!(cpu.x, 0x51);

    bus.clear_log();
    assert_eq!(cpu.step(&mut bus), 4); // MOV $51, A
    assert_eq!(bus.total_bus_cycles(), 4);
    assert!(
        bus.reads.contains(&0x0051),
        "MOV dp, A MUST dummy-read destination"
    );
    assert_eq!(bus.ram[0x0051], 0x77);
}

#[test]
fn spc700_disassembler_all_256_opcodes_and_trace() {
    let mut bus = FlatBus::new();
    for op in 0u8..=255 {
        bus.load(0x1000, &[op, 0x34, 0x92]);
        let d = disassemble_at(&bus, 0x1000);
        assert!((1..=3).contains(&d.len), "bad len for opcode {op:#04X}");
        assert_eq!(d.opcode, op);
        assert!(!d.format_text().is_empty(), "empty disasm for {op:#04X}");
    }

    bus.load(0x2000, &[0xE8, 0x42]); // MOV A, #$42
    let mut cpu = Spc700::new();
    cpu.pc = 0x2000;
    let (cyc, trace) = cpu.step_with_trace(&mut bus);
    assert_eq!(cyc, 2);
    assert_eq!(trace.pc, 0x2000);
    assert_eq!(trace.opcode, 0xE8);
    assert_eq!(trace.len, 2);
    assert_eq!(trace.bytes, [0xE8, 0x42, 0x00]);
    assert_eq!(cpu.a, 0x42);
    assert_eq!(disassemble_at(&bus, 0x2000).format_text(), "MOV A, #$42");
}

// ============================================================================
// 2. S-SMP Timers & Clean-Room 64-Byte IPL Handshake + Upload/Execute Tests
// ============================================================================

#[test]
fn smp_timers_rates_target_zero_256_and_read_clear() {
    let mut apu = SnesApu::new_boxed();

    // Disable IPL and run a tight NOP loop at $0200 while testing timers.
    apu.aram[0x0200..0x0210].fill(0x00); // NOP
    apu.aram[0x0210] = 0x2F; // BRA $0200
    apu.aram[0x0211] = (-18i8) as u8;
    apu.cpu.pc = 0x0200;

    // Configure T2 (64 kHz = every 16 cycles) with target = 2 -> fires every 32 cycles.
    // Configure T0 (8 kHz = every 128 cycles) with target = 0 (= 256!) -> fires every 32768 cycles.
    // Execute small setup code at $0300:
    //   MOV $FC, #$02  (T2 target = 2)
    //   MOV $FA, #$00  (T0 target = 0 => 256)
    //   MOV $F1, #$05  (enable T0 & T2, disable IPL)
    //   BRA $0200 (actually JMP !$0200)
    let setup = [
        0x8F, 0x02, 0xFC, // MOV $FC, #$02
        0x8F, 0x00, 0xFA, // MOV $FA, #$00
        0x8F, 0x05, 0xF1, // MOV $F1, #$05
        0x5F, 0x00, 0x02, // JMP !$0200
    ];
    apu.aram[0x0300..0x0300 + setup.len()].copy_from_slice(&setup);
    apu.cpu.pc = 0x0300;

    let mut sink = |_l: f32, _r: f32| {};
    // Run setup (5 + 5 + 5 + 3 = 18 cycles)
    apu.step_cycles(18, &mut sink);
    assert!(!apu.ipl_enabled());
    assert!(apu.timers()[0].enabled && !apu.timers()[1].enabled && apu.timers()[2].enabled);

    // Run 320 cycles -> T2 should advance ~10 times (every 32 cycles), T0 still 0 (needs 32768).
    apu.step_cycles(320, &mut sink);
    let t2_peek = apu.peek_mem(0x00FF);
    assert_eq!(
        t2_peek, 10,
        "T2 counter should be 10 after 320 cycles at period 32"
    );
    assert_eq!(
        apu.peek_mem(0x00FD),
        0,
        "T0 with target=0 (256) must not fire after 320 cycles"
    );
    // Side-effect-free peek must NOT clear T2 counter:
    assert_eq!(apu.peek_mem(0x00FF), 10);

    // Run 32768 more cycles -> T0 (target=0 => 256 * 128 = 32768 cycles) fires exactly once!
    apu.step_cycles(32_768, &mut sink);
    assert_eq!(
        apu.peek_mem(0x00FD),
        1,
        "T0 target=0 must mean 256 ticks (32768 cycles)"
    );

    // Reading $FD from SPC700 returns 1 and clears T0 counter to 0.
    apu.aram[0x0400] = 0xE4; // MOV A, $FD
    apu.aram[0x0401] = 0xFD;
    apu.cpu.pc = 0x0400;
    apu.step_instruction(&mut sink);
    assert_eq!(apu.cpu.a, 1);
    assert_eq!(apu.peek_mem(0x00FD), 0, "reading $FD must clear T0 counter");
}

#[test]
fn clean_room_ipl_boot_handshake_multiblock_upload_and_execute() {
    // Structural sanity checks on clean-room 64-byte IPL:
    assert_eq!(IPL_ROM.len(), 64);
    assert_eq!(u16::from_le_bytes([IPL_ROM[62], IPL_ROM[63]]), 0xFFC0);

    let mut apu = SnesApu::new_boxed();
    assert!(apu.ipl_enabled());
    assert_eq!(apu.cpu.pc, 0xFFC0);

    // Helper: run APU until a condition holds (bounded to avoid hangs on failure).
    fn wait_for(apu: &mut SnesApu, pred: impl Fn(&SnesApu) -> bool) -> bool {
        let mut sink = |_l: f32, _r: f32| {};
        for _ in 0..5000 {
            if pred(apu) {
                return true;
            }
            apu.step_cycles(32, &mut sink);
        }
        pred(apu)
    }

    // 1. Wait for IPL ready signature $AA / $BB on ports 0 / 1.
    assert!(
        wait_for(&mut apu, |a| a.read_port(0) == 0xAA
            && a.read_port(1) == 0xBB),
        "IPL failed to signal $AA/$BB (ports={:02X?})",
        apu.apu_to_cpu_ports()
    );

    // 2. Upload Block 1: 270 bytes (crosses 256-byte page boundary!) to $0200.
    let block1: Vec<u8> = (0..270usize)
        .map(|i| ((i * 37 + 11) & 0xFF) as u8)
        .collect();
    apu.write_port(2, 0x00); // dest lo = $00
    apu.write_port(3, 0x02); // dest hi = $02
    apu.write_port(1, 0x01); // non-zero = upload block
    apu.write_port(0, 0xCC); // initial kick = $CC
    assert!(
        wait_for(&mut apu, |a| a.read_port(0) == 0xCC),
        "IPL did not echo $CC"
    );

    let mut last_idx = 0u8;
    for (i, &byte) in block1.iter().enumerate() {
        let idx = (i & 0xFF) as u8;
        apu.write_port(1, byte);
        apu.write_port(0, idx);
        assert!(
            wait_for(&mut apu, |a| a.read_port(0) == idx),
            "IPL stalled on block1 byte {i} (idx={idx:#04X})"
        );
        last_idx = idx;
    }

    // 3. Upload Block 2 at $0400: an SPC700 program that disables IPL, writes signature
    //    $DE $AD $BE $EF to ports $F4..$F7, and verifies block1[269] into $0050.
    let prog: [u8; 25] = [
        0x8F, 0x00, 0xF1, // MOV $F1, #$00 (disable IPL ROM)
        0xE5, 0x0D, 0x03, // MOV A, !$030D (block1[269] at $0200 + 269 = $030D)
        0xC4, 0x50, // MOV $50, A
        0x8F, 0xDE, 0xF4, // MOV $F4, #$DE
        0x8F, 0xAD, 0xF5, // MOV $F5, #$AD
        0x8F, 0xBE, 0xF6, // MOV $F6, #$BE
        0x8F, 0xEF, 0xF7, // MOV $F7, #$EF
        0xEF, // SLEEP
        0x00, 0x00, 0x00, 0x00,
    ];
    let mut kick2 = last_idx.wrapping_add(2);
    if kick2 == 0 {
        kick2 = 1;
    }
    apu.write_port(2, 0x00); // dest $0400
    apu.write_port(3, 0x04);
    apu.write_port(1, 0x01); // upload another block
    apu.write_port(0, kick2);
    assert!(
        wait_for(&mut apu, |a| a.read_port(0) == kick2),
        "IPL did not echo block2 kick {kick2:#04X}"
    );

    for (i, &byte) in prog.iter().enumerate() {
        let idx = (i & 0xFF) as u8;
        apu.write_port(1, byte);
        apu.write_port(0, idx);
        assert!(
            wait_for(&mut apu, |a| a.read_port(0) == idx),
            "IPL stalled on block2 byte {i}"
        );
        last_idx = idx;
    }

    // 4. Send Execute command ($F5 = 0, entry = $0400) and verify program runs!
    let exec_kick = last_idx.wrapping_add(2) | 1;
    apu.write_port(2, 0x00);
    apu.write_port(3, 0x04);
    apu.write_port(1, 0x00); // 0 = execute!
    apu.write_port(0, exec_kick);
    assert!(
        wait_for(&mut apu, |a| {
            a.read_port(0) == 0xDE
                && a.read_port(1) == 0xAD
                && a.read_port(2) == 0xBE
                && a.read_port(3) == 0xEF
        }),
        "Uploaded program failed to execute (pc={:#06X}, ports={:02X?})",
        apu.cpu.pc,
        apu.apu_to_cpu_ports()
    );

    // Verify all 270 bytes of Block 1 and Block 2 arrived intact in ARAM!
    assert_eq!(&apu.aram[0x0200..0x0200 + block1.len()], block1.as_slice());
    assert_eq!(&apu.aram[0x0400..0x0400 + prog.len()], prog.as_slice());
    assert_eq!(apu.aram[0x0050], block1[269]);
    assert!(!apu.ipl_enabled());
}

#[test]
fn ipl_direct_exec_aram_write_through_dsp_mirror_and_control_port_clear() {
    let mut apu = SnesApu::new_boxed();
    let mut sink = |_l: f32, _r: f32| {};

    // Preload a small program at $0500 directly in ARAM, then verify IPL direct jump ($CC with $F5=0).
    // Program writes $42 to $FFC0 (must write through to underlying ARAM even while IPL is enabled!),
    // tests DSP mirror ($F2=$8C read mirrors $0C MVOLL; write to $8C is ignored),
    // clears CPU->APU ports via CONTROL bits 4/5 while disabling IPL (bit 7 = 0),
    // and reads $FFC0 back into $0060!
    let prog = [
        0x8F, 0x0C, 0xF2, // DSPADDR = $0C (MVOLL)
        0x8F, 0x55, 0xF3, // MVOLL = $55
        0x8F, 0x8C, 0xF2, // DSPADDR = $8C (read-only mirror of MVOLL)
        0x8F, 0xAA, 0xF3, // ignored write to mirror!
        0xE4, 0xF3, // MOV A, $F3 -> reads $55 (mirror works, write was ignored!)
        0xC4, 0x61, // MOV $61, A
        0xE8, 0x42, // MOV A, #$42
        0xC5, 0xC0, 0xFF, // MOV !$FFC0, A (writes underlying ARAM while IPL still mapped!)
        0xE5, 0xC0, 0xFF, // MOV A, !$FFC0 (still reads IPL[0] == $20!)
        0xC4, 0x62, // MOV $62, A
        0x8F, 0x30, 0xF1, // CONTROL = $30 (clear ports 0..3, disable IPL bit 7 = 0)
        0xE5, 0xC0, 0xFF, // MOV A, !$FFC0 (now reads underlying ARAM == $42!)
        0xC4, 0x60, // MOV $60, A
        0x8F, 0x99, 0xF4, // signal done on Port 0
        0xFF, // STOP
    ];
    apu.aram[0x0500..0x0500 + prog.len()].copy_from_slice(&prog);

    // Wait for $AA/$BB
    for _ in 0..500 {
        if apu.read_port(0) == 0xAA && apu.read_port(1) == 0xBB {
            break;
        }
        apu.step_cycles(32, &mut sink);
    }
    assert_eq!((apu.read_port(0), apu.read_port(1)), (0xAA, 0xBB));

    // Direct execute command ($F5 = 0, $F6/$F7 = $0500, $F4 = $CC)
    apu.write_port(2, 0x00);
    apu.write_port(3, 0x05);
    apu.write_port(1, 0x00);
    apu.write_port(0, 0xCC);
    for _ in 0..200 {
        if apu.read_port(0) == 0x99 {
            break;
        }
        apu.step_cycles(32, &mut sink);
    }

    assert_eq!(apu.read_port(0), 0x99);
    assert!(apu.cpu.stopped);
    assert!(!apu.ipl_enabled());
    assert_eq!(
        apu.aram[0x0061], 0x55,
        "DSP $8C mirror read must return $0C and ignore write"
    );
    assert_eq!(
        apu.aram[0x0062], IPL_ROM[0],
        "read at $FFC0 while IPL enabled must read IPL"
    );
    assert_eq!(
        apu.aram[0x0060], 0x42,
        "write to $FFC0 while IPL enabled must write underlying ARAM"
    );
    assert_eq!(
        apu.cpu_to_apu_ports(),
        [0, 0, 0, 0],
        "CONTROL bits 4/5 must clear CPU->APU ports"
    );
}

// ============================================================================
// 3. S-DSP BRR, Gaussian, Envelopes, PMON, Noise, & 8-Tap FIR Echo Tests
// ============================================================================

#[test]
fn sdsp_gaussian_table_properties_and_3term_wrap_quirk() {
    // Leading 16 zeros, monotonic non-decreasing, peak 0x519 (1305).
    assert!(GAUSS_TABLE[..16].iter().all(|&v| v == 0));
    assert_eq!(GAUSS_TABLE[511], 0x519);
    for i in 0..511 {
        assert!(GAUSS_TABLE[i] <= GAUSS_TABLE[i + 1], "non-monotonic at {i}");
    }

    // 4-tap sums for every phase 0..256 must stay strictly within 0x7FF..=0x801.
    for phase in 0..256usize {
        let sum = i32::from(GAUSS_TABLE[255 - phase])
            + i32::from(GAUSS_TABLE[511 - phase])
            + i32::from(GAUSS_TABLE[256 + phase])
            + i32::from(GAUSS_TABLE[phase]);
        assert!(
            (0x7FF..=0x801).contains(&sum),
            "phase {phase} sum out of range: {sum:#X}"
        );
    }

    // Unity gain on mid-scale DC signal:
    for frac in [0u8, 64, 128, 192, 255] {
        let out = gaussian_interpolate(4096, 4096, 4096, 4096, frac);
        assert!(
            (4092..=4100).contains(&out),
            "DC gain mismatch at frac {frac}: {out}"
        );
    }

    // Hardware 3-term 15-bit wrap quirk: at phase 0, G[255]+G[511]+G[256] = 0x801 (2049), G[0] = 0.
    // Three consecutive minimum-negative samples (-16384 = -0x4000) overflow -16392 -> wraps to +0x3FF8 (+16376)!
    let wrapped = gaussian_interpolate(-0x4000, -0x4000, -0x4000, 0, 0);
    assert_eq!(wrapped, 0x3FF8);
}

#[test]
fn sdsp_brr_filters_0_to_3_shift_overflow_and_loop_endx() {
    // Filter 0: pure shifted nibble
    assert_eq!(decode_brr_sample(0x04, 4, 0, 1000, -500), 32); // (4 << 4) >> 1 = 32
    assert_eq!(decode_brr_sample(0x08, 12, 0, 0, 0), -16384); // (-8 << 12) >> 1 = -16384
                                                              // Invalid shifts 13..=15: negative nibble -> -2048, non-negative -> 0
    assert_eq!(decode_brr_sample(0x0F, 13, 0, 0, 0), -2048);
    assert_eq!(decode_brr_sample(0x07, 15, 0, 0, 0), 0);

    // Filter 1: s + p1 + ((-p1) >> 4) = s + 15/16 * p1
    assert_eq!(decode_brr_sample(0x00, 0, 1, 1600, 0), 1500);
    // Filter 2: s + 61/32 * p1 - 15/16 * p2
    assert_eq!(decode_brr_sample(0x00, 0, 2, 320, 160), 610 - 150);
    // Filter 3: s + 115/64 * p1 - 13/16 * p2
    assert_eq!(decode_brr_sample(0x00, 0, 3, 640, 160), 1150 - 130);

    // 16-bit clamp then 15-bit wrap: p1 = 16000, filter 1 -> 15000 + (7 << 12 >> 1 = 14336) = 29336
    // clamped16 = 29336 -> wrap_i15(29336) = 29336 - 32768 = -3432!
    assert_eq!(decode_brr_sample(0x07, 12, 1, 16000, 0), -3432);

    // End-to-end voice playback with looping BRR block + ENDX flag + write-clears-ENDX:
    let mut dsp = SDsp::new();
    let mut aram = [0u8; 65536];
    // Directory at $1000 (DIR=$10), SRCN=0 -> start=$2000, loop=$2000
    aram[0x1000] = 0x00;
    aram[0x1001] = 0x20;
    aram[0x1002] = 0x00;
    aram[0x1003] = 0x20;
    // BRR block at $2000: shift=10, filter=0, loop=1, end=1 (header = 0xA3), alternating +4/-4 nibbles
    aram[0x2000] = 0xA3;
    for i in 1..9 {
        aram[0x2000 + i] = 0x4C; // +4, -4
    }

    dsp.write_reg(reg::FLG, 0x20); // Clear soft reset & mute, keep ECEN=1
    dsp.write_reg(reg::MVOLL, 0x7F);
    dsp.write_reg(reg::MVOLR, 0x7F);
    dsp.write_reg(reg::DIR, 0x10);
    dsp.write_reg(0x00, 0x7F); // V0 VOLL
    dsp.write_reg(0x01, 0x7F); // V0 VOLR
    dsp.write_reg(0x02, 0x00); // V0 PITCHL
    dsp.write_reg(0x03, 0x10); // V0 PITCHH = 1.0x ($1000)
    dsp.write_reg(0x04, 0x00); // V0 SRCN = 0
    dsp.write_reg(0x05, 0x00); // V0 ADSR1 = GAIN mode
    dsp.write_reg(0x07, 0x7F); // V0 Direct GAIN = max ($7F0)
    dsp.write_reg(reg::KON, 0x01);

    let mut non_zero_samples = 0usize;
    for _ in 0..32 {
        let (l, r) = dsp.step_sample_i16(&mut aram);
        if l != 0 || r != 0 {
            non_zero_samples += 1;
        }
    }
    assert!(
        non_zero_samples > 10,
        "looping BRR voice must produce audio"
    );
    assert_eq!(
        dsp.read_reg(reg::ENDX) & 0x01,
        0x01,
        "ENDX bit 0 must be set after block end"
    );
    // Writing ANY non-zero value to ENDX clears all ENDX bits to 0!
    dsp.write_reg(reg::ENDX, 0xFF);
    assert_eq!(dsp.read_reg(reg::ENDX), 0x00);
}

#[test]
fn sdsp_adsr_gain_envelopes_pmon_and_noise() {
    let mut aram = [0u8; 65536];
    // Constant positive BRR block at $2000 (looping)
    aram[0x1000..0x1004].copy_from_slice(&[0x00, 0x20, 0x00, 0x20]);
    aram[0x2000] = 0xA3; // shift=10, filter=0, loop+end
    aram[0x2001..0x2009].fill(0x55); // +5 nibbles

    // 1. ADSR: Fast attack (AR=15 -> +1024/tick), fast decay (DR=7 -> rate 30), SL=3 (target <= 0x3FF), SR=0 (infinite sustain)
    let mut dsp = SDsp::new();
    dsp.write_reg(reg::FLG, 0x20);
    dsp.write_reg(reg::MVOLL, 0x7F);
    dsp.write_reg(reg::MVOLR, 0x7F);
    dsp.write_reg(reg::DIR, 0x10);
    dsp.write_reg(0x00, 0x7F);
    dsp.write_reg(0x01, 0x7F);
    dsp.write_reg(0x03, 0x10); // pitch $1000
    dsp.write_reg(0x05, 0xFF); // ADSR enabled, DR=7, AR=15
    dsp.write_reg(0x06, 0x60); // SL=3 (0x3FF), SR=0 (infinite sustain)
    dsp.write_reg(reg::KON, 0x01);

    // 5 KON startup ticks + 2 attack ticks -> reaches 0x7FF and transitions to Decay.
    for _ in 0..8 {
        dsp.step_sample_i16(&mut aram);
    }
    assert_eq!(dsp.voices()[0].env_mode, EnvMode::Decay);

    // Continue decaying until Sustain at (env >> 8) <= 3.
    for _ in 0..400 {
        dsp.step_sample_i16(&mut aram);
    }
    assert_eq!(dsp.voices()[0].env_mode, EnvMode::Sustain);
    let sustain_env = dsp.voices()[0].env;
    assert!((0x300..=0x3FF).contains(&sustain_env));
    // With SR=0, sustain level holds indefinitely!
    for _ in 0..200 {
        dsp.step_sample_i16(&mut aram);
    }
    assert_eq!(dsp.voices()[0].env, sustain_env);

    // Key-Off triggers Release (-8 per sample down to 0).
    dsp.write_reg(reg::KOFF, 0x01);
    for _ in 0..200 {
        dsp.step_sample_i16(&mut aram);
    }
    assert_eq!(dsp.voices()[0].env_mode, EnvMode::Release);
    assert_eq!(dsp.voices()[0].env, 0);

    // 2. Bent Line Increase GAIN mode (0b111_11111 = $FF: +32 below $600, +8 at/above $600).
    dsp.reset();
    dsp.write_reg(reg::FLG, 0x20);
    dsp.write_reg(reg::DIR, 0x10);
    dsp.write_reg(0x05, 0x00); // GAIN mode
    dsp.write_reg(0x07, 0xFF); // Bent line inc, rate 31 (every sample)
    dsp.write_reg(reg::KON, 0x01);
    // 5 startup samples + 48 samples * 32 = 1536 = 0x600!
    for _ in 0..(5 + 48) {
        dsp.step_sample_i16(&mut aram);
    }
    assert_eq!(dsp.voices()[0].env, 0x600);
    // Next sample above 0x600 increases by +8 (bent slope!), NOT +32:
    dsp.step_sample_i16(&mut aram);
    assert_eq!(dsp.voices()[0].env, 0x608);

    // Linear decrease GAIN (0b100_11111 = $9F: -32/sample)
    dsp.write_reg(0x07, 0x9F);
    dsp.step_sample_i16(&mut aram);
    assert_eq!(dsp.voices()[0].env, 0x5E8);

    // Exponential decrease GAIN (0b101_11111 = $BF: -((env - 1) >> 8) - 1)
    let before_exp = dsp.voices()[0].env;
    let exp_step = ((before_exp - 1) >> 8) + 1;
    dsp.write_reg(0x07, 0xBF);
    dsp.step_sample_i16(&mut aram);
    assert_eq!(dsp.voices()[0].env, before_exp - exp_step);

    // Linear increase GAIN (0b110_11111 = $DF: +32/sample even above 0x600)
    let before_lin_inc = dsp.voices()[0].env;
    dsp.write_reg(0x07, 0xDF);
    dsp.step_sample_i16(&mut aram);
    assert_eq!(dsp.voices()[0].env, before_lin_inc + 32);

    // 3. Noise (NON) + Pitch Modulation (PMON) on voice 1 modulated by voice 0.
    dsp.reset();
    dsp.write_reg(reg::FLG, 0x3F); // ECEN=1, noise rate = 31 (ticks every sample)
    dsp.write_reg(reg::MVOLL, 0x7F);
    dsp.write_reg(reg::MVOLR, 0x7F);
    dsp.write_reg(reg::DIR, 0x10);
    dsp.write_reg(reg::NON, 0x01); // Voice 0 outputs LFSR noise
    dsp.write_reg(reg::PMON, 0x02); // Voice 1 pitch-modulated by Voice 0
    for v in 0..2 {
        let base = v << 4;
        dsp.write_reg(base, 0x7F);
        dsp.write_reg(base | 1, 0x7F);
        dsp.write_reg(base | 3, 0x10); // base pitch $1000
        dsp.write_reg(base | 5, 0x00);
        dsp.write_reg(base | 7, 0x7F); // Direct GAIN max
    }
    dsp.write_reg(reg::KON, 0x03);

    let mut distinct_noise = std::collections::BTreeSet::new();
    let mut pitch_deviated = false;
    let mut prev_pc1 = 0u16;
    for step in 0..64 {
        dsp.step_sample_i16(&mut aram);
        distinct_noise.insert(dsp.noise);
        let pc1 = dsp.voices()[1].pitch_counter;
        if step > 6 {
            let delta = pc1.wrapping_sub(prev_pc1) & 0x3FFF;
            if delta != 0x1000 {
                pitch_deviated = true;
            }
        }
        prev_pc1 = pc1;
    }
    assert!(
        distinct_noise.len() > 20,
        "LFSR noise must evolve across samples"
    );
    assert!(
        pitch_deviated,
        "PMON must modulate voice 1 pitch counter from voice 0 output"
    );
}

#[test]
fn sdsp_8tap_fir_echo_ring_edl_zero_and_ecen_protection() {
    let mut aram = [0u8; 65536];
    // Pre-populate ARAM at $8000 with sentinel echo data.
    let sentinel: [u8; 4] = [0x00, 0x20, 0x00, 0xE0]; // L=+0x2000 (+8192), R=-0x2000 (-8192)
    aram[0x8000..0x8004].copy_from_slice(&sentinel);
    aram[0x8004..0x8008].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);

    // 1. FLG.5 (ECEN = 1): echo STILL reads & mixes ARAM into output, but NEVER overwrites ARAM!
    let mut dsp = SDsp::new();
    dsp.write_reg(reg::FLG, 0x20); // ECEN = 1 (echo write disabled), unmuted
    dsp.write_reg(reg::EVOLL, 0x7F);
    dsp.write_reg(reg::EVOLR, 0x7F);
    dsp.write_reg(reg::ESA, 0x80); // echo buffer at $8000
    dsp.write_reg(reg::EDL, 0x00); // 4-byte ring buffer
    dsp.write_reg(0x7F, 0x7F); // FIR7 = +127 (passes newest echo sample)

    let (l, r) = dsp.step_sample_i16(&mut aram);
    assert!(
        l > 7000,
        "echo read/mix must still operate when ECEN=1 (got l={l})"
    );
    assert!(
        r < -7000,
        "echo read/mix must still operate when ECEN=1 (got r={r})"
    );
    assert_eq!(
        &aram[0x8000..0x8004],
        &sentinel,
        "ECEN=1 must protect ARAM from echo writes"
    );
    assert_eq!(dsp.echo_offset, 0, "EDL=0 must wrap offset after 4 bytes");

    // 2. Enable echo writes (ECEN=0), EDL=1 (2048 bytes = 512 stereo samples), EFB=64 (0.5),
    //    inject a voice impulse into EON and verify delayed echo + feedback appear at sample >= 512.
    aram.fill(0);
    aram[0x1000..0x1004].copy_from_slice(&[0x00, 0x20, 0x00, 0x20]);
    aram[0x2000] = 0xA3; // shift=10, loop+end
    aram[0x2001..0x2009].fill(0x55); // positive DC BRR

    dsp.reset();
    dsp.write_reg(reg::FLG, 0x00); // ECEN=0 (echo writes enabled), unmuted
    dsp.write_reg(reg::MVOLL, 0x00); // Mute main mix so output comes purely from echo!
    dsp.write_reg(reg::MVOLR, 0x00);
    dsp.write_reg(reg::EVOLL, 0x7F);
    dsp.write_reg(reg::EVOLR, 0x7F);
    dsp.write_reg(reg::EFB, 0x40); // 50% feedback
    dsp.write_reg(reg::EON, 0x01); // Voice 0 feeds echo
    dsp.write_reg(reg::DIR, 0x10);
    dsp.write_reg(reg::ESA, 0x80); // $8000..$8800
    dsp.write_reg(reg::EDL, 0x01); // 2048 bytes = 512 samples delay
    dsp.write_reg(0x0F, 0x20); // FIR0 = +32 (oldest tap)
    dsp.write_reg(0x7F, 0x40); // FIR7 = +64 (newest tap)
    dsp.write_reg(0x00, 0x7F);
    dsp.write_reg(0x01, 0x7F);
    dsp.write_reg(0x03, 0x10);
    dsp.write_reg(0x05, 0x00);
    dsp.write_reg(0x07, 0x7F);
    dsp.write_reg(reg::KON, 0x01);

    // First 512 samples read zeros from fresh ARAM at $8000..$8800 while writing voice 0 into ring.
    for s in 0..512 {
        let (el, er) = dsp.step_sample_i16(&mut aram);
        assert_eq!(
            (el, er),
            (0, 0),
            "echo must stay silent before 512-sample EDL=1 delay (s={s})"
        );
    }
    // Silence voice 0 now; delayed echo must emerge from ARAM ring buffer after sample 512!
    dsp.write_reg(reg::KOFF, 0x01);
    let mut echo_energy = 0i64;
    for _ in 0..64 {
        let (el, er) = dsp.step_sample_i16(&mut aram);
        echo_energy += i64::from(el.abs()) + i64::from(er.abs());
    }
    assert!(
        echo_energy > 100_000,
        "delayed 8-tap FIR echo must emerge after EDL=1 delay"
    );

    // 3. MUTE flag (FLG.6) silences final output immediately.
    dsp.write_reg(reg::FLG, 0x40);
    assert_eq!(dsp.step_sample_i16(&mut aram), (0, 0));
}

#[test]
fn deterministic_stereo_output_and_zero_drift_catchup() {
    let setup_apu = || {
        let mut apu = SnesApu::new_boxed();
        // Put a looping BRR tone in ARAM + an SPC700 program that configures DSP and plays voice 0.
        apu.aram[0x1000..0x1004].copy_from_slice(&[0x00, 0x20, 0x00, 0x20]);
        apu.aram[0x2000] = 0xB3;
        apu.aram[0x2001..0x2009].copy_from_slice(&[0x3C, 0x79, 0x5B, 0x2E, 0x4C, 0x6A, 0x1F, 0x78]);
        let prog = [
            0x8F, 0x00, 0xF1, // disable IPL
            0x8F, 0x6C, 0xF2, 0x8F, 0x20, 0xF3, // FLG = $20
            0x8F, 0x0C, 0xF2, 0x8F, 0x7F, 0xF3, // MVOLL = $7F
            0x8F, 0x1C, 0xF2, 0x8F, 0x7F, 0xF3, // MVOLR = $7F
            0x8F, 0x5D, 0xF2, 0x8F, 0x10, 0xF3, // DIR = $10
            0x8F, 0x00, 0xF2, 0x8F, 0x7F, 0xF3, // V0 VOLL
            0x8F, 0x01, 0xF2, 0x8F, 0x40, 0xF3, // V0 VOLR (stereo pan!)
            0x8F, 0x03, 0xF2, 0x8F, 0x10, 0xF3, // V0 PITCHH = $10
            0x8F, 0x07, 0xF2, 0x8F, 0x7F, 0xF3, // V0 GAIN = direct max
            0x8F, 0x4C, 0xF2, 0x8F, 0x01, 0xF3, // KON = 1
            0x2F, 0xFE, // infinite BRA self
        ];
        apu.aram[0x0200..0x0200 + prog.len()].copy_from_slice(&prog);
        apu.cpu.pc = 0x0200;
        apu
    };

    // Run 1: single 6400-cycle chunk (200 stereo samples)
    let mut apu_a = setup_apu();
    let mut samples_a = Vec::new();
    apu_a.step_cycles(6400, &mut |l, r| samples_a.push((l, r)));

    // Run 2: uneven catch-up chunks summing to 6400 cycles (must produce bit-identical output!)
    let mut apu_b = setup_apu();
    let mut samples_b = Vec::new();
    let chunks = [13u32, 29, 7, 100, 51, 300, 900, 5000];
    assert_eq!(chunks.iter().sum::<u32>(), 6400);
    for &c in &chunks {
        apu_b.step_cycles(c, &mut |l, r| samples_b.push((l, r)));
    }

    // Run 3: zero-alloc slice API
    let mut apu_c = setup_apu();
    let mut interleaved = [0.0f32; 512];
    let (_ran, frames) = apu_c.step_cycles_into_slice(6400, &mut interleaved);

    assert_eq!(samples_a.len(), 200);
    assert_eq!(
        samples_a, samples_b,
        "uneven catch-up chunks must produce bit-exact stereo"
    );
    assert_eq!(frames, samples_a.len());
    for (i, &(l, r)) in samples_a.iter().enumerate() {
        assert_eq!(interleaved[i * 2].to_bits(), l.to_bits());
        assert_eq!(interleaved[i * 2 + 1].to_bits(), r.to_bits());
    }
    assert!(
        samples_a.iter().any(|&(l, r)| l != 0.0 && l != r),
        "stereo panned voice must produce non-zero L != R output"
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_savestate_split_sections_and_whole_apu_roundtrip() {
    let mut apu = SnesApu::new_boxed();
    apu.aram[0x1000..0x1004].copy_from_slice(&[0x00, 0x20, 0x00, 0x20]);
    apu.aram[0x2000] = 0xA3;
    apu.aram[0x2001..0x2009].copy_from_slice(&[0x4C, 0x3D, 0x6A, 0x2E, 0x5B, 0x1F, 0x79, 0x08]);
    let prog = [
        0x8F, 0x00, 0xF1, // disable IPL
        0x8F, 0x05, 0xFA, // T0 target = 5
        0x8F, 0x01, 0xF1, // enable T0
        0x8F, 0x6C, 0xF2, 0x8F, 0x00, 0xF3, // FLG = 0 (echo enabled!)
        0x8F, 0x0C, 0xF2, 0x8F, 0x7F, 0xF3, // MVOLL
        0x8F, 0x1C, 0xF2, 0x8F, 0x7F, 0xF3, // MVOLR
        0x8F, 0x2C, 0xF2, 0x8F, 0x40, 0xF3, // EVOLL
        0x8F, 0x3C, 0xF2, 0x8F, 0x40, 0xF3, // EVOLR
        0x8F, 0x4D, 0xF2, 0x8F, 0x01, 0xF3, // EON = 1
        0x8F, 0x5D, 0xF2, 0x8F, 0x10, 0xF3, // DIR = $10
        0x8F, 0x6D, 0xF2, 0x8F, 0x80, 0xF3, // ESA = $80
        0x8F, 0x7D, 0xF2, 0x8F, 0x01, 0xF3, // EDL = 1
        0x8F, 0x7F, 0xF2, 0x8F, 0x60, 0xF3, // FIR7 = $60
        0x8F, 0x00, 0xF2, 0x8F, 0x7F, 0xF3, // V0 VOLL
        0x8F, 0x01, 0xF2, 0x8F, 0x60, 0xF3, // V0 VOLR
        0x8F, 0x03, 0xF2, 0x8F, 0x10, 0xF3, // V0 PITCHH
        0x8F, 0x07, 0xF2, 0x8F, 0x7F, 0xF3, // V0 GAIN
        0x8F, 0x4C, 0xF2, 0x8F, 0x01, 0xF3, // KON = 1
        0x2F, 0xFE, // BRA self
    ];
    apu.aram[0x0200..0x0200 + prog.len()].copy_from_slice(&prog);
    apu.cpu.pc = 0x0200;
    apu.write_port(0, 0x12);
    apu.write_port(3, 0x34);

    // Run mid-instruction / mid-echo state with uneven cycles
    let mut discard = |_l: f32, _r: f32| {};
    apu.step_cycles(4013, &mut discard);

    // 1. Serialize all 3 separate WMLT SaveState sections via postcard (SPC700, SDSP, ARAM)
    let spc_bytes = postcard::to_allocvec(&apu.spc700_snapshot()).expect("serialize SPC700");
    let dsp_bytes = postcard::to_allocvec(&apu.sdsp_snapshot()).expect("serialize SDSP");
    let aram_bytes = postcard::to_allocvec(&apu.aram_snapshot()).expect("serialize ARAM");

    let mut restored = SnesApu::new_boxed();
    restored.restore_spc700_snapshot(postcard::from_bytes(&spc_bytes).expect("deserialize SPC700"));
    restored.restore_sdsp_snapshot(postcard::from_bytes(&dsp_bytes).expect("deserialize SDSP"));
    restored.restore_aram_snapshot(&postcard::from_bytes(&aram_bytes).expect("deserialize ARAM"));
    assert_eq!(*apu, *restored);

    // Also verify JSON format round-trip for Spc700 + SDsp (human-readable visit_seq path)
    let dsp_json = serde_json::to_string(&apu.dsp).expect("serialize SDsp JSON");
    let dsp_from_json: SDsp = serde_json::from_str(&dsp_json).expect("deserialize SDsp JSON");
    assert_eq!(apu.dsp, dsp_from_json);

    // Continue running both original and restored APUs for 32000 cycles (1000 samples) -> bit-identical!
    let mut out_orig = Vec::new();
    let mut out_rest = Vec::new();
    apu.step_cycles(32_000, &mut |l, r| {
        out_orig.push((l.to_bits(), r.to_bits()))
    });
    restored.step_cycles(32_000, &mut |l, r| {
        out_rest.push((l.to_bits(), r.to_bits()))
    });
    assert_eq!(
        out_orig, out_rest,
        "restored 3-section SaveState must produce bit-exact audio"
    );
    assert_eq!(*apu, *restored);
}

// ============================================================================
// 4. SingleStepTests/spc700 JSON Runner (tolerates `null` in cycles)
// ============================================================================

fn find_single_step_spc700_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("WASMULATOR_SPC700_TESTS_DIR") {
        let p = PathBuf::from(custom);
        if p.is_dir() {
            let v1 = p.join("v1");
            return Some(if v1.is_dir() { v1 } else { p });
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        "../../../local/test-suites/single-step-spc700/v1",
        "../../../local/test-suites/single-step-spc700",
        "../../../local/test-suites/spc700/v1",
        "../../../local/test-suites/spc700",
    ];
    for rel in candidates {
        let p = manifest_dir.join(rel);
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

fn json_u8(obj: &serde_json::Value, keys: &[&str], case_name: &str) -> u8 {
    for &k in keys {
        if let Some(v) = obj.get(k).and_then(|v| v.as_u64()) {
            return v as u8;
        }
    }
    panic!("missing field {keys:?} in SingleStepTests/spc700 case {case_name}");
}

fn json_u16(obj: &serde_json::Value, keys: &[&str], case_name: &str) -> u16 {
    for &k in keys {
        if let Some(v) = obj.get(k).and_then(|v| v.as_u64()) {
            return v as u16;
        }
    }
    panic!("missing field {keys:?} in SingleStepTests/spc700 case {case_name}");
}

fn run_single_step_spc700_json(json_text: &str, max_cases: usize) -> usize {
    let root: serde_json::Value =
        serde_json::from_str(json_text).expect("parse SingleStepTests/spc700 JSON");
    let cases = root.as_array().expect("root must be JSON array");

    let mut bus = FlatBus::new();
    let mut ran = 0usize;

    for case in cases.iter().take(max_cases) {
        let name = case
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("<unnamed>");
        let init = case.get("initial").expect("missing initial");
        let fin = case.get("final").expect("missing final");
        let cycles = case
            .get("cycles")
            .and_then(|v| v.as_array())
            .expect("missing cycles array");

        // Validate every cycle entry tolerates `null` addr/val cleanly (internal/wait cycles).
        for entry in cycles {
            let arr = entry.as_array().expect("cycle entry must be array");
            assert!(arr.len() >= 3, "cycle tuple too short on {name}");
            assert!(arr[0].is_null() || arr[0].is_u64());
            assert!(arr[1].is_null() || arr[1].is_u64());
            assert!(arr[2].is_string());
        }

        let mut cpu = Spc700::new();
        cpu.pc = json_u16(init, &["pc"], name);
        cpu.a = json_u8(init, &["a"], name);
        cpu.x = json_u8(init, &["x"], name);
        cpu.y = json_u8(init, &["y"], name);
        cpu.sp = json_u8(init, &["sp", "s"], name);
        cpu.psw = json_u8(init, &["psw", "ps", "p"], name);

        let init_ram = init
            .get("ram")
            .and_then(|v| v.as_array())
            .expect("missing initial.ram");
        for pair in init_ram {
            let p = pair.as_array().expect("ram pair");
            let addr = p[0].as_u64().expect("ram addr") as u16;
            let val = p[1].as_u64().expect("ram val") as u8;
            bus.ram[addr as usize] = val;
        }

        bus.clear_log();
        let cyc = cpu.step(&mut bus);

        assert_eq!(
            usize::from(cyc),
            cycles.len(),
            "cycle count mismatch on {name}: got {cyc}, expected {}",
            cycles.len()
        );
        assert_eq!(
            bus.total_bus_cycles(),
            cycles.len(),
            "bus tick mismatch on {name}"
        );
        assert_eq!(
            cpu.pc,
            json_u16(fin, &["pc"], name),
            "PC mismatch on {name}"
        );
        assert_eq!(cpu.a, json_u8(fin, &["a"], name), "A mismatch on {name}");
        assert_eq!(cpu.x, json_u8(fin, &["x"], name), "X mismatch on {name}");
        assert_eq!(cpu.y, json_u8(fin, &["y"], name), "Y mismatch on {name}");
        assert_eq!(
            cpu.sp,
            json_u8(fin, &["sp", "s"], name),
            "SP mismatch on {name}"
        );
        assert_eq!(
            cpu.psw,
            json_u8(fin, &["psw", "ps", "p"], name),
            "PSW mismatch on {name}: got {:#04X}, expected {:#04X}",
            cpu.psw,
            json_u8(fin, &["psw", "ps", "p"], name)
        );

        let fin_ram = fin
            .get("ram")
            .and_then(|v| v.as_array())
            .expect("missing final.ram");
        for pair in fin_ram {
            let p = pair.as_array().expect("ram pair");
            let addr = p[0].as_u64().expect("ram addr") as u16;
            let val = p[1].as_u64().expect("ram val") as u8;
            assert_eq!(
                bus.ram[addr as usize], val,
                "RAM[{addr:#06X}] mismatch on {name}"
            );
        }

        ran += 1;
    }

    ran
}

#[test]
fn single_step_spc700_json_runner_self_test() {
    // Clean-room synthetic vectors matching SingleStepTests/spc700 schema including `null` wait cycles:
    // 1) DIV YA, X ($9E, 12 cycles, X=0 overflow + null wait entries)
    // 2) TSET1 !$1234 ($0E, 6 cycles, N/Z from A - [addr])
    // 3) BRK ($0F, 8 cycles, pushes old PSW before B=1, I=0)
    let sample = r#"[
      {
        "name": "9e div ya, x zero-divisor synthetic",
        "initial": {
          "pc": 4096, "a": 52, "x": 0, "y": 18, "sp": 239, "psw": 1,
          "ram": [[4096, 158], [4097, 0]]
        },
        "final": {
          "pc": 4097, "a": 237, "x": 0, "y": 52, "sp": 239, "psw": 201,
          "ram": [[4096, 158], [4097, 0]]
        },
        "cycles": [
          [4096, 158, "read"], [4097, 0, "read"],
          [null, null, "wait"], [null, null, "wait"], [null, null, "wait"], [null, null, "wait"],
          [null, null, "wait"], [null, null, "wait"], [null, null, "wait"], [null, null, "wait"],
          [null, null, "wait"], [null, null, "wait"]
        ]
      },
      {
        "name": "0e tset1 synthetic",
        "initial": {
          "pc": 8192, "a": 5, "x": 0, "y": 0, "sp": 239, "psw": 2,
          "ram": [[8192, 14], [8193, 52], [8194, 18], [4660, 10]]
        },
        "final": {
          "pc": 8195, "a": 5, "x": 0, "y": 0, "sp": 239, "psw": 128,
          "ram": [[8192, 14], [8193, 52], [8194, 18], [4660, 15]]
        },
        "cycles": [
          [8192, 14, "read"], [8193, 52, "read"], [8194, 18, "read"],
          [4660, 10, "read"], [4660, 10, "read"], [4660, 15, "write"]
        ]
      },
      {
        "name": "0f brk synthetic",
        "initial": {
          "pc": 12288, "a": 0, "x": 0, "y": 0, "sp": 239, "psw": 4,
          "ram": [[12288, 15], [12289, 0], [65502, 112], [65503, 128]]
        },
        "final": {
          "pc": 32880, "a": 0, "x": 0, "y": 0, "sp": 236, "psw": 16,
          "ram": [
            [12288, 15], [12289, 0],
            [495, 48], [494, 1], [493, 4],
            [65502, 112], [65503, 128]
          ]
        },
        "cycles": [
          [12288, 15, "read"], [12289, 0, "read"],
          [495, 48, "write"], [494, 1, "write"], [493, 4, "write"],
          [null, null, "wait"], [65502, 112, "read"], [65503, 128, "read"]
        ]
      }
    ]"#;
    assert_eq!(run_single_step_spc700_json(sample, 100), 3);
}

#[test]
fn single_step_tests_spc700_if_present() {
    let Some(dir) = find_single_step_spc700_dir() else {
        // Optional external SingleStepTests/spc700 vectors not downloaded yet.
        return;
    };

    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read SingleStepTests/spc700 directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    entries.sort();

    let file_count = entries.len();
    let mut total_cases = 0usize;
    for path in entries {
        let text = std::fs::read_to_string(&path).expect("read SingleStepTests/spc700 JSON file");
        total_cases += run_single_step_spc700_json(&text, usize::MAX);
    }
    println!("SingleStepTests/spc700: passed {total_cases} vectors across {file_count} files");
    assert!(
        total_cases > 0,
        "SingleStepTests/spc700 directory contained no JSON files"
    );
}
