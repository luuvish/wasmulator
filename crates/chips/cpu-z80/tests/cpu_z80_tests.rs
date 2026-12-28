// SPDX-License-Identifier: MIT
//! Comprehensive unit tests, SingleStepTests/z80 JSON vector harness, and
//! CP/M BDOS (`ZEXDOC`/`ZEXALL`) + ZX `.tap` (`raxoft/z80test`) runner for `wasmulator-cpu-z80`.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use wasmulator_cpu_z80::disasm::OpcodeSpace;
use wasmulator_cpu_z80::{disassemble_at, flags, vectors, BusZ80, CpuZ80, InterruptMode};

struct TestBus {
    ram: [u8; 65536],
    io_reads: VecDeque<(u16, u8)>,
    io_writes: Vec<(u16, u8)>,
    irq_data: VecDeque<u8>,
    default_irq_data: u8,
    m1_wait: u8,
}

impl TestBus {
    fn new() -> Self {
        Self {
            ram: [0u8; 65536],
            io_reads: VecDeque::new(),
            io_writes: Vec::new(),
            irq_data: VecDeque::new(),
            default_irq_data: 0xFF,
            m1_wait: 0,
        }
    }

    fn load(&mut self, addr: u16, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.ram[addr.wrapping_add(i as u16) as usize] = b;
        }
    }

    fn push_io_read(&mut self, port: u16, val: u8) {
        self.io_reads.push_back((port, val));
    }
}

impl BusZ80 for TestBus {
    fn read_mem(&mut self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    fn write_mem(&mut self, addr: u16, val: u8) {
        self.ram[addr as usize] = val;
    }

    fn peek_mem(&self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    fn read_io(&mut self, port: u16) -> u8 {
        if let Some((expected_port, val)) = self.io_reads.pop_front() {
            assert_eq!(
                port, expected_port,
                "I/O read port mismatch: got {port:#06X}, expected {expected_port:#06X}"
            );
            val
        } else {
            0xFF
        }
    }

    fn write_io(&mut self, port: u16, val: u8) {
        self.io_writes.push((port, val));
    }

    fn read_irq_data(&mut self) -> u8 {
        self.irq_data.pop_front().unwrap_or(self.default_irq_data)
    }

    fn m1_wait_states(&mut self, _addr: u16) -> u8 {
        self.m1_wait
    }
}

#[test]
fn power_on_reset_accessors_and_trace_snapshot() {
    let mut cpu = CpuZ80::new();
    assert_eq!(cpu.pc, 0x0000);
    assert_eq!(cpu.sp, 0xFFFF);
    assert_eq!(cpu.af(), 0xFFFF);
    assert_eq!(cpu.im, InterruptMode::Mode0);
    assert!(!cpu.iff1);
    assert!(!cpu.iff2);
    assert!(!cpu.is_halted());

    cpu.set_bc(0x1234);
    cpu.set_de(0x5678);
    cpu.set_hl(0x9ABC);
    cpu.set_ixh(0xDE);
    cpu.set_ixl(0xAD);
    cpu.set_iyh(0xBE);
    cpu.set_iyl(0xEF);
    assert_eq!((cpu.b, cpu.c), (0x12, 0x34));
    assert_eq!((cpu.d, cpu.e), (0x56, 0x78));
    assert_eq!((cpu.h, cpu.l), (0x9A, 0xBC));
    assert_eq!(cpu.ix, 0xDEAD);
    assert_eq!(cpu.iy, 0xBEEF);

    let mut bus = TestBus::new();
    bus.load(0x0000, &[0xDD, 0x21, 0x78, 0x56]); // LD IX, $5678 (14T)
    let (cyc, trace) = cpu.step_with_trace(&mut bus);
    assert_eq!(cyc, 14);
    assert_eq!(trace.pc, 0x0000);
    assert_eq!(trace.len, 4);
    assert_eq!(trace.bytes, [0xDD, 0x21, 0x78, 0x56]);
    assert_eq!(trace.ix, 0xDEAD);
    assert_eq!(trace.cycles, 0);
    assert_eq!(cpu.ix, 0x5678);
    assert_eq!(cpu.pc, 0x0004);
    assert_eq!(cpu.r, 2);
    assert_eq!(cpu.cycles, 14);

    // Warm reset preserves GP registers and cycle counter, resets PC/SP/AF/I/R/IM/IFF
    cpu.i = 0x42;
    cpu.im = InterruptMode::Mode2;
    cpu.iff1 = true;
    cpu.iff2 = true;
    cpu.reset();
    assert_eq!(cpu.pc, 0x0000);
    assert_eq!(cpu.sp, 0xFFFF);
    assert_eq!(cpu.af(), 0xFFFF);
    assert_eq!(cpu.bc(), 0x1234);
    assert_eq!(cpu.i, 0);
    assert_eq!(cpu.r, 0);
    assert_eq!(cpu.im, InterruptMode::Mode0);
    assert!(!cpu.iff1 && !cpu.iff2);
    assert_eq!(cpu.cycles, 14);
}

#[test]
fn loads_exchanges_stack_and_wz_behavior() {
    let mut bus = TestBus::new();
    bus.ram[0x2000] = 0x5A;
    bus.ram[0x3000] = 0x34;
    bus.ram[0x3001] = 0x12;

    bus.load(
        0x0100,
        &[
            0x31, 0x00, 0xF0, // LD SP, $F000 (10)
            0x01, 0x00, 0x20, // LD BC, $2000 (10)
            0x0A, // LD A, (BC) -> A=$5A, WZ=$2001 (7)
            0x11, 0xFF, 0x20, // LD DE, $20FF (10)
            0x12, // LD (DE), A -> ram[$20FF]=$5A, WZ=($5A<<8)|$00=$5A00 (7)
            0x2A, 0x00, 0x30, // LD HL, ($3000) -> HL=$1234, WZ=$3001 (16)
            0xEB, // EX DE, HL -> DE=$1234, HL=$20FF (4)
            0xE5, // PUSH HL -> pushes $20FF (11)
            0x21, 0xCD, 0xAB, // LD HL, $ABCD (10)
            0xE3, // EX (SP), HL -> HL=$20FF, stack=$ABCD, WZ=$20FF (19)
            0xD9, // EXX (4)
            0x08, // EX AF, AF' (4)
            0xF9, // LD SP, HL (6)
        ],
    );

    let mut cpu = CpuZ80::new();
    cpu.pc = 0x0100;
    cpu.af_ = 0x4200;
    cpu.bc_ = 0x1111;
    cpu.de_ = 0x2222;
    cpu.hl_ = 0x3333;

    assert_eq!(cpu.step(&mut bus), 10);
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(cpu.step(&mut bus), 10);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.a, 0x5A);
    assert_eq!(cpu.wz, 0x2001);

    assert_eq!(cpu.step(&mut bus), 10);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(bus.ram[0x20FF], 0x5A);
    // Low byte wraps mod 256, high byte takes A
    assert_eq!(cpu.wz, 0x5A00);

    assert_eq!(cpu.step(&mut bus), 16);
    assert_eq!(cpu.hl(), 0x1234);
    assert_eq!(cpu.wz, 0x3001);

    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.de(), 0x1234);
    assert_eq!(cpu.hl(), 0x20FF);

    assert_eq!(cpu.step(&mut bus), 11);
    assert_eq!(cpu.sp, 0xEFFE);
    assert_eq!(bus.ram[0xEFFE], 0xFF);
    assert_eq!(bus.ram[0xEFFF], 0x20);

    assert_eq!(cpu.step(&mut bus), 10);
    assert_eq!(cpu.step(&mut bus), 19);
    assert_eq!(cpu.hl(), 0x20FF);
    assert_eq!(cpu.wz, 0x20FF);
    assert_eq!(bus.ram[0xEFFE], 0xCD);
    assert_eq!(bus.ram[0xEFFF], 0xAB);

    assert_eq!(cpu.step(&mut bus), 4); // EXX
    assert_eq!(cpu.bc(), 0x1111);
    assert_eq!(cpu.de(), 0x2222);
    assert_eq!(cpu.hl(), 0x3333);
    assert_eq!(cpu.hl_, 0x20FF);

    assert_eq!(cpu.step(&mut bus), 4); // EX AF, AF'
    assert_eq!(cpu.af(), 0x4200);
    assert_eq!(cpu.q, 0);

    assert_eq!(cpu.step(&mut bus), 6); // LD SP, HL
    assert_eq!(cpu.sp, 0x3333);
}

#[test]
fn alu8_daa_cp_xy_cpl_neg_and_scf_ccf_q_latch() {
    let mut bus = TestBus::new();
    bus.load(
        0x0200,
        &[
            0x3E, 0x15, // LD A, $15 (7)
            0xC6, 0x27, // ADD A, $27 -> $3C, H=0 (7)
            0x27, // DAA -> $42, C=0, H=1 (4)
            0x3E, 0x99, // LD A, $99 (7)
            0xC6, 0x01, // ADD A, $01 -> $9A (7)
            0x27, // DAA -> $00, Z=1, C=1, H=1, P=1 (4)
            0x3E, 0x40, // LD A, $40 (7)
            0xD6, 0x13, // SUB $13 -> $2D, N=1, H=1 (7)
            0x27, // DAA -> $27, N=1, C=0 (4)
            // CP undocumented XY test: A=$00, CP $28 -> res=$D8 (bits 5,3=0,1), val=$28 (bits 5,3=1,1)
            0x3E, 0x00, // LD A, $00 (7)
            0xFE, 0x28, // CP $28 -> X=1, Y=1 from operand $28! (7)
            // CPL test
            0x3E, 0x55, // LD A, $55 (7)
            0x2F, // CPL -> A=$AA, H=1, N=1, Y=1, X=1 from A=$AA (4)
            // NEG and undocumented NEG mirror
            0x3E, 0x80, // LD A, $80 (7)
            0xED, 0x44, // NEG -> A=$80, PV=1, C=1, S=1, N=1, H=0 (8)
            0x3E, 0x01, // LD A, $01 (7)
            0xED, 0x7C, // *NEG -> A=$FF, C=1, H=1, N=1, PV=0 (8)
        ],
    );

    let mut cpu = CpuZ80::new();
    cpu.pc = 0x0200;

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.a, 0x42);
    assert!(!cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::H));

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0x00);
    assert!(cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::H));
    assert!(cpu.get_flag(flags::PV));

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0x27);
    assert!(cpu.get_flag(flags::N));
    assert!(!cpu.get_flag(flags::C));

    // CP operand XY check
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0x00);
    assert_eq!(cpu.f & flags::XY, 0x28);
    assert!(cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::S));

    // CPL
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0xAA);
    assert!(cpu.get_flag(flags::H));
    assert!(cpu.get_flag(flags::N));
    assert_eq!(cpu.f & flags::XY, 0xAA & flags::XY);

    // NEG $80 -> $80 (overflow)
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.a, 0x80);
    assert!(cpu.get_flag(flags::PV));
    assert!(cpu.get_flag(flags::C));
    assert!(!cpu.get_flag(flags::H));

    // Undocumented *NEG mirror ($ED $7C)
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.a, 0xFF);
    assert!(cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::H));
    assert!(!cpu.get_flag(flags::PV));

    // Patrik Rak Q-latch tests for SCF and CCF:
    // Case 1: After flag-modifying op (Q = F): SCF copies XY solely from A.
    bus.load(
        0x0300,
        &[
            0x3E, 0x28, // LD A, $28
            0xB7, // OR A -> sets F=$28 (Y=1, X=1), Q=$28
            0x37, // SCF -> prev_q=$28 == F, so XY = A & $28 = $28
            // Case 2: POP AF clears Q, then LD A, 0, SCF -> XY = (F | A) & $28 = $28
            0x01, 0x28, 0x00, // LD BC, $0028 (F=$28, A=$00)
            0xC5, // PUSH BC
            0xF1, // POP AF -> A=$00, F=$28, Q=0!
            0x37, // SCF -> prev_q=0, so XY = (F | A) & $28 = $28!
            // Case 3: Flag-modifying XOR A clears F=$44 (XY=0), Q=$44 -> CCF sets H=0, C=1, XY=0
            0xAF, // XOR A -> A=0, F=$44, Q=$44
            0x3F, // CCF -> C=1, H=0, XY=0
            // Case 4: DD 37 (prefixed SCF): DD prefix clears Q!
            // With A=0, F=$28, Q=$28 -> DD clears Q to 0 -> XY = (F | A) & $28 = $28!
            0xDD, 0x37, // *SCF (8T)
        ],
    );
    cpu.pc = 0x0300;
    cpu.sp = 0xF000;
    cpu.step(&mut bus); // LD A, $28
    cpu.step(&mut bus); // OR A
    assert_eq!(cpu.q, cpu.f);
    cpu.step(&mut bus); // SCF
    assert_eq!(cpu.f & flags::XY, 0x28);
    assert!(cpu.get_flag(flags::C));

    cpu.step(&mut bus); // LD BC, $0028
    cpu.step(&mut bus); // PUSH BC
    cpu.step(&mut bus); // POP AF
    assert_eq!(cpu.a, 0x00);
    assert_eq!(cpu.f, 0x28);
    assert_eq!(cpu.q, 0);
    cpu.step(&mut bus); // SCF with Q=0 -> preserves F's XY bits!
    assert_eq!(cpu.f & flags::XY, 0x28);

    cpu.step(&mut bus); // XOR A
    cpu.step(&mut bus); // CCF
    assert!(cpu.get_flag(flags::C));
    assert!(!cpu.get_flag(flags::H));
    assert_eq!(cpu.f & flags::XY, 0x00);

    // Manually set A=0, F=$28, Q=$28 to prove DD prefix zeroes Q before SCF
    cpu.a = 0x00;
    cpu.f = 0x28;
    cpu.q = 0x28;
    assert_eq!(cpu.step(&mut bus), 8); // DD 37
    assert_eq!(cpu.f & flags::XY, 0x28);
    assert!(cpu.get_flag(flags::C));
}

#[test]
fn alu16_add_adc_sbc_and_wz() {
    let mut bus = TestBus::new();
    bus.load(
        0x0400,
        &[
            0x21, 0xFF, 0x0F, // LD HL, $0FFF (10)
            0x01, 0x01, 0x00, // LD BC, $0001 (10)
            0x09, // ADD HL, BC -> $1000, H=1, C=0, WZ=$1000 (11)
            0x37, // SCF (4)
            0x21, 0xFF, 0x7F, // LD HL, $7FFF (10)
            0x11, 0x00, 0x00, // LD DE, $0000 (10)
            0xED, 0x5A, // ADC HL, DE -> $8000, S=1, PV=1, H=1, C=0, WZ=$8000 (15)
            0xED, 0x52, // SBC HL, DE -> $8000 (C=0), S=1, N=1, PV=0, WZ=$8001 (15)
            0xED, 0x62, // SBC HL, HL -> $0000, Z=1, N=1, C=0 (15)
            0xDD, 0x21, 0xFF, 0xFF, // LD IX, $FFFF (14)
            0xDD, 0x29, // ADD IX, IX -> $FFFE, C=1, H=1, WZ=$0000 (15)
        ],
    );

    let mut cpu = CpuZ80::new();
    cpu.pc = 0x0400;
    cpu.f = flags::Z | flags::S | flags::PV;

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 11);
    assert_eq!(cpu.hl(), 0x1000);
    assert_eq!(cpu.wz, 0x1000);
    assert!(cpu.get_flag(flags::H));
    assert!(!cpu.get_flag(flags::C));
    // S, Z, PV preserved by ADD HL
    assert!(cpu.get_flag(flags::Z) && cpu.get_flag(flags::S) && cpu.get_flag(flags::PV));

    cpu.step(&mut bus); // SCF
    cpu.step(&mut bus); // LD HL, $7FFF
    cpu.step(&mut bus); // LD DE, $0000
    assert_eq!(cpu.step(&mut bus), 15); // ADC HL, DE
    assert_eq!(cpu.hl(), 0x8000);
    assert_eq!(cpu.wz, 0x8000);
    assert!(cpu.get_flag(flags::S));
    assert!(cpu.get_flag(flags::PV));
    assert!(cpu.get_flag(flags::H));
    assert!(!cpu.get_flag(flags::C));

    assert_eq!(cpu.step(&mut bus), 15); // SBC HL, DE
    assert_eq!(cpu.hl(), 0x8000);
    assert_eq!(cpu.wz, 0x8001);
    assert!(cpu.get_flag(flags::N));

    assert_eq!(cpu.step(&mut bus), 15); // SBC HL, HL
    assert_eq!(cpu.hl(), 0x0000);
    assert!(cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::C));

    assert_eq!(cpu.step(&mut bus), 14); // LD IX, $FFFF
    assert_eq!(cpu.step(&mut bus), 15); // ADD IX, IX
    assert_eq!(cpu.ix, 0xFFFE);
    assert_eq!(cpu.wz, 0x0000);
    assert!(cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::H));
}

#[test]
fn cb_sll_bit_memptr_rld_rrd_and_ddcb_register_copy() {
    let mut bus = TestBus::new();
    bus.ram[0x4000] = 0x80;
    bus.ram[0x5002] = 0x00;
    bus.ram[0x6000] = 0x34;

    bus.load(
        0x0500,
        &[
            0x06, 0x80, // LD B, $80 (7)
            0xCB, 0x30, // *SLL B -> B=$01, C=1 (8)
            0xCB, 0x40, // BIT 0, B -> Z=0, XY from B=$01 (0) (8)
            // BIT 7, (HL): XY comes from WZ >> 8!
            0x21, 0x00, 0x40, // LD HL, $4000 (10)
            0xCB, 0x7E, // BIT 7, (HL) -> Z=0, S=1, XY from WZ >> 8 (12)
            // DDCB BIT 0, (IX+$02): sets WZ = IX + 2 = $5002, XY comes from $50 & $28 = $00
            0xDD, 0x21, 0x00, 0x50, // LD IX, $5000 (14)
            0xDD, 0xCB, 0x02, 0x46, // BIT 0, (IX+$02) (20)
            // DDCB undocumented copy-to-register: *SLL (IX+$02), H -> writes $01 to ram[$5002] AND H (NOT IXH!)
            0xDD, 0xCB, 0x02, 0x34, // *SLL (IX+$02), H (23)
            // FDCB undocumented SET 7, (IY-$01), C
            0xFD, 0x21, 0x03, 0x50, // LD IY, $5003 (14)
            0xFD, 0xCB, 0xFF, 0xF9, // *SET 7, (IY-$01), C -> ram[$5002]=$81, C=$81 (23)
            // RLD and RRD at $6000 (ram[$6000]=$34, A=$12)
            0x21, 0x00, 0x60, // LD HL, $6000 (10)
            0x3E, 0x12, // LD A, $12 (7)
            0xED, 0x6F, // RLD -> A=$13, ram[$6000]=$42, WZ=$6001 (18)
            0xED, 0x67, // RRD -> A=$12, ram[$6000]=$34, WZ=$6001 (18)
        ],
    );

    let mut cpu = CpuZ80::new();
    cpu.pc = 0x0500;
    cpu.wz = 0x2899; // High byte = $28 (both Y and X bits set!)

    cpu.step(&mut bus); // LD B, $80
    assert_eq!(cpu.step(&mut bus), 8); // *SLL B
    assert_eq!(cpu.b, 0x01);
    assert!(cpu.get_flag(flags::C));

    assert_eq!(cpu.step(&mut bus), 8); // BIT 0, B
    assert!(!cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::PV));
    assert!(cpu.get_flag(flags::H));
    assert_eq!(cpu.f & flags::XY, 0x00);

    cpu.step(&mut bus); // LD HL, $4000
    assert_eq!(cpu.step(&mut bus), 12); // BIT 7, (HL)
    assert!(!cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::S));
    assert_eq!(cpu.f & flags::XY, 0x28); // Leaked from WZ = $2899!

    cpu.step(&mut bus); // LD IX, $5000
    cpu.wz = 0xFFFF;
    assert_eq!(cpu.step(&mut bus), 20); // BIT 0, (IX+$02)
    assert_eq!(cpu.wz, 0x5002);
    assert!(cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::PV));
    assert_eq!(cpu.f & flags::XY, 0x50 & flags::XY);

    cpu.ix = 0x5000;
    cpu.h = 0xAA;
    assert_eq!(cpu.step(&mut bus), 23); // *SLL (IX+$02), H
    assert_eq!(bus.ram[0x5002], 0x01);
    assert_eq!(cpu.h, 0x01);
    assert_eq!(cpu.ixh(), 0x50); // IXH untouched!

    cpu.step(&mut bus); // LD IY, $5003
    assert_eq!(cpu.step(&mut bus), 23); // *SET 7, (IY-$01), C
    assert_eq!(bus.ram[0x5002], 0x81);
    assert_eq!(cpu.c, 0x81);

    cpu.step(&mut bus); // LD HL, $6000
    cpu.step(&mut bus); // LD A, $12
    assert_eq!(cpu.step(&mut bus), 18); // RLD
    assert_eq!(cpu.a, 0x13);
    assert_eq!(bus.ram[0x6000], 0x42);
    assert_eq!(cpu.wz, 0x6001);

    assert_eq!(cpu.step(&mut bus), 18); // RRD
    assert_eq!(cpu.a, 0x12);
    assert_eq!(bus.ram[0x6000], 0x34);
    assert_eq!(cpu.wz, 0x6001);
}

#[test]
fn indexed_undocumented_ixh_ixl_hl_rule_and_prefix_chaining() {
    let mut bus = TestBus::new();
    bus.ram[0x1238] = 0x77;

    bus.load(
        0x0600,
        &[
            0xDD, 0x26, 0x12, // *LD IXH, $12 (11)
            0xDD, 0x2E, 0x34, // *LD IXL, $34 (11)
            0xDD, 0x24, // *INC IXH -> $13 (8)
            0xDD, 0x2D, // *DEC IXL -> $33 (8)
            0xDD, 0x65, // *LD IXH, IXL -> IX=$3333 (8)
            // H/L non-substitution rule: LD H, (IX+$04) writes H, NOT IXH!
            0xDD, 0x21, 0x34, 0x12, // LD IX, $1234 (14)
            0xDD, 0x66, 0x04, // LD H, (IX+$04) -> H=$77, IXH still $12 (19)
            // DD EB is STILL EX DE, HL (never EX DE, IX!)
            0x11, 0xAA, 0xBB, // LD DE, $BBAA (10)
            0xDD, 0xEB, // *EX DE, HL (8)
            // Prefix chaining: DD FD 21 99 88 -> LD IY, $8899 (4 + 14 = 18T, R += 3)
            0xDD, 0xFD, 0x21, 0x99, 0x88,
            // DD ED 44 -> DD ignored, executes NEG (4 + 8 = 12T, R += 3)
            0x3E, 0x05, // LD A, $05
            0xDD, 0xED, 0x44,
        ],
    );

    let mut cpu = CpuZ80::new();
    cpu.pc = 0x0600;

    assert_eq!(cpu.step(&mut bus), 11);
    assert_eq!(cpu.step(&mut bus), 11);
    assert_eq!(cpu.ix, 0x1234);
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.ix, 0x1333);
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.ix, 0x3333);

    cpu.step(&mut bus); // LD IX, $1234
    assert_eq!(cpu.step(&mut bus), 19); // LD H, (IX+$04)
    assert_eq!(cpu.h, 0x77);
    assert_eq!(cpu.ix, 0x1234);

    cpu.step(&mut bus); // LD DE, $BBAA
    assert_eq!(cpu.step(&mut bus), 8); // DD EB
    assert_eq!(cpu.hl(), 0xBBAA);
    assert_eq!(cpu.de() >> 8, 0x77);
    assert_eq!(cpu.ix, 0x1234);

    // Chained DD FD 21 99 88 with pending INT must NOT take INT between DD and FD
    cpu.iff1 = true;
    cpu.set_int_line(true);
    // Disable INT only after checking prefix_inhibit blocks it between DD and FD:
    cpu.set_int_line(false);
    let r_before = cpu.r;
    assert_eq!(cpu.step(&mut bus), 4); // redundant DD
    cpu.set_int_line(true); // assert INT right between DD and FD!
    assert_eq!(cpu.step(&mut bus), 14); // FD 21 99 88 must run before INT!
    assert_eq!(cpu.iy, 0x8899);
    assert_eq!(cpu.r.wrapping_sub(r_before) & 0x7F, 3);
    cpu.set_int_line(false);

    // Chained DD ED 44
    cpu.step(&mut bus); // LD A, $05
    let c1 = cpu.step(&mut bus);
    let c2 = cpu.step(&mut bus);
    assert_eq!(c1 + c2, 12);
    assert_eq!(cpu.a, 0xFB);
}

#[test]
fn control_flow_cycles_and_wz_updates() {
    let mut bus = TestBus::new();
    bus.load(
        0x0700,
        &[
            0x31, 0x00, 0xF0, // LD SP, $F000 (10)
            0x06, 0x02, // LD B, 2 (7)
            0x10, 0xFE, // DJNZ $0705 (taken: 13, not taken: 8)
            0xAF, // XOR A -> Z=1 (4)
            0x20, 0x05, // JR NZ, +5 (not taken: 7, WZ unchanged)
            0x28, 0x02, // JR Z, +2 (taken: 12, WZ=$070E)
            0x00, 0x00, // skipped
            0xC2, 0x34, 0x12, // JP NZ, $1234 (not taken: 10, WZ STILL $1234!)
            0xC4, 0x78, 0x56, // CALL NZ, $5678 (not taken: 10, WZ STILL $5678!)
            0xCC, 0x50, 0x07, // CALL Z, $0750 (taken: 17, WZ=$0750)
            0x21, 0x60, 0x07, // LD HL, $0760 (10)
            0xE9, // JP (HL) -> PC=$0760, WZ unchanged! (4)
        ],
    );
    bus.load(
        0x0750,
        &[
            0xC0, // RET NZ (not taken: 5)
            0xC8, // RET Z (taken: 11, WZ=$0717)
        ],
    );

    let mut cpu = CpuZ80::new();
    cpu.pc = 0x0700;

    cpu.step(&mut bus); // LD SP
    cpu.step(&mut bus); // LD B, 2
    assert_eq!(cpu.step(&mut bus), 13); // DJNZ taken (B=1)
    assert_eq!(cpu.pc, 0x0705);
    assert_eq!(cpu.wz, 0x0705);
    assert_eq!(cpu.step(&mut bus), 8); // DJNZ not taken (B=0)
    assert_eq!(cpu.pc, 0x0707);

    cpu.step(&mut bus); // XOR A
    cpu.wz = 0xAAAA;
    assert_eq!(cpu.step(&mut bus), 7); // JR NZ not taken
    assert_eq!(cpu.wz, 0xAAAA);
    assert_eq!(cpu.step(&mut bus), 12); // JR Z taken
    assert_eq!(cpu.pc, 0x070E);
    assert_eq!(cpu.wz, 0x070E);

    assert_eq!(cpu.step(&mut bus), 10); // JP NZ not taken, WZ=$1234
    assert_eq!(cpu.pc, 0x0711);
    assert_eq!(cpu.wz, 0x1234);

    assert_eq!(cpu.step(&mut bus), 10); // CALL NZ not taken, WZ=$5678
    assert_eq!(cpu.pc, 0x0714);
    assert_eq!(cpu.wz, 0x5678);

    assert_eq!(cpu.step(&mut bus), 17); // CALL Z taken
    assert_eq!(cpu.pc, 0x0750);
    assert_eq!(cpu.wz, 0x0750);

    assert_eq!(cpu.step(&mut bus), 5); // RET NZ not taken
    assert_eq!(cpu.step(&mut bus), 11); // RET Z taken
    assert_eq!(cpu.pc, 0x0717);
    assert_eq!(cpu.wz, 0x0717);

    cpu.step(&mut bus); // LD HL, $0760
    assert_eq!(cpu.step(&mut bus), 4); // JP (HL)
    assert_eq!(cpu.pc, 0x0760);
    assert_eq!(cpu.wz, 0x0717); // Unchanged!
}

#[test]
fn io_and_block_instructions_exact_flags_ports_and_cycles() {
    let mut bus = TestBus::new();

    // 1. IN A,(n), OUT (n),A, IN (C), OUT (C),0
    bus.push_io_read(0xE3F9, 0x9B);
    bus.push_io_read(0x2233, 0x00);
    bus.load(
        0x0800,
        &[
            0x3E, 0xE3, // LD A, $E3
            0xDB, 0xF9, // IN A, ($F9) -> port $E3F9, WZ=$E3FA (11)
            0xD3, 0xFF, // OUT ($FF), A -> port $9BFF, WZ=$9B00 (11)
            0x01, 0x33, 0x22, // LD BC, $2233
            0xED, 0x70, // *IN (C) -> port $2233 reads $00 -> Z=1, PV=1, WZ=$2234 (12)
            0xED, 0x71, // *OUT (C), 0 -> port $2233 writes $00, WZ=$2234 (12)
        ],
    );

    let mut cpu = CpuZ80::new();
    cpu.pc = 0x0800;
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 11);
    assert_eq!(cpu.a, 0x9B);
    assert_eq!(cpu.wz, 0xE3FA);
    assert_eq!(cpu.step(&mut bus), 11);
    assert_eq!(bus.io_writes[0], (0x9BFF, 0x9B));
    assert_eq!(cpu.wz, 0x9B00);
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 12);
    assert!(cpu.get_flag(flags::Z) && cpu.get_flag(flags::PV));
    assert_eq!(cpu.wz, 0x2234);
    assert_eq!(cpu.step(&mut bus), 12);
    assert_eq!(bus.io_writes[1], (0x2233, 0x00));

    // 2. LDIR at $2800 (high byte = $28 so repeating step leaks XY = $28!)
    bus.load(0x3000, &[0x11, 0x22]);
    bus.load(0x2800, &[0xED, 0xB0]); // LDIR
    cpu.pc = 0x2800;
    cpu.set_hl(0x3000);
    cpu.set_de(0x3100);
    cpu.set_bc(0x0002);
    cpu.a = 0x00;

    // Iteration 1 (repeating: BC becomes 1 != 0 -> 21T, PC stays $2800, WZ=$2801, XY=$28)
    assert_eq!(cpu.step(&mut bus), 21);
    assert_eq!(cpu.pc, 0x2800);
    assert_eq!(cpu.wz, 0x2801);
    assert_eq!(bus.ram[0x3100], 0x11);
    assert!(cpu.get_flag(flags::PV));
    assert_eq!(cpu.f & flags::XY, 0x28);

    // Iteration 2 (final: BC becomes 0 -> 16T, PC=$2802, PV=0, n=$22+$00 -> Y=bit1(1), X=bit3(0))
    assert_eq!(cpu.step(&mut bus), 16);
    assert_eq!(cpu.pc, 0x2802);
    assert_eq!(bus.ram[0x3101], 0x22);
    assert!(!cpu.get_flag(flags::PV));
    assert_eq!(cpu.f & flags::XY, flags::Y);

    // 3. CPIR: finds match on 2nd byte
    bus.load(0x3200, &[0x10, 0x42]);
    bus.load(0x2810, &[0xED, 0xB1]); // CPIR
    cpu.pc = 0x2810;
    cpu.a = 0x42;
    cpu.set_hl(0x3200);
    cpu.set_bc(0x0005);
    assert_eq!(cpu.step(&mut bus), 21); // miss, repeats
    assert_eq!(cpu.pc, 0x2810);
    assert_eq!(cpu.wz, 0x2811);
    assert_eq!(cpu.f & flags::XY, 0x28);
    assert_eq!(cpu.step(&mut bus), 16); // match!
    assert_eq!(cpu.pc, 0x2812);
    assert_eq!(cpu.wz, 0x2812);
    assert!(cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::PV)); // BC=3 != 0

    // 4. INIR & OTIR port addressing (INI uses old B, OUTI uses decremented B) and repeating flags
    bus.io_writes.clear();
    bus.push_io_read(0x02F0, 0x90); // B=2 before dec! k = $90 + $F1 = $181 > 255 -> C=1, N=1
    bus.push_io_read(0x01F0, 0x05); // B=1 before dec -> final step B=0
    bus.load(0x2820, &[0xED, 0xB2]); // INIR
    cpu.pc = 0x2820;
    cpu.set_bc(0x02F0);
    cpu.set_hl(0x3300);
    assert_eq!(cpu.step(&mut bus), 21); // repeating (B becomes 1)
    assert_eq!(bus.ram[0x3300], 0x90);
    assert_eq!(cpu.b, 1);
    assert_eq!(cpu.wz, 0x2821);
    assert!(cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::N));
    assert!(!cpu.get_flag(flags::H)); // B=1 -> (1 & 0x0F) != 0
    assert_eq!(cpu.f & flags::XY, 0x28);
    assert_eq!(cpu.step(&mut bus), 16); // final (B becomes 0)
    assert_eq!(bus.ram[0x3301], 0x05);
    assert_eq!(cpu.b, 0);
    assert!(cpu.get_flag(flags::Z));
    assert_eq!(cpu.wz, 0x01F1); // old_bc ($01F0) + 1

    bus.load(0x3400, &[0xAA]);
    bus.load(0x2830, &[0xED, 0xA3]); // OUTI
    cpu.pc = 0x2830;
    cpu.set_bc(0x0580);
    cpu.set_hl(0x3400);
    assert_eq!(cpu.step(&mut bus), 16);
    // OUTI decrements B FIRST, so port is $0480, WZ = $0481!
    assert_eq!(bus.io_writes[0], (0x0480, 0xAA));
    assert_eq!(cpu.wz, 0x0481);
    assert_eq!(cpu.b, 4);
    assert!(cpu.get_flag(flags::N));
}

#[test]
fn interrupts_ei_delay_halt_r_register_and_msx_wait_states() {
    let mut bus = TestBus::new();
    bus.load(
        0x0900,
        &[
            0x31, 0x00, 0xF0, // LD SP, $F000
            0xED, 0x56, // IM 1
            0xFB, // EI
            0x00, // NOP (must run before INT!)
            0x76, // HALT
            0x3E, 0x99, // LD A, $99 (after wake-up)
        ],
    );
    // IM 1 ISR at $0038: EI; RETI
    bus.load(vectors::IM1, &[0xFB, 0xED, 0x4D]);
    // NMI ISR at $0066: ED 57 (LD A, I); RETN
    bus.load(vectors::NMI, &[0xED, 0x57, 0xED, 0x45]);

    let mut cpu = CpuZ80::new();
    cpu.pc = 0x0900;
    cpu.i = 0x42;

    cpu.step(&mut bus); // LD SP
    assert_eq!(cpu.step(&mut bus), 8); // IM 1
    assert_eq!(cpu.im, InterruptMode::Mode1);

    // Assert INT before EI -> EI delays INT by 1 instruction
    cpu.set_int_line(true);
    assert_eq!(cpu.step(&mut bus), 4); // EI
    assert!(cpu.iff1 && cpu.iff2 && cpu.ei_delay);
    assert_eq!(cpu.step(&mut bus), 4); // NOP executes before INT!
    assert_eq!(cpu.pc, 0x0907);

    // Now IM 1 INT fires (13T)
    assert_eq!(cpu.step(&mut bus), 13);
    assert_eq!(cpu.pc, vectors::IM1);
    assert_eq!(cpu.wz, vectors::IM1);
    assert!(!cpu.iff1 && !cpu.iff2);

    // Clear INT, execute EI; RETI back to HALT at $0907
    cpu.set_int_line(false);
    cpu.step(&mut bus); // EI
    assert_eq!(cpu.step(&mut bus), 14); // RETI
    assert_eq!(cpu.pc, 0x0907);

    // Execute HALT: PC advances to $0908, halted = true
    assert_eq!(cpu.step(&mut bus), 4);
    assert!(cpu.is_halted());
    assert_eq!(cpu.pc, 0x0908);

    // Halted cycles execute 4T NOPs incrementing R while keeping PC at $0908
    cpu.r = 0xFE; // bit 7 = 1, low 7 bits = $7E
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.r, 0xFF);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.r, 0x80); // 7-bit wrap preserves bit 7!
    assert_eq!(cpu.pc, 0x0908);

    // Edge-triggered NMI wakes HALT (11T), pushes $0908, clears IFF1, preserves IFF2=true!
    cpu.set_nmi_line(true);
    assert_eq!(cpu.step(&mut bus), 11);
    assert!(!cpu.is_halted());
    assert_eq!(cpu.pc, vectors::NMI);
    assert!(!cpu.iff1);
    assert!(cpu.iff2);

    // LD A, I inside NMI ISR sees P/V = IFF2 (true)!
    assert_eq!(cpu.step(&mut bus), 9);
    assert_eq!(cpu.a, 0x42);
    assert!(cpu.get_flag(flags::PV));
    assert!(cpu.p_flag);

    // RETN restores IFF1 = IFF2 (true) and returns to $0908!
    assert_eq!(cpu.step(&mut bus), 14);
    assert!(cpu.iff1);
    assert_eq!(cpu.pc, 0x0908);
    assert_eq!(cpu.step(&mut bus), 7); // LD A, $99
    assert_eq!(cpu.a, 0x99);

    // IM 2 vectored interrupt test
    cpu.i = 0x80;
    cpu.im = InterruptMode::Mode2;
    bus.ram[0x80FE] = 0x00;
    bus.ram[0x80FF] = 0x45;
    bus.irq_data.push_back(0xFE);
    cpu.set_int_line(true);
    assert_eq!(cpu.step(&mut bus), 19);
    assert_eq!(cpu.pc, 0x4500);
    assert_eq!(cpu.wz, 0x4500);

    // IM 0 RST $38 (default 0xFF bus byte -> 13T) and CALL nn (19T)
    cpu.im = InterruptMode::Mode0;
    cpu.iff1 = true;
    bus.default_irq_data = 0xFF;
    assert_eq!(cpu.step(&mut bus), 13);
    assert_eq!(cpu.pc, 0x0038);

    cpu.iff1 = true;
    bus.irq_data.extend([0xCD, 0x34, 0x12]);
    assert_eq!(cpu.step(&mut bus), 19);
    assert_eq!(cpu.pc, 0x1234);

    // MSX +1 M1 wait state test
    cpu.set_int_line(false);
    bus.m1_wait = 1;
    bus.load(0x0A00, &[0x00, 0xCB, 0x00, 0x3E, 0x42]);
    cpu.pc = 0x0A00;
    assert_eq!(cpu.step(&mut bus), 5); // NOP: 4 + 1 M1 wait
    assert_eq!(cpu.step(&mut bus), 10); // RLC B: (4+1) + (4+1) = 10
    assert_eq!(cpu.step(&mut bus), 8); // LD A, $42: (4+1) + 3 = 8
}

#[test]
fn disassembler_all_opcode_spaces_and_savestate_roundtrip() {
    let mut bus = TestBus::new();
    bus.load(
        0x1000,
        &[
            0x00, // NOP
            0x3E, 0x42, // LD A, $42
            0x20, 0xFC, // JR NZ, $1001
            0xCB, 0x30, // *SLL B
            0xED, 0xB0, // LDIR
            0xED, 0x70, // *IN (C)
            0xED, 0x4B, 0x34, 0x12, // LD BC, ($1234)
            0xDD, 0x26, 0xAA, // *LD IXH, $AA
            0xDD, 0x66, 0xFE, // LD H, (IX-$02)
            0xDD, 0xCB, 0x05, 0x00, // *RLC (IX+$05), B
            0xFD, 0xCB, 0xFF, 0x46, // BIT 0, (IY-$01)
            0xDD, 0xFD, 0x21, 0x78, 0x56, // *PREFIX $DD then LD IY, $5678
        ],
    );

    let expected = [
        (0x1000, 1, OpcodeSpace::Main, true, "NOP"),
        (0x1001, 2, OpcodeSpace::Main, true, "LD A, $42"),
        (0x1003, 2, OpcodeSpace::Main, true, "JR NZ, $1001"),
        (0x1005, 2, OpcodeSpace::Cb, false, "*SLL B"),
        (0x1007, 2, OpcodeSpace::Ed, true, "LDIR"),
        (0x1009, 2, OpcodeSpace::Ed, false, "*IN (C)"),
        (0x100B, 4, OpcodeSpace::Ed, true, "LD BC, ($1234)"),
        (0x100F, 3, OpcodeSpace::Dd, false, "*LD IXH, $AA"),
        (0x1012, 3, OpcodeSpace::Dd, true, "LD H, (IX-$02)"),
        (0x1015, 4, OpcodeSpace::DdCb, false, "*RLC (IX+$05), B"),
        (0x1019, 4, OpcodeSpace::FdCb, true, "BIT 0, (IY-$01)"),
        (
            0x101D,
            1,
            OpcodeSpace::RedundantPrefix,
            false,
            "*PREFIX $DD",
        ),
        (0x101E, 4, OpcodeSpace::Fd, true, "LD IY, $5678"),
    ];

    for (addr, len, space, official, text) in expected {
        let d = disassemble_at(&bus, addr);
        assert_eq!(d.len, len, "len mismatch at {addr:#06X}");
        assert_eq!(d.space, space, "space mismatch at {addr:#06X}");
        assert_eq!(d.official, official, "official mismatch at {addr:#06X}");
        assert_eq!(d.format_text(), text, "text mismatch at {addr:#06X}");
    }

    // Deterministic binary SaveState round-trip
    let mut cpu = CpuZ80::new();
    cpu.a = 0x12;
    cpu.f = 0xA5;
    cpu.set_bc(0x3456);
    cpu.set_de(0x789A);
    cpu.set_hl(0xBCDE);
    cpu.af_ = 0x1122;
    cpu.bc_ = 0x3344;
    cpu.de_ = 0x5566;
    cpu.hl_ = 0x7788;
    cpu.ix = 0x99AA;
    cpu.iy = 0xBBCC;
    cpu.sp = 0xDDEE;
    cpu.pc = 0x1234;
    cpu.i = 0x40;
    cpu.r = 0x8F;
    cpu.wz = 0xCAFE;
    cpu.q = 0xA5;
    cpu.q_modified = true;
    cpu.p_flag = true;
    cpu.iff1 = true;
    cpu.iff2 = false;
    cpu.im = InterruptMode::Mode2;
    cpu.halted = true;
    cpu.ei_delay = true;
    cpu.set_nmi_line(true);
    cpu.set_int_line(true);
    cpu.cycles = 0x0102_0304_0506_0708;

    let snap = cpu.to_bytes();
    let restored = CpuZ80::from_bytes(&snap);
    assert_eq!(cpu, restored);
    assert_eq!(snap, restored.to_bytes());
}

// ============================================================================
// SingleStepTests/z80 JSON Vector Harness (zero external dev-dependencies)
// ============================================================================

#[derive(Debug)]
enum JsonVal {
    Num(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
    Bool,
    Null,
}

impl JsonVal {
    fn as_obj(&self) -> &[(String, JsonVal)] {
        match self {
            JsonVal::Obj(v) => v,
            _ => panic!("expected JSON object"),
        }
    }
    fn as_arr(&self) -> &[JsonVal] {
        match self {
            JsonVal::Arr(v) => v,
            _ => panic!("expected JSON array"),
        }
    }
    fn as_u16(&self) -> u16 {
        match self {
            JsonVal::Num(n) => *n as u16,
            _ => panic!("expected JSON number"),
        }
    }
    fn as_u8(&self) -> u8 {
        self.as_u16() as u8
    }
    fn as_str(&self) -> &str {
        match self {
            JsonVal::Str(s) => s,
            _ => panic!("expected JSON string"),
        }
    }
    fn opt_field(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj().iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn field(&self, key: &str) -> &JsonVal {
        self.opt_field(key)
            .unwrap_or_else(|| panic!("missing JSON field {key}"))
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_val(&mut self) -> JsonVal {
        self.skip_ws();
        match self.bytes[self.pos] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => JsonVal::Str(self.parse_str()),
            b't' => {
                self.pos += 4;
                JsonVal::Bool
            }
            b'f' => {
                self.pos += 5;
                JsonVal::Bool
            }
            b'n' => {
                self.pos += 4;
                JsonVal::Null
            }
            _ => JsonVal::Num(self.parse_num()),
        }
    }

    fn parse_str(&mut self) -> String {
        assert_eq!(self.bytes[self.pos], b'"');
        self.pos += 1;
        let mut s = String::new();
        while self.bytes[self.pos] != b'"' {
            if self.bytes[self.pos] == b'\\' {
                self.pos += 1;
            }
            s.push(self.bytes[self.pos] as char);
            self.pos += 1;
        }
        self.pos += 1;
        s
    }

    fn parse_num(&mut self) -> i64 {
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .unwrap()
            .parse()
            .unwrap()
    }

    fn parse_arr(&mut self) -> JsonVal {
        self.pos += 1;
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.bytes[self.pos] == b']' {
                self.pos += 1;
                return JsonVal::Arr(out);
            }
            out.push(self.parse_val());
            self.skip_ws();
            if self.bytes[self.pos] == b',' {
                self.pos += 1;
            }
        }
    }

    fn parse_obj(&mut self) -> JsonVal {
        self.pos += 1;
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.bytes[self.pos] == b'}' {
                self.pos += 1;
                return JsonVal::Obj(out);
            }
            let k = self.parse_str();
            self.skip_ws();
            assert_eq!(self.bytes[self.pos], b':');
            self.pos += 1;
            let v = self.parse_val();
            out.push((k, v));
            self.skip_ws();
            if self.bytes[self.pos] == b',' {
                self.pos += 1;
            }
        }
    }
}

fn find_single_step_z80_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("WASMULATOR_Z80_TESTS_DIR") {
        let p = PathBuf::from(custom);
        if p.is_dir() {
            return Some(p);
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        "../../../local/test-suites/single-step-z80/v1",
        "../../../local/test-suites/z80/v1",
    ];
    for rel in candidates {
        let p = manifest_dir.join(rel);
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

fn run_single_step_z80_json(json_text: &str, max_cases: usize) -> usize {
    let root = JsonParser::new(json_text).parse_val();
    let cases = root.as_arr();

    // Detect whether the vector set encodes `q` as a boolean (0/1) or full F byte (0..=255).
    let q_is_byte = cases.iter().take(max_cases).any(|c| {
        let iq = c.field("initial").field("q").as_u8();
        let fq = c.field("final").field("q").as_u8();
        iq > 1 || fq > 1
    });

    let mut bus = TestBus::new();
    let mut ran = 0usize;

    for case in cases.iter().take(max_cases) {
        let name = case.field("name").as_str();
        let init = case.field("initial");
        let fin = case.field("final");
        let expected_cycles = case.field("cycles").as_arr();

        let mut cpu = CpuZ80::new();
        cpu.pc = init.field("pc").as_u16();
        cpu.sp = init.field("sp").as_u16();
        cpu.a = init.field("a").as_u8();
        cpu.f = init.field("f").as_u8();
        cpu.b = init.field("b").as_u8();
        cpu.c = init.field("c").as_u8();
        cpu.d = init.field("d").as_u8();
        cpu.e = init.field("e").as_u8();
        cpu.h = init.field("h").as_u8();
        cpu.l = init.field("l").as_u8();
        cpu.i = init.field("i").as_u8();
        cpu.r = init.field("r").as_u8();
        cpu.wz = init.field("wz").as_u16();
        cpu.ix = init.field("ix").as_u16();
        cpu.iy = init.field("iy").as_u16();
        cpu.af_ = init.field("af_").as_u16();
        cpu.bc_ = init.field("bc_").as_u16();
        cpu.de_ = init.field("de_").as_u16();
        cpu.hl_ = init.field("hl_").as_u16();
        cpu.im = InterruptMode::from_u8(init.field("im").as_u8());
        cpu.iff1 = init.field("iff1").as_u8() != 0;
        cpu.iff2 = init.field("iff2").as_u8() != 0;
        cpu.ei_delay = init.field("ei").as_u8() != 0;
        cpu.p_flag = init.field("p").as_u8() != 0;
        let init_q = init.field("q").as_u8();
        cpu.q = if q_is_byte {
            init_q
        } else if init_q != 0 {
            cpu.f
        } else {
            0
        };
        cpu.q_modified = init_q != 0;

        for entry in init.field("ram").as_arr() {
            let pair = entry.as_arr();
            bus.ram[pair[0].as_u16() as usize] = pair[1].as_u8();
        }
        bus.io_reads.clear();
        bus.io_writes.clear();
        let mut expected_io_writes = Vec::new();
        if let Some(ports) = case.opt_field("ports") {
            for p in ports.as_arr() {
                let triple = p.as_arr();
                let port = triple[0].as_u16();
                let val = triple[1].as_u8();
                let kind = triple[2].as_str();
                if kind == "r" {
                    bus.push_io_read(port, val);
                } else {
                    expected_io_writes.push((port, val));
                }
            }
        }

        let cyc = cpu.step(&mut bus);

        assert_eq!(
            usize::from(cyc),
            expected_cycles.len(),
            "T-state count mismatch on {name}"
        );
        assert_eq!(cpu.pc, fin.field("pc").as_u16(), "PC mismatch on {name}");
        assert_eq!(cpu.sp, fin.field("sp").as_u16(), "SP mismatch on {name}");
        assert_eq!(cpu.a, fin.field("a").as_u8(), "A mismatch on {name}");
        assert_eq!(
            cpu.f,
            fin.field("f").as_u8(),
            "F mismatch on {name}: actual={:#04X} expected={:#04X}",
            cpu.f,
            fin.field("f").as_u8()
        );
        assert_eq!(cpu.b, fin.field("b").as_u8(), "B mismatch on {name}");
        assert_eq!(cpu.c, fin.field("c").as_u8(), "C mismatch on {name}");
        assert_eq!(cpu.d, fin.field("d").as_u8(), "D mismatch on {name}");
        assert_eq!(cpu.e, fin.field("e").as_u8(), "E mismatch on {name}");
        assert_eq!(cpu.h, fin.field("h").as_u8(), "H mismatch on {name}");
        assert_eq!(cpu.l, fin.field("l").as_u8(), "L mismatch on {name}");
        assert_eq!(cpu.i, fin.field("i").as_u8(), "I mismatch on {name}");
        assert_eq!(cpu.r, fin.field("r").as_u8(), "R mismatch on {name}");
        assert_eq!(cpu.wz, fin.field("wz").as_u16(), "WZ mismatch on {name}");
        assert_eq!(cpu.ix, fin.field("ix").as_u16(), "IX mismatch on {name}");
        assert_eq!(cpu.iy, fin.field("iy").as_u16(), "IY mismatch on {name}");
        assert_eq!(cpu.af_, fin.field("af_").as_u16(), "AF' mismatch on {name}");
        assert_eq!(cpu.bc_, fin.field("bc_").as_u16(), "BC' mismatch on {name}");
        assert_eq!(cpu.de_, fin.field("de_").as_u16(), "DE' mismatch on {name}");
        assert_eq!(cpu.hl_, fin.field("hl_").as_u16(), "HL' mismatch on {name}");
        assert_eq!(
            cpu.im.as_u8(),
            fin.field("im").as_u8(),
            "IM mismatch on {name}"
        );
        assert_eq!(
            u8::from(cpu.iff1),
            fin.field("iff1").as_u8(),
            "IFF1 mismatch on {name}"
        );
        assert_eq!(
            u8::from(cpu.iff2),
            fin.field("iff2").as_u8(),
            "IFF2 mismatch on {name}"
        );
        assert_eq!(
            u8::from(cpu.ei_delay),
            fin.field("ei").as_u8(),
            "EI mismatch on {name}"
        );
        assert_eq!(
            u8::from(cpu.p_flag),
            fin.field("p").as_u8(),
            "P mismatch on {name}"
        );
        let expected_q = fin.field("q").as_u8();
        let actual_q = if q_is_byte {
            cpu.q
        } else {
            u8::from(cpu.q_modified)
        };
        assert_eq!(actual_q, expected_q, "Q mismatch on {name}");
        assert_eq!(
            bus.io_writes, expected_io_writes,
            "I/O write mismatch on {name}"
        );

        for entry in fin.field("ram").as_arr() {
            let pair = entry.as_arr();
            let addr = pair[0].as_u16();
            let val = pair[1].as_u8();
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
fn single_step_z80_json_parser_self_test() {
    // Embedded clean-room synthetic vectors matching SingleStepTests/z80 JSON schema:
    // 1) IN A, ($F9) (0xDB, 11 T-states, 16-bit port = (A<<8)|$F9, WZ = port + 1)
    // 2) SCF (0x37, 4 T-states, Q=0 -> preserves F's XY bits ORed with A)
    let sample_json = r#"[
      {
        "name": "db f9 synthetic",
        "initial": {
          "pc": 4096, "sp": 61440, "a": 227, "b": 1, "c": 2, "d": 3, "e": 4, "f": 140,
          "h": 5, "l": 6, "i": 62, "r": 0, "ei": 0, "wz": 0, "ix": 100, "iy": 200,
          "af_": 10, "bc_": 20, "de_": 30, "hl_": 40, "im": 0, "p": 1, "q": 0,
          "iff1": 0, "iff2": 1, "ram": [[4096, 219], [4097, 249]]
        },
        "final": {
          "pc": 4098, "sp": 61440, "a": 155, "b": 1, "c": 2, "d": 3, "e": 4, "f": 140,
          "h": 5, "l": 6, "i": 62, "r": 1, "ei": 0, "wz": 58362, "ix": 100, "iy": 200,
          "af_": 10, "bc_": 20, "de_": 30, "hl_": 40, "im": 0, "p": 0, "q": 0,
          "iff1": 0, "iff2": 1, "ram": [[4096, 219], [4097, 249]]
        },
        "cycles": [
          [4096, null, "----"], [4096, null, "r-m-"], [15872, 219, "----"], [15872, null, "----"],
          [4097, null, "----"], [4097, null, "r-m-"], [4097, 249, "----"],
          [58361, null, "----"], [58361, null, "----"], [58361, null, "r--i"], [58361, 155, "----"]
        ],
        "ports": [[58361, 155, "r"]]
      },
      {
        "name": "37 scf synthetic",
        "initial": {
          "pc": 8192, "sp": 61440, "a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "f": 40,
          "h": 0, "l": 0, "i": 0, "r": 127, "ei": 0, "wz": 123, "ix": 0, "iy": 0,
          "af_": 0, "bc_": 0, "de_": 0, "hl_": 0, "im": 1, "p": 0, "q": 0,
          "iff1": 1, "iff2": 1, "ram": [[8192, 55]]
        },
        "final": {
          "pc": 8193, "sp": 61440, "a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "f": 41,
          "h": 0, "l": 0, "i": 0, "r": 0, "ei": 0, "wz": 123, "ix": 0, "iy": 0,
          "af_": 0, "bc_": 0, "de_": 0, "hl_": 0, "im": 1, "p": 0, "q": 1,
          "iff1": 1, "iff2": 1, "ram": [[8192, 55]]
        },
        "cycles": [
          [8192, null, "----"], [8192, null, "r-m-"], [127, 55, "----"], [127, null, "----"]
        ]
      }
    ]"#;
    let count = run_single_step_z80_json(sample_json, 100);
    assert_eq!(count, 2);
}

#[test]
fn single_step_tests_z80_if_present() {
    let Some(dir) = find_single_step_z80_dir() else {
        // Optional external vectors under git-ignored `local/test-suites/` not yet fetched.
        return;
    };

    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read SingleStepTests/z80 directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    entries.sort();

    let file_count = entries.len();
    let mut total_cases = 0usize;
    for path in entries {
        let text = std::fs::read_to_string(&path).expect("read SingleStepTests/z80 JSON file");
        total_cases += run_single_step_z80_json(&text, usize::MAX);
    }
    println!("SingleStepTests/z80: passed {total_cases} vectors across {file_count} files");
    assert!(
        total_cases > 0,
        "SingleStepTests/z80 directory contained no JSON files"
    );
}

// ============================================================================
// Minimal CP/M BDOS Runner (ZEXDOC/ZEXALL) & ZX Spectrum .tap Runner (z80test)
// ============================================================================

/// Execute a CP/M `.com` binary loaded at `0x0100`, trapping BDOS calls at `0x0005`
/// (`C=2` print char in `E`, `C=9` print `$`-terminated string at `DE`) until warm boot `0x0000`.
fn run_cpm_com(binary: &[u8], max_steps: u64) -> String {
    let mut bus = TestBus::new();
    bus.load(0x0100, binary);
    bus.ram[0x0000] = 0x76; // HALT (warm boot exit)
    bus.ram[0x0005] = 0xC9; // RET (BDOS trap)
                            // Push return address 0x0000 onto stack at 0xFFFE
    bus.ram[0xFFFE] = 0x00;
    bus.ram[0xFFFF] = 0x00;

    let mut cpu = CpuZ80::new();
    cpu.pc = 0x0100;
    cpu.sp = 0xFFFE;

    let mut output = String::new();
    for _ in 0..max_steps {
        if cpu.pc == 0x0000 || cpu.is_halted() {
            break;
        }
        if cpu.pc == 0x0005 {
            match cpu.c {
                2 => output.push(cpu.e as char),
                9 => {
                    let mut ptr = cpu.de();
                    for _ in 0..4096 {
                        let ch = bus.ram[ptr as usize];
                        if ch == b'$' {
                            break;
                        }
                        output.push(ch as char);
                        ptr = ptr.wrapping_add(1);
                    }
                }
                _ => {}
            }
        }
        cpu.step(&mut bus);
    }
    output
}

/// Extract the first CODE block `(load_addr, payload)` from a ZX Spectrum `.tap` image.
fn parse_zx_tap_code_block(tap: &[u8]) -> Option<(u16, Vec<u8>)> {
    let mut pos = 0usize;
    let mut pending_code_addr: Option<u16> = None;

    while pos + 2 <= tap.len() {
        let len = usize::from(u16::from_le_bytes([tap[pos], tap[pos + 1]]));
        pos += 2;
        if len < 2 || pos + len > tap.len() {
            break;
        }
        let block = &tap[pos..pos + len];
        pos += len;

        let flag = block[0];
        if flag == 0x00 && len >= 19 {
            let block_type = block[1];
            if block_type == 3 {
                let load_addr = u16::from_le_bytes([block[14], block[15]]);
                pending_code_addr = Some(load_addr);
            } else {
                pending_code_addr = None;
            }
        } else if flag == 0xFF {
            if let Some(addr) = pending_code_addr.take() {
                return Some((addr, block[1..len - 1].to_vec()));
            }
        }
    }
    None
}

/// Dedicated Z80 bus for ZX Spectrum 48K Issue 3 `.tap` test harnesses (e.g. `raxoft/z80test`).
struct ZxTapBus {
    ram: [u8; 65536],
}

impl ZxTapBus {
    fn new() -> Self {
        Self { ram: [0u8; 65536] }
    }

    fn load(&mut self, addr: u16, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.ram[addr.wrapping_add(i as u16) as usize] = b;
        }
    }
}

impl BusZ80 for ZxTapBus {
    fn read_mem(&mut self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    fn write_mem(&mut self, addr: u16, val: u8) {
        self.ram[addr as usize] = val;
    }

    fn peek_mem(&self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    fn read_io(&mut self, port: u16) -> u8 {
        // ZX Spectrum 48K Issue 3 ULA: even ports ($FE) return 0xBF
        // (unused bits 7,5 = 1, floating EAR bit 6 = 0, unpressed keyboard bits 4..0 = 1).
        if (port & 1) == 0 {
            0xBF
        } else {
            0xFF
        }
    }

    fn write_io(&mut self, _port: u16, _val: u8) {}
}

/// Execute a ZX Spectrum `.tap` CODE binary (such as Patrik Rak's `raxoft/z80test`),
/// trapping `RST $10` (`0x0010`) for character output and `CHAN-OPEN` (`0x1601`) as a no-op.
fn run_zx_tap(tap: &[u8], max_steps: u64) -> String {
    let (load_addr, payload) =
        parse_zx_tap_code_block(tap).expect("TAP image must contain a CODE block");

    let mut bus = ZxTapBus::new();
    bus.load(load_addr, &payload);
    bus.ram[0x0000] = 0x76; // HALT exit
    bus.ram[0x0010] = 0xC9; // RST 10h -> RET (print char in A)
    bus.ram[0x0038] = 0xC9; // IM1 stub
    bus.ram[0x1601] = 0xC9; // CHAN-OPEN -> RET
    bus.ram[0x7FFE] = 0x00;
    bus.ram[0x7FFF] = 0x00;

    let mut cpu = CpuZ80::new();
    cpu.pc = load_addr;
    cpu.sp = 0x7FFE;

    let mut output = String::new();
    let mut skip_ctrl_bytes = 0u8;
    for _ in 0..max_steps {
        if cpu.pc == 0x0000 || cpu.is_halted() {
            break;
        }
        if cpu.pc == 0x0010 {
            let ch = cpu.a;
            if skip_ctrl_bytes > 0 {
                skip_ctrl_bytes -= 1;
            } else {
                match ch {
                    0x0D => output.push('\n'),
                    0x16 | 0x17 => skip_ctrl_bytes = 2, // AT / TAB (2 arg bytes)
                    0x10..=0x15 => skip_ctrl_bytes = 1, // INK/PAPER/FLASH/BRIGHT/INVERSE/OVER
                    0x20..=0x7E => output.push(ch as char),
                    _ => {}
                }
            }
        }
        cpu.step(&mut bus);
    }
    output
}

#[test]
fn cpm_bdos_and_zx_tap_runner_self_tests() {
    // 1. Clean-room synthetic CP/M .com binary at $0100:
    //    LD DE, $0110; LD C, 9; CALL $0005; LD E, '!'; LD C, 2; CALL $0005; RET
    //    DB "OK$"
    let cpm_prog = [
        0x11, 0x10, 0x01, // LD DE, $0110
        0x0E, 0x09, // LD C, 9
        0xCD, 0x05, 0x00, // CALL $0005
        0x1E, b'!', // LD E, '!'
        0x0E, 0x02, // LD C, 2
        0xCD, 0x05, 0x00, // CALL $0005
        0xC9, // RET -> pops $0000
        b'O', b'K', b'$',
    ];
    let cpm_out = run_cpm_com(&cpm_prog, 1000);
    assert_eq!(cpm_out, "OK!");

    // 2. Clean-room synthetic ZX Spectrum .tap binary loading at $8000:
    //    Verify Issue 3 ULA even port ($FE) reads 0xBF and odd port ($FF) reads 0xFF, then print "OK".
    //    IN A, ($FE); CP $BF; JR NZ, fail; IN A, ($FF); CP $FF; JR NZ, fail;
    //    LD A, 'O'; RST $10; LD A, 'K'; RST $10; RET; fail: LD A, '!'; RST $10; RET
    let code = [
        0xDB, 0xFE, // 0..2:   IN A, ($FE)
        0xFE, 0xBF, // 2..4:   CP $BF
        0x20, 0x0D, // 4..6:   JR NZ, fail (+13 -> offset 19)
        0xDB, 0xFF, // 6..8:   IN A, ($FF)
        0xFE, 0xFF, // 8..10:  CP $FF
        0x20, 0x07, // 10..12: JR NZ, fail (+7 -> offset 19)
        0x3E, b'O', // 12..14: LD A, 'O'
        0xD7, // 14..15: RST $10
        0x3E, b'K', // 15..17: LD A, 'K'
        0xD7, // 17..18: RST $10
        0xC9, // 18..19: RET
        0x3E, b'!', // 19..21: fail: LD A, '!'
        0xD7, // 21..22: RST $10
        0xC9, // 22..23: RET
    ];
    let mut header = vec![0x00u8, 0x03];
    header.extend_from_slice(b"TEST      ");
    header.extend_from_slice(&(code.len() as u16).to_le_bytes());
    header.extend_from_slice(&0x8000u16.to_le_bytes());
    header.extend_from_slice(&0x8000u16.to_le_bytes());
    let hdr_chk = header.iter().fold(0u8, |acc, &b| acc ^ b);
    header.push(hdr_chk);

    let mut data = vec![0xFFu8];
    data.extend_from_slice(&code);
    let data_chk = data.iter().fold(0u8, |acc, &b| acc ^ b);
    data.push(data_chk);

    let mut tap = Vec::new();
    tap.extend_from_slice(&(header.len() as u16).to_le_bytes());
    tap.extend_from_slice(&header);
    tap.extend_from_slice(&(data.len() as u16).to_le_bytes());
    tap.extend_from_slice(&data);

    let tap_out = run_zx_tap(&tap, 1000);
    assert_eq!(tap_out, "OK");
}

#[test]
fn exhaustive_bcd_daa_addition_and_subtraction() {
    let mut bus = TestBus::new();
    // Program A: ADC A, B; DAA
    bus.load(0x0000, &[0x88, 0x27]);
    // Program B: SBC A, B; DAA
    bus.load(0x0010, &[0x98, 0x27]);

    let mut cpu = CpuZ80::new();
    let to_bcd = |v: u8| ((v / 10) << 4) | (v % 10);

    for a_dec in 0u8..100 {
        for b_dec in 0u8..100 {
            for carry_in in 0u8..=1 {
                // Addition: a_dec + b_dec + carry_in
                cpu.pc = 0x0000;
                cpu.a = to_bcd(a_dec);
                cpu.b = to_bcd(b_dec);
                cpu.f = carry_in;
                cpu.step(&mut bus);
                cpu.step(&mut bus);
                let expected_sum = u16::from(a_dec) + u16::from(b_dec) + u16::from(carry_in);
                assert_eq!(
                    cpu.a,
                    to_bcd((expected_sum % 100) as u8),
                    "BCD ADD mismatch: {a_dec} + {b_dec} + {carry_in}"
                );
                assert_eq!(
                    cpu.get_flag(flags::C),
                    expected_sum >= 100,
                    "BCD ADD carry mismatch: {a_dec} + {b_dec} + {carry_in}"
                );
                assert_eq!(cpu.get_flag(flags::Z), cpu.a == 0);
                assert!(!cpu.get_flag(flags::N));

                // Subtraction: a_dec - b_dec - carry_in
                cpu.pc = 0x0010;
                cpu.a = to_bcd(a_dec);
                cpu.b = to_bcd(b_dec);
                cpu.f = carry_in;
                cpu.step(&mut bus);
                cpu.step(&mut bus);
                let diff = i16::from(a_dec) - i16::from(b_dec) - i16::from(carry_in);
                let expected_bcd = to_bcd(diff.rem_euclid(100) as u8);
                assert_eq!(
                    cpu.a, expected_bcd,
                    "BCD SUB mismatch: {a_dec} - {b_dec} - {carry_in}"
                );
                assert_eq!(
                    cpu.get_flag(flags::C),
                    diff < 0,
                    "BCD SUB borrow mismatch: {a_dec} - {b_dec} - {carry_in}"
                );
                assert_eq!(cpu.get_flag(flags::Z), cpu.a == 0);
                assert!(cpu.get_flag(flags::N));
            }
        }
    }
}

#[test]
fn accumulator_rotates_and_all_cb_ddcb_fdcb_ed_cycle_counts() {
    let mut bus = TestBus::new();

    // 1. RLCA, RRCA, RLA, RRA preserve S/Z/PV, clear H/N, set XY from new A
    bus.load(0x0100, &[0x07, 0x0F, 0x17, 0x1F]);
    let mut cpu = CpuZ80::new();
    cpu.pc = 0x0100;
    cpu.a = 0xA9; // 1010_1001
    cpu.f = flags::S | flags::Z | flags::PV | flags::H | flags::N;

    assert_eq!(cpu.step(&mut bus), 4); // RLCA -> $53, C=1
    assert_eq!(cpu.a, 0x53);
    assert_eq!(
        cpu.f,
        flags::S | flags::Z | flags::PV | (0x53 & flags::XY) | flags::C
    );

    assert_eq!(cpu.step(&mut bus), 4); // RRCA -> $A9, C=1
    assert_eq!(cpu.a, 0xA9);
    assert!(cpu.get_flag(flags::C));

    cpu.set_flag(flags::C, false);
    assert_eq!(cpu.step(&mut bus), 4); // RLA -> $52, C=1
    assert_eq!(cpu.a, 0x52);
    assert!(cpu.get_flag(flags::C));

    assert_eq!(cpu.step(&mut bus), 4); // RRA -> $A9, C=0
    assert_eq!(cpu.a, 0xA9);
    assert!(!cpu.get_flag(flags::C));

    // 2. Verify exact T-state counts across all 256 CB, DDCB, and FDCB opcodes
    for op in 0u8..=255 {
        // CB
        bus.load(0x2000, &[0xCB, op]);
        cpu.pc = 0x2000;
        cpu.set_hl(0x4000);
        let expected_cb = if (op & 7) != 6 {
            8
        } else if (op >> 6) == 1 {
            12
        } else {
            15
        };
        assert_eq!(cpu.step(&mut bus), expected_cb, "CB {op:#04X} cycle count");

        // DDCB and FDCB
        for prefix in [0xDDu8, 0xFDu8] {
            bus.load(0x2010, &[prefix, 0xCB, 0x04, op]);
            cpu.pc = 0x2010;
            cpu.ix = 0x4100;
            cpu.iy = 0x4200;
            let expected_idx_cb = if (op >> 6) == 1 { 20 } else { 23 };
            assert_eq!(
                cpu.step(&mut bus),
                expected_idx_cb,
                "{prefix:#04X} CB {op:#04X} cycle count"
            );
        }
    }

    // 3. Verify all ED mirrors (RETN/RETI, IM 0/1/2, NEG, undocumented NOPs)
    for &op in &[0x46u8, 0x4E, 0x66, 0x6E] {
        bus.load(0x2100, &[0xED, op]);
        cpu.pc = 0x2100;
        cpu.im = InterruptMode::Mode2;
        assert_eq!(cpu.step(&mut bus), 8);
        assert_eq!(cpu.im, InterruptMode::Mode0);
    }
    for &op in &[0x56u8, 0x76] {
        bus.load(0x2100, &[0xED, op]);
        cpu.pc = 0x2100;
        assert_eq!(cpu.step(&mut bus), 8);
        assert_eq!(cpu.im, InterruptMode::Mode1);
    }
    for &op in &[0x5Eu8, 0x7E] {
        bus.load(0x2100, &[0xED, op]);
        cpu.pc = 0x2100;
        assert_eq!(cpu.step(&mut bus), 8);
        assert_eq!(cpu.im, InterruptMode::Mode2);
    }
    // RETI ($ED $4D) and all RETN mirrors copy IFF2 -> IFF1
    for &op in &[0x45u8, 0x4D, 0x55, 0x5D, 0x65, 0x6D, 0x75, 0x7D] {
        bus.load(0x2100, &[0xED, op]);
        bus.ram[0xF000] = 0x34;
        bus.ram[0xF001] = 0x12;
        cpu.pc = 0x2100;
        cpu.sp = 0xF000;
        cpu.iff1 = false;
        cpu.iff2 = true;
        assert_eq!(cpu.step(&mut bus), 14);
        assert_eq!(cpu.pc, 0x1234);
        assert!(cpu.iff1);
    }
    // Undocumented ED NOPs take 8 T-states and leave flags/Q cleared
    for &op in &[0x00u8, 0x3F, 0x77, 0x7F, 0x80, 0xA4, 0xFF] {
        bus.load(0x2100, &[0xED, op]);
        cpu.pc = 0x2100;
        let prev_f = 0x55;
        cpu.f = prev_f;
        assert_eq!(cpu.step(&mut bus), 8);
        assert_eq!(cpu.f, prev_f);
        assert_eq!(cpu.q, 0);
    }
}

#[test]
fn block_io_repeating_edge_cases_nmos_ld_a_i_quirk_and_disasm_sweep() {
    let mut bus = TestBus::new();

    // 1. Repeating INIR edge cases for Hoglet H and P/V formulas:
    //    Case A: carry=1, neg=1 (data=$80), new_b=$10 ((new_b & 0x0F)==0 -> H=1)
    bus.load(0x2800, &[0xED, 0xB2]); // INIR
    bus.push_io_read(0x11FF, 0x80); // old B=$11 -> new_b=$10, C=$FF -> c_adj=0 -> wait: k=$80+0=$80 (no carry)
    bus.push_io_read(0x11FE, 0x81); // old B=$11 -> new_b=$10, C=$FE -> c_adj=$FF -> k=$81+$FF=$180 > 255 (carry=1, neg=1!)
    bus.push_io_read(0x10FE, 0x7F); // old B=$10 -> new_b=$0F, C=$FE -> c_adj=$FF -> k=$7F+$FF=$17E > 255 (carry=1, neg=0, (new_b & 0x0F)==0x0F -> H=1!)

    let mut cpu = CpuZ80::new();
    // No-carry repeating step
    cpu.pc = 0x2800;
    cpu.set_bc(0x11FF);
    cpu.set_hl(0x5000);
    assert_eq!(cpu.step(&mut bus), 21);
    assert!(!cpu.get_flag(flags::C));
    assert!(!cpu.get_flag(flags::H));
    assert!(cpu.get_flag(flags::N));

    // Carry=1, neg=1, new_b=$10 -> H=1
    cpu.pc = 0x2800;
    cpu.set_bc(0x11FE);
    cpu.set_hl(0x5000);
    assert_eq!(cpu.step(&mut bus), 21);
    assert!(cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::N));
    assert!(cpu.get_flag(flags::H));
    assert_eq!(cpu.f & flags::XY, 0x28);

    // Carry=1, neg=0, new_b=$0F -> H=1
    cpu.pc = 0x2800;
    cpu.set_bc(0x10FE);
    cpu.set_hl(0x5000);
    assert_eq!(cpu.step(&mut bus), 21);
    assert!(cpu.get_flag(flags::C));
    assert!(!cpu.get_flag(flags::N));
    assert!(cpu.get_flag(flags::H));

    // 2. NMOS LD A, I / LD A, R interrupt acceptance P/V reset quirk + run_cycles
    bus.load(0x3000, &[0xED, 0x57, 0x00]); // LD A, I; NOP
    cpu.pc = 0x3000;
    cpu.sp = 0xF000;
    cpu.i = 0x55;
    cpu.im = InterruptMode::Mode1;
    cpu.iff1 = true;
    cpu.iff2 = true;
    cpu.set_int_line(false);
    assert_eq!(cpu.step(&mut bus), 9); // LD A, I sets P/V=1 and p_flag=true
    assert!(cpu.get_flag(flags::PV));
    assert!(cpu.p_flag);
    // Interrupt arrives right after LD A, I -> NMOS Z80 clears P/V
    cpu.set_int_line(true);
    assert_eq!(cpu.step(&mut bus), 13);
    assert!(!cpu.get_flag(flags::PV));
    assert!(!cpu.p_flag);

    // 3. run_cycles advances at least target_cycles
    cpu.set_int_line(false);
    bus.load(0x4000, &[0x00; 16]);
    cpu.pc = 0x4000;
    let ran = cpu.run_cycles(&mut bus, 15);
    assert_eq!(ran, 16); // 4 NOPs * 4T

    // 4. Disassembler sweep across all 256 main/CB/ED/DD/FD/DDCB/FDCB opcodes (1,792 total)
    for op in 0u8..=255 {
        bus.load(0x6000, &[op, 0x12, 0x34, 0x56]);
        let d_main = disassemble_at(&bus, 0x6000);
        assert!((1..=4).contains(&d_main.len));
        assert!(!d_main.format_text().is_empty());

        bus.load(0x6010, &[0xCB, op]);
        let d_cb = disassemble_at(&bus, 0x6010);
        assert_eq!(d_cb.len, 2);
        assert!(!d_cb.format_text().is_empty());

        bus.load(0x6020, &[0xED, op, 0x34, 0x12]);
        let d_ed = disassemble_at(&bus, 0x6020);
        assert!(d_ed.len == 2 || d_ed.len == 4);
        assert!(!d_ed.format_text().is_empty());

        for prefix in [0xDDu8, 0xFDu8] {
            bus.load(0x6030, &[prefix, op, 0xFE, 0x42]);
            let d_idx = disassemble_at(&bus, 0x6030);
            assert!((1..=4).contains(&d_idx.len));
            assert!(!d_idx.format_text().is_empty());

            bus.load(0x6040, &[prefix, 0xCB, 0xFE, op]);
            let d_idxcb = disassemble_at(&bus, 0x6040);
            assert_eq!(d_idxcb.len, 4);
            assert!(!d_idxcb.format_text().is_empty());
        }
    }
}

#[test]
fn zexdoc_zexall_if_present() {
    let Ok(dir_str) = std::env::var("WASMULATOR_ZEX_DIR") else {
        // Opt-in local runner only (ZEXDOC/ZEXALL are GPL-2.0 and never pinned in repo).
        return;
    };
    let dir = PathBuf::from(dir_str);
    if !dir.is_dir() {
        return;
    }

    let mut ran_any = false;
    for filename in ["zexdoc.com", "zexall.com"] {
        let path = dir.join(filename);
        if !path.is_file() {
            continue;
        }
        let bin = std::fs::read(&path).expect("read ZEX .com binary");
        let out = run_cpm_com(&bin, 5_000_000_000);
        assert!(
            !out.contains("ERROR"),
            "{filename} reported failures:\n{out}"
        );
        assert!(
            out.contains("Tests complete"),
            "{filename} did not reach completion:\n{out}"
        );
        ran_any = true;
    }
    assert!(
        ran_any,
        "WASMULATOR_ZEX_DIR did not contain zexdoc.com or zexall.com"
    );
}

#[test]
fn z80test_suite_if_present() {
    let dir = std::env::var("WASMULATOR_Z80TEST_DIR")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .or_else(|| {
            let p =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local/test-suites/z80test");
            p.is_dir().then_some(p)
        });
    let Some(dir) = dir else {
        // Optional open MIT raxoft/z80test suite not yet fetched.
        return;
    };

    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read z80test directory")
        .map(|entry| entry.expect("dir entry").path())
        .collect();
    paths.sort();

    let mut ran_any = false;
    for path in paths {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase);
        let out = match ext.as_deref() {
            Some("tap") => {
                let bin = std::fs::read(&path).expect("read z80test .tap");
                run_zx_tap(&bin, 5_000_000_000)
            }
            Some("com") => {
                let bin = std::fs::read(&path).expect("read z80test .com");
                run_cpm_com(&bin, 5_000_000_000)
            }
            _ => continue,
        };
        println!("=== {} ===\n{out}", path.display());
        assert!(
            !out.contains("ERROR") && !out.contains("FAIL"),
            "{} reported failures:\n{out}",
            path.display()
        );
        assert!(
            out.contains("all tests passed"),
            "{} did not reach completion:\n{out}",
            path.display()
        );
        ran_any = true;
    }
    assert!(ran_any, "z80test directory contained no .tap or .com files");
}
