// SPDX-License-Identifier: MIT
//! Comprehensive unit & architectural test suite for `wasmulator-cpu-m68k`.
//!
//! Covers all Motorola 68000 instruction groups, addressing modes, `MOVEM` pre-dec/post-inc
//! self-reference edge cases, `ABCD`/`SBCD`/`NBCD` exact undocumented flags, `MULU`/`MULS`
//! cycle counts, `DIVU`/`DIVS` overflow/zero-divide/flags/cycles, Group 0 14-byte Address Error
//! stack frame, 7-level interrupts + edge-triggered Level 7 NMI, Trace mode, `RTE`/`RTR`/`STOP`/
//! `RESET`, `TAS` Mega Drive write-suppress quirk, SaveState round-trip, and disassembler.

#![forbid(unsafe_code)]

use wasmulator_cpu_m68k::{
    alu, decode_opcode, disassemble, disassemble_at, fc, sr, vectors, BusM68k, CpuM68k, OpKind,
    Size, OPCODE_TABLE,
};

struct FlatBus {
    ram: Vec<u8>,
    irq: u8,
    vectored_irq: Option<u8>,
    acked_irqs: Vec<u8>,
    reset_calls: u32,
    tas_write: bool,
    yield_bus: bool,
    read_log: Vec<(u32, u8)>,
    write_log: Vec<(u32, u8)>,
}

impl FlatBus {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
            irq: 0,
            vectored_irq: None,
            acked_irqs: Vec::new(),
            reset_calls: 0,
            tas_write: true,
            yield_bus: false,
            read_log: Vec::new(),
            write_log: Vec::new(),
        }
    }

    fn write_u16_be(&mut self, addr: u32, val: u16) {
        let len = self.ram.len();
        let a = (addr as usize) % len;
        let b = val.to_be_bytes();
        self.ram[a] = b[0];
        self.ram[(a + 1) % len] = b[1];
    }

    fn write_u32_be(&mut self, addr: u32, val: u32) {
        self.write_u16_be(addr, (val >> 16) as u16);
        self.write_u16_be(addr + 2, val as u16);
    }

    fn read_u16_be(&self, addr: u32) -> u16 {
        let a = (addr as usize) % self.ram.len();
        u16::from_be_bytes([self.ram[a], self.ram[(a + 1) % self.ram.len()]])
    }

    fn read_u32_be(&self, addr: u32) -> u32 {
        (u32::from(self.read_u16_be(addr)) << 16) | u32::from(self.read_u16_be(addr + 2))
    }

    fn load_words(&mut self, start: u32, words: &[u16]) {
        for (i, &w) in words.iter().enumerate() {
            self.write_u16_be(start + (i as u32) * 2, w);
        }
    }

    fn set_vector(&mut self, vector: u8, handler: u32) {
        self.write_u32_be(u32::from(vector) * 4, handler);
    }
}

impl BusM68k for FlatBus {
    fn read8(&mut self, addr: u32) -> u8 {
        let a = (addr as usize) % self.ram.len();
        self.read_log.push((addr, 1));
        self.ram[a]
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let a = (addr as usize) % self.ram.len();
        self.read_log.push((addr, 2));
        u16::from_be_bytes([self.ram[a], self.ram[(a + 1) % self.ram.len()]])
    }

    fn write8(&mut self, addr: u32, val: u8) {
        let a = (addr as usize) % self.ram.len();
        self.write_log.push((addr, 1));
        self.ram[a] = val;
    }

    fn write16(&mut self, addr: u32, val: u16) {
        let len = self.ram.len();
        let a = (addr as usize) % len;
        self.write_log.push((addr, 2));
        let b = val.to_be_bytes();
        self.ram[a] = b[0];
        self.ram[(a + 1) % len] = b[1];
    }

    fn peek8(&self, addr: u32) -> u8 {
        self.ram[(addr as usize) % self.ram.len()]
    }

    fn irq_level(&self) -> u8 {
        self.irq
    }

    fn ack_irq(&mut self, level: u8) -> Option<u8> {
        self.acked_irqs.push(level);
        self.vectored_irq
    }

    fn on_reset(&mut self) {
        self.reset_calls += 1;
    }

    fn tas_allows_write(&self) -> bool {
        self.tas_write
    }

    fn should_yield(&self) -> bool {
        self.yield_bus
    }
}

fn setup_cpu(words: &[u16]) -> (CpuM68k, FlatBus) {
    let mut bus = FlatBus::new(64 * 1024);
    bus.write_u32_be(0x0000, 0x0000_8000); // Initial SSP
    bus.write_u32_be(0x0004, 0x0000_1000); // Initial PC
    bus.load_words(0x1000, words);
    let mut cpu = CpuM68k::new();
    cpu.reset(&mut bus);
    (cpu, bus)
}

#[test]
fn opcode_table_matches_const_decoder_for_all_65536_opcodes() {
    for op in 0..=u16::MAX {
        assert_eq!(OPCODE_TABLE[usize::from(op)], decode_opcode(op));
    }
    assert_eq!(OPCODE_TABLE[0x4E71], OpKind::Nop);
    assert_eq!(OPCODE_TABLE[0x4AFC], OpKind::Illegal);
    assert_eq!(OPCODE_TABLE[0xA123], OpKind::LineA);
    assert_eq!(OPCODE_TABLE[0xF456], OpKind::LineF);
    // 68010/68020+ opcodes must remain Illegal on MC68000.
    assert_eq!(OPCODE_TABLE[0x42C0], OpKind::Illegal); // MOVE CCR, D0 (68010+)
    assert_eq!(OPCODE_TABLE[0x4E74], OpKind::Illegal); // RTD (68010+)
    assert_eq!(OPCODE_TABLE[0x4E7A], OpKind::Illegal); // MOVEC (68010+)
    assert_eq!(OPCODE_TABLE[0x083C], OpKind::Illegal); // BTST #imm, #imm (illegal on 68000)
    assert_eq!(OPCODE_TABLE[0x5208], OpKind::Illegal); // ADDQ.B #1, A0 (byte An illegal)
    assert_eq!(OPCODE_TABLE[0x4A3C], OpKind::Illegal); // TST.B #imm (68020+)
    assert_eq!(OPCODE_TABLE[0x0C3A], OpKind::Illegal); // CMPI.B #imm, d16(PC) (68020+)
}

#[test]
fn reset_and_2_word_prefetch_pipeline() {
    // 0x1000: MOVEQ #1, D0 (0x7001)
    // 0x1002: MOVEQ #2, D1 (0x7202)
    // 0x1004: NOP          (0x4E71)
    let (mut cpu, mut bus) = setup_cpu(&[0x7001, 0x7202, 0x4E71]);
    assert_eq!(cpu.ssp(), 0x0000_8000);
    assert_eq!(cpu.pc, 0x0000_1000);
    assert_eq!(cpu.sr, sr::S | sr::IPM_MASK);
    assert_eq!(cpu.ird, 0x7001);
    assert_eq!(cpu.irc, 0x7202);

    // Self-modifying test: overwriting 0x1002 in RAM AFTER prefetch should NOT change already-prefetched IRC!
    bus.write_u16_be(0x1002, 0x727F);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.d[0], 1);
    assert_eq!(cpu.pc, 0x1002);
    assert_eq!(cpu.ird, 0x7202); // Still prefetched 0x7202, not 0x727F!
    assert_eq!(cpu.irc, 0x4E71);

    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.d[1], 2);
    assert_eq!(cpu.pc, 0x1004);
}

#[test]
fn addressing_modes_and_byte_a7_alignment() {
    // Test:
    //   MOVE.B #$5A, -(A7)        -> 0x1F3C, 0x005A (decrements A7 by 2!)
    //   MOVE.B (A7)+, D0          -> 0x101F         (increments A7 by 2!)
    //   LEA $2000.W, A0           -> 0x41F8, 0x2000
    //   MOVE.W #$1234, $10(A0)    -> 0x317C, 0x1234, 0x0010
    //   MOVEQ #4, D1              -> 0x7204
    //   MOVE.W $0C(A0,D1.W), D2   -> 0x3430, 0x100C (0x2000 + 0x0C + 4 = 0x2010!)
    //   MOVE.W pc_data(PC), D3    -> 0x363A, 0x0004 (PC+2 + 4 = target word!)
    //   NOP                       -> 0x4E71
    //   DC.W $BEEF                -> 0xBEEF
    let prog = [
        0x1F3C, 0x005A, // 1000
        0x101F, // 1004
        0x41F8, 0x2000, // 1006
        0x317C, 0x1234, 0x0010, // 100A
        0x7204, // 1010
        0x3430, 0x100C, // 1012
        0x363A, 0x0004, // 1016 (ext word at 1018; 1018 + 4 = 101C)
        0x4E71, // 101A
        0xBEEF, // 101C
    ];
    let (mut cpu, mut bus) = setup_cpu(&prog);

    cpu.step(&mut bus); // MOVE.B #$5A, -(A7)
    assert_eq!(cpu.a[7], 0x7FFE);
    assert_eq!(bus.ram[0x7FFE], 0x5A);

    cpu.step(&mut bus); // MOVE.B (A7)+, D0
    assert_eq!(cpu.a[7], 0x8000);
    assert_eq!(cpu.d[0] & 0xFF, 0x5A);

    cpu.step(&mut bus); // LEA $2000.W, A0
    assert_eq!(cpu.a[0], 0x2000);

    cpu.step(&mut bus); // MOVE.W #$1234, $10(A0)
    assert_eq!(bus.read_u16_be(0x2010), 0x1234);

    cpu.step(&mut bus); // MOVEQ #4, D1
    cpu.step(&mut bus); // MOVE.W $0C(A0,D1.W), D2
    assert_eq!(cpu.d[2] & 0xFFFF, 0x1234);

    cpu.step(&mut bus); // MOVE.W $4(PC), D3
    assert_eq!(cpu.d[3] & 0xFFFF, 0xBEEF);
}

#[test]
fn move_and_movea_and_movep_and_exg_swap_ext_link_unlk() {
    // MOVEA.W #$8000, A1      -> 0x327C, 0x8000 (sign-extends to 0xFFFF8000, preserves CCR)
    // MOVE.L #$12345678, D0   -> 0x203C, 0x1234, 0x5678
    // SWAP D0                 -> 0x4840         (0x56781234)
    // MOVE.W #$00FF, D1       -> 0x323C, 0x00FF
    // EXT.W D1                -> 0x4881         (0x0000FFFF)
    // EXT.L D1                -> 0x48C1         (0xFFFFFFFF)
    // EXG D0, D1              -> 0xC141
    // LEA $3000.W, A2         -> 0x45F8, 0x3000
    // MOVEP.L D1, $0001(A2)   -> 0x03CA, 0x0001 (writes D1=0x56781234 to 3001,3003,3005,3007)
    // MOVEP.L $0001(A2), D3   -> 0x074A, 0x0001 (reads back into D3)
    // LINK A6, #-8            -> 0x4E56, 0xFFF8
    // UNLK A6                 -> 0x4E5E
    let prog = [
        0x327C, 0x8000, 0x203C, 0x1234, 0x5678, 0x4840, 0x323C, 0x00FF, 0x4881, 0x48C1, 0xC141,
        0x45F8, 0x3000, 0x03CA, 0x0001, 0x074A, 0x0001, 0x4E56, 0xFFF8, 0x4E5E, 0x4E71,
    ];
    let (mut cpu, mut bus) = setup_cpu(&prog);
    cpu.a[6] = 0x1122_3344;
    cpu.set_ccr(sr::C | sr::V);

    cpu.step(&mut bus); // MOVEA.W #$8000, A1
    assert_eq!(cpu.a[1], 0xFFFF_8000);
    assert_eq!(cpu.sr & sr::CCR_MASK, sr::C | sr::V);

    cpu.step(&mut bus); // MOVE.L #$12345678, D0
    cpu.step(&mut bus); // SWAP D0
    assert_eq!(cpu.d[0], 0x5678_1234);

    cpu.step(&mut bus); // MOVE.W #$00FF, D1
    cpu.step(&mut bus); // EXT.W D1
    assert_eq!(cpu.d[1], 0x0000_FFFF);
    cpu.step(&mut bus); // EXT.L D1
    assert_eq!(cpu.d[1], 0xFFFF_FFFF);

    cpu.step(&mut bus); // EXG D0, D1
    assert_eq!(cpu.d[0], 0xFFFF_FFFF);
    assert_eq!(cpu.d[1], 0x5678_1234);

    cpu.step(&mut bus); // LEA $3000.W, A2
    cpu.step(&mut bus); // MOVEP.L D1, $0001(A2)
    assert_eq!(bus.ram[0x3001], 0x56);
    assert_eq!(bus.ram[0x3003], 0x78);
    assert_eq!(bus.ram[0x3005], 0x12);
    assert_eq!(bus.ram[0x3007], 0x34);

    cpu.step(&mut bus); // MOVEP.L $0001(A2), D3
    assert_eq!(cpu.d[3], 0x5678_1234);

    cpu.step(&mut bus); // LINK A6, #-8
    assert_eq!(cpu.a[6], 0x7FFC);
    assert_eq!(cpu.a[7], 0x7FF4);
    assert_eq!(bus.read_u32_be(0x7FFC), 0x1122_3344);

    cpu.step(&mut bus); // UNLK A6
    assert_eq!(cpu.a[6], 0x1122_3344);
    assert_eq!(cpu.a[7], 0x8000);
}

#[test]
fn movem_predec_postinc_order_and_self_reference_quirks() {
    // Test 1: MOVEM.L D0/D1/A0, -(A0)
    // Pre-dec mask bit order: bit 7 = A0, bit 14 = D1, bit 15 = D0 -> 0xC080.
    // MC68000 writes INITIAL A0 value, and stores A0 at highest addr, D1 middle, D0 lowest.
    //
    // Test 2: MOVEM.L (A0)+, D2/D3/A0
    // Post-inc mask bit order: bit 2 = D2, bit 3 = D3, bit 8 = A0 -> 0x010C.
    // Loaded value for A0 WINS over post-increment!
    //
    // Test 3: MOVEM.W (A1)+, D4/A2
    // Word load sign-extends 0x8001 -> 0xFFFF8001 for both Dn and An!
    let prog = [
        0x48E0, 0xC080, // MOVEM.L D0-D1/A0, -(A0)
        0x4CD8, 0x010C, // MOVEM.L (A0)+, D2-D3/A0
        0x4C99, 0x0410, // MOVEM.W (A1)+, D4/A2
        0x4E71,
    ];
    let (mut cpu, mut bus) = setup_cpu(&prog);
    cpu.d[0] = 0x1111_2222;
    cpu.d[1] = 0x3333_4444;
    cpu.a[0] = 0x0000_400C;

    // 1. Pre-decrement store including base register A0.
    let c1 = cpu.step(&mut bus);
    assert_eq!(c1, 8 + 3 * 8); // 32 cycles
    assert_eq!(cpu.a[0], 0x4000);
    assert_eq!(bus.read_u32_be(0x4008), 0x0000_400C); // Initial A0 stored!
    assert_eq!(bus.read_u32_be(0x4004), 0x3333_4444); // D1
    assert_eq!(bus.read_u32_be(0x4000), 0x1111_2222); // D0

    // 2. Post-increment load including base register A0.
    let c2 = cpu.step(&mut bus);
    assert_eq!(c2, 12 + 3 * 8); // 36 cycles
    assert_eq!(cpu.d[2], 0x1111_2222);
    assert_eq!(cpu.d[3], 0x3333_4444);
    assert_eq!(cpu.a[0], 0x0000_400C); // Loaded A0 wins!

    // 3. Word load sign extension into both Dn and An.
    bus.write_u16_be(0x5000, 0x8001);
    bus.write_u16_be(0x5002, 0xFFFE);
    cpu.a[1] = 0x5000;
    cpu.step(&mut bus);
    assert_eq!(cpu.d[4], 0xFFFF_8001);
    assert_eq!(cpu.a[2], 0xFFFF_FFFE);
    assert_eq!(cpu.a[1], 0x5004);
}

#[test]
fn bcd_abcd_sbcd_nbcd_exact_undocumented_68000_flags() {
    // Standard decimal addition with sticky Z: 0x45 + 0x55 = 0x00, C=X=1, Z preserved.
    let r = alu::abcd(0x45, 0x55, sr::Z);
    assert_eq!(r.value, 0x00);
    assert_eq!(r.ccr, sr::X | sr::C | sr::Z);

    // Sticky Z cleared when non-zero, remains 0 when zero if initially 0.
    let r2 = alu::abcd(0x45, 0x55, 0);
    assert_eq!(r2.value, 0x00);
    assert_eq!(r2.ccr, sr::X | sr::C);

    // Undocumented MC68000 V flag on ABCD: (!ss & res) & 0x80.
    // 0x79 + 0x01: ss = 0x7A (bit 7 = 0), res = 0x80 (bit 7 = 1) -> V=1, N=1!
    let r3 = alu::abcd(0x79, 0x01, sr::Z);
    assert_eq!(r3.value, 0x80);
    assert_eq!(r3.ccr, sr::N | sr::V);

    // Invalid BCD SBCD edge case: 0x10 - 0x0F - 1 -> diff=0 (b_hi=0), lo_borrow=1 -> 0x00 - 0x06 = 0xFA, C=X=1, N=1, V=0!
    let s1 = alu::sbcd(0x10, 0x0F, sr::X | sr::Z);
    assert_eq!(s1.value, 0xFA);
    assert_eq!(s1.ccr, sr::X | sr::C | sr::N);

    // Undocumented MC68000 V flag on SBCD/NBCD: (ss & !res) & 0x80.
    // NBCD 0x80 (X=0): diff = -0x80, ss = 0x80 (bit 7 = 1), corf = 0x60, res = 0x20 (bit 7 = 0) -> V=1, C=X=1, N=0!
    let n1 = alu::nbcd(0x80, sr::Z);
    assert_eq!(n1.value, 0x20);
    assert_eq!(n1.ccr, sr::X | sr::C | sr::V);

    // Execute ABCD, SBCD, NBCD instructions through the CPU core.
    // ABCD D1, D0 -> 0xC101
    // SBCD D2, D0 -> 0x8102
    // NBCD D0     -> 0x4800
    let (mut cpu, mut bus) = setup_cpu(&[0xC101, 0x8102, 0x4800, 0x4E71]);
    cpu.d[0] = 0x28;
    cpu.d[1] = 0x37;
    cpu.d[2] = 0x16;
    cpu.set_ccr(sr::Z);

    assert_eq!(cpu.step(&mut bus), 6); // ABCD: 28 + 37 = 65
    assert_eq!(cpu.d[0] & 0xFF, 0x65);
    assert_eq!(cpu.sr & sr::CCR_MASK, 0);

    assert_eq!(cpu.step(&mut bus), 6); // SBCD: 65 - 16 = 49
    assert_eq!(cpu.d[0] & 0xFF, 0x49);

    assert_eq!(cpu.step(&mut bus), 6); // NBCD: 0 - 49 = 51 (borrow)
    assert_eq!(cpu.d[0] & 0xFF, 0x51);
    assert_ne!(cpu.sr & sr::C, 0);
    assert_ne!(cpu.sr & sr::X, 0);
}

#[test]
fn mulu_muls_divu_divs_exact_results_flags_overflow_div0_and_cycles() {
    // MULU.W D1, D0 -> 0xC0C1 (cycles = 38 + 2 * popcount(D1.W))
    // MULS.W D2, D0 -> 0xC1C2 (cycles = 38 + 2 * transitions(D2.W, 0))
    let (mut cpu, mut bus) = setup_cpu(&[0xC0C1, 0xC1C2, 0x4E71]);
    cpu.d[0] = 0x0000_0003;
    cpu.d[1] = 0x0000_FFFF; // 16 ones -> 38 + 32 = 70 cycles
    assert_eq!(cpu.step(&mut bus), 70);
    assert_eq!(cpu.d[0], 3 * 0xFFFF);

    cpu.d[0] = (-10i32) as u32;
    cpu.d[2] = 0x5555; // 16 transitions -> 38 + 32 = 70 cycles
    assert_eq!(cpu.step(&mut bus), 70);
    assert_eq!(cpu.d[0] as i32, -10 * 0x5555);
    assert_ne!(cpu.sr & sr::N, 0);

    // MULS with 0xFFFF -> 1 transition -> 40 cycles.
    let (_, _, c_muls_neg1) = alu::muls(5, 0xFFFF, 0);
    assert_eq!(c_muls_neg1, 40);

    // DIVU normal, overflow, and cycle bounds.
    match alu::divu(0xFFFE_FFFF, 0xFFFF, 0) {
        alu::DivResult::Ok { dn, ccr, cycles } => {
            assert_eq!(dn & 0xFFFF, 0xFFFF); // quotient
            assert_eq!(dn >> 16, 0xFFFE); // remainder
            assert_eq!(cycles, 76); // minimum DIVU cycle count
            assert_eq!(ccr, sr::N);
        }
        other => panic!("unexpected DIVU result: {other:?}"),
    }
    match alu::divu(0, 1, 0) {
        alu::DivResult::Ok { dn, ccr, cycles } => {
            assert_eq!(dn, 0);
            assert_eq!(cycles, 136); // maximum DIVU cycle count
            assert_eq!(ccr, sr::Z);
        }
        other => panic!("unexpected DIVU result: {other:?}"),
    }
    // DIVU overflow sets V=1, N=1, Z=0, C=0, preserves X, 10 cycles.
    assert_eq!(
        alu::divu(0x0002_0000, 0x0002, sr::X),
        alu::DivResult::Overflow {
            ccr: sr::X | sr::V | sr::N,
            cycles: 10
        }
    );

    // DIVS signed remainder has same sign as dividend (-7 / 2 = -3 rem -1).
    match alu::divs((-7i32) as u32, 2, 0) {
        alu::DivResult::Ok { dn, ccr, cycles } => {
            assert_eq!((dn as u16) as i16, -3);
            assert_eq!(((dn >> 16) as u16) as i16, -1);
            assert_eq!(ccr, sr::N);
            assert!((120..=156).contains(&cycles));
        }
        other => panic!("unexpected DIVS result: {other:?}"),
    }
    // DIVS late overflow (+32768 / 1) vs valid (-32768 / 1).
    assert!(matches!(
        alu::divs(32768, 1, 0),
        alu::DivResult::Overflow { .. }
    ));
    match alu::divs((-32768i32) as u32, 1, 0) {
        alu::DivResult::Ok { dn, .. } => {
            assert_eq!((dn as u16) as i16, -32768);
            assert_eq!(dn >> 16, 0);
        }
        other => panic!("unexpected DIVS -32768/1 result: {other:?}"),
    }

    // CPU execution of DIVU overflow (Dn unchanged) and DIVU by zero (Vector 5 trap).
    // DIVU.W D1, D0 -> 0x80C1
    // DIVU.W D2, D0 -> 0x80C2
    let (mut cpu, mut bus) = setup_cpu(&[0x80C1, 0x80C2, 0x4E71]);
    bus.set_vector(vectors::ZERO_DIVIDE, 0x0000_2400);
    bus.load_words(0x2400, &[0x4E73]); // RTE
    cpu.d[0] = 0x0005_0000;
    cpu.d[1] = 0x0005; // overflows
    cpu.d[2] = 0x0000; // zero divide

    assert_eq!(cpu.step(&mut bus), 10);
    assert_eq!(cpu.d[0], 0x0005_0000); // Unchanged on overflow
    assert_ne!(cpu.sr & sr::V, 0);
    assert_ne!(cpu.sr & sr::N, 0);

    assert_eq!(cpu.step(&mut bus), 38); // DIV0 trap
    assert_eq!(cpu.pc, 0x2400);
    assert_eq!(bus.read_u32_be(cpu.a[7] + 2), 0x1004); // Stacked PC is NEXT instruction!
}

#[test]
fn shifts_rotates_and_bit_ops() {
    // ASL V flag set if MSB changes at ANY point during shift!
    // 0x40 << 1 = 0x80 (MSB 0->1 -> V=1); 0x40 << 2 = 0x00 (MSB 0->1->0 -> V=1!).
    let r = alu::shift_rotate(alu::ShiftKind::Arith, true, 0x40, Size::Byte, 2, 0);
    assert_eq!(r.value, 0x00);
    assert_ne!(r.ccr & sr::V, 0);
    assert_ne!(r.ccr & sr::C, 0);
    assert_ne!(r.ccr & sr::X, 0);
    assert_ne!(r.ccr & sr::Z, 0);

    // Zero shift count: ROXL copies X -> C, while ROL clears C!
    let roxl0 = alu::shift_rotate(alu::ShiftKind::RotX, true, 0x12, Size::Byte, 0, sr::X);
    assert_eq!(roxl0.ccr, sr::X | sr::C);
    let rol0 = alu::shift_rotate(
        alu::ShiftKind::Rot,
        true,
        0x12,
        Size::Byte,
        0,
        sr::X | sr::C,
    );
    assert_eq!(rol0.ccr, sr::X);

    // Bit operations: BSET/BCHG/BCLR/BTST on Dn (mod 32) and memory (mod 8).
    // BSET #33, D0     -> 0x08C0, 0x0021 (33 % 32 = bit 1!)
    // BTST #1, D0      -> 0x0800, 0x0001 (Z=0 since bit 1 is now 1)
    // BCLR #1, D0      -> 0x0880, 0x0001 (Z=0 before clear; clears bit 1)
    // BCHG #10, (A0)   -> 0x0850, 0x000A (10 % 8 = bit 2 in memory byte)
    let prog = [
        0x08C0, 0x0021, 0x0800, 0x0001, 0x0880, 0x0001, 0x0850, 0x000A, 0x4E71,
    ];
    let (mut cpu, mut bus) = setup_cpu(&prog);
    cpu.a[0] = 0x3000;
    bus.ram[0x3000] = 0x00;

    cpu.step(&mut bus);
    assert_eq!(cpu.d[0], 0x0000_0002);
    assert_ne!(cpu.sr & sr::Z, 0); // Was 0 before BSET

    cpu.step(&mut bus);
    assert_eq!(cpu.sr & sr::Z, 0); // Bit 1 is 1

    cpu.step(&mut bus);
    assert_eq!(cpu.d[0], 0x0000_0000);
    assert_eq!(cpu.sr & sr::Z, 0); // Was 1 before BCLR

    cpu.step(&mut bus);
    assert_eq!(bus.ram[0x3000], 0x04); // Bit 2 toggled
    assert_ne!(cpu.sr & sr::Z, 0); // Was 0 before BCHG
}

#[test]
fn branches_dbcc_scc_jsr_bsr_rts_rtr_chk_trap_trapv() {
    // Small loop summing 1..=5 using DBRA:
    //   1000: MOVEQ #0, D0        (0x7000)
    //   1002: MOVEQ #5, D1        (0x7205)
    //   1004: ADD.W D1, D0        (0xD041)
    //   1006: DBRA D1, $1004      (0x51C9, 0xFFFC) -> loops for D1=5,4,3,2,1,0 (0+5+4+3+2+1+0=15)
    //   100A: BSR.S $1010         (0x6104)
    //   100C: TRAP #3             (0x4E43)
    //   100E: NOP                 (0x4E71)
    //   1010: ADDQ.W #7, D0       (0x5E40)
    //   1012: RTS                 (0x4E75)
    let prog = [
        0x7000, 0x7205, 0xD041, 0x51C9, 0xFFFC, 0x6104, 0x4E43, 0x4E71, 0x5E40, 0x4E75,
    ];
    let (mut cpu, mut bus) = setup_cpu(&prog);
    bus.set_vector(vectors::TRAP_BASE + 3, 0x2000);
    bus.load_words(0x2000, &[0x4E73]); // RTE

    while cpu.pc != 0x100E {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.d[0], 22); // 15 + 7
    assert_eq!(cpu.d[1] & 0xFFFF, 0xFFFF);

    // Verify CHK trap when Dn < 0 (N=1) and Dn > bound (N=0).
    // 1000: CHK.W #$000A, D0 -> 0x41BC, 0x000A
    let (mut cpu, mut bus) = setup_cpu(&[0x41BC, 0x000A, 0x4E71]);
    bus.set_vector(vectors::CHK, 0x2200);
    bus.load_words(0x2200, &[0x4E71]);
    cpu.d[0] = 15; // > 10 -> traps with N=0
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x2200);
    assert_eq!(bus.read_u16_be(cpu.a[7]) & sr::N, 0);

    let (mut cpu, mut bus) = setup_cpu(&[0x41BC, 0x000A, 0x4E71]);
    bus.set_vector(vectors::CHK, 0x2200);
    bus.load_words(0x2200, &[0x4E71]);
    cpu.d[0] = (-1i32) as u32; // < 0 -> traps with N=1
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x2200);
    assert_ne!(bus.read_u16_be(cpu.a[7]) & sr::N, 0);
}

#[test]
fn address_error_exact_14_byte_group0_stack_frame() {
    // User-mode MOVE.W (A0), D0 (0x3010) with odd A0 = 0x00003001!
    let (mut cpu, mut bus) = setup_cpu(&[0x3010, 0x4E71]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x0000_2600);
    bus.load_words(0x2600, &[0x4E71]);

    // Switch into User mode with distinct USP and SSP.
    cpu.set_usp(0x0000_6000);
    cpu.set_sr(0x0005); // User mode, Z=1, C=1
    cpu.a[0] = 0x0000_3001; // Odd address!

    let cycles = cpu.step(&mut bus);
    // Real MC68000 hardware: 4-cycle faulted read + 54-cycle Group 0 Address Error exception = 58 cycles.
    assert_eq!(cycles, 58);
    assert_eq!(cpu.pc, 0x0000_2600);
    assert!(cpu.in_supervisor());
    // Exact 14-byte Group 0 frame pushed onto SSP (0x8000 - 14 = 0x7FF2)!
    assert_eq!(cpu.ssp(), 0x0000_7FF2);
    assert_eq!(cpu.usp(), 0x0000_6000);

    let ssw = bus.read_u16_be(0x7FF2);
    let access_addr = bus.read_u32_be(0x7FF4);
    let ird = bus.read_u16_be(0x7FF8);
    let saved_sr = bus.read_u16_be(0x7FFA);
    let saved_pc = bus.read_u32_be(0x7FFC);

    // Verify every single field of the 14-byte Group 0 stack frame:
    assert_eq!(ssw & 0x001F, 0x0010 | fc::USER_DATA); // R/W=1 (Read), I/N=0, FC=User Data (1)
    assert_eq!(ssw & 0xFFE0, 0x3010 & 0xFFE0); // Upper bits mirror IRD
    assert_eq!(access_addr, 0x0000_3001);
    assert_eq!(ird, 0x3010);
    assert_eq!(saved_sr, 0x0005);
    assert_eq!(saved_pc, 0x0000_1002);
}

#[test]
fn seven_level_interrupts_nmi_edge_trigger_and_stop() {
    // 1000: STOP #$2300  (0x4E72, 0x2300) -> Supervisor, IPM=3, stopped!
    // 1004: MOVEQ #1, D0 (0x7001)
    let (mut cpu, mut bus) = setup_cpu(&[0x4E72, 0x2300, 0x7001, 0x4E71]);
    bus.set_vector(vectors::AUTOVECTOR_BASE + 4, 0x2800); // Level 4 autovector (28)
    bus.set_vector(vectors::AUTOVECTOR_BASE + 7, 0x2900); // Level 7 NMI autovector (31)
    bus.load_words(0x2800, &[0x5282, 0x4E73]); // ADDQ.L #1, D2 ; RTE
    bus.load_words(0x2900, &[0x5283, 0x4E73]); // ADDQ.L #1, D3 ; RTE

    cpu.step(&mut bus); // STOP #$2300
    assert!(cpu.stopped);
    assert_eq!(cpu.ipm(), 3);
    assert_eq!(cpu.pc, 0x1004);

    // Masked level 3 IRQ must NOT wake STOP when IPM == 3.
    bus.irq = 3;
    assert_eq!(cpu.step(&mut bus), 4);
    assert!(cpu.stopped);
    assert!(bus.acked_irqs.is_empty());

    // Unmasked level 4 IRQ wakes STOP and jumps to autovector 28 (0x2800).
    bus.irq = 4;
    assert_eq!(cpu.step(&mut bus), 44);
    assert!(!cpu.stopped);
    assert_eq!(cpu.pc, 0x2800);
    assert_eq!(cpu.ipm(), 4);
    assert_eq!(bus.acked_irqs, vec![4]);

    bus.irq = 0;
    cpu.step(&mut bus); // ADDQ.L #1, D2
    cpu.step(&mut bus); // RTE -> back to 0x1004, IPM=3
    assert_eq!(cpu.d[2], 1);
    assert_eq!(cpu.pc, 0x1004);
    assert_eq!(cpu.ipm(), 3);

    // Level 7 NMI: fires even when IPM == 7, and is strictly EDGE-triggered!
    cpu.set_sr(sr::S | sr::IPM_MASK); // IPM = 7
    bus.irq = 7; // Rising edge 0 -> 7!
    assert_eq!(cpu.step(&mut bus), 44);
    assert_eq!(cpu.pc, 0x2900);
    assert_eq!(bus.acked_irqs, vec![4, 7]);

    // While IRQ stays held at 7, NMI must NOT re-enter!
    cpu.step(&mut bus); // ADDQ.L #1, D3
    cpu.step(&mut bus); // RTE
    assert_eq!(cpu.d[3], 1);
    assert_eq!(cpu.pc, 0x1004);

    // Still held at 7 -> normal instruction executes!
    cpu.step(&mut bus); // MOVEQ #1, D0
    assert_eq!(cpu.d[0], 1);

    // Drop to 0, then rise back to 7 -> fires NMI a second time!
    bus.irq = 0;
    cpu.step(&mut bus); // NOP
    bus.irq = 7;
    assert_eq!(cpu.step(&mut bus), 44);
    assert_eq!(cpu.pc, 0x2900);
}

#[test]
fn trace_mode_and_privilege_violation_and_reset_instruction() {
    // 1000: MOVE #$A700, SR (0x46FC, 0xA700) -> sets T=1; Trace must NOT fire until AFTER next inst!
    // 1004: NOP             (0x4E71)         -> Trace FIRES after this NOP!
    // 1006: RESET           (0x4E70)
    let (mut cpu, mut bus) = setup_cpu(&[0x46FC, 0xA700, 0x4E71, 0x4E70, 0x4E71]);
    bus.set_vector(vectors::TRACE, 0x2A00);
    bus.set_vector(vectors::PRIVILEGE_VIOLATION, 0x2B00);
    bus.load_words(0x2A00, &[0x5280, 0x4E73]); // ADDQ.L #1, D0 ; RTE
    bus.load_words(0x2B00, &[0x5281, 0x4E73]); // ADDQ.L #1, D1 ; RTE

    cpu.step(&mut bus); // MOVE #$A700, SR
    assert_eq!(cpu.pc, 0x1004); // Did NOT trace immediately!
    assert_ne!(cpu.sr & sr::T, 0);

    let c = cpu.step(&mut bus); // NOP + Trace exception!
    assert_eq!(c, 4 + 34);
    assert_eq!(cpu.pc, 0x2A00);
    assert_eq!(cpu.sr & sr::T, 0); // Trace cleared inside handler

    // Clear T before returning and test RESET + Privilege Violation.
    cpu.set_sr(sr::S);
    cpu.set_pc_and_prefetch(&mut bus, 0x1006).unwrap();
    assert_eq!(cpu.step(&mut bus), 132); // RESET
    assert_eq!(bus.reset_calls, 1);

    // Switch to User mode and execute privileged RESET -> Privilege Violation!
    cpu.set_sr(0x0000);
    cpu.set_pc_and_prefetch(&mut bus, 0x1006).unwrap();
    assert_eq!(cpu.step(&mut bus), 34);
    assert_eq!(cpu.pc, 0x2B00);
    assert_eq!(bus.reset_calls, 1); // Did NOT assert external RESET
    assert_eq!(bus.read_u32_be(cpu.a[7] + 2), 0x1006); // Faulting PC stacked
}

#[test]
fn tas_mega_drive_write_suppress_quirk_and_clr_dummy_read() {
    // 1000: TAS (A0) -> 0x4AD0
    // 1002: TAS D0   -> 0x4AC0
    // 1004: CLR.W (A1) -> 0x4251
    let (mut cpu, mut bus) = setup_cpu(&[0x4AD0, 0x4AC0, 0x4251, 0x4E71]);
    cpu.a[0] = 0x3000;
    cpu.a[1] = 0x3002;
    bus.ram[0x3000] = 0x00;
    bus.write_u16_be(0x3002, 0xABCD);

    // Mega Drive mode: tas_allows_write() == false!
    bus.tas_write = false;
    cpu.step(&mut bus); // TAS (A0)
    assert_ne!(cpu.sr & sr::Z, 0); // Flags updated from read byte (0x00)
    assert_eq!(bus.ram[0x3000], 0x00); // Write-back SUPPRESSED on Mega Drive!

    // Register TAS Dn ALWAYS sets bit 7 even on Mega Drive!
    cpu.d[0] = 0x00;
    cpu.step(&mut bus); // TAS D0
    assert_eq!(cpu.d[0] & 0xFF, 0x80);
    assert_ne!(cpu.sr & sr::Z, 0);

    // CLR.W (A1) must perform the MC68000 dummy read before writing 0!
    bus.read_log.clear();
    bus.write_log.clear();
    cpu.step(&mut bus); // CLR.W (A1)
    assert_eq!(bus.read_u16_be(0x3002), 0x0000);
    assert!(bus.read_log.contains(&(0x3002, 2)));
    assert!(bus.write_log.contains(&(0x3002, 2)));

    // Standard 68000 mode (tas_allows_write() == true) writes bit 7 back to memory.
    bus.tas_write = true;
    cpu.set_pc_and_prefetch(&mut bus, 0x1000).unwrap();
    cpu.step(&mut bus); // TAS (A0)
    assert_eq!(bus.ram[0x3000], 0x80);
}

#[test]
fn run_cycles_honors_should_yield_hook() {
    let (mut cpu, mut bus) = setup_cpu(&[0x4E71, 0x4E71, 0x4E71, 0x4E71]);
    bus.yield_bus = true;
    assert_eq!(cpu.run_cycles(&mut bus, 100), 0);
    assert_eq!(cpu.pc, 0x1000);

    bus.yield_bus = false;
    assert_eq!(cpu.run_cycles(&mut bus, 12), 12);
    assert_eq!(cpu.pc, 0x1006);
}

#[test]
fn disassembler_formats_key_instructions_accurately() {
    let (cpu, mut bus) = setup_cpu(&[
        0x3EC8, // MOVE.W (A0)+,-(A7)   -- wait: 0x3F18 is MOVE.W (A0)+,-(A7)
        0x48E7, 0xFFFE, // MOVEM.L D0-D7/A0-A6,-(A7)
        0x6600, 0x0010, // BNE.W $001018
        0x4EBA, 0x0020, // JSR $00102C(PC)
        0x4E71, // NOP
    ]);
    bus.write_u16_be(0x1000, 0x3F18);

    let i0 = disassemble(&cpu, &bus);
    assert_eq!(i0.len, 2);
    assert_eq!(i0.format_text(), "MOVE.W (A0)+,-(A7)");

    let i1 = disassemble_at(&bus, 0x1002);
    assert_eq!(i1.len, 4);
    assert_eq!(i1.format_text(), "MOVEM.L D0-D7/A0-A6,-(A7)");

    let i2 = disassemble_at(&bus, 0x1006);
    assert_eq!(i2.len, 4);
    assert_eq!(i2.format_text(), "BNE.W $001018");

    let i3 = disassemble_at(&bus, 0x100A);
    assert_eq!(i3.len, 4);
    assert_eq!(i3.format_text(), "JSR $00102C(PC)");

    let i4 = disassemble_at(&bus, 0x100E);
    assert_eq!(i4.len, 2);
    assert_eq!(i4.format_text(), "NOP");
}

#[test]
fn save_state_snapshot_roundtrip() {
    let (mut cpu, mut bus) = setup_cpu(&[0x702A, 0x4E71]);
    cpu.d = [1, 2, 3, 4, 5, 6, 7, 8];
    cpu.set_usp(0x0000_7000);
    cpu.step(&mut bus);

    let snap = cpu.save_state();
    let mut restored = CpuM68k::new();
    restored.load_state(&snap);
    assert_eq!(restored, cpu);
    assert_eq!(restored.save_state(), snap);

    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(&snap).expect("serialize M68kSaveState");
        let back: wasmulator_cpu_m68k::M68kSaveState =
            serde_json::from_str(&json).expect("deserialize M68kSaveState");
        assert_eq!(back, snap);

        let cpu_json = serde_json::to_string(&cpu).expect("serialize CpuM68k");
        let cpu_back: CpuM68k = serde_json::from_str(&cpu_json).expect("deserialize CpuM68k");
        assert_eq!(cpu_back, cpu);
    }
}

#[test]
fn exhaustive_8bit_add_addx_sub_subx_overflow_and_carry() {
    for d in 0u16..=255 {
        for s in 0u16..=255 {
            for x in 0u16..=1 {
                let old_ccr = if x == 1 { sr::X | sr::Z } else { sr::Z };

                // ADDX
                let r_add = alu::addx(u32::from(d), u32::from(s), Size::Byte, old_ccr);
                let exact_u_add = d + s + x;
                let exact_s_add = i16::from(d as u8 as i8) + i16::from(s as u8 as i8) + (x as i16);
                assert_eq!(r_add.value, u32::from(exact_u_add & 0xFF));
                assert_eq!((r_add.ccr & sr::C) != 0, exact_u_add > 0xFF);
                assert_eq!((r_add.ccr & sr::X) != 0, exact_u_add > 0xFF);
                assert_eq!(
                    (r_add.ccr & sr::V) != 0,
                    !(-128..=127).contains(&exact_s_add)
                );
                assert_eq!((r_add.ccr & sr::Z) != 0, (exact_u_add & 0xFF) == 0);
                assert_eq!((r_add.ccr & sr::N) != 0, (exact_u_add & 0x80) != 0);

                // SUBX
                let r_sub = alu::subx(u32::from(d), u32::from(s), Size::Byte, old_ccr);
                let exact_u_sub = (d as i16) - (s as i16) - (x as i16);
                let exact_s_sub = i16::from(d as u8 as i8) - i16::from(s as u8 as i8) - (x as i16);
                assert_eq!(r_sub.value, u32::from(exact_u_sub as u8));
                assert_eq!((r_sub.ccr & sr::C) != 0, exact_u_sub < 0);
                assert_eq!((r_sub.ccr & sr::X) != 0, exact_u_sub < 0);
                assert_eq!(
                    (r_sub.ccr & sr::V) != 0,
                    !(-128..=127).contains(&exact_s_sub)
                );
                assert_eq!((r_sub.ccr & sr::Z) != 0, (exact_u_sub & 0xFF) == 0);
                assert_eq!((r_sub.ccr & sr::N) != 0, (exact_u_sub & 0x80) != 0);
            }
        }
    }
}

#[test]
fn addx_subx_cmpm_neg_negx_not_and_sr_ccr_immediates() {
    // 1000: ORI.B #$1F, CCR          (0x003C, 0x001F) -> XNZVC all set
    // 1004: ANDI.B #$10, CCR         (0x023C, 0x0010) -> only X=1
    // 1008: EORI.B #$04, CCR         (0x0A3C, 0x0004) -> X=1, Z=1
    // 100C: ADDX.B -(A1), -(A0)      (0xD109)         -> mem[A0-1] += mem[A1-1] + X
    // 100E: SUBX.W -(A1), -(A0)      (0x9149)
    // 1010: CMPM.W (A1)+, (A0)+      (0xB149)
    // 1012: NEG.W D0                 (0x4440)
    // 1014: NEGX.W D1                (0x4041)
    // 1016: NOT.L D2                 (0x4682)
    // 1018: ADDI.L #$00000001, D2    (0x0682, 0x0000, 0x0001)
    // 101E: ANDI.L #$0000FFFF, D2    (0x0282, 0x0000, 0xFFFF) -> 14 cycles!
    // 1024: CMPI.L #$00000000, D2    (0x0C82, 0x0000, 0x0000) -> 14 cycles!
    let prog = [
        0x003C, 0x001F, 0x023C, 0x0010, 0x0A3C, 0x0004, 0xD109, 0x9149, 0xB149, 0x4440, 0x4041,
        0x4682, 0x0682, 0x0000, 0x0001, 0x0282, 0x0000, 0xFFFF, 0x0C82, 0x0000, 0x0000, 0x4E71,
    ];
    let (mut cpu, mut bus) = setup_cpu(&prog);
    cpu.a[0] = 0x3004;
    cpu.a[1] = 0x3104;
    bus.ram[0x3003] = 0xFE;
    bus.ram[0x3103] = 0x01; // 0xFE + 0x01 + X(1) = 0x00, C=X=1, Z preserved (=1)!
    bus.write_u16_be(0x3000, 0x0010);
    bus.write_u16_be(0x3100, 0x000F); // Note: A0 is 0x3003 -> pre-dec by 2 would be odd! Align to 0x3004/3104:
    cpu.d[0] = 5;
    cpu.d[1] = 0;
    cpu.d[2] = 0xFFFF_FFFF;

    assert_eq!(cpu.step(&mut bus), 20); // ORI to CCR
    assert_eq!(cpu.sr & sr::CCR_MASK, 0x1F);
    assert_eq!(cpu.step(&mut bus), 20); // ANDI to CCR
    assert_eq!(cpu.sr & sr::CCR_MASK, sr::X);
    assert_eq!(cpu.step(&mut bus), 20); // EORI to CCR
    assert_eq!(cpu.sr & sr::CCR_MASK, sr::X | sr::Z);

    assert_eq!(cpu.step(&mut bus), 18); // ADDX.B -(A1), -(A0)
    assert_eq!(bus.ram[0x3003], 0x00);
    assert_eq!(cpu.sr & sr::CCR_MASK, sr::X | sr::C | sr::Z);

    // Align A0/A1 for word SUBX/CMPM.
    cpu.a[0] = 0x3002;
    cpu.a[1] = 0x3102;
    assert_eq!(cpu.step(&mut bus), 18); // SUBX.W: 0x0010 - 0x000F - X(1) = 0x0000, Z preserved!
    assert_eq!(bus.read_u16_be(0x3000), 0x0000);
    assert_eq!(cpu.sr & sr::CCR_MASK, sr::Z);

    assert_eq!(cpu.step(&mut bus), 12); // CMPM.W (A1)+, (A0)+: 0x0000 - 0x000F -> N=1, C=1
    assert_eq!(cpu.a[0], 0x3002);
    assert_eq!(cpu.a[1], 0x3102);
    assert_ne!(cpu.sr & sr::N, 0);
    assert_ne!(cpu.sr & sr::C, 0);

    cpu.step(&mut bus); // NEG.W D0 -> -5 (0xFFFB), X=1, C=1, N=1
    assert_eq!(cpu.d[0] as u16, 0xFFFB);
    assert_ne!(cpu.sr & sr::X, 0);

    cpu.step(&mut bus); // NEGX.W D1 -> 0 - 0 - 1 = 0xFFFF
    assert_eq!(cpu.d[1] as u16, 0xFFFF);

    cpu.step(&mut bus); // NOT.L D2 -> 0
    assert_eq!(cpu.d[2], 0);
    assert_eq!(cpu.step(&mut bus), 16); // ADDI.L #1, D2 -> 1
    assert_eq!(cpu.d[2], 1);
    assert_eq!(cpu.step(&mut bus), 16); // ANDI.L #$FFFF, D2 -> 16 cycles on real MC68000 silicon (UM typo said 14)!
    assert_eq!(cpu.step(&mut bus), 14); // CMPI.L #0, D2 -> 14 cycles!
    assert_eq!(cpu.sr & sr::Z, 0);
}

#[test]
fn user_mode_move_from_sr_usp_swap_illegal_linea_linef_and_double_fault() {
    // On MC68000, MOVE SR, D0 (0x40C0) is NOT privileged in User mode!
    // ILLEGAL (0x4AFC) -> Vector 4, LINE-A (0xA100) -> Vector 10, LINE-F (0xF200) -> Vector 11.
    // MOVE.L A0, USP (0x4E60), MOVE.L USP, A1 (0x4E69).
    let prog = [0x4E60, 0x4E69, 0x40C0, 0x4AFC, 0xA100, 0xF200, 0x4E71];
    let (mut cpu, mut bus) = setup_cpu(&prog);
    bus.set_vector(vectors::ILLEGAL_INSTRUCTION, 0x2000);
    bus.set_vector(vectors::LINE_A, 0x2100);
    bus.set_vector(vectors::LINE_F, 0x2200);
    bus.load_words(0x2000, &[0x4E71]);
    bus.load_words(0x2100, &[0x4E71]);
    bus.load_words(0x2200, &[0x4E71]);

    cpu.a[0] = 0x0000_6500;
    cpu.step(&mut bus); // MOVE.L A0, USP
    assert_eq!(cpu.usp(), 0x6500);
    cpu.step(&mut bus); // MOVE.L USP, A1
    assert_eq!(cpu.a[1], 0x6500);

    // Drop to User mode and run MOVE SR, D0 -> succeeds without Privilege Violation!
    cpu.set_sr(0x0004);
    assert_eq!(cpu.a[7], 0x6500);
    assert_eq!(cpu.step(&mut bus), 6);
    assert_eq!(cpu.d[0] & 0xFFFF, 0x0004);

    // ILLEGAL -> Vector 4
    assert_eq!(cpu.step(&mut bus), 34);
    assert_eq!(cpu.pc, 0x2000);
    assert!(cpu.in_supervisor());

    // LINE-A -> Vector 10
    cpu.set_pc_and_prefetch(&mut bus, 0x1008).unwrap();
    assert_eq!(cpu.step(&mut bus), 34);
    assert_eq!(cpu.pc, 0x2100);

    // LINE-F -> Vector 11
    cpu.set_pc_and_prefetch(&mut bus, 0x100A).unwrap();
    assert_eq!(cpu.step(&mut bus), 34);
    assert_eq!(cpu.pc, 0x2200);

    // Double Fault: odd SSP when taking Address Error halts CPU until reset!
    cpu.set_ssp(0x0000_7FFF); // Odd SSP!
    cpu.a[0] = 0x0000_3001; // Odd read address!
    bus.load_words(0x1100, &[0x3010]); // MOVE.W (A0), D0
    cpu.set_pc_and_prefetch(&mut bus, 0x1100).unwrap();
    cpu.step(&mut bus);
    assert!(cpu.halted);
    assert_eq!(cpu.step(&mut bus), 4); // Halted idles cleanly
}

#[test]
fn link_a7_unlk_a7_move_predec_and_rtr_pea_jsr_odd_target() {
    // LINK A7, #-4 (0x4E57, 0xFFFC): on MC68000, pushes ORIGINAL pre-decrement A7 (0x8000), sets A7 = 0x7FF8!
    // MOVE.L A0, -(A0) (0x2108): stores INITIAL A0!
    // PEA $3456.W (0x4878, 0x3456)
    // JSR (A1) with odd A1 -> Address Error BEFORE pushing return address onto stack!
    let prog = [0x4E57, 0xFFFC, 0x2108, 0x4878, 0x3456, 0x4E91, 0x4E71];
    let (mut cpu, mut bus) = setup_cpu(&prog);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);

    cpu.step(&mut bus); // LINK A7, #-4
    assert_eq!(bus.read_u32_be(0x7FFC), 0x0000_8000);
    assert_eq!(cpu.a[7], 0x7FF8);

    cpu.a[0] = 0x4004;
    cpu.step(&mut bus); // MOVE.L A0, -(A0)
    assert_eq!(cpu.a[0], 0x4000);
    assert_eq!(bus.read_u32_be(0x4000), 0x0000_4004); // Initial A0 stored!

    cpu.step(&mut bus); // PEA $3456.W
    assert_eq!(cpu.a[7], 0x7FF4);
    assert_eq!(bus.read_u32_be(0x7FF4), 0x0000_3456);

    cpu.a[1] = 0x2001; // Odd JSR target
    cpu.step(&mut bus); // JSR (A1) -> Address Error
    assert_eq!(cpu.pc, 0x2600);
    // SSP decreased by ONLY 14 bytes (Group 0 frame), NOT 4 + 14 (return addr NOT pushed)!
    assert_eq!(cpu.a[7], 0x7FF4 - 14);
    assert_eq!(bus.read_u32_be(cpu.a[7] + 2), 0x0000_2001); // Access address
}

#[test]
fn all_16_conditions_scc_and_memory_shifts() {
    // Verify all 16 Scc conditions against SR combinations + memory ROL/ASR/LSL/ROXL.
    // Memory shift: ASL.W (A0) = 0xE1D0, ASR.W (A0) = 0xE0D0, ROL.W (A0) = 0xE7D0, ROR.W (A0) = 0xE6D0.
    let prog = [0xE1D0, 0xE0D0, 0xE7D0, 0xE6D0, 0x4E71];
    let (mut cpu, mut bus) = setup_cpu(&prog);
    cpu.a[0] = 0x3000;
    bus.write_u16_be(0x3000, 0x4001);

    cpu.step(&mut bus); // ASL.W (A0) -> 0x8002, V=1, N=1, C=0
    assert_eq!(bus.read_u16_be(0x3000), 0x8002);
    assert_ne!(cpu.sr & sr::V, 0);
    assert_ne!(cpu.sr & sr::N, 0);

    cpu.step(&mut bus); // ASR.W (A0) -> 0xC001, V=0, C=0, N=1
    assert_eq!(bus.read_u16_be(0x3000), 0xC001);
    assert_eq!(cpu.sr & sr::V, 0);

    cpu.step(&mut bus); // ROL.W (A0) -> 0x8003, C=1
    assert_eq!(bus.read_u16_be(0x3000), 0x8003);
    assert_ne!(cpu.sr & sr::C, 0);

    cpu.step(&mut bus); // ROR.W (A0) -> 0xC001, C=1
    assert_eq!(bus.read_u16_be(0x3000), 0xC001);
    assert_ne!(cpu.sr & sr::C, 0);

    // Scc on Dn: ST D0 (0x50C0) = 6 cycles, SF D0 (0x51C0) = 4 cycles.
    let (mut cpu, mut bus) = setup_cpu(&[0x50C0, 0x51C0, 0x4E71]);
    assert_eq!(cpu.step(&mut bus), 6);
    assert_eq!(cpu.d[0] & 0xFF, 0xFF);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.d[0] & 0xFF, 0x00);
}

#[test]
fn disassembler_extended_instruction_coverage() {
    let mut bus = FlatBus::new(64 * 1024);
    let samples: &[(&[u16], &str)] = &[
        (&[0x4AFC], "ILLEGAL"),
        (&[0xA001], "LINEA $A001"),
        (&[0xF200], "LINEF $F200"),
        (&[0x4E70], "RESET"),
        (&[0x4E72, 0x2700], "STOP #$2700"),
        (&[0x4E73], "RTE"),
        (&[0x4E75], "RTS"),
        (&[0x4E76], "TRAPV"),
        (&[0x4E77], "RTR"),
        (&[0x4E4F], "TRAP #15"),
        (&[0x4E56, 0xFFF0], "LINK A6,#-$10"),
        (&[0x4E5E], "UNLK A6"),
        (&[0x4840], "SWAP D0"),
        (&[0x4882], "EXT.W D2"),
        (&[0x48C2], "EXT.L D2"),
        (&[0x70FF], "MOVEQ #-$01,D0"),
        (&[0xC141], "EXG D0,D1"),
        (&[0xC149], "EXG A0,A1"),
        (&[0xC189], "EXG D0,A1"),
        (&[0xB149], "CMPM.W (A1)+,(A0)+"),
        (&[0xD109], "ADDX.B -(A1),-(A0)"),
        (&[0x8102], "SBCD D2,D0"),
        (&[0x03CA, 0x0004], "MOVEP.L D1,$4(A2)"),
        (&[0x51C9, 0xFFFC], "DBRA D1,$000FFE"),
        (&[0xE388], "LSL.L #1,D0"),
        (&[0xE7D0], "ROL.W (A0)"),
        (&[0x08C0, 0x0007], "BSET #$07,D0"),
        (&[0x3430, 0x100C], "MOVE.W $C(A0,D1.W),D2"),
    ];

    for (words, expected) in samples {
        bus.load_words(0x1000, words);
        let d = disassemble_at(&bus, 0x1000);
        assert_eq!(d.len as usize, words.len() * 2, "len for {expected}");
        assert_eq!(d.format_text(), *expected);
    }
}

#[test]
fn external_bus_error_dispatches_mc68000_group0_and_mc68030_fault_frames() {
    struct FaultingBus {
        ram: Vec<u8>,
        fault_addr: u32,
        berr: bool,
    }

    impl FaultingBus {
        fn new(fault_addr: u32) -> Self {
            Self {
                ram: vec![0u8; 64 * 1024],
                fault_addr,
                berr: false,
            }
        }
        fn write_u16(&mut self, addr: u32, val: u16) {
            let a = (addr as usize) & 0xFFFE;
            let [hi, lo] = val.to_be_bytes();
            self.ram[a] = hi;
            self.ram[a + 1] = lo;
        }
        fn write_u32(&mut self, addr: u32, val: u32) {
            self.write_u16(addr, (val >> 16) as u16);
            self.write_u16(addr + 2, val as u16);
        }
        fn read_u16(&self, addr: u32) -> u16 {
            let a = (addr as usize) & 0xFFFE;
            u16::from_be_bytes([self.ram[a], self.ram[a + 1]])
        }
    }

    impl BusM68k for FaultingBus {
        fn read8(&mut self, addr: u32) -> u8 {
            if addr == self.fault_addr {
                self.berr = true;
                return 0xFF;
            }
            self.ram[(addr as usize) % self.ram.len()]
        }
        fn read16(&mut self, addr: u32) -> u16 {
            let hi = self.read8(addr);
            let lo = self.read8(addr.wrapping_add(1));
            u16::from_be_bytes([hi, lo])
        }
        fn write8(&mut self, addr: u32, val: u8) {
            if addr == self.fault_addr {
                self.berr = true;
                return;
            }
            let len = self.ram.len();
            self.ram[(addr as usize) % len] = val;
        }
        fn write16(&mut self, addr: u32, val: u16) {
            let [hi, lo] = val.to_be_bytes();
            self.write8(addr, hi);
            self.write8(addr.wrapping_add(1), lo);
        }
        fn take_bus_error(&mut self) -> bool {
            let v = self.berr;
            self.berr = false;
            v
        }
    }

    // 1) MC68000: TST.B ($00EAFA00).L (0x4A39 0x00EA 0xFA00) triggers Vector 2 Group 0 (14-byte) frame
    let mut bus00 = FaultingBus::new(0x00EA_FA00);
    bus00.write_u32(0x0000, 0x0000_8000); // Initial SSP
    bus00.write_u32(0x0004, 0x0000_1000); // Initial PC
    bus00.write_u32(u32::from(vectors::BUS_ERROR) * 4, 0x0000_2400);
    bus00.write_u16(0x1000, 0x4A39);
    bus00.write_u16(0x1002, 0x00EA);
    bus00.write_u16(0x1004, 0xFA00);
    bus00.write_u16(0x2400, 0x4E71); // NOP

    let mut cpu00 = CpuM68k::new();
    cpu00.reset(&mut bus00);
    cpu00.step(&mut bus00);
    assert_eq!(
        cpu00.pc, 0x0000_2400,
        "MC68000 must vector to Bus Error (vector 2)"
    );
    assert_eq!(
        cpu00.a[7],
        0x8000 - 14,
        "MC68000 external /BERR must push authentic 14-byte Group 0 stack frame"
    );

    // 2) MC68030: same access triggers Vector 2 Format A (32-byte) fault frame
    let mut bus30 = FaultingBus::new(0x00EA_FA00);
    bus30.write_u32(0x0000, 0x0000_8000);
    bus30.write_u32(0x0004, 0x0000_1000);
    bus30.write_u32(u32::from(vectors::BUS_ERROR) * 4, 0x0000_2400);
    bus30.write_u16(0x1000, 0x4A39);
    bus30.write_u16(0x1002, 0x00EA);
    bus30.write_u16(0x1004, 0xFA00);
    bus30.write_u16(0x2400, 0x4E71);

    let mut cpu30 = CpuM68k::new_68030();
    cpu30.reset(&mut bus30);
    cpu30.step(&mut bus30);
    assert_eq!(
        cpu30.pc, 0x0000_2400,
        "MC68030 must vector to Bus Error (vector 2)"
    );
    assert_eq!(
        cpu30.a[7],
        0x8000 - 32,
        "MC68030 external /BERR must push 32-byte Format A fault frame"
    );
    let fmt_vec = bus30.read_u16(cpu30.a[7] + 6);
    assert_eq!(
        fmt_vec >> 12,
        0xA,
        "MC68030 Bus Error frame format must be 0xA"
    );
}

#[test]
fn sst_regression_divs_chk_btst_andi_link_and_movem_self_postinc() {
    // 1. DIVS exact microcode cycles counting zero bits across bits 15..=1 (not 14..=0):
    //    Late overflow 1473243411 / -29801 -> |q| = 0xC11C (bit15=1, bit0=0) -> 140 base cycles.
    assert_eq!(
        alu::divs(0x57CF_E913, 0x8B97, 0),
        alu::DivResult::Overflow {
            ccr: sr::V | sr::N,
            cycles: 140,
        }
    );
    //    Normal 838973264 / 27309 -> |q| = 0x7801 (bit15=0, bit0=1) -> 142 base cycles.
    match alu::divs(0x3201_B750, 0x6AAD, 0) {
        alu::DivResult::Ok { cycles, .. } => assert_eq!(cycles, 142),
        other => panic!("unexpected DIVS result: {other:?}"),
    }

    // 2. CHK exact trap cycle counts:
    //    dn > bound -> 38 cycles; dn < 0 with (dn - bound) signed overflow -> 38 cycles;
    //    dn < 0 without overflow -> 40 cycles; in-bounds -> 10 cycles.
    let (mut cpu, mut bus) = setup_cpu(&[0x4181, 0x4E71]); // CHK.W D1, D0
    bus.set_vector(vectors::CHK, 0x2200);
    bus.load_words(0x2200, &[0x4E71]);
    cpu.d[0] = 0x0000_0020; // +32 > +10 -> 38 cycles
    cpu.d[1] = 0x0000_000A;
    assert_eq!(cpu.step(&mut bus), 38);

    let (mut cpu, mut bus) = setup_cpu(&[0x4181, 0x4E71]); // CHK.W D1, D0
    bus.set_vector(vectors::CHK, 0x2200);
    bus.load_words(0x2200, &[0x4E71]);
    cpu.d[0] = (-24217i32) as u32; // -24217 - 22582 = -46799 (signed overflow) -> 38 cycles
    cpu.d[1] = 22582;
    assert_eq!(cpu.step(&mut bus), 38);

    let (mut cpu, mut bus) = setup_cpu(&[0x4181, 0x4E71]); // CHK.W D1, D0
    bus.set_vector(vectors::CHK, 0x2200);
    bus.load_words(0x2200, &[0x4E71]);
    cpu.d[0] = (-1733i32) as u32; // -1733 - 22013 = -23746 (no overflow) -> 40 cycles
    cpu.d[1] = 22013;
    assert_eq!(cpu.step(&mut bus), 40);

    // 3. BTST Dn, #imm takes 10 cycles on MC68000 (not 8).
    let (mut cpu, mut bus) = setup_cpu(&[0x013C, 0x0004, 0x4E71]); // BTST D0, #$04
    cpu.d[0] = 2;
    assert_eq!(cpu.step(&mut bus), 10);
    assert_eq!(cpu.sr & sr::Z, 0);

    // 4. MOVEM.L (A0)+, D0/A0: on MC68000, the final incremented A0 overwrites the loaded value.
    let (mut cpu, mut bus) = setup_cpu(&[0x4CD8, 0x0101, 0x4E71]); // mask = D0(bit0) | A0(bit8)
    cpu.a[0] = 0x3000;
    bus.write_u32_be(0x3000, 0x1122_3344);
    bus.write_u32_be(0x3004, 0xDEAD_BEEF);
    assert_eq!(cpu.step(&mut bus), 12 + 2 * 8);
    assert_eq!(cpu.d[0], 0x1122_3344);
    assert_eq!(cpu.a[0], 0x3008); // Final post-inc address wins over 0xDEAD_BEEF on MC68000!
}

#[test]
fn sst_regression_group0_address_error_silicon_edge_cases() {
    // 1. Long (An)+ read fault leaves An unchanged (unlike word (An)+ which increments by +2).
    //    AND.L D0, (A4)+ = 0xC19C
    let (mut cpu, mut bus) = setup_cpu(&[0xC19C, 0x4E71]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);
    cpu.a[4] = 0x0000_3001;
    assert_eq!(cpu.step(&mut bus), 58); // 4 + 54
    assert_eq!(cpu.a[4], 0x0000_3001); // Long (A4)+ NOT incremented on fault!
    assert_eq!(bus.read_u32_be(cpu.ssp() + 10), 0x1002); // saved_pc = inst_pc + 2

    // 2. PC-relative read fault sets Program Space FC (FC=6 in Supervisor) in Group 0 SSW.
    //    MULS.W d8(PC,D0.W), D1 = 0xC3FB, 0x0001
    let (mut cpu, mut bus) = setup_cpu(&[0xC3FB, 0x0001, 0x4E71]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);
    cpu.d[0] = 0;
    assert_eq!(cpu.step(&mut bus), 64); // 10 + 54
    assert_eq!(
        bus.read_u16_be(cpu.ssp()) & 0x001F,
        0x0010 | fc::SUPERVISOR_PROGRAM
    );
    assert_eq!(bus.read_u32_be(cpu.ssp() + 10), 0x1002);

    // 3. ADDX.L -(A1), -(A0) reads low word at A1-2 first and leaves A1 unchanged on fault.
    //    ADDX.L -(A1), -(A0) = 0xD189
    let (mut cpu, mut bus) = setup_cpu(&[0xD189, 0x4E71]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);
    cpu.a[1] = 0x0000_3005;
    assert_eq!(cpu.step(&mut bus), 60); // 6 + 54
    assert_eq!(cpu.a[1], 0x0000_3005); // Unchanged!
    assert_eq!(bus.read_u32_be(cpu.ssp() + 2), 0x0000_3003); // Faulted at A1 - 2!
    assert_eq!(bus.read_u32_be(cpu.ssp() + 10), 0x1004); // saved_pc = inst_pc + 4

    // 4. CMPM.L (A1)+, (A0)+ increments src A1 by +2 on src fault, leaves dst A0 unchanged on dst fault.
    //    CMPM.L (A1)+, (A0)+ = 0xB189
    let (mut cpu, mut bus) = setup_cpu(&[0xB189, 0x4E71]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);
    cpu.a[1] = 0x0000_3001;
    cpu.a[0] = 0x0000_3100;
    assert_eq!(cpu.step(&mut bus), 58); // 4 + 54
    assert_eq!(cpu.a[1], 0x0000_3003); // Src incremented by +2!

    let (mut cpu, mut bus) = setup_cpu(&[0xB189, 0x4E71]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);
    cpu.a[1] = 0x0000_3000;
    cpu.a[0] = 0x0000_3101;
    assert_eq!(cpu.step(&mut bus), 66); // 12 + 54
    assert_eq!(cpu.a[1], 0x0000_3004); // Src completed (+4)
    assert_eq!(cpu.a[0], 0x0000_3101); // Dst unchanged on fault!

    // 5. DBcc odd branch target faults BEFORE decrementing Dn (saved_pc = inst_pc + 4, 60 cycles).
    //    DBRA D0, +3 = 0x51C8, 0x0003
    let (mut cpu, mut bus) = setup_cpu(&[0x51C8, 0x0003, 0x4E71]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);
    cpu.d[0] = 0x0000_0005;
    assert_eq!(cpu.step(&mut bus), 60); // 6 + 54
    assert_eq!(cpu.d[0], 0x0000_0005); // Dn NOT decremented!
    assert_eq!(bus.read_u32_be(cpu.ssp() + 10), 0x1004);

    // 6. MOVE.W D0, -(A1) prefetches next opcode into IRD BEFORE decrementing A1 & writing.
    //    1000: MOVE.W D0, -(A1) (0x3300), 1002: NOP (0x4E71)
    let (mut cpu, mut bus) = setup_cpu(&[0x3300, 0x4E71, 0x7001]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);
    cpu.a[1] = 0x0000_3003;
    assert_eq!(cpu.step(&mut bus), 62); // 8 + 54
    assert_eq!(cpu.a[1], 0x0000_3001); // Decremented by 2
    assert_eq!(bus.read_u16_be(cpu.ssp() + 6), 0x4E71); // Next opcode already in IRD!
    assert_eq!(bus.read_u32_be(cpu.ssp() + 10), 0x1004);

    // 7. MOVE.L (A0), (A1) with odd A1 holds low-word CCR flags on high-word write fault.
    //    1000: MOVE.L (A0), (A1) (0x2290)
    let (mut cpu, mut bus) = setup_cpu(&[0x2290, 0x4E71]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);
    cpu.a[0] = 0x0000_3000;
    cpu.a[1] = 0x0000_3101; // Odd dst
    bus.write_u32_be(0x3000, 0x8000_0001); // High word negative, low word positive!
    cpu.set_sr(sr::S | sr::V | sr::C);
    assert_eq!(cpu.step(&mut bus), 66); // 12 + 54
                                        // Stacked SR reflects low word (0x0001 -> N=0, Z=0, V=0, C=0)!
    assert_eq!(bus.read_u16_be(cpu.ssp() + 8), sr::S);

    // 8. RTS / RTE / Bcc odd target stack inst_pc + 2 (NOT the odd target PC) and exact cycles.
    //    1000: BRA.S +3 (0x6003) -> target = 0x1005 (odd)
    let (mut cpu, mut bus) = setup_cpu(&[0x6003, 0x4E71]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);
    assert_eq!(cpu.step(&mut bus), 60); // 6 + 54
    assert_eq!(bus.read_u32_be(cpu.ssp() + 2), 0x1005); // access_addr = odd target
    assert_eq!(bus.read_u32_be(cpu.ssp() + 10), 0x1002); // saved_pc = inst_pc + 2

    //    1000: RTS (0x4E75) with odd return address 0x2001 on stack
    let (mut cpu, mut bus) = setup_cpu(&[0x4E75, 0x4E71]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);
    cpu.set_ssp(0x7FFC);
    bus.write_u32_be(0x7FFC, 0x0000_2001);
    assert_eq!(cpu.step(&mut bus), 66); // 12 + 54
    assert_eq!(bus.read_u32_be(cpu.ssp() + 2), 0x2001);
    assert_eq!(bus.read_u32_be(cpu.ssp() + 10), 0x1002);

    //    1000: UNLK A4 (0x4E5C) with odd A4 -> saved_pc = inst_pc + 4, 58 cycles
    let (mut cpu, mut bus) = setup_cpu(&[0x4E5C, 0x4E71]);
    bus.set_vector(vectors::ADDRESS_ERROR, 0x2600);
    bus.load_words(0x2600, &[0x4E71]);
    cpu.a[4] = 0x0000_4001;
    assert_eq!(cpu.step(&mut bus), 58); // 4 + 54
    assert_eq!(bus.read_u32_be(cpu.ssp() + 2), 0x4001);
    assert_eq!(bus.read_u32_be(cpu.ssp() + 10), 0x1004);
}
