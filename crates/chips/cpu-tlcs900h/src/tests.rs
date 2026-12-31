// SPDX-License-Identifier: MIT
//! Comprehensive unit test suite for `wasmulator-cpu-tlcs900h`.

use alloc::vec;
use alloc::vec::Vec;

use crate::disasm::{disassemble_at, disassemble_bytes};
use crate::periph::{sfr, ClockGear, InterruptController, IrqSource, MASKABLE_IRQ_SOURCES};
use crate::regs::{cr, reg_code, Width};
use crate::{flags, sr, Condition, CpuTlcs900h, Tlcs900hBus, ADDR_MASK};

#[cfg(feature = "serde")]
use crate::Tlcs900hSnapshot;

/// Simple 24-bit test bus backed by sparse RAM pages + vector table + event log.
struct TestBus {
    /// 64 KiB low RAM (`0x000000..0x00FFFF`).
    low: Vec<u8>,
    /// High ROM/RAM window at `0x200000..0x20FFFF` (64 KiB, mirrors NGP cart CS0).
    hi: Vec<u8>,
    /// Hardware vector table (`0xFFFF00..0xFFFFFF`, 256 bytes).
    vectors: [u8; 256],
    /// Event traces for callbacks.
    halted_count: u32,
    watchdog_resets: u32,
    irq_acks: Vec<(u8, u8)>,
    dma_events: Vec<(u8, u32, u32, u8)>,
    swi_intercept: Option<u32>,
    swi_calls: Vec<u8>,
}

impl TestBus {
    fn new() -> Self {
        Self {
            low: vec![0; 0x1_0000],
            hi: vec![0; 0x1_0000],
            vectors: [0; 256],
            halted_count: 0,
            watchdog_resets: 0,
            irq_acks: Vec::new(),
            dma_events: Vec::new(),
            swi_intercept: None,
            swi_calls: Vec::new(),
        }
    }

    fn load(&mut self, addr: u32, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.write8(addr.wrapping_add(i as u32), b);
        }
    }

    fn set_vector(&mut self, vec_num: u8, target: u32) {
        let off = usize::from(vec_num) * 4;
        let bytes = target.to_le_bytes();
        self.vectors[off..off + 4].copy_from_slice(&bytes);
    }
}

impl Tlcs900hBus for TestBus {
    fn read8(&mut self, addr: u32) -> u8 {
        self.peek8(addr)
    }

    fn write8(&mut self, addr: u32, val: u8) {
        let a = addr & ADDR_MASK;
        if a < 0x1_0000 {
            self.low[a as usize] = val;
        } else if (0x20_0000..0x21_0000).contains(&a) {
            self.hi[(a - 0x20_0000) as usize] = val;
        } else if a >= 0xFF_FF00 {
            self.vectors[(a - 0xFF_FF00) as usize] = val;
        }
    }

    fn peek8(&self, addr: u32) -> u8 {
        let a = addr & ADDR_MASK;
        if a < 0x1_0000 {
            self.low[a as usize]
        } else if (0x20_0000..0x21_0000).contains(&a) {
            self.hi[(a - 0x20_0000) as usize]
        } else if a >= 0xFF_FF00 {
            self.vectors[(a - 0xFF_FF00) as usize]
        } else {
            0xFF
        }
    }

    fn on_halt(&mut self) {
        self.halted_count += 1;
    }

    fn irq_ack(&mut self, vector: u8, level: u8) {
        self.irq_acks.push((vector, level));
    }

    fn on_micro_dma(&mut self, channel: u8, src: u32, dst: u32, size_bytes: u8) {
        self.dma_events.push((channel, src, dst, size_bytes));
    }

    fn on_watchdog_reset(&mut self) {
        self.watchdog_resets += 1;
    }

    fn on_swi(&mut self, swi_num: u8) -> Option<u32> {
        self.swi_calls.push(swi_num);
        self.swi_intercept
    }
}

fn new_cpu_at(pc: u32) -> CpuTlcs900h {
    let mut cpu = CpuTlcs900h::new();
    cpu.reset_to(pc);
    cpu.set_xsp(0x0000_6C00);
    cpu
}

// ============================================================================
// 1. Register Banks, Partial Lanes & Extended Register Codes
// ============================================================================

#[test]
fn register_banks_rfp_and_extended_codes() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);

    // Program:
    // LD XWA, #0x11223344   (40 44 33 22 11)
    // LD XIX, #0x00201000   (44 00 10 20 00)
    // INCF                  (0C)  -> bank 1
    // LD XWA, #0xAABBCCDD   (40 DD CC BB AA)
    // LDF 3                 (17 03) -> bank 3
    // LD WA, #0x5566        (30 66 55)
    // DECF                  (0D)  -> bank 2
    // Extended byte reg: 0xC7 0x00 (RA0 = low byte of XWA0 = 0x44) -> LD B, RA0 (8A)
    // Extended long reg: 0xE7 0xD0 (XWA' = prev bank = bank 1 = 0xAABBCCDD) -> LD XHL, XWA' (8B)
    // Extended byte reg: 0xC7 0xF1 (IXH = byte 1 of XIX = 0x10) -> LD C, IXH (8B)
    bus.load(
        0x1000,
        &[
            0x40, 0x44, 0x33, 0x22, 0x11, // LD XWA, #0x11223344 (bank 0)
            0x44, 0x00, 0x10, 0x20, 0x00, // LD XIX, #0x00201000
            0x0C, // INCF -> bank 1
            0x40, 0xDD, 0xCC, 0xBB, 0xAA, // LD XWA, #0xAABBCCDD (bank 1)
            0x17, 0x03, // LDF 3 -> bank 3
            0x30, 0x66, 0x55, // LD WA, #0x5566 (bank 3)
            0x0D, // DECF -> bank 2
            0xC7, 0x00, 0x8A, // LD B, RA0 (bank 0 A = 0x44)
            0xE7, 0xD0, 0x8B, // LD XHL, XWA' (prev bank = bank 1 = 0xAABBCCDD)
            0xC7, 0xF1, 0x8B, // LD C, IXH (0x10)
        ],
    );

    for _ in 0..10 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.rfp(), 2);
    assert_eq!(cpu.regs.banks[0][0], 0x1122_3344);
    assert_eq!(cpu.regs.banks[1][0], 0xAABB_CCDD);
    assert_eq!(cpu.regs.banks[3][0], 0x0000_5566);
    // XIX persisted across bank switches
    assert_eq!(cpu.xix(), 0x0020_1000);
    // Bank 2 B = 0x44, C = 0x10 => BC = 0x4410
    assert_eq!(cpu.bc(), 0x4410);
    // Bank 2 XHL received XWA' (bank 1)
    assert_eq!(cpu.xhl(), 0xAABB_CCDD);

    // Check W/A byte lanes on bank 3
    cpu.set_rfp(3);
    assert_eq!(cpu.w(), 0x55);
    assert_eq!(cpu.a(), 0x66);
    cpu.set_w(0x99);
    assert_eq!(cpu.wa(), 0x9966);
}

// ============================================================================
// 2. All Addressing Modes (Direct, Indirect, Indexed, Pre-Dec, Post-Inc, LDA)
// ============================================================================

#[test]
fn all_addressing_modes_and_lda() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);

    // Seed memory across 24-bit space
    bus.write8(0x0000_0040, 0x7A);
    bus.write16(0x0000_3000, 0xCAFE);
    bus.write32(0x0020_0100, 0xDEAD_BEEF);
    bus.write16(0x0000_4010, 0x1234);
    bus.write16(0x0000_400E, 0x5678);
    bus.write8(0x0000_5005, 0xAB);
    bus.write8(0x0000_5100, 0xCD);

    cpu.set_xix(0x0000_4010);
    cpu.set_xiy(0x0000_5000);
    cpu.set_xiz(0x0000_5000);
    cpu.set_bc(0x0100);

    bus.load(
        0x1000,
        &[
            // 1. Direct (n8): LD W, ($40) -> C0 40 20
            0xC0, 0x40, 0x20, // 2. Direct (n16): LD DE, ($3000) -> D1 00 30 22
            0xD1, 0x00, 0x30, 0x22,
            // 3. Direct (n24): LD XHL, ($200100) -> E2 00 01 20 23
            0xE2, 0x00, 0x01, 0x20, 0x23,
            // 4. Indexed (XIX - 2) [d8 = -2 = 0xFE]: LD WA, (XIX-2) -> 9C FE 20
            0x9C, 0xFE, 0x20,
            // 5. Reload A = 0x05, then Extended (r32 + r8): LD D, (XIY + A) -> C3 03 F4 E0 24
            0x21, 0x05, 0xC3, 0x03, 0xF4, 0xE0, 0x24,
            // 6. Extended (r32 + r16): LD E, (XIZ + BC) -> C3 07 F8 E4 25
            0xC3, 0x07, 0xF8, 0xE4, 0x25,
            // 7. Post-increment (XIX+) step 2: LD BC, (XIX+) -> D5 F1 21 (F0 | 1 => step 2)
            0xD5, 0xF1, 0x21,
            // 8. Pre-decrement (-XIX) step 2: LD WA, (-XIX) -> D4 F1 20
            0xD4, 0xF1, 0x20,
            // 9. Extended (XIX + d16 = +0x0200): LDA XWA, (XIX + $0200) -> F3 F1 00 02 30
            0xF3, 0xF1, 0x00, 0x02, 0x30, // 10. LDX ($42), #$9E -> F7 00 42 00 9E 00
            0xF7, 0x00, 0x42, 0x00, 0x9E, 0x00,
        ],
    );

    cpu.step(&mut bus);
    assert_eq!(cpu.w(), 0x7A);
    cpu.step(&mut bus);
    assert_eq!(cpu.de(), 0xCAFE);
    cpu.step(&mut bus);
    assert_eq!(cpu.xhl(), 0xDEAD_BEEF);
    cpu.step(&mut bus);
    assert_eq!(cpu.wa(), 0x5678);
    cpu.step(&mut bus); // LD A, 5
    cpu.step(&mut bus); // LD D, (XIY + A)
    assert_eq!(cpu.read_reg8(reg_code::D), 0xAB);
    cpu.step(&mut bus);
    assert_eq!(cpu.read_reg8(reg_code::E), 0xCD);
    cpu.step(&mut bus);
    assert_eq!(cpu.bc(), 0x1234);
    assert_eq!(cpu.xix(), 0x0000_4012);
    cpu.step(&mut bus);
    assert_eq!(cpu.wa(), 0x1234);
    assert_eq!(cpu.xix(), 0x0000_4010);
    cpu.step(&mut bus);
    assert_eq!(cpu.xwa(), 0x0000_4210);
    cpu.step(&mut bus);
    assert_eq!(bus.read8(0x42), 0x9E);
}

// ============================================================================
// 3. 8/16/32-Bit ALU, Exact Flags, INC/DEC Rules, NEG/CPL/DAA/EXT/PAA/MIRR/BS1
// ============================================================================

#[test]
fn alu_8_16_32_flags_and_inc_dec_quirks() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);

    bus.load(
        0x1000,
        &[
            // LD A, #0x7F; ADD A, #0x01 -> 0x80 (S=1, Z=0, H=1, V=1, N=0, C=0)
            0x21, 0x7F, 0xC9, 0xC8, 0x01,
            // SCF; ADC A, #0x80 -> 0x80 + 0x80 + 1 = 0x01 (S=0, Z=0, H=0, V=1, N=0, C=1)
            0x11, 0xC9, 0xC9, 0x80,
            // SUB A, #0x02 -> 0xFF (S=1, Z=0, H=1, V=0, N=1, C=1)
            0xC9, 0xCA, 0x02,
            // INC #8, A (op2 = 0x60 -> step 8): 0xFF + 8 = 0x07, preserves C=1!
            0xC9, 0x60, // LD WA, #0xFFFF; INC #1, WA -> 0x0000, MUST NOT CHANGE FLAGS!
            0x30, 0xFF, 0xFF, 0xD8, 0x61,
            // LD XWA, #0x7FFF_FFFF; ADD XWA, #1 -> 0x8000_0000 (S=1, V=1, C=0)
            0x40, 0xFF, 0xFF, 0xFF, 0x7F, 0xE8, 0xC8, 0x01, 0x00, 0x00, 0x00,
            // AND A, #0x0F -> sets H=1, N=0, C=0, V=parity
            0xC9, 0xCC, 0x0F,
        ],
    );

    cpu.step(&mut bus); // LD A, 0x7F
    cpu.step(&mut bus); // ADD A, 1
    assert_eq!(cpu.a(), 0x80);
    assert_eq!(cpu.flags(), flags::S | flags::H | flags::V);

    cpu.step(&mut bus); // SCF
    cpu.step(&mut bus); // ADC A, 0x80
    assert_eq!(cpu.a(), 0x01);
    assert_eq!(cpu.flags(), flags::V | flags::C);

    cpu.step(&mut bus); // SUB A, 2
    assert_eq!(cpu.a(), 0xFF);
    assert_eq!(cpu.flags(), flags::S | flags::H | flags::N | flags::C);

    cpu.step(&mut bus); // INC #8, A
    assert_eq!(cpu.a(), 0x07);
    assert_ne!(cpu.flags() & flags::C, 0); // C preserved
    assert_eq!(cpu.flags() & flags::N, 0);
    let flags_before_16bit_inc = cpu.flags();

    cpu.step(&mut bus); // LD WA, 0xFFFF
    cpu.step(&mut bus); // INC #1, WA
    assert_eq!(cpu.wa(), 0x0000);
    assert_eq!(cpu.flags(), flags_before_16bit_inc); // 16-bit reg INC leaves flags untouched

    cpu.step(&mut bus); // LD XWA, 0x7FFFFFFF
    cpu.step(&mut bus); // ADD XWA, 1
    assert_eq!(cpu.xwa(), 0x8000_0000);
    assert_ne!(cpu.flags() & flags::S, 0);
    assert_ne!(cpu.flags() & flags::V, 0);
    assert_eq!(cpu.flags() & flags::C, 0);

    cpu.step(&mut bus); // AND A, 0x0F -> 0x00
    assert_eq!(cpu.a(), 0x00);
    assert_eq!(cpu.flags(), flags::Z | flags::H | flags::V);
}

#[test]
fn unary_daa_ext_paa_mirr_bs1_and_flag_ops() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);

    bus.load(
        0x1000,
        &[
            // BCD add: 0x28 + 0x35 = 0x5D -> DAA -> 0x63
            0x21, 0x28, 0xC9, 0xC8, 0x35, 0xC9, 0x10, // DAA A
            // NEG A -> 0x9D
            0xC9, 0x07, // CPL A -> 0x62
            0xC9, 0x06, // EXTS WA (0x62 -> 0x0062), then LD A, #0xFE; EXTS WA -> 0xFFFE
            0x21, 0xFE, 0xD8, 0x13, // EXTS WA
            // EXTS XWA -> 0xFFFF_FFFE
            0xE8, 0x13, // EXTZ XWA -> 0x0000_FFFE
            0xE8, 0x12, // PAA WA on odd value 0x1003 -> 0x1004
            0x30, 0x03, 0x10, 0xD8, 0x14,
            // MIRR WA on 0xB001 (1011_0000_0000_0001) -> 0x800D (1000_0000_0000_1101)
            0x30, 0x01, 0xB0, 0xD8, 0x16,
            // BS1F A, BC on 0x0040 -> A=6, V=0; BS1B A, BC on 0x0040 -> A=6, V=0
            0x31, 0x40, 0x00, 0xD9, 0x0E, 0xD9, 0x0F,
            // BS1F A, DE on 0x0000 -> V=1, A unchanged (6)
            0x32, 0x00, 0x00, 0xDA, 0x0E, // EX F, F' + ZCF + CCF + RCF + SCF
            0x16, 0x11, 0x12, 0x10,
        ],
    );

    // DAA
    for _ in 0..3 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.a(), 0x63);
    assert_eq!(cpu.flags() & flags::C, 0);

    cpu.step(&mut bus); // NEG A
    assert_eq!(cpu.a(), 0x9D);
    cpu.step(&mut bus); // CPL A
    assert_eq!(cpu.a(), 0x62);
    cpu.step(&mut bus); // LD A, 0xFE
    cpu.step(&mut bus); // EXTS WA
    assert_eq!(cpu.wa(), 0xFFFE);
    cpu.step(&mut bus); // EXTS XWA
    assert_eq!(cpu.xwa(), 0xFFFF_FFFE);
    cpu.step(&mut bus); // EXTZ XWA
    assert_eq!(cpu.xwa(), 0x0000_FFFE);

    cpu.step(&mut bus); // LD WA, 0x1003
    cpu.step(&mut bus); // PAA WA
    assert_eq!(cpu.wa(), 0x1004);

    cpu.step(&mut bus); // LD WA, 0xB001
    cpu.step(&mut bus); // MIRR WA
    assert_eq!(cpu.wa(), 0x800D);

    cpu.step(&mut bus); // LD BC, 0x0040
    cpu.step(&mut bus); // BS1F A, BC
    assert_eq!(cpu.a(), 6);
    assert_eq!(cpu.flags() & flags::V, 0);
    cpu.step(&mut bus); // BS1B A, BC
    assert_eq!(cpu.a(), 6);
    assert_eq!(cpu.flags() & flags::V, 0);

    cpu.step(&mut bus); // LD DE, 0
    cpu.step(&mut bus); // BS1F A, DE
    assert_eq!(cpu.a(), 6);
    assert_ne!(cpu.flags() & flags::V, 0);

    cpu.step(&mut bus); // EX F, F'
    assert_ne!(cpu.f_alt & flags::V, 0);
    cpu.step(&mut bus); // SCF
    assert_ne!(cpu.flags() & flags::C, 0);
    cpu.step(&mut bus); // CCF
    assert_eq!(cpu.flags() & flags::C, 0);
    cpu.step(&mut bus); // RCF
    assert_eq!(cpu.flags() & flags::C, 0);
}

// ============================================================================
// 4. MUL / MULS / DIV / DIVS / MULA / MINC / MDEC
// ============================================================================

#[test]
fn mul_muls_div_divs_mula_and_minc_mdec() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);

    // MULA inputs at (XDE) = -100, (XHL) = 25
    bus.write16(0x2000, (-100i16) as u16);
    bus.write16(0x2100, 25u16);
    cpu.set_xde(0x2000);
    cpu.set_xhl(0x2100);

    bus.load(
        0x1000,
        &[
            // MUL WA, #13 (200 * 13 = 2600 = 0x0A28)
            0x21,
            200,
            0xD8,
            0x08,
            13,
            // MULS BC, #-5 (-10 * -5 = +50)
            0x23,
            (-10i8) as u8,
            0xD9,
            0x09,
            (-5i8) as u8,
            // DIV WA, #100 (2600 / 100 = q:26, r:0 -> 0x001A)
            0xD8,
            0x0A,
            100,
            // DIV WA, #0 -> overflow V=1, WA unchanged
            0xD8,
            0x0A,
            0,
            // DIVS XBC, #10 (-1003 / 10 = q:-100, r:-3)
            0x41,
            (-1003i32) as u32 as u8,
            ((-1003i32) as u32 >> 8) as u8,
            ((-1003i32) as u32 >> 16) as u8,
            ((-1003i32) as u32 >> 24) as u8,
            0xE9,
            0x0B,
            10,
            0,
            // MULA XWA (acc = 10000 + (-100 * 25) = 7500; XHL becomes 0x20FE)
            0x40,
            0x10,
            0x27,
            0x00,
            0x00, // LD XWA, #10000
            0xE8,
            0x19, // MULA XWA
            // MINC2 #16 (imm = 14 = 0x000E) on IX = 0x300E -> wraps to 0x3000
            0x34,
            0x0E,
            0x30,
            0xDC,
            0x39,
            0x0E,
            0x00,
            // MDEC2 #16 (imm = 14 = 0x000E) on IX = 0x3000 -> wraps back to 0x300E
            0xDC,
            0x3D,
            0x0E,
            0x00,
            // MINC4 #16 (imm = 12 = 0x000C) on IY = 0x400C -> 0x4000
            0x35,
            0x0C,
            0x40,
            0xDD,
            0x3A,
            0x0C,
            0x00,
            // MDEC4 #16 (imm = 12 = 0x000C) on IY = 0x4000 -> 0x400C
            0xDD,
            0x3E,
            0x0C,
            0x00,
        ],
    );

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.wa(), 2600);

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.bc(), 50);

    cpu.step(&mut bus);
    assert_eq!(cpu.wa(), 0x001A);
    assert_eq!(cpu.flags() & flags::V, 0);

    cpu.step(&mut bus); // div by 0
    assert_eq!(cpu.wa(), 0x001A);
    assert_ne!(cpu.flags() & flags::V, 0);

    cpu.step(&mut bus); // LD XBC, -1003
    cpu.step(&mut bus); // DIVS XBC, 10
    assert_eq!(cpu.flags() & flags::V, 0);
    assert_eq!((cpu.xbc() & 0xFFFF) as u16 as i16, -100);
    assert_eq!(((cpu.xbc() >> 16) as u16) as i16, -3);

    cpu.step(&mut bus); // LD XWA, 10000
    cpu.step(&mut bus); // MULA XWA
    assert_eq!(cpu.xwa(), 7500);
    assert_eq!(cpu.xhl(), 0x20FE);

    cpu.step(&mut bus); // LD IX, 0x300E
    cpu.step(&mut bus); // MINC2
    assert_eq!(cpu.xix() as u16, 0x3000);
    cpu.step(&mut bus); // MDEC2
    assert_eq!(cpu.xix() as u16, 0x300E);

    cpu.step(&mut bus); // LD IY, 0x400C
    cpu.step(&mut bus); // MINC4
    assert_eq!(cpu.xiy() as u16, 0x4000);
    cpu.step(&mut bus); // MDEC4
    assert_eq!(cpu.xiy() as u16, 0x400C);
}

// ============================================================================
// 5. Shifts, Rotates, Bit Ops, Carry-Bit Ops, RLD/RRD, SCC
// ============================================================================

#[test]
fn shifts_rotates_bit_ops_and_scc() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);
    bus.write8(0x2000, 0x34);
    cpu.set_xhl(0x2000);

    bus.load(
        0x1000,
        &[
            // LD A, #0x81; RLC #1, A -> 0x03, C=1
            0x21, 0x81, 0xC9, 0xE8, 0x01,
            // SRA #2, B on B=0x80 (-128) -> 0xE0 (-32), C=0
            0x22, 0x80, 0xCA, 0xED, 0x02, // SRL #4, C on C=0xF0 -> 0x0F, C=0
            0x23, 0xF0, 0xCB, 0xEF, 0x04,
            // BIT #3, C (0x0F bit 3 = 1 -> Z=0); RES #3, C -> 0x07; SET #7, C -> 0x87; CHG #0, C -> 0x86; TSET #4, C -> Z=1, C=0x96
            0xCB, 0x33, 0x03, 0xCB, 0x30, 0x03, 0xCB, 0x31, 0x07, 0xCB, 0x32, 0x00, 0xCB, 0x34,
            0x04,
            // Memory bit ops on (XHL) = 0x34: SET #0, (XHL) -> 0x35; CHG #2, (XHL) -> 0x31; BIT #0, (XHL) -> Z=0
            0xB3, 0xB8, 0xB3, 0xC2, 0xB3, 0xC8,
            // SCC NZ, W -> W = 1 (since Z=0); SCC Z, D -> D = 0
            0xC8, 0x7E, 0xCC, 0x76,
            // RLD A, (XHL) with A=0x12, (XHL)=0x31 -> A=0x13, (XHL)=0x12
            0x21, 0x12, 0x83, 0x06,
            // LDCF #1, (XHL) (0x12 bit 1 = 1 -> C=1); STCF #7, (XHL) -> 0x92
            0xB3, 0x99, 0xB3, 0xA7,
        ],
    );

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.a(), 0x03);
    assert_ne!(cpu.flags() & flags::C, 0);

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.read_reg8(reg_code::B), 0xE0);

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.read_reg8(reg_code::C), 0x0F);

    cpu.step(&mut bus); // BIT 3
    assert_eq!(cpu.flags() & flags::Z, 0);
    cpu.step(&mut bus); // RES 3
    assert_eq!(cpu.read_reg8(reg_code::C), 0x07);
    cpu.step(&mut bus); // SET 7
    assert_eq!(cpu.read_reg8(reg_code::C), 0x87);
    cpu.step(&mut bus); // CHG 0
    assert_eq!(cpu.read_reg8(reg_code::C), 0x86);
    cpu.step(&mut bus); // TSET 4
    assert_ne!(cpu.flags() & flags::Z, 0);
    assert_eq!(cpu.read_reg8(reg_code::C), 0x96);

    cpu.step(&mut bus); // SET 0, (XHL)
    cpu.step(&mut bus); // CHG 2, (XHL)
    cpu.step(&mut bus); // BIT 0, (XHL)
    assert_eq!(bus.read8(0x2000), 0x31);
    assert_eq!(cpu.flags() & flags::Z, 0);

    cpu.step(&mut bus); // SCC NZ, W
    cpu.step(&mut bus); // SCC Z, D
    assert_eq!(cpu.w(), 1);
    assert_eq!(cpu.read_reg8(reg_code::D), 0);

    cpu.step(&mut bus); // LD A, 0x12
    cpu.step(&mut bus); // RLD A, (XHL)
    assert_eq!(cpu.a(), 0x13);
    assert_eq!(bus.read8(0x2000), 0x12);

    cpu.step(&mut bus); // LDCF 1, (XHL)
    assert_ne!(cpu.flags() & flags::C, 0);
    cpu.step(&mut bus); // STCF 7, (XHL)
    assert_eq!(bus.read8(0x2000), 0x92);
}

// ============================================================================
// 6. Block Ops (LDIR / CPIR), DJNZ, CALL/RET/RETD/RETI, LINK/UNLK, SWI
// ============================================================================

#[test]
fn ldir_cpir_and_djnz() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);

    bus.load(0x2000, &[0x11, 0x22, 0x33, 0x44, 0x55]);
    cpu.set_xhl(0x2000);
    cpu.set_xde(0x2100);
    cpu.set_bc(5);

    // LDIR (0x83 0x11)
    bus.load(0x1000, &[0x83, 0x11]);
    for _ in 0..5 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.pc(), 0x1002);
    assert_eq!(cpu.bc(), 0);
    assert_eq!(cpu.flags() & flags::V, 0);
    assert_eq!(&bus.low[0x2100..0x2105], &[0x11, 0x22, 0x33, 0x44, 0x55]);

    // CPIR (0x83 0x15): search for 0x33 in 0x2100..0x2105
    cpu.set_xhl(0x2100);
    cpu.set_bc(5);
    cpu.set_a(0x33);
    bus.load(0x1002, &[0x83, 0x15]);
    for _ in 0..3 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.pc(), 0x1004);
    assert_ne!(cpu.flags() & flags::Z, 0);
    assert_eq!(cpu.bc(), 2);
    assert_eq!(cpu.xhl(), 0x2103);

    // DJNZ loop: sum 1..=4 into A using B as counter
    // 1010: LD A, #0        (21 00)
    // 1012: LD B, #4        (22 04)
    // 1014: ADD A, B        (CA 81)  <- prefix B (0xCA), op2 = ADD A, B (0x81)
    // 1016: DJNZ B, -5      (CA 1C FB) -> targets 1014
    bus.load(
        0x1010,
        &[0x21, 0x00, 0x22, 0x04, 0xCA, 0x81, 0xCA, 0x1C, 0xFB],
    );
    cpu.set_pc(0x1010);
    let mut guard = 0;
    while cpu.pc() != 0x1019 && guard < 32 {
        cpu.step(&mut bus);
        guard += 1;
    }
    assert_eq!(cpu.pc(), 0x1019);
    assert_eq!(cpu.a(), 10);
    assert_eq!(cpu.read_reg8(reg_code::B), 0);
}

#[test]
fn call_ret_retd_link_unlk_and_swi_reti() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);
    cpu.set_xsp(0x6000);
    cpu.set_xix(0x1111_2222);

    // Main at 0x1000:
    // 1000: PUSHW #$ABCD    (0B CD AB) -> XSP = 0x5FFE
    // 1003: CALL $1100      (1C 00 11) -> pushes 0x1006, XSP = 0x5FFA
    // 1006: SWI 1           (F9)       -> pushes PC=0x1007 & SR, jumps to vec 1 (0x1200)
    // 1007: NOP             (00)
    bus.load(0x1000, &[0x0B, 0xCD, 0xAB, 0x1C, 0x00, 0x11, 0xF9, 0x00]);

    // Sub at 0x1100:
    // 1100: LINK XIX, #-8   (EC 0C F8 FF) -> pushes XIX, XIX=XSP, XSP-=8
    // 1104: UNLK XIX        (EC 0D)       -> XSP=XIX, pops XIX
    // 1106: RETD #2         (0F 02 00)    -> pops PC=0x1006, XSP += 2 -> back to 0x6000!
    bus.load(
        0x1100,
        &[0xEC, 0x0C, 0xF8, 0xFF, 0xEC, 0x0D, 0x0F, 0x02, 0x00],
    );

    // SWI 1 handler at 0x1200:
    // 1200: LD A, #$5A      (21 5A)
    // 1202: RETI            (07)
    bus.set_vector(1, 0x1200);
    bus.load(0x1200, &[0x21, 0x5A, 0x07]);

    cpu.step(&mut bus); // PUSHW
    assert_eq!(cpu.xsp(), 0x5FFE);
    cpu.step(&mut bus); // CALL 0x1100
    assert_eq!(cpu.pc(), 0x1100);
    assert_eq!(cpu.xsp(), 0x5FFA);
    cpu.step(&mut bus); // LINK XIX, -8
    assert_eq!(cpu.xix(), 0x5FF6);
    assert_eq!(cpu.xsp(), 0x5FEE);
    cpu.step(&mut bus); // UNLK XIX
    assert_eq!(cpu.xix(), 0x1111_2222);
    assert_eq!(cpu.xsp(), 0x5FFA);
    cpu.step(&mut bus); // RETD #2
    assert_eq!(cpu.pc(), 0x1006);
    assert_eq!(cpu.xsp(), 0x6000);

    // SWI 1
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x1200);
    assert_eq!(cpu.xsp(), 0x5FFA); // 6 bytes pushed (4B PC + 2B SR)
    assert_eq!(cpu.intnest, 1);
    assert_eq!(bus.irq_acks, vec![(1, 7)]);

    cpu.step(&mut bus); // LD A, 0x5A
    cpu.step(&mut bus); // RETI
    assert_eq!(cpu.pc(), 0x1007);
    assert_eq!(cpu.xsp(), 0x6000);
    assert_eq!(cpu.intnest, 0);
    assert_eq!(cpu.a(), 0x5A);

    // Test HLE SWI interception hook
    bus.swi_intercept = Some(20);
    cpu.set_pc(0x1006);
    let cyc = cpu.step(&mut bus);
    assert_eq!(cyc, 20);
    assert_eq!(cpu.pc(), 0x1007); // Did not branch; HLE handled it
}

// ============================================================================
// 7. 4-Channel MicroDMA (LDC + Multi-Channel HBlank Trigger + Terminal Count)
// ============================================================================

#[test]
fn micro_dma_four_channels_and_hblank_trigger() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);
    cpu.set_internal_sfr_decode(true);
    cpu.set_iff(0);

    // Source table for Ch0 (1-byte SrcInc -> 0x3000) and Ch1 (2-byte SrcInc -> 0x3002)
    bus.load(0x2000, &[0x10, 0x20, 0x30]);
    bus.load(0x2100, &[0xAA, 0xBB, 0xCC, 0xDD]);

    // Configure Ch0 via TLCS-900/H LDC instructions!
    // LD XWA, #0x2000; LDC DMAS0, XWA (E8 2E 00)
    // LD XBC, #0x3000; LDC DMAD0, XBC (E9 2E 10)
    // LD DE, #3;       LDC DMAC0, DE  (DA 2E 20)
    // LD A, #0x08;     LDC DMAM0, A   (C9 2E 22) -> 8-bit SrcInc
    // LD (DMA0V), #0x10 (INTT0)       (08 7C 10)
    bus.load(
        0x1000,
        &[
            0x40,
            0x00,
            0x20,
            0x00,
            0x00,
            0xE8,
            0x2E,
            cr::DMAS0,
            0x41,
            0x00,
            0x30,
            0x00,
            0x00,
            0xE9,
            0x2E,
            cr::DMAD0,
            0x32,
            0x03,
            0x00,
            0xDA,
            0x2E,
            cr::DMAC0,
            0x21,
            0x08,
            0xC9,
            0x2E,
            cr::DMAM0,
            0x08,
            sfr::DMA0V,
            IrqSource::Timer0.vector_code(),
        ],
    );
    for _ in 0..10 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.periph.micro_dma[0].dmas, 0x2000);
    assert_eq!(cpu.periph.micro_dma[0].dmad, 0x3000);
    assert_eq!(cpu.periph.micro_dma[0].dmac, 3);
    assert_eq!(cpu.periph.micro_dma[0].dmam, 0x08);
    assert_eq!(cpu.periph.micro_dma[0].start_vector, 0x10);

    // Also configure Ch1 on the SAME HBlank INTT0 trigger (16-bit SrcInc, count=2)
    cpu.periph.micro_dma[1].dmas = 0x2100;
    cpu.periph.micro_dma[1].dmad = 0x3002;
    cpu.periph.micro_dma[1].dmac = 2;
    cpu.periph.micro_dma[1].dmam = 0x09; // 16-bit SrcInc
    cpu.periph.micro_dma[1].start_vector = IrqSource::Timer0.vector_code();

    // Configure Timer 0 on TI0 external (HBlank) with TREG0 = 1, priority = 6
    cpu.periph.write_sfr(sfr::T01MOD, 0x00); // T0CLK = TI0
    cpu.periph.write_sfr(sfr::TREG0, 1);
    cpu.periph.write_sfr(sfr::TRUN, 0x01); // T0RUN
    cpu.periph.intc.set_priority(IrqSource::Timer0, 6);

    // HBlank 1: Ch0 writes 0x10 -> 0x3000, Ch1 writes 0xBBAA -> 0x3002
    assert!(cpu.pulse_hblank(&mut bus) > 0);
    assert_eq!(bus.read8(0x3000), 0x10);
    assert_eq!(bus.read16(0x3002), 0xBBAA);
    assert_eq!(cpu.periph.micro_dma[0].dmac, 2);
    assert_eq!(cpu.periph.micro_dma[1].dmac, 1);
    assert!(!cpu.periph.intc.is_pending(IrqSource::Timer0)); // Consumed by MicroDMA

    // HBlank 2: Ch0 writes 0x20, Ch1 writes 0xDDCC and completes (INTTC1 pending, DMA1V cleared!)
    assert!(cpu.pulse_hblank(&mut bus) > 0);
    assert_eq!(bus.read8(0x3000), 0x20);
    assert_eq!(bus.read16(0x3002), 0xDDCC);
    assert_eq!(cpu.periph.micro_dma[1].dmac, 0);
    assert_eq!(cpu.periph.micro_dma[1].start_vector, 0);
    assert!(cpu.periph.intc.is_pending(IrqSource::Dma1End));

    // HBlank 3: Ch0 writes 0x30 and completes (INTTC0 pending!)
    assert!(cpu.pulse_hblank(&mut bus) > 0);
    assert_eq!(bus.read8(0x3000), 0x30);
    assert_eq!(cpu.periph.micro_dma[0].dmac, 0);
    assert!(cpu.periph.intc.is_pending(IrqSource::Dma0End));

    // Test 32-bit DestInc + Counter mode on Ch2 & Ch3
    bus.write32(0x2200, 0x1234_5678);
    cpu.periph.micro_dma[2].dmas = 0x2200;
    cpu.periph.micro_dma[2].dmad = 0x3100;
    cpu.periph.micro_dma[2].dmac = 1;
    cpu.periph.micro_dma[2].dmam = 0x02; // 32-bit DestInc
    cpu.periph.micro_dma[2].start_vector = IrqSource::Int4.vector_code();

    cpu.periph.micro_dma[3].dmac = 1;
    cpu.periph.micro_dma[3].dmam = 0x14; // Counter mode
    cpu.periph.micro_dma[3].start_vector = IrqSource::Int4.vector_code();

    cpu.periph.intc.set_priority(IrqSource::Int4, 5);
    cpu.request_irq(IrqSource::Int4);
    assert!(cpu.service_micro_dma(&mut bus) > 0);
    assert_eq!(bus.read32(0x3100), 0x1234_5678);
    assert_eq!(cpu.periph.micro_dma[2].dmad, 0x3104);
    assert!(cpu.periph.intc.is_pending(IrqSource::Dma2End));
    assert!(cpu.periph.intc.is_pending(IrqSource::Dma3End));
}

// ============================================================================
// 8. 8-Bit Cascade/16-Bit Timers, 16-Bit Timers T4/T5, Watchdog, INTC & Clock Gear
// ============================================================================

#[test]
fn timers_8bit_cascade_and_16bit_timers() {
    let mut cpu = new_cpu_at(0x1000);

    // 8-bit cascade: T0 clocked by ΦT1 (/16), TREG0 = 2; T1 clocked by TO0TRG (cascade), TREG1 = 3
    cpu.periph.write_sfr(sfr::TREG0, 2);
    cpu.periph.write_sfr(sfr::TREG1, 3);
    cpu.periph.write_sfr(sfr::T01MOD, 0x01); // T0=ΦT1, T1=TO0TRG, dual 8-bit
    cpu.periph.write_sfr(sfr::TRUN, 0x83); // PRRUN | T0RUN | T1RUN

    // 2 * 16 = 32 clocks -> T0 fires once, T1 counter becomes 1
    cpu.periph.tick(32);
    assert!(cpu.periph.intc.is_pending(IrqSource::Timer0));
    assert!(!cpu.periph.intc.is_pending(IrqSource::Timer1));
    cpu.periph.intc.clear_pending(IrqSource::Timer0);

    // 4 * 16 = 64 more clocks -> T0 fires twice more -> T1 reaches 3 and fires!
    cpu.periph.tick(64);
    assert!(cpu.periph.intc.is_pending(IrqSource::Timer1));

    // 16-bit Timer 4: clocked by ΦT1 (/16), TREG4A = 4, TREG4B = 6, CLE4 = 1
    cpu.periph.write_sfr(sfr::TREG4L, 4);
    cpu.periph.write_sfr(sfr::TREG4H, 0);
    cpu.periph.write_sfr(sfr::TREG5L, 6);
    cpu.periph.write_sfr(sfr::TREG5H, 0);
    cpu.periph.write_sfr(sfr::T4MOD, 0x05); // ΦT1 + clear on TREG5 match
    cpu.periph.write_sfr(sfr::TRUN, 0x90); // PRRUN | T4RUN

    cpu.periph.tick(4 * 16);
    assert!(cpu.periph.intc.is_pending(IrqSource::Timer4A));
    assert!(!cpu.periph.intc.is_pending(IrqSource::Timer4B));
    cpu.periph.tick(2 * 16);
    assert!(cpu.periph.intc.is_pending(IrqSource::Timer4B));
    assert_eq!(cpu.periph.timers16.counter[0], 0); // Cleared by CLE4!
}

#[test]
fn prioritized_irq_iff_masking_halt_watchdog_and_clock_gear() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);

    bus.set_vector(IrqSource::Int4.vector_code(), 0x2000); // VBlank
    bus.set_vector(IrqSource::Int5.vector_code(), 0x2100); // Z80
    bus.set_vector(IrqSource::Nmi.vector_code(), 0x2200);
    bus.load(0x1000, &[0x05, 0x00]); // HALT; NOP
    bus.load(0x2000, &[0x07]); // RETI
    bus.load(0x2100, &[0x07]); // RETI
    bus.load(0x2200, &[0x07]); // RETI

    // Execute HALT
    cpu.step(&mut bus);
    assert!(cpu.halted);
    assert_eq!(bus.halted_count, 1);

    // Priority: INT4 = 2, INT5 = 5; currently IFF = 7 (DI) -> both masked!
    cpu.periph.intc.set_priority(IrqSource::Int4, 2);
    cpu.periph.intc.set_priority(IrqSource::Int5, 5);
    cpu.request_irq(IrqSource::Int4);
    cpu.request_irq(IrqSource::Int5);
    cpu.step(&mut bus);
    assert!(cpu.halted); // Still halted under DI

    // Lower IFF to 2 -> INT5 (level 5) wins over INT4 (level 2), sets IFF = 6!
    cpu.set_iff(2);
    cpu.step(&mut bus);
    assert!(!cpu.halted);
    assert_eq!(cpu.pc(), 0x2100);
    assert_eq!(cpu.iff(), 6);
    assert!(cpu.periph.intc.is_pending(IrqSource::Int4)); // Still waiting

    // RETI restores IFF = 2 -> next step dispatches INT4 (level 2), sets IFF = 3!
    cpu.step(&mut bus); // RETI
    assert_eq!(cpu.iff(), 2);
    cpu.step(&mut bus); // INT4 entry
    assert_eq!(cpu.pc(), 0x2000);
    assert_eq!(cpu.iff(), 3);
    cpu.step(&mut bus); // RETI
    assert_eq!(cpu.pc(), 0x1001);

    // NMI bypasses DI (IFF = 7)
    cpu.set_iff(7);
    cpu.request_nmi();
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x2200);
    cpu.step(&mut bus); // RETI

    // Clock gear /1 -> /8 scales NOP cycles from 2 to 16
    cpu.set_clock_gear(ClockGear::Div1);
    bus.load(0x1001, &[0x00, 0x00]);
    assert_eq!(cpu.step(&mut bus), 2);
    cpu.set_clock_gear(ClockGear::Div8);
    assert_eq!(cpu.step(&mut bus), 16);

    // Watchdog clear (0x4E), disable (0xB1), and reset trigger (RESCR=1)
    cpu.set_clock_gear(ClockGear::Div1);
    cpu.periph.write_sfr(sfr::WDMOD, 0x84); // WDTE=1, 2^15 period, RESCR=1
    assert!(!cpu.periph.tick(30_000));
    cpu.periph.write_sfr(sfr::WDCR, 0x4E); // Clear counter!
    assert_eq!(cpu.periph.wdt.counter, 0);
    assert!(cpu.periph.tick(32_768)); // Triggers reset!
    cpu.periph.write_sfr(sfr::WDCR, 0xB1); // Disable!
    assert_eq!(cpu.periph.wdt.wdmod & 0x80, 0);
}

// ============================================================================
// 9. Disassembler & Deterministic Serde Snapshot Round-Trip
// ============================================================================

#[test]
fn disassembler_coverage_and_formatting() {
    let mut bus = TestBus::new();
    bus.load(
        0x2000,
        &[
            0x00, // NOP
            0x06,
            0x07, // DI
            0x06,
            0x02, // EI 2
            0x17,
            0x01, // LDF 1
            0x40,
            0x78,
            0x56,
            0x34,
            0x12, // LD XWA, #$12345678
            0xE8,
            0x2E,
            cr::DMAS0, // LDC DMAS0, XWA
            0x83,
            0x11, // LDIR
            0xF3,
            0xF1,
            0x10,
            0x00,
            0x30, // LDA XWA, (XIX+$0010)
            0xB0,
            0xFE, // RET NZ
            0xF9, // SWI 1
        ],
    );

    let expected = [
        ("NOP", 1u8),
        ("DI", 2),
        ("EI 2", 2),
        ("LDF 1", 2),
        ("LD XWA, #$12345678", 5),
        ("LDC DMAS0, XWA", 3),
        ("LDIR", 2),
        ("LDA XWA, (XIX+$0010)", 5),
        ("RET NZ", 2),
        ("SWI 1", 1),
    ];

    let mut pc = 0x2000u32;
    for (text, len) in expected {
        let insn = disassemble_at(&bus, pc);
        assert_eq!(insn.format_text(), text);
        assert_eq!(insn.len, len);
        pc += u32::from(len);
    }

    // Also verify disassemble_bytes directly on extended register & MULA/MINC
    let d1 = disassemble_bytes(0x3000, &[0xC7, 0x00, 0xC8, 0x42]);
    assert_eq!(d1.format_text(), "ADD RA0, #$42");
    assert_eq!(d1.len, 4);

    let d2 = disassemble_bytes(0x3004, &[0xE8, 0x19]);
    assert_eq!(d2.format_text(), "MULA XWA");
    assert_eq!(d2.len, 2);

    let d3 = disassemble_bytes(0x3006, &[0xDC, 0x39, 0x0E, 0x00]);
    assert_eq!(d3.format_text(), "MINC2 #$000E, IX");
    assert_eq!(d3.len, 4);
}

#[test]
fn condition_table_symmetry() {
    for cc in 0u8..16 {
        let c_pos = Condition::from_nibble(cc);
        let c_neg = Condition::from_nibble(cc ^ 8);
        for f in [
            0u8,
            flags::S,
            flags::Z,
            flags::V,
            flags::C,
            flags::S | flags::V,
            flags::Z | flags::C,
            flags::S | flags::Z | flags::V | flags::C,
        ] {
            assert_ne!(
                c_pos.eval(f),
                c_neg.eval(f),
                "condition {c_pos:?} vs {c_neg:?} on flags {f:#04X}"
            );
        }
    }
    assert_eq!(sr::RESET_VALUE, 0xF800);
    assert_eq!(Width::Long.bits(), 32);
}

#[cfg(feature = "serde")]
#[test]
fn serde_snapshot_deterministic_roundtrip() {
    let mut bus1 = TestBus::new();
    let mut bus2 = TestBus::new();
    let program = [
        0x40, 0x01, 0x00, 0x00, 0x00, // LD XWA, #1
        0x41, 0x02, 0x00, 0x00, 0x00, // LD XBC, #2
        0xE9, 0x80, // ADD XWA, XBC
        0xE8, 0x81, // ADD XBC, XWA
        0x68, 0xFA, // JR T, -6 (Fibonacci loop)
    ];
    bus1.load(0x1000, &program);
    bus2.load(0x1000, &program);

    let mut cpu1 = new_cpu_at(0x1000);
    cpu1.set_clock_gear(ClockGear::Div2);
    cpu1.periph.write_sfr(sfr::TREG0, 10);
    cpu1.periph.write_sfr(sfr::T01MOD, 0x01);
    cpu1.periph.write_sfr(sfr::TRUN, 0x81);

    // Run 10 steps, snapshot with postcard & JSON, restore into cpu2, run 20 more steps!
    for _ in 0..10 {
        cpu1.step(&mut bus1);
    }
    let snap = cpu1.snapshot();
    let bin1 = postcard::to_allocvec(&snap).expect("postcard serialize");
    let bin2 = postcard::to_allocvec(&snap).expect("postcard serialize deterministic");
    assert_eq!(bin1, bin2);

    let decoded_bin: Tlcs900hSnapshot = postcard::from_bytes(&bin1).expect("postcard deserialize");
    assert_eq!(decoded_bin, snap);

    let json = serde_json::to_string(&snap).expect("json serialize");
    let decoded_json: Tlcs900hSnapshot = serde_json::from_str(&json).expect("json deserialize");
    assert_eq!(decoded_json, snap);

    let mut cpu2 = CpuTlcs900h::new();
    cpu2.restore(&decoded_bin);

    for _ in 0..20 {
        let c1 = cpu1.step(&mut bus1);
        let c2 = cpu2.step(&mut bus2);
        assert_eq!(c1, c2);
    }
    assert_eq!(cpu1.snapshot(), cpu2.snapshot());
    assert_eq!(cpu1.xwa(), cpu2.xwa());
    assert_eq!(cpu1.xbc(), cpu2.xbc());
}

// ============================================================================
// 10. Extended Control Flow, Backward Word Block Ops, Mem ALU, & Peripheral Edge Cases
// ============================================================================

#[test]
fn branches_calls_ret_cc_and_reset_vector() {
    let mut bus = TestBus::new();
    bus.set_vector(0, 0x0020_0000);

    let mut cpu = CpuTlcs900h::new();
    cpu.reset(&mut bus);
    assert_eq!(cpu.pc(), 0x0020_0000);
    assert_eq!(cpu.sr(), sr::RESET_VALUE);
    cpu.set_xsp(0x6000);

    // At 0x200000:
    // 200000: CALR +0x0010 -> pushes 0x200003, jumps to 0x200013 (1E 10 00)
    // 200003: JP $200030   -> (1B 30 00 20)
    // 200013: SCF          -> (11)
    // 200014: RET NC       -> (B0 FF) not taken (C=1)
    // 200016: RET C        -> (B0 F7) taken! returns to 0x200003
    // 200030: JRL C, +4    -> (77 04 00) jumps to 0x200037
    // 200037: LD XHL, #$200050 (43 50 00 20 00)
    // 20003C: JP T, (XHL)  -> (B3 D8) jumps to 0x200050
    // 200050: NOP
    bus.load(0x20_0000, &[0x1E, 0x10, 0x00, 0x1B, 0x30, 0x00, 0x20]);
    bus.load(0x20_0013, &[0x11, 0xB0, 0xFF, 0xB0, 0xF7]);
    bus.load(0x20_0030, &[0x77, 0x04, 0x00]);
    bus.load(0x20_0037, &[0x43, 0x50, 0x00, 0x20, 0x00, 0xB3, 0xD8]);
    bus.load(0x20_0050, &[0x00]);

    cpu.step(&mut bus); // CALR
    assert_eq!(cpu.pc(), 0x20_0013);
    cpu.step(&mut bus); // SCF
    cpu.step(&mut bus); // RET NC (not taken)
    assert_eq!(cpu.pc(), 0x20_0016);
    cpu.step(&mut bus); // RET C (taken)
    assert_eq!(cpu.pc(), 0x20_0003);
    cpu.step(&mut bus); // JP #24
    assert_eq!(cpu.pc(), 0x20_0030);
    cpu.step(&mut bus); // JRL C, +4
    assert_eq!(cpu.pc(), 0x20_0037);
    cpu.step(&mut bus); // LD XHL
    cpu.step(&mut bus); // JP T, (XHL)
    assert_eq!(cpu.pc(), 0x20_0050);
}

#[test]
fn lddr_word_cpdr_word_mem_alu_and_ex() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);

    // 3 little-endian words at 0x2000..0x2006
    bus.write16(0x2000, 0x1111);
    bus.write16(0x2002, 0x2222);
    bus.write16(0x2004, 0x3333);
    cpu.set_xhl(0x2004);
    cpu.set_xde(0x2104);
    cpu.set_bc(3);

    // LDDRW (0x93 0x13) copies 3 words backward!
    bus.load(0x1000, &[0x93, 0x13]);
    for _ in 0..3 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.pc(), 0x1002);
    assert_eq!(bus.read16(0x2100), 0x1111);
    assert_eq!(bus.read16(0x2102), 0x2222);
    assert_eq!(bus.read16(0x2104), 0x3333);

    // CPDRW (0x93 0x17) searching backward for 0x2222
    cpu.set_xhl(0x2104);
    cpu.set_bc(3);
    cpu.set_wa(0x2222);
    bus.load(0x1002, &[0x93, 0x17]);
    for _ in 0..2 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.pc(), 0x1004);
    assert_ne!(cpu.flags() & flags::Z, 0);
    assert_eq!(cpu.bc(), 1);

    // Memory ALU, INCW (M) flag update, EX (M), rr, RRD, and DAA subtract
    bus.write16(0x3000, 0xFFFF);
    bus.write8(0x3004, 0x56);
    cpu.set_xhl(0x3000);
    cpu.set_wa(0x0042);
    cpu.set_flags(flags::C); // verify C preserved on INCW (XHL)
    bus.load(
        0x1004,
        &[
            // INCW #1, (XHL) -> 0xFFFF + 1 = 0x0000 (Z=1, C preserved = 1!)
            0x93, 0x61, // EX (XHL), WA -> (XHL) = 0x0042, WA = 0x0000
            0x93, 0x30, // ADDW (XHL), #$0010 -> (XHL) = 0x0052
            0x93, 0x38, 0x10, 0x00,
            // RRD A, ($3004) with A=0x12, (3004)=0x56 -> A=0x16, (3004)=0x25
            0x21, 0x12, 0xC1, 0x04, 0x30, 0x07,
            // BCD subtract: 0x52 - 0x28 = 0x2A (H=1, N=1) -> DAA -> 0x24
            0x21, 0x52, 0xC9, 0xCA, 0x28, 0xC9, 0x10,
        ],
    );

    cpu.step(&mut bus); // INCW #1, (XHL)
    assert_eq!(bus.read16(0x3000), 0x0000);
    assert_ne!(cpu.flags() & flags::Z, 0);
    assert_ne!(cpu.flags() & flags::C, 0);

    cpu.step(&mut bus); // EX (XHL), WA
    assert_eq!(bus.read16(0x3000), 0x0042);
    assert_eq!(cpu.wa(), 0x0000);

    cpu.step(&mut bus); // ADDW (XHL), #$0010
    assert_eq!(bus.read16(0x3000), 0x0052);

    cpu.step(&mut bus); // LD A, 0x12
    cpu.step(&mut bus); // RRD
    assert_eq!(cpu.a(), 0x16);
    assert_eq!(bus.read8(0x3004), 0x25);

    cpu.step(&mut bus); // LD A, 0x52
    cpu.step(&mut bus); // SUB A, 0x28
    cpu.step(&mut bus); // DAA A
    assert_eq!(cpu.a(), 0x24);
    assert_ne!(cpu.flags() & flags::N, 0);
    assert_eq!(cpu.flags() & flags::C, 0);
}

#[test]
fn timer_16bit_cascade_mode_and_sfr_via_cpu_bus() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);
    cpu.set_internal_sfr_decode(true);

    // Program T0+T1 as a single 16-bit timer matching 0x0102 (258 ticks of ΦT1 = 4128 clocks)
    // via direct CPU zero-page SFR writes!
    bus.load(
        0x1000,
        &[
            0x08,
            sfr::TREG0,
            0x02, // TREG0 = 0x02
            0x08,
            sfr::TREG1,
            0x01, // TREG1 = 0x01 -> 16-bit target = 0x0102
            0x08,
            sfr::T01MOD,
            0x41, // T01M = 01 (16-bit mode), T0CLK = ΦT1 (/16)
            0x08,
            sfr::TRUN,
            0x83, // PRRUN | T0RUN | T1RUN
            0x08,
            sfr::CLKGEAR,
            0x02, // ClockGear::Div4
        ],
    );
    for _ in 0..5 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.clock_gear(), ClockGear::Div4);
    assert_eq!(cpu.periph.read_sfr(sfr::T01MOD), Some(0x41));
    assert!(!cpu.periph.intc.is_pending(IrqSource::Timer1));

    // Tick remaining clocks to reach 258 * 16 = 4128 clocks
    cpu.periph.tick(4128);
    assert!(cpu.periph.intc.is_pending(IrqSource::Timer1));

    // Verify run_cycles executes accurately
    bus.load(0x100F, &[0x00, 0x00, 0x00, 0x00]); // 4 NOPs * 2 base * 4 gear = 32 clocks
    let elapsed = cpu.run_cycles(&mut bus, 25);
    assert_eq!(elapsed, 32);
}

#[test]
fn intc_swar_actionable_check_matches_exhaustive_scan() {
    let mut intc = InterruptController::default();
    assert!(!intc.has_any_pending());
    for iff in 0..=7 {
        assert!(!intc.has_actionable_maskable(iff));
        assert!(!intc.has_actionable_pending(iff));
        assert_eq!(intc.highest_pending(iff), None);
    }

    // Exhaustively test every single one of the 22 maskable sources across all priorities & IFFs.
    for src in MASKABLE_IRQ_SOURCES {
        for prio in 0..=7u8 {
            intc.reset();
            intc.set_priority(src, prio);
            // Not pending yet -> never actionable
            assert!(!intc.has_any_pending());
            for iff in 0..=7u8 {
                assert!(!intc.has_actionable_maskable(iff));
                assert_eq!(intc.highest_pending(iff), None);
            }
            // Now latch pending -> actionable iff iff < 7 && prio in 1..=6 && prio >= max(iff, 1)
            intc.set_pending(src);
            assert!(intc.has_any_pending());
            for iff in 0..=7u8 {
                let min_lvl = if iff == 0 { 1 } else { iff };
                let expected = iff < 7 && (1..=6).contains(&prio) && prio >= min_lvl;
                assert_eq!(
                    intc.has_actionable_maskable(iff),
                    expected,
                    "mismatch for {src:?} prio={prio} iff={iff}"
                );
                assert_eq!(intc.highest_pending(iff).is_some(), expected);
            }
        }
    }

    // Disabled pending latch (e.g. Dma0End prio=0) + masked latch (Int4 prio=2) under IFF=3
    intc.reset();
    intc.set_pending(IrqSource::Dma0End);
    intc.set_priority(IrqSource::Int4, 2);
    intc.set_pending(IrqSource::Int4);
    assert!(intc.has_any_pending());
    assert!(!intc.has_actionable_maskable(3));
    assert!(!intc.has_actionable_pending(3));
    assert_eq!(intc.highest_pending(3), None);
    assert!(intc.has_actionable_maskable(2));
    assert_eq!(intc.highest_pending(2), Some((IrqSource::Int4, 2)));

    // NMI / Watchdog always actionable even under IFF=7
    intc.set_pending(IrqSource::Watchdog);
    assert!(intc.has_actionable_pending(7));
    assert_eq!(intc.highest_pending(7), Some((IrqSource::Watchdog, 7)));
}

#[test]
fn halt_fast_forward_is_bit_exact_with_single_stepping_across_timers_wdt_and_gears() {
    fn assert_run_cycles_matches_single_step(
        setup: impl Fn(&mut CpuTlcs900h, &mut TestBus),
        budgets: &[u32],
    ) {
        let mut bus_ref = TestBus::new();
        let mut bus_ff = TestBus::new();
        let mut cpu_ref = new_cpu_at(0x1000);
        let mut cpu_ff = new_cpu_at(0x1000);

        setup(&mut cpu_ref, &mut bus_ref);
        setup(&mut cpu_ff, &mut bus_ff);

        for &budget in budgets {
            let mut ref_elapsed = 0u32;
            while ref_elapsed < budget {
                ref_elapsed = ref_elapsed.saturating_add(cpu_ref.step(&mut bus_ref));
            }
            let ff_elapsed = cpu_ff.run_cycles(&mut bus_ff, budget);
            assert_eq!(
                ff_elapsed, ref_elapsed,
                "elapsed mismatch on budget={budget}"
            );
            assert_eq!(cpu_ff.snapshot(), cpu_ref.snapshot());
            assert_eq!(bus_ff.watchdog_resets, bus_ref.watchdog_resets);
            assert_eq!(bus_ff.irq_acks, bus_ref.irq_acks);
        }
    }

    // 1. Idle HALT with disabled Dma0End latch across clock gears /1, /2, /4, /8, /16
    for gear in [
        ClockGear::Div1,
        ClockGear::Div2,
        ClockGear::Div4,
        ClockGear::Div8,
        ClockGear::Div16,
    ] {
        assert_run_cycles_matches_single_step(
            |cpu, bus| {
                bus.load(0x1000, &[0x05, 0x68, 0xFD]); // HALT; JR T, -3
                cpu.set_iff(0);
                cpu.set_clock_gear(gear);
                cpu.request_irq(IrqSource::Dma0End); // prio 0 disabled latch
            },
            &[1, 5, 13, 356, 159, 515, 4096],
        );
    }

    // 2. 8-bit cascade T0->T1 waking HALTed CPU via Timer1 ISR (with unaligned prescaler offset)
    assert_run_cycles_matches_single_step(
        |cpu, bus| {
            bus.set_vector(IrqSource::Timer1.vector_code(), 0x2000);
            bus.load(0x1000, &[0x05, 0x68, 0xFD]); // HALT; JR T, -3
            bus.load(0x2000, &[0xC9, 0x61, 0x07]); // INC #1, A; RETI
            cpu.set_iff(0);
            cpu.periph.intc.set_priority(IrqSource::Timer1, 4);
            cpu.periph.write_sfr(sfr::TREG0, 3);
            cpu.periph.write_sfr(sfr::TREG1, 2);
            cpu.periph.write_sfr(sfr::T01MOD, 0x01); // T0=ΦT1, T1=cascade
            cpu.periph.write_sfr(sfr::TRUN, 0x83); // PRRUN | T0 | T1
            cpu.periph.timers8.prescaler_clocks = 11;
        },
        &[17, 50, 200, 515, 1000],
    );

    // 3. 16-bit T0+T1 and 16-bit Timer 4 Compare A / B (with clear-on-B) waking HALTed CPU
    assert_run_cycles_matches_single_step(
        |cpu, bus| {
            bus.set_vector(IrqSource::Timer4A.vector_code(), 0x2100);
            bus.set_vector(IrqSource::Timer4B.vector_code(), 0x2200);
            bus.load(0x1000, &[0x05, 0x68, 0xFD]);
            bus.load(0x2100, &[0xC9, 0x61, 0x07]); // INC #1, A; RETI
            bus.load(0x2200, &[0xCA, 0x61, 0x07]); // INC #1, B; RETI
            cpu.set_iff(0);
            cpu.periph.intc.set_priority(IrqSource::Timer4A, 3);
            cpu.periph.intc.set_priority(IrqSource::Timer4B, 5);
            cpu.periph.write_sfr(sfr::TREG4L, 5);
            cpu.periph.write_sfr(sfr::TREG4H, 0);
            cpu.periph.write_sfr(sfr::TREG5L, 8);
            cpu.periph.write_sfr(sfr::TREG5H, 0);
            cpu.periph.write_sfr(sfr::T4MOD, 0x05); // ΦT1 + clear on TREG5
            cpu.periph.write_sfr(sfr::TRUN, 0x90); // PRRUN | T4RUN
            cpu.periph.timers8.prescaler_clocks = 7;
        },
        &[31, 100, 150, 500],
    );

    // 4. Watchdog timer overflow (both INTWD and RESCR=1 reset) while halted
    assert_run_cycles_matches_single_step(
        |cpu, bus| {
            bus.set_vector(IrqSource::Watchdog.vector_code(), 0x2300);
            bus.load(0x1000, &[0x05, 0x68, 0xFD]);
            bus.load(0x2300, &[0xC9, 0x61, 0x07]);
            cpu.set_iff(7); // Even under DI, INTWD wakes HALT!
            cpu.periph.write_sfr(sfr::WDMOD, 0x80); // WDTE=1, 2^15, INTWD
            cpu.periph.wdt.counter = 32_700;
        },
        &[50, 100, 500],
    );
    assert_run_cycles_matches_single_step(
        |cpu, bus| {
            bus.load(0x1000, &[0x05, 0x68, 0xFD]);
            cpu.periph.write_sfr(sfr::WDMOD, 0x84); // WDTE=1, 2^15, RESCR=1
            cpu.periph.wdt.counter = 32_700;
        },
        &[50, 100, 500],
    );
}

#[test]
fn maskable_priority_7_and_di_iff7_never_fire_or_trigger_micro_dma() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);
    cpu.set_internal_sfr_decode(true);
    bus.set_vector(IrqSource::Int4.vector_code(), 0x2000);
    bus.set_vector(IrqSource::Nmi.vector_code(), 0x2100);
    bus.load(0x1000, &[0x05, 0x68, 0xFD]); // HALT; JR T, -3
    bus.load(0x2000, &[0xC9, 0x61, 0x07]); // INC #1, A; RETI
    bus.load(0x2100, &[0xCA, 0x61, 0x07]); // INC #1, B; RETI

    // Program maskable Int4 with prohibited priority 7, arm MicroDMA Ch0 on Int4, and latch pending.
    cpu.periph.write_sfr(sfr::INTE45, 0x0F); // lo prio = 7, pending preserved
    cpu.request_irq(IrqSource::Int4);
    cpu.write_control_reg(Width::Long, cr::DMAS0, 0x3000);
    cpu.write_control_reg(Width::Long, cr::DMAD0, 0x3100);
    cpu.write_control_reg(Width::Word, cr::DMAC0, 4);
    cpu.write_control_reg(Width::Byte, cr::DMAM0, 0x08);
    cpu.periph
        .write_sfr(sfr::DMA0V, IrqSource::Int4.vector_code());
    bus.write8(0x3000, 0xAB);

    // Under DI (IFF=7) AND under EI 0 (IFF=0), maskable prio 7 must NEVER fire or trigger MicroDMA.
    for iff in [7u8, 0u8] {
        cpu.set_iff(iff);
        assert!(!cpu.periph.intc.has_actionable_maskable(iff));
        assert_eq!(cpu.periph.intc.highest_pending(iff), None);
        assert_eq!(cpu.service_micro_dma(&mut bus), 0);
        cpu.run_cycles(&mut bus, 32);
        assert_eq!(cpu.a(), 0);
        assert_eq!(cpu.periph.micro_dma[0].dmac, 4);
        assert_eq!(bus.read8(0x3100), 0x00);
    }

    // Valid maskable prio 6 under DI (IFF=7) must STILL be blocked (both CPU ISR and MicroDMA).
    cpu.set_iff(7);
    cpu.periph.intc.set_priority(IrqSource::Int4, 6);
    assert!(!cpu.periph.intc.has_actionable_maskable(7));
    assert_eq!(cpu.service_micro_dma(&mut bus), 0);
    cpu.run_cycles(&mut bus, 32);
    assert_eq!(cpu.a(), 0);
    assert_eq!(cpu.periph.micro_dma[0].dmac, 4);

    // NMI MUST still fire and wake HALT even under DI (IFF=7)!
    cpu.request_nmi();
    assert!(cpu.periph.intc.has_actionable_pending(7));
    cpu.run_cycles(&mut bus, 40);
    assert_eq!(cpu.read_reg8(0xE4), 0); // C untouched
    assert_eq!(cpu.read_reg8(0xE5), 1); // B incremented in NMI ISR
}

#[test]
fn tmp95c061_adc_conversion_adreg_packing_and_irq() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);
    cpu.set_internal_sfr_decode(true);

    // Default AN0 input is 0x03FF (full 10-bit battery voltage), initial results are 0.
    assert_eq!(cpu.periph.read_sfr(sfr::ADMOD), Some(0x00));
    assert_eq!(cpu.periph.read_sfr(sfr::ADREG04L), Some(0x00));
    assert_eq!(cpu.periph.read_sfr(sfr::ADREG04H), Some(0x00));

    // Trigger AN0 single conversion via ADMOD bit 2 (ADS = 1): LD ($6D), #$04
    bus.load(0x1000, &[0x08, sfr::ADMOD, 0x04]);
    cpu.step(&mut bus);

    // EOCF (bit 7) set, ADS (bit 2) and ADBF (bit 6) cleared, IrqSource::Adc pending,
    // ADREG04L = 0xC0, ADREG04H = 0xFF -> (0xFFC0 >> 6) == 0x03FF.
    assert_eq!(cpu.periph.read_sfr(sfr::ADMOD), Some(0x80));
    assert_eq!(cpu.periph.read_sfr(sfr::ADREG04L), Some(0xC0));
    assert_eq!(cpu.periph.read_sfr(sfr::ADREG04H), Some(0xFF));
    assert!(cpu.periph.intc.is_pending(IrqSource::Adc));

    // Custom 10-bit voltage on AN1 (0x02A5 = 0b10_1010_0101 -> L=0x40, H=0xA9) in scan mode
    cpu.periph.adc.channel_inputs[1] = 0x02A5;
    cpu.periph.write_sfr(sfr::ADMOD, 0x15); // SCAN=1, ADS=1, ADCH=1
    assert_eq!(cpu.periph.read_sfr(sfr::ADREG15L), Some(0x40));
    assert_eq!(cpu.periph.read_sfr(sfr::ADREG15H), Some(0xA9));
    // Writing ADMOD without ADS preserves EOCF and does not re-trigger conversion
    cpu.periph.intc.clear_pending(IrqSource::Adc);
    cpu.periph.write_sfr(sfr::ADMOD, 0x00);
    assert_eq!(cpu.periph.read_sfr(sfr::ADMOD), Some(0x80));
    assert!(!cpu.periph.intc.is_pending(IrqSource::Adc));
}

#[test]
fn micro_dma_routes_internal_sfr_reads_and_writes() {
    let mut bus = TestBus::new();
    let mut cpu = new_cpu_at(0x1000);
    cpu.set_internal_sfr_decode(true);
    cpu.set_iff(0);

    // 1. MicroDMA Ch0 writes from RAM $3000 -> internal SFR TREG2 ($26) on Int4
    bus.write8(0x3000, 0x42);
    cpu.write_control_reg(Width::Long, cr::DMAS0, 0x3000);
    cpu.write_control_reg(Width::Long, cr::DMAD0, u32::from(sfr::TREG2));
    cpu.write_control_reg(Width::Word, cr::DMAC0, 1);
    cpu.write_control_reg(Width::Byte, cr::DMAM0, 0x08); // 8-bit SrcInc
    cpu.periph
        .write_sfr(sfr::DMA0V, IrqSource::Int4.vector_code());
    cpu.periph.intc.set_priority(IrqSource::Int4, 4);
    cpu.request_irq(IrqSource::Int4);

    // 2. MicroDMA Ch1 reads from internal SFR ADREG04H ($61) -> RAM $3100 on Int5
    cpu.periph.write_sfr(sfr::ADMOD, 0x04); // ADREG04H = 0xFF
    cpu.write_control_reg(Width::Long, cr::DMAS1, u32::from(sfr::ADREG04H));
    cpu.write_control_reg(Width::Long, cr::DMAD1, 0x3100);
    cpu.write_control_reg(Width::Word, cr::DMAC1, 1);
    cpu.write_control_reg(Width::Byte, cr::DMAM1, 0x00); // 8-bit DestInc
    cpu.periph
        .write_sfr(sfr::DMA1V, IrqSource::Int5.vector_code());
    cpu.periph.intc.set_priority(IrqSource::Int5, 4);
    cpu.request_irq(IrqSource::Int5);

    assert!(cpu.service_micro_dma(&mut bus) > 0);
    assert_eq!(cpu.periph.timers8.treg[2], 0x42);
    assert_eq!(bus.read8(u32::from(sfr::TREG2)), 0x00); // Absorbed by SFR, did not leak to bus RAM
    assert_eq!(bus.read8(0x3100), 0xFF); // Read ADREG04H via SFR decode
}

#[test]
fn treg_write_only_and_trdc_double_buffering_with_halt_fast_forward() {
    let mut cpu = new_cpu_at(0x1000);
    cpu.periph.write_sfr(sfr::TREG0, 3);
    cpu.periph.write_sfr(sfr::TREG1, 4);
    cpu.periph.write_sfr(sfr::TREG2, 5);
    cpu.periph.write_sfr(sfr::TREG3, 6);
    // TREG0..3 are write-only on TMP95C061 silicon -> reads return 0xFF (not live counters)
    assert_eq!(cpu.periph.read_sfr(sfr::TREG0), Some(0xFF));
    assert_eq!(cpu.periph.read_sfr(sfr::TREG1), Some(0xFF));
    assert_eq!(cpu.periph.read_sfr(sfr::TREG2), Some(0xFF));
    assert_eq!(cpu.periph.read_sfr(sfr::TREG3), Some(0xFF));

    // Enable TRDC double buffering for T0 (bit 0) and T2 (bit 1), start T0 on ΦT1 (/16)
    cpu.periph.write_sfr(sfr::TRDC, 0x03);
    cpu.periph.write_sfr(sfr::T01MOD, 0x01); // T0 = ΦT1 (/16)
    cpu.periph.write_sfr(sfr::TRUN, 0x81); // PRRUN | T0RUN

    // While T0 is running with active target = 3, write TREG0 = 5 -> deferred in treg_buf[0]!
    cpu.periph.write_sfr(sfr::TREG0, 5);
    assert_eq!(cpu.periph.timers8.treg[0], 3);
    assert_eq!(cpu.periph.timers8.treg_buf[0], 5);

    // First match occurs at 3 * 16 = 48 clocks and reloads active treg[0] = 5!
    cpu.periph.tick(32);
    assert!(!cpu.periph.intc.is_pending(IrqSource::Timer0));
    assert_eq!(cpu.periph.timers8.treg[0], 3);
    cpu.periph.tick(16);
    assert!(cpu.periph.intc.is_pending(IrqSource::Timer0));
    assert_eq!(cpu.periph.timers8.treg[0], 5);

    // Second match now requires 5 * 16 = 80 clocks (not 48!)
    cpu.periph.intc.clear_pending(IrqSource::Timer0);
    cpu.periph.tick(64);
    assert!(!cpu.periph.intc.is_pending(IrqSource::Timer0));
    cpu.periph.tick(16);
    assert!(cpu.periph.intc.is_pending(IrqSource::Timer0));
}

#[test]
fn pop_r_handles_unaligned_xsp_codes_0xfd_to_0xff() {
    for code in [0xFCu8, 0xFD, 0xFE, 0xFF] {
        let mut bus = TestBus::new();
        let mut cpu = new_cpu_at(0x1000);
        cpu.set_xsp(0x4000);
        bus.write32(0x4000, 0x0000_5678);
        // Long reg prefix `0xE7`, reg `code`, sub-op `0x05` (`POP XSP`)
        bus.load(0x1000, &[0xE7, code, 0x05]);
        cpu.step(&mut bus);
        assert_eq!(
            cpu.xsp(),
            0x0000_5678,
            "POP with XSP code {code:#04X} must load popped value directly without +4 post-inc"
        );
    }
}
