// SPDX-License-Identifier: MIT
//! Comprehensive clean-room test suite for `wasmulator-cpu-arm` (ARMv4T ARM7TDMI
//! & ARMv5TE ARM946E-S, CP15, `DecodedBlockCache`, disassembler, SaveState, and
//! `SingleStepTests/ARM7TDMI` `.json.bin`/`.json` vector runner).

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};

use wasmulator_cpu_arm::cp15::{
    ctrl as cp15_ctrl, Cp15, ARM946ES_CACHE_TYPE, ARM946ES_MAIN_ID, ARM946ES_TCM_SIZE,
};
use wasmulator_cpu_arm::shifter::{cond_passed, decode_rot_imm, shift_imm, shift_reg};
use wasmulator_cpu_arm::{
    cpsr, disassemble, disassemble_arm_word, disassemble_thumb_halfword, vectors, Arm7Tdmi,
    Arm946Es, ArmArch, ArmV4T, ArmV5TE, BusArm, CpuArm, DecodedBlockCache, Exception,
    InterpreterExecutor, Mode,
};

// ============================================================================
// Reusable Flat/Sparse Test Bus
// ============================================================================

#[derive(Clone)]
struct TestBus {
    mem: HashMap<u32, u8>,
    idle_count: u64,
    wait_read: u32,
    wait_write: u32,
    swi_handled: bool,
    swi_log: Vec<u32>,
    cp15_write_log: Vec<(u8, u8, u8, u32)>,
}

impl TestBus {
    fn new() -> Self {
        Self {
            mem: HashMap::new(),
            idle_count: 0,
            wait_read: 1,
            wait_write: 1,
            swi_handled: false,
            swi_log: Vec::new(),
            cp15_write_log: Vec::new(),
        }
    }

    fn write_u8_raw(&mut self, addr: u32, val: u8) {
        self.mem.insert(addr, val);
    }

    fn write_u16_raw(&mut self, addr: u32, val: u16) {
        let b = val.to_le_bytes();
        self.mem.insert(addr, b[0]);
        self.mem.insert(addr.wrapping_add(1), b[1]);
    }

    fn write_u32_raw(&mut self, addr: u32, val: u32) {
        let b = val.to_le_bytes();
        for (i, &byte) in b.iter().enumerate() {
            self.mem.insert(addr.wrapping_add(i as u32), byte);
        }
    }

    fn load_arm(&mut self, base: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            self.write_u32_raw(base.wrapping_add((i as u32) * 4), w);
        }
    }

    fn load_thumb(&mut self, base: u32, halfwords: &[u16]) {
        for (i, &h) in halfwords.iter().enumerate() {
            self.write_u16_raw(base.wrapping_add((i as u32) * 2), h);
        }
    }

    fn read_u32_raw(&self, addr: u32) -> u32 {
        let b0 = self.mem.get(&addr).copied().unwrap_or(0);
        let b1 = self.mem.get(&addr.wrapping_add(1)).copied().unwrap_or(0);
        let b2 = self.mem.get(&addr.wrapping_add(2)).copied().unwrap_or(0);
        let b3 = self.mem.get(&addr.wrapping_add(3)).copied().unwrap_or(0);
        u32::from_le_bytes([b0, b1, b2, b3])
    }

    fn read_u16_raw(&self, addr: u32) -> u16 {
        let b0 = self.mem.get(&addr).copied().unwrap_or(0);
        let b1 = self.mem.get(&addr.wrapping_add(1)).copied().unwrap_or(0);
        u16::from_le_bytes([b0, b1])
    }

    fn read_u8_raw(&self, addr: u32) -> u8 {
        self.mem.get(&addr).copied().unwrap_or(0)
    }
}

impl BusArm for TestBus {
    fn read8(&mut self, addr: u32) -> (u8, u32) {
        (self.read_u8_raw(addr), self.wait_read)
    }

    fn read16(&mut self, addr: u32) -> (u16, u32) {
        (self.read_u16_raw(addr & !1), self.wait_read)
    }

    fn read32(&mut self, addr: u32) -> (u32, u32) {
        (self.read_u32_raw(addr & !3), self.wait_read)
    }

    fn write8(&mut self, addr: u32, val: u8) -> u32 {
        self.write_u8_raw(addr, val);
        self.wait_write
    }

    fn write16(&mut self, addr: u32, val: u16) -> u32 {
        self.write_u16_raw(addr & !1, val);
        self.wait_write
    }

    fn write32(&mut self, addr: u32, val: u32) -> u32 {
        self.write_u32_raw(addr & !3, val);
        self.wait_write
    }

    fn peek32(&self, addr: u32) -> u32 {
        self.read_u32_raw(addr & !3)
    }

    fn idle_cycles(&mut self, cycles: u32) {
        self.idle_count += u64::from(cycles);
    }

    fn on_swi(&mut self, comment: u32) -> bool {
        self.swi_log.push(comment);
        self.swi_handled
    }

    fn on_cp15_write(&mut self, crn: u8, crm: u8, opc2: u8, val: u32) -> bool {
        self.cp15_write_log.push((crn, crm, opc2, val));
        true
    }
}

/// ARM instruction encoder helpers for readable, self-documenting tests.
mod enc {
    pub const AL: u32 = 0xE << 28;

    pub const fn dp_imm(cond: u32, op: u32, s: bool, rn: u32, rd: u32, rot: u32, imm8: u32) -> u32 {
        (cond << 28)
            | (1 << 25)
            | (op << 21)
            | ((s as u32) << 20)
            | (rn << 16)
            | (rd << 12)
            | ((rot & 0xF) << 8)
            | (imm8 & 0xFF)
    }

    #[allow(clippy::too_many_arguments)]
    pub const fn dp_reg_imm_shift(
        cond: u32,
        op: u32,
        s: bool,
        rn: u32,
        rd: u32,
        imm5: u32,
        stype: u32,
        rm: u32,
    ) -> u32 {
        (cond << 28)
            | (op << 21)
            | ((s as u32) << 20)
            | (rn << 16)
            | (rd << 12)
            | ((imm5 & 0x1F) << 7)
            | ((stype & 3) << 5)
            | (rm & 0xF)
    }

    #[allow(clippy::too_many_arguments)]
    pub const fn dp_reg_reg_shift(
        cond: u32,
        op: u32,
        s: bool,
        rn: u32,
        rd: u32,
        rs: u32,
        stype: u32,
        rm: u32,
    ) -> u32 {
        (cond << 28)
            | (op << 21)
            | ((s as u32) << 20)
            | (rn << 16)
            | (rd << 12)
            | ((rs & 0xF) << 8)
            | ((stype & 3) << 5)
            | (1 << 4)
            | (rm & 0xF)
    }

    pub const fn mul(a: bool, s: bool, rd: u32, rn: u32, rs: u32, rm: u32) -> u32 {
        AL | ((a as u32) << 21)
            | ((s as u32) << 20)
            | (rd << 16)
            | (rn << 12)
            | (rs << 8)
            | 0x90
            | rm
    }

    pub const fn mull(
        signed: bool,
        a: bool,
        s: bool,
        rd_hi: u32,
        rd_lo: u32,
        rs: u32,
        rm: u32,
    ) -> u32 {
        AL | (1 << 23)
            | ((signed as u32) << 22)
            | ((a as u32) << 21)
            | ((s as u32) << 20)
            | (rd_hi << 16)
            | (rd_lo << 12)
            | (rs << 8)
            | 0x90
            | rm
    }

    #[allow(clippy::too_many_arguments)]
    pub const fn ldr_str_imm(
        p: bool,
        u: bool,
        b: bool,
        w: bool,
        l: bool,
        rn: u32,
        rd: u32,
        imm12: u32,
    ) -> u32 {
        AL | (1 << 26)
            | ((p as u32) << 24)
            | ((u as u32) << 23)
            | ((b as u32) << 22)
            | ((w as u32) << 21)
            | ((l as u32) << 20)
            | (rn << 16)
            | (rd << 12)
            | (imm12 & 0xFFF)
    }

    #[allow(clippy::too_many_arguments)]
    pub const fn halfword_imm(
        p: bool,
        u: bool,
        w: bool,
        l: bool,
        sh: u32,
        rn: u32,
        rd: u32,
        imm8: u32,
    ) -> u32 {
        AL | ((p as u32) << 24)
            | ((u as u32) << 23)
            | (1 << 22)
            | ((w as u32) << 21)
            | ((l as u32) << 20)
            | (rn << 16)
            | (rd << 12)
            | ((imm8 & 0xF0) << 4)
            | (1 << 7)
            | ((sh & 3) << 5)
            | (1 << 4)
            | (imm8 & 0xF)
    }

    pub const fn ldm_stm(p: bool, u: bool, s: bool, w: bool, l: bool, rn: u32, rlist: u16) -> u32 {
        AL | (0b100 << 25)
            | ((p as u32) << 24)
            | ((u as u32) << 23)
            | ((s as u32) << 22)
            | ((w as u32) << 21)
            | ((l as u32) << 20)
            | (rn << 16)
            | (rlist as u32)
    }

    pub const fn branch(cond: u32, link: bool, byte_offset_from_pc8: i32) -> u32 {
        (cond << 28)
            | (0b101 << 25)
            | ((link as u32) << 24)
            | (((byte_offset_from_pc8 >> 2) as u32) & 0x00FF_FFFF)
    }

    pub const fn bx(rm: u32) -> u32 {
        AL | 0x012F_FF10 | (rm & 0xF)
    }

    pub const fn blx_reg(rm: u32) -> u32 {
        AL | 0x012F_FF30 | (rm & 0xF)
    }

    pub const fn blx_imm(byte_offset_from_pc8: i32) -> u32 {
        let h = ((byte_offset_from_pc8 as u32) >> 1) & 1;
        let imm24 = ((byte_offset_from_pc8 >> 2) as u32) & 0x00FF_FFFF;
        0xFA00_0000 | (h << 24) | imm24
    }

    pub const fn clz(rd: u32, rm: u32) -> u32 {
        AL | 0x016F_0F10 | (rd << 12) | (rm & 0xF)
    }

    pub const fn dsp_sat(subop: u32, rd: u32, rm: u32, rn: u32) -> u32 {
        AL | 0x0100_0050 | ((subop & 3) << 21) | (rn << 16) | (rd << 12) | rm
    }

    pub const fn dsp_mul(subop: u32, rd: u32, rn: u32, rs: u32, y: bool, x: bool, rm: u32) -> u32 {
        AL | 0x0100_0080
            | ((subop & 3) << 21)
            | (rd << 16)
            | (rn << 12)
            | (rs << 8)
            | ((y as u32) << 6)
            | ((x as u32) << 5)
            | rm
    }

    pub const fn swp(byte: bool, rn: u32, rd: u32, rm: u32) -> u32 {
        AL | 0x0100_0090 | ((byte as u32) << 22) | (rn << 16) | (rd << 12) | rm
    }

    pub const fn mrs(spsr: bool, rd: u32) -> u32 {
        AL | 0x010F_0000 | ((spsr as u32) << 22) | (rd << 12)
    }

    pub const fn msr_reg(spsr: bool, mask: u32, rm: u32) -> u32 {
        AL | 0x0120_F000 | ((spsr as u32) << 22) | ((mask & 0xF) << 16) | rm
    }

    pub const fn msr_imm(spsr: bool, mask: u32, rot: u32, imm8: u32) -> u32 {
        AL | 0x0320_F000
            | ((spsr as u32) << 22)
            | ((mask & 0xF) << 16)
            | ((rot & 0xF) << 8)
            | (imm8 & 0xFF)
    }

    pub const fn mrc_mcr(
        is_mrc: bool,
        cp: u32,
        opc1: u32,
        crn: u32,
        rd: u32,
        opc2: u32,
        crm: u32,
    ) -> u32 {
        AL | (0b1110 << 24)
            | ((opc1 & 7) << 21)
            | ((is_mrc as u32) << 20)
            | ((crn & 0xF) << 16)
            | ((rd & 0xF) << 12)
            | ((cp & 0xF) << 8)
            | ((opc2 & 7) << 5)
            | (1 << 4)
            | (crm & 0xF)
    }

    pub const fn swi(imm24: u32) -> u32 {
        AL | 0x0F00_0000 | (imm24 & 0x00FF_FFFF)
    }

    pub const fn bkpt(imm16: u32) -> u32 {
        AL | 0x0120_0070 | ((imm16 & 0xFFF0) << 4) | (imm16 & 0xF)
    }
}

// ============================================================================
// 1. Condition Codes & Barrel Shifter Edge Cases
// ============================================================================

#[test]
fn condition_codes_all_256_combinations() {
    for cond in 0u8..16 {
        for nzcv in 0u32..16 {
            let n = (nzcv & 8) != 0;
            let z = (nzcv & 4) != 0;
            let c = (nzcv & 2) != 0;
            let v = (nzcv & 1) != 0;
            let cpsr_val = nzcv << 28;
            let expected = match cond {
                0x0 => z,
                0x1 => !z,
                0x2 => c,
                0x3 => !c,
                0x4 => n,
                0x5 => !n,
                0x6 => v,
                0x7 => !v,
                0x8 => c && !z,
                0x9 => !c || z,
                0xA => n == v,
                0xB => n != v,
                0xC => !z && (n == v),
                0xD => z || (n != v),
                0xE => true,
                _ => false,
            };
            assert_eq!(
                cond_passed(cond, cpsr_val),
                expected,
                "cond={cond:#X} nzcv={nzcv:#X}"
            );
        }
    }
}

#[test]
fn barrel_shifter_exact_carry_out_edge_cases() {
    // Immediate shift: LSL #0 preserves carry_in
    assert_eq!(shift_imm(0x8000_0001, 0, 0, false), (0x8000_0001, false));
    assert_eq!(shift_imm(0x8000_0001, 0, 0, true), (0x8000_0001, true));
    assert_eq!(shift_imm(0x8000_0001, 0, 1, false), (0x0000_0002, true));
    assert_eq!(shift_imm(0x0000_0001, 0, 31, false), (0x8000_0000, false));
    assert_eq!(shift_imm(0x0000_0003, 0, 31, false), (0x8000_0000, true));

    // Immediate shift: LSR #0 encodes LSR #32 -> (0, bit 31)
    assert_eq!(shift_imm(0x8000_0000, 1, 0, false), (0, true));
    assert_eq!(shift_imm(0x7FFF_FFFF, 1, 0, true), (0, false));
    assert_eq!(shift_imm(0x0000_0001, 1, 1, false), (0, true));

    // Immediate shift: ASR #0 encodes ASR #32 -> (sign_ext, bit 31)
    assert_eq!(shift_imm(0x8000_0000, 2, 0, false), (0xFFFF_FFFF, true));
    assert_eq!(shift_imm(0x7FFF_FFFF, 2, 0, true), (0x0000_0000, false));
    assert_eq!(shift_imm(0x8000_0001, 2, 1, false), (0xC000_0000, true));

    // Immediate shift: ROR #0 encodes RRX (rotate right 1 through carry)
    assert_eq!(shift_imm(0x0000_0003, 3, 0, true), (0x8000_0001, true));
    assert_eq!(shift_imm(0x0000_0002, 3, 0, false), (0x0000_0001, false));
    assert_eq!(shift_imm(0x0000_0001, 3, 1, false), (0x8000_0000, true));

    // Register shift: amount == 0 preserves carry_in for ALL 4 shift types!
    for st in 0..4u8 {
        assert_eq!(shift_reg(0x8000_0001, st, 0, true), (0x8000_0001, true));
        assert_eq!(shift_reg(0x8000_0001, st, 0, false), (0x8000_0001, false));
    }
    // Register shift: amount == 32 & > 32
    assert_eq!(shift_reg(0x0000_0001, 0, 32, false), (0, true));
    assert_eq!(shift_reg(0x0000_0002, 0, 32, true), (0, false));
    assert_eq!(shift_reg(0xFFFF_FFFF, 0, 33, true), (0, false));

    assert_eq!(shift_reg(0x8000_0000, 1, 32, false), (0, true));
    assert_eq!(shift_reg(0x7FFF_FFFF, 1, 32, true), (0, false));
    assert_eq!(shift_reg(0xFFFF_FFFF, 1, 33, true), (0, false));

    assert_eq!(shift_reg(0x8000_0000, 2, 32, false), (0xFFFF_FFFF, true));
    assert_eq!(shift_reg(0x8000_0000, 2, 100, false), (0xFFFF_FFFF, true));
    assert_eq!(shift_reg(0x7FFF_FFFF, 2, 64, true), (0, false));

    // ROR by multiple of 32 (32, 64) -> (val, bit 31)
    assert_eq!(shift_reg(0x8000_0005, 3, 32, false), (0x8000_0005, true));
    assert_eq!(shift_reg(0x7000_0005, 3, 64, true), (0x7000_0005, false));
    assert_eq!(shift_reg(0x0000_0001, 3, 33, false), (0x8000_0000, true));

    // Rotated 8-bit immediate: rot == 0 -> rot_nz == false (preserves carry)
    assert_eq!(decode_rot_imm(0xFF, 0), (0xFF, false));
    assert_eq!(decode_rot_imm(0x01, 1), (0x4000_0000, true));
    assert_eq!(decode_rot_imm(0x02, 1), (0x8000_0000, true));
}

// ============================================================================
// 2. ARM Data Processing, Multiplies, & R15 Pipeline Offsets
// ============================================================================

#[test]
fn arm_data_processing_all_16_ops_and_flags() {
    let mut bus = TestBus::new();
    let mut cpu = Arm946Es::new();
    cpu.set_pc(0x1000);
    cpu.set_reg(0, 0xFFFF_FFFF);
    cpu.set_reg(1, 0x0000_0001);

    let prog = [
        // 0: ADDS R2, R0, R1 -> 0, Z=1, C=1, V=0
        enc::dp_reg_imm_shift(0xE, 0x4, true, 0, 2, 0, 0, 1),
        // 1: ADCS R3, R1, #0 -> 1 + 0 + C(1) = 2
        enc::dp_imm(0xE, 0x5, true, 1, 3, 0, 0),
        // 2: SUBS R4, R1, #2 -> -1, N=1, C=0 (borrow), V=0
        enc::dp_imm(0xE, 0x2, true, 1, 4, 0, 2),
        // 3: SBCS R5, R3, #0 -> 2 - 0 - !C(1) = 1, C=1
        enc::dp_imm(0xE, 0x6, true, 3, 5, 0, 0),
        // 4: RSBS R6, R5, #0 -> 0 - 1 = -1, N=1, C=0
        enc::dp_imm(0xE, 0x3, true, 5, 6, 0, 0),
        // 5: RSCS R7, R5, #5 -> 5 - 1 - !C(1) = 3, C=1
        enc::dp_imm(0xE, 0x7, true, 5, 7, 0, 5),
        // 6: ANDS R8, R4, #0x0F -> 0x0F (rot=0 preserves C=1!)
        enc::dp_imm(0xE, 0x0, true, 4, 8, 0, 0x0F),
        // 7: EORS R9, R8, #0xFF -> 0xF0
        enc::dp_imm(0xE, 0x1, true, 8, 9, 0, 0xFF),
        // 8: ORRS R10, R9, #0x05 -> 0xF5
        enc::dp_imm(0xE, 0xC, true, 9, 10, 0, 0x05),
        // 9: BICS R11, R10, #0xF0 -> 0x05
        enc::dp_imm(0xE, 0xE, true, 10, 11, 0, 0xF0),
        // 10: MVNS R12, #0 -> 0xFFFF_FFFF, N=1
        enc::dp_imm(0xE, 0xF, true, 0, 12, 0, 0),
        // 11: TST R11, #0x08 -> Z=1
        enc::dp_imm(0xE, 0x8, true, 11, 0, 0, 0x08),
        // 12: TEQ R11, #0x05 -> Z=1
        enc::dp_imm(0xE, 0x9, true, 11, 0, 0, 0x05),
        // 13: CMP R11, #0x05 -> Z=1, C=1
        enc::dp_imm(0xE, 0xA, true, 11, 0, 0, 0x05),
        // 14: CMN R4, #1 -> (-1) + 1 = 0, Z=1, C=1
        enc::dp_imm(0xE, 0xB, true, 4, 0, 0, 1),
        // 15: Reg-shift reads R15 as PC+12: ADD R2, PC, R1, LSL R1 (at 0x103C -> PC+12=0x1048, + (1<<1) = 0x104A)
        enc::dp_reg_reg_shift(0xE, 0x4, false, 15, 2, 1, 0, 1),
        // 16: Imm-shift reads R15 as PC+8: ADD R3, PC, #0 (at 0x1040 -> 0x1048)
        enc::dp_imm(0xE, 0x4, false, 15, 3, 0, 0),
    ];
    bus.load_arm(0x1000, &prog);

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(2), 0);
    assert!(cpu.get_flag(cpsr::Z) && cpu.get_flag(cpsr::C) && !cpu.get_flag(cpsr::V));

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(3), 2);
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(4), 0xFFFF_FFFF);
    assert!(cpu.get_flag(cpsr::N) && !cpu.get_flag(cpsr::C));
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(5), 1);
    assert!(cpu.get_flag(cpsr::C));
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(6), 0xFFFF_FFFF);
    assert!(!cpu.get_flag(cpsr::C));
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(7), 3);
    assert!(cpu.get_flag(cpsr::C));
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(8), 0x0F);
    assert!(cpu.get_flag(cpsr::C)); // preserved because rot == 0
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(9), 0xF0);
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(10), 0xF5);
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(11), 0x05);
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(12), 0xFFFF_FFFF);
    assert!(cpu.get_flag(cpsr::N));
    cpu.step(&mut bus);
    assert!(cpu.get_flag(cpsr::Z));
    cpu.step(&mut bus);
    assert!(cpu.get_flag(cpsr::Z));
    cpu.step(&mut bus);
    assert!(cpu.get_flag(cpsr::Z) && cpu.get_flag(cpsr::C));
    cpu.step(&mut bus);
    assert!(cpu.get_flag(cpsr::Z) && cpu.get_flag(cpsr::C));
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(2), 0x104A);
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(3), 0x1048);
}

#[test]
fn arm_multiplies_32_and_64_bit() {
    let mut bus = TestBus::new();
    let mut cpu = Arm7Tdmi::new();
    cpu.set_pc(0x2000);
    cpu.set_reg(1, 0xFFFF_FFFE); // -2
    cpu.set_reg(2, 0x0000_0005); // +5
    cpu.set_reg(3, 100);
    cpu.set_reg(4, 0xFFFF_FFFF);
    cpu.set_reg(5, 0x0000_0001);

    let prog = [
        enc::mul(false, true, 0, 0, 2, 1), // MULS R0, R1, R2 -> -10 (N=1)
        enc::mul(true, false, 6, 3, 2, 1), // MLA R6, R1, R2, R3 -> 90
        enc::mull(false, false, true, 8, 7, 2, 1), // UMULLS R7, R8, R1, R2 -> 0x4_FFFF_FFF6
        enc::mull(false, true, false, 5, 4, 2, 1), // UMLAL R4, R5, R1, R2 -> + 0x1_FFFF_FFFF = 0x6_FFFF_FFF5
        enc::mull(true, false, true, 10, 9, 2, 1), // SMULLS R9, R10, R1, R2 -> -10 (0xFFFF_FFFF_FFFF_FFF6, N=1)
        enc::mull(true, true, true, 10, 9, 2, 2), // SMLALS R9, R10, R2, R2 -> -10 + 25 = +15 (N=0, Z=0)
    ];
    bus.load_arm(0x2000, &prog);

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(0), (-10i32) as u32);
    assert!(cpu.get_flag(cpsr::N) && !cpu.get_flag(cpsr::Z));

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(6), 90);

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(7), 0xFFFF_FFF6);
    assert_eq!(cpu.reg(8), 0x0000_0004);
    assert!(!cpu.get_flag(cpsr::N) && !cpu.get_flag(cpsr::Z));

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(4), 0xFFFF_FFF5);
    assert_eq!(cpu.reg(5), 0x0000_0006);

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(9), 0xFFFF_FFF6);
    assert_eq!(cpu.reg(10), 0xFFFF_FFFF);
    assert!(cpu.get_flag(cpsr::N));

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(9), 15);
    assert_eq!(cpu.reg(10), 0);
    assert!(!cpu.get_flag(cpsr::N) && !cpu.get_flag(cpsr::Z));
}

// ============================================================================
// 3. ARMv5TE DSP Multiplies, Saturating Arithmetic, CLZ, BLX, BKPT, LDRD/STRD
// ============================================================================

#[test]
fn armv5te_dsp_multiplies_and_saturating_arithmetic_and_clz() {
    let mut bus = TestBus::new();
    let mut cpu = Arm946Es::new();
    cpu.set_pc(0x3000);

    // R1 = (hi = -3 = 0xFFFD, lo = +4 = 0x0004)
    cpu.set_reg(1, 0xFFFD_0004);
    // R2 = (hi = +10 = 0x000A, lo = -7 = 0xFFF9)
    cpu.set_reg(2, 0x000A_FFF9);
    // R3 = 0x7FFF_FFFF (i32::MAX)
    cpu.set_reg(3, 0x7FFF_FFFF);
    // R4 = 0x0000_0005
    cpu.set_reg(4, 5);
    // R5 = 0x8000_0000 (i32::MIN)
    cpu.set_reg(5, 0x8000_0000);
    // R6 = 0x4000_0000 (doubles to overflow -> saturates to i32::MAX)
    cpu.set_reg(6, 0x4000_0000);

    let prog = [
        // 0: SMULBB R0, R1, R2 -> 4 * (-7) = -28
        enc::dsp_mul(3, 0, 0, 2, false, false, 1),
        // 1: SMULTB R7, R1, R2 -> (-3) * (-7) = +21 (x=T=1, y=B=0)
        enc::dsp_mul(3, 7, 0, 2, false, true, 1),
        // 2: SMULBT R8, R1, R2 -> 4 * 10 = +40 (x=B=0, y=T=1)
        enc::dsp_mul(3, 8, 0, 2, true, false, 1),
        // 3: SMULTT R9, R1, R2 -> (-3) * 10 = -30
        enc::dsp_mul(3, 9, 0, 2, true, true, 1),
        // 4: SMLABB R10, R1, R2, R3 -> (-28) + i32::MAX (no overflow, Q stays 0)
        enc::dsp_mul(0, 10, 3, 2, false, false, 1),
        // 5: SMLABT R10, R1, R2, R3 -> (+40) + i32::MAX -> wraps AND sets Q=1!
        enc::dsp_mul(0, 10, 3, 2, true, false, 1),
        // 6: Clear Q via MSR CPSR_f, #0
        enc::msr_imm(false, 8, 0, 0),
        // 7: SMULWT R11, R3, R2 -> ((0x7FFF_FFFF * 10) >> 16) = 0x0004_FFFF
        enc::dsp_mul(1, 11, 0, 2, true, true, 3),
        // 8: SMLAWB R12, R3, R2, R5 -> ((0x7FFF_FFFF * -7) >> 16) + i32::MIN -> wraps & sets Q!
        enc::dsp_mul(1, 12, 5, 2, false, false, 3),
        // 9: SMLALTT R10(Lo), R11(Hi), R1, R2 -> acc += (-30)
        enc::dsp_mul(2, 11, 10, 2, true, true, 1),
        // 10: Clear Q via MSR CPSR_f, #0
        enc::msr_imm(false, 8, 0, 0),
        // 11: QADD R0, R3, R4 -> sat(MAX + 5) = MAX, Q=1
        enc::dsp_sat(0, 0, 3, 4),
        // 12: QSUB R7, R5, R4 -> sat(MIN - 5) = MIN (Rm - Rn!), Q stays 1
        enc::dsp_sat(1, 7, 5, 4),
        // 13: Clear Q via MSR CPSR_f, #0
        enc::msr_imm(false, 8, 0, 0),
        // 14: QDADD R8, R4, R6 -> sat(5 + sat(2 * 0x4000_0000)) = sat(5 + MAX) = MAX, Q=1
        enc::dsp_sat(2, 8, 4, 6),
        // 15: Clear Q via MSR CPSR_f, #0
        enc::msr_imm(false, 8, 0, 0),
        // 16: QDSUB R9, R4, R6 -> sat(5 - sat(2 * 0x4000_0000)) = 5 - MAX = -0x7FFF_FFFA, Q=1 from double!
        enc::dsp_sat(3, 9, 4, 6),
        // 17: CLZ R0, R6 (0x4000_0000 -> 1 leading zero)
        enc::clz(0, 6),
        // 18: CLZ R7, R0 -> wait set R12 = 0 first via MOV R12, #0
        enc::dp_imm(0xE, 0xD, false, 0, 12, 0, 0),
        // 19: CLZ R7, R12 -> 32
        enc::clz(7, 12),
    ];
    bus.load_arm(0x3000, &prog);

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(0), (-28i32) as u32);
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(7), 21);
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(8), 40);
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(9), (-30i32) as u32);

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(10), (i32::MAX - 28) as u32);
    assert!(!cpu.get_flag(cpsr::Q));

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(10), (i32::MAX.wrapping_add(40)) as u32);
    assert!(cpu.get_flag(cpsr::Q));

    cpu.step(&mut bus);
    assert!(!cpu.get_flag(cpsr::Q));

    cpu.step(&mut bus);
    let expected_smulwt = ((i64::from(i32::MAX) * 10) >> 16) as i32 as u32;
    assert_eq!(cpu.reg(11), expected_smulwt);
    assert!(!cpu.get_flag(cpsr::Q));

    cpu.step(&mut bus);
    let smulwb = ((i64::from(i32::MAX) * (-7)) >> 16) as i32;
    assert_eq!(cpu.reg(12), smulwb.wrapping_add(i32::MIN) as u32);
    assert!(cpu.get_flag(cpsr::Q));

    let prev_acc = ((u64::from(cpu.reg(11)) << 32) | u64::from(cpu.reg(10))) as i64;
    cpu.step(&mut bus);
    let new_acc = ((u64::from(cpu.reg(11)) << 32) | u64::from(cpu.reg(10))) as i64;
    assert_eq!(new_acc, prev_acc.wrapping_sub(30));

    cpu.step(&mut bus); // clear Q
    cpu.step(&mut bus); // QADD
    assert_eq!(cpu.reg(0), i32::MAX as u32);
    assert!(cpu.get_flag(cpsr::Q));

    cpu.step(&mut bus); // QSUB
    assert_eq!(cpu.reg(7), i32::MIN as u32);
    assert!(cpu.get_flag(cpsr::Q));

    cpu.step(&mut bus); // clear Q
    cpu.step(&mut bus); // QDADD
    assert_eq!(cpu.reg(8), i32::MAX as u32);
    assert!(cpu.get_flag(cpsr::Q));

    cpu.step(&mut bus); // clear Q
    cpu.step(&mut bus); // QDSUB
    assert_eq!(cpu.reg(9), (5i32 - i32::MAX) as u32);
    assert!(cpu.get_flag(cpsr::Q));

    cpu.step(&mut bus); // CLZ(0x4000_0000)
    assert_eq!(cpu.reg(0), 1);
    cpu.step(&mut bus); // MOV R12, #0
    cpu.step(&mut bus); // CLZ(0)
    assert_eq!(cpu.reg(7), 32);
}

#[test]
fn armv5te_only_instructions_raise_undef_on_armv4t() {
    let v5_only = [
        enc::clz(0, 1),
        enc::blx_reg(1),
        enc::dsp_sat(0, 0, 1, 2),
        enc::dsp_mul(3, 0, 0, 2, false, false, 1),
        enc::halfword_imm(true, true, false, false, 2, 1, 2, 0), // LDRD R2, [R1]
        enc::halfword_imm(true, true, false, false, 3, 1, 2, 0), // STRD R2, [R1]
        enc::bkpt(0x1234),
        enc::mrc_mcr(true, 15, 0, 0, 0, 0, 0), // MRC p15
    ];

    for &op in &v5_only {
        let mut bus = TestBus::new();
        bus.write_u32_raw(0x1000, op);
        let mut cpu7 = Arm7Tdmi::new();
        cpu7.set_pc(0x1000);
        cpu7.step(&mut bus);
        assert_eq!(
            cpu7.mode(),
            Mode::Undefined,
            "ARMv4T should trap ARMv5TE opcode {op:#010X} as Undefined"
        );
        assert_eq!(cpu7.pc(), vectors::UNDEF);
        assert_eq!(cpu7.lr(), 0x1004);
    }

    // ARMv4T cond==0xF is NV (NOP), NOT BLX imm!
    let mut bus = TestBus::new();
    bus.write_u32_raw(0x1000, enc::blx_imm(0x100));
    let mut cpu7 = Arm7Tdmi::new();
    cpu7.set_pc(0x1000);
    cpu7.step(&mut bus);
    assert_eq!(cpu7.pc(), 0x1004);
    assert!(!cpu7.thumb());

    // On ARMv5TE, BLX imm jumps to target and enters Thumb mode!
    let mut cpu9 = Arm946Es::new();
    cpu9.set_pc(0x1000);
    cpu9.step(&mut bus);
    assert_eq!(cpu9.pc(), 0x1108);
    assert!(cpu9.thumb());
    assert_eq!(cpu9.lr(), 0x1004);
}

#[test]
fn armv5te_ldrd_strd_and_blx_reg_and_bkpt() {
    let mut bus = TestBus::new();
    let mut cpu = Arm946Es::new();
    cpu.set_pc(0x4000);
    cpu.set_reg(0, 0x8000);
    cpu.set_reg(2, 0x1122_3344);
    cpu.set_reg(3, 0x5566_7788);
    cpu.set_reg(8, 0x4021); // Thumb target

    bus.load_arm(
        0x4000,
        &[
            // STRD R2, [R0, #8]! -> stores R2 at 0x8008, R3 at 0x800C, R0 = 0x8008
            enc::halfword_imm(true, true, true, false, 3, 0, 2, 8),
            // LDRD R4, [R0], #-8 -> loads R4=R2, R5=R3, R0 = 0x8000
            enc::halfword_imm(false, false, false, false, 2, 0, 4, 8),
            // BLX R8 -> enters Thumb at 0x4020, LR = 0x400C
            enc::blx_reg(8),
        ],
    );
    // Thumb BKPT #0x42 at 0x4020
    bus.load_thumb(0x4020, &[0xBE42]);

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(0), 0x8008);
    assert_eq!(bus.read_u32_raw(0x8008), 0x1122_3344);
    assert_eq!(bus.read_u32_raw(0x800C), 0x5566_7788);

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(0), 0x8000);
    assert_eq!(cpu.reg(4), 0x1122_3344);
    assert_eq!(cpu.reg(5), 0x5566_7788);

    cpu.step(&mut bus);
    assert!(cpu.thumb());
    assert_eq!(cpu.pc(), 0x4020);
    assert_eq!(cpu.lr(), 0x400C);

    // Thumb BKPT -> Prefetch Abort (`LR_abt = instr_addr + 4 = 0x4024`)
    cpu.step(&mut bus);
    assert_eq!(cpu.mode(), Mode::Abort);
    assert!(!cpu.thumb());
    assert_eq!(cpu.pc(), vectors::PREFETCH_ABORT);
    assert_eq!(cpu.lr(), 0x4024);
}

// ============================================================================
// 4. Memory Alignment Quirks, SWP, LDM/STM & ARMv4T vs ARMv5TE Differences
// ============================================================================

#[test]
fn unaligned_ldr_swp_ldrh_ldrsh_armv4t_vs_armv5te() {
    let mut bus = TestBus::new();
    bus.write_u32_raw(0x9000, 0xAABB_CCDD);

    // Unaligned LDR at 0x9001 -> ROR 8 -> 0xDDAA_BBCC (same on both ARM7 & ARM9)
    // Odd LDRH at 0x9001: ARM7 -> ROR 8 of 0x0000_CCDD = 0xDD00_00CC; ARM9 -> 0x0000_CCDD
    // Odd LDRSH at 0x9001: ARM7 -> sign-ext byte at 0x9001 (0xCC -> 0xFFFF_FFCC); ARM9 -> sign-ext halfword 0xCCDD (0xFFFF_CCDD)
    // SWP at 0x9002 -> reads ROR 16 (0xCCDD_AABB), writes R9 to 0x9000
    let prog = [
        enc::ldr_str_imm(true, true, false, false, true, 0, 1, 1), // LDR R1, [R0, #1]
        enc::halfword_imm(true, true, false, true, 1, 0, 2, 1),    // LDRH R2, [R0, #1]
        enc::halfword_imm(true, true, false, true, 3, 0, 3, 1),    // LDRSH R3, [R0, #1]
        enc::swp(false, 4, 5, 9),                                  // SWP R5, R9, [R4] (R4=0x9002)
    ];
    bus.load_arm(0x1000, &prog);

    let mut bus7 = bus.clone();
    let mut cpu7 = Arm7Tdmi::new();
    cpu7.set_pc(0x1000);
    cpu7.set_reg(0, 0x9000);
    cpu7.set_reg(4, 0x9002);
    cpu7.set_reg(9, 0x1234_5678);
    for _ in 0..4 {
        cpu7.step(&mut bus7);
    }
    assert_eq!(cpu7.reg(1), 0xDDAA_BBCC);
    assert_eq!(cpu7.reg(2), 0xDD00_00CC);
    assert_eq!(cpu7.reg(3), 0xFFFF_FFCC);
    assert_eq!(cpu7.reg(5), 0xCCDD_AABB);
    assert_eq!(bus7.read_u32_raw(0x9000), 0x1234_5678);

    let mut bus9 = bus;
    let mut cpu9 = Arm946Es::new();
    cpu9.set_pc(0x1000);
    cpu9.set_reg(0, 0x9000);
    cpu9.set_reg(4, 0x9002);
    cpu9.set_reg(9, 0x1234_5678);
    for _ in 0..4 {
        cpu9.step(&mut bus9);
    }
    assert_eq!(cpu9.reg(1), 0xDDAA_BBCC);
    assert_eq!(cpu9.reg(2), 0x0000_CCDD);
    assert_eq!(cpu9.reg(3), 0xFFFF_CCDD);
    assert_eq!(cpu9.reg(5), 0xCCDD_AABB);
    assert_eq!(bus9.read_u32_raw(0x9000), 0x1234_5678);
}

#[test]
fn ldm_stm_writeback_empty_rlist_and_s_bit_armv4t_vs_armv5te() {
    // 1. STMIA R1!, {R0, R1} (R1 is NOT first in rlist!)
    //    - ARM7: stores NEW R1 (base + 8)
    //    - ARM9: stores OLD R1 (base)
    let mut bus7 = TestBus::new();
    bus7.write_u32_raw(
        0x1000,
        enc::ldm_stm(false, true, false, true, false, 1, 0b0011),
    );
    let mut bus9 = bus7.clone();

    let mut cpu7 = Arm7Tdmi::new();
    cpu7.set_pc(0x1000);
    cpu7.set_reg(0, 0xAAAA);
    cpu7.set_reg(1, 0x5000);
    cpu7.step(&mut bus7);
    assert_eq!(bus7.read_u32_raw(0x5000), 0xAAAA);
    assert_eq!(bus7.read_u32_raw(0x5004), 0x5008); // NEW base on ARM7!
    assert_eq!(cpu7.reg(1), 0x5008);

    let mut cpu9 = Arm946Es::new();
    cpu9.set_pc(0x1000);
    cpu9.set_reg(0, 0xAAAA);
    cpu9.set_reg(1, 0x5000);
    cpu9.step(&mut bus9);
    assert_eq!(bus9.read_u32_raw(0x5000), 0xAAAA);
    assert_eq!(bus9.read_u32_raw(0x5004), 0x5000); // OLD base on ARM9!
    assert_eq!(cpu9.reg(1), 0x5008);

    // 2. STMIA R0!, {R0, R1} (R0 IS first in rlist) -> OLD base on BOTH ARM7 and ARM9
    let mut bus7 = TestBus::new();
    bus7.write_u32_raw(
        0x1000,
        enc::ldm_stm(false, true, false, true, false, 0, 0b0011),
    );
    cpu7.set_pc(0x1000);
    cpu7.set_reg(0, 0x5000);
    cpu7.set_reg(1, 0xBBBB);
    cpu7.step(&mut bus7);
    assert_eq!(bus7.read_u32_raw(0x5000), 0x5000);
    assert_eq!(cpu7.reg(0), 0x5008);

    // 3. LDMIA with Rn in rlist + writeback:
    //    a) LDMIA R0!, {R0, R1} (R0 NOT last): ARM7 = loaded; ARM9 = writeback (base+8)!
    //    b) LDMIA R1!, {R0, R1} (R1 IS last, >=2 regs): BOTH ARM7 & ARM9 = loaded!
    //    c) LDMIA R0!, {R0} (R0 ONLY reg): ARM7 = loaded; ARM9 = writeback (base+4)!
    let mut bus = TestBus::new();
    bus.write_u32_raw(0x6000, 0x1111_1111);
    bus.write_u32_raw(0x6004, 0x2222_2222);
    bus.load_arm(
        0x1000,
        &[
            enc::ldm_stm(false, true, false, true, true, 0, 0b0011), // (a)
            enc::ldm_stm(false, true, false, true, true, 1, 0b0011), // (b)
            enc::ldm_stm(false, true, false, true, true, 0, 0b0001), // (c)
        ],
    );

    let mut cpu7 = Arm7Tdmi::new();
    cpu7.set_pc(0x1000);
    cpu7.set_reg(0, 0x6000);
    cpu7.step(&mut bus);
    assert_eq!(cpu7.reg(0), 0x1111_1111); // ARM7 no writeback
    cpu7.set_reg(1, 0x6000);
    cpu7.step(&mut bus);
    assert_eq!(cpu7.reg(1), 0x2222_2222); // ARM7 no writeback
    cpu7.set_reg(0, 0x6000);
    cpu7.step(&mut bus);
    assert_eq!(cpu7.reg(0), 0x1111_1111); // ARM7 no writeback

    let mut cpu9 = Arm946Es::new();
    cpu9.set_pc(0x1000);
    cpu9.set_reg(0, 0x6000);
    cpu9.step(&mut bus);
    assert_eq!(cpu9.reg(0), 0x6008); // ARM9 writeback (not last)
    cpu9.set_reg(1, 0x6000);
    cpu9.step(&mut bus);
    assert_eq!(cpu9.reg(1), 0x2222_2222); // ARM9 NO writeback (last of >=2)
    cpu9.set_reg(0, 0x6000);
    cpu9.step(&mut bus);
    assert_eq!(cpu9.reg(0), 0x6004); // ARM9 writeback (only reg)

    // 4. Empty rlist: ARM7 stores PC+12 & base+=0x40; ARM9 skips transfer & base+=0x40
    let mut bus7 = TestBus::new();
    bus7.write_u32_raw(0x1000, enc::ldm_stm(false, true, false, true, false, 0, 0));
    let mut bus9 = bus7.clone();
    cpu7.set_pc(0x1000);
    cpu7.set_reg(0, 0x7000);
    cpu7.step(&mut bus7);
    assert_eq!(bus7.read_u32_raw(0x7000), 0x100C);
    assert_eq!(cpu7.reg(0), 0x7040);

    cpu9.set_pc(0x1000);
    cpu9.set_reg(0, 0x7000);
    cpu9.step(&mut bus9);
    assert_eq!(bus9.read_u32_raw(0x7000), 0); // untouched on ARM9
    assert_eq!(cpu9.reg(0), 0x7040);

    // 5. LDM/STM with S bit (`^`): User-bank access in IRQ mode + LDM {PC}^ CPSR restore
    let mut bus = TestBus::new();
    let mut cpu = Arm946Es::new();
    cpu.set_mode(Mode::User);
    cpu.set_sp(0xAAAA_0000);
    cpu.set_lr(0xBBBB_0000);
    cpu.set_mode(Mode::Irq);
    cpu.set_sp(0x8000);
    cpu.set_spsr(Mode::User.bits() | cpsr::Z | cpsr::T);
    // STMIA SP, {SP, LR}^ -> stores USER SP & LR at 0x8000..0x8008!
    // LDMIA SP!, {R0, PC}^ -> loads R0, PC, writes back SP_irq=0x8008 BEFORE switching to User Thumb!
    bus.load_arm(
        0x1000,
        &[
            enc::ldm_stm(false, true, true, false, false, 13, (1 << 13) | (1 << 14)),
            enc::ldm_stm(false, true, true, true, true, 13, (1 << 0) | (1 << 15)),
        ],
    );
    cpu.set_pc(0x1000);
    cpu.step(&mut bus);
    assert_eq!(bus.read_u32_raw(0x8000), 0xAAAA_0000);
    assert_eq!(bus.read_u32_raw(0x8004), 0xBBBB_0000);

    bus.write_u32_raw(0x8000, 0x1357_2468);
    bus.write_u32_raw(0x8004, 0x2002); // Thumb return target
    cpu.step(&mut bus);
    assert_eq!(cpu.mode(), Mode::User);
    assert!(cpu.thumb());
    assert!(cpu.get_flag(cpsr::Z));
    assert_eq!(cpu.reg(0), 0x1357_2468);
    assert_eq!(cpu.pc(), 0x2002);
    assert_eq!(cpu.sp(), 0xAAAA_0000); // User SP untouched!
    assert_eq!(cpu.banked_sp_lr(Mode::Irq)[0], 0x8008); // IRQ SP got writeback!
}

#[test]
fn ldr_pc_and_ldm_pc_interworking_armv4t_vs_armv5te_and_cp15_l4() {
    let mut bus = TestBus::new();
    bus.write_u32_raw(0x5000, 0x2003); // bit 0 = 1 (Thumb target)
    bus.write_u32_raw(0x5004, 0x2007); // bit 0 = 1 (Thumb target)
    bus.load_arm(
        0x1000,
        &[
            enc::ldr_str_imm(true, true, false, false, true, 0, 15, 0), // LDR PC, [R0]
            enc::ldm_stm(false, true, false, false, true, 0, 1 << 15),  // LDMIA R0, {PC}
        ],
    );

    // ARMv4T: LDR PC never sets T bit (PC aligned to !3 = 0x2000)
    let mut cpu7 = Arm7Tdmi::new();
    cpu7.set_pc(0x1000);
    cpu7.set_reg(0, 0x5000);
    cpu7.step(&mut bus);
    assert!(!cpu7.thumb());
    assert_eq!(cpu7.pc(), 0x2000);

    // ARMv4T: LDM {PC} never sets T bit
    cpu7.set_pc(0x1004);
    cpu7.step(&mut bus);
    assert!(!cpu7.thumb());
    assert_eq!(cpu7.pc(), 0x2000);

    // ARMv5TE (L4 = 0): LDR PC sets T=1, PC=0x2002!
    let mut cpu9 = Arm946Es::new();
    cpu9.set_pc(0x1000);
    cpu9.set_reg(0, 0x5000);
    cpu9.step(&mut bus);
    assert!(cpu9.thumb());
    assert_eq!(cpu9.pc(), 0x2002);

    // ARMv5TE (L4 = 0): LDM {PC} sets T=1, PC=0x2006!
    cpu9.set_thumb(false);
    cpu9.set_pc(0x1004);
    cpu9.set_reg(0, 0x5004);
    cpu9.step(&mut bus);
    assert!(cpu9.thumb());
    assert_eq!(cpu9.pc(), 0x2006);

    // ARMv5TE with CP15 CR1.bit15 (L4 = 1): behaves like ARMv4T (T unchanged)!
    cpu9.set_thumb(false);
    cpu9.cp15_mut().set_control(cp15_ctrl::DISABLE_TBIT_LOAD_PC);
    cpu9.set_pc(0x1000);
    cpu9.set_reg(0, 0x5000);
    cpu9.step(&mut bus);
    assert!(!cpu9.thumb());
    assert_eq!(cpu9.pc(), 0x2000);
}

// ============================================================================
// 5. Complete Thumb Formats 1–19 + ARMv5TE BLX
// ============================================================================

#[test]
fn thumb_all_formats_1_to_19_and_v5_interworking() {
    let mut bus = TestBus::new();
    let mut cpu = Arm946Es::new();
    cpu.set_thumb(true);
    cpu.set_pc(0x1000);
    cpu.set_sp(0x8000);

    // Literal pool at 0x1040
    bus.write_u32_raw(0x1040, 0xDEAD_BEEF);
    bus.write_u32_raw(0x7FFC, 0xCAFE_BABE);

    let thumb_prog: &[u16] = &[
        0x2010, // [0x1000] F3: MOV R0, #0x10
        0x0081, // [0x1002] F1: LSL R1, R0, #2 -> 0x40
        0x1842, // [0x1004] F2: ADD R2, R0, R1 -> 0x50
        0x1E93, // [0x1006] F2: SUB R3, R2, #2 -> 0x4E
        0x4053, // [0x1008] F4: EOR R3, R2 -> 0x1E
        0x425B, // [0x100A] F4: NEG R3, R3 -> -0x1E
        0x4343, // [0x100C] F4: MUL R3, R0 -> -0x1E0
        0x4680, // [0x100E] F5: MOV R8, R0 -> R8 = 0x10
        0x4442, // [0x1010] F5: ADD R2, R8 -> R2 = 0x60
        0x4C0A, // [0x1012] F6: LDR R4, [PC, #0x28] -> ((0x1012+4)&!3)+0x28 = 0x1014+0x28=0x103C? wait 0x1040 is +0x2C (11)
        0xB082, // [0x1014] F13: SUB SP, #8 -> SP = 0x7FF8
        0x9200, // [0x1016] F11: STR R2, [SP, #0]
        0x9D00, // [0x1018] F11: LDR R5, [SP, #0] -> 0x60
        0xA601, // [0x101A] F12: ADD R6, PC, #4 -> ((0x101A+4)&!3)+4 = 0x101C+4 = 0x1020
        0xB403, // [0x101C] F14: PUSH {R0, R1} -> SP = 0x7FF0
        0xBC0C, // [0x101E] F14: POP {R2, R3} -> R2=0x10, R3=0x40, SP=0x7FF8
        0x6033, // [0x1020] F9: STR R3, [R6, #0]? Use R7 as RAM ptr instead (set below)
    ];
    // Adjust PC-rel load offset at 0x1012 to hit 0x1040: ((0x1012+4)&!3) = 0x1014 -> +0x2C (word 11 -> 0x4C0B)
    let mut prog = thumb_prog.to_vec();
    prog[9] = 0x4C0B;
    prog[16] = 0xB002; // F13: ADD SP, #8 -> SP = 0x8000
    bus.load_thumb(0x1000, &prog);

    for _ in 0..prog.len() {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.reg(0), 0x10);
    assert_eq!(cpu.reg(1), 0x40);
    assert_eq!(cpu.reg(2), 0x10);
    assert_eq!(cpu.reg(3), 0x40);
    assert_eq!(cpu.reg(4), 0xDEAD_BEEF);
    assert_eq!(cpu.reg(5), 0x60);
    assert_eq!(cpu.reg(6), 0x1020);
    assert_eq!(cpu.reg(8), 0x10);
    assert_eq!(cpu.sp(), 0x8000);

    // Formats 7, 8, 9, 10, 15, 16, 17, 18, 19 (BL + ARMv5TE BLX suffix + POP {PC})
    cpu.set_pc(0x2000);
    cpu.set_reg(0, 0x9000); // base
    cpu.set_reg(1, 0x0004); // offset
    cpu.set_reg(2, 0x1234_80FE);
    let prog2: &[u16] = &[
        0x5042, // [0x2000] F7: STR R2, [R0, R1] -> [0x9004] = 0x1234_80FE
        0x5242, // [0x2002] F8: STRH R2, [R0, R1] -> [0x9004] low16 = 0x80FE
        0x5643, // [0x2004] F8: LDRSB R3, [R0, R1] -> 0xFFFF_FFFE (-2)
        0x5E44, // [0x2006] F8: LDRSH R4, [R0, R1] -> 0xFFFF_80FE
        0x8002, // [0x2008] F10: STRH R2, [R0, #0]
        0x8805, // [0x200A] F10: LDRH R5, [R0, #0] -> 0x80FE
        0xC006, // [0x200C] F15: STMIA R0!, {R1, R2} -> [0x9000]=4, [0x9004]=R2, R0=0x9008
        0x2000, // [0x200E] F3: MOV R0, #0 (Z=1)
        0xD001, // [0x2010] F16: BEQ +2 -> 0x2010+4+2 = 0x2016
        0x20FF, // [0x2012] skipped
        0x20FF, // [0x2014] skipped
        0xE001, // [0x2016] F18: B +2 -> 0x2016+4+2 = 0x201C
        0x20FF, // [0x2018] skipped
        0x20FF, // [0x201A] skipped
        0xF000, // [0x201C] F19a: BL prefix (+0) -> LR = 0x2020
        0xE810, // [0x201E] F19c: ARMv5TE BLX suffix (+0x20) -> ARM @ 0x2040, LR = 0x2021!
    ];
    bus.load_thumb(0x2000, prog2);
    // ARM code at 0x2040: BX LR (returns to Thumb @ 0x2020!)
    bus.load_arm(0x2040, &[enc::bx(14)]);
    // Thumb at 0x2020: PUSH {R7} / POP {PC} to ARM target
    bus.load_thumb(0x2020, &[0xBD00]); // POP {PC}
    cpu.set_sp(0x7F00);
    bus.write_u32_raw(0x7F00, 0x3000); // bit 0 == 0 -> ARMv5TE POP {PC} switches to ARM!

    for _ in 0..12 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.reg(3), 0xFFFF_FFFE);
    assert_eq!(cpu.reg(4), 0xFFFF_80FE);
    assert_eq!(cpu.reg(5), 0x80FE);
    assert_eq!(cpu.reg(0), 0);
    // After BLX suffix at 0x201E -> should be in ARM at 0x2040 with LR = 0x2021
    assert!(!cpu.thumb());
    assert_eq!(cpu.pc(), 0x2040);
    assert_eq!(cpu.lr(), 0x2021);

    // BX LR -> back to Thumb at 0x2020
    cpu.step(&mut bus);
    assert!(cpu.thumb());
    assert_eq!(cpu.pc(), 0x2020);

    // Thumb POP {PC} on ARMv5TE with bit 0 = 0 -> switches to ARM at 0x3000!
    cpu.step(&mut bus);
    assert!(!cpu.thumb());
    assert_eq!(cpu.pc(), 0x3000);
}

// ============================================================================
// 6. All 7 Privilege Modes, Banked Registers, Exceptions & HLE SWI
// ============================================================================

#[test]
fn all_7_privilege_modes_banked_regs_and_exceptions() {
    let mut cpu = Arm946Es::new();

    // Seed unique SP/LR in every distinct mode + FIQ R8..R12
    let modes = [
        (Mode::User, 0x1000_0000u32),
        (Mode::Fiq, 0x2000_0000),
        (Mode::Irq, 0x3000_0000),
        (Mode::Supervisor, 0x4000_0000),
        (Mode::Abort, 0x5000_0000),
        (Mode::Undefined, 0x6000_0000),
    ];

    for &(m, base) in &modes {
        cpu.set_mode(m);
        cpu.set_sp(base | 0x13);
        cpu.set_lr(base | 0x14);
        if m == Mode::Fiq {
            for r in 8..13 {
                cpu.set_reg(r, 0xF100 | (r as u32));
            }
        } else if m == Mode::User {
            for r in 8..13 {
                cpu.set_reg(r, 0xA000 | (r as u32));
            }
        }
        if m != Mode::User {
            cpu.set_spsr(base | 0x10);
        }
    }

    // System mode shares registers with User mode!
    cpu.set_mode(Mode::System);
    assert_eq!(cpu.sp(), 0x1000_0013);
    assert_eq!(cpu.lr(), 0x1000_0014);
    assert_eq!(cpu.reg(8), 0xA008);
    assert_eq!(cpu.spsr(), None);

    // Verify all 6 distinct banks retained exact independent values
    for &(m, base) in &modes {
        cpu.set_mode(m);
        assert_eq!(cpu.sp(), base | 0x13, "SP mismatch in {m:?}");
        assert_eq!(cpu.lr(), base | 0x14, "LR mismatch in {m:?}");
        if m == Mode::Fiq {
            assert_eq!(cpu.reg(8), 0xF108);
            assert_eq!(cpu.reg(12), 0xF10C);
        } else {
            assert_eq!(cpu.reg(8), 0xA008);
            assert_eq!(cpu.reg(12), 0xA00C);
        }
    }

    // Verify User mode cannot modify CPSR control bits via MSR CPSR_c, but CAN modify flags!
    let mut bus = TestBus::new();
    cpu.set_cpsr(Mode::User.bits()); // I=0, F=0, User mode
    cpu.set_pc(0x1000);
    bus.load_arm(
        0x1000,
        &[
            enc::msr_imm(false, 0x1, 0, Mode::Supervisor.bits() | cpsr::I), // blocked in USR!
            enc::msr_imm(false, 0x8, 4, 0xF0), // NZCV = 0xF0.rotate_right(8) = 0xF000_0000 (allowed in USR!)
            enc::mrs(false, 3),                // MRS R3, CPSR
            enc::mrs(true, 4),                 // MRS R4, SPSR (in USR -> reads CPSR!)
        ],
    );
    cpu.step(&mut bus);
    assert_eq!(cpu.mode(), Mode::User);
    assert!(!cpu.get_flag(cpsr::I));
    cpu.step(&mut bus);
    assert_eq!(cpu.cpsr() & cpsr::NZCV, cpsr::NZCV);
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(3), cpu.cpsr());
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(4), cpu.cpsr());

    // Verify privileged MSR (register) writing SPSR and CPSR + `SUBS PC, LR, #4` exception return!
    cpu.set_cpsr(Mode::Supervisor.bits() | cpsr::I);
    cpu.set_reg(5, Mode::User.bits() | cpsr::C);
    cpu.set_lr(0x0200_5004);
    cpu.set_pc(0x1020);
    bus.load_arm(
        0x1020,
        &[
            enc::msr_reg(true, 0x9, 5),                // MSR SPSR_fc, R5
            enc::mrs(true, 6),                         // MRS R6, SPSR
            enc::dp_imm(0xE, 0x2, true, 14, 15, 0, 4), // SUBS PC, LR, #4 -> returns to User @ 0x0200_5000 with C=1!
        ],
    );
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.reg(6), Mode::User.bits() | cpsr::C);
    cpu.step(&mut bus);
    assert_eq!(cpu.mode(), Mode::User);
    assert!(cpu.get_flag(cpsr::C));
    assert!(!cpu.get_flag(cpsr::I));
    assert_eq!(cpu.pc(), 0x0200_5000);

    // Exceptions with CP15 High Vectors (`0xFFFF_0000`) vs Low Vectors (`0x0000_0000`)
    cpu.cp15_mut().set_high_vectors(true);
    cpu.set_cpsr(Mode::System.bits()); // I=0, F=0
    cpu.set_pc(0x0200_1234);

    // FIQ has higher priority than IRQ when both lines are asserted
    cpu.set_irq_line(true);
    cpu.set_fiq_line(true);
    cpu.step(&mut bus);
    assert_eq!(cpu.mode(), Mode::Fiq);
    assert_eq!(cpu.pc(), 0xFFFF_001C);
    assert_eq!(cpu.lr(), 0x0200_1238);
    assert!(cpu.get_flag(cpsr::I) && cpu.get_flag(cpsr::F));

    // IRQ with low vectors
    cpu.cp15_mut().set_high_vectors(false);
    cpu.set_fiq_line(false);
    cpu.set_cpsr(Mode::System.bits());
    cpu.set_pc(0x0200_2000);
    cpu.step(&mut bus);
    assert_eq!(cpu.mode(), Mode::Irq);
    assert_eq!(cpu.pc(), 0x0000_0018);
    assert_eq!(cpu.lr(), 0x0200_2004);

    // Explicit DataAbort & Reset
    cpu.set_irq_line(false);
    cpu.set_pc(0x0200_3000);
    cpu.raise_exception(&mut bus, Exception::DataAbort);
    assert_eq!(cpu.mode(), Mode::Abort);
    assert_eq!(cpu.pc(), vectors::DATA_ABORT);
    assert_eq!(cpu.lr(), 0x0200_3008);

    // SWI: HLE handled vs hardware BIOS fallback
    bus.write_u32_raw(0x0200_4000, enc::swi(0x06_0000));
    bus.swi_handled = true;
    cpu.set_cpsr(Mode::System.bits());
    cpu.set_pc(0x0200_4000);
    cpu.step(&mut bus);
    assert_eq!(cpu.mode(), Mode::System);
    assert_eq!(cpu.pc(), 0x0200_4004);
    assert_eq!(bus.swi_log, vec![0x06_0000]);

    bus.swi_handled = false;
    cpu.cp15_mut().set_high_vectors(true);
    cpu.set_pc(0x0200_4000);
    cpu.step(&mut bus);
    assert_eq!(cpu.mode(), Mode::Supervisor);
    assert_eq!(cpu.pc(), 0xFFFF_0008);
    assert_eq!(cpu.lr(), 0x0200_4004);
}

// ============================================================================
// 7. CP15 System Control Coprocessor (ARM946E-S)
// ============================================================================

#[test]
fn cp15_control_tcm_wfi_and_cache_invalidation() {
    let mut bus = TestBus::new();
    let mut cpu = Arm946Es::new();
    cpu.set_pc(0x1000);

    // 1. Read CR0 ID, Cache Type, TCM Size via MRC
    // 2. Configure CR9 DTCM at 0x027C_0000 / 16 KiB (0x027C_000A) and ITCM 32 MiB (0x0000_0020)
    // 3. Configure CR1 enabling High Vectors + ITCM + DTCM + I/D Cache
    // 4. Execute CR7 I-cache invalidate (bumps cache epoch!)
    // 5. Execute CR7 WFI (`MCR p15, 0, R0, c7, c0, 4`) -> sets halted = true!
    cpu.set_reg(4, 0x027C_000A); // DTCM: base=0x027C_0000, vsize=5 -> 16 KiB
    cpu.set_reg(5, 0x0000_0020); // ITCM: base=0x0000_0000, vsize=16 -> 32 MiB
    cpu.set_reg(
        6,
        cp15_ctrl::HIGH_VECTORS
            | cp15_ctrl::DTCM_ENABLE
            | cp15_ctrl::ITCM_ENABLE
            | cp15_ctrl::ICACHE_ENABLE
            | cp15_ctrl::DCACHE_ENABLE,
    );

    bus.load_arm(
        0x1000,
        &[
            enc::mrc_mcr(true, 15, 0, 0, 0, 0, 0),  // MRC Main ID -> R0
            enc::mrc_mcr(true, 15, 0, 0, 1, 1, 0),  // MRC Cache Type -> R1
            enc::mrc_mcr(true, 15, 0, 0, 2, 2, 0),  // MRC TCM Size -> R2
            enc::mrc_mcr(false, 15, 0, 9, 4, 0, 1), // MCR DTCM reg
            enc::mrc_mcr(false, 15, 0, 9, 5, 1, 1), // MCR ITCM reg
            enc::mrc_mcr(false, 15, 0, 1, 6, 0, 0), // MCR CR1 Control
            enc::mrc_mcr(false, 15, 0, 7, 0, 0, 5), // MCR Invalidate I-cache
            enc::mrc_mcr(false, 15, 0, 7, 0, 4, 0), // MCR WFI (Halt)
            enc::dp_imm(0xE, 0xD, false, 0, 7, 0, 0x77), // MOV R7, #0x77 (after wake!)
        ],
    );

    for _ in 0..7 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.reg(0), ARM946ES_MAIN_ID);
    assert_eq!(cpu.reg(1), ARM946ES_CACHE_TYPE);
    assert_eq!(cpu.reg(2), ARM946ES_TCM_SIZE);
    assert!(cpu.cp15().high_vectors());
    assert_eq!(cpu.cp15().exception_base(), 0xFFFF_0000);
    assert!(cpu.cp15().dtcm_enabled());
    assert_eq!(cpu.cp15().dtcm_base(), 0x027C_0000);
    assert_eq!(cpu.cp15().dtcm_size(), 16 * 1024);
    assert!(cpu.cp15().contains_dtcm(0x027C_3FFF));
    assert!(!cpu.cp15().contains_dtcm(0x027C_4000));
    assert!(cpu.cp15().itcm_enabled());
    assert_eq!(cpu.cp15().itcm_base(), 0);
    assert_eq!(cpu.cp15().itcm_size(), 32 * 1024 * 1024);
    assert!(cpu.cp15().contains_itcm(0x01FF_FFFF));
    assert!(!cpu.cp15().contains_itcm(0x0200_0000));
    assert_eq!(bus.cp15_write_log.len(), 4);

    // Verify NDS direct-boot preset helper
    let nds_cp15 = Cp15::new_nds_direct_boot();
    assert!(nds_cp15.high_vectors() && nds_cp15.dtcm_enabled() && nds_cp15.itcm_enabled());
    assert_eq!(nds_cp15.dtcm_base(), 0x027C_0000);
    assert_eq!(nds_cp15.dtcm_size(), 16 * 1024);

    // Execute WFI -> CPU enters halted state!
    cpu.step(&mut bus);
    assert!(cpu.halted());
    assert_eq!(cpu.pc(), 0x1020);

    // While halted with no IRQ/FIQ, `step_block(250)` cleanly idle-skips all 250 cycles in O(1)!
    let prev_cycles = cpu.cycles();
    let skipped = cpu.step_block(&mut bus, 250);
    assert_eq!(skipped, 250);
    assert_eq!(cpu.cycles(), prev_cycles + 250);
    assert!(cpu.halted());

    // Asserting IRQ wakes WFI EVEN WHEN `CPSR.I == 1` (masked!), resuming right at 0x1020!
    assert!(cpu.get_flag(cpsr::I));
    cpu.set_irq_line(true);
    cpu.step(&mut bus);
    assert!(!cpu.halted());
    assert_eq!(cpu.reg(7), 0x77);
    assert_eq!(cpu.pc(), 0x1024);
}

// ============================================================================
// 8. Disassembler, CpuArmTrace & Guest-Only Serde SaveState
// ============================================================================

#[test]
fn disassembler_arm_and_thumb_and_trace() {
    let mut bus = TestBus::new();
    let arm_samples: &[(u32, &str)] = &[
        (enc::dp_imm(0xE, 0x4, false, 1, 0, 0, 4), "ADD R0, R1, #0x4"),
        (
            enc::dp_imm(0x0, 0xD, true, 0, 2, 0, 0xFF),
            "MOVEQS R2, #0xFF",
        ),
        (enc::branch(0xE, true, 0x10), "BL 0x00001018"),
        (enc::bx(14), "BX LR"),
        (enc::clz(0, 1), "CLZ R0, R1"),
        (enc::dsp_sat(0, 0, 1, 2), "QADD R0, R1, R2"),
        (
            enc::ldm_stm(false, true, false, true, true, 13, 0x800F),
            "LDMIA SP!, {R0-R3, PC}",
        ),
        (
            enc::mrc_mcr(false, 15, 0, 7, 0, 4, 0),
            "MCR p15, 0, R0, c7, c0, 4",
        ),
    ];
    for &(word, expected) in arm_samples {
        let d = disassemble_arm_word(0x1000, word, true);
        assert_eq!(d.len, 4);
        assert_eq!(d.format_text(), expected);
    }

    let thumb_samples: &[(u16, &str)] = &[
        (0x2010, "MOV R0, #0x10"),
        (0x0081, "LSL R1, R0, #2"),
        (0x4770, "BX LR"),
        (0x4780, "BLX R0"),
        (0xB503, "PUSH {R0-R1, LR}"),
        (0xBD03, "POP {R0-R1, PC}"),
        (0xDF06, "SWI 0x6"),
        (0xBE42, "BKPT #0x42"),
    ];
    for &(hw, expected) in thumb_samples {
        let d = disassemble_thumb_halfword(0x2000, hw, true);
        assert_eq!(d.len, 2);
        assert_eq!(d.format_text(), expected);
    }

    // Convenience `disassemble` + `step_with_trace`
    bus.write_u32_raw(0x1000, enc::dp_imm(0xE, 0x4, false, 1, 0, 0, 4));
    let mut cpu = Arm946Es::new();
    cpu.set_pc(0x1000);
    cpu.set_reg(1, 10);
    assert_eq!(disassemble(&cpu, &bus).format_text(), "ADD R0, R1, #0x4");
    let (cyc, trace) = cpu.step_with_trace(&mut bus);
    assert_eq!(cyc, 1);
    assert_eq!(trace.pc, 0x1000);
    assert_eq!(trace.regs[1], 10);
    assert_eq!(cpu.reg(0), 14);
}

#[cfg(feature = "serde")]
#[test]
fn serde_guest_only_savestate_never_serializes_block_cache() {
    let mut bus = TestBus::new();
    // Tight loop: ADD R0, R0, #1; SUBS R1, R1, #1; BNE -12
    bus.load_arm(
        0x1000,
        &[
            enc::dp_imm(0xE, 0x4, false, 0, 0, 0, 1),
            enc::dp_imm(0xE, 0x2, true, 1, 1, 0, 1),
            enc::branch(0x1, false, -16),
        ],
    );

    let mut cpu = Arm946Es::new();
    cpu.set_pc(0x1000);
    cpu.set_reg(1, 20);
    cpu.cp15_mut().set_high_vectors(true);

    // Warm up the decoded block cache!
    cpu.step_block(&mut bus, 30);
    assert!(cpu.executor().hits() > 0, "block cache should have hits");

    // Serialize CPU -> JSON must NOT contain any block cache fields!
    let json = serde_json::to_string(&cpu).expect("serialize Arm946Es");
    assert!(!json.contains("entries"));
    assert!(!json.contains("page_gens"));
    assert!(!json.contains("hits"));

    // Deserialize -> fresh empty cache, exact guest state equality!
    let mut restored: Arm946Es = serde_json::from_str(&json).expect("deserialize Arm946Es");
    assert_eq!(cpu, restored);
    assert_eq!(restored.executor().hits(), 0);
    assert_eq!(restored.executor().misses(), 0);

    // Continue running both original and restored CPUs -> identical execution!
    let c1 = cpu.step_block(&mut bus, 100);
    let c2 = restored.step_block(&mut bus, 100);
    assert_eq!(c1, c2);
    assert_eq!(cpu, restored);
    assert!(restored.executor().hits() > 0);
}

// ============================================================================
// 9. Bit-Exact Parity: Single-Step Interpreter vs DecodedBlockCache (+ SMC!)
// ============================================================================

fn assert_cpu_parity<A: ArmArch>(
    interp: &CpuArm<A, InterpreterExecutor>,
    cached: &CpuArm<A, DecodedBlockCache>,
    bus_interp: &TestBus,
    bus_cached: &TestBus,
    label: &str,
) {
    assert_eq!(interp.regs(), cached.regs(), "regs mismatch ({label})");
    assert_eq!(interp.cpsr(), cached.cpsr(), "CPSR mismatch ({label})");
    assert_eq!(
        interp.fiq_regs(),
        cached.fiq_regs(),
        "FIQ regs mismatch ({label})"
    );
    for mode in [Mode::Supervisor, Mode::Abort, Mode::Irq, Mode::Undefined] {
        assert_eq!(
            interp.banked_sp_lr(mode),
            cached.banked_sp_lr(mode),
            "banked {mode:?} mismatch ({label})"
        );
        assert_eq!(
            interp.spsr_of_mode(mode),
            cached.spsr_of_mode(mode),
            "SPSR {mode:?} mismatch ({label})"
        );
    }
    assert_eq!(interp.cp15(), cached.cp15(), "CP15 mismatch ({label})");
    assert_eq!(
        interp.halted(),
        cached.halted(),
        "halted mismatch ({label})"
    );
    assert_eq!(
        interp.cycles(),
        cached.cycles(),
        "cycles mismatch ({label})"
    );
    assert_eq!(bus_interp.mem, bus_cached.mem, "RAM mismatch ({label})");
    assert_eq!(
        bus_interp.idle_count, bus_cached.idle_count,
        "idle cycles mismatch ({label})"
    );
}

#[test]
fn bit_exact_parity_interpreter_vs_decoded_block_cache_arm_and_thumb() {
    let mut bus_template = TestBus::new();
    // Mixed ARM + Thumb loop program with arithmetic, multiplies, memory R/W, and interworking:
    // ARM at 0x0200_0000:
    //   0x00: ADD R0, R0, R2
    //   0x04: MUL R3, R0, R2
    //   0x08: STR R3, [R4], #4
    //   0x0C: BLX 0x0200_0100 (Thumb helper!)
    //   0x10: SUBS R1, R1, #1
    //   0x14: BNE 0x0200_0000
    //   0x18: B 0x0200_0018 (halt loop)
    bus_template.load_arm(
        0x0200_0000,
        &[
            enc::dp_reg_imm_shift(0xE, 0x4, false, 0, 0, 0, 0, 2),
            enc::mul(false, false, 3, 0, 2, 0),
            enc::ldr_str_imm(false, true, false, false, false, 4, 3, 4),
            enc::blx_imm(0x0F4), // 0x0200_000C + 8 + 0xF4 = 0x0200_0108? Wait: 0x0C+8 = 0x14 -> +0xEC = 0x100!
            enc::dp_imm(0xE, 0x2, true, 1, 1, 0, 1),
            enc::branch(0x1, false, -28), // 0x14 + 8 - 28 = 0x00
            enc::branch(0xE, false, -8),  // self-loop
        ],
    );
    // Fix BLX offset from 0x0200_000C to 0x0200_0100: target - (0x0C + 8) = 0xEC
    bus_template.write_u32_raw(0x0200_000C, enc::blx_imm(0xEC));

    // Thumb helper at 0x0200_0100:
    //   ADD R2, #3
    //   EOR R0, R2
    //   BX LR
    bus_template.load_thumb(0x0200_0100, &[0x3203, 0x4050, 0x4770]);

    // Test across multiple quantum slice sizes including awkward mid-block cuts!
    for &quantum in &[1u32, 3, 7, 17, 64] {
        let mut bus_i = bus_template.clone();
        let mut bus_c = bus_template.clone();

        let mut cpu_i: CpuArm<ArmV5TE, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut cpu_c: CpuArm<ArmV5TE, DecodedBlockCache> = CpuArm::new();
        cpu_i.set_pc(0x0200_0000);
        cpu_i.set_reg(1, 12);
        cpu_i.set_reg(2, 5);
        cpu_i.set_reg(4, 0x0201_0000);

        cpu_c.set_pc(0x0200_0000);
        cpu_c.set_reg(1, 12);
        cpu_c.set_reg(2, 5);
        cpu_c.set_reg(4, 0x0201_0000);

        for slice in 0..40 {
            let ci = cpu_i.step_block(&mut bus_i, quantum);
            let cc = cpu_c.step_block(&mut bus_c, quantum);
            assert_eq!(
                ci, cc,
                "slice cycle mismatch quantum={quantum} slice={slice}"
            );
            assert_cpu_parity(&cpu_i, &cpu_c, &bus_i, &bus_c, "arm+thumb loop");
        }
        assert!(cpu_c.executor().hits() > 0, "expected block cache hits");
    }
}

#[test]
fn decoded_block_cache_self_modifying_code_and_explicit_page_invalidation() {
    let mut bus_template = TestBus::new();

    // Scenario A: In-block same-page SMC!
    // At 0x0200_0000:
    //   0x00: STR R5, [R6]   (overwrites instruction at 0x0200_0008 on SAME page!)
    //   0x04: ADD R0, R0, #1
    //   0x08: MOV R1, #0x11  (will be overwritten to MOV R1, #0x99!)
    //   0x0C: B 0x0200_000C  (loop)
    let mov_r1_11 = enc::dp_imm(0xE, 0xD, false, 0, 1, 0, 0x11);
    let mov_r1_99 = enc::dp_imm(0xE, 0xD, false, 0, 1, 0, 0x99);
    bus_template.load_arm(
        0x0200_0000,
        &[
            enc::ldr_str_imm(true, true, false, false, false, 6, 5, 0),
            enc::dp_imm(0xE, 0x4, false, 0, 0, 0, 1),
            mov_r1_11,
            enc::branch(0xE, false, -8),
        ],
    );

    let mut bus_i = bus_template.clone();
    let mut bus_c = bus_template;
    let mut cpu_i: CpuArm<ArmV5TE, InterpreterExecutor> =
        CpuArm::with_executor(InterpreterExecutor);
    let mut cpu_c: CpuArm<ArmV5TE, DecodedBlockCache> = CpuArm::new();

    // First execute with R6 pointing to scratch RAM (warms block 0x0200_0000 with `MOV R1, #0x11`)
    cpu_i.set_pc(0x0200_0000);
    cpu_i.set_reg(5, mov_r1_99);
    cpu_i.set_reg(6, 0x0201_0000);
    cpu_c.set_pc(0x0200_0000);
    cpu_c.set_reg(5, mov_r1_99);
    cpu_c.set_reg(6, 0x0201_0000);
    cpu_i.step_block(&mut bus_i, 10);
    cpu_c.step_block(&mut bus_c, 10);
    assert_eq!(cpu_c.reg(1), 0x11);
    assert_cpu_parity(&cpu_i, &cpu_c, &bus_i, &bus_c, "pre-SMC");

    // Now point R6 to 0x0200_0008 (in-block SMC!) and re-run from 0x0200_0000
    cpu_i.set_pc(0x0200_0000);
    cpu_i.set_reg(6, 0x0200_0008);
    cpu_c.set_pc(0x0200_0000);
    cpu_c.set_reg(6, 0x0200_0008);

    cpu_i.step_block(&mut bus_i, 10);
    cpu_c.step_block(&mut bus_c, 10);
    assert_eq!(cpu_c.reg(1), 0x99, "in-block SMC must execute new opcode");
    assert_cpu_parity(&cpu_i, &cpu_c, &bus_i, &bus_c, "in-block SMC");

    // Scenario B: External DMA write to page + explicit `invalidate_page(page_addr)`
    let mov_r1_42 = enc::dp_imm(0xE, 0xD, false, 0, 1, 0, 0x42);
    bus_i.write_u32_raw(0x0200_0008, mov_r1_42);
    bus_c.write_u32_raw(0x0200_0008, mov_r1_42);
    cpu_c.invalidate_page(0x0200_0008);

    cpu_i.set_pc(0x0200_0000);
    cpu_i.set_reg(6, 0x0201_0000); // don't overwrite again
    cpu_c.set_pc(0x0200_0000);
    cpu_c.set_reg(6, 0x0201_0000);

    cpu_i.step_block(&mut bus_i, 10);
    cpu_c.step_block(&mut bus_c, 10);
    assert_eq!(
        cpu_c.reg(1),
        0x42,
        "explicit invalidate_page must re-decode"
    );
    assert_cpu_parity(&cpu_i, &cpu_c, &bus_i, &bus_c, "DMA invalidate_page");

    // Scenario C: Mixed `step_block()` -> single `step(STR SMC)` -> `step_block()` coherence!
    // Block at 0x0200_0000 is currently cached with `MOV R1, #0x42` at 0x0200_0008.
    let mov_r1_77 = enc::dp_imm(0xE, 0xD, false, 0, 1, 0, 0x77);
    cpu_i.set_pc(0x0200_0000);
    cpu_i.set_reg(5, mov_r1_77);
    cpu_i.set_reg(6, 0x0200_0008);
    cpu_c.set_pc(0x0200_0000);
    cpu_c.set_reg(5, mov_r1_77);
    cpu_c.set_reg(6, 0x0200_0008);

    // Single-step ONLY the `STR R5, [R6]` instruction at 0x0200_0000 via `step()`!
    assert_eq!(cpu_i.step(&mut bus_i), cpu_c.step(&mut bus_c));
    // Rewind PC to 0x0200_0000 with R6 -> scratch so `step_block()` re-enters the cached slot
    // and MUST re-decode the patched `MOV R1, #0x77` rather than running stale `MOV R1, #0x42`!
    cpu_i.set_pc(0x0200_0000);
    cpu_i.set_reg(6, 0x0201_0000);
    cpu_c.set_pc(0x0200_0000);
    cpu_c.set_reg(6, 0x0201_0000);

    cpu_i.step_block(&mut bus_i, 10);
    cpu_c.step_block(&mut bus_c, 10);
    assert_eq!(
        cpu_c.reg(1),
        0x77,
        "single-step STR SMC must invalidate DecodedBlockCache page for subsequent step_block"
    );
    assert_cpu_parity(
        &cpu_i,
        &cpu_c,
        &bus_i,
        &bus_c,
        "mixed step + step_block SMC",
    );
}

// ============================================================================
// 10. SingleStepTests/ARM7TDMI (.json.bin & .json) Vector Runner
// ============================================================================

/// Parsed 40-word `SingleStepTests/ARM7TDMI` CPU snapshot.
#[derive(Clone, Debug)]
struct SstArmState {
    r: [u32; 16],
    r_fiq: [u32; 7],
    r_svc: [u32; 2],
    r_abt: [u32; 2],
    r_irq: [u32; 2],
    r_und: [u32; 2],
    cpsr: u32,
    spsr: [u32; 5],
    pipeline: [u32; 2],
}

#[derive(Copy, Clone, Debug)]
struct SstTransaction {
    kind: u32, // 0 = opcode fetch, 1 = data read, 2 = data write
    size: u32,
    addr: u32,
    data: u32,
}

/// Bus driven by `SingleStepTests/ARM7TDMI` recorded transactions.
struct SstBus {
    base_addr: u32,
    opcode: u32,
    thumb: bool,
    reads: VecDeque<SstTransaction>,
    writes: Vec<(u32, u32, u32)>, // (size, addr, data)
    mem_fallback: HashMap<u32, u8>,
}

impl SstBus {
    fn new(base_addr: u32, opcode: u32, thumb: bool, txs: &[SstTransaction]) -> Self {
        let mut reads = VecDeque::new();
        let mut mem_fallback = HashMap::new();
        for &tx in txs {
            if tx.kind == 1 {
                reads.push_back(tx);
                let b = tx.data.to_le_bytes();
                for i in 0..tx.size.min(4) {
                    mem_fallback.insert(tx.addr.wrapping_add(i), b[i as usize]);
                }
            }
        }
        Self {
            base_addr,
            opcode,
            thumb,
            reads,
            writes: Vec::new(),
            mem_fallback,
        }
    }

    fn next_read(&mut self, addr: u32, size: u32) -> u32 {
        if let Some(pos) = self
            .reads
            .iter()
            .position(|t| (t.addr & !(size - 1)) == (addr & !(size - 1)) && t.size == size)
        {
            return self.reads.remove(pos).unwrap().data;
        }
        if let Some(tx) = self.reads.pop_front() {
            return tx.data;
        }
        let mut bytes = [0u8; 4];
        for (i, slot) in bytes.iter_mut().enumerate().take(size as usize) {
            *slot = self
                .mem_fallback
                .get(&addr.wrapping_add(i as u32))
                .copied()
                .unwrap_or(0);
        }
        u32::from_le_bytes(bytes)
    }
}

impl BusArm for SstBus {
    fn read8(&mut self, addr: u32) -> (u8, u32) {
        (self.next_read(addr, 1) as u8, 1)
    }

    fn read16(&mut self, addr: u32) -> (u16, u32) {
        (self.next_read(addr & !1, 2) as u16, 1)
    }

    fn read32(&mut self, addr: u32) -> (u32, u32) {
        (self.next_read(addr & !3, 4), 1)
    }

    fn write8(&mut self, addr: u32, val: u8) -> u32 {
        self.writes.push((1, addr, u32::from(val)));
        self.mem_fallback.insert(addr, val);
        1
    }

    fn write16(&mut self, addr: u32, val: u16) -> u32 {
        let a = addr & !1;
        self.writes.push((2, a, u32::from(val)));
        let b = val.to_le_bytes();
        self.mem_fallback.insert(a, b[0]);
        self.mem_fallback.insert(a.wrapping_add(1), b[1]);
        1
    }

    fn write32(&mut self, addr: u32, val: u32) -> u32 {
        let a = addr & !3;
        self.writes.push((4, a, val));
        let b = val.to_le_bytes();
        for (i, &byte) in b.iter().enumerate() {
            self.mem_fallback.insert(a.wrapping_add(i as u32), byte);
        }
        1
    }

    fn peek32(&self, addr: u32) -> u32 {
        if !self.thumb && (addr & !3) == (self.base_addr & !3) {
            return self.opcode;
        }
        let mut bytes = [0u8; 4];
        for (i, slot) in bytes.iter_mut().enumerate() {
            *slot = self
                .mem_fallback
                .get(&(addr & !3).wrapping_add(i as u32))
                .copied()
                .unwrap_or(0);
        }
        u32::from_le_bytes(bytes)
    }

    fn fetch32(&mut self, addr: u32) -> (u32, u32) {
        if !self.thumb && (addr & !3) == (self.base_addr & !3) {
            (self.opcode, 1)
        } else {
            self.read32(addr)
        }
    }

    fn fetch16(&mut self, addr: u32) -> (u16, u32) {
        if self.thumb && (addr & !1) == (self.base_addr & !1) {
            (self.opcode as u16, 1)
        } else {
            self.read16(addr)
        }
    }
}

fn load_sst_state_into_cpu<A: ArmArch>(cpu: &mut CpuArm<A>, s: &SstArmState) {
    // Load in User mode first so R0..R14 seed the User/System bank cleanly,
    // then seed all banked modes, then set CPSR and PC!
    cpu.set_cpsr(Mode::User.bits());
    for (r, &val) in s.r.iter().enumerate().take(15) {
        cpu.set_reg(r, val);
    }
    cpu.set_fiq_regs(s.r_fiq);
    cpu.set_banked_sp_lr(Mode::Supervisor, s.r_svc);
    cpu.set_banked_sp_lr(Mode::Abort, s.r_abt);
    cpu.set_banked_sp_lr(Mode::Irq, s.r_irq);
    cpu.set_banked_sp_lr(Mode::Undefined, s.r_und);

    let spsr_modes = [
        Mode::Fiq,
        Mode::Supervisor,
        Mode::Abort,
        Mode::Irq,
        Mode::Undefined,
    ];
    for (&m, &val) in spsr_modes.iter().zip(s.spsr.iter()) {
        cpu.set_spsr_of_mode(m, val);
    }

    cpu.set_cpsr(s.cpsr);
    let thumb = (s.cpsr & cpsr::T) != 0;
    let pc = s.r[15].wrapping_sub(if thumb { 4 } else { 8 });
    cpu.set_pc(pc);
}

fn verify_sst_final_state<A: ArmArch>(
    cpu: &CpuArm<A>,
    expected: &SstArmState,
    label: &str,
    mask_cpsr: u32,
) {
    for r in 0..15 {
        assert_eq!(cpu.user_reg(r), expected.r[r], "R{r} mismatch on {label}");
    }
    assert_eq!(
        cpu.pc_pipelined(),
        expected.r[15],
        "R15 (pipelined PC) mismatch on {label}"
    );
    assert_eq!(cpu.fiq_regs(), expected.r_fiq, "R_fiq mismatch on {label}");
    assert_eq!(
        cpu.banked_sp_lr(Mode::Supervisor),
        expected.r_svc,
        "R_svc mismatch on {label}"
    );
    assert_eq!(
        cpu.banked_sp_lr(Mode::Abort),
        expected.r_abt,
        "R_abt mismatch on {label}"
    );
    assert_eq!(
        cpu.banked_sp_lr(Mode::Irq),
        expected.r_irq,
        "R_irq mismatch on {label}"
    );
    assert_eq!(
        cpu.banked_sp_lr(Mode::Undefined),
        expected.r_und,
        "R_und mismatch on {label}"
    );
    assert_eq!(
        cpu.cpsr() & mask_cpsr,
        expected.cpsr & mask_cpsr,
        "CPSR mismatch on {label}: actual={:#010X} expected={:#010X}",
        cpu.cpsr(),
        expected.cpsr
    );
    let spsr_modes = [
        Mode::Fiq,
        Mode::Supervisor,
        Mode::Abort,
        Mode::Irq,
        Mode::Undefined,
    ];
    for (i, &m) in spsr_modes.iter().enumerate() {
        assert_eq!(
            cpu.spsr_of_mode(m).unwrap() & mask_cpsr,
            expected.spsr[i] & mask_cpsr,
            "SPSR[{m:?}] mismatch on {label}"
        );
    }
}

fn read_le_u32(buf: &[u8], off: &mut usize) -> u32 {
    let bytes: [u8; 4] = buf[*off..*off + 4].try_into().expect("truncated .json.bin");
    *off += 4;
    u32::from_le_bytes(bytes)
}

fn parse_sst_state_bin(buf: &[u8], off: &mut usize) -> SstArmState {
    let sec_start = *off;
    let sz = read_le_u32(buf, off) as usize;
    let _tag = read_le_u32(buf, off);
    let mut words = [0u32; 40];
    for w in &mut words {
        *w = read_le_u32(buf, off);
    }
    // Support both conventions (sz including or excluding its own 4-byte length field).
    if sec_start + sz >= *off {
        *off = sec_start + sz;
    } else if sec_start + 4 + sz >= *off {
        *off = sec_start + 4 + sz;
    }
    let mut r = [0u32; 16];
    r.copy_from_slice(&words[0..16]);
    let mut r_fiq = [0u32; 7];
    r_fiq.copy_from_slice(&words[16..23]);
    let r_svc = [words[23], words[24]];
    let r_abt = [words[25], words[26]];
    let r_irq = [words[27], words[28]];
    let r_und = [words[29], words[30]];
    let cpsr = words[31];
    let mut spsr = [0u32; 5];
    spsr.copy_from_slice(&words[32..37]);
    let pipeline = [words[37], words[38]];
    SstArmState {
        r,
        r_fiq,
        r_svc,
        r_abt,
        r_irq,
        r_und,
        cpsr,
        spsr,
        pipeline,
    }
}

fn run_single_step_arm7_bin(bytes: &[u8], file_label: &str, max_cases: usize) -> usize {
    let mut off = 0usize;
    let magic = read_le_u32(bytes, &mut off);
    assert_eq!(magic, 0xD33D_BAE0, "bad .json.bin magic in {file_label}");
    let num_tests = read_le_u32(bytes, &mut off) as usize;
    let mut ran = 0usize;

    for idx in 0..num_tests.min(max_cases) {
        let test_start = off;
        let full_sz = read_le_u32(bytes, &mut off) as usize;

        let initial = parse_sst_state_bin(bytes, &mut off);
        let final_state = parse_sst_state_bin(bytes, &mut off);

        // Section 3: transactions
        let tx_start = off;
        let tx_sz = read_le_u32(bytes, &mut off) as usize;
        let _tx_tag = read_le_u32(bytes, &mut off);
        let num_tx = read_le_u32(bytes, &mut off) as usize;
        let mut txs = Vec::with_capacity(num_tx);
        for _ in 0..num_tx {
            let kind = read_le_u32(bytes, &mut off);
            let size = read_le_u32(bytes, &mut off);
            let addr = read_le_u32(bytes, &mut off);
            let data = read_le_u32(bytes, &mut off);
            let _cycle = read_le_u32(bytes, &mut off);
            let _access = read_le_u32(bytes, &mut off);
            txs.push(SstTransaction {
                kind,
                size,
                addr,
                data,
            });
        }
        if tx_start + tx_sz >= off {
            off = tx_start + tx_sz;
        } else if tx_start + 4 + tx_sz >= off {
            off = tx_start + 4 + tx_sz;
        }

        // Section 4: opcodes
        let op_start = off;
        let op_sz = read_le_u32(bytes, &mut off) as usize;
        let _op_tag = read_le_u32(bytes, &mut off);
        let opcode = read_le_u32(bytes, &mut off);
        let base_addr = read_le_u32(bytes, &mut off);
        if op_start + op_sz >= off {
            off = op_start + op_sz;
        } else if op_start + 4 + op_sz >= off {
            off = op_start + 4 + op_sz;
        }

        if test_start + full_sz >= off {
            off = test_start + full_sz;
        } else if test_start + 4 + full_sz >= off {
            off = test_start + 4 + full_sz;
        }

        let thumb = (initial.cpsr & cpsr::T) != 0;
        let mut cpu = Arm7Tdmi::new();
        load_sst_state_into_cpu(&mut cpu, &initial);
        let mut bus = SstBus::new(base_addr, opcode, thumb, &txs);
        cpu.step(&mut bus);

        let label = format!("{file_label}#{idx} op={opcode:#010X}");
        // Note: on ARMv4T MULS/MLAS/MULLS, CPSR.C is architecturally UNPREDICTABLE;
        // verify all deterministic CPSR bits.
        let is_v4t_muls =
            !thumb && (opcode & 0x0F00_00F0) == 0x0000_0090 && (opcode & (1 << 20)) != 0;
        let is_thumb_mul = thumb && (opcode & 0xFFC0) == 0x4340;
        let cpsr_check_mask = if is_v4t_muls || is_thumb_mul {
            cpsr::MASK_V4T & !cpsr::C
        } else {
            cpsr::MASK_V4T
        };
        verify_sst_final_state(&cpu, &final_state, &label, cpsr_check_mask);
        verify_sst_writes(&bus, &txs, &label);
        ran += 1;
    }
    ran
}

fn verify_sst_writes(bus: &SstBus, txs: &[SstTransaction], label: &str) {
    let exp_writes: Vec<(u32, u32, u32)> = txs
        .iter()
        .filter(|t| t.kind == 2)
        .map(|t| (t.size, t.addr & !(t.size - 1), t.data))
        .collect();
    assert_eq!(bus.writes, exp_writes, "memory writes mismatch on {label}");
}

fn parse_u32_array<const N: usize>(obj: &serde_json::Value, key: &str) -> [u32; N] {
    let arr = obj
        .get(key)
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("missing array field `{key}`"));
    let mut out = [0u32; N];
    for (dst, src) in out.iter_mut().zip(arr.iter()) {
        *dst = src.as_u64().expect("integer array element") as u32;
    }
    out
}

fn parse_sst_state_json(obj: &serde_json::Value) -> SstArmState {
    SstArmState {
        r: parse_u32_array(obj, "R"),
        r_fiq: parse_u32_array(obj, "R_fiq"),
        r_svc: parse_u32_array(obj, "R_svc"),
        r_abt: parse_u32_array(obj, "R_abt"),
        r_irq: parse_u32_array(obj, "R_irq"),
        r_und: parse_u32_array(obj, "R_und"),
        cpsr: obj.get("CPSR").and_then(serde_json::Value::as_u64).unwrap() as u32,
        spsr: parse_u32_array(obj, "SPSR"),
        pipeline: parse_u32_array(obj, "pipeline"),
    }
}

fn run_single_step_arm_json<A: ArmArch>(json_text: &str, max_cases: usize) -> usize {
    let root: serde_json::Value =
        serde_json::from_str(json_text).expect("parse SingleStepTests ARM JSON");
    let cases = root.as_array().expect("root must be JSON array");
    let mut ran = 0usize;

    for (idx, case) in cases.iter().take(max_cases).enumerate() {
        let initial = parse_sst_state_json(case.get("initial").expect("missing `initial`"));
        let final_state = parse_sst_state_json(case.get("final").expect("missing `final`"));
        let opcode = case
            .get("opcode")
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(initial.pipeline[0]);
        let thumb = (initial.cpsr & cpsr::T) != 0;
        let base_addr = case
            .get("base_addr")
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or_else(|| initial.r[15].wrapping_sub(if thumb { 4 } else { 8 }));

        // Tolerate optional `cycles` array with `null` entries cleanly!
        if let Some(cycles) = case.get("cycles").and_then(serde_json::Value::as_array) {
            for entry in cycles {
                assert!(
                    entry.is_null() || entry.is_array() || entry.is_object(),
                    "unexpected cycle entry at case {idx}"
                );
            }
        }

        let mut txs = Vec::new();
        if let Some(arr) = case
            .get("transactions")
            .and_then(serde_json::Value::as_array)
        {
            for tx in arr {
                if tx.is_null() {
                    continue;
                }
                txs.push(SstTransaction {
                    kind: tx
                        .get("kind")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0) as u32,
                    size: tx
                        .get("size")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(4) as u32,
                    addr: tx
                        .get("addr")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0) as u32,
                    data: tx
                        .get("data")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0) as u32,
                });
            }
        }

        let mut cpu = CpuArm::<A>::new();
        load_sst_state_into_cpu(&mut cpu, &initial);
        let mut bus = SstBus::new(base_addr, opcode, thumb, &txs);
        cpu.step(&mut bus);

        let mask = if A::IS_V5 {
            cpsr::MASK_V5TE
        } else {
            cpsr::MASK_V4T
        };
        let label = format!("json#{idx}");
        verify_sst_final_state(&cpu, &final_state, &label, mask);
        verify_sst_writes(&bus, &txs, &label);
        ran += 1;
    }
    ran
}

fn find_arm_tests_dir(env_var: &str, rel_candidates: &[&str]) -> Option<PathBuf> {
    if let Ok(custom) = std::env::var(env_var) {
        let p = PathBuf::from(custom);
        if p.is_dir() {
            return Some(p);
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in rel_candidates {
        let p = manifest_dir.join(rel);
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

#[test]
fn hle_swi_with_state_mrc_r15_str_pc12_and_thumb_edge_cases() {
    // 1. Custom bus using `on_swi_with_state` to implement clean-room HLE Div (SWI #0x09)
    struct HleDivBus(TestBus);
    impl BusArm for HleDivBus {
        fn read8(&mut self, a: u32) -> (u8, u32) {
            self.0.read8(a)
        }
        fn read16(&mut self, a: u32) -> (u16, u32) {
            self.0.read16(a)
        }
        fn read32(&mut self, a: u32) -> (u32, u32) {
            self.0.read32(a)
        }
        fn write8(&mut self, a: u32, v: u8) -> u32 {
            self.0.write8(a, v)
        }
        fn write16(&mut self, a: u32, v: u16) -> u32 {
            self.0.write16(a, v)
        }
        fn write32(&mut self, a: u32, v: u32) -> u32 {
            self.0.write32(a, v)
        }
        fn peek32(&self, a: u32) -> u32 {
            self.0.peek32(a)
        }
        fn on_swi_with_state(
            &mut self,
            comment: u32,
            regs: &mut [u32; 16],
            _cpsr: &mut u32,
            _halted: &mut bool,
        ) -> bool {
            let swi_num = if comment > 0xFF {
                comment >> 16
            } else {
                comment
            };
            if swi_num == 0x09 {
                let num = regs[0] as i32;
                let den = regs[1] as i32;
                let q = num / den;
                let r = num % den;
                regs[0] = q as u32;
                regs[1] = r as u32;
                regs[3] = q.unsigned_abs();
                return true;
            }
            false
        }
    }

    let mut bus = HleDivBus(TestBus::new());
    bus.0.load_arm(
        0x1000,
        &[
            enc::swi(0x09_0000),                                         // HLE Div
            enc::ldr_str_imm(true, true, false, false, false, 4, 15, 0), // STR PC, [R4] -> stores 0x1004 + 12 = 0x1010!
            enc::mrc_mcr(true, 15, 0, 0, 15, 0, 0), // MRC p15, 0, R15, c0, c0, 0 -> copies Main ID top nibble (0x4 -> Z=1) to NZCV!
        ],
    );
    let mut cpu = Arm946Es::new();
    cpu.set_pc(0x1000);
    cpu.set_reg(0, (-23i32) as u32);
    cpu.set_reg(1, 5);
    cpu.set_reg(4, 0x9000);

    cpu.step(&mut bus);
    assert_eq!(cpu.reg(0), (-4i32) as u32);
    assert_eq!(cpu.reg(1), (-3i32) as u32);
    assert_eq!(cpu.reg(3), 4);
    assert_eq!(cpu.pc(), 0x1004);

    cpu.step(&mut bus);
    assert_eq!(bus.0.read_u32_raw(0x9000), 0x1010);

    cpu.step(&mut bus);
    // Main ID is 0x4105_9461 -> top 4 bits = 0b0100 -> N=0, Z=1, C=0, V=0; PC advanced to 0x100C!
    assert_eq!(cpu.cpsr() & cpsr::NZCV, cpsr::Z);
    assert_eq!(cpu.pc(), 0x100C);

    // 2. Thumb negative BL + Thumb LDMIA Rb!, {Rb, R1} suppresses writeback on BOTH ARM7 & ARM9
    let mut tbus = TestBus::new();
    tbus.write_u32_raw(0x5000, 0xAAAA_AAAA);
    tbus.write_u32_raw(0x5004, 0xBBBB_BBBB);
    // At 0x2200: LDMIA R0!, {R0, R1} (0xC803); BL -0x104 to 0x2100 (0xF7FF, 0xFF7E)
    tbus.load_thumb(0x2200, &[0xC803, 0xF7FF, 0xFF7E]);

    let mut cpu9 = Arm946Es::new();
    cpu9.set_thumb(true);
    cpu9.set_pc(0x2200);
    cpu9.set_reg(0, 0x5000);
    cpu9.step(&mut tbus);
    assert_eq!(cpu9.reg(0), 0xAAAA_AAAA); // Thumb LDMIA suppresses writeback when Rb in rlist!
    assert_eq!(cpu9.reg(1), 0xBBBB_BBBB);

    cpu9.step(&mut tbus); // BL prefix at 0x2202
    cpu9.step(&mut tbus); // BL suffix at 0x2204 -> target = (0x2202+4 - 0x1000) + 0xEFC = 0x2102
    assert_eq!(cpu9.pc(), 0x2102);
    assert_eq!(cpu9.lr(), 0x2207);

    // 3. Compact DecodedOp IR footprint check
    assert!(
        core::mem::size_of::<wasmulator_cpu_arm::DecodedOp>() <= 16,
        "DecodedOp must stay compact (<= 16 bytes)"
    );
}

#[test]
fn single_step_arm_json_and_bin_runner_self_test() {
    // 1. Self-test JSON runner with ARM + Thumb + SVC banked registers + `null` cycle entries.
    // Opcode 1: 0xE281200A (3800113162) = ADD R2, R1, #10 -> 20 + 10 = 30
    // Opcode 2: 0x1841 (6209) = Thumb ADD R1, R0, R1 -> 7 + 5 = 12
    let sample_json = r#"[
      {
        "base_addr": 4096,
        "opcode": 3800113162,
        "initial": {
          "R": [10, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 40960, 40964, 4104],
          "R_fiq": [0, 0, 0, 0, 0, 0, 0],
          "R_svc": [32768, 32772],
          "R_abt": [0, 0],
          "R_irq": [0, 0],
          "R_und": [0, 0],
          "CPSR": 19,
          "SPSR": [0, 0, 0, 0, 0],
          "pipeline": [3800113162, 0]
        },
        "final": {
          "R": [10, 20, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 40960, 40964, 4108],
          "R_fiq": [0, 0, 0, 0, 0, 0, 0],
          "R_svc": [32768, 32772],
          "R_abt": [0, 0],
          "R_irq": [0, 0],
          "R_und": [0, 0],
          "CPSR": 19,
          "SPSR": [0, 0, 0, 0, 0],
          "pipeline": [0, 0]
        },
        "transactions": [],
        "cycles": [null, [4096, null, "N"]]
      },
      {
        "base_addr": 8192,
        "opcode": 6209,
        "initial": {
          "R": [7, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8196],
          "R_fiq": [0, 0, 0, 0, 0, 0, 0],
          "R_svc": [0, 0],
          "R_abt": [0, 0],
          "R_irq": [0, 0],
          "R_und": [0, 0],
          "CPSR": 48,
          "SPSR": [0, 0, 0, 0, 0],
          "pipeline": [6209, 0]
        },
        "final": {
          "R": [7, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8198],
          "R_fiq": [0, 0, 0, 0, 0, 0, 0],
          "R_svc": [0, 0],
          "R_abt": [0, 0],
          "R_irq": [0, 0],
          "R_und": [0, 0],
          "CPSR": 48,
          "SPSR": [0, 0, 0, 0, 0],
          "pipeline": [0, 0]
        },
        "transactions": [null],
        "cycles": [null]
      }
    ]"#;
    assert_eq!(run_single_step_arm_json::<ArmV4T>(sample_json, 10), 2);
    assert_eq!(run_single_step_arm_json::<ArmV5TE>(sample_json, 10), 2);

    // 2. Self-test `.json.bin` (`0xD33DBAE0`) binary parser with synthetic ARM LDR transaction!
    let mut bin = Vec::new();
    let push_u32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());

    push_u32(&mut bin, 0xD33D_BAE0);
    push_u32(&mut bin, 1); // 1 test

    let mut test_body = Vec::new();
    // Section 1: initial (40 words)
    let mut init_words = [0u32; 40];
    init_words[0] = 0x0200_1000; // R0 = base addr
    init_words[15] = 0x1008; // pipelined PC = 0x1000 + 8
    init_words[31] = Mode::System.bits(); // CPSR = SYS ARM
    init_words[37] = enc::ldr_str_imm(true, true, false, false, true, 0, 2, 0); // LDR R2, [R0]
    push_u32(&mut test_body, 168); // sz (including sz + tag + 40 words)
    push_u32(&mut test_body, 1); // tag
    for &w in &init_words {
        push_u32(&mut test_body, w);
    }

    // Section 2: final (40 words)
    let mut fin_words = init_words;
    fin_words[2] = 0xBEEF_CAFE; // R2 loaded!
    fin_words[15] = 0x100C; // PC advanced by 4
    push_u32(&mut test_body, 168);
    push_u32(&mut test_body, 2);
    for &w in &fin_words {
        push_u32(&mut test_body, w);
    }

    // Section 3: transactions (1 data read)
    push_u32(&mut test_body, 12 + 24); // sz
    push_u32(&mut test_body, 3); // tag
    push_u32(&mut test_body, 1); // num_tx
    push_u32(&mut test_body, 1); // kind = data read
    push_u32(&mut test_body, 4); // size = 4
    push_u32(&mut test_body, 0x0200_1000); // addr
    push_u32(&mut test_body, 0xBEEF_CAFE); // data
    push_u32(&mut test_body, 2); // cycle
    push_u32(&mut test_body, 0); // access

    // Section 4: opcodes
    push_u32(&mut test_body, 16); // sz
    push_u32(&mut test_body, 4); // tag
    push_u32(&mut test_body, init_words[37]); // opcode
    push_u32(&mut test_body, 0x1000); // base_addr

    push_u32(&mut bin, (test_body.len() + 4) as u32);
    bin.extend_from_slice(&test_body);

    assert_eq!(run_single_step_arm7_bin(&bin, "synthetic.json.bin", 10), 1);
}

#[test]
fn single_step_tests_arm7tdmi_if_present() {
    let Some(dir) = find_arm_tests_dir(
        "WASMULATOR_ARM_TESTS_DIR",
        &[
            "../../../local/test-suites/single-step-arm7tdmi/v1",
            "../../../local/test-suites/single-step-arm7tdmi",
        ],
    ) else {
        // Optional external vectors under git-ignored `local/test-suites/` not present.
        return;
    };

    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read SingleStepTests/ARM7TDMI directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                return false;
            };
            name.ends_with(".json.bin") || name.ends_with(".json")
        })
        .collect();
    entries.sort();

    if entries.is_empty() {
        return;
    }

    let mut total_cases = 0usize;
    let file_count = entries.len();
    for path in entries {
        let label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("<file>");
        if label.ends_with(".json.bin") {
            let bytes = std::fs::read(&path).expect("read .json.bin file");
            total_cases += run_single_step_arm7_bin(&bytes, label, usize::MAX);
        } else {
            let text = std::fs::read_to_string(&path).expect("read .json file");
            total_cases += run_single_step_arm_json::<ArmV4T>(&text, usize::MAX);
        }
    }
    println!("SingleStepTests/ARM7TDMI: passed {total_cases} vectors across {file_count} files");
    assert!(total_cases > 0);
}

#[test]
fn arm7tdmi_hardware_quirks_and_block_cache_parity() {
    // 1. ARMv4T BX preserves bit 1 in pipelined R15 while `cpu.pc()` returns word-aligned PC.
    {
        let mut bus = TestBus::new();
        bus.write_u32_raw(0x1000, enc::bx(1));
        let mut cpu = Arm7Tdmi::new();
        cpu.set_pc(0x1000);
        cpu.set_reg(1, 0x2006); // bit 0 = 0 (ARM), bit 1 = 1
        cpu.step(&mut bus);
        assert!(!cpu.thumb());
        assert_eq!(cpu.pc(), 0x2004);
        assert_eq!(cpu.pc_pipelined(), 0x200E);
    }

    // 2. ARMv4T ALU with Rd=15 & S=1 in User/System mode updates NZCV flags (no SPSR exists).
    {
        let mut bus = TestBus::new();
        // CMP R0, #5 encoded with Rd=15 (0xE350_F005) and MOVS PC, R1 in System mode.
        bus.load_arm(
            0x1000,
            &[
                enc::dp_imm(0xE, 0xA, true, 0, 15, 0, 5), // CMP (Rd=15)
                enc::dp_reg_imm_shift(0xE, 0xD, true, 0, 15, 0, 0, 1), // MOVS PC, R1
            ],
        );
        let mut cpu = Arm7Tdmi::new();
        cpu.set_cpsr(Mode::System.bits());
        cpu.set_pc(0x1000);
        cpu.set_reg(0, 5);
        cpu.set_reg(1, 0x2003);
        cpu.step(&mut bus);
        assert!(cpu.get_flag(cpsr::Z) && cpu.get_flag(cpsr::C));
        cpu.step(&mut bus);
        assert!(!cpu.get_flag(cpsr::Z) && !cpu.get_flag(cpsr::N));
        assert_eq!(cpu.pc(), 0x2000);
        assert_eq!(cpu.pc_pipelined(), 0x200B);
    }

    // 3. ARMv4T register-shift reads Rs as PC+8 while Rn/Rm read PC+12.
    {
        let mut bus = TestBus::new();
        // ADD R2, R1, R0, LSL R15 at 0x1000 -> Rs = (0x1000 + 8) & 0xFF = 8!
        bus.write_u32_raw(
            0x1000,
            enc::dp_reg_reg_shift(0xE, 0x4, false, 1, 2, 15, 0, 0),
        );
        let mut cpu = Arm7Tdmi::new();
        cpu.set_pc(0x1000);
        cpu.set_reg(0, 0x12);
        cpu.set_reg(1, 0x34);
        cpu.step(&mut bus);
        assert_eq!(cpu.reg(2), 0x34 + (0x12 << 8));
    }

    // 4. Register-offset LDRH/LDRSH ignores non-zero bits[11:8]; odd LDRSH reads 16-bit halfword.
    {
        let mut bus = TestBus::new();
        bus.write_u16_raw(0x4000, 0x1AF3); // high byte = 0x1A, low byte = 0xF3
                                           // Register-offset LDRSH R3, [R0, R1] with bits[11:8] = 0xF:
                                           // cond=E, P=1, U=1, I=0, W=0, L=1, Rn=0, Rd=3, bits[11:8]=F, sh=3 (SH), Rm=1
        let ldrsh_reg = 0xE190_3FF1;
        bus.write_u32_raw(0x1000, ldrsh_reg);
        let mut cpu = Arm7Tdmi::new();
        cpu.set_pc(0x1000);
        cpu.set_reg(0, 0x4000);
        cpu.set_reg(1, 1);
        cpu.step(&mut bus);
        assert_eq!(cpu.reg(3), 0x0000_001A);
    }

    // 5. MUL/MLA & SWP read R15 operands as PC+12.
    {
        let mut bus = TestBus::new();
        bus.load_arm(
            0x1000,
            &[
                enc::mul(true, false, 2, 15, 1, 0), // MLA R2, R0, R1, R15 -> R0*R1 + 0x100C
                enc::swp(false, 15, 3, 15), // SWP R3, R15, [R15] at 0x1004 -> addr=0x1010, store=0x1010
            ],
        );
        bus.write_u32_raw(0x1010, 0xDEAD_BEEF);
        let mut cpu = Arm7Tdmi::new();
        cpu.set_pc(0x1000);
        cpu.set_reg(0, 3);
        cpu.set_reg(1, 4);
        cpu.step(&mut bus);
        assert_eq!(cpu.reg(2), 12 + 0x100C);
        cpu.step(&mut bus);
        assert_eq!(cpu.reg(3), 0xDEAD_BEEF);
        assert_eq!(bus.read_u32_raw(0x1010), 0x1010);
    }

    // 6. ARMv4T STM S=1 + W=1 writes back to User bank, and STM R15!, {R0, R15} stores final_base.
    {
        let mut bus = TestBus::new();
        bus.load_arm(
            0x1000,
            &[
                // STMIA SP!, {R0, SP}^ in IRQ mode: base read from SP_irq, writeback to SP_usr!
                enc::ldm_stm(false, true, true, true, false, 13, (1 << 0) | (1 << 13)),
                // STMIA R15!, {R0, R15} at 0x1004: base=0x100C, final_base=0x1014 stored for R15!
                enc::ldm_stm(false, true, false, true, false, 15, (1 << 0) | (1 << 15)),
            ],
        );
        let mut cpu = Arm7Tdmi::new();
        cpu.set_mode(Mode::User);
        cpu.set_sp(0xAAAA_0000);
        cpu.set_mode(Mode::Irq);
        cpu.set_sp(0x5000);
        cpu.set_reg(0, 0x1111_2222);
        cpu.set_pc(0x1000);
        cpu.step(&mut bus);
        assert_eq!(cpu.sp(), 0x5000); // SP_irq unchanged
        assert_eq!(cpu.user_reg(13), 0x5008); // SP_usr received writeback
        assert_eq!(bus.read_u32_raw(0x5004), 0x5008);

        cpu.step(&mut bus);
        assert_eq!(bus.read_u32_raw(0x1010), 0x1014);
        assert_eq!(cpu.pc(), 0x1014);
    }

    // 7. ARMv4T MRS R15 (no pipeline flush: pipelined PC = PSR + 4) & MSR CPSR forces M[4]=1.
    {
        let mut bus = TestBus::new();
        bus.load_arm(
            0x1000,
            &[
                enc::msr_reg(false, 1, 0), // MSR CPSR_c, R0 (R0=0x03 -> forces bit 4 -> 0x13 SVC!)
                enc::mrs(false, 15),       // MRS PC, CPSR -> pipelined R15 = CPSR + 4!
            ],
        );
        let mut cpu = Arm7Tdmi::new();
        cpu.set_cpsr(Mode::Supervisor.bits() | cpsr::Z);
        cpu.set_reg(0, 0x03); // bit 4 = 0
        cpu.set_pc(0x1000);
        cpu.step(&mut bus);
        assert_eq!(cpu.cpsr(), cpsr::Z | 0x13);
        cpu.step(&mut bus);
        assert_eq!(cpu.pc_pipelined(), (cpsr::Z | 0x13) + 4);
    }

    // 8. DecodedBlockCache vs InterpreterExecutor parity on ARMv4T across unaligned R15 writes!
    {
        let mut bus_template = TestBus::new();
        bus_template.load_arm(
            0x2000,
            &[
                enc::dp_imm(0xE, 0xD, false, 0, 1, 0, 0x0A), // MOV R1, #0x0A
                enc::bx(2), // BX R2 (0x200A -> ARM with bit 1 set!)
                enc::dp_imm(0xE, 0x4, false, 0, 0, 0, 1), // [0x2008] ADD R0, R0, #1
                enc::branch(0xE, false, -8), // [0x200C] self-loop
            ],
        );
        let mut bus_i = bus_template.clone();
        let mut bus_c = bus_template;
        let mut cpu_i: CpuArm<ArmV4T, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut cpu_c: CpuArm<ArmV4T, DecodedBlockCache> = CpuArm::new();
        cpu_i.set_pc(0x2000);
        cpu_i.set_reg(2, 0x200A);
        cpu_c.set_pc(0x2000);
        cpu_c.set_reg(2, 0x200A);

        for slice in 0..8 {
            let ci = cpu_i.step_block(&mut bus_i, 5);
            let cc = cpu_c.step_block(&mut bus_c, 5);
            assert_eq!(ci, cc, "ARMv4T parity cycle mismatch slice={slice}");
            assert_cpu_parity(&cpu_i, &cpu_c, &bus_i, &bus_c, "ARMv4T unaligned BX");
        }
    }
}

#[test]
fn single_step_tests_arm946es_if_present() {
    let Some(dir) = find_arm_tests_dir(
        "WASMULATOR_ARM9_TESTS_DIR",
        &[
            "../../../local/test-suites/single-step-arm946es/v1",
            "../../../local/test-suites/single-step-arm946es",
        ],
    ) else {
        return;
    };

    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read ARM946E-S test directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.ends_with(".json"))
        })
        .collect();
    entries.sort();

    let mut total_cases = 0usize;
    for path in entries {
        let text = std::fs::read_to_string(&path).expect("read ARM946E-S .json file");
        total_cases += run_single_step_arm_json::<ArmV5TE>(&text, usize::MAX);
    }
    if total_cases > 0 {
        println!("SingleStepTests/ARM946E-S: passed {total_cases} vectors");
    }
}

// ============================================================================
// 11. HLE SWI Extra Cycles (`take_swi_extra_cycles`) & Mid-Quantum Yield (`should_yield`)
// ============================================================================

#[derive(Clone)]
struct WaitByLoopBus {
    inner: TestBus,
    pending_swi_extra: u32,
}

impl WaitByLoopBus {
    fn new() -> Self {
        Self {
            inner: TestBus::new(),
            pending_swi_extra: 0,
        }
    }
}

impl BusArm for WaitByLoopBus {
    fn read8(&mut self, addr: u32) -> (u8, u32) {
        self.inner.read8(addr)
    }
    fn read16(&mut self, addr: u32) -> (u16, u32) {
        self.inner.read16(addr)
    }
    fn read32(&mut self, addr: u32) -> (u32, u32) {
        self.inner.read32(addr)
    }
    fn write8(&mut self, addr: u32, val: u8) -> u32 {
        self.inner.write8(addr, val)
    }
    fn write16(&mut self, addr: u32, val: u16) -> u32 {
        self.inner.write16(addr, val)
    }
    fn write32(&mut self, addr: u32, val: u32) -> u32 {
        self.inner.write32(addr, val)
    }
    fn peek32(&self, addr: u32) -> u32 {
        self.inner.peek32(addr)
    }
    fn idle_cycles(&mut self, cycles: u32) {
        self.inner.idle_cycles(cycles);
    }
    fn on_swi_with_state(
        &mut self,
        comment: u32,
        regs: &mut [u32; 16],
        cpsr_val: &mut u32,
        _halted: &mut bool,
    ) -> bool {
        let swi_num = if (*cpsr_val & cpsr::T) != 0 {
            (comment & 0xFF) as u8
        } else if (comment >> 16) != 0 {
            ((comment >> 16) & 0xFF) as u8
        } else {
            (comment & 0xFF) as u8
        };
        match swi_num {
            // HLE SWI 0x03 WaitByLoop(r0 = count) -> 4 * count cycles (min 4)
            0x03 => {
                let count = regs[0] as i32;
                let extra = if count > 0 {
                    (count as u32).saturating_mul(4)
                } else {
                    4
                };
                regs[0] = 0;
                self.pending_swi_extra = extra;
                true
            }
            // No-op HLE SWI (0 extra cycles)
            0x08 => true,
            // Unhandled -> take hardware SWI exception
            _ => false,
        }
    }
    fn take_swi_extra_cycles(&mut self) -> u32 {
        core::mem::take(&mut self.pending_swi_extra)
    }
}

#[derive(Clone)]
struct YieldingBus {
    inner: TestBus,
    yield_addr: u32,
    yield_pending: bool,
    yield_writes: u32,
}

impl YieldingBus {
    fn new(yield_addr: u32) -> Self {
        Self {
            inner: TestBus::new(),
            yield_addr,
            yield_pending: false,
            yield_writes: 0,
        }
    }
}

impl BusArm for YieldingBus {
    fn read8(&mut self, addr: u32) -> (u8, u32) {
        self.inner.read8(addr)
    }
    fn read16(&mut self, addr: u32) -> (u16, u32) {
        self.inner.read16(addr)
    }
    fn read32(&mut self, addr: u32) -> (u32, u32) {
        self.inner.read32(addr)
    }
    fn write8(&mut self, addr: u32, val: u8) -> u32 {
        if addr == self.yield_addr {
            self.yield_pending = true;
            self.yield_writes += 1;
        }
        self.inner.write8(addr, val)
    }
    fn write16(&mut self, addr: u32, val: u16) -> u32 {
        if addr == self.yield_addr {
            self.yield_pending = true;
            self.yield_writes += 1;
        }
        self.inner.write16(addr, val)
    }
    fn write32(&mut self, addr: u32, val: u32) -> u32 {
        if addr == self.yield_addr {
            self.yield_pending = true;
            self.yield_writes += 1;
        }
        self.inner.write32(addr, val)
    }
    fn peek32(&self, addr: u32) -> u32 {
        self.inner.peek32(addr)
    }
    fn idle_cycles(&mut self, cycles: u32) {
        self.inner.idle_cycles(cycles);
    }
    fn should_yield(&self) -> bool {
        self.yield_pending
    }
}

#[test]
fn hle_swi_wait_by_loop_extra_cycles_and_step_block_break() {
    // 1. ARM mode: single-step + step_block (both InterpreterExecutor and DecodedBlockCache)
    //    on ARM7TDMI (ARMv4T) and ARM946E-S (ARMv5TE).
    {
        let mut bus_template = WaitByLoopBus::new();
        bus_template.inner.load_arm(
            0x1000,
            &[
                enc::dp_imm(0xE, 0xD, false, 0, 0, 0, 250), // 0x1000: MOV R0, #250
                enc::swi(0x03_0000), // 0x1004: SWI 0x03 (WaitByLoop -> +1000)
                enc::dp_imm(0xE, 0x4, false, 1, 1, 0, 1), // 0x1008: ADD R1, R1, #1 (after break)
                enc::swi(0x08_0000), // 0x100C: SWI 0x08 (0 extra cycles)
                enc::dp_imm(0xE, 0x4, false, 1, 1, 0, 1), // 0x1010: ADD R1, R1, #1
            ],
        );

        // Single-step verification
        let mut sbus = bus_template.clone();
        let mut scpu = Arm7Tdmi::new();
        scpu.set_pc(0x1000);
        assert_eq!(scpu.step(&mut sbus), 1); // MOV R0, #250
        assert_eq!(scpu.step(&mut sbus), 1001); // fetch(1) + WaitByLoop(1000)
        assert_eq!(scpu.cycles(), 1002);
        assert_eq!(scpu.reg(0), 0);
        assert_eq!(scpu.pc(), 0x1008);
        assert_eq!(sbus.inner.idle_count, 1000);
        assert_eq!(sbus.pending_swi_extra, 0);

        // step_block(64) parity: InterpreterExecutor vs DecodedBlockCache (ARM7TDMI)
        let mut bus_i = bus_template.clone();
        let mut bus_c = bus_template.clone();
        let mut cpu_i: CpuArm<ArmV4T, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut cpu_c: CpuArm<ArmV4T, DecodedBlockCache> = CpuArm::new();
        cpu_i.set_pc(0x1000);
        cpu_c.set_pc(0x1000);

        let ci = cpu_i.step_block(&mut bus_i, 64);
        let cc = cpu_c.step_block(&mut bus_c, 64);
        assert_eq!(ci, 1002);
        assert_eq!(cc, 1002);
        assert_eq!(cpu_i.cycles(), 1002);
        assert_eq!(cpu_c.cycles(), 1002);
        // Must break immediately after SWI without executing ADD R1, R1, #1 at 0x1008!
        assert_eq!(cpu_i.reg(1), 0);
        assert_eq!(cpu_c.reg(1), 0);
        assert_eq!(cpu_i.pc(), 0x1008);
        assert_eq!(cpu_c.pc(), 0x1008);
        assert_cpu_parity(
            &cpu_i,
            &cpu_c,
            &bus_i.inner,
            &bus_c.inner,
            "ARM7 WaitByLoop",
        );

        // Next small slice executes ADD + SWI 0x08 (0 extra) + ADD cleanly
        let ci2 = cpu_i.step_block(&mut bus_i, 3);
        let cc2 = cpu_c.step_block(&mut bus_c, 3);
        assert_eq!(ci2, 3);
        assert_eq!(cc2, 3);
        assert_eq!(cpu_i.reg(1), 2);
        assert_eq!(cpu_c.reg(1), 2);
        assert_cpu_parity(
            &cpu_i,
            &cpu_c,
            &bus_i.inner,
            &bus_c.inner,
            "ARM7 post-WaitByLoop",
        );

        // Also verify ARM946E-S (ARMv5TE) parity + small WaitByLoop that stays within max_cycles
        let mut bus9_template = WaitByLoopBus::new();
        bus9_template.inner.load_arm(
            0x1000,
            &[
                enc::dp_imm(0xE, 0xD, false, 0, 0, 0, 2), // MOV R0, #2 (WaitByLoop -> +8 cycles)
                enc::swi(0x03_0000),                      // SWI 0x03 (1 + 8 = 9 cycles)
                enc::dp_imm(0xE, 0x4, false, 1, 1, 0, 7), // ADD R1, R1, #7 (1 cycle -> total 11)
            ],
        );
        let mut bus9_i = bus9_template.clone();
        let mut bus9_c = bus9_template;
        let mut cpu9_i: CpuArm<ArmV5TE, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut cpu9_c: CpuArm<ArmV5TE, DecodedBlockCache> = CpuArm::new();
        cpu9_i.set_pc(0x1000);
        cpu9_c.set_pc(0x1000);
        let c9_i = cpu9_i.step_block(&mut bus9_i, 11);
        let c9_c = cpu9_c.step_block(&mut bus9_c, 11);
        assert_eq!(c9_i, 11);
        assert_eq!(c9_c, 11);
        assert_eq!(cpu9_i.reg(1), 7);
        assert_eq!(cpu9_c.reg(1), 7);
        assert_cpu_parity(
            &cpu9_i,
            &cpu9_c,
            &bus9_i.inner,
            &bus9_c.inner,
            "ARM9 short WaitByLoop",
        );
    }

    // 2. Thumb mode: SWI #0x03 WaitByLoop(250) adds 1000 extra cycles & breaks step_block(64)
    {
        let mut bus_template = WaitByLoopBus::new();
        bus_template.inner.load_thumb(
            0x2000,
            &[
                0x20FA, // 0x2000: MOV R0, #250
                0xDF03, // 0x2002: SWI #0x03 (WaitByLoop -> +1000 cycles)
                0x3101, // 0x2004: ADD R1, #1 (must NOT execute in first quantum!)
            ],
        );

        let mut bus_i = bus_template.clone();
        let mut bus_c = bus_template;
        let mut cpu_i: CpuArm<ArmV4T, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut cpu_c: CpuArm<ArmV4T, DecodedBlockCache> = CpuArm::new();
        cpu_i.set_thumb(true);
        cpu_i.set_pc(0x2000);
        cpu_c.set_thumb(true);
        cpu_c.set_pc(0x2000);

        let ci = cpu_i.step_block(&mut bus_i, 64);
        let cc = cpu_c.step_block(&mut bus_c, 64);
        assert_eq!(ci, 1002);
        assert_eq!(cc, 1002);
        assert_eq!(cpu_i.cycles(), 1002);
        assert_eq!(cpu_c.cycles(), 1002);
        assert_eq!(cpu_i.reg(0), 0);
        assert_eq!(cpu_i.reg(1), 0);
        assert_eq!(cpu_i.pc(), 0x2004);
        assert_cpu_parity(
            &cpu_i,
            &cpu_c,
            &bus_i.inner,
            &bus_c.inner,
            "Thumb WaitByLoop",
        );
    }

    // 3. Saturation safety: huge WaitByLoop count (extra == u32::MAX) never panics on overflow
    {
        let mut bus_template = WaitByLoopBus::new();
        bus_template.inner.load_arm(
            0x3000,
            &[
                enc::dp_imm(0xE, 0x4, false, 1, 1, 0, 1), // ADD R1, R1, #1 (1 cycle)
                enc::swi(0x03_0000),                      // SWI 0x03 with R0 = i32::MAX
            ],
        );
        let mut bus_i = bus_template.clone();
        let mut bus_c = bus_template;
        let mut cpu_i: CpuArm<ArmV4T, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut cpu_c: CpuArm<ArmV4T, DecodedBlockCache> = CpuArm::new();
        cpu_i.set_pc(0x3000);
        cpu_i.set_reg(0, i32::MAX as u32);
        cpu_c.set_pc(0x3000);
        cpu_c.set_reg(0, i32::MAX as u32);

        let ci = cpu_i.step_block(&mut bus_i, 64);
        let cc = cpu_c.step_block(&mut bus_c, 64);
        assert_eq!(ci, u32::MAX);
        assert_eq!(cc, u32::MAX);
        assert_cpu_parity(
            &cpu_i,
            &cpu_c,
            &bus_i.inner,
            &bus_c.inner,
            "WaitByLoop saturation",
        );
    }
}

#[test]
fn bus_should_yield_breaks_mid_block_and_mid_quantum() {
    const IPCSYNC_ADDR: u32 = 0x0400_0180;

    // 1. ARM straight-line block with mid-block IPCSYNC write + loop back (tests both
    //    cache-miss mid-block yield AND cache-hit mid-block + mid-quantum yield!).
    {
        let mut bus_template = YieldingBus::new(IPCSYNC_ADDR);
        bus_template.inner.load_arm(
            0x2000,
            &[
                enc::dp_imm(0xE, 0x4, false, 0, 0, 0, 1), // 0x2000: ADD R0, R0, #1 (1 cyc)
                enc::halfword_imm(true, true, false, false, 1, 8, 0, 0), // 0x2004: STRH R0, [R8] (2 cyc -> yields!)
                enc::dp_imm(0xE, 0x4, false, 1, 1, 0, 1), // 0x2008: ADD R1, R1, #1 (1 cyc)
                enc::dp_imm(0xE, 0x4, false, 2, 2, 0, 1), // 0x200C: ADD R2, R2, #1 (1 cyc)
                enc::branch(0xE, false, -24),             // 0x2010: B 0x2000 (3 cyc)
            ],
        );

        let mut bus_i = bus_template.clone();
        let mut bus_c = bus_template;
        let mut cpu_i: CpuArm<ArmV4T, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut cpu_c: CpuArm<ArmV4T, DecodedBlockCache> = CpuArm::new();
        cpu_i.set_pc(0x2000);
        cpu_i.set_reg(8, IPCSYNC_ADDR);
        cpu_c.set_pc(0x2000);
        cpu_c.set_reg(8, IPCSYNC_ADDR);

        // Quantum 1 (cache miss): must stop immediately after STRH at 0x2004 (3 cycles < 64)!
        let ci1 = cpu_i.step_block(&mut bus_i, 64);
        let cc1 = cpu_c.step_block(&mut bus_c, 64);
        assert_eq!(ci1, 3);
        assert_eq!(cc1, 3);
        assert_eq!(cpu_i.pc(), 0x2008);
        assert_eq!(cpu_c.pc(), 0x2008);
        assert_eq!(cpu_i.reg(0), 1);
        assert_eq!(cpu_i.reg(1), 0);
        assert_eq!(cpu_i.reg(2), 0);
        assert!(bus_i.yield_pending && bus_c.yield_pending);
        assert_eq!(bus_c.inner.read_u16_raw(IPCSYNC_ADDR), 1);
        assert_cpu_parity(
            &cpu_i,
            &cpu_c,
            &bus_i.inner,
            &bus_c.inner,
            "ARM mid-block yield #1",
        );

        // Peer CPU clears wakeup flag; Quantum 2 finishes tail block (0x2008..0x2010),
        // branches to cached block 0x2000 (cache HIT!), and yields mid-block again at 0x2004!
        bus_i.yield_pending = false;
        bus_c.yield_pending = false;
        let ci2 = cpu_i.step_block(&mut bus_i, 64);
        let cc2 = cpu_c.step_block(&mut bus_c, 64);
        // Cycles: ADD R1(1) + ADD R2(1) + B(3) + ADD R0(1) + STRH(2) = 8 cycles (< 64)
        assert_eq!(ci2, 8);
        assert_eq!(cc2, 8);
        assert_eq!(cpu_i.pc(), 0x2008);
        assert_eq!(cpu_c.pc(), 0x2008);
        assert_eq!(cpu_i.reg(0), 2);
        assert_eq!(cpu_i.reg(1), 1);
        assert_eq!(cpu_i.reg(2), 1);
        assert!(cpu_c.executor().hits() >= 1);
        assert!(bus_i.yield_pending && bus_c.yield_pending);
        assert_eq!(bus_c.yield_writes, 2);
        assert_cpu_parity(
            &cpu_i,
            &cpu_c,
            &bus_i.inner,
            &bus_c.inner,
            "ARM mid-block yield #2 (cache hit)",
        );
    }

    // 2. Thumb straight-line block mid-block & mid-quantum yield (ARM946E-S)
    {
        let mut bus_template = YieldingBus::new(IPCSYNC_ADDR);
        bus_template.inner.load_thumb(
            0x3000,
            &[
                0x3001, // 0x3000: ADD R0, #1 (1 cyc)
                0x8018, // 0x3002: STRH R0, [R3, #0] (1 cyc on ARM946E-S -> yields!)
                0x3101, // 0x3004: ADD R1, #1 (1 cyc)
                0x3201, // 0x3006: ADD R2, #1 (1 cyc)
                0xE7FA, // 0x3008: B 0x3000 (3 cyc)
            ],
        );

        let mut bus_i = bus_template.clone();
        let mut bus_c = bus_template;
        let mut cpu_i: CpuArm<ArmV5TE, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut cpu_c: CpuArm<ArmV5TE, DecodedBlockCache> = CpuArm::new();
        cpu_i.set_thumb(true);
        cpu_i.set_pc(0x3000);
        cpu_i.set_reg(3, IPCSYNC_ADDR);
        cpu_c.set_thumb(true);
        cpu_c.set_pc(0x3000);
        cpu_c.set_reg(3, IPCSYNC_ADDR);

        let ci1 = cpu_i.step_block(&mut bus_i, 64);
        let cc1 = cpu_c.step_block(&mut bus_c, 64);
        assert_eq!(ci1, 2);
        assert_eq!(cc1, 2);
        assert_eq!(cpu_i.pc(), 0x3004);
        assert_eq!(cpu_i.reg(0), 1);
        assert_eq!(cpu_i.reg(1), 0);
        assert_cpu_parity(
            &cpu_i,
            &cpu_c,
            &bus_i.inner,
            &bus_c.inner,
            "Thumb mid-block yield #1",
        );

        bus_i.yield_pending = false;
        bus_c.yield_pending = false;
        let ci2 = cpu_i.step_block(&mut bus_i, 64);
        let cc2 = cpu_c.step_block(&mut bus_c, 64);
        assert_eq!(ci2, 7);
        assert_eq!(cc2, 7);
        assert_eq!(cpu_i.pc(), 0x3004);
        assert_eq!(cpu_i.reg(0), 2);
        assert_eq!(cpu_i.reg(1), 1);
        assert_eq!(cpu_i.reg(2), 1);
        assert!(cpu_c.executor().hits() >= 1);
        assert_cpu_parity(
            &cpu_i,
            &cpu_c,
            &bus_i.inner,
            &bus_c.inner,
            "Thumb mid-block yield #2 (cache hit)",
        );
    }

    // 3. Same-page SMC store that also triggers `should_yield()` must STILL invalidate
    //    the cached code page before breaking out of `DecodedBlockCache::execute_block`!
    {
        let mut bus_template = YieldingBus::new(0x4004);
        bus_template.inner.load_arm(
            0x4000,
            &[
                enc::ldr_str_imm(true, true, false, false, false, 3, 2, 0), // 0x4000: STR R2, [R3]
                enc::dp_imm(0xE, 0x4, false, 0, 0, 0, 1), // 0x4004: patched to ADD R0, R0, #99
                enc::dp_imm(0xE, 0x4, false, 1, 1, 0, 1), // 0x4008: ADD R1, R1, #1
            ],
        );
        let patched_op = enc::dp_imm(0xE, 0x4, false, 0, 0, 0, 99);

        let mut bus_i = bus_template.clone();
        let mut bus_c = bus_template;
        let mut cpu_i: CpuArm<ArmV4T, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut cpu_c: CpuArm<ArmV4T, DecodedBlockCache> = CpuArm::new();

        // Pre-warm the `0x4004` block in `DecodedBlockCache` with the original `ADD R0, R0, #1`.
        cpu_i.set_pc(0x4004);
        cpu_c.set_pc(0x4004);
        assert_eq!(cpu_i.step_block(&mut bus_i, 2), 2);
        assert_eq!(cpu_c.step_block(&mut bus_c, 2), 2);
        assert_eq!(cpu_c.reg(0), 1);

        // Now execute `STR R2, [0x4004]` at `0x4000`, which both overwrites `0x4004` and yields!
        cpu_i.set_reg(0, 0);
        cpu_i.set_reg(1, 0);
        cpu_i.set_reg(2, patched_op);
        cpu_i.set_reg(3, 0x4004);
        cpu_i.set_pc(0x4000);
        cpu_c.set_reg(0, 0);
        cpu_c.set_reg(1, 0);
        cpu_c.set_reg(2, patched_op);
        cpu_c.set_reg(3, 0x4004);
        cpu_c.set_pc(0x4000);

        let ci1 = cpu_i.step_block(&mut bus_i, 64);
        let cc1 = cpu_c.step_block(&mut bus_c, 64);
        assert_eq!(ci1, 2);
        assert_eq!(cc1, 2);
        assert_eq!(cpu_i.pc(), 0x4004);
        assert_eq!(cpu_i.reg(0), 0);
        assert!(bus_i.yield_pending && bus_c.yield_pending);
        assert_cpu_parity(&cpu_i, &cpu_c, &bus_i.inner, &bus_c.inner, "SMC + yield #1");

        // On resume, `0x4004` must re-decode the patched `ADD R0, R0, #99`, NOT stale cache!
        bus_i.yield_pending = false;
        bus_c.yield_pending = false;
        let ci2 = cpu_i.step_block(&mut bus_i, 2);
        let cc2 = cpu_c.step_block(&mut bus_c, 2);
        assert_eq!(ci2, 2);
        assert_eq!(cc2, 2);
        assert_eq!(cpu_i.reg(0), 99);
        assert_eq!(cpu_c.reg(0), 99);
        assert_eq!(cpu_i.reg(1), 1);
        assert_eq!(cpu_c.reg(1), 1);
        assert_cpu_parity(&cpu_i, &cpu_c, &bus_i.inner, &bus_c.inner, "SMC + yield #2");
    }

    // 4. `CpuArm::run_cycles` also respects `should_yield()` immediately.
    {
        let mut bus = YieldingBus::new(IPCSYNC_ADDR);
        bus.inner.load_arm(
            0x5000,
            &[
                enc::dp_imm(0xE, 0x4, false, 0, 0, 0, 1), // 0x5000: ADD R0, R0, #1 (1 cyc)
                enc::halfword_imm(true, true, false, false, 1, 8, 0, 0), // 0x5004: STRH R0, [R8] (2 cyc -> yields!)
                enc::dp_imm(0xE, 0x4, false, 1, 1, 0, 1), // 0x5008: ADD R1, R1, #1 (not reached)
            ],
        );
        let mut cpu = Arm7Tdmi::new();
        cpu.set_pc(0x5000);
        cpu.set_reg(8, IPCSYNC_ADDR);
        assert_eq!(cpu.run_cycles(&mut bus, 64), 3);
        assert_eq!(cpu.pc(), 0x5008);
        assert_eq!(cpu.reg(0), 1);
        assert_eq!(cpu.reg(1), 0);
        assert!(bus.yield_pending);
    }
}

// ============================================================================
// 13. ARM946E-S (ArmV5TE) Harvard 5-Stage Load/Store & 32x16 MAC Timing vs
//     ARM7TDMI (ArmV4T) Von Neumann & 32x8 Booth Timing
// ============================================================================

#[test]
fn arm946es_harvard_load_store_and_32x16_mac_timing_vs_arm7tdmi() {
    #[derive(Clone)]
    struct SplitWaitBus {
        inner: TestBus,
        wait_fetch: u32,
    }

    impl SplitWaitBus {
        fn new(wait_fetch: u32, wait_read: u32, wait_write: u32) -> Self {
            let mut inner = TestBus::new();
            inner.wait_read = wait_read;
            inner.wait_write = wait_write;
            Self { inner, wait_fetch }
        }
    }

    impl BusArm for SplitWaitBus {
        fn read8(&mut self, addr: u32) -> (u8, u32) {
            self.inner.read8(addr)
        }
        fn read16(&mut self, addr: u32) -> (u16, u32) {
            self.inner.read16(addr)
        }
        fn read32(&mut self, addr: u32) -> (u32, u32) {
            self.inner.read32(addr)
        }
        fn write8(&mut self, addr: u32, val: u8) -> u32 {
            self.inner.write8(addr, val)
        }
        fn write16(&mut self, addr: u32, val: u16) -> u32 {
            self.inner.write16(addr, val)
        }
        fn write32(&mut self, addr: u32, val: u32) -> u32 {
            self.inner.write32(addr, val)
        }
        fn peek32(&self, addr: u32) -> u32 {
            self.inner.peek32(addr)
        }
        fn fetch32(&mut self, addr: u32) -> (u32, u32) {
            (self.inner.read_u32_raw(addr & !3), self.wait_fetch)
        }
        fn fetch16(&mut self, addr: u32) -> (u16, u32) {
            (self.inner.read_u16_raw(addr & !1), self.wait_fetch)
        }
        fn fetch_cycles(&mut self, _addr: u32, _thumb: bool) -> u32 {
            self.wait_fetch
        }
        fn idle_cycles(&mut self, cycles: u32) {
            self.inner.idle_cycles(cycles);
        }
    }

    // Helper: run one ARM opcode on both ArmV4T and ArmV5TE (checking
    // InterpreterExecutor == DecodedBlockCache parity on both) and return
    // `(v4_cycles, v4_idle, v5_cycles, v5_idle)`.
    let run_arm_op = |opcode: u32,
                      regs: [u32; 16],
                      mem_words: &[(u32, u32)],
                      wait_fetch: u32,
                      wait_read: u32,
                      wait_write: u32|
     -> (u32, u64, u32, u64) {
        let mut bus_tpl = SplitWaitBus::new(wait_fetch, wait_read, wait_write);
        bus_tpl.inner.load_arm(0x1000, &[opcode]);
        for &(addr, val) in mem_words {
            bus_tpl.inner.write_u32_raw(addr, val);
        }

        let init_cpu = |cpu_i: &mut CpuArm<ArmV4T, InterpreterExecutor>,
                        cpu_c: &mut CpuArm<ArmV4T, DecodedBlockCache>| {
            for (r, &v) in regs.iter().enumerate().take(15) {
                cpu_i.set_reg(r, v);
                cpu_c.set_reg(r, v);
            }
            cpu_i.set_pc(0x1000);
            cpu_c.set_pc(0x1000);
        };
        let mut b4_i = bus_tpl.clone();
        let mut b4_c = bus_tpl.clone();
        let mut c4_i: CpuArm<ArmV4T, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut c4_c: CpuArm<ArmV4T, DecodedBlockCache> = CpuArm::new();
        init_cpu(&mut c4_i, &mut c4_c);
        let cyc4_i = c4_i.step(&mut b4_i);
        let cyc4_c = c4_c.step_block(&mut b4_c, 1);
        assert_eq!(cyc4_i, cyc4_c);
        assert_eq!(b4_i.inner.idle_count, b4_c.inner.idle_count);
        assert_cpu_parity(&c4_i, &c4_c, &b4_i.inner, &b4_c.inner, "v4 parity");

        let mut b5_i = bus_tpl.clone();
        let mut b5_c = bus_tpl;
        let mut c5_i: CpuArm<ArmV5TE, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut c5_c: CpuArm<ArmV5TE, DecodedBlockCache> = CpuArm::new();
        for (r, &v) in regs.iter().enumerate().take(15) {
            c5_i.set_reg(r, v);
            c5_c.set_reg(r, v);
        }
        c5_i.set_pc(0x1000);
        c5_c.set_pc(0x1000);
        let cyc5_i = c5_i.step(&mut b5_i);
        let cyc5_c = c5_c.step_block(&mut b5_c, 1);
        assert_eq!(cyc5_i, cyc5_c);
        assert_eq!(b5_i.inner.idle_count, b5_c.inner.idle_count);
        assert_cpu_parity(&c5_i, &c5_c, &b5_i.inner, &b5_c.inner, "v5 parity");

        (cyc4_i, b4_i.inner.idle_count, cyc5_i, b5_i.inner.idle_count)
    };

    // Helper: run one Thumb opcode on both ArmV4T and ArmV5TE.
    let run_thumb_op = |opcode: u16,
                        regs: [u32; 16],
                        mem_words: &[(u32, u32)],
                        wait_fetch: u32,
                        wait_read: u32,
                        wait_write: u32|
     -> (u32, u64, u32, u64) {
        let mut bus_tpl = SplitWaitBus::new(wait_fetch, wait_read, wait_write);
        bus_tpl.inner.load_thumb(0x1000, &[opcode]);
        for &(addr, val) in mem_words {
            bus_tpl.inner.write_u32_raw(addr, val);
        }

        let mut b4_i = bus_tpl.clone();
        let mut b4_c = bus_tpl.clone();
        let mut c4_i: CpuArm<ArmV4T, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut c4_c: CpuArm<ArmV4T, DecodedBlockCache> = CpuArm::new();
        for (r, &v) in regs.iter().enumerate().take(15) {
            c4_i.set_reg(r, v);
            c4_c.set_reg(r, v);
        }
        c4_i.set_thumb(true);
        c4_c.set_thumb(true);
        c4_i.set_pc(0x1000);
        c4_c.set_pc(0x1000);
        let cyc4_i = c4_i.step(&mut b4_i);
        let cyc4_c = c4_c.step_block(&mut b4_c, 1);
        assert_eq!(cyc4_i, cyc4_c);
        assert_eq!(b4_i.inner.idle_count, b4_c.inner.idle_count);
        assert_cpu_parity(&c4_i, &c4_c, &b4_i.inner, &b4_c.inner, "thumb v4 parity");

        let mut b5_i = bus_tpl.clone();
        let mut b5_c = bus_tpl;
        let mut c5_i: CpuArm<ArmV5TE, InterpreterExecutor> =
            CpuArm::with_executor(InterpreterExecutor);
        let mut c5_c: CpuArm<ArmV5TE, DecodedBlockCache> = CpuArm::new();
        for (r, &v) in regs.iter().enumerate().take(15) {
            c5_i.set_reg(r, v);
            c5_c.set_reg(r, v);
        }
        c5_i.set_thumb(true);
        c5_c.set_thumb(true);
        c5_i.set_pc(0x1000);
        c5_c.set_pc(0x1000);
        let cyc5_i = c5_i.step(&mut b5_i);
        let cyc5_c = c5_c.step_block(&mut b5_c, 1);
        assert_eq!(cyc5_i, cyc5_c);
        assert_eq!(b5_i.inner.idle_count, b5_c.inner.idle_count);
        assert_cpu_parity(&c5_i, &c5_c, &b5_i.inner, &b5_c.inner, "thumb v5 parity");

        (cyc4_i, b4_i.inner.idle_count, cyc5_i, b5_i.inner.idle_count)
    };

    let mut base_regs = [0u32; 16];
    base_regs[0] = 0x2000;
    base_regs[1] = 0x0000_0004;
    base_regs[2] = 0xDEAD_BEEF;
    base_regs[13] = 0x3000; // SP

    // 1. ARM single load/store: LDR, STR, LDRB, STRB, LDRH, STRH, LDRSB, LDRSH
    //    - ITCM/DTCM (fetch=1, mem=1): v4 LDR=3 (idle 1), STR=2; v5 LDR=1 (idle 0), STR=1
    let ldr_r2 = enc::ldr_str_imm(true, true, false, false, true, 0, 2, 0);
    let str_r2 = enc::ldr_str_imm(true, true, false, false, false, 0, 2, 0);
    let ldrb_r2 = enc::ldr_str_imm(true, true, true, false, true, 0, 2, 0);
    let strb_r2 = enc::ldr_str_imm(true, true, true, false, false, 0, 2, 0);
    let ldrh_r2 = enc::halfword_imm(true, true, false, true, 1, 0, 2, 0);
    let strh_r2 = enc::halfword_imm(true, true, false, false, 1, 0, 2, 0);
    let ldrsb_r2 = enc::halfword_imm(true, true, false, true, 2, 0, 2, 0);
    let ldrsh_r2 = enc::halfword_imm(true, true, false, true, 3, 0, 2, 0);
    let ldr_pc = enc::ldr_str_imm(true, true, false, false, true, 0, 15, 0);
    let ldrh_pc = enc::halfword_imm(true, true, false, true, 1, 0, 15, 0);

    for op in [ldr_r2, ldrb_r2, ldrh_r2, ldrsb_r2, ldrsh_r2] {
        // Equal wait (1, 1): v4 = 1+1+1 = 3 (idle 1); v5 = max(1,1) = 1 (idle 0)
        assert_eq!(
            run_arm_op(op, base_regs, &[(0x2000, 0x1234)], 1, 1, 1),
            (3, 1, 1, 0)
        );
        // Slow fetch, fast data (3, 1): v4 = 3+1+1 = 5; v5 = max(3,1) = 3
        assert_eq!(
            run_arm_op(op, base_regs, &[(0x2000, 0x1234)], 3, 1, 1),
            (5, 1, 3, 0)
        );
        // Fast fetch, slow data (1, 4): v4 = 1+4+1 = 6; v5 = max(1,4) = 4
        assert_eq!(
            run_arm_op(op, base_regs, &[(0x2000, 0x1234)], 1, 4, 1),
            (6, 1, 4, 0)
        );
    }
    for op in [str_r2, strb_r2, strh_r2] {
        assert_eq!(run_arm_op(op, base_regs, &[], 1, 1, 1), (2, 0, 1, 0));
        assert_eq!(run_arm_op(op, base_regs, &[], 3, 1, 1), (4, 0, 3, 0));
        assert_eq!(run_arm_op(op, base_regs, &[], 1, 1, 4), (5, 0, 4, 0));
    }
    // Load to PC: +2 pipeline flush on both, no Von Neumann +1 load idle on v5
    assert_eq!(
        run_arm_op(ldr_pc, base_regs, &[(0x2000, 0x4000)], 1, 1, 1),
        (5, 3, 3, 2)
    );
    assert_eq!(
        run_arm_op(ldr_pc, base_regs, &[(0x2000, 0x4000)], 2, 4, 1),
        (9, 3, 6, 2)
    );
    assert_eq!(
        run_arm_op(ldrh_pc, base_regs, &[(0x2000, 0x4000)], 1, 1, 1),
        (5, 3, 3, 2)
    );

    // 2. ARMv5TE LDRD / STRD: fetch_cycles.max(c1 + c2) (+2 if PC writeback)
    let ldrd_r2 = enc::halfword_imm(true, true, false, false, 2, 0, 2, 0);
    let strd_r2 = enc::halfword_imm(true, true, false, false, 3, 0, 2, 0);
    let ldrd_pc_wb = enc::halfword_imm(true, true, true, false, 2, 15, 2, 8);
    let strd_pc_wb = enc::halfword_imm(true, true, true, false, 3, 15, 2, 8);
    {
        for (op, wait_f, wait_r, wait_w, exp_cyc, exp_idle) in [
            (ldrd_r2, 1, 1, 1, 2, 0u64),
            (ldrd_r2, 3, 1, 1, 3, 0),
            (ldrd_r2, 1, 2, 1, 4, 0),
            (strd_r2, 1, 1, 1, 2, 0),
            (strd_r2, 3, 1, 1, 3, 0),
            (strd_r2, 1, 1, 2, 4, 0),
            (ldrd_pc_wb, 1, 1, 1, 4, 2),
            (strd_pc_wb, 1, 1, 1, 4, 2),
        ] {
            let mut bus_i = SplitWaitBus::new(wait_f, wait_r, wait_w);
            bus_i.inner.load_arm(0x1000, &[op]);
            let mut bus_c = bus_i.clone();
            let mut c5_i: CpuArm<ArmV5TE, InterpreterExecutor> =
                CpuArm::with_executor(InterpreterExecutor);
            let mut c5_c: CpuArm<ArmV5TE, DecodedBlockCache> = CpuArm::new();
            c5_i.set_reg(0, 0x2000);
            c5_c.set_reg(0, 0x2000);
            c5_i.set_pc(0x1000);
            c5_c.set_pc(0x1000);
            assert_eq!(c5_i.step(&mut bus_i), exp_cyc);
            assert_eq!(c5_c.step_block(&mut bus_c, 1), exp_cyc);
            assert_eq!(bus_i.inner.idle_count, exp_idle);
            assert_eq!(bus_c.inner.idle_count, exp_idle);
            assert_cpu_parity(&c5_i, &c5_c, &bus_i.inner, &bus_c.inner, "LDRD/STRD");
        }
    }

    // 3. ARM LDM / STM (3 regs; and LDM with PC)
    let ldm_3 = enc::ldm_stm(false, true, false, false, true, 0, 0b0000_0000_0000_1110);
    let stm_3 = enc::ldm_stm(false, true, false, false, false, 0, 0b0000_0000_0000_1110);
    let ldm_pc = enc::ldm_stm(false, true, false, false, true, 0, 0b1000_0000_0000_0110);
    assert_eq!(run_arm_op(ldm_3, base_regs, &[], 1, 1, 1), (5, 1, 3, 0));
    assert_eq!(run_arm_op(ldm_3, base_regs, &[], 5, 1, 1), (9, 1, 5, 0));
    assert_eq!(run_arm_op(stm_3, base_regs, &[], 1, 1, 1), (4, 0, 3, 0));
    assert_eq!(run_arm_op(stm_3, base_regs, &[], 5, 1, 1), (8, 0, 5, 0));
    assert_eq!(
        run_arm_op(ldm_pc, base_regs, &[(0x2008, 0x4000)], 1, 1, 1),
        (7, 3, 5, 2)
    );

    // 4. Thumb loads/stores, PUSH/POP, LDMIA/STMIA
    //    - 0x4A00: LDR R2, [PC, #0]
    //    - 0x6802: LDR R2, [R0, #0]   | 0x6002: STR R2, [R0, #0]
    //    - 0x5842: LDR R2, [R0, R1]   | 0x5042: STR R2, [R0, R1]
    //    - 0x8802: LDRH R2, [R0, #0]  | 0x8002: STRH R2, [R0, #0]
    //    - 0x5A42: LDRH R2, [R0, R1]  | 0x5242: STRH R2, [R0, R1]
    //    - 0x5642: LDRSB R2, [R0, R1] | 0x5E42: LDRSH R2, [R0, R1]
    //    - 0x9A00: LDR R2, [SP, #0]   | 0x9200: STR R2, [SP, #0]
    for op in [
        0x4A00u16, 0x6802, 0x5842, 0x8802, 0x5A42, 0x5642, 0x5E42, 0x9A00,
    ] {
        assert_eq!(run_thumb_op(op, base_regs, &[], 1, 1, 1), (3, 1, 1, 0));
        assert_eq!(run_thumb_op(op, base_regs, &[], 3, 1, 1), (5, 1, 3, 0));
        assert_eq!(run_thumb_op(op, base_regs, &[], 1, 4, 1), (6, 1, 4, 0));
    }
    for op in [0x6002u16, 0x5042, 0x8002, 0x5242, 0x9200] {
        assert_eq!(run_thumb_op(op, base_regs, &[], 1, 1, 1), (2, 0, 1, 0));
        assert_eq!(run_thumb_op(op, base_regs, &[], 3, 1, 1), (4, 0, 3, 0));
        assert_eq!(run_thumb_op(op, base_regs, &[], 1, 1, 4), (5, 0, 4, 0));
    }
    // Thumb PUSH {R1, R2, LR} (0xB506), POP {R1, R2} (0xBC06), POP {R1, R2, PC} (0xBD06)
    assert_eq!(run_thumb_op(0xB506, base_regs, &[], 1, 1, 1), (4, 0, 3, 0));
    assert_eq!(run_thumb_op(0xBC06, base_regs, &[], 1, 1, 1), (4, 1, 2, 0));
    assert_eq!(
        run_thumb_op(0xBD06, base_regs, &[(0x3008, 0x4001)], 1, 1, 1),
        (7, 3, 5, 2)
    );
    // Thumb LDMIA R0!, {R1, R2} (0xC806), STMIA R0!, {R1, R2} (0xC006)
    assert_eq!(run_thumb_op(0xC806, base_regs, &[], 1, 1, 1), (4, 1, 2, 0));
    assert_eq!(run_thumb_op(0xC006, base_regs, &[], 1, 1, 1), (3, 0, 2, 0));

    // 5. ARM9E-S 32x16 early-terminated MAC vs ARM7TDMI 32x8 Booth multiplier
    let mul_op = enc::mul(false, false, 0, 0, 2, 1); // MUL R0, R1, R2 (Rs = R2)
    let mla_op = enc::mul(true, false, 0, 3, 2, 1); // MLA R0, R1, R2, R3 (Rs = R2)
    let smull_op = enc::mull(true, false, false, 4, 0, 2, 1); // SMULL R0, R4, R1, R2
    let smlal_op = enc::mull(true, true, false, 4, 0, 2, 1); // SMLAL R0, R4, R1, R2
    let umull_op = enc::mull(false, false, false, 4, 0, 2, 1); // UMULL R0, R4, R1, R2
    let umlal_op = enc::mull(false, true, false, 4, 0, 2, 1); // UMLAL R0, R4, R1, R2
    let thumb_mul = 0x434Au16; // MUL R2, R1 (lhs = R2 = Rs)

    let mul_regs = |rs: u32| -> [u32; 16] {
        let mut r = [0u32; 16];
        r[1] = 0x0012_3456;
        r[2] = rs;
        r[3] = 0x0000_0007;
        r
    };

    // Signed Rs boundaries:
    //   0x0000_0005 (+5):     v4 booth=1; v5 16-bit -> idle=1
    //   0x0000_7FFF (+32767): v4 booth=2; v5 16-bit -> idle=1
    //   0xFFFF_8000 (-32768): v4 booth=2; v5 16-bit -> idle=1
    //   0x0000_8000 (+32768): v4 booth=2; v5 >16-bit signed -> idle=2
    //   0xFFFF_7FFF (-32769): v4 booth=2; v5 >16-bit signed -> idle=2
    //   0xFFFE_FFFF (-65537): v4 booth=3; v5 >16-bit signed -> idle=2
    //   0x1234_5678 (32-bit): v4 booth=4; v5 32-bit -> idle=2
    for (rs, v4_booth, v5_idle) in [
        (0x0000_0005u32, 1u32, 1u32),
        (0x0000_7FFFu32, 2, 1),
        (0xFFFF_8000u32, 2, 1),
        (0x0000_8000u32, 2, 2),
        (0xFFFF_7FFFu32, 2, 2),
        (0xFFFE_FFFFu32, 3, 2),
        (0x1234_5678u32, 4, 2),
    ] {
        let r = mul_regs(rs);
        // MUL: v4 = 1 + booth; v5 = 1 + v5_idle
        assert_eq!(
            run_arm_op(mul_op, r, &[], 1, 1, 1),
            (
                1 + v4_booth,
                u64::from(v4_booth),
                1 + v5_idle,
                u64::from(v5_idle)
            )
        );
        // MLA: v4 = 1 + booth + 1; v5 = 1 + v5_idle (MAC folds accumulate)
        assert_eq!(
            run_arm_op(mla_op, r, &[], 1, 1, 1),
            (
                2 + v4_booth,
                u64::from(v4_booth + 1),
                1 + v5_idle,
                u64::from(v5_idle)
            )
        );
        // SMULL: v4 = 2 + booth; v5 = 2 + v5_idle (+1 for 64-bit long)
        assert_eq!(
            run_arm_op(smull_op, r, &[], 1, 1, 1),
            (
                2 + v4_booth,
                u64::from(v4_booth + 1),
                2 + v5_idle,
                u64::from(v5_idle + 1)
            )
        );
        // SMLAL: v4 = 3 + booth; v5 = 2 + v5_idle (+1 for 64-bit long/accumulate)
        assert_eq!(
            run_arm_op(smlal_op, r, &[], 1, 1, 1),
            (
                3 + v4_booth,
                u64::from(v4_booth + 2),
                2 + v5_idle,
                u64::from(v5_idle + 1)
            )
        );
        // Thumb MUL: v4 = 1 + booth; v5 = 1 + v5_idle
        assert_eq!(
            run_thumb_op(thumb_mul, r, &[], 1, 1, 1),
            (
                1 + v4_booth,
                u64::from(v4_booth),
                1 + v5_idle,
                u64::from(v5_idle)
            )
        );
    }

    // Unsigned Rs boundaries for UMULL / UMLAL:
    //   0x0000_00FF (255):   v4 booth=1; v5 16-bit -> idle=1 (+1 long = 2)
    //   0x0000_FFFF (65535): v4 booth=2; v5 16-bit -> idle=1 (+1 long = 2)
    //   0x0001_0000 (65536): v4 booth=3; v5 >16-bit -> idle=2 (+1 long = 3)
    //   0xFFFF_FFFF (max):   v4 booth=4; v5 >16-bit -> idle=2 (+1 long = 3)
    for (rs, v4_booth, v5_idle) in [
        (0x0000_00FFu32, 1u32, 1u32),
        (0x0000_FFFFu32, 2, 1),
        (0x0001_0000u32, 3, 2),
        (0xFFFF_FFFFu32, 4, 2),
    ] {
        let r = mul_regs(rs);
        assert_eq!(
            run_arm_op(umull_op, r, &[], 1, 1, 1),
            (
                2 + v4_booth,
                u64::from(v4_booth + 1),
                2 + v5_idle,
                u64::from(v5_idle + 1)
            )
        );
        assert_eq!(
            run_arm_op(umlal_op, r, &[], 1, 1, 1),
            (
                3 + v4_booth,
                u64::from(v4_booth + 2),
                2 + v5_idle,
                u64::from(v5_idle + 1)
            )
        );
    }
}
