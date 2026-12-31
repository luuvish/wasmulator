// SPDX-License-Identifier: MIT
//! Comprehensive Hitachi SH-2 (SH7604) ISA, delay-slot, `DIV1` (`m == n`),
//! `MAC.W`/`MAC.L` saturation, `TAS.B`, `RTE` post-delay-slot `SR` commit,
//! `TRAPA`, `SLEEP`, exceptions, exact cycle counts, and disassembler tests.

use wasmulator_cpu_sh2::{
    decode_sh2, disasm_sh2, reg, sr_bit, vec_num, CpuSh2, OpKind, Sh2Bus, Sh2Interpreter,
};

struct TestBus {
    ram: Vec<u8>,
}

impl TestBus {
    fn new(size: usize) -> Self {
        Self { ram: vec![0; size] }
    }

    fn write_u16_be(&mut self, addr: u32, val: u16) {
        let o = addr as usize;
        self.ram[o..o + 2].copy_from_slice(&val.to_be_bytes());
    }

    fn write_u32_be(&mut self, addr: u32, val: u32) {
        let o = addr as usize;
        self.ram[o..o + 4].copy_from_slice(&val.to_be_bytes());
    }

    fn read_u32_be(&self, addr: u32) -> u32 {
        let o = addr as usize;
        u32::from_be_bytes([
            self.ram[o],
            self.ram[o + 1],
            self.ram[o + 2],
            self.ram[o + 3],
        ])
    }

    fn load_code(&mut self, addr: u32, ops: &[u16]) {
        for (i, &op) in ops.iter().enumerate() {
            self.write_u16_be(addr + (i as u32) * 2, op);
        }
    }
}

impl Sh2Bus for TestBus {
    fn read8(&mut self, addr: u32) -> u8 {
        self.ram.get(addr as usize).copied().unwrap_or(0)
    }
    fn read16(&mut self, addr: u32) -> u16 {
        let o = addr as usize;
        if o + 2 <= self.ram.len() {
            u16::from_be_bytes([self.ram[o], self.ram[o + 1]])
        } else {
            0
        }
    }
    fn read32(&mut self, addr: u32) -> u32 {
        let o = addr as usize;
        if o + 4 <= self.ram.len() {
            u32::from_be_bytes([
                self.ram[o],
                self.ram[o + 1],
                self.ram[o + 2],
                self.ram[o + 3],
            ])
        } else {
            0
        }
    }
    fn write8(&mut self, addr: u32, val: u8) {
        if let Some(b) = self.ram.get_mut(addr as usize) {
            *b = val;
        }
    }
    fn write16(&mut self, addr: u32, val: u16) {
        let o = addr as usize;
        if o + 2 <= self.ram.len() {
            self.ram[o..o + 2].copy_from_slice(&val.to_be_bytes());
        }
    }
    fn write32(&mut self, addr: u32, val: u32) {
        let o = addr as usize;
        if o + 4 <= self.ram.len() {
            self.ram[o..o + 4].copy_from_slice(&val.to_be_bytes());
        }
    }
    fn read_code16(&self, addr: u32) -> u16 {
        let o = addr as usize;
        if o + 2 <= self.ram.len() {
            u16::from_be_bytes([self.ram[o], self.ram[o + 1]])
        } else {
            0
        }
    }
}

#[test]
fn test_power_on_and_manual_reset_vectors() {
    let mut bus = TestBus::new(0x10000);
    bus.write_u32_be(0x00, 0x0000_1234); // Power-on PC
    bus.write_u32_be(0x04, 0x0000_F000); // Power-on SP
    bus.write_u32_be(0x08, 0x0000_5678); // Manual PC
    bus.write_u32_be(0x0C, 0x0000_E000); // Manual SP

    let mut cpu = CpuSh2::new();
    cpu.power_on_reset(&mut bus);
    assert_eq!(cpu.pc(), 0x0000_1234);
    assert_eq!(cpu.gpr(reg::SP), 0x0000_F000);
    assert_eq!(cpu.sr(), sr_bit::RESET);
    assert_eq!(cpu.vbr(), 0);

    cpu.manual_reset(&mut bus);
    assert_eq!(cpu.pc(), 0x0000_5678);
    assert_eq!(cpu.gpr(reg::SP), 0x0000_E000);
    assert_eq!(cpu.sr(), sr_bit::RESET);
}

#[test]
fn test_sh4_only_opcodes_decode_illegal_on_sh2() {
    for &raw in &[
        0xF000u16, // FADD FR0, FR0 (SH-4 FPU)
        0xF1FD,    // FTRV XMTRX, FV0 (SH-4 FPU)
        0x412C,    // SHAD R2, R1 (SH-3/SH-4)
        0x412D,    // SHLD R2, R1 (SH-3/SH-4)
        0x0048,    // CLRS (SH-3/SH-4)
        0x0058,    // SETS (SH-3/SH-4)
        0x0038,    // LDTLB (SH-3/SH-4)
        0x0183,    // PREF @R1 (SH-3/SH-4)
        0x0193,    // OCBI @R1 (SH-4)
        0x01A3,    // OCBP @R1 (SH-4)
        0x01B3,    // OCBWB @R1 (SH-4)
        0x01C3,    // MOVCA.L R0, @R1 (SH-4)
        0x0032,    // STC SSR, R0 (SH-3/SH-4)
        0x0042,    // STC SPC, R0 (SH-3/SH-4)
        0x0082,    // STC R0_BANK, R0 (SH-3/SH-4)
        0x005A,    // STS FPUL, R0 (SH-4)
        0x006A,    // STS FPSCR, R0 (SH-4)
    ] {
        assert_eq!(
            decode_sh2(raw).kind,
            OpKind::Illegal,
            "SH-4-only opcode 0x{raw:04X} must decode as Illegal on SH-2"
        );
    }
}

#[test]
fn test_data_transfer_big_endian_and_swaps() {
    let mut bus = TestBus::new(0x10000);
    bus.write_u32_be(0x2000, 0x8192_A3B4);

    let code: [u16; 14] = [
        0x6140, // MOV.B @R4, R1   -> sign-extended 0x81 = 0xFFFF_FF81
        0x6241, // MOV.W @R4, R2   -> sign-extended 0x8192 = 0xFFFF_8192
        0x6342, // MOV.L @R4, R3   -> 0x8192_A3B4
        0x6538, // SWAP.B R3, R5   -> 0x8192_B4A3
        0x6639, // SWAP.W R3, R6   -> 0xA3B4_8192
        0x265D, // XTRCT R5, R6    -> (R5[15:0] << 16) | R6[31:16] = 0xB4A3_A3B4
        0x2736, // MOV.L R3, @-R7  -> R7 -= 4; mem[R7] = 0x8192_A3B4
        0x6876, // MOV.L @R7+, R8  -> R8 = 0x8192_A3B4; R7 += 4
        0xC701, // MOVA @(0x1018), R0  (pc=1010 -> (1014 & !3) + 4 = 1018)
        0xD901, // MOV.L @(0x1018), R9 (pc=1012 -> (1016 & !3) + 4 = 1018)
        0x0018, // SETT
        0x0A29, // MOVT R10        -> 1
        0x0009, // NOP
        0x0009, // NOP
    ];
    bus.load_code(0x1000, &code);
    bus.write_u32_be(0x1018, 0xCAFE_BABE);

    let mut cpu = CpuSh2::with_executor(Sh2Interpreter);
    cpu.set_pc(0x1000);
    cpu.set_gpr(4, 0x2000);
    cpu.set_gpr(7, 0x3000);
    for _ in 0..12 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(1), 0xFFFF_FF81);
    assert_eq!(cpu.gpr(2), 0xFFFF_8192);
    assert_eq!(cpu.gpr(3), 0x8192_A3B4);
    assert_eq!(cpu.gpr(5), 0x8192_B4A3);
    assert_eq!(cpu.gpr(6), 0xB4A3_A3B4);
    assert_eq!(cpu.gpr(7), 0x3000);
    assert_eq!(cpu.gpr(8), 0x8192_A3B4);
    assert_eq!(bus.read_u32_be(0x2FFC), 0x8192_A3B4);
    assert_eq!(cpu.gpr(0), 0x1018);
    assert_eq!(cpu.gpr(9), 0xCAFE_BABE);
    assert_eq!(cpu.gpr(10), 1);
}

#[test]
fn test_alu_addc_addv_subc_subv_negc_shifts_logical_gbr() {
    let mut bus = TestBus::new(0x10000);
    bus.write8(0x4010, 0x0F);

    let code: [u16; 18] = [
        0x0018, // SETT
        0x312E, // ADDC R2, R1 (0xFFFF_FFFF + 0 + 1 = 0, T=1)
        0x334F, // ADDV R4, R3 (0x7FFF_FFFF + 1 = 0x8000_0000, T=1)
        0x356A, // SUBC R6, R5 (0 - 0 - 1 = 0xFFFF_FFFF, T=1)
        0x378B, // SUBV R8, R7 (0x8000_0000 - 1 = 0x7FFF_FFFF, T=1)
        0x699A, // NEGC R9, R9 (0 - 5 - 1 = -6, T=1)
        0xCC0F, // TST.B #0x0F, @(R0, GBR) -> (0x0F & 0x0F) != 0 => T=0 (3 cyc)
        0xCF50, // OR.B  #0x50, @(R0, GBR) -> 0x5F (3 cyc)
        0xCD3F, // AND.B #0x3F, @(R0, GBR) -> 0x1F (3 cyc)
        0xCEFF, // XOR.B #0xFF, @(R0, GBR) -> 0xE0 (3 cyc)
        0x4A24, // ROTCL R10
        0x4A25, // ROTCR R10
        0x4B00, // SHLL R11
        0x4B01, // SHLR R11
        0x4C21, // SHAR R12
        0x4D08, // SHLL2 R13
        0x4D18, // SHLL8 R13
        0x4D29, // SHLR16 R13
    ];
    bus.load_code(0x1000, &code);

    let mut cpu = CpuSh2::with_executor(Sh2Interpreter);
    cpu.set_pc(0x1000);
    cpu.set_gbr(0x4000);
    cpu.set_gpr(0, 0x10);
    cpu.set_gpr(1, 0xFFFF_FFFF);
    cpu.set_gpr(2, 0);
    cpu.set_gpr(3, 0x7FFF_FFFF);
    cpu.set_gpr(4, 1);
    cpu.set_gpr(5, 0);
    cpu.set_gpr(6, 0);
    cpu.set_gpr(7, 0x8000_0000);
    cpu.set_gpr(8, 1);
    cpu.set_gpr(9, 5);
    cpu.set_gpr(10, 0x8000_0001);
    cpu.set_gpr(11, 0x8000_0001);
    cpu.set_gpr(12, 0x8000_0001);
    cpu.set_gpr(13, 0x0012_3456);

    let mut total_cyc = 0;
    for _ in 0..code.len() {
        total_cyc += cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(1), 0);
    assert_eq!(cpu.gpr(3), 0x8000_0000);
    assert_eq!(cpu.gpr(5), 0xFFFF_FFFF);
    assert_eq!(cpu.gpr(7), 0x7FFF_FFFF);
    assert_eq!(cpu.gpr(9), (-6i32) as u32);
    assert_eq!(bus.read8(0x4010), 0xE0);
    assert_eq!(cpu.gpr(10), 0x8000_0001);
    assert_eq!(cpu.gpr(11), 0x0000_0001);
    assert_eq!(cpu.gpr(12), 0xC000_0000);
    assert_eq!(cpu.gpr(13), 0x0000_48D1);
    // 14 single-cycle + 4 three-cycle GBR byte RMW ops = 26 cycles!
    assert_eq!(total_cyc, 26);
}

#[test]
fn test_mul_dmul_and_mac_w_l_with_saturation_and_m_eq_n() {
    let mut bus = TestBus::new(0x10000);
    // Words at 0x2000: 0x7FFF (32767), 0x7FFF (32767)
    bus.write_u16_be(0x2000, 0x7FFF);
    bus.write_u16_be(0x2002, 0x7FFF);
    // Longwords at 0x2100: 0x4000_0000, 0x4000_0000
    bus.write_u32_be(0x2100, 0x4000_0000);
    bus.write_u32_be(0x2104, 0x4000_0000);

    let code: [u16; 12] = [
        0x212E, // MULU.W R2, R1 (2 cyc)
        0x212F, // MULS.W R2, R1 (2 cyc)
        0x0127, // MUL.L  R2, R1 (2 cyc)
        0x3125, // DMULU.L R2, R1 (2 cyc)
        0x312D, // DMULS.L R2, R1 (2 cyc)
        0x0028, // CLRMAC (1 cyc)
        0x444F, // MAC.W @R4+, @R4+ (m == n! S=0 -> 32767*32767 = 0x3FFF_0001; R4 += 4) (3 cyc)
        0x450E, // LDC R5, SR (sets S=1) (1 cyc)
        0x466F, // MAC.W @R6+, @R6+ (S=1 saturation: 0x7FFF_0000 + 0x3FFF_0001 -> clamp 0x7FFF_FFFF, MACH|=1) (3 cyc)
        0x0028, // CLRMAC (1 cyc)
        0x077F, // MAC.L @R7+, @R7+ (m == n! S=1 -> 0x4000_0000^2 = 0x1000_0000_0000_0000 -> clamp 48-bit 0x0000_7FFF_FFFF_FFFF!) (3 cyc)
        0x0009, // NOP
    ];
    bus.load_code(0x1000, &code);

    let mut cpu = CpuSh2::with_executor(Sh2Interpreter);
    cpu.set_pc(0x1000);
    cpu.set_gpr(1, 0xFFFF_FFFE); // -2
    cpu.set_gpr(2, 0x0000_0003); // 3
    cpu.set_gpr(4, 0x2000);
    cpu.set_gpr(5, sr_bit::S);
    cpu.set_gpr(6, 0x2000);
    cpu.set_gpr(7, 0x2100);

    // MULU.W: 0xFFFE * 3 = 0x2FFFA
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.macl(), 0x0002_FFFA);
    // MULS.W: -2 * 3 = -6
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.macl(), (-6i32) as u32);
    // MUL.L: -2 * 3 = -6
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.macl(), (-6i32) as u32);
    // DMULU.L: 0xFFFF_FFFE * 3 = 0x0000_0002_FFFF_FFFA
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.mach(), 0x0000_0002);
    assert_eq!(cpu.macl(), 0xFFFF_FFFA);
    // DMULS.L: -2 * 3 = -6 (0xFFFF_FFFF_FFFF_FFFA)
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.mach(), 0xFFFF_FFFF);
    assert_eq!(cpu.macl(), 0xFFFF_FFFA);
    // CLRMAC
    assert_eq!(cpu.step(&mut bus), 1);
    assert_eq!((cpu.mach(), cpu.macl()), (0, 0));
    // MAC.W @R4+, @R4+ (S=0)
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.gpr(4), 0x2004);
    assert_eq!(cpu.mach(), 0);
    assert_eq!(cpu.macl(), 32767 * 32767);
    // LDC R5, SR (S=1)
    assert_eq!(cpu.step(&mut bus), 1);
    assert!((cpu.sr() & sr_bit::S) != 0);
    // Seed MACL near i32::MAX, MACH = 0, run MAC.W (S=1) -> overflow clamps MACL & sets MACH bit 0!
    cpu.set_macl(0x7FFF_0000);
    cpu.set_mach(0);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.gpr(6), 0x2004);
    assert_eq!(cpu.macl(), 0x7FFF_FFFF);
    assert_eq!(cpu.mach(), 1);
    // CLRMAC + MAC.L @R7+, @R7+ (S=1 -> 48-bit clamp!)
    assert_eq!(cpu.step(&mut bus), 1);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.gpr(7), 0x2108);
    assert_eq!(cpu.mach(), 0x0000_7FFF);
    assert_eq!(cpu.macl(), 0xFFFF_FFFF);
}

#[test]
fn test_div0u_div0s_div1_full_32bit_and_same_register_renesas_spec() {
    let mut bus = TestBus::new(0x10000);

    // 1. Unsigned 32/16 division using standard SH-2 DIV0U + 16x (DIV1 R0, R1) + ROTCL R1:
    //    dividend R1 = 0x1234_5678, divisor R0 = 0x0000_1234 << 16 = 0x1234_0000
    //    Wait: 0x1234_5678 / 0x1234 = 0x0001_0004 (fits in 16-bit? 0x10004 > 0xFFFF! Use 0x091A_5678 / 0x1234 = 0x8004, rem 0x0E08!)
    let mut code = vec![0x0019u16]; // DIV0U
    code.resize(1 + 16, 0x3104); // 16x DIV1 R0, R1
    code.push(0x4124); // ROTCL R1 (final quotient in low 16 bits!)
    bus.load_code(0x1000, &code);

    let mut cpu = CpuSh2::with_executor(Sh2Interpreter);
    cpu.set_pc(0x1000);
    cpu.set_gpr(0, 0x1234_0000);
    cpu.set_gpr(1, 0x091A_5678);
    for _ in 0..code.len() {
        cpu.step(&mut bus);
    }
    let expected_q = 0x091A_5678u32 / 0x1234u32;
    assert_eq!(cpu.gpr(1) & 0xFFFF, expected_q);

    // 2. Renesas SH-2 spec critical edge case: `DIV1 R2, R2` (m == n)!
    //    Per Renesas SH-2 manual, `tmp2 = R[m]` MUST be captured BEFORE `R[n] <<= 1`!
    //    Setup: Q=0, M=0, T=1, R2 = 0x0000_0005.
    //    Pre-shift tmp2 = 5. Shifted R2 = (5 << 1) | 1 = 11.
    //    Since Q == M (0 == 0): R2 = 11 - 5 = 6 (NOT 11 - 11 = 0!), borrow = 0, new_q = 0, new_t = 1!
    bus.load_code(0x2000, &[0x0019, 0x0018, 0x3224]); // DIV0U; SETT; DIV1 R2, R2
    cpu.set_pc(0x2000);
    cpu.set_gpr(2, 5);
    for _ in 0..3 {
        cpu.step(&mut bus);
    }
    assert_eq!(
        cpu.gpr(2),
        6,
        "DIV1 Rn, Rn must save tmp2 = R[m] before shifting R[n]!"
    );
    assert!(!cpu.state().q_flag());
    assert!(cpu.state().t_flag());

    // 3. DIV0S sets Q, M, T = Q ^ M
    bus.load_code(0x2100, &[0x2127]); // DIV0S R2, R1
    cpu.set_pc(0x2100);
    cpu.set_gpr(1, 0x8000_0000); // negative -> Q = 1
    cpu.set_gpr(2, 0x0000_0005); // positive -> M = 0
    cpu.step(&mut bus);
    assert!(cpu.state().q_flag());
    assert!(!cpu.state().m_flag());
    assert!(cpu.state().t_flag());
}

#[test]
fn test_tas_b_atomic_rmw_and_cache_bypass() {
    let mut bus = TestBus::new(0x10000);
    bus.write8(0x3000, 0x00);
    bus.write8(0x3001, 0x01);

    let code: [u16; 2] = [
        0x411B, // TAS.B @R1 (0x00 -> T=1, writes 0x80, 4 cyc)
        0x421B, // TAS.B @R2 (0x01 -> T=0, writes 0x81, 4 cyc)
    ];
    bus.load_code(0x1000, &code);

    let mut cpu = CpuSh2::with_executor(Sh2Interpreter);
    cpu.set_pc(0x1000);
    cpu.set_gpr(1, 0x3000);
    cpu.set_gpr(2, 0x3001);

    assert_eq!(cpu.step(&mut bus), 4);
    assert!(cpu.state().t_flag());
    assert_eq!(bus.read8(0x3000), 0x80);

    assert_eq!(cpu.step(&mut bus), 4);
    assert!(!cpu.state().t_flag());
    assert_eq!(bus.read8(0x3001), 0x81);
}

#[test]
fn test_branch_exact_cycle_counts_and_delay_slots() {
    let mut bus = TestBus::new(0x10000);
    let code: [u16; 12] = [
        0x0008, // 1000: CLRT (1 cyc)
        0x8902, // 1002: BT +4 -> NOT taken (1 cyc)
        0x8B01, // 1004: BF +2 -> TAKEN to 100A (3 cyc!)
        0xE07F, // 1006: MOV #127, R0 (skipped)
        0x0009, // 1008: NOP (skipped)
        0x8D01, // 100A: BT/S +2 -> NOT taken (1 cyc)
        0x7101, // 100C: ADD #1, R1 (1 cyc)
        0x8F01, // 100E: BF/S +2 -> TAKEN to 1014 (2 cyc)
        0x0018, // 1010: SETT (delay slot modifies T=1, must NOT cancel taken BF/S!) (1 cyc)
        0xE07F, // 1012: skipped
        0x710A, // 1014: ADD #10, R1 (1 cyc)
        0x0009, // 1016: NOP
    ];
    bus.load_code(0x1000, &code);

    let mut cpu = CpuSh2::with_executor(Sh2Interpreter);
    cpu.set_pc(0x1000);

    assert_eq!(cpu.step(&mut bus), 1); // CLRT
    assert_eq!(cpu.step(&mut bus), 1); // BT not taken
    assert_eq!(cpu.step(&mut bus), 3); // BF taken!
    assert_eq!(cpu.pc(), 0x100A);
    assert_eq!(cpu.step(&mut bus), 1); // BT/S not taken
    assert_eq!(cpu.step(&mut bus), 1); // ADD #1, R1
    assert_eq!(cpu.step(&mut bus), 2); // BF/S taken!
    assert!(cpu.in_delay_slot());
    assert_eq!(cpu.step(&mut bus), 1); // SETT delay slot
    assert_eq!(cpu.pc(), 0x1014);
    assert!(cpu.state().t_flag());
    assert_eq!(cpu.step(&mut bus), 1); // ADD #10, R1
    assert_eq!(cpu.gpr(0), 0);
    assert_eq!(cpu.gpr(1), 11);
}

#[test]
fn test_rte_commits_sr_after_delay_slot_fetch_and_execute() {
    let mut bus = TestBus::new(0x10000);

    // Stack holds return PC = 0x2000 and saved SR = 0x0000_0000 (T=0, IMASK=0).
    bus.write_u32_be(0x4000, 0x0000_2000);
    bus.write_u32_be(0x4004, 0x0000_0000);

    // Handler at 0x1000 with current SR = 0x0000_00F1 (IMASK=15, T=1):
    //   1000: RTE (4 cyc; pops PC=0x2000, SR=0x0000 into pending buffer!)
    //   1002: STC SR, R0 (delay slot MUST observe pre-RTE SR = 0x00F1!)
    bus.load_code(0x1000, &[0x002B, 0x0002]);
    // Target at 0x2000: STC SR, R1 (MUST observe committed post-RTE SR = 0x0000!)
    bus.load_code(0x2000, &[0x0102]);

    let mut cpu = CpuSh2::with_executor(Sh2Interpreter);
    cpu.set_pc(0x1000);
    cpu.set_gpr(reg::SP, 0x4000);
    cpu.set_sr(0x0000_00F1); // IMASK=15, T=1

    assert_eq!(cpu.step(&mut bus), 4); // RTE
    assert_eq!(cpu.gpr(reg::SP), 0x4008);
    assert!(cpu.in_delay_slot());
    assert_eq!(cpu.sr(), 0x00F1, "SR must NOT commit before delay slot executes!");

    assert_eq!(cpu.step(&mut bus), 1); // STC SR, R0 in delay slot
    assert_eq!(cpu.gpr(0), 0x00F1, "Delay slot must see pre-RTE SR!");
    assert_eq!(cpu.pc(), 0x2000);
    assert_eq!(cpu.sr(), 0x0000, "Popped SR must commit AFTER delay slot!");

    assert_eq!(cpu.step(&mut bus), 1); // STC SR, R1 at target
    assert_eq!(cpu.gpr(1), 0x0000);

    // Verify delay slot modifying T (`SETT`) is overwritten by committed popped SR (T=0)!
    bus.write_u32_be(0x4000, 0x0000_2000);
    bus.write_u32_be(0x4004, 0x0000_0020); // IMASK=2, T=0
    bus.load_code(0x1010, &[0x002B, 0x0018]); // RTE; SETT
    cpu.set_pc(0x1010);
    cpu.set_gpr(reg::SP, 0x4000);
    cpu.set_sr(0x0000_00F0);
    cpu.step(&mut bus); // RTE
    cpu.step(&mut bus); // SETT in delay slot -> popped SR (0x20, T=0) commits after!
    assert_eq!(cpu.sr(), 0x0020);
    assert_eq!(cpu.pc(), 0x2000);

    // Verify Slot Illegal Instruction in RTE's delay slot pushes pre-RTE SR and rte_pc!
    bus.write_u32_be(0x5000 + u32::from(vec_num::SLOT_ILLEGAL_INSN) * 4, 0x3000);
    bus.write_u32_be(0x4000, 0x0000_2000);
    bus.write_u32_be(0x4004, 0x0000_0000);
    bus.load_code(0x1020, &[0x002B, 0xA000]); // RTE; BRA +0 (slot illegal!)
    cpu.set_vbr(0x5000);
    cpu.set_pc(0x1020);
    cpu.set_gpr(reg::SP, 0x4000);
    cpu.set_sr(0x0000_00F1);
    cpu.step(&mut bus); // RTE (SP -> 0x4008)
    cpu.step(&mut bus); // Slot Illegal! Pushes SR (0xF1) at 0x4004, saved_pc (0x1020) at 0x4000!
    assert_eq!(cpu.pc(), 0x3000);
    assert_eq!(bus.read_u32_be(0x4000), 0x1020);
    assert_eq!(bus.read_u32_be(0x4004), 0x00F1);
}

#[test]
fn test_trapa_illegal_addr_error_and_sleep() {
    let mut bus = TestBus::new(0x10000);
    bus.write_u32_be(0x5000 + 0x20 * 4, 0x2000); // TRAPA #0x20 vector
    bus.write_u32_be(0x5000 + u32::from(vec_num::ILLEGAL_INSN) * 4, 0x2100);
    bus.write_u32_be(0x5000 + u32::from(vec_num::CPU_ADDR_ERROR) * 4, 0x2200);

    // 1. TRAPA #0x20 -> 8 cycles, pushes SR and PC+2, leaves SR untouched
    bus.load_code(0x1000, &[0xC320]);
    let mut cpu = CpuSh2::with_executor(Sh2Interpreter);
    cpu.set_vbr(0x5000);
    cpu.set_pc(0x1000);
    cpu.set_sr(0x0000_0051);
    cpu.set_gpr(reg::SP, 0x4000);
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.pc(), 0x2000);
    assert_eq!(cpu.sr(), 0x0051);
    assert_eq!(cpu.gpr(reg::SP), 0x3FF8);
    assert_eq!(bus.read_u32_be(0x3FF8), 0x1002); // saved PC = PC + 2
    assert_eq!(bus.read_u32_be(0x3FFC), 0x0051); // saved SR

    // 2. Illegal instruction (Vector 4) -> 5 cycles, saved PC = insn_pc
    bus.load_code(0x1100, &[0xFFFF]);
    cpu.set_pc(0x1100);
    cpu.set_gpr(reg::SP, 0x4000);
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(cpu.pc(), 0x2100);
    assert_eq!(bus.read_u32_be(0x3FF8), 0x1100);

    // 3. CPU Address Error (Vector 9): misaligned MOV.L @R1, R0
    bus.load_code(0x1200, &[0x6012]);
    cpu.set_pc(0x1200);
    cpu.set_gpr(1, 0x3002); // 2-byte aligned, NOT 4-byte aligned!
    cpu.set_gpr(reg::SP, 0x4000);
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(cpu.pc(), 0x2200);
    assert_eq!(bus.read_u32_be(0x3FF8), 0x1200);

    // 4. SLEEP -> 3 cycles, enters sleeping state
    bus.load_code(0x1300, &[0x001B, 0x0009]);
    cpu.set_pc(0x1300);
    assert_eq!(cpu.step(&mut bus), 3);
    assert!(cpu.sleeping());
    assert_eq!(cpu.pc(), 0x1302);
    // While sleeping with no IRQ, step_block skips exact cycles without advancing PC
    let skipped = cpu.step_block(&mut bus, 25);
    assert_eq!(skipped, 25);
    assert!(cpu.sleeping());
    assert_eq!(cpu.pc(), 0x1302);
}

#[test]
fn test_braf_bsrf_jmp_jsr_rts_and_ctrl_sys_stack_ops() {
    let mut bus = TestBus::new(0x10000);
    // Test STC.L / LDC.L (SR/GBR/VBR), STS.L / LDS.L (MACH/MACL/PR), BSRF, JSR, BRAF, JMP, RTS!
    let code: [u16; 14] = [
        0x4F03, // 1000: STC.L SR, @-R15 (2 cyc)
        0x4F13, // 1002: STC.L GBR, @-R15 (2 cyc)
        0x4F23, // 1004: STC.L VBR, @-R15 (2 cyc)
        0x4F02, // 1006: STS.L MACH, @-R15 (2 cyc)
        0x4F12, // 1008: STS.L MACL, @-R15 (2 cyc)
        0x4F22, // 100A: STS.L PR, @-R15 (2 cyc)
        0x4F26, // 100C: LDS.L @R15+, PR (1 cyc)
        0x4F16, // 100E: LDS.L @R15+, MACL (1 cyc)
        0x4F06, // 1010: LDS.L @R15+, MACH (1 cyc)
        0x4F27, // 1012: LDC.L @R15+, VBR (3 cyc)
        0x4F17, // 1014: LDC.L @R15+, GBR (3 cyc)
        0x4F07, // 1016: LDC.L @R15+, SR (3 cyc)
        0x0103, // 1018: BSRF R1 -> target = 1018 + 4 + R1 (0x14 -> 1030!), PR = 101C (2 cyc)
        0x7201, // 101A: ADD #1, R2 (delay slot) (1 cyc)
    ];
    bus.load_code(0x1000, &code);
    // Target at 0x1030: JSR @R3; ADD #2, R2 -> jumps to 0x1040, PR = 1034
    bus.load_code(0x1030, &[0x430B, 0x7202, 0x0423, 0x7208]); // 1034: BRAF R4 (+8 -> 1040? No, 1034+4+0x18=1050); ADD #8, R2
    // Target at 0x1040: RTS; ADD #4, R2 -> returns to 1034!
    bus.load_code(0x1040, &[0x000B, 0x7204]);
    // Target at 0x1050: JMP @R5; ADD #16, R2 -> jumps to 0x1060!
    bus.load_code(0x1050, &[0x452B, 0x7210]);
    bus.load_code(0x1060, &[0x0009]);

    let mut cpu = CpuSh2::with_executor(Sh2Interpreter);
    cpu.set_pc(0x1000);
    cpu.set_gpr(reg::SP, 0x4000);
    cpu.set_sr(0x0000_0151);
    cpu.set_gbr(0x1234_5678);
    cpu.set_vbr(0x8765_4320);
    cpu.set_mach(0xAAAA_BBBB);
    cpu.set_macl(0xCCCC_DDDD);
    cpu.set_pr(0x0000_9990);
    cpu.set_gpr(1, 0x14);
    cpu.set_gpr(3, 0x1040);
    cpu.set_gpr(4, 0x18);
    cpu.set_gpr(5, 0x1060);

    // Push & pop all 6 control/system regs
    let mut cyc = 0;
    for _ in 0..12 {
        cyc += cpu.step(&mut bus);
    }
    assert_eq!(cyc, 6 * 2 + 3 + 3 * 3); // 24 cycles exact!
    assert_eq!(cpu.gpr(reg::SP), 0x4000);
    assert_eq!(cpu.sr(), 0x0000_0151);
    assert_eq!(cpu.gbr(), 0x1234_5678);
    assert_eq!(cpu.vbr(), 0x8765_4320);
    assert_eq!(cpu.mach(), 0xAAAA_BBBB);
    assert_eq!(cpu.macl(), 0xCCCC_DDDD);
    assert_eq!(cpu.pr(), 0x0000_9990);

    // Execute BSRF -> JSR -> RTS -> BRAF -> JMP chain (10 instructions)
    for _ in 0..10 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.pc(), 0x1060);
    assert_eq!(cpu.gpr(2), 1 + 2 + 4 + 8 + 16);
}

#[test]
fn test_disasm_sh2_coverage() {
    assert_eq!(disasm_sh2(0x1000, 0x0009).as_str(), "NOP");
    assert_eq!(disasm_sh2(0x1000, 0x002B).as_str(), "RTE");
    assert_eq!(disasm_sh2(0x1000, 0x001B).as_str(), "SLEEP");
    assert_eq!(disasm_sh2(0x1000, 0xC320).as_str(), "TRAPA #0x20");
    assert_eq!(disasm_sh2(0x1000, 0x431B).as_str(), "TAS.B @R3");
    assert_eq!(disasm_sh2(0x1000, 0x3124).as_str(), "DIV1 R2, R1");
    assert_eq!(disasm_sh2(0x1000, 0x412F).as_str(), "MAC.W @R2+, @R1+");
    assert_eq!(disasm_sh2(0x1000, 0x012F).as_str(), "MAC.L @R2+, @R1+");
    assert_eq!(disasm_sh2(0x1000, 0xAFFE).as_str(), "BRA 0x00001000");
    assert_eq!(disasm_sh2(0x1000, 0xD102).as_str(), "MOV.L @(0x0000100C), R1");
    assert_eq!(disasm_sh2(0x1000, 0xF000).as_str(), ".word 0xF000");
}
