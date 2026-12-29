// SPDX-License-Identifier: MIT
//! Exhaustive Tier 1 unit tests for `wasmulator-cpu-mips-r3000a`:
//! - Complete MIPS I ISA (ALU, shifts, mult/div, branches, loads/stores, LWL/LWR/SWL/SWR)
//! - Exact branch delay slots & 1-instruction load delay slots (cancellation + LWL/LWR chaining)
//! - COP0 registers, exceptions, RFE, BEV vectors, interrupts, DCIC breakpoints, and 4 KiB I-Cache (SR.IsC)
//! - HLE BIOS `on_pc_hook` / `on_pc_hook_with_state` trapping
//! - `DecodedBlockCache` vs `CpuR3000a::step()` bit-exact parity
//! - COP2 GTE all 23 commands, UNR division, FLAG saturation, hardware quirks, and PGXP side-channel
//! - Disassembler & guest-only `serde` SaveState round-trip

use wasmulator_cpu_mips_r3000a::{
    cop0, disassemble, disassemble_word, gte_command_cycles, gte_flag, reg, BusR3000a, CpuR3000a,
    DecodedBlockCache, ExceptionCode, GteState, InterpreterExecutor, PgxpVertex, R3000aState,
    UNR_TABLE,
};

// ---- Instruction Assemblers ----

const fn r_type(rs: u32, rt: u32, rd: u32, sa: u32, funct: u32) -> u32 {
    ((rs & 31) << 21) | ((rt & 31) << 16) | ((rd & 31) << 11) | ((sa & 31) << 6) | (funct & 63)
}

const fn i_type(op: u32, rs: u32, rt: u32, imm: u16) -> u32 {
    ((op & 63) << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | (imm as u32)
}

const fn j_type(op: u32, target: u32) -> u32 {
    ((op & 63) << 26) | ((target >> 2) & 0x03FF_FFFF)
}

const NOP: u32 = 0;
const fn sll(rd: u32, rt: u32, sa: u32) -> u32 {
    r_type(0, rt, rd, sa, 0x00)
}
const fn srl(rd: u32, rt: u32, sa: u32) -> u32 {
    r_type(0, rt, rd, sa, 0x02)
}
const fn sra(rd: u32, rt: u32, sa: u32) -> u32 {
    r_type(0, rt, rd, sa, 0x03)
}
const fn sllv(rd: u32, rt: u32, rs: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x04)
}
const fn srlv(rd: u32, rt: u32, rs: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x06)
}
const fn srav(rd: u32, rt: u32, rs: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x07)
}
const fn jr(rs: u32) -> u32 {
    r_type(rs, 0, 0, 0, 0x08)
}
const fn jalr(rd: u32, rs: u32) -> u32 {
    r_type(rs, 0, rd, 0, 0x09)
}
const fn syscall(code: u32) -> u32 {
    ((code & 0xF_FFFF) << 6) | 0x0C
}
const fn break_op(code: u32) -> u32 {
    ((code & 0xF_FFFF) << 6) | 0x0D
}
const fn mfhi(rd: u32) -> u32 {
    r_type(0, 0, rd, 0, 0x10)
}
const fn mthi(rs: u32) -> u32 {
    r_type(rs, 0, 0, 0, 0x11)
}
const fn mflo(rd: u32) -> u32 {
    r_type(0, 0, rd, 0, 0x12)
}
const fn mtlo(rs: u32) -> u32 {
    r_type(rs, 0, 0, 0, 0x13)
}
const fn mult(rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, 0, 0, 0x18)
}
const fn multu(rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, 0, 0, 0x19)
}
const fn div(rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, 0, 0, 0x1A)
}
const fn divu(rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, 0, 0, 0x1B)
}
const fn add(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x20)
}
const fn addu(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x21)
}
const fn sub(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x22)
}
const fn subu(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x23)
}
const fn and_op(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x24)
}
const fn or_op(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x25)
}
const fn xor_op(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x26)
}
const fn nor_op(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x27)
}
const fn slt(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x2A)
}
const fn sltu(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(rs, rt, rd, 0, 0x2B)
}

const fn regimm(rs: u32, rt: u32, off: i16) -> u32 {
    i_type(0x01, rs, rt, off as u16)
}
const fn j(target: u32) -> u32 {
    j_type(0x02, target)
}
const fn jal(target: u32) -> u32 {
    j_type(0x03, target)
}
const fn beq(rs: u32, rt: u32, off: i16) -> u32 {
    i_type(0x04, rs, rt, off as u16)
}
const fn bne(rs: u32, rt: u32, off: i16) -> u32 {
    i_type(0x05, rs, rt, off as u16)
}
const fn blez(rs: u32, off: i16) -> u32 {
    i_type(0x06, rs, 0, off as u16)
}
const fn bgtz(rs: u32, off: i16) -> u32 {
    i_type(0x07, rs, 0, off as u16)
}
const fn addi(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x08, rs, rt, imm as u16)
}
const fn addiu(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x09, rs, rt, imm as u16)
}
const fn slti(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x0A, rs, rt, imm as u16)
}
const fn sltiu(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x0B, rs, rt, imm as u16)
}
const fn andi(rt: u32, rs: u32, imm: u16) -> u32 {
    i_type(0x0C, rs, rt, imm)
}
const fn ori(rt: u32, rs: u32, imm: u16) -> u32 {
    i_type(0x0D, rs, rt, imm)
}
const fn xori(rt: u32, rs: u32, imm: u16) -> u32 {
    i_type(0x0E, rs, rt, imm)
}
const fn lui(rt: u32, imm: u16) -> u32 {
    i_type(0x0F, 0, rt, imm)
}

const fn mfc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | ((rt & 31) << 16) | ((rd & 31) << 11)
}
const fn mtc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (0x04 << 21) | ((rt & 31) << 16) | ((rd & 31) << 11)
}
const RFE: u32 = 0x4200_0010;

const fn mfc2(rt: u32, rd: u32) -> u32 {
    (0x12 << 26) | ((rt & 31) << 16) | ((rd & 31) << 11)
}
const fn cfc2(rt: u32, rd: u32) -> u32 {
    (0x12 << 26) | (0x02 << 21) | ((rt & 31) << 16) | ((rd & 31) << 11)
}
const fn mtc2(rt: u32, rd: u32) -> u32 {
    (0x12 << 26) | (0x04 << 21) | ((rt & 31) << 16) | ((rd & 31) << 11)
}
const fn ctc2(rt: u32, rd: u32) -> u32 {
    (0x12 << 26) | (0x06 << 21) | ((rt & 31) << 16) | ((rd & 31) << 11)
}
const fn gte_cmd(funct: u32, sf: bool, lm: bool) -> u32 {
    (0x12 << 26) | (1 << 25) | ((sf as u32) << 19) | ((lm as u32) << 10) | (funct & 0x3F)
}
const fn gte_mvmva(mx: u32, mv: u32, cv: u32, sf: bool, lm: bool) -> u32 {
    (0x12 << 26)
        | (1 << 25)
        | ((sf as u32) << 19)
        | ((mx & 3) << 17)
        | ((mv & 3) << 15)
        | ((cv & 3) << 13)
        | ((lm as u32) << 10)
        | 0x12
}

const fn lb(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x20, rs, rt, imm as u16)
}
const fn lh(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x21, rs, rt, imm as u16)
}
const fn lwl(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x22, rs, rt, imm as u16)
}
const fn lw(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x23, rs, rt, imm as u16)
}
const fn lbu(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x24, rs, rt, imm as u16)
}
const fn lhu(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x25, rs, rt, imm as u16)
}
const fn lwr(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x26, rs, rt, imm as u16)
}
const fn sb(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x28, rs, rt, imm as u16)
}
const fn sh(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x29, rs, rt, imm as u16)
}
const fn swl(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x2A, rs, rt, imm as u16)
}
const fn sw(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x2B, rs, rt, imm as u16)
}
const fn swr(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x2E, rs, rt, imm as u16)
}
const fn lwc2(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x32, rs, rt, imm as u16)
}
const fn swc2(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x3A, rs, rt, imm as u16)
}

// ---- Flat PSX-Style Test Bus ----

#[derive(Clone)]
struct TestBus {
    /// 64 KiB RAM mirrored across KUSEG / KSEG0 / KSEG1 (`0x0000..0xFFFF`).
    ram: Vec<u8>,
    /// 4 KiB BIOS ROM at `0x1FC0_0000..0x1FC0_0FFF` (mirrored at `0xBFC0_0000`).
    bios: Vec<u8>,
    irq: bool,
    yield_flag: bool,
    hle_bios: bool,
    hle_calls: Vec<(u32, u32)>,
    ram_writes: u32,
}

impl TestBus {
    fn new() -> Self {
        Self {
            ram: vec![0u8; 65536],
            bios: vec![0u8; 4096],
            irq: false,
            yield_flag: false,
            hle_bios: false,
            hle_calls: Vec::new(),
            ram_writes: 0,
        }
    }

    fn phys(addr: u32) -> u32 {
        addr & 0x1FFF_FFFF
    }

    fn load_program(&mut self, base: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            self.write_raw32(base.wrapping_add((i as u32) * 4), w);
        }
    }

    fn write_raw32(&mut self, addr: u32, val: u32) {
        let p = Self::phys(addr);
        if (0x1FC0_0000..0x1FC0_1000).contains(&p) {
            let off = (p - 0x1FC0_0000) as usize;
            self.bios[off..off + 4].copy_from_slice(&val.to_le_bytes());
        } else {
            let off = (p as usize) & 0xFFFF;
            self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    fn read_raw32(&self, addr: u32) -> u32 {
        let p = Self::phys(addr);
        if (0x1FC0_0000..0x1FC0_1000).contains(&p) {
            let off = (p - 0x1FC0_0000) as usize;
            u32::from_le_bytes(self.bios[off..off + 4].try_into().unwrap())
        } else {
            let off = (p as usize) & 0xFFFF;
            u32::from_le_bytes(self.ram[off..off + 4].try_into().unwrap())
        }
    }
}

impl BusR3000a for TestBus {
    fn read8(&mut self, addr: u32) -> u8 {
        let p = Self::phys(addr);
        if (0x1FC0_0000..0x1FC0_1000).contains(&p) {
            self.bios[(p - 0x1FC0_0000) as usize]
        } else {
            self.ram[(p as usize) & 0xFFFF]
        }
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let p = Self::phys(addr);
        if (0x1FC0_0000..0x1FC0_1000).contains(&p) {
            let off = (p - 0x1FC0_0000) as usize;
            u16::from_le_bytes([self.bios[off], self.bios[off + 1]])
        } else {
            let off = (p as usize) & 0xFFFF;
            u16::from_le_bytes([self.ram[off], self.ram[off + 1]])
        }
    }

    fn read32(&mut self, addr: u32) -> u32 {
        self.read_raw32(addr)
    }

    fn write8(&mut self, addr: u32, val: u8) {
        self.ram_writes += 1;
        let off = (Self::phys(addr) as usize) & 0xFFFF;
        self.ram[off] = val;
    }

    fn write16(&mut self, addr: u32, val: u16) {
        self.ram_writes += 1;
        let off = (Self::phys(addr) as usize) & 0xFFFF;
        let b = val.to_le_bytes();
        self.ram[off] = b[0];
        self.ram[off + 1] = b[1];
    }

    fn write32(&mut self, addr: u32, val: u32) {
        self.ram_writes += 1;
        let off = (Self::phys(addr) as usize) & 0xFFFF;
        self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn peek32(&self, addr: u32) -> u32 {
        self.read_raw32(addr)
    }

    fn irq_pending(&self) -> bool {
        self.irq
    }

    fn should_yield(&self) -> bool {
        self.yield_flag
    }

    fn on_pc_hook_with_state(&mut self, pc: u32, state: &mut R3000aState) -> Option<bool> {
        if !self.hle_bios {
            return None;
        }
        let p = Self::phys(pc);
        if matches!(p, 0x00A0 | 0x00B0 | 0x00C0) {
            state.flush_load_delay();
            let func = state.read_gpr(reg::T1 as u8);
            self.hle_calls.push((p, func));
            let arg0 = state.read_gpr(reg::A0 as u8);
            state.write_gpr(reg::V0 as u8, arg0.wrapping_add(func));
            let ra = state.read_gpr(reg::RA as u8);
            state.set_pc(ra);
            Some(p == 0x00C0)
        } else {
            None
        }
    }
}

fn step_n(cpu: &mut CpuR3000a, bus: &mut TestBus, n: usize) {
    for _ in 0..n {
        cpu.step(bus);
    }
}

// ============================================================================
// 1. MIPS I ALU, SHIFTS, MULT/DIV & SIGNED OVERFLOW TESTS
// ============================================================================

#[test]
fn mips_alu_shifts_and_zero_immutability() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.load_program(
        base,
        &[
            addiu(1, 0, -5),    // $at = -5 (0xFFFF_FFFB)
            ori(2, 0, 0x1234),  // $v0 = 0x1234
            lui(3, 0xABCD),     // $v1 = 0xABCD_0000
            ori(3, 3, 0xEF01),  // $v1 = 0xABCD_EF01
            andi(4, 3, 0x0FF0), // $a0 = 0x0F00
            xori(5, 4, 0xFFFF), // $a1 = 0xF0FF
            addu(6, 2, 1),      // $a2 = 0x1234 - 5 = 0x122F
            subu(7, 2, 1),      // $a3 = 0x1234 + 5 = 0x1239
            and_op(8, 3, 5),    // $t0 = 0xEF01 & 0xF0FF = 0xE001
            or_op(9, 4, 2),     // $t1 = 0x0F00 | 0x1234 = 0x1F34
            xor_op(10, 9, 2),   // $t2 = 0x1F34 ^ 0x1234 = 0x0D00
            nor_op(11, 0, 2),   // $t3 = ~0x1234 = 0xFFFF_EDCB
            slt(12, 1, 2),      // $t4 = (-5 < 0x1234) = 1
            sltu(13, 1, 2),     // $t5 = (0xFFFF_FFFB < 0x1234) = 0
            slti(14, 1, -10),   // $t6 = (-5 < -10) = 0
            sltiu(15, 2, -1),   // $t7 = (0x1234 < 0xFFFF_FFFF) = 1
            sll(16, 2, 4),      // $s0 = 0x12340
            srl(17, 3, 16),     // $s1 = 0x0000_ABCD
            sra(18, 3, 16),     // $s2 = 0xFFFF_ABCD
            addiu(19, 0, 36),   // $s3 = 36 (mod 32 == 4)
            sllv(20, 2, 19),    // $s4 = 0x12340
            srlv(21, 3, 19),    // $s5 = 0x0ABC_DEF0
            srav(22, 3, 19),    // $s6 = 0xFABC_DEF0
            addiu(0, 2, 123),   // write to $zero must be ignored
            lui(0, 0xFFFF),     // write to $zero must be ignored
        ],
    );

    let mut cpu = CpuR3000a::new();
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 25);

    assert_eq!(cpu.gpr(0), 0);
    assert_eq!(cpu.gpr(1), (-5i32) as u32);
    assert_eq!(cpu.gpr(2), 0x1234);
    assert_eq!(cpu.gpr(3), 0xABCD_EF01);
    assert_eq!(cpu.gpr(4), 0x0F00);
    assert_eq!(cpu.gpr(5), 0xF0FF);
    assert_eq!(cpu.gpr(6), 0x122F);
    assert_eq!(cpu.gpr(7), 0x1239);
    assert_eq!(cpu.gpr(8), 0xE001);
    assert_eq!(cpu.gpr(9), 0x1F34);
    assert_eq!(cpu.gpr(10), 0x0D00);
    assert_eq!(cpu.gpr(11), !0x1234);
    assert_eq!(cpu.gpr(12), 1);
    assert_eq!(cpu.gpr(13), 0);
    assert_eq!(cpu.gpr(14), 0);
    assert_eq!(cpu.gpr(15), 1);
    assert_eq!(cpu.gpr(16), 0x12340);
    assert_eq!(cpu.gpr(17), 0x0000_ABCD);
    assert_eq!(cpu.gpr(18), 0xFFFF_ABCD);
    assert_eq!(cpu.gpr(20), 0x12340);
    assert_eq!(cpu.gpr(21), 0x0ABC_DEF0);
    assert_eq!(cpu.gpr(22), 0xFABC_DEF0);
}

#[test]
fn mips_signed_overflow_traps_add_addi_sub() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.load_program(
        base,
        &[
            lui(1, 0x7FFF),
            ori(1, 1, 0xFFFF), // $at = i32::MAX
            addiu(2, 0, 1),    // $v0 = 1
            addiu(3, 0, 0x77), // $v1 = 0x77 (must stay unchanged on overflow)
            add(3, 1, 2),      // OVERFLOW!
        ],
    );

    let mut cpu = CpuR3000a::new();
    cpu.cop0_mut().sr = 0; // BEV = 0 -> vector 0x8000_0080
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 5);

    assert_eq!(cpu.pc(), 0x8000_0080);
    assert_eq!(cpu.gpr(3), 0x77);
    assert_eq!(cpu.cop0().epc, base + 16);
    assert_eq!(
        (cpu.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::Overflow as u32
    );

    // ADDI overflow
    bus.load_program(base, &[addi(3, 1, 1)]);
    cpu.flush_icache();
    cpu.set_pc(base);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x8000_0080);
    assert_eq!(cpu.gpr(3), 0x77);
    assert_eq!(
        (cpu.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::Overflow as u32
    );

    // SUB overflow: i32::MIN - 1 -> overflow (even when rd == $zero!)
    bus.load_program(base, &[lui(4, 0x8000), sub(0, 4, 2)]);
    cpu.flush_icache();
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.pc(), 0x8000_0080);
    assert_eq!(cpu.cop0().epc, base + 4);
    assert_eq!(
        (cpu.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::Overflow as u32
    );
}

#[test]
fn mips_mult_div_and_r3000a_div_edge_cases() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.load_program(
        base,
        &[
            addiu(1, 0, -7),
            addiu(2, 0, 3),
            mult(1, 2),
            mfhi(3),
            mflo(4),
            multu(1, 2),
            mfhi(5),
            mflo(6),
            // DIV(+17, -5) => q=-3, r=+2
            addiu(7, 0, 17),
            addiu(8, 0, -5),
            div(7, 8),
            mflo(9),
            mfhi(10),
            // DIV(+17, 0) => lo=-1, hi=+17
            div(7, 0),
            mflo(11),
            mfhi(12),
            // DIV(-5, 0) => lo=+1, hi=-5
            div(8, 0),
            mflo(13),
            mfhi(14),
            // DIV(i32::MIN, -1) => lo=i32::MIN, hi=0
            lui(15, 0x8000),
            addiu(16, 0, -1),
            div(15, 16),
            mflo(17),
            mfhi(18),
            // DIVU(17, 0) => lo=0xFFFF_FFFF, hi=17
            divu(7, 0),
            mflo(19),
            mfhi(20),
            // MTHI / MTLO
            mthi(7),
            mtlo(8),
            mfhi(21),
            mflo(22),
        ],
    );

    let mut cpu = CpuR3000a::new();
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 31);

    assert_eq!(cpu.gpr(3), 0xFFFF_FFFF);
    assert_eq!(cpu.gpr(4), (-21i32) as u32);
    let uprod = u64::from((-7i32) as u32) * 3u64;
    assert_eq!(cpu.gpr(5), (uprod >> 32) as u32);
    assert_eq!(cpu.gpr(6), uprod as u32);
    assert_eq!(cpu.gpr(9), (-3i32) as u32);
    assert_eq!(cpu.gpr(10), 2);
    assert_eq!(cpu.gpr(11), 0xFFFF_FFFF);
    assert_eq!(cpu.gpr(12), 17);
    assert_eq!(cpu.gpr(13), 1);
    assert_eq!(cpu.gpr(14), (-5i32) as u32);
    assert_eq!(cpu.gpr(17), 0x8000_0000);
    assert_eq!(cpu.gpr(18), 0);
    assert_eq!(cpu.gpr(19), 0xFFFF_FFFF);
    assert_eq!(cpu.gpr(20), 17);
    assert_eq!(cpu.gpr(21), 17);
    assert_eq!(cpu.gpr(22), (-5i32) as u32);
}

// ============================================================================
// 2. BRANCH DELAY SLOTS & LOAD DELAY SLOTS (INCLUDING LWL/LWR CHAINING)
// ============================================================================

#[test]
fn branch_delay_slot_exceptions_and_regimm_quirks() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;

    // 1. Taken branch whose delay slot raises SYSCALL -> EPC = branch_pc, BD = 1, BT = 1, JUMPDEST = target
    bus.load_program(
        base,
        &[
            beq(0, 0, 4), // target = 0x8000_1014
            syscall(0),   // delay slot faults!
        ],
    );
    let mut cpu = CpuR3000a::new();
    cpu.cop0_mut().sr = 0;
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 2);

    assert_eq!(cpu.pc(), 0x8000_0080);
    assert_eq!(cpu.cop0().epc, base);
    assert_ne!(cpu.cop0().cause & cop0::cause::BD, 0);
    assert_ne!(cpu.cop0().cause & cop0::cause::BT, 0);
    assert_eq!(cpu.cop0().jumpdest, base + 0x14);

    // 2. NOT-taken branch whose delay slot raises BREAK -> EPC = branch_pc, BD = 1, BT = 0
    bus.load_program(
        base,
        &[
            bne(0, 0, 4), // NOT taken
            break_op(1),  // STILL in branch delay slot!
        ],
    );
    cpu.flush_icache();
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 2);

    assert_eq!(cpu.pc(), 0x8000_0080);
    assert_eq!(cpu.cop0().epc, base);
    assert_ne!(cpu.cop0().cause & cop0::cause::BD, 0);
    assert_eq!(cpu.cop0().cause & cop0::cause::BT, 0);
    assert_eq!(
        (cpu.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::Breakpoint as u32
    );

    // 3. BLTZAL not taken still unconditionally writes $ra = pc + 8,
    //    and evaluates condition on old $ra when rs == 31!
    bus.load_program(
        base,
        &[
            addiu(31, 0, 5),     // $ra = +5 (>= 0)
            regimm(31, 0x10, 8), // bltzal $ra, +32 -> NOT taken, MUST still set $ra = base+12
            addiu(2, 0, 1),      // delay slot executes
            addiu(3, 0, 2),      // falls through here!
        ],
    );
    cpu.flush_icache();
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 4);
    assert_eq!(cpu.gpr(31), base + 12);
    assert_eq!(cpu.gpr(2), 1);
    assert_eq!(cpu.gpr(3), 2);

    // 4. JR to unaligned target: delay slot runs FIRST, then fetch faults with AdEL!
    bus.load_program(
        base,
        &[
            addiu(1, 0, 0x1002),
            lui(2, 0x8000),
            or_op(1, 2, 1), // $at = 0x8000_1002 (misaligned)
            jr(1),
            addiu(5, 0, 99), // delay slot MUST run before AdEL!
        ],
    );
    cpu.flush_icache();
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 6);
    assert_eq!(cpu.gpr(5), 99);
    assert_eq!(cpu.pc(), 0x8000_0080);
    assert_eq!(cpu.cop0().bad_vaddr, 0x8000_1002);
    assert_eq!(cpu.cop0().epc, 0x8000_1002);
    assert_eq!(cpu.cop0().cause & cop0::cause::BD, 0);
    assert_eq!(
        (cpu.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::AddressErrorLoad as u32
    );
}

#[test]
fn load_delay_slot_visibility_cancellation_and_chaining() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.write_raw32(0x8000_2000, 0x1122_3344);
    bus.write_raw32(0x8000_2004, 0x5566_7788);

    bus.load_program(
        base,
        &[
            lui(10, 0x8000),
            ori(10, 10, 0x2000),
            // Case 1: Normal 1-instruction load delay
            addiu(1, 0, 0x77), // $at = 0x77
            lw(1, 10, 0),      // schedules $at <- 0x1122_3344
            addu(2, 1, 0),     // delay slot sees OLD $at == 0x77!
            addu(3, 1, 0),     // next insn sees NEW $at == 0x1122_3344!
            // Case 2: Load delay CANCELLATION when next instruction writes same reg
            lw(4, 10, 0),      // schedules $a0 <- 0x1122_3344
            addiu(4, 0, 0x99), // writes $a0 directly -> cancels load!
            addu(5, 4, 0),     // must see 0x99, NOT 0x1122_3344!
            // Case 3: Back-to-back loads to SAME reg: 1st load cancelled, 2nd load visible after 1 insn
            addiu(6, 0, 0x55), // $a2 = 0x55
            lw(6, 10, 0),      // schedules $a2 <- 0x1122_3344
            lw(6, 10, 4),      // cancels 1st load, schedules $a2 <- 0x5566_7788
            addu(7, 6, 0),     // sees OLD $a2 == 0x55!
            addu(8, 6, 0),     // sees 2nd load == 0x5566_7788!
            // Case 4: Back-to-back loads to DIFFERENT regs do NOT cancel each other
            lw(11, 10, 0),
            lw(12, 10, 4),
            addu(13, 11, 0), // sees 0x1122_3344 (committed at end of lw $12)
            addu(14, 12, 0), // sees 0x5566_7788
        ],
    );

    let mut cpu = CpuR3000a::new();
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 18);

    assert_eq!(cpu.gpr(2), 0x77);
    assert_eq!(cpu.gpr(3), 0x1122_3344);
    assert_eq!(cpu.gpr(4), 0x99);
    assert_eq!(cpu.gpr(5), 0x99);
    assert_eq!(cpu.gpr(7), 0x55);
    assert_eq!(cpu.gpr(8), 0x5566_7788);
    assert_eq!(cpu.gpr(13), 0x1122_3344);
    assert_eq!(cpu.gpr(14), 0x5566_7788);
}

#[test]
fn lwl_lwr_swl_swr_all_alignments_and_load_chaining() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    // Place known bytes at 0x8000_2000..0x8000_200B: 0x01, 0x02, ..., 0x0C
    for i in 0..12u32 {
        bus.write8(0x8000_2000 + i, (i + 1) as u8);
    }

    for align in 0..4u32 {
        let addr = 0x8000_2000 + align;
        let expected = u32::from_le_bytes([
            (align + 1) as u8,
            (align + 2) as u8,
            (align + 3) as u8,
            (align + 4) as u8,
        ]);

        // Test LWL followed immediately by LWR onto the SAME register $t0 (no NOP between!)
        // plus verify $t0 still has a 1-instruction load delay after LWR.
        bus.load_program(
            base,
            &[
                lui(1, 0x8000),
                ori(1, 1, (addr & 0xFFFF) as u16),
                lui(8, 0xDEAD),
                ori(8, 8, 0xBEEF), // $t0 = 0xDEAD_BEEF
                lwl(8, 1, 3),      // high bytes from addr+3
                lwr(8, 1, 0),      // chains directly onto pending $t0!
                addu(9, 8, 0),     // delay slot STILL sees 0xDEAD_BEEF
                addu(10, 8, 0),    // sees full unaligned word!
                // Also test reverse order: LWR then LWL onto $t3
                lui(11, 0xCAFE),
                ori(11, 11, 0xBABE),
                lwr(11, 1, 0),
                lwl(11, 1, 3),
                NOP,
                addu(12, 11, 0),
                // Store back with SWL + SWR to 0x8000_2100 + align
                lui(2, 0x8000),
                ori(2, 2, (0x2100 + align) as u16),
                swl(10, 2, 3),
                swr(10, 2, 0),
            ],
        );

        let mut cpu = CpuR3000a::new();
        cpu.set_pc(base);
        step_n(&mut cpu, &mut bus, 18);

        assert_eq!(cpu.gpr(9), 0xDEAD_BEEF, "align={align} delay slot");
        assert_eq!(cpu.gpr(10), expected, "align={align} LWL+LWR");
        assert_eq!(cpu.gpr(12), expected, "align={align} LWR+LWL");

        let stored = u32::from_le_bytes([
            bus.read8(0x8000_2100 + align),
            bus.read8(0x8000_2100 + align + 1),
            bus.read8(0x8000_2100 + align + 2),
            bus.read8(0x8000_2100 + align + 3),
        ]);
        assert_eq!(stored, expected, "align={align} SWL+SWR");
    }
}

#[test]
fn loads_stores_and_alignment_exceptions() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.load_program(
        base,
        &[
            lui(1, 0x8000),
            ori(1, 1, 0x2000),
            lui(2, 0x80FF),
            ori(2, 2, 0x80FE),
            sw(2, 1, 0),
            sb(2, 1, 4),
            sh(2, 1, 6),
            lb(3, 1, 0),  // 0xFE -> sign-ext 0xFFFF_FFFE
            lbu(4, 1, 0), // 0xFE -> zero-ext 0x0000_00FE
            lh(5, 1, 0),  // 0x80FE -> sign-ext 0xFFFF_80FE
            lhu(6, 1, 0), // 0x80FE -> zero-ext 0x0000_80FE
            lw(7, 1, 0),  // 0x80FF_80FE
            NOP,
            // Misaligned LH -> AdEL
            lh(8, 1, 1),
        ],
    );

    let mut cpu = CpuR3000a::new();
    cpu.cop0_mut().sr = 0;
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 14);

    assert_eq!(cpu.gpr(3), 0xFFFF_FFFE);
    assert_eq!(cpu.gpr(4), 0x0000_00FE);
    assert_eq!(cpu.gpr(5), 0xFFFF_80FE);
    assert_eq!(cpu.gpr(6), 0x0000_80FE);
    assert_eq!(cpu.gpr(7), 0x80FF_80FE);
    assert_eq!(bus.read8(0x8000_2004), 0xFE);
    assert_eq!(bus.read16(0x8000_2006), 0x80FE);
    assert_eq!(cpu.pc(), 0x8000_0080);
    assert_eq!(cpu.cop0().bad_vaddr, 0x8000_2001);
    assert_eq!(
        (cpu.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::AddressErrorLoad as u32
    );

    // Misaligned SW -> AdES
    bus.load_program(base, &[sw(2, 1, 2)]);
    cpu.flush_icache();
    cpu.set_pc(base);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x8000_0080);
    assert_eq!(cpu.cop0().bad_vaddr, 0x8000_2002);
    assert_eq!(
        (cpu.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::AddressErrorStore as u32
    );
}

// ============================================================================
// 3. COP0, RFE, INTERRUPTS, DCIC, 4 KiB I-CACHE (SR.IsC) & HLE PC HOOKS
// ============================================================================

#[test]
fn cop0_prid_bev_rfe_stack_and_interrupts() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;

    // Exception handler at 0x8000_0080: read EPC, skip syscall (+4), jr $k0; rfe
    bus.load_program(
        0x8000_0080,
        &[
            mfc0(26, cop0::reg::EPC as u32), // delayed load $k0
            NOP,
            addiu(26, 26, 4),
            jr(26),
            RFE,
        ],
    );

    // Test PRId == 0x0000_0002 (read-only), SR.BEV = 1 -> 0xBFC0_0180, then BEV = 0 -> 0x8000_0080 + RFE
    bus.load_program(
        base,
        &[
            mfc0(1, cop0::reg::PRID as u32),
            addiu(2, 0, 0x1234),
            mtc0(2, cop0::reg::PRID as u32), // ignored (read-only)
            mfc0(3, cop0::reg::PRID as u32),
            NOP,
            // Set SR = IEc=1 | KUc=0 | IM2=1 | BEV=0 (0x0401)
            ori(4, 0, 0x0401),
            mtc0(4, cop0::reg::SR as u32),
            syscall(0x42),
            addiu(5, 0, 0x77), // resumed here via jr $k0; rfe!
        ],
    );

    let mut cpu = CpuR3000a::new();
    // Reset default: BEV = 1, PRId = 2
    assert_eq!(cpu.cop0().prid, 0x0000_0002);
    assert_eq!(cpu.cop0().sr, cop0::sr::BEV);

    // Verify BEV = 1 routes exception to 0xBFC0_0180
    bus.load_program(0xBFC0_0000, &[syscall(0)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0xBFC0_0180);

    // Now test BEV = 0 + SYSCALL + RFE round-trip
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 14);
    assert_eq!(cpu.gpr(1), 0x0000_0002);
    assert_eq!(cpu.gpr(3), 0x0000_0002);
    assert_eq!(cpu.gpr(5), 0x77);
    // RFE restored IEc = 1!
    assert_eq!(cpu.cop0().sr & 0x0F, 0x01);

    // External IRQ (bus.irq = true) fires immediately when IEc=1 and IM2=1
    bus.irq = true;
    let pc_before_irq = cpu.pc();
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x8000_0080);
    assert_eq!(cpu.cop0().epc, pc_before_irq);
    assert_eq!(
        (cpu.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::Interrupt as u32
    );
    assert_ne!(cpu.cop0().cause & cop0::cause::IP2, 0);
    // IE/KU stack pushed: IEc=0, IEp=1
    assert_eq!(cpu.cop0().sr & 0x0F, 0x04);
}

#[test]
fn cop0_dcic_hardware_breakpoints() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.load_program(base, &[addiu(1, 0, 10), addiu(2, 0, 20)]);

    let mut cpu = CpuR3000a::new();
    cpu.cop0_mut().sr = 0; // BEV = 0 -> debug vector 0x8000_0040
    cpu.cop0_mut().bpc = base + 4;
    cpu.cop0_mut().bpcm = 0xFFFF_FFFF;
    cpu.cop0_mut().dcic =
        cop0::dcic::SUPER_EN1 | cop0::dcic::SUPER_EN2 | cop0::dcic::KERN_EN | cop0::dcic::PC_EN;

    cpu.set_pc(base);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(1), 10);
    assert_eq!(cpu.pc(), base + 4);

    // Next step hits BPC breakpoint -> vectors to 0x8000_0040!
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x8000_0040);
    assert_eq!(cpu.cop0().epc, base + 4);
    assert_ne!(cpu.cop0().dcic & cop0::dcic::PC_HIT, 0);
    assert_eq!(cpu.gpr(2), 0);
}

#[test]
fn icache_4kib_refill_stale_hit_and_sr_isc_isolation() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.load_program(
        base,
        &[
            addiu(1, 0, 1), // line 0, word 0
            addiu(2, 0, 2), // line 0, word 1
            addiu(3, 0, 3), // line 0, word 2
            addiu(4, 0, 4), // line 0, word 3
        ],
    );

    let mut cpu = CpuR3000a::new();
    cpu.set_pc(base);
    // Execute 4 words on same cache line: 1 miss (refills words 0..4), then 3 hits!
    step_n(&mut cpu, &mut bus, 4);
    assert_eq!(cpu.icache().misses(), 1);
    assert_eq!(cpu.icache().hits(), 3);
    assert_eq!(cpu.gpr(1), 1);
    assert_eq!(cpu.gpr(4), 4);

    // Overwrite RAM at `base` WITHOUT flushing I-Cache: KSEG0 still hits stale cached insn!
    bus.write_raw32(base, addiu(1, 0, 99));
    cpu.set_pc(base);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(1), 1); // stale I-Cache hit!
    assert_eq!(cpu.icache().hits(), 4);

    // Flush via SR.IsC = 1 (running from uncached KSEG1 0xA000_3000 like PSX BIOS FlushCache!)
    let writes_before = bus.ram_writes;
    bus.load_program(
        0xA000_3000,
        &[
            lui(10, 0x0001), // SR.IsC = 1 << 16
            mtc0(10, cop0::reg::SR as u32),
            lui(11, 0x8000),
            ori(11, 11, 0x1000),
            lui(12, 0xCAFE),
            ori(12, 12, 0xBABE),
            sw(12, 11, 0), // isolated write to I-Cache line 0, invalidates line!
            lw(13, 11, 0), // isolated read back from I-Cache data array!
            NOP,
            mtc0(0, cop0::reg::SR as u32), // SR.IsC = 0
        ],
    );
    cpu.set_pc(0xA000_3000);
    step_n(&mut cpu, &mut bus, 10);

    // Isolated SW must NOT touch bus RAM!
    assert_eq!(bus.ram_writes, writes_before);
    // Isolated LW reads back the exact word written to I-Cache data array!
    assert_eq!(cpu.gpr(13), 0xCAFE_BABE);
    // And line 0 was invalidated, so re-executing `base` now misses and fetches the NEW instruction!
    cpu.set_pc(base);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(1), 99);
    assert_eq!(cpu.icache().misses(), 2);

    // Also test tag-test mode (0xFFFE_0130 bit 2) + partial-line refill (word 2..4 only)
    cpu.set_cache_control((1 << 11) | (1 << 2));
    cpu.cop0_mut().sr = cop0::sr::ISC;
    bus.load_program(0xA000_3100, &[sw(0, 11, 0), lw(14, 11, 0), NOP]);
    cpu.set_pc(0xA000_3100);
    step_n(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.gpr(14), 0); // tag & valid_mask cleared!
    assert_eq!(cpu.icache().line(0).valid_mask, 0);

    cpu.cop0_mut().sr = 0;
    cpu.set_cache_control(1 << 11);
    cpu.set_pc(base + 8); // word 2 of line 0 -> refills words 2 & 3 ONLY (valid_mask = 0b1100)!
    cpu.step(&mut bus);
    assert_eq!(cpu.icache().line(0).valid_mask, 0b1100);
}

#[test]
fn hle_bios_pc_hook_traps_a0_b0_c0_including_delay_slot_load() {
    let mut bus = TestBus::new();
    bus.hle_bios = true;
    bus.write_raw32(0x8000_2000, 100);
    let base = 0x8000_1000;
    bus.load_program(
        base,
        &[
            lui(10, 0x8000),
            ori(10, 10, 0x2000),
            addiu(9, 0, 0x17), // $t1 = func 0x17
            jal(0x0000_00A0),
            lw(4, 10, 0),    // load $a0 = 100 in branch delay slot of jal 0xA0!
            addiu(20, 2, 1), // $s4 = $v0 + 1 (must be 100 + 0x17 + 1 = 124)
            addiu(9, 0, 0x05),
            jal(0x0000_00C0), // C0 yields!
            addiu(4, 0, 50),
            addiu(21, 0, 77), // should not run until after yield
        ],
    );

    let mut cpu = CpuR3000a::new();
    cpu.set_pc(base);
    let cyc = cpu.step_block(&mut bus, 100);
    assert!(cyc < 100, "C0 hook should yield early out of step_block");
    assert_eq!(bus.hle_calls, vec![(0xA0, 0x17), (0xC0, 0x05)]);
    assert_eq!(cpu.gpr(20), 124);
    assert_eq!(cpu.gpr(2), 55);
    assert_eq!(cpu.gpr(21), 0);

    // Resume after yield
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(21), 77);
}

// ============================================================================
// 4. DECODED BLOCK CACHE VS SINGLE-STEP BIT-EXACT PARITY
// ============================================================================

#[test]
fn decoded_block_cache_vs_step_bit_exact_parity() {
    let build_bus = || {
        let mut bus = TestBus::new();
        bus.write_raw32(0x8000_2000, 0x1122_3344);
        bus.write_raw32(0x8000_2004, 0x5566_7788);

        // Exception handler at 0x8000_0080 (increments $s7, advances EPC by 4 on SYSCALL, returns)
        bus.load_program(
            0x8000_0080,
            &[
                mfc0(26, cop0::reg::EPC as u32),
                addiu(23, 23, 1), // $s7 += 1
                addiu(26, 26, 4),
                jr(26),
                RFE,
            ],
        );

        // Program in KSEG0 (cached) exercising loops, delay slots, load delays, LWL/LWR,
        // GTE ops, SYSCALL/RFE, and jumping to uncached KSEG1 self-modifying code!
        let base = 0x8000_1000;
        bus.load_program(
            base,
            &[
                // Enable COP2 (CU2 = 1 << 30), BEV = 0
                lui(1, 0x4000),
                mtc0(1, cop0::reg::SR as u32),
                lui(10, 0x8000),
                ori(10, 10, 0x2000),
                addiu(16, 0, 5), // loop counter $s0 = 5
                addiu(17, 0, 0), // accumulator $s1 = 0
                // Loop body (base + 0x18):
                lw(18, 10, 0),    // load delay into $s2
                addu(17, 17, 18), // uses OLD $s2
                addu(17, 17, 18), // uses NEW $s2
                lwl(19, 10, 4),   // unaligned load chain
                lwr(19, 10, 1),
                addu(17, 17, 19), // uses OLD $s3
                addu(17, 17, 19), // uses NEW $s3
                mtc2(16, 30),     // LZCS = counter
                mfc2(20, 31),     // LZCR (delayed load!)
                NOP,
                addu(17, 17, 20),
                addiu(16, 16, -1),
                bne(16, 0, -13),  // loop back to base + 0x18
                addu(17, 17, 16), // branch delay slot!
                // Trigger SYSCALL + RFE
                syscall(1),
                // Jump to KSEG1 uncached self-modifying code at 0xA000_3000
                lui(21, 0xA000),
                ori(21, 21, 0x3000),
                jr(21),
                NOP,
            ],
        );

        // Uncached KSEG1 self-modifying code: patches its own instruction on the same 4 KiB page!
        bus.load_program(
            0xA000_3000,
            &[
                lui(1, 0xA000),
                ori(1, 1, 0x3014),
                lui(2, 0x2404), // addiu $a0, $zero, 0x1234
                ori(2, 2, 0x1234),
                sw(2, 1, 0),    // overwrites next instruction!
                addiu(4, 0, 0), // patched to addiu $a0, $zero, 0x1234!
                addu(17, 17, 4),
                beq(0, 0, -1), // tight self-loop
                NOP,
            ],
        );

        bus
    };

    // Reference run: pure step() for 250 cycles
    let mut bus_ref = build_bus();
    let mut cpu_ref = CpuR3000a::new();
    cpu_ref.set_pc(0x8000_1000);
    let mut ref_cycles = 0u32;
    while ref_cycles < 250 {
        ref_cycles += cpu_ref.step(&mut bus_ref);
    }

    // Compare against InterpreterExecutor and DecodedBlockCache with various quantum sizes
    for quantum in [1u32, 3, 7, 19, 64, 250] {
        let mut bus_blk = build_bus();
        let mut cpu_blk = CpuR3000a::<DecodedBlockCache>::new();
        cpu_blk.set_pc(0x8000_1000);
        let mut elapsed = 0u32;
        while elapsed < ref_cycles {
            let budget = quantum.min(ref_cycles - elapsed);
            elapsed += cpu_blk.step_block(&mut bus_blk, budget);
        }

        assert_eq!(
            cpu_blk.state(),
            cpu_ref.state(),
            "DecodedBlockCache parity mismatch at quantum={quantum}"
        );
        assert_eq!(
            bus_blk.ram, bus_ref.ram,
            "RAM mismatch at quantum={quantum}"
        );
        assert_eq!(
            cpu_blk.gpr(4),
            0x1234,
            "SMC patch in KSEG1 must take effect"
        );
        assert_eq!(cpu_blk.gpr(23), 1, "SYSCALL handler ran once");

        // Also check InterpreterExecutor
        let mut bus_int = build_bus();
        let mut cpu_int = CpuR3000a::with_executor(InterpreterExecutor);
        cpu_int.set_pc(0x8000_1000);
        let mut int_elapsed = 0u32;
        while int_elapsed < ref_cycles {
            let budget = quantum.min(ref_cycles - int_elapsed);
            int_elapsed += cpu_int.step_block(&mut bus_int, budget);
        }
        assert_eq!(cpu_int.state(), cpu_ref.state());
    }
}

// ============================================================================
// 5. COP2 GTE BIT-EXACT TESTS (ALL 23 COMMANDS + UNR + FLAG + PGXP)
// ============================================================================

#[test]
fn gte_registers_fifos_lzcr_orgb_h_and_flag_checksum() {
    let mut gte = GteState::new();

    // LZCS / LZCR edge cases
    for (input, expected) in [
        (0i32, 32u32),
        (-1, 32),
        (1, 31),
        (-2, 31),
        (i32::MIN, 1),
        (i32::MAX, 1),
        (0x00FF_0000, 8),
        (-0x00FF_0000, 8),
    ] {
        gte.write_data(30, input as u32);
        assert_eq!(gte.read_data(31), expected, "LZCS={input:#010X}");
    }

    // IRGB -> IR1..3 -> ORGB round-trip + clamping
    gte.write_data(28, 0x7FFF); // R=31, G=31, B=31
    assert_eq!(gte.ir[1], 31 << 7);
    assert_eq!(gte.ir[2], 31 << 7);
    assert_eq!(gte.ir[3], 31 << 7);
    assert_eq!(gte.read_data(29), 0x7FFF);
    assert_eq!(gte.read_data(28), 0x7FFF);
    gte.write_data(9, (-100i16) as u16 as u32); // IR1 < 0 clamps to 0
    gte.write_data(10, 0x4000); // IR2 >> 7 > 31 clamps to 31
    assert_eq!(gte.read_data(29), (31 << 5) | (31 << 10));

    // SXYP pushes SXY FIFO and reads back SXY2
    gte.write_data(15, 0x0001_0002);
    gte.write_data(15, 0x0003_0004);
    gte.write_data(15, 0x0005_0006);
    assert_eq!(gte.read_data(12), 0x0001_0002);
    assert_eq!(gte.read_data(13), 0x0003_0004);
    assert_eq!(gte.read_data(14), 0x0005_0006);
    assert_eq!(gte.read_data(15), 0x0005_0006);

    // Hardware quirk: H (ctrl reg 26) is u16 internally, sign-extended on CFC2 read!
    gte.write_control(26, 0x0000_8000);
    assert_eq!(gte.h, 0x8000);
    assert_eq!(gte.read_control(26), 0xFFFF_8000);

    // FLAG checksum bit 31 excludes bits 12, 19..22 and includes bits 13..18, 23..30!
    gte.write_control(
        31,
        gte_flag::IR0_SAT
            | gte_flag::COLOR_R_SAT
            | gte_flag::COLOR_G_SAT
            | gte_flag::COLOR_B_SAT
            | gte_flag::IR3_SAT,
    );
    assert_eq!(gte.read_control(31) & gte_flag::ERROR, 0);

    gte.write_control(31, gte_flag::IR2_SAT);
    assert_ne!(gte.read_control(31) & gte_flag::ERROR, 0);
}

#[test]
fn gte_unr_hardware_division_exactness() {
    assert_eq!(UNR_TABLE[0], 0xFF);
    assert_eq!(UNR_TABLE[1], 0xFD);
    assert_eq!(UNR_TABLE[8], 0xEF);
    assert_eq!(UNR_TABLE[9], 0xEE);
    assert_eq!(UNR_TABLE[128], 0x54);
    assert_eq!(UNR_TABLE[255], 0x00);
    assert_eq!(UNR_TABLE[256], 0x00);

    // Overflow cases (H >= SZ3 * 2)
    assert_eq!(GteState::unr_divide(100, 0), (0x1_FFFF, true));
    assert_eq!(GteState::unr_divide(0, 0), (0x1_FFFF, true));
    assert_eq!(GteState::unr_divide(200, 100), (0x1_FFFF, true));

    // Exact power-of-two ratios
    assert_eq!(GteState::unr_divide(0x8000, 0x8000), (0x1_0000, false));
    assert_eq!(GteState::unr_divide(0x100, 0x200), (0x8000, false));
    assert_eq!(GteState::unr_divide(0x300, 0x200), (0x1_8000, false));

    // Famous PS1 UNR 1-LSB silicon quirk: H = SZ3 = 0xFFFF yields 0xFFFF, NOT 0x1_0000!
    assert_eq!(GteState::unr_divide(0xFFFF, 0xFFFF), (0xFFFF, false));

    // Broad sweep verifying UNR matches exact (H * 65536 / SZ3) within <= 2 LSB everywhere
    for sz in (100u16..=65000).step_by(997) {
        for mult_num in [1u32, 3, 5, 7] {
            let h = ((u32::from(sz) * mult_num) / 4).min(u32::from(sz) * 2 - 1) as u16;
            let (q, ovf) = GteState::unr_divide(h, sz);
            assert!(!ovf);
            let exact = ((u64::from(h) << 16) / u64::from(sz)).min(0x1_FFFF) as u32;
            assert!(
                q.abs_diff(exact) <= 2,
                "UNR mismatch for H={h}, SZ={sz}: got {q:#X}, exact {exact:#X}"
            );
        }
    }
}

#[test]
fn gte_rtps_rtpt_nclip_avsz_and_pgxp_side_channel() {
    let setup_scene = |pgxp: bool| {
        let mut gte = GteState::new();
        gte.set_pgxp_enabled(pgxp);
        // Identity rotation matrix (Q3.12: 4096 = 1.0)
        gte.rt = [[4096, 0, 0], [0, 4096, 0], [0, 0, 4096]];
        gte.tr = [0, 0, 300];
        gte.h = 200;
        gte.ofx = 160 << 16; // center X = 160.0
        gte.ofy = 120 << 16; // center Y = 120.0
        gte.dqa = -256;
        gte.dqb = 0x0080_0000;
        gte.zsf3 = 1365; // ~1/3 in Q12 (4096/3)
        gte.zsf4 = 1024; // 1/4 in Q12
                         // Triangle vertices with non-integer projected screen coords to exercise PGXP!
        gte.v[0] = [10, 5, 0]; // z=300 -> x = 160 + 2000/300 = 166.6667, y = 123.3333
        gte.v[1] = [-20, 15, 100]; // z=400 -> x = 160 - 4000/400 = 150.0,    y = 127.5
        gte.v[2] = [30, -10, 200]; // z=500 -> x = 160 + 6000/500 = 172.0,    y = 116.0
        gte
    };

    let mut gte_int = setup_scene(false);
    let mut gte_pgxp = setup_scene(true);

    let cyc_rtpt = gte_int.execute(gte_cmd(0x30, true, false) & 0x01FF_FFFF);
    assert_eq!(cyc_rtpt, gte_command_cycles(0x30));
    gte_pgxp.execute(gte_cmd(0x30, true, false) & 0x01FF_FFFF);

    // Integer registers and FLAG MUST be 100% bit-exact regardless of pgxp_enabled!
    assert_eq!(gte_int.sxy, gte_pgxp.sxy);
    assert_eq!(gte_int.sz, gte_pgxp.sz);
    assert_eq!(gte_int.mac, gte_pgxp.mac);
    assert_eq!(gte_int.ir, gte_pgxp.ir);
    assert_eq!(gte_int.flag, gte_pgxp.flag);

    // Check projected integer coordinates (note: UNR fixed-point truncation yields sx2=171
    // because floor(200*65536/500) = 26214 and (26214*30) >> 16 = 11, whereas PGXP yields 172.0!)
    assert_eq!(gte_int.sz, [0, 300, 400, 500]);
    assert_eq!(gte_int.sxy[0], [166, 123]);
    assert_eq!(gte_int.sxy[1], [150, 127]);
    assert_eq!(gte_int.sxy[2], [171, 116]);

    // Check PGXP high-precision sub-pixel coordinates!
    assert!(!gte_int.pgxp_vertices()[0].valid);
    let pv = gte_pgxp.pgxp_vertices();
    assert!(pv[0].valid && pv[1].valid && pv[2].valid);
    assert!((pv[0].x - (160.0 + 2000.0 / 300.0)).abs() < 1e-4);
    assert!((pv[0].y - (120.0 + 1000.0 / 300.0)).abs() < 1e-4);
    assert_eq!(pv[0].z, 300.0);
    assert_eq!(pv[0].w, 300.0);
    assert!((pv[1].y - 127.5).abs() < 1e-4);
    assert!((pv[2].x - 172.0).abs() < 1e-4);
    assert!((pv[2].y - 116.0).abs() < 1e-4);

    // NCLIP on projected triangle
    gte_int.execute(0x06);
    let expected_nclip = 166 * 127 + 150 * 116 + 171 * 123 - 166 * 116 - 150 * 123 - 171 * 127;
    assert_eq!(gte_int.mac[0], expected_nclip);

    // AVSZ3 & AVSZ4
    gte_int.execute(0x2D); // AVSZ3: (300+400+500)*1365 >> 12 = 1200*1365 >> 12 = 399
    assert_eq!(gte_int.otz, ((1200 * 1365) >> 12) as u16);

    // Push a 4th vertex via RTPS (z=600) and run AVSZ4
    gte_int.v[0] = [0, 0, 300];
    gte_int.execute(gte_cmd(0x01, true, false) & 0x01FF_FFFF);
    assert_eq!(gte_int.sz, [300, 400, 500, 600]);
    gte_int.execute(0x2E); // AVSZ4: (300+400+500+600)*1024 >> 12 = 450
    assert_eq!(gte_int.otz, 450);

    // Direct MTC2 overwrite to SXY2 invalidates PGXP slot 2
    gte_pgxp.write_data(14, 0);
    assert_eq!(gte_pgxp.pgxp_sxy2(), PgxpVertex::INVALID);
}

#[test]
fn gte_all_remaining_commands_and_hardware_quirks() {
    let mut gte = GteState::new();

    // 1. OP: [2, 3, 4] x [5, 6, 7] = [3*7-4*6, 4*5-2*7, 2*6-3*5] = [-3, 6, -3]
    gte.rt[0][0] = 2;
    gte.rt[1][1] = 3;
    gte.rt[2][2] = 4;
    gte.ir = [0, 5, 6, 7];
    gte.execute(0x0C); // sf=0, lm=0
    assert_eq!([gte.mac[1], gte.mac[2], gte.mac[3]], [-3, 6, -3]);
    assert_eq!([gte.ir[1], gte.ir[2], gte.ir[3]], [-3, 6, -3]);

    // 2. SQR: [-3, 6, -3]^2 = [9, 36, 9]
    gte.execute(0x28); // sf=0, lm=0
    assert_eq!([gte.mac[1], gte.mac[2], gte.mac[3]], [9, 36, 9]);

    // 3. GPF & GPL: ir=[10, 20, 30], ir0=4096 (1.0)
    gte.ir = [4096, 10, 20, 30];
    gte.rgbc = [0, 0, 0, 0x38];
    gte.execute(gte_cmd(0x3D, true, false) & 0x01FF_FFFF); // GPF sf=1 -> [10, 20, 30]
    assert_eq!([gte.mac[1], gte.mac[2], gte.mac[3]], [10, 20, 30]);
    gte.ir[0] = 2048; // 0.5
    gte.execute(gte_cmd(0x3E, true, false) & 0x01FF_FFFF); // GPL sf=1 -> [15, 30, 45]
    assert_eq!([gte.mac[1], gte.mac[2], gte.mac[3]], [15, 30, 45]);

    // 4. DPCS & DPCT: RGBC=[0x80, 0x40, 0x20, 0x20], FC=[0x1000, 0x1000, 0x1000], IR0=0x0800 (0.5)
    gte.rgbc = [0x80, 0x40, 0x20, 0x20];
    gte.fc = [0x1000, 0x1000, 0x1000];
    gte.ir[0] = 0x0800;
    gte.execute(gte_cmd(0x10, true, true) & 0x01FF_FFFF); // DPCS
    assert_eq!(gte.rgb_fifo[2], [0xC0, 0xA0, 0x90, 0x20]);

    // Seed RGB0..2 and run DPCT (depth-cues all 3 entries in order)
    gte.rgb_fifo = [
        [0x80, 0x00, 0x00, 0x11],
        [0x00, 0x80, 0x00, 0x22],
        [0x00, 0x00, 0x80, 0x33],
    ];
    gte.execute(gte_cmd(0x2A, true, true) & 0x01FF_FFFF); // DPCT
    assert_eq!(gte.rgb_fifo[0], [0xC0, 0x80, 0x80, 0x20]);
    assert_eq!(gte.rgb_fifo[1], [0x80, 0xC0, 0x80, 0x20]);
    assert_eq!(gte.rgb_fifo[2], [0x80, 0x80, 0xC0, 0x20]);

    // 5. INTPL: IR=[0x0800, 0x0400, 0x0200] toward FC=[0x1000, 0x1000, 0x1000] by IR0=0x0800
    gte.ir = [0x0800, 0x0800, 0x0400, 0x0200];
    gte.execute(gte_cmd(0x11, true, true) & 0x01FF_FFFF);
    assert_eq!(gte.rgb_fifo[2], [0xC0, 0xA0, 0x90, 0x20]);

    // 6. Lighting family: NCS, NCT, NCCS, NCCT, NCDS, NCDT, CC, CDP, DCPL
    gte.llm = [[4096, 0, 0], [0, 4096, 0], [0, 0, 4096]];
    gte.lcm = [[4096, 0, 0], [0, 4096, 0], [0, 0, 4096]];
    gte.bk = [0x0200, 0x0200, 0x0200]; // 0.125 ambient
    gte.rgbc = [0x80, 0x80, 0x80, 0x28];
    gte.fc = [0x1000, 0x1000, 0x1000];
    gte.ir[0] = 0x0800;
    gte.v[0] = [0x0800, 0x0400, 0x0000]; // L1 -> [0x0800, 0x0400, 0], L2 -> [0x0A00, 0x0600, 0x0200]
    gte.v[1] = [0x0400, 0x0800, 0x0000];
    gte.v[2] = [0x0000, 0x0400, 0x0800];

    // NCS: RGB = L2 >> 4 = [0xA0, 0x60, 0x20]
    gte.execute(gte_cmd(0x1E, true, true) & 0x01FF_FFFF);
    assert_eq!(gte.rgb_fifo[2], [0xA0, 0x60, 0x20, 0x28]);

    // NCT: triple normal color
    gte.execute(gte_cmd(0x20, true, true) & 0x01FF_FFFF);
    assert_eq!(gte.rgb_fifo[0], [0xA0, 0x60, 0x20, 0x28]);
    assert_eq!(gte.rgb_fifo[1], [0x60, 0xA0, 0x20, 0x28]);
    assert_eq!(gte.rgb_fifo[2], [0x20, 0x60, 0xA0, 0x28]);

    // NCCS: RGBC (0.5) * L2 = [0x50, 0x30, 0x10]
    gte.execute(gte_cmd(0x1B, true, true) & 0x01FF_FFFF);
    assert_eq!(gte.rgb_fifo[2], [0x50, 0x30, 0x10, 0x28]);

    // NCCT: triple NCCS
    gte.execute(gte_cmd(0x3F, true, true) & 0x01FF_FFFF);
    assert_eq!(gte.rgb_fifo[0], [0x50, 0x30, 0x10, 0x28]);
    assert_eq!(gte.rgb_fifo[1], [0x30, 0x50, 0x10, 0x28]);
    assert_eq!(gte.rgb_fifo[2], [0x10, 0x30, 0x50, 0x28]);

    // NCDS: depth-cued halfway from [0x50, 0x30, 0x10] toward 0x100 -> [0xA8, 0x98, 0x88]
    gte.execute(gte_cmd(0x13, true, true) & 0x01FF_FFFF);
    assert_eq!(gte.rgb_fifo[2], [0xA8, 0x98, 0x88, 0x28]);

    // NCDT: triple NCDS
    gte.execute(gte_cmd(0x16, true, true) & 0x01FF_FFFF);
    assert_eq!(gte.rgb_fifo[0], [0xA8, 0x98, 0x88, 0x28]);
    assert_eq!(gte.rgb_fifo[1], [0x98, 0xA8, 0x88, 0x28]);
    assert_eq!(gte.rgb_fifo[2], [0x88, 0x98, 0xA8, 0x28]);

    // CC: uses IR1..3 -> L2 -> C1
    gte.ir = [0x0800, 0x0800, 0x0400, 0x0000];
    gte.execute(gte_cmd(0x1C, true, true) & 0x01FF_FFFF);
    assert_eq!(gte.rgb_fifo[2], [0x50, 0x30, 0x10, 0x28]);

    // CDP: uses IR1..3 -> L2 -> C2
    gte.ir = [0x0800, 0x0800, 0x0400, 0x0000];
    gte.execute(gte_cmd(0x14, true, true) & 0x01FF_FFFF);
    assert_eq!(gte.rgb_fifo[2], [0xA8, 0x98, 0x88, 0x28]);

    // DCPL (0x29 and hardware mirror 0x1A): uses IR1..3 -> C2
    gte.ir = [0x0800, 0x0A00, 0x0600, 0x0200];
    gte.execute(gte_cmd(0x29, true, true) & 0x01FF_FFFF);
    assert_eq!(gte.rgb_fifo[2], [0xA8, 0x98, 0x88, 0x28]);
    gte.ir = [0x0800, 0x0A00, 0x0600, 0x0200];
    gte.execute(gte_cmd(0x1A, true, true) & 0x01FF_FFFF);
    assert_eq!(gte.rgb_fifo[2], [0xA8, 0x98, 0x88, 0x28]);

    // 7. MVMVA normal + hardware bug (cv == 2 drops FC & col 0!) + mx == 3 reserved matrix
    gte.rt = [[4096, 4096, 4096], [0, 4096, 0], [0, 0, 4096]];
    gte.tr = [10, 20, 30];
    gte.v[0] = [1, 2, 3];
    gte.execute(gte_mvmva(0, 0, 0, true, false) & 0x01FF_FFFF);
    assert_eq!([gte.mac[1], gte.mac[2], gte.mac[3]], [16, 22, 33]);

    // cv == 2 bug: drops FC and col 0, keeps only col 1 * v1 + col 2 * v2 = [2+3, 2, 3] = [5, 2, 3]
    gte.fc = [0x7FFF_0000, 0, 0]; // huge FC triggers IR1_SAT flag on discarded term 1!
    gte.execute(gte_mvmva(0, 0, 2, true, false) & 0x01FF_FFFF);
    assert_eq!([gte.mac[1], gte.mac[2], gte.mac[3]], [5, 2, 3]);
    assert_ne!(gte.flag & gte_flag::IR1_SAT, 0);

    // 8. 44-bit MAC1 positive overflow flag
    gte.rt = [[0x7FFF, 0, 0], [0, 0, 0], [0, 0, 0]];
    gte.tr = [i32::MAX, 0, 0]; // (i32::MAX << 12) = 0x7FFF_FFFF_F000 -> exceeds 44-bit +0x7FF_FFFF_FFFF!
    gte.v[0] = [0x7FFF, 0, 0];
    gte.execute(gte_mvmva(0, 0, 0, true, false) & 0x01FF_FFFF);
    assert_ne!(gte.flag & gte_flag::MAC1_POS, 0);
    assert_ne!(gte.flag & gte_flag::ERROR, 0);
}

#[test]
fn cpu_cop2_lwc2_swc2_and_cu2_unusable_trap() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.write_raw32(0x8000_2000, 0x0002_0001); // VX0=1, VY0=2

    // With CU2 == 0, LWC2 must trap with CoprocessorUnusable (CE = 2)!
    bus.load_program(base, &[lui(1, 0x8000), ori(1, 1, 0x2000), lwc2(0, 1, 0)]);
    let mut cpu = CpuR3000a::new();
    cpu.cop0_mut().sr = 0; // CU2 = 0, BEV = 0
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.pc(), 0x8000_0080);
    assert_eq!(
        (cpu.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::CoprocessorUnusable as u32
    );
    assert_eq!((cpu.cop0().cause & cop0::cause::CE_MASK) >> 28, 2);

    // Enable CU2 and run LWC2 -> CFC2/CTC2 -> GTE -> SWC2 round-trip
    bus.load_program(
        base,
        &[
            lui(10, 0x4000),
            mtc0(10, cop0::reg::SR as u32), // enable CU2
            lui(1, 0x8000),
            ori(1, 1, 0x2000),
            lwc2(0, 1, 0), // VXY0 = 0x0002_0001
            swc2(0, 1, 4), // store VXY0 to 0x8000_2004
            addiu(2, 0, 0x1234),
            ctc2(2, 5),    // TRX = 0x1234
            cfc2(3, 5),    // delayed load TRX into $v1
            addu(4, 3, 0), // delay slot sees old $v1 == 0
            addu(5, 3, 0), // sees 0x1234
        ],
    );
    cpu.flush_icache();
    cpu.set_pc(base);
    step_n(&mut cpu, &mut bus, 11);
    assert_eq!(bus.read_raw32(0x8000_2004), 0x0002_0001);
    assert_eq!(cpu.gpr(4), 0);
    assert_eq!(cpu.gpr(5), 0x1234);
}

// ============================================================================
// 6. DISASSEMBLER & SERDE SAVESTATE ROUND-TRIP
// ============================================================================

#[test]
fn disassembler_covers_mips_cop0_and_gte() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.load_program(base, &[addiu(2, 4, -8)]);
    let mut cpu = CpuR3000a::new();
    cpu.set_pc(base);

    assert_eq!(disassemble(&cpu, &bus).to_string(), "addiu $v0, $a0, -8");
    assert_eq!(disassemble_word(base, NOP).to_string(), "nop");
    assert_eq!(
        disassemble_word(base, j(0x8000_2000)).to_string(),
        "j 0x80002000"
    );
    assert_eq!(
        disassemble_word(base, lw(8, 29, -4)).to_string(),
        "lw $t0, -0x4($sp)"
    );
    assert_eq!(
        disassemble_word(base, mfc0(26, cop0::reg::EPC as u32)).to_string(),
        "mfc0 $k0, $epc"
    );
    assert_eq!(disassemble_word(base, RFE).to_string(), "rfe");
    assert_eq!(
        disassemble_word(base, cfc2(2, 31)).to_string(),
        "cfc2 $v0, flag"
    );
    assert_eq!(
        disassemble_word(base, gte_cmd(0x30, true, false)).to_string(),
        "rtpt (sf=1, lm=0)"
    );
    assert_eq!(
        disassemble_word(base, gte_mvmva(0, 1, 3, true, true)).to_string(),
        "mvmva rt, v1, none (sf=1, lm=1)"
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_savestate_roundtrip_and_transparent_cache_rebuild() {
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.load_program(
        base,
        &[
            addiu(1, 0, 10),
            addiu(2, 2, 1),
            bne(2, 1, -2),
            addiu(3, 3, 2),
        ],
    );

    let mut cpu = CpuR3000a::new();
    cpu.set_pgxp_enabled(true);
    cpu.set_pc(base);
    cpu.step_block(&mut bus, 12);
    assert!(cpu.executor().misses() > 0);

    // Serialize & deserialize guest-only CPU snapshot
    let json = serde_json::to_string(&cpu).expect("serialize CpuR3000a");
    let mut restored: CpuR3000a = serde_json::from_str(&json).expect("deserialize CpuR3000a");
    assert_eq!(cpu, restored);
    // Decoded block cache was NOT serialized and starts fresh
    assert_eq!(restored.executor().hits(), 0);
    assert_eq!(restored.executor().misses(), 0);

    // Continued execution produces bit-exact results
    let mut bus2 = bus.clone();
    cpu.step_block(&mut bus, 50);
    restored.step_block(&mut bus2, 50);
    assert_eq!(cpu, restored);
    assert!(restored.executor().hits() > 0);
}

#[test]
fn extra_branches_jalr_user_mode_sw_irq_and_gte_ir3_quirk() {
    // 1. JALR $ra, $ra + BLEZ + BGTZ + BGEZAL + branch-in-delay-slot parity
    let make_bus = || {
        let mut bus = TestBus::new();
        let base = 0x8000_1000;
        bus.load_program(
            base,
            &[
                lui(31, 0x8000),
                ori(31, 31, 0x1020),
                jalr(31, 31),    // jumps to 0x8000_1020 and sets $ra = base+16
                addiu(1, 0, 11), // delay slot
                NOP,
                NOP,
                NOP,
                NOP,
                // 0x8000_1020:
                addiu(2, 0, -1),
                blez(2, 2),      // taken -> +0x2C
                addiu(3, 0, 22), // delay slot
                addiu(4, 0, 99), // skipped
                // 0x8000_1030:
                addiu(5, 0, 1),
                bgtz(5, 2),      // taken -> +0x3C
                addiu(6, 0, 33), // delay slot
                addiu(7, 0, 99), // skipped
                // 0x8000_1040: branch inside branch delay slot!
                j(0x8000_1060),
                j(0x8000_1070),
                NOP,
                NOP,
                NOP,
                NOP,
                NOP,
                NOP,
                // 0x8000_1060 (delay slot of inner J 0x1070):
                addiu(8, 0, 44),
                NOP,
                NOP,
                NOP,
                // 0x8000_1070:
                addiu(9, 0, 55),
            ],
        );
        bus
    };

    let mut bus_step = make_bus();
    let mut cpu_step = CpuR3000a::new();
    cpu_step.set_pc(0x8000_1000);
    step_n(&mut cpu_step, &mut bus_step, 14);

    let mut bus_blk = make_bus();
    let mut cpu_blk = CpuR3000a::new();
    cpu_blk.set_pc(0x8000_1000);
    cpu_blk.step_block(&mut bus_blk, 14);

    assert_eq!(cpu_step.state(), cpu_blk.state());
    assert_eq!(cpu_step.gpr(31), 0x8000_1010);
    assert_eq!(cpu_step.gpr(1), 11);
    assert_eq!(cpu_step.gpr(3), 22);
    assert_eq!(cpu_step.gpr(4), 0);
    assert_eq!(cpu_step.gpr(6), 33);
    assert_eq!(cpu_step.gpr(7), 0);
    assert_eq!(cpu_step.gpr(8), 44);
    assert_eq!(cpu_step.gpr(9), 55);

    // 2. Software interrupt (CAUSE.IP0) fired in branch delay slot sets BD=1, EPC=branch_pc
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.load_program(base, &[beq(0, 0, 5), addiu(1, 0, 7)]);
    let mut cpu = CpuR3000a::new();
    cpu.cop0_mut().sr = cop0::sr::IEC | cop0::sr::IM0; // BEV=0, IEc=1, IM0=1
    cpu.set_pc(base);
    cpu.step(&mut bus); // executes beq -> now in delay slot at base+4
    assert!(cpu.in_delay_slot());
    cpu.cop0_mut()
        .write(cop0::reg::CAUSE, cop0::cause::IP_SW_MASK & (1 << 8)); // assert SW IRQ 0
    cpu.step(&mut bus); // IRQ fires BEFORE executing delay slot!
    assert_eq!(cpu.pc(), 0x8000_0080);
    assert_eq!(cpu.cop0().epc, base);
    assert_ne!(cpu.cop0().cause & cop0::cause::BD, 0);
    assert_ne!(cpu.cop0().cause & cop0::cause::BT, 0);
    assert_eq!(cpu.gpr(1), 0); // delay slot did not execute yet

    // 3. User-mode (KUc=1) KSEG0 access faults with AdEL; COP0 unusable when CU0=0
    let mut cpu_u = CpuR3000a::new();
    cpu_u.cop0_mut().sr = cop0::sr::KUC; // User mode, BEV=0, CU0=0
    cpu_u.set_pc(0x8000_1000); // KSEG0 in User mode -> AdEL!
    cpu_u.step(&mut bus);
    assert_eq!(cpu_u.pc(), 0x8000_0080);
    assert_eq!(cpu_u.cop0().bad_vaddr, 0x8000_1000);
    assert_eq!(
        (cpu_u.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::AddressErrorLoad as u32
    );

    // 4. BDA data write breakpoint
    let mut bus_b = TestBus::new();
    bus_b.load_program(
        0x8000_1000,
        &[lui(1, 0x8000), ori(1, 1, 0x2000), sw(1, 1, 0)],
    );
    let mut cpu_b = CpuR3000a::new();
    cpu_b.cop0_mut().sr = 0;
    cpu_b.cop0_mut().bda = 0x8000_2000;
    cpu_b.cop0_mut().bdam = 0xFFFF_FFFF;
    cpu_b.cop0_mut().dcic = cop0::dcic::SUPER_EN1
        | cop0::dcic::SUPER_EN2
        | cop0::dcic::KERN_EN
        | cop0::dcic::DA_EN
        | cop0::dcic::DAW_EN;
    cpu_b.set_pc(0x8000_1000);
    step_n(&mut cpu_b, &mut bus_b, 3);
    assert_eq!(cpu_b.pc(), 0x8000_0040);
    assert_ne!(cpu_b.cop0().dcic & cop0::dcic::DAW_HIT, 0);

    // 5. GTE RTPS IR3 flag quirk (lm=true with negative z in -0x8000..-1: IR3 clamps to 0, bit 22 NOT set!)
    let mut gte = GteState::new();
    gte.rt = [[4096, 0, 0], [0, 4096, 0], [0, 0, 4096]];
    gte.tr = [0, 0, -100];
    gte.v[0] = [0, 0, 0];
    gte.h = 100;
    gte.execute(gte_cmd(0x01, true, true) & 0x01FF_FFFF); // RTPS sf=1, lm=1
    assert_eq!(gte.ir[3], 0);
    assert_eq!(gte.flag & gte_flag::IR3_SAT, 0);
    assert_ne!(gte.flag & gte_flag::SZ3_OTZ_SAT, 0);

    // 6. GTE MVMVA mx == 3 reserved matrix
    let mut gte_m = GteState::new();
    gte_m.rgbc = [0x10, 0, 0, 0]; // r4 = 0x100 = 256
    gte_m.ir[0] = 512;
    gte_m.rt[0][2] = 100;
    gte_m.rt[1][1] = 200;
    gte_m.v[0] = [1, 2, 3];
    gte_m.execute(gte_mvmva(3, 0, 3, false, false) & 0x01FF_FFFF); // mx=3, mv=V0, cv=none, sf=0
    assert_eq!(gte_m.mac[1], -256 + 512 + 3 * 512);
    assert_eq!(gte_m.mac[2], 100 * (1 + 2 + 3));
    assert_eq!(gte_m.mac[3], 200 * (1 + 2 + 3));
}

#[test]
fn basic_on_pc_hook_auto_returns_and_yields() {
    struct SimpleHookBus {
        ram: Vec<u8>,
        seen: Vec<u32>,
    }

    impl BusR3000a for SimpleHookBus {
        fn read8(&mut self, addr: u32) -> u8 {
            self.ram[(addr & 0xFFFF) as usize]
        }
        fn read16(&mut self, addr: u32) -> u16 {
            let o = (addr & 0xFFFF) as usize;
            u16::from_le_bytes([self.ram[o], self.ram[o + 1]])
        }
        fn read32(&mut self, addr: u32) -> u32 {
            let o = (addr & 0xFFFF) as usize;
            u32::from_le_bytes(self.ram[o..o + 4].try_into().unwrap())
        }
        fn write8(&mut self, addr: u32, val: u8) {
            self.ram[(addr & 0xFFFF) as usize] = val;
        }
        fn write16(&mut self, addr: u32, val: u16) {
            let o = (addr & 0xFFFF) as usize;
            self.ram[o..o + 2].copy_from_slice(&val.to_le_bytes());
        }
        fn write32(&mut self, addr: u32, val: u32) {
            let o = (addr & 0xFFFF) as usize;
            self.ram[o..o + 4].copy_from_slice(&val.to_le_bytes());
        }
        fn peek32(&self, addr: u32) -> u32 {
            let o = (addr & 0xFFFF) as usize;
            u32::from_le_bytes(self.ram[o..o + 4].try_into().unwrap())
        }
        fn on_pc_hook(&mut self, pc: u32) -> Option<bool> {
            match pc & 0x1FFF_FFFF {
                0xB0 => {
                    self.seen.push(0xB0);
                    Some(false) // auto-returns to $ra and continues
                }
                0xC0 => {
                    self.seen.push(0xC0);
                    Some(true) // yields immediately at PC=0xC0
                }
                _ => None,
            }
        }
    }

    let mut bus = SimpleHookBus {
        ram: vec![0u8; 65536],
        seen: Vec::new(),
    };
    let prog = [
        jal(0x0000_00B0),
        NOP,
        addiu(1, 0, 42),
        jal(0x0000_00C0),
        NOP,
        addiu(2, 0, 99),
    ];
    for (i, &w) in prog.iter().enumerate() {
        bus.write32(0x8000_1000 + (i as u32) * 4, w);
    }

    let mut cpu = CpuR3000a::new();
    cpu.set_pc(0x8000_1000);
    cpu.step_block(&mut bus, 100);
    assert_eq!(bus.seen, vec![0xB0, 0xC0]);
    assert_eq!(cpu.gpr(1), 42);
    assert_eq!(cpu.gpr(2), 0);
    assert_eq!(cpu.pc(), 0x8000_00C0);
}

#[test]
fn block_cache_physical_page_aliasing_dma_and_cross_segment_smc() {
    // 1. DMA invalidate_page(phys) invalidates cached blocks executing in KSEG0, KSEG1, and 2 MiB mirror.
    let mut bus = TestBus::new();
    bus.load_program(0xA000_4000, &[addiu(1, 0, 11), beq(0, 0, -2), NOP]);
    let mut cpu = CpuR3000a::new();
    cpu.set_icache_enabled(false); // isolate DecodedBlockCache behavior for KSEG0/KSEG1 DMA checks

    // Populate cached block at KSEG1 0xA000_4000 and KSEG0 0x8000_4000
    cpu.set_pc(0xA000_4000);
    cpu.step_block(&mut bus, 3);
    assert_eq!(cpu.gpr(1), 11);
    let misses_kseg1 = cpu.executor().misses();

    cpu.set_pc(0x8000_4000);
    cpu.step_block(&mut bus, 3);
    assert_eq!(cpu.gpr(1), 11);
    let misses_both = cpu.executor().misses();
    assert!(misses_both > misses_kseg1);

    // Simulate DMA overwrite to physical RAM 0x0000_4000 + invalidate_page(0x0000_4000)
    bus.write_raw32(0x0000_4000, addiu(1, 0, 77));
    cpu.invalidate_page(0x0000_4000);

    // Both KSEG1 and KSEG0 aliases MUST miss and execute the new instruction!
    cpu.set_pc(0xA000_4000);
    cpu.step_block(&mut bus, 1);
    assert_eq!(cpu.gpr(1), 77);
    assert_eq!(cpu.executor().misses(), misses_both + 1);

    bus.write_raw32(0x0000_4000, addiu(1, 0, 88));
    cpu.invalidate_page(0x0000_4000);
    cpu.set_pc(0x8000_4000);
    cpu.step_block(&mut bus, 1);
    assert_eq!(cpu.gpr(1), 88);
    assert_eq!(cpu.executor().misses(), misses_both + 2);

    // 2. Cross-segment SMC: uncached KSEG1 block modifies its own next instruction via KSEG0 and KUSEG stores!
    let make_smc_bus = || {
        let mut b = TestBus::new();
        // Executing at 0xA000_5000 (KSEG1), stores via 0x8000_5014 (KSEG0) and 0x0000_5028 (KUSEG)
        b.load_program(
            0xA000_5000,
            &[
                lui(1, 0x8000),
                ori(1, 1, 0x5014), // KSEG0 alias of word 5 (0xA000_5014)
                lui(2, 0x2404),    // addiu $a0, $zero, 0x0456
                ori(2, 2, 0x0456),
                sw(2, 1, 0),       // cross-segment KSEG0 -> KSEG1 self-modify!
                addiu(4, 0, 0),    // word 5: patched in-flight to addiu $a0, $zero, 0x0456
                ori(3, 0, 0x5028), // KUSEG alias of word 10 (0xA000_5028)
                lui(5, 0x2406),    // addiu $a2, $zero, 0x0789
                ori(5, 5, 0x0789),
                sw(5, 3, 0),    // cross-segment KUSEG -> KSEG1 self-modify!
                addiu(6, 0, 0), // word 10: patched in-flight to addiu $a2, $zero, 0x0789
                addu(7, 4, 6),  // $a3 = 0x0456 + 0x0789
            ],
        );
        b
    };

    let mut bus_ref = make_smc_bus();
    let mut cpu_ref = CpuR3000a::new();
    cpu_ref.set_pc(0xA000_5000);
    step_n(&mut cpu_ref, &mut bus_ref, 12);
    assert_eq!(cpu_ref.gpr(4), 0x0456);
    assert_eq!(cpu_ref.gpr(6), 0x0789);
    assert_eq!(cpu_ref.gpr(7), 0x0456 + 0x0789);

    for quantum in [1u32, 4, 12, 64] {
        let mut bus_blk = make_smc_bus();
        let mut cpu_blk = CpuR3000a::new();
        cpu_blk.set_pc(0xA000_5000);
        let mut elapsed = 0u32;
        while elapsed < 12 {
            let budget = quantum.min(12 - elapsed);
            elapsed += cpu_blk.step_block(&mut bus_blk, budget);
        }
        assert_eq!(
            cpu_blk.state(),
            cpu_ref.state(),
            "cross-segment KSEG0/KUSEG -> KSEG1 SMC parity mismatch at quantum={quantum}"
        );
    }
}

#[test]
fn branch_in_delay_slot_target_and_link_use_next_pc() {
    // 1. JAL inside the delay slot of a jump across segments (KSEG0 -> KSEG1):
    //    - JAL target upper 4 bits come from cur_next_pc (0xA000_xxxx), NOT cur_pc + 4 (0x8000_xxxx).
    //    - $ra receives cur_next_pc + 4 (0xA000_2004), NOT cur_pc + 8 (0x8000_100C).
    let make_bus = || {
        let mut bus = TestBus::new();
        bus.load_program(
            0x8000_1000,
            &[
                lui(1, 0xA000),
                ori(1, 1, 0x2000),
                jr(1),            // jumps to 0xA000_2000
                jal(0x0000_3000), // delay slot: targets (0xA000_2000 & 0xF000_0000) | 0x3000 = 0xA000_3000, $ra = 0xA000_2004
            ],
        );
        bus.load_program(0xA000_2000, &[addiu(2, 0, 11)]); // delay slot of JAL
        bus.load_program(0xA000_3000, &[addiu(3, 0, 22)]); // JAL target in KSEG1 (upper nibble 0xA)!
        bus
    };

    let mut bus_step = make_bus();
    let mut cpu_step = CpuR3000a::new();
    cpu_step.set_pc(0x8000_1000);
    step_n(&mut cpu_step, &mut bus_step, 6);

    let mut bus_blk = make_bus();
    let mut cpu_blk = CpuR3000a::new();
    cpu_blk.set_pc(0x8000_1000);
    cpu_blk.step_block(&mut bus_blk, 6);

    assert_eq!(cpu_step.state(), cpu_blk.state());
    assert_eq!(cpu_step.gpr(31), 0xA000_2004);
    assert_eq!(cpu_step.gpr(2), 11);
    assert_eq!(cpu_step.gpr(3), 22);
    assert_eq!(cpu_step.pc(), 0xA000_3004);

    // 2. Conditional branch (BNE) & BGEZAL inside a taken branch delay slot:
    //    target = cur_next_pc + imm, link = cur_next_pc + 4.
    let mut bus = TestBus::new();
    bus.load_program(
        0x8000_1000,
        &[
            addiu(1, 0, 5),
            j(0x8000_2000),
            regimm(1, 0x11, 4), // BGEZAL $at, +16 -> target = 0x8000_2010, $ra = 0x8000_2004
        ],
    );
    bus.load_program(0x8000_2000, &[addiu(4, 0, 33)]);
    bus.load_program(0x8000_2010, &[addiu(5, 0, 44)]);

    let mut cpu = CpuR3000a::new();
    cpu.set_pc(0x8000_1000);
    step_n(&mut cpu, &mut bus, 5);
    assert_eq!(cpu.gpr(31), 0x8000_2004);
    assert_eq!(cpu.gpr(4), 33);
    assert_eq!(cpu.gpr(5), 44);
    assert_eq!(cpu.pc(), 0x8000_2014);
}

#[test]
fn cause_ce_latches_opcode_bits_and_unaligned_bus_widths() {
    // 1. Synchronous alignment exceptions latch CAUSE.CE = (opcode >> 26) & 3.
    let mut bus = TestBus::new();
    let base = 0x8000_1000;
    bus.load_program(base, &[lh(1, 0, 1)]); // op=0x21 -> CE=1
    let mut cpu = CpuR3000a::new();
    cpu.cop0_mut().sr = 0;
    cpu.set_pc(base);
    cpu.step(&mut bus);
    assert_eq!((cpu.cop0().cause & cop0::cause::CE_MASK) >> 28, 1);

    bus.load_program(base, &[lw(1, 0, 2)]); // op=0x23 -> CE=3
    cpu.flush_icache();
    cpu.set_pc(base);
    cpu.step(&mut bus);
    assert_eq!((cpu.cop0().cause & cop0::cause::CE_MASK) >> 28, 3);

    bus.load_program(base, &[sh(1, 0, 1)]); // op=0x29 -> CE=1
    cpu.flush_icache();
    cpu.set_pc(base);
    cpu.step(&mut bus);
    assert_eq!((cpu.cop0().cause & cop0::cause::CE_MASK) >> 28, 1);

    bus.load_program(base, &[sw(1, 0, 2)]); // op=0x2B -> CE=3
    cpu.flush_icache();
    cpu.set_pc(base);
    cpu.step(&mut bus);
    assert_eq!((cpu.cop0().cause & cop0::cause::CE_MASK) >> 28, 3);

    // 2. SWL/SWR emit only byte/halfword/word writes (zero phantom reads!).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Access {
        Read(u8, u32),
        Write(u8, u32, u32),
    }
    struct RecBus {
        code: u32,
        log: Vec<Access>,
    }
    impl BusR3000a for RecBus {
        fn read8(&mut self, addr: u32) -> u8 {
            self.log.push(Access::Read(1, addr));
            0xAA
        }
        fn read16(&mut self, addr: u32) -> u16 {
            self.log.push(Access::Read(2, addr));
            0xBBCC
        }
        fn read32(&mut self, addr: u32) -> u32 {
            self.log.push(Access::Read(4, addr));
            0x1122_3344
        }
        fn write8(&mut self, addr: u32, val: u8) {
            self.log.push(Access::Write(1, addr, u32::from(val)));
        }
        fn write16(&mut self, addr: u32, val: u16) {
            self.log.push(Access::Write(2, addr, u32::from(val)));
        }
        fn write32(&mut self, addr: u32, val: u32) {
            self.log.push(Access::Write(4, addr, val));
        }
        fn peek32(&self, _addr: u32) -> u32 {
            self.code
        }
        fn fetch32(&mut self, _addr: u32) -> u32 {
            self.code
        }
    }

    let cases: &[(u32, u32, &[Access])] = &[
        (
            swl(2, 1, 0),
            0x8000_2000,
            &[Access::Write(1, 0x8000_2000, 0x12)],
        ),
        (
            swl(2, 1, 1),
            0x8000_2000,
            &[Access::Write(2, 0x8000_2000, 0x1234)],
        ),
        (
            swl(2, 1, 2),
            0x8000_2000,
            &[
                Access::Write(2, 0x8000_2000, 0x3456),
                Access::Write(1, 0x8000_2002, 0x12),
            ],
        ),
        (
            swl(2, 1, 3),
            0x8000_2000,
            &[Access::Write(4, 0x8000_2000, 0x1234_5678)],
        ),
        (
            swr(2, 1, 0),
            0x8000_2000,
            &[Access::Write(4, 0x8000_2000, 0x1234_5678)],
        ),
        (
            swr(2, 1, 1),
            0x8000_2000,
            &[
                Access::Write(1, 0x8000_2001, 0x78),
                Access::Write(2, 0x8000_2002, 0x3456),
            ],
        ),
        (
            swr(2, 1, 2),
            0x8000_2000,
            &[Access::Write(2, 0x8000_2002, 0x5678)],
        ),
        (
            swr(2, 1, 3),
            0x8000_2000,
            &[Access::Write(1, 0x8000_2003, 0x78)],
        ),
    ];

    for &(op, base_addr, expected) in cases {
        let mut rbus = RecBus {
            code: op,
            log: Vec::new(),
        };
        let mut c = CpuR3000a::new();
        c.set_icache_enabled(false);
        c.cop0_mut().sr = 0;
        c.set_gpr(1, base_addr);
        c.set_gpr(2, 0x1234_5678);
        c.set_pc(0x8000_1000);
        c.step(&mut rbus);
        assert_eq!(rbus.log.as_slice(), expected, "op={op:#010X}");
    }
}

#[test]
fn cop0_cop1_cop2_cop3_usability_and_absent_coprocessor_nops() {
    let base = 0x8000_1000;
    let cop0_co_nop: u32 = 0x43E0_0000; // op=0x10, rs=0x1F, funct=0x00
    let cop0_bad_rs: u32 = 0x4040_0000; // op=0x10, rs=0x02 (CFC0)
    let lwc0_op: u32 = 0xC041_0000; // op=0x30
    let swc0_op: u32 = 0xE041_0000; // op=0x38
    let cop1_op: u32 = 0x4400_0000; // op=0x11
    let lwc1_op: u32 = 0xC441_0000; // op=0x31
    let swc1_op: u32 = 0xE441_0000; // op=0x39
    let cop2_bad_rs: u32 = 0x4820_0000; // op=0x12, rs=0x01
    let cop3_op: u32 = 0x4C00_0000; // op=0x13
    let lwc3_op: u32 = 0xCC41_0000; // op=0x33
    let swc3_op: u32 = 0xEC41_0000; // op=0x3B

    let run_one = |sr: u32, pc: u32, insn: u32| -> (CpuR3000a, CpuR3000a) {
        let mut bus_s = TestBus::new();
        bus_s.load_program(pc, &[insn, addiu(1, 0, 0x55)]);
        let mut cpu_s = CpuR3000a::new();
        cpu_s.cop0_mut().sr = sr;
        cpu_s.set_pc(pc);
        cpu_s.step(&mut bus_s);

        let mut bus_b = TestBus::new();
        bus_b.load_program(pc, &[insn, addiu(1, 0, 0x55)]);
        let mut cpu_b = CpuR3000a::new();
        cpu_b.cop0_mut().sr = sr;
        cpu_b.set_pc(pc);
        cpu_b.step_block(&mut bus_b, 1);

        assert_eq!(
            cpu_s.state(),
            cpu_b.state(),
            "parity for insn={insn:#010X} sr={sr:#010X}"
        );
        (cpu_s, cpu_b)
    };

    // 1. COP0 CO=1 non-RFE (0x43E0_0000): NOP in kernel mode (CU0=0 or CU0=1), CpU(0) in user mode when CU0=0
    let (c, _) = run_one(0, base, cop0_co_nop);
    assert_eq!(c.pc(), base + 4);
    let (c, _) = run_one(cop0::sr::CU0, base, cop0_co_nop);
    assert_eq!(c.pc(), base + 4);
    let (c, _) = run_one(cop0::sr::KUC, 0x0000_1000, cop0_co_nop);
    assert_eq!(c.pc(), 0x8000_0080);
    assert_eq!(
        (c.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::CoprocessorUnusable as u32
    );
    assert_eq!((c.cop0().cause & cop0::cause::CE_MASK) >> 28, 0);

    // 2. COP0 invalid rs < 0x10: RI when usable, CpU(0) in user mode with CU0=0
    let (c, _) = run_one(cop0::sr::CU0, base, cop0_bad_rs);
    assert_eq!(c.pc(), 0x8000_0080);
    assert_eq!(
        (c.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::ReservedInstruction as u32
    );
    let (c, _) = run_one(cop0::sr::KUC, 0x0000_1000, cop0_bad_rs);
    assert_eq!(
        (c.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::CoprocessorUnusable as u32
    );

    // 3. COP2 invalid rs < 0x10: CpU(2) when CU2=0, RI when CU2=1
    let (c, _) = run_one(0, base, cop2_bad_rs);
    assert_eq!(
        (c.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::CoprocessorUnusable as u32
    );
    assert_eq!((c.cop0().cause & cop0::cause::CE_MASK) >> 28, 2);
    let (c, _) = run_one(cop0::sr::CU2, base, cop2_bad_rs);
    assert_eq!(
        (c.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::ReservedInstruction as u32
    );

    // 4. LWC0/SWC0, COP1/LWC1/SWC1, COP3/LWC3/SWC3:
    //    CpU(CE=cu) when SR.CU[cu]==0 (even in kernel mode!), NOP when SR.CU[cu]==1.
    for &(insn, cu_bit, expected_ce) in &[
        (lwc0_op, cop0::sr::CU0, 0u32),
        (swc0_op, cop0::sr::CU0, 0),
        (cop1_op, cop0::sr::CU1, 1),
        (lwc1_op, cop0::sr::CU1, 1),
        (swc1_op, cop0::sr::CU1, 1),
        (cop3_op, cop0::sr::CU3, 3),
        (lwc3_op, cop0::sr::CU3, 3),
        (swc3_op, cop0::sr::CU3, 3),
    ] {
        // Disabled -> CoprocessorUnusable(CE=expected_ce)
        let (c_dis, _) = run_one(0, base, insn);
        assert_eq!(c_dis.pc(), 0x8000_0080, "disabled insn={insn:#010X}");
        assert_eq!(
            (c_dis.cop0().cause & cop0::cause::EXC_CODE_MASK) >> 2,
            ExceptionCode::CoprocessorUnusable as u32,
            "disabled insn={insn:#010X}"
        );
        assert_eq!(
            (c_dis.cop0().cause & cop0::cause::CE_MASK) >> 28,
            expected_ce,
            "disabled CE insn={insn:#010X}"
        );

        // Enabled -> NOP (PC advances by 4, no exception!)
        let (c_en, _) = run_one(cu_bit, base, insn);
        assert_eq!(c_en.pc(), base + 4, "enabled insn={insn:#010X}");
    }
}
