// SPDX-License-Identifier: MIT
//! Shared test bus and MIPS32 / Allegrex / FPU / VFPU instruction encoders.

#![allow(dead_code)]

use wasmulator_cpu_mips_allegrex::{AllegrexState, BusMips, SyscallAction};

/// Simple 64 KiB little-endian RAM bus for Tier 1 CPU tests.
#[derive(Clone)]
pub struct TestBus {
    pub ram: Vec<u8>,
    pub base: u32,
    pub irq: bool,
    pub yield_now: bool,
    pub yield_on_write_addr: Option<u32>,
    pub syscall_log: Vec<u32>,
    pub break_log: Vec<u32>,
    pub cache_log: Vec<(u8, u32)>,
    pub idle_cycles_logged: u64,
    pub syscall_mode: SyscallAction,
    pub break_mode: SyscallAction,
}

impl Default for TestBus {
    fn default() -> Self {
        Self::new(64 * 1024)
    }
}

impl TestBus {
    pub fn new(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
            base: 0,
            irq: false,
            yield_now: false,
            yield_on_write_addr: None,
            syscall_log: Vec::new(),
            break_log: Vec::new(),
            cache_log: Vec::new(),
            idle_cycles_logged: 0,
            syscall_mode: SyscallAction::Exception,
            break_mode: SyscallAction::Exception,
        }
    }

    pub fn load_program(&mut self, addr: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            self.write32(addr.wrapping_add((i as u32) * 4), w);
        }
    }

    #[inline]
    fn idx(&self, addr: u32) -> usize {
        (addr.wrapping_sub(self.base) as usize) % self.ram.len()
    }
}

impl BusMips for TestBus {
    fn read8(&mut self, addr: u32) -> u8 {
        let i = self.idx(addr);
        self.ram[i]
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let i = self.idx(addr & !1);
        u16::from_le_bytes([self.ram[i], self.ram[(i + 1) % self.ram.len()]])
    }

    fn read32(&mut self, addr: u32) -> u32 {
        self.peek32(addr)
    }

    fn write8(&mut self, addr: u32, val: u8) {
        let i = self.idx(addr);
        self.ram[i] = val;
        if self.yield_on_write_addr == Some(addr) {
            self.yield_now = true;
        }
    }

    fn write16(&mut self, addr: u32, val: u16) {
        let i = self.idx(addr & !1);
        let b = val.to_le_bytes();
        let len = self.ram.len();
        self.ram[i] = b[0];
        self.ram[(i + 1) % len] = b[1];
        if self.yield_on_write_addr == Some(addr & !1) {
            self.yield_now = true;
        }
    }

    fn write32(&mut self, addr: u32, val: u32) {
        let i = self.idx(addr & !3);
        let b = val.to_le_bytes();
        let len = self.ram.len();
        self.ram[i] = b[0];
        self.ram[(i + 1) % len] = b[1];
        self.ram[(i + 2) % len] = b[2];
        self.ram[(i + 3) % len] = b[3];
        if self.yield_on_write_addr == Some(addr & !3) {
            self.yield_now = true;
        }
    }

    fn peek32(&self, addr: u32) -> u32 {
        let i = self.idx(addr & !3);
        let len = self.ram.len();
        u32::from_le_bytes([
            self.ram[i],
            self.ram[(i + 1) % len],
            self.ram[(i + 2) % len],
            self.ram[(i + 3) % len],
        ])
    }

    fn on_syscall(&mut self, code: u32, cpu: &mut AllegrexState) -> SyscallAction {
        self.syscall_log.push(code);
        if self.syscall_mode != SyscallAction::Exception {
            // Simple clean-room HLE echo: return `$a0 + code` in `$v0`.
            cpu.write_gpr(2, cpu.read_gpr(4).wrapping_add(code));
        }
        self.syscall_mode
    }

    fn on_break(&mut self, code: u32, _cpu: &mut AllegrexState) -> SyscallAction {
        self.break_log.push(code);
        self.break_mode
    }

    fn on_cache_op(&mut self, op: u8, addr: u32) {
        self.cache_log.push((op, addr));
    }

    fn idle_cycles(&mut self, cycles: u32) {
        self.idle_cycles_logged += u64::from(cycles);
    }

    fn should_yield(&self) -> bool {
        self.yield_now
    }

    fn irq_pending(&self) -> bool {
        self.irq
    }
}

// ============================================================================
// MIPS32 / Allegrex / COP1 / COP2 Instruction Encoders
// ============================================================================

pub const fn r_type(op: u32, rs: u32, rt: u32, rd: u32, sa: u32, funct: u32) -> u32 {
    ((op & 0x3F) << 26)
        | ((rs & 0x1F) << 21)
        | ((rt & 0x1F) << 16)
        | ((rd & 0x1F) << 11)
        | ((sa & 0x1F) << 6)
        | (funct & 0x3F)
}

pub const fn i_type(op: u32, rs: u32, rt: u32, imm: u16) -> u32 {
    ((op & 0x3F) << 26) | ((rs & 0x1F) << 21) | ((rt & 0x1F) << 16) | (imm as u32)
}

pub const fn j_type(op: u32, target_addr: u32) -> u32 {
    ((op & 0x3F) << 26) | ((target_addr >> 2) & 0x03FF_FFFF)
}

pub const NOP: u32 = 0;

// ALU Immediates
pub const fn addi(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x08, rs, rt, imm as u16)
}
pub const fn addiu(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x09, rs, rt, imm as u16)
}
pub const fn slti(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x0A, rs, rt, imm as u16)
}
pub const fn sltiu(rt: u32, rs: u32, imm: i16) -> u32 {
    i_type(0x0B, rs, rt, imm as u16)
}
pub const fn andi(rt: u32, rs: u32, imm: u16) -> u32 {
    i_type(0x0C, rs, rt, imm)
}
pub const fn ori(rt: u32, rs: u32, imm: u16) -> u32 {
    i_type(0x0D, rs, rt, imm)
}
pub const fn xori(rt: u32, rs: u32, imm: u16) -> u32 {
    i_type(0x0E, rs, rt, imm)
}
pub const fn lui(rt: u32, imm: u16) -> u32 {
    i_type(0x0F, 0, rt, imm)
}

// ALU Register
pub const fn add(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x20)
}
pub const fn addu(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x21)
}
pub const fn sub(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x22)
}
pub const fn subu(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x23)
}
pub const fn and(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x24)
}
pub const fn or(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x25)
}
pub const fn xor(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x26)
}
pub const fn nor(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x27)
}
pub const fn slt(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x2A)
}
pub const fn sltu(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x2B)
}
pub const fn max_op(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x2C)
}
pub const fn min_op(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x2D)
}

// Shifts & Rotates
pub const fn sll(rd: u32, rt: u32, sa: u32) -> u32 {
    r_type(0, 0, rt, rd, sa, 0x00)
}
pub const fn srl(rd: u32, rt: u32, sa: u32) -> u32 {
    r_type(0, 0, rt, rd, sa, 0x02)
}
pub const fn rotr(rd: u32, rt: u32, sa: u32) -> u32 {
    r_type(0, 1, rt, rd, sa, 0x02)
}
pub const fn sra(rd: u32, rt: u32, sa: u32) -> u32 {
    r_type(0, 0, rt, rd, sa, 0x03)
}
pub const fn sllv(rd: u32, rt: u32, rs: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x04)
}
pub const fn srlv(rd: u32, rt: u32, rs: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x06)
}
pub const fn rotrv(rd: u32, rt: u32, rs: u32) -> u32 {
    r_type(0, rs, rt, rd, 1, 0x06)
}
pub const fn srav(rd: u32, rt: u32, rs: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x07)
}

// Conditional Moves & Allegrex Bit Ops
pub const fn movf(rd: u32, rs: u32) -> u32 {
    r_type(0, rs, 0, rd, 0, 0x01)
}
pub const fn movt(rd: u32, rs: u32) -> u32 {
    r_type(0, rs, 1, rd, 0, 0x01)
}
pub const fn movz(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x0A)
}
pub const fn movn(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, rd, 0, 0x0B)
}
pub const fn clz_allegrex(rd: u32, rs: u32) -> u32 {
    r_type(0, rs, 0, rd, 0, 0x16)
}
pub const fn clo_allegrex(rd: u32, rs: u32) -> u32 {
    r_type(0, rs, 0, rd, 0, 0x17)
}
pub const fn clz_mips32(rd: u32, rs: u32) -> u32 {
    r_type(0x1C, rs, rd, rd, 0, 0x20)
}
pub const fn clo_mips32(rd: u32, rs: u32) -> u32 {
    r_type(0x1C, rs, rd, rd, 0, 0x21)
}
pub const fn ext(rt: u32, rs: u32, pos: u32, size: u32) -> u32 {
    r_type(0x1F, rs, rt, size - 1, pos, 0x00)
}
pub const fn ins(rt: u32, rs: u32, pos: u32, size: u32) -> u32 {
    r_type(0x1F, rs, rt, pos + size - 1, pos, 0x04)
}
pub const fn wsbh(rd: u32, rt: u32) -> u32 {
    r_type(0x1F, 0, rt, rd, 0x02, 0x20)
}
pub const fn wsbw(rd: u32, rt: u32) -> u32 {
    r_type(0x1F, 0, rt, rd, 0x03, 0x20)
}
pub const fn seb(rd: u32, rt: u32) -> u32 {
    r_type(0x1F, 0, rt, rd, 0x10, 0x20)
}
pub const fn bitrev(rd: u32, rt: u32) -> u32 {
    r_type(0x1F, 0, rt, rd, 0x14, 0x20)
}
pub const fn seh(rd: u32, rt: u32) -> u32 {
    r_type(0x1F, 0, rt, rd, 0x18, 0x20)
}

// Multiply / Divide
pub const fn mfhi(rd: u32) -> u32 {
    r_type(0, 0, 0, rd, 0, 0x10)
}
pub const fn mthi(rs: u32) -> u32 {
    r_type(0, rs, 0, 0, 0, 0x11)
}
pub const fn mflo(rd: u32) -> u32 {
    r_type(0, 0, 0, rd, 0, 0x12)
}
pub const fn mtlo(rs: u32) -> u32 {
    r_type(0, rs, 0, 0, 0, 0x13)
}
pub const fn mult(rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, 0, 0, 0x18)
}
pub const fn multu(rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, 0, 0, 0x19)
}
pub const fn div(rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, 0, 0, 0x1A)
}
pub const fn divu(rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, 0, 0, 0x1B)
}
pub const fn madd(rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, 0, 0, 0x1C)
}
pub const fn maddu(rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, 0, 0, 0x1D)
}
pub const fn msub(rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, 0, 0, 0x2E)
}
pub const fn msubu(rs: u32, rt: u32) -> u32 {
    r_type(0, rs, rt, 0, 0, 0x2F)
}
pub const fn madd_sp2(rs: u32, rt: u32) -> u32 {
    r_type(0x1C, rs, rt, 0, 0, 0x00)
}
pub const fn mul(rd: u32, rs: u32, rt: u32) -> u32 {
    r_type(0x1C, rs, rt, rd, 0, 0x02)
}
pub const fn msub_sp2(rs: u32, rt: u32) -> u32 {
    r_type(0x1C, rs, rt, 0, 0, 0x04)
}

// Branches & Jumps (offset in instruction words relative to delay slot!)
pub const fn j(target: u32) -> u32 {
    j_type(0x02, target)
}
pub const fn jal(target: u32) -> u32 {
    j_type(0x03, target)
}
pub const fn jr(rs: u32) -> u32 {
    r_type(0, rs, 0, 0, 0, 0x08)
}
pub const fn jalr(rd: u32, rs: u32) -> u32 {
    r_type(0, rs, 0, rd, 0, 0x09)
}
pub const fn beq(rs: u32, rt: u32, word_off: i16) -> u32 {
    i_type(0x04, rs, rt, word_off as u16)
}
pub const fn bne(rs: u32, rt: u32, word_off: i16) -> u32 {
    i_type(0x05, rs, rt, word_off as u16)
}
pub const fn blez(rs: u32, word_off: i16) -> u32 {
    i_type(0x06, rs, 0, word_off as u16)
}
pub const fn bgtz(rs: u32, word_off: i16) -> u32 {
    i_type(0x07, rs, 0, word_off as u16)
}
pub const fn bltz(rs: u32, word_off: i16) -> u32 {
    i_type(0x01, rs, 0x00, word_off as u16)
}
pub const fn bgez(rs: u32, word_off: i16) -> u32 {
    i_type(0x01, rs, 0x01, word_off as u16)
}
pub const fn bltzl(rs: u32, word_off: i16) -> u32 {
    i_type(0x01, rs, 0x02, word_off as u16)
}
pub const fn bgezl(rs: u32, word_off: i16) -> u32 {
    i_type(0x01, rs, 0x03, word_off as u16)
}
pub const fn bltzal(rs: u32, word_off: i16) -> u32 {
    i_type(0x01, rs, 0x10, word_off as u16)
}
pub const fn bgezal(rs: u32, word_off: i16) -> u32 {
    i_type(0x01, rs, 0x11, word_off as u16)
}
pub const fn bltzall(rs: u32, word_off: i16) -> u32 {
    i_type(0x01, rs, 0x12, word_off as u16)
}
pub const fn bgezall(rs: u32, word_off: i16) -> u32 {
    i_type(0x01, rs, 0x13, word_off as u16)
}
pub const fn beql(rs: u32, rt: u32, word_off: i16) -> u32 {
    i_type(0x14, rs, rt, word_off as u16)
}
pub const fn bnel(rs: u32, rt: u32, word_off: i16) -> u32 {
    i_type(0x15, rs, rt, word_off as u16)
}
pub const fn blezl(rs: u32, word_off: i16) -> u32 {
    i_type(0x16, rs, 0, word_off as u16)
}
pub const fn bgtzl(rs: u32, word_off: i16) -> u32 {
    i_type(0x17, rs, 0, word_off as u16)
}

// Loads & Stores
pub const fn lb(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x20, rs, rt, imm as u16)
}
pub const fn lh(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x21, rs, rt, imm as u16)
}
pub const fn lwl(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x22, rs, rt, imm as u16)
}
pub const fn lw(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x23, rs, rt, imm as u16)
}
pub const fn lbu(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x24, rs, rt, imm as u16)
}
pub const fn lhu(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x25, rs, rt, imm as u16)
}
pub const fn lwr(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x26, rs, rt, imm as u16)
}
pub const fn sb(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x28, rs, rt, imm as u16)
}
pub const fn sh(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x29, rs, rt, imm as u16)
}
pub const fn swl(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x2A, rs, rt, imm as u16)
}
pub const fn sw(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x2B, rs, rt, imm as u16)
}
pub const fn swr(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x2E, rs, rt, imm as u16)
}
pub const fn cache(op: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x2F, rs, op, imm as u16)
}
pub const fn ll(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x30, rs, rt, imm as u16)
}
pub const fn sc(rt: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x38, rs, rt, imm as u16)
}

// System & CP0
pub const fn syscall(code: u32) -> u32 {
    ((code & 0xF_FFFF) << 6) | 0x0C
}
pub const fn break_op(code: u32) -> u32 {
    ((code & 0xF_FFFF) << 6) | 0x0D
}
pub const fn sync() -> u32 {
    0x0000_000F
}
pub const fn mfc0(rt: u32, rd: u32, sel: u32) -> u32 {
    r_type(0x10, 0x00, rt, rd, 0, sel & 7)
}
pub const fn mtc0(rt: u32, rd: u32, sel: u32) -> u32 {
    r_type(0x10, 0x04, rt, rd, 0, sel & 7)
}
pub const fn eret() -> u32 {
    0x4200_0018
}
pub const fn wait() -> u32 {
    0x4200_0020
}

// COP1 FPU
pub const fn lwc1(ft: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x31, rs, ft, imm as u16)
}
pub const fn swc1(ft: u32, imm: i16, rs: u32) -> u32 {
    i_type(0x39, rs, ft, imm as u16)
}
pub const fn mfc1(rt: u32, fs: u32) -> u32 {
    r_type(0x11, 0x00, rt, fs, 0, 0)
}
pub const fn cfc1(rt: u32, fs: u32) -> u32 {
    r_type(0x11, 0x02, rt, fs, 0, 0)
}
pub const fn mtc1(rt: u32, fs: u32) -> u32 {
    r_type(0x11, 0x04, rt, fs, 0, 0)
}
pub const fn ctc1(rt: u32, fs: u32) -> u32 {
    r_type(0x11, 0x06, rt, fs, 0, 0)
}
pub const fn bc1f(word_off: i16) -> u32 {
    i_type(0x11, 0x08, 0, word_off as u16)
}
pub const fn bc1t(word_off: i16) -> u32 {
    i_type(0x11, 0x08, 1, word_off as u16)
}
pub const fn bc1fl(word_off: i16) -> u32 {
    i_type(0x11, 0x08, 2, word_off as u16)
}
pub const fn bc1tl(word_off: i16) -> u32 {
    i_type(0x11, 0x08, 3, word_off as u16)
}
pub const fn cop1_s(funct: u32, fd: u32, fs: u32, ft: u32) -> u32 {
    r_type(0x11, 0x10, ft, fs, fd, funct)
}
pub const fn cvt_s_w(fd: u32, fs: u32) -> u32 {
    r_type(0x11, 0x14, 0, fs, fd, 0x20)
}

// COP2 VFPU
pub const fn vfpu_sz_bits(sz: usize) -> u32 {
    let lo = ((sz - 1) & 1) as u32;
    let hi = (((sz - 1) >> 1) & 1) as u32;
    (hi << 15) | (lo << 7)
}

pub const fn vfpu_s(mtx: u32, col: u32, row: u32) -> u32 {
    ((row & 3) << 5) | ((mtx & 7) << 2) | (col & 3)
}

pub const fn vfpu_col(mtx: u32, col: u32, off_bit: u32) -> u32 {
    ((off_bit & 1) << 6) | ((mtx & 7) << 2) | (col & 3)
}

pub const fn vfpu_row(mtx: u32, row: u32, off_bit: u32) -> u32 {
    ((off_bit & 1) << 6) | 0x20 | ((mtx & 7) << 2) | (row & 3)
}

pub const fn vfpu_mtx(mtx: u32) -> u32 {
    (mtx & 7) << 2
}
pub const fn vfpu_emtx(mtx: u32) -> u32 {
    0x20 | ((mtx & 7) << 2)
}

pub const fn mfv(rt: u32, vs: u32) -> u32 {
    (0x12 << 26) | (0x03 << 21) | ((rt & 31) << 16) | (vs & 0x7F)
}
pub const fn mfvc(rt: u32, vcr_idx: u32) -> u32 {
    (0x12 << 26) | (0x03 << 21) | ((rt & 31) << 16) | 0x80 | (vcr_idx & 0x7F)
}
pub const fn mtv(rt: u32, vs: u32) -> u32 {
    (0x12 << 26) | (0x07 << 21) | ((rt & 31) << 16) | (vs & 0x7F)
}
pub const fn mtvc(rt: u32, vcr_idx: u32) -> u32 {
    (0x12 << 26) | (0x07 << 21) | ((rt & 31) << 16) | 0x80 | (vcr_idx & 0x7F)
}
pub const fn bvf(imm3: u32, word_off: i16) -> u32 {
    i_type(0x12, 0x08, imm3 << 2, word_off as u16)
}
pub const fn bvt(imm3: u32, word_off: i16) -> u32 {
    i_type(0x12, 0x08, (imm3 << 2) | 1, word_off as u16)
}
pub const fn bvfl(imm3: u32, word_off: i16) -> u32 {
    i_type(0x12, 0x08, (imm3 << 2) | 2, word_off as u16)
}
pub const fn bvtl(imm3: u32, word_off: i16) -> u32 {
    i_type(0x12, 0x08, (imm3 << 2) | 3, word_off as u16)
}

pub const fn lvs(vt: u32, imm: i16, rs: u32) -> u32 {
    (0x32 << 26)
        | ((rs & 31) << 21)
        | ((vt & 0x1F) << 16)
        | ((imm as u16 as u32) & 0xFFFC)
        | ((vt >> 5) & 3)
}
pub const fn svs(vt: u32, imm: i16, rs: u32) -> u32 {
    (0x3A << 26)
        | ((rs & 31) << 21)
        | ((vt & 0x1F) << 16)
        | ((imm as u16 as u32) & 0xFFFC)
        | ((vt >> 5) & 3)
}
pub const fn lvq(vt: u32, imm: i16, rs: u32) -> u32 {
    (0x36 << 26)
        | ((rs & 31) << 21)
        | ((vt & 0x1F) << 16)
        | ((imm as u16 as u32) & 0xFFFC)
        | ((vt >> 5) & 1)
}
pub const fn svq(vt: u32, imm: i16, rs: u32) -> u32 {
    (0x3E << 26)
        | ((rs & 31) << 21)
        | ((vt & 0x1F) << 16)
        | ((imm as u16 as u32) & 0xFFFC)
        | ((vt >> 5) & 1)
}
pub const fn lvlq(vt: u32, imm: i16, rs: u32) -> u32 {
    (0x35 << 26)
        | ((rs & 31) << 21)
        | ((vt & 0x1F) << 16)
        | ((imm as u16 as u32) & 0xFFFC)
        | ((vt >> 5) & 1)
}
pub const fn lvrq(vt: u32, imm: i16, rs: u32) -> u32 {
    (0x35 << 26)
        | ((rs & 31) << 21)
        | ((vt & 0x1F) << 16)
        | ((imm as u16 as u32) & 0xFFFC)
        | 2
        | ((vt >> 5) & 1)
}
pub const fn svlq(vt: u32, imm: i16, rs: u32) -> u32 {
    (0x3D << 26)
        | ((rs & 31) << 21)
        | ((vt & 0x1F) << 16)
        | ((imm as u16 as u32) & 0xFFFC)
        | ((vt >> 5) & 1)
}
pub const fn svrq(vt: u32, imm: i16, rs: u32) -> u32 {
    (0x3D << 26)
        | ((rs & 31) << 21)
        | ((vt & 0x1F) << 16)
        | ((imm as u16 as u32) & 0xFFFC)
        | 2
        | ((vt >> 5) & 1)
}

pub const fn vfpu0(sub: u32, sz: usize, vd: u32, vs: u32, vt: u32) -> u32 {
    (0x18 << 26)
        | ((sub & 7) << 23)
        | ((vt & 0x7F) << 16)
        | ((vs & 0x7F) << 8)
        | (vd & 0x7F)
        | vfpu_sz_bits(sz)
}
pub const fn vfpu1(sub: u32, sz: usize, vd: u32, vs: u32, vt: u32) -> u32 {
    (0x19 << 26)
        | ((sub & 7) << 23)
        | ((vt & 0x7F) << 16)
        | ((vs & 0x7F) << 8)
        | (vd & 0x7F)
        | vfpu_sz_bits(sz)
}
pub const fn vfpu3(sub: u32, sz: usize, vd: u32, vs: u32, vt: u32) -> u32 {
    (0x1B << 26)
        | ((sub & 7) << 23)
        | ((vt & 0x7F) << 16)
        | ((vs & 0x7F) << 8)
        | (vd & 0x7F)
        | vfpu_sz_bits(sz)
}
pub const fn vfpu4(rs: u32, rt: u32, sz: usize, vd: u32, vs: u32) -> u32 {
    (0x34 << 26)
        | ((rs & 0x1F) << 21)
        | ((rt & 0x1F) << 16)
        | ((vs & 0x7F) << 8)
        | (vd & 0x7F)
        | vfpu_sz_bits(sz)
}
pub const fn vpfxs(imm20: u32) -> u32 {
    (0x37 << 26) | (imm20 & 0xF_FFFF)
}
pub const fn vpfxt(imm20: u32) -> u32 {
    (0x37 << 26) | (1 << 24) | (imm20 & 0xF_FFFF)
}
pub const fn vpfxd(imm12: u32) -> u32 {
    (0x37 << 26) | (2 << 24) | (imm12 & 0xFFF)
}
pub const fn viim(vt: u32, imm: i16) -> u32 {
    (0x37 << 26) | (3 << 24) | ((vt & 0x7F) << 16) | (imm as u16 as u32)
}
pub const fn vfim(vt: u32, imm16: u16) -> u32 {
    (0x37 << 26) | (3 << 24) | (1 << 23) | ((vt & 0x7F) << 16) | (imm16 as u32)
}
pub const fn vfpu6(sub: u32, sz: usize, vd: u32, vs: u32, vt: u32) -> u32 {
    (0x3C << 26)
        | ((sub & 7) << 23)
        | ((vt & 0x7F) << 16)
        | ((vs & 0x7F) << 8)
        | (vd & 0x7F)
        | vfpu_sz_bits(sz)
}
