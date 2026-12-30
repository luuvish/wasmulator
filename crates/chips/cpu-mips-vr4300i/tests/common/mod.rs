// SPDX-License-Identifier: MIT
//! Shared Big-Endian test bus and clean-room MIPS III instruction encoders
//! for `wasmulator-cpu-mips-vr4300i` integration tests.

#![allow(dead_code)]

use wasmulator_cpu_mips_vr4300i::BusVr4300;

/// Simple Big-Endian physical RDRAM bus for unit & parity tests.
#[derive(Clone, Debug)]
pub struct TestBus {
    pub ram: Vec<u8>,
    pub ext_irq: u8,
    pub tlb_changes: Vec<u64>,
    pub cache_ops: Vec<(u8, u64, u32)>,
    pub idle_count: u64,
    pub yield_after_writes: Option<usize>,
    pub write_count: usize,
}

impl TestBus {
    pub fn new(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
            ext_irq: 0,
            tlb_changes: Vec::new(),
            cache_ops: Vec::new(),
            idle_count: 0,
            yield_after_writes: None,
            write_count: 0,
        }
    }

    pub fn load_program(&mut self, paddr: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            let a = (paddr as usize) + i * 4;
            self.ram[a..a + 4].copy_from_slice(&w.to_be_bytes());
        }
    }

    pub fn write_be32(&mut self, paddr: u32, val: u32) {
        let a = paddr as usize;
        self.ram[a..a + 4].copy_from_slice(&val.to_be_bytes());
    }

    pub fn write_be64(&mut self, paddr: u32, val: u64) {
        let a = paddr as usize;
        self.ram[a..a + 8].copy_from_slice(&val.to_be_bytes());
    }

    pub fn read_be32(&self, paddr: u32) -> u32 {
        let a = paddr as usize;
        u32::from_be_bytes([self.ram[a], self.ram[a + 1], self.ram[a + 2], self.ram[a + 3]])
    }

    pub fn read_be64(&self, paddr: u32) -> u64 {
        let a = paddr as usize;
        u64::from_be_bytes([
            self.ram[a],
            self.ram[a + 1],
            self.ram[a + 2],
            self.ram[a + 3],
            self.ram[a + 4],
            self.ram[a + 5],
            self.ram[a + 6],
            self.ram[a + 7],
        ])
    }
}

impl BusVr4300 for TestBus {
    fn read8(&mut self, paddr: u32) -> u8 {
        let a = paddr as usize;
        if a < self.ram.len() {
            self.ram[a]
        } else {
            0
        }
    }

    fn read16(&mut self, paddr: u32) -> u16 {
        let a = (paddr & !1) as usize;
        if a + 2 <= self.ram.len() {
            u16::from_be_bytes([self.ram[a], self.ram[a + 1]])
        } else {
            0
        }
    }

    fn read32(&mut self, paddr: u32) -> u32 {
        self.peek32(paddr)
    }

    fn write8(&mut self, paddr: u32, val: u8) {
        let a = paddr as usize;
        if a < self.ram.len() {
            self.ram[a] = val;
        }
        self.write_count += 1;
    }

    fn write16(&mut self, paddr: u32, val: u16) {
        let a = (paddr & !1) as usize;
        if a + 2 <= self.ram.len() {
            self.ram[a..a + 2].copy_from_slice(&val.to_be_bytes());
        }
        self.write_count += 1;
    }

    fn write32(&mut self, paddr: u32, val: u32) {
        let a = (paddr & !3) as usize;
        if a + 4 <= self.ram.len() {
            self.ram[a..a + 4].copy_from_slice(&val.to_be_bytes());
        }
        self.write_count += 1;
    }

    fn peek32(&self, paddr: u32) -> u32 {
        let a = (paddr & !3) as usize;
        if a + 4 <= self.ram.len() {
            u32::from_be_bytes([self.ram[a], self.ram[a + 1], self.ram[a + 2], self.ram[a + 3]])
        } else {
            0
        }
    }

    fn external_irq_mask(&self) -> u8 {
        self.ext_irq
    }

    fn on_tlb_change(&mut self, tlb_epoch: u64) {
        self.tlb_changes.push(tlb_epoch);
    }

    fn on_cache_op(&mut self, op: u8, vaddr: u64, paddr: u32) {
        self.cache_ops.push((op, vaddr, paddr));
    }

    fn idle_cycles(&mut self, cycles: u32) {
        self.idle_count += u64::from(cycles);
    }

    fn should_yield(&self) -> bool {
        matches!(self.yield_after_writes, Some(lim) if self.write_count >= lim)
    }
}

// ============================================================================
// MIPS III Instruction Encoding Helpers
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

pub const fn j_type(op: u32, target: u32) -> u32 {
    ((op & 0x3F) << 26) | ((target >> 2) & 0x03FF_FFFF)
}

pub const NOP: u32 = 0;

// ALU Immediate
pub const fn addi(rt: u32, rs: u32, imm: i16) -> u32 { i_type(0x08, rs, rt, imm as u16) }
pub const fn addiu(rt: u32, rs: u32, imm: i16) -> u32 { i_type(0x09, rs, rt, imm as u16) }
pub const fn slti(rt: u32, rs: u32, imm: i16) -> u32 { i_type(0x0A, rs, rt, imm as u16) }
pub const fn sltiu(rt: u32, rs: u32, imm: i16) -> u32 { i_type(0x0B, rs, rt, imm as u16) }
pub const fn andi(rt: u32, rs: u32, imm: u16) -> u32 { i_type(0x0C, rs, rt, imm) }
pub const fn ori(rt: u32, rs: u32, imm: u16) -> u32 { i_type(0x0D, rs, rt, imm) }
pub const fn xori(rt: u32, rs: u32, imm: u16) -> u32 { i_type(0x0E, rs, rt, imm) }
pub const fn lui(rt: u32, imm: u16) -> u32 { i_type(0x0F, 0, rt, imm) }
pub const fn daddi(rt: u32, rs: u32, imm: i16) -> u32 { i_type(0x18, rs, rt, imm as u16) }
pub const fn daddiu(rt: u32, rs: u32, imm: i16) -> u32 { i_type(0x19, rs, rt, imm as u16) }

// ALU Register
pub const fn add(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x20) }
pub const fn addu(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x21) }
pub const fn sub(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x22) }
pub const fn subu(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x23) }
pub const fn and(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x24) }
pub const fn or(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x25) }
pub const fn xor(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x26) }
pub const fn nor(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x27) }
pub const fn slt(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x2A) }
pub const fn sltu(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x2B) }
pub const fn dadd(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x2C) }
pub const fn daddu(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x2D) }
pub const fn dsub(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x2E) }
pub const fn dsubu(rd: u32, rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x2F) }

// Shifts
pub const fn sll(rd: u32, rt: u32, sa: u32) -> u32 { r_type(0, 0, rt, rd, sa, 0x00) }
pub const fn srl(rd: u32, rt: u32, sa: u32) -> u32 { r_type(0, 0, rt, rd, sa, 0x02) }
pub const fn sra(rd: u32, rt: u32, sa: u32) -> u32 { r_type(0, 0, rt, rd, sa, 0x03) }
pub const fn sllv(rd: u32, rt: u32, rs: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x04) }
pub const fn srlv(rd: u32, rt: u32, rs: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x06) }
pub const fn srav(rd: u32, rt: u32, rs: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x07) }
pub const fn dsllv(rd: u32, rt: u32, rs: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x14) }
pub const fn dsrlv(rd: u32, rt: u32, rs: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x16) }
pub const fn dsrav(rd: u32, rt: u32, rs: u32) -> u32 { r_type(0, rs, rt, rd, 0, 0x17) }
pub const fn dsll(rd: u32, rt: u32, sa: u32) -> u32 { r_type(0, 0, rt, rd, sa, 0x38) }
pub const fn dsrl(rd: u32, rt: u32, sa: u32) -> u32 { r_type(0, 0, rt, rd, sa, 0x3A) }
pub const fn dsra(rd: u32, rt: u32, sa: u32) -> u32 { r_type(0, 0, rt, rd, sa, 0x3B) }
pub const fn dsll32(rd: u32, rt: u32, sa: u32) -> u32 { r_type(0, 0, rt, rd, sa, 0x3C) }
pub const fn dsrl32(rd: u32, rt: u32, sa: u32) -> u32 { r_type(0, 0, rt, rd, sa, 0x3E) }
pub const fn dsra32(rd: u32, rt: u32, sa: u32) -> u32 { r_type(0, 0, rt, rd, sa, 0x3F) }

// Mul / Div / HI / LO
pub const fn mfhi(rd: u32) -> u32 { r_type(0, 0, 0, rd, 0, 0x10) }
pub const fn mthi(rs: u32) -> u32 { r_type(0, rs, 0, 0, 0, 0x11) }
pub const fn mflo(rd: u32) -> u32 { r_type(0, 0, 0, rd, 0, 0x12) }
pub const fn mtlo(rs: u32) -> u32 { r_type(0, rs, 0, 0, 0, 0x13) }
pub const fn mult(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x18) }
pub const fn multu(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x19) }
pub const fn div(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x1A) }
pub const fn divu(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x1B) }
pub const fn dmult(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x1C) }
pub const fn dmultu(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x1D) }
pub const fn ddiv(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x1E) }
pub const fn ddivu(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x1F) }

// Branches & Jumps
pub const fn j(target: u32) -> u32 { j_type(0x02, target) }
pub const fn jal(target: u32) -> u32 { j_type(0x03, target) }
pub const fn jr(rs: u32) -> u32 { r_type(0, rs, 0, 0, 0, 0x08) }
pub const fn jalr(rd: u32, rs: u32) -> u32 { r_type(0, rs, 0, rd, 0, 0x09) }
pub const fn beq(rs: u32, rt: u32, off_words: i16) -> u32 { i_type(0x04, rs, rt, off_words as u16) }
pub const fn bne(rs: u32, rt: u32, off_words: i16) -> u32 { i_type(0x05, rs, rt, off_words as u16) }
pub const fn blez(rs: u32, off_words: i16) -> u32 { i_type(0x06, rs, 0, off_words as u16) }
pub const fn bgtz(rs: u32, off_words: i16) -> u32 { i_type(0x07, rs, 0, off_words as u16) }
pub const fn bltz(rs: u32, off_words: i16) -> u32 { i_type(0x01, rs, 0x00, off_words as u16) }
pub const fn bgez(rs: u32, off_words: i16) -> u32 { i_type(0x01, rs, 0x01, off_words as u16) }
pub const fn bltzl(rs: u32, off_words: i16) -> u32 { i_type(0x01, rs, 0x02, off_words as u16) }
pub const fn bgezl(rs: u32, off_words: i16) -> u32 { i_type(0x01, rs, 0x03, off_words as u16) }
pub const fn bltzal(rs: u32, off_words: i16) -> u32 { i_type(0x01, rs, 0x10, off_words as u16) }
pub const fn bgezal(rs: u32, off_words: i16) -> u32 { i_type(0x01, rs, 0x11, off_words as u16) }
pub const fn bltzall(rs: u32, off_words: i16) -> u32 { i_type(0x01, rs, 0x12, off_words as u16) }
pub const fn bgezall(rs: u32, off_words: i16) -> u32 { i_type(0x01, rs, 0x13, off_words as u16) }
pub const fn beql(rs: u32, rt: u32, off_words: i16) -> u32 { i_type(0x14, rs, rt, off_words as u16) }
pub const fn bnel(rs: u32, rt: u32, off_words: i16) -> u32 { i_type(0x15, rs, rt, off_words as u16) }
pub const fn blezl(rs: u32, off_words: i16) -> u32 { i_type(0x16, rs, 0, off_words as u16) }
pub const fn bgtzl(rs: u32, off_words: i16) -> u32 { i_type(0x17, rs, 0, off_words as u16) }

// Loads & Stores
pub const fn lb(rt: u32, off: i16, base: u32) -> u32 { i_type(0x20, base, rt, off as u16) }
pub const fn lh(rt: u32, off: i16, base: u32) -> u32 { i_type(0x21, base, rt, off as u16) }
pub const fn lwl(rt: u32, off: i16, base: u32) -> u32 { i_type(0x22, base, rt, off as u16) }
pub const fn lw(rt: u32, off: i16, base: u32) -> u32 { i_type(0x23, base, rt, off as u16) }
pub const fn lbu(rt: u32, off: i16, base: u32) -> u32 { i_type(0x24, base, rt, off as u16) }
pub const fn lhu(rt: u32, off: i16, base: u32) -> u32 { i_type(0x25, base, rt, off as u16) }
pub const fn lwr(rt: u32, off: i16, base: u32) -> u32 { i_type(0x26, base, rt, off as u16) }
pub const fn lwu(rt: u32, off: i16, base: u32) -> u32 { i_type(0x27, base, rt, off as u16) }
pub const fn ldl(rt: u32, off: i16, base: u32) -> u32 { i_type(0x1A, base, rt, off as u16) }
pub const fn ldr(rt: u32, off: i16, base: u32) -> u32 { i_type(0x1B, base, rt, off as u16) }
pub const fn ld(rt: u32, off: i16, base: u32) -> u32 { i_type(0x37, base, rt, off as u16) }
pub const fn ll(rt: u32, off: i16, base: u32) -> u32 { i_type(0x30, base, rt, off as u16) }
pub const fn lld(rt: u32, off: i16, base: u32) -> u32 { i_type(0x34, base, rt, off as u16) }

pub const fn sb(rt: u32, off: i16, base: u32) -> u32 { i_type(0x28, base, rt, off as u16) }
pub const fn sh(rt: u32, off: i16, base: u32) -> u32 { i_type(0x29, base, rt, off as u16) }
pub const fn swl(rt: u32, off: i16, base: u32) -> u32 { i_type(0x2A, base, rt, off as u16) }
pub const fn sw(rt: u32, off: i16, base: u32) -> u32 { i_type(0x2B, base, rt, off as u16) }
pub const fn sdl(rt: u32, off: i16, base: u32) -> u32 { i_type(0x2C, base, rt, off as u16) }
pub const fn sdr(rt: u32, off: i16, base: u32) -> u32 { i_type(0x2D, base, rt, off as u16) }
pub const fn swr(rt: u32, off: i16, base: u32) -> u32 { i_type(0x2E, base, rt, off as u16) }
pub const fn sd(rt: u32, off: i16, base: u32) -> u32 { i_type(0x3F, base, rt, off as u16) }
pub const fn sc(rt: u32, off: i16, base: u32) -> u32 { i_type(0x38, base, rt, off as u16) }
pub const fn scd(rt: u32, off: i16, base: u32) -> u32 { i_type(0x3C, base, rt, off as u16) }

// System / Traps / Cache / COP0
pub const fn syscall(code: u32) -> u32 { ((code & 0xFFFFF) << 6) | 0x0C }
pub const fn break_op(code: u32) -> u32 { ((code & 0xFFFFF) << 6) | 0x0D }
pub const fn sync_op() -> u32 { 0x0F }
pub const fn cache_op(op: u32, off: i16, base: u32) -> u32 { i_type(0x2F, base, op, off as u16) }
pub const fn tge(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x30) }
pub const fn tgeu(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x31) }
pub const fn tlt(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x32) }
pub const fn tltu(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x33) }
pub const fn teq(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x34) }
pub const fn tne(rs: u32, rt: u32) -> u32 { r_type(0, rs, rt, 0, 0, 0x36) }
pub const fn teqi(rs: u32, imm: i16) -> u32 { i_type(0x01, rs, 0x0C, imm as u16) }
pub const fn tnei(rs: u32, imm: i16) -> u32 { i_type(0x01, rs, 0x0E, imm as u16) }
pub const fn tlti(rs: u32, imm: i16) -> u32 { i_type(0x01, rs, 0x0A, imm as u16) }
pub const fn tgei(rs: u32, imm: i16) -> u32 { i_type(0x01, rs, 0x08, imm as u16) }

pub const fn mfc0(rt: u32, rd: u32) -> u32 { r_type(0x10, 0x00, rt, rd, 0, 0) }
pub const fn dmfc0(rt: u32, rd: u32) -> u32 { r_type(0x10, 0x01, rt, rd, 0, 0) }
pub const fn mtc0(rt: u32, rd: u32) -> u32 { r_type(0x10, 0x04, rt, rd, 0, 0) }
pub const fn dmtc0(rt: u32, rd: u32) -> u32 { r_type(0x10, 0x05, rt, rd, 0, 0) }
pub const fn tlbr() -> u32 { r_type(0x10, 0x10, 0, 0, 0, 0x01) }
pub const fn tlbwi() -> u32 { r_type(0x10, 0x10, 0, 0, 0, 0x02) }
pub const fn tlbwr() -> u32 { r_type(0x10, 0x10, 0, 0, 0, 0x06) }
pub const fn tlbp() -> u32 { r_type(0x10, 0x10, 0, 0, 0, 0x08) }
pub const fn eret() -> u32 { r_type(0x10, 0x10, 0, 0, 0, 0x18) }

// COP1 FPU
pub const fn mfc1(rt: u32, fs: u32) -> u32 { r_type(0x11, 0x00, rt, fs, 0, 0) }
pub const fn dmfc1(rt: u32, fs: u32) -> u32 { r_type(0x11, 0x01, rt, fs, 0, 0) }
pub const fn cfc1(rt: u32, fs: u32) -> u32 { r_type(0x11, 0x02, rt, fs, 0, 0) }
pub const fn mtc1(rt: u32, fs: u32) -> u32 { r_type(0x11, 0x04, rt, fs, 0, 0) }
pub const fn dmtc1(rt: u32, fs: u32) -> u32 { r_type(0x11, 0x05, rt, fs, 0, 0) }
pub const fn ctc1(rt: u32, fs: u32) -> u32 { r_type(0x11, 0x06, rt, fs, 0, 0) }
pub const fn bc1f(off_words: i16) -> u32 { i_type(0x11, 0x08, 0x00, off_words as u16) }
pub const fn bc1t(off_words: i16) -> u32 { i_type(0x11, 0x08, 0x01, off_words as u16) }
pub const fn bc1fl(off_words: i16) -> u32 { i_type(0x11, 0x08, 0x02, off_words as u16) }
pub const fn bc1tl(off_words: i16) -> u32 { i_type(0x11, 0x08, 0x03, off_words as u16) }
pub const fn lwc1(ft: u32, off: i16, base: u32) -> u32 { i_type(0x31, base, ft, off as u16) }
pub const fn ldc1(ft: u32, off: i16, base: u32) -> u32 { i_type(0x35, base, ft, off as u16) }
pub const fn swc1(ft: u32, off: i16, base: u32) -> u32 { i_type(0x39, base, ft, off as u16) }
pub const fn sdc1(ft: u32, off: i16, base: u32) -> u32 { i_type(0x3D, base, ft, off as u16) }

pub const fn cop1_s(fd: u32, fs: u32, ft: u32, funct: u32) -> u32 { r_type(0x11, 0x10, ft, fs, fd, funct) }
pub const fn cop1_d(fd: u32, fs: u32, ft: u32, funct: u32) -> u32 { r_type(0x11, 0x11, ft, fs, fd, funct) }
pub const fn cop1_w(fd: u32, fs: u32, funct: u32) -> u32 { r_type(0x11, 0x14, 0, fs, fd, funct) }
pub const fn cop1_l(fd: u32, fs: u32, funct: u32) -> u32 { r_type(0x11, 0x15, 0, fs, fd, funct) }
