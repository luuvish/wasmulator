// SPDX-License-Identifier: MIT
//! Comprehensive unit & parity test suite for `wasmulator-cpu-v810` (NEC V810 / NVC).

#[cfg(feature = "serde")]
use wasmulator_cpu_v810::V810Snapshot;
use wasmulator_cpu_v810::{
    bs_subop, chcw_bit, disassemble, disassemble_at, ecode, ext_subop, irq_ecode, irq_vector,
    psw_bit, reg, sys_reg, vec_addr, AccessWidth, CpuV810, V810BlockCache, V810Bus,
    V810Interpreter, DEFAULT_PIR, DEFAULT_TKCW,
};

// ============================================================================
// Instruction Encoders (Clean-Room NEC V810 Binary Format Helpers)
// ============================================================================

const fn enc_fmt1(op: u8, reg1: u8, reg2: u8) -> u16 {
    ((op as u16 & 0x3F) << 10) | ((reg2 as u16 & 0x1F) << 5) | (reg1 as u16 & 0x1F)
}

const fn enc_fmt2(op: u8, imm5: u8, reg2: u8) -> u16 {
    ((op as u16 & 0x3F) << 10) | ((reg2 as u16 & 0x1F) << 5) | (imm5 as u16 & 0x1F)
}

const fn enc_bcond(cond: u8, disp9: i16) -> u16 {
    0x8000 | ((cond as u16 & 0x0F) << 9) | ((disp9 as u16) & 0x01FF)
}

const fn enc_fmt4(op: u8, disp26: i32) -> (u16, u16) {
    let raw = (disp26 as u32) & 0x03FF_FFFF;
    let hw0 = ((op as u16 & 0x3F) << 10) | ((raw >> 16) as u16 & 0x03FF);
    let hw1 = (raw & 0xFFFF) as u16;
    (hw0, hw1)
}

const fn enc_fmt5_6(op: u8, reg1: u8, reg2: u8, imm16: u16) -> (u16, u16) {
    (enc_fmt1(op, reg1, reg2), imm16)
}

const fn enc_fmt7(subop: u8, reg1: u8, reg2: u8) -> (u16, u16) {
    (enc_fmt1(0x3E, reg1, reg2), (subop as u16 & 0x3F) << 10)
}

const fn enc_bitstring(subop: u8) -> u16 {
    enc_fmt2(0x1F, subop, 0)
}

// ============================================================================
// Test Memory & Interrupt Bus
// ============================================================================

#[derive(Clone)]
struct TestBus {
    /// 64 KiB low RAM mapped at `0x0000_0000..0x0001_0000` (mirrored mod 64 KiB for low addrs).
    ram: Vec<u8>,
    /// 512 B high exception vector RAM mapped at `0xFFFF_FE00..=0xFFFF_FFFF`.
    hi_rom: [u8; 512],
    /// Optional pending maskable IRQ `(level, vector)`.
    irq: Option<(u8, u32)>,
    /// Optional pending NMI.
    nmi: bool,
    /// Clear `irq` automatically when acknowledged.
    auto_ack_irq: bool,
    /// Clear `nmi` automatically when acknowledged.
    auto_ack_nmi: bool,
    /// Extra data wait cycles.
    data_wait: u32,
    /// Extra fetch/icache-miss wait cycles.
    fetch_wait: u32,
    /// Track separate I/O accesses (`in*`/`out*`).
    io_reads: u32,
    io_writes: u32,
    /// Track idle cycles reported from `HALT`.
    idle_count: u32,
    /// Optional trigger: raise `irq_on_write` when a store touches `trigger_addr`.
    trigger_write_addr: Option<u32>,
    trigger_irq: Option<(u8, u32)>,
    /// Optional trigger: raise `irq` after `N` word reads (tests mid-bitstring IRQ!).
    irq_after_reads: Option<(u32, (u8, u32))>,
    word_reads: u32,
    /// Optional trigger: wake `HALT` after `N` idle cycles.
    irq_after_idle: Option<(u32, (u8, u32))>,
    /// Acknowledged IRQs log.
    acked_irqs: Vec<(u8, u32)>,
    acked_nmis: u32,
}

impl TestBus {
    fn new() -> Self {
        Self {
            ram: vec![0u8; 64 * 1024],
            hi_rom: [0u8; 512],
            irq: None,
            nmi: false,
            auto_ack_irq: true,
            auto_ack_nmi: true,
            data_wait: 0,
            fetch_wait: 0,
            io_reads: 0,
            io_writes: 0,
            idle_count: 0,
            trigger_write_addr: None,
            trigger_irq: None,
            irq_after_reads: None,
            word_reads: 0,
            irq_after_idle: None,
            acked_irqs: Vec::new(),
            acked_nmis: 0,
        }
    }

    fn read_byte_raw(&self, addr: u32) -> u8 {
        if addr >= 0xFFFF_FE00 {
            self.hi_rom[(addr - 0xFFFF_FE00) as usize]
        } else {
            self.ram[(addr as usize) & (self.ram.len() - 1)]
        }
    }

    fn write_byte_raw(&mut self, addr: u32, val: u8) {
        if addr >= 0xFFFF_FE00 {
            self.hi_rom[(addr - 0xFFFF_FE00) as usize] = val;
        } else {
            let mask = self.ram.len() - 1;
            self.ram[(addr as usize) & mask] = val;
        }
    }

    fn put_h16(&mut self, addr: u32, hw: u16) {
        let [lo, hi] = hw.to_le_bytes();
        self.write_byte_raw(addr, lo);
        self.write_byte_raw(addr.wrapping_add(1), hi);
    }

    fn put_insn16(&mut self, pc: &mut u32, hw0: u16) {
        self.put_h16(*pc, hw0);
        *pc = pc.wrapping_add(2);
    }

    fn put_insn32(&mut self, pc: &mut u32, (hw0, hw1): (u16, u16)) {
        self.put_h16(*pc, hw0);
        self.put_h16(pc.wrapping_add(2), hw1);
        *pc = pc.wrapping_add(4);
    }

    fn put_w32(&mut self, addr: u32, val: u32) {
        for (i, b) in val.to_le_bytes().into_iter().enumerate() {
            self.write_byte_raw(addr.wrapping_add(i as u32), b);
        }
    }

    fn get_w32(&self, addr: u32) -> u32 {
        let b0 = self.read_byte_raw(addr);
        let b1 = self.read_byte_raw(addr.wrapping_add(1));
        let b2 = self.read_byte_raw(addr.wrapping_add(2));
        let b3 = self.read_byte_raw(addr.wrapping_add(3));
        u32::from_le_bytes([b0, b1, b2, b3])
    }
}

impl V810Bus for TestBus {
    fn read8(&mut self, addr: u32) -> u8 {
        self.read_byte_raw(addr)
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & !1;
        u16::from_le_bytes([self.read_byte_raw(a), self.read_byte_raw(a.wrapping_add(1))])
    }

    fn read32(&mut self, addr: u32) -> u32 {
        self.word_reads += 1;
        if let Some((thresh, irq)) = self.irq_after_reads {
            if self.word_reads == thresh {
                self.irq = Some(irq);
            }
        }
        self.get_w32(addr & !3)
    }

    fn write8(&mut self, addr: u32, val: u8) {
        self.write_byte_raw(addr, val);
        if self.trigger_write_addr == Some(addr) {
            self.irq = self.trigger_irq;
        }
    }

    fn write16(&mut self, addr: u32, val: u16) {
        let a = addr & !1;
        let [lo, hi] = val.to_le_bytes();
        self.write_byte_raw(a, lo);
        self.write_byte_raw(a.wrapping_add(1), hi);
        if self.trigger_write_addr == Some(a) {
            self.irq = self.trigger_irq;
        }
    }

    fn write32(&mut self, addr: u32, val: u32) {
        let a = addr & !3;
        self.put_w32(a, val);
        if self.trigger_write_addr == Some(a) {
            self.irq = self.trigger_irq;
        }
    }

    fn peek16(&self, addr: u32) -> u16 {
        let a = addr & !1;
        u16::from_le_bytes([self.read_byte_raw(a), self.read_byte_raw(a.wrapping_add(1))])
    }

    fn in8(&mut self, addr: u32) -> u8 {
        self.io_reads += 1;
        self.read8(addr)
    }

    fn in16(&mut self, addr: u32) -> u16 {
        self.io_reads += 1;
        self.read16(addr)
    }

    fn in32(&mut self, addr: u32) -> u32 {
        self.io_reads += 1;
        self.read32(addr)
    }

    fn out8(&mut self, addr: u32, val: u8) {
        self.io_writes += 1;
        self.write8(addr, val);
    }

    fn out16(&mut self, addr: u32, val: u16) {
        self.io_writes += 1;
        self.write16(addr, val);
    }

    fn out32(&mut self, addr: u32, val: u32) {
        self.io_writes += 1;
        self.write32(addr, val);
    }

    fn wait_cycles(&self, _addr: u32, _width: AccessWidth, _is_write: bool) -> u32 {
        self.data_wait
    }

    fn fetch_wait_cycles(&self, _addr: u32) -> u32 {
        self.fetch_wait
    }

    fn pending_irq(&self) -> Option<(u8, u32)> {
        self.irq
    }

    fn acknowledge_irq(&mut self, level: u8, vector: u32) {
        self.acked_irqs.push((level, vector));
        if self.auto_ack_irq {
            self.irq = None;
        }
    }

    fn nmi_pending(&self) -> bool {
        self.nmi
    }

    fn acknowledge_nmi(&mut self) {
        self.acked_nmis += 1;
        if self.auto_ack_nmi {
            self.nmi = false;
        }
    }

    fn idle_cycles(&mut self, cycles: u32) {
        self.idle_count += cycles;
        if let Some((thresh, irq)) = self.irq_after_idle {
            if self.idle_count >= thresh {
                self.irq = Some(irq);
                self.irq_after_idle = None;
            }
        }
    }
}

fn make_cpu_at(pc: u32) -> CpuV810 {
    let mut cpu = CpuV810::new();
    cpu.set_pc(pc);
    cpu.set_psw(0);
    cpu
}

// ============================================================================
// 1. Reset State, r0 Hardwired Zero & System Registers
// ============================================================================

#[test]
fn reset_defaults_and_r0_invariant() {
    let mut cpu = CpuV810::new();
    assert_eq!(cpu.pc(), vec_addr::RESET);
    assert_eq!(cpu.psw(), psw_bit::RESET);
    assert_eq!(cpu.sys_reg(sys_reg::ECR), u32::from(ecode::RESET));
    assert_eq!(cpu.sys_reg(sys_reg::PIR), DEFAULT_PIR);
    assert_eq!(cpu.sys_reg(sys_reg::TKCW), DEFAULT_TKCW);
    assert_eq!(cpu.sys_reg(sys_reg::CHCW), 0);
    assert_eq!(cpu.sys_reg(sys_reg::ADTRE), 0);

    // Direct writes to r0 must be ignored.
    cpu.set_gpr(0, 0xDEAD_BEEF);
    assert_eq!(cpu.gpr(0), 0);

    // Instruction writes to r0 must leave r0 == 0 while still updating flags/r30.
    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    bus.put_insn16(&mut pc, enc_fmt2(0x10, 7, 0)); // mov 7, r0
    bus.put_insn16(&mut pc, enc_fmt1(0x01, 1, 0)); // add r1, r0 (0 + r1)
    bus.put_insn32(&mut pc, enc_fmt5_6(0x2F, 0, 0, 0x1234)); // movhi 0x1234, r0, r0
    bus.put_insn32(&mut pc, enc_fmt5_6(0x33, 0, 0, 0x2000)); // ld.w 0x2000[r0], r0
    bus.put_insn16(&mut pc, enc_fmt1(0x08, 1, 0)); // mul r1, r0 (0 * r1 -> r30=0, r0=0)
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::CVT_WS, 1, 0)); // cvt.ws r1, r0
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::REV, 1, 0)); // rev r1, r0
    bus.put_w32(0x2000, 0xCAFE_BABE);

    cpu.set_pc(0x1000);
    cpu.set_psw(0);
    cpu.set_gpr(1, 0x8000_0005);
    cpu.set_gpr(30, 0x5555_5555);
    for _ in 0..7 {
        cpu.step(&mut bus);
        assert_eq!(cpu.gpr(0), 0);
    }
    assert_eq!(cpu.gpr(30), 0);
}

#[test]
fn ldsr_and_stsr_system_registers() {
    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    // Try writing read-only PIR (6), TKCW (7), ECR (4) and writable EIPC (0), ADTRE (25), PSW (5).
    bus.put_insn16(&mut pc, enc_fmt2(0x1C, sys_reg::PIR, 1));
    bus.put_insn16(&mut pc, enc_fmt2(0x1C, sys_reg::TKCW, 1));
    bus.put_insn16(&mut pc, enc_fmt2(0x1C, sys_reg::ECR, 1));
    bus.put_insn16(&mut pc, enc_fmt2(0x1C, sys_reg::EIPC, 1));
    bus.put_insn16(&mut pc, enc_fmt2(0x1C, sys_reg::ADTRE, 1));
    bus.put_insn16(&mut pc, enc_fmt2(0x1C, sys_reg::PSW, 2));
    bus.put_insn16(&mut pc, enc_fmt2(0x1D, sys_reg::PIR, 3));
    bus.put_insn16(&mut pc, enc_fmt2(0x1D, sys_reg::TKCW, 4));
    bus.put_insn16(&mut pc, enc_fmt2(0x1D, sys_reg::EIPC, 5));
    bus.put_insn16(&mut pc, enc_fmt2(0x1D, sys_reg::ADTRE, 6));
    bus.put_insn16(&mut pc, enc_fmt2(0x1D, sys_reg::PSW, 7));

    let mut cpu = make_cpu_at(0x1000);
    cpu.set_gpr(1, 0x1234_5679); // odd address -> bit 0 masked for EIPC/ADTRE
    cpu.set_gpr(2, 0xFFFF_FFFF); // masked to VALID_MASK for PSW

    for _ in 0..11 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(3), DEFAULT_PIR);
    assert_eq!(cpu.gpr(4), DEFAULT_TKCW);
    assert_eq!(cpu.sys_reg(sys_reg::ECR), u32::from(ecode::RESET));
    assert_eq!(cpu.gpr(5), 0x1234_5678);
    assert_eq!(cpu.gpr(6), 0x1234_5678);
    assert_eq!(cpu.gpr(7), psw_bit::VALID_MASK);
}

// ============================================================================
// 2. Integer ALU, Shifts, Multiply, Divide & Immediate Instructions
// ============================================================================

#[test]
fn integer_alu_flags_and_shifts() {
    let mut bus = TestBus::new();
    let mut pc = 0x1000;

    // ADD overflow & carry
    bus.put_insn16(&mut pc, enc_fmt1(0x01, 2, 1)); // r1 = 0x7FFF_FFFF + 1 = 0x8000_0000 (S=1, OV=1, CY=0)
                                                   // SUB borrow
    bus.put_insn16(&mut pc, enc_fmt1(0x02, 4, 3)); // r3 = 3 - 5 = -2 (S=1, OV=0, CY=1)
                                                   // SHL by 0 clears CY
    bus.put_insn16(&mut pc, enc_fmt2(0x14, 0, 5)); // shl 0, r5 -> CY=0
                                                   // SHL by 1 shifts out MSB=1 -> CY=1
    bus.put_insn16(&mut pc, enc_fmt2(0x14, 1, 5)); // shl 1, r5 (0x8000_0001 -> 2, CY=1)
                                                   // SHR by 2 shifts out bit 1 (which is 1!) -> CY=1
    bus.put_insn16(&mut pc, enc_fmt2(0x15, 2, 5)); // shr 2, r5 (2 -> 0, Z=1, CY=1)
                                                   // SAR negative sign-extension & CY
    bus.put_insn16(&mut pc, enc_fmt2(0x17, 4, 6)); // sar 4, 0x8000_0008 -> 0xF800_0000, CY=1
                                                   // OR / AND / XOR / NOT preserve CY
    bus.put_insn16(&mut pc, enc_fmt1(0x0C, 8, 7)); // or r8, r7
    bus.put_insn16(&mut pc, enc_fmt1(0x0D, 9, 7)); // and r9, r7
    bus.put_insn16(&mut pc, enc_fmt1(0x0E, 10, 7)); // xor r10, r7
    bus.put_insn16(&mut pc, enc_fmt1(0x0F, 7, 11)); // not r7, r11

    let mut cpu = make_cpu_at(0x1000);
    cpu.set_gpr(1, 0x7FFF_FFFF);
    cpu.set_gpr(2, 1);
    cpu.set_gpr(3, 3);
    cpu.set_gpr(4, 5);
    cpu.set_gpr(5, 0x8000_0001);
    cpu.set_gpr(6, 0x8000_0008);
    cpu.set_gpr(7, 0x0F0F_0000);
    cpu.set_gpr(8, 0x00F0_00AA);
    cpu.set_gpr(9, 0xFFFF_000F);
    cpu.set_gpr(10, 0x0000_0005);

    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(1), 0x8000_0000);
    assert_eq!(cpu.psw() & 0xF, psw_bit::S | psw_bit::OV);

    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(3), (-2i32) as u32);
    assert_eq!(cpu.psw() & 0xF, psw_bit::S | psw_bit::CY);

    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(5), 0x8000_0001);
    assert_eq!(cpu.psw() & psw_bit::CY, 0);

    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(5), 2);
    assert_eq!(cpu.psw() & 0xF, psw_bit::CY);

    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(5), 0);
    assert_eq!(cpu.psw() & 0xF, psw_bit::Z | psw_bit::CY);

    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(6), 0xF800_0000);
    assert_eq!(cpu.psw() & 0xF, psw_bit::S | psw_bit::CY);

    cpu.step(&mut bus); // OR -> 0x0FFF_00AA, CY preserved = 1
    assert_eq!(cpu.gpr(7), 0x0FFF_00AA);
    assert_eq!(cpu.psw() & 0xF, psw_bit::CY);

    cpu.step(&mut bus); // AND -> 0x0FFF_000A, CY preserved = 1
    assert_eq!(cpu.gpr(7), 0x0FFF_000A);
    assert_eq!(cpu.psw() & 0xF, psw_bit::CY);

    cpu.step(&mut bus); // XOR -> 0x0FFF_000F, CY preserved = 1
    assert_eq!(cpu.gpr(7), 0x0FFF_000F);
    assert_eq!(cpu.psw() & 0xF, psw_bit::CY);

    cpu.step(&mut bus); // NOT -> 0xF000_FFF0, S=1, OV=0, CY preserved = 1
    assert_eq!(cpu.gpr(11), 0xF000_FFF0);
    assert_eq!(cpu.psw() & 0xF, psw_bit::S | psw_bit::CY);
}

#[test]
fn mul_mulu_div_divu_and_edge_cases() {
    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    bus.put_insn16(&mut pc, enc_fmt1(0x08, 2, 1)); // mul r2, r1 (-100000 * 50000 -> 64-bit signed, OV=1)
    bus.put_insn16(&mut pc, enc_fmt1(0x0A, 4, 3)); // mulu r4, r3 (0x10000 * 0x10000 -> hi=1, lo=0, Z=1, OV=1)
    bus.put_insn16(&mut pc, enc_fmt1(0x09, 6, 5)); // div r6, r5 (-17 / 5 -> q=-3, r=-2)
    bus.put_insn16(&mut pc, enc_fmt1(0x09, 8, 7)); // div r8, r7 (i32::MIN / -1 -> q=i32::MIN, r=0, OV=1)
    bus.put_insn16(&mut pc, enc_fmt1(0x0B, 10, 9)); // divu r10, r9 (100 / 7 -> q=14, r=2)
    bus.put_insn16(&mut pc, enc_fmt1(0x08, 11, 30)); // mul r11, r30 (reg2 == r30 gets lo!)
    bus.put_insn16(&mut pc, enc_fmt1(0x09, 0, 5)); // div r0, r5 -> zero divide trap!

    let mut cpu = make_cpu_at(0x1000);
    cpu.set_gpr(1, (-100_000i32) as u32);
    cpu.set_gpr(2, 50_000);
    cpu.set_gpr(3, 0x0001_0000);
    cpu.set_gpr(4, 0x0001_0000);
    cpu.set_gpr(5, (-17i32) as u32);
    cpu.set_gpr(6, 5);
    cpu.set_gpr(7, i32::MIN as u32);
    cpu.set_gpr(8, (-1i32) as u32);
    cpu.set_gpr(9, 100);
    cpu.set_gpr(10, 7);
    cpu.set_gpr(11, 3);

    cpu.step(&mut bus); // mul
    let expected: i64 = -100_000i64 * 50_000i64;
    assert_eq!(cpu.gpr(1), expected as u32);
    assert_eq!(cpu.gpr(30), (expected >> 32) as u32);
    assert_ne!(cpu.psw() & psw_bit::OV, 0);

    cpu.step(&mut bus); // mulu
    assert_eq!(cpu.gpr(3), 0);
    assert_eq!(cpu.gpr(30), 1);
    assert_eq!(
        cpu.psw() & (psw_bit::Z | psw_bit::OV),
        psw_bit::Z | psw_bit::OV
    );

    cpu.step(&mut bus); // div
    assert_eq!(cpu.gpr(5) as i32, -3);
    assert_eq!(cpu.gpr(30) as i32, -2);
    assert_eq!(
        cpu.psw() & (psw_bit::S | psw_bit::OV | psw_bit::Z),
        psw_bit::S
    );

    cpu.step(&mut bus); // div i32::MIN / -1
    assert_eq!(cpu.gpr(7), i32::MIN as u32);
    assert_eq!(cpu.gpr(30), 0);
    assert_eq!(
        cpu.psw() & (psw_bit::S | psw_bit::OV),
        psw_bit::S | psw_bit::OV
    );

    cpu.step(&mut bus); // divu
    assert_eq!(cpu.gpr(9), 14);
    assert_eq!(cpu.gpr(30), 2);
    assert_eq!(cpu.psw() & (psw_bit::Z | psw_bit::S | psw_bit::OV), 0);

    cpu.set_gpr(30, 0x0001_0005);
    cpu.step(&mut bus); // mul r11, r30 -> lo overwrites hi in r30
    assert_eq!(cpu.gpr(30), 0x0003_000F);

    let fault_pc = cpu.pc();
    cpu.step(&mut bus); // div by 0
    assert_eq!(cpu.pc(), vec_addr::ZERO_DIVIDE);
    assert_eq!(cpu.sys_reg(sys_reg::EIPC), fault_pc);
    assert_eq!(
        cpu.sys_reg(sys_reg::ECR) & 0xFFFF,
        u32::from(ecode::ZERO_DIVIDE)
    );
    assert_ne!(cpu.psw() & psw_bit::EP, 0);
    assert_ne!(cpu.psw() & psw_bit::ID, 0);
}

#[test]
fn format5_immediate_32bit_constant_and_flags() {
    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    // Build 0x1234_ABCD using MOVHI 0x1235, r0, r1; MOVEA -0x5433 (0xABCD), r1, r1 (flags untouched!)
    bus.put_insn32(&mut pc, enc_fmt5_6(0x2F, 0, 1, 0x1235));
    bus.put_insn32(&mut pc, enc_fmt5_6(0x28, 1, 1, 0xABCD));
    // ADDI sets flags
    bus.put_insn32(&mut pc, enc_fmt5_6(0x29, 0, 2, 0xFFFF)); // -1
                                                             // ORI / ANDI / XORI zero-extend imm16
    bus.put_insn32(&mut pc, enc_fmt5_6(0x2C, 0, 3, 0x8001));
    bus.put_insn32(&mut pc, enc_fmt5_6(0x2D, 3, 4, 0x00FF));
    bus.put_insn32(&mut pc, enc_fmt5_6(0x2E, 3, 5, 0xFFFF));

    let mut cpu = make_cpu_at(0x1000);
    cpu.set_psw(psw_bit::CY | psw_bit::OV);

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(1), 0x1234_ABCD);
    assert_eq!(cpu.psw(), psw_bit::CY | psw_bit::OV); // MOVHI & MOVEA preserve flags!

    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(2), 0xFFFF_FFFF);
    assert_eq!(cpu.psw() & 0xF, psw_bit::S);

    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(3), 0x0000_8001); // zero-extended, NOT sign-extended!
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(4), 0x0000_0001);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(5), 0x0000_7FFE);
}

// ============================================================================
// 3. All 16 Bcond Conditions, SETF, JMP, JR, JAL
// ============================================================================

#[test]
fn all_16_bcond_and_setf_conditions() {
    let mut bus = TestBus::new();

    for flags in 0u32..16 {
        let z = (flags & psw_bit::Z) != 0;
        let s = (flags & psw_bit::S) != 0;
        let ov = (flags & psw_bit::OV) != 0;
        let cy = (flags & psw_bit::CY) != 0;

        let expected: [bool; 16] = [
            ov,               // 0: BV
            cy,               // 1: BL
            z,                // 2: BE
            cy || z,          // 3: BNH
            s,                // 4: BN
            true,             // 5: BR
            s ^ ov,           // 6: BLT
            (s ^ ov) || z,    // 7: BLE
            !ov,              // 8: BNV
            !cy,              // 9: BNL
            !z,               // A: BNE
            !(cy || z),       // B: BH
            !s,               // C: BP
            false,            // D: NOP
            !(s ^ ov),        // E: BGE
            !((s ^ ov) || z), // F: BGT
        ];

        for (cond, &want) in expected.iter().enumerate() {
            let mut pc = 0x1000;
            bus.put_insn16(&mut pc, enc_fmt2(0x12, cond as u8, 1)); // setf cond, r1
            bus.put_insn16(&mut pc, enc_bcond(cond as u8, 0x20)); // bcond +0x20

            let mut cpu = make_cpu_at(0x1000);
            cpu.set_psw(flags);
            cpu.step(&mut bus);
            assert_eq!(
                cpu.gpr(1),
                u32::from(want),
                "SETF cond={cond} flags={flags:#x}"
            );

            let branch_pc = cpu.pc();
            let cyc = cpu.step(&mut bus);
            if want {
                assert_eq!(
                    cpu.pc(),
                    branch_pc + 0x20,
                    "Bcond taken cond={cond} flags={flags:#x}"
                );
                assert_eq!(cyc, 3);
            } else {
                assert_eq!(
                    cpu.pc(),
                    branch_pc + 2,
                    "Bcond not taken cond={cond} flags={flags:#x}"
                );
                assert_eq!(cyc, 1);
            }
        }
    }
}

#[test]
fn jmp_jr_jal_control_flow() {
    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    // JAL +0x100 -> r31 = 0x1004, pc = 0x1100
    bus.put_insn32(&mut pc, enc_fmt4(0x2B, 0x100));

    let mut target = 0x1100;
    // JR -0x40 -> pc = 0x10C0
    bus.put_insn32(&mut target, enc_fmt4(0x2A, -0x40));

    let mut target2 = 0x10C0;
    // JMP [r31] -> returns to 0x1004 (clears bit 0 even if odd!)
    bus.put_insn16(&mut target2, enc_fmt1(0x06, 31, 0));

    let mut cpu = make_cpu_at(0x1000);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x1100);
    assert_eq!(cpu.gpr(31), 0x1004);

    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x10C0);

    cpu.set_gpr(31, 0x1005); // odd bit must be masked off
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x1004);
}

// ============================================================================
// 4. Memory Load/Store, I/O, Alignment Masking, Wait States & CAXI
// ============================================================================

#[test]
fn load_store_in_out_alignment_and_caxi() {
    let mut bus = TestBus::new();
    bus.data_wait = 2;

    let mut pc = 0x1000;
    // Store word, halfword (unaligned addr -> & !1), byte with negative displacement
    bus.put_insn32(&mut pc, enc_fmt5_6(0x37, 1, 2, 0x0002)); // st.w r2, 2[r1] -> writes (r1+2)&!3
    bus.put_insn32(&mut pc, enc_fmt5_6(0x33, 1, 3, 0x0003)); // ld.w 3[r1], r3 -> reads (r1+3)&!3
    bus.put_insn32(&mut pc, enc_fmt5_6(0x30, 1, 4, 0x0000)); // ld.b 0[r1], r4 (sign-ext!)
    bus.put_insn32(&mut pc, enc_fmt5_6(0x38, 1, 5, 0x0000)); // in.b 0[r1], r5 (zero-ext!)
    bus.put_insn32(&mut pc, enc_fmt5_6(0x31, 1, 6, 0x0001)); // ld.h 1[r1], r6 (masked & !1, sign-ext!)
    bus.put_insn32(&mut pc, enc_fmt5_6(0x39, 1, 7, 0x0001)); // in.h 1[r1], r7 (masked & !1, zero-ext!)
    bus.put_insn32(&mut pc, enc_fmt5_6(0x3C, 1, 8, (-4i16) as u16)); // out.b r8, -4[r1]
    bus.put_insn32(&mut pc, enc_fmt5_6(0x3D, 1, 8, 0x0005)); // out.h r8, 5[r1] -> writes (r1+5)&!1 = r1+4
    bus.put_insn32(&mut pc, enc_fmt5_6(0x3F, 1, 8, 0x000A)); // out.w r8, 10[r1] -> writes r1+8
    bus.put_insn32(&mut pc, enc_fmt5_6(0x3B, 1, 9, 0x0008)); // in.w 8[r1], r9
                                                             // CAXI match & mismatch
    bus.put_insn32(&mut pc, enc_fmt5_6(0x3A, 1, 10, 0x0008)); // caxi 8[r1], r10 (match -> swaps r30)
    bus.put_insn32(&mut pc, enc_fmt5_6(0x3A, 1, 11, 0x0008)); // caxi 8[r1], r11 (mismatch -> keeps mem)

    let mut cpu = make_cpu_at(0x1000);
    cpu.set_gpr(1, 0x2000);
    cpu.set_gpr(2, 0x1234_89AB);
    cpu.set_gpr(8, 0xDEAD_BEEF);
    cpu.set_gpr(10, 0xDEAD_BEEF);
    cpu.set_gpr(11, 0x1111_1111);
    cpu.set_gpr(30, 0xCAFE_F00D);

    let c0 = cpu.step(&mut bus);
    assert_eq!(c0, 3); // 1 base + 2 wait
    assert_eq!(bus.get_w32(0x2000), 0x1234_89AB);

    cpu.step(&mut bus); // ld.w
    assert_eq!(cpu.gpr(3), 0x1234_89AB);

    cpu.step(&mut bus); // ld.b 0xAB -> sign extended
    assert_eq!(cpu.gpr(4), 0xFFFF_FFAB);

    cpu.step(&mut bus); // in.b 0xAB -> zero extended
    assert_eq!(cpu.gpr(5), 0x0000_00AB);

    cpu.step(&mut bus); // ld.h 0x89AB -> sign extended
    assert_eq!(cpu.gpr(6), 0xFFFF_89AB);

    cpu.step(&mut bus); // in.h 0x89AB -> zero extended
    assert_eq!(cpu.gpr(7), 0x0000_89AB);

    cpu.step(&mut bus); // out.b at 0x1FFC
    assert_eq!(bus.read_byte_raw(0x1FFC), 0xEF);

    cpu.step(&mut bus); // out.h at 0x2004
    assert_eq!(bus.read16(0x2004), 0xBEEF);

    cpu.step(&mut bus); // out.w at 0x2008
    assert_eq!(bus.get_w32(0x2008), 0xDEAD_BEEF);

    cpu.step(&mut bus); // in.w
    assert_eq!(cpu.gpr(9), 0xDEAD_BEEF);
    assert_eq!(bus.io_reads, 3);
    assert_eq!(bus.io_writes, 3);

    cpu.step(&mut bus); // caxi match
    assert_eq!(bus.get_w32(0x2008), 0xCAFE_F00D);
    assert_eq!(cpu.gpr(10), 0xDEAD_BEEF);
    assert_ne!(cpu.psw() & psw_bit::Z, 0);

    cpu.step(&mut bus); // caxi mismatch
    assert_eq!(bus.get_w32(0x2008), 0xCAFE_F00D);
    assert_eq!(cpu.gpr(11), 0xCAFE_F00D);
    assert_eq!(cpu.psw() & psw_bit::Z, 0);
}

// ============================================================================
// 5. ALL 12 Bitstring Instructions (Search, Transfer/Logic, Unaligned, Zero-Len, Resumable)
// ============================================================================

#[test]
fn all_4_bitstring_search_instructions() {
    let mut bus = TestBus::new();
    // 3 words of bit pattern at 0x3000:
    // word 0 (0x3000): 0x0000_0000 (all 0)
    // word 1 (0x3004): 0x0010_0008 (bits 3 and 20 are 1)
    // word 2 (0x3008): 0xFFFF_FFFE (bit 0 is 0, bits 1..31 are 1)
    bus.put_w32(0x3000, 0x0000_0000);
    bus.put_w32(0x3004, 0x0010_0008);
    bus.put_w32(0x3008, 0xFFFF_FFFE);

    let mut pc = 0x1000;
    bus.put_insn16(&mut pc, enc_bitstring(bs_subop::SCH1BSU)); // 1st search for 1 upward
    bus.put_insn16(&mut pc, enc_bitstring(bs_subop::SCH1BSU)); // 2nd consecutive search for 1 upward
    bus.put_insn16(&mut pc, enc_bitstring(bs_subop::SCH0BSU)); // search for 0 upward
    bus.put_insn16(&mut pc, enc_bitstring(bs_subop::SCH1BSD)); // search for 1 downward
    bus.put_insn16(&mut pc, enc_bitstring(bs_subop::SCH0BSD)); // search for 0 downward
    bus.put_insn16(&mut pc, enc_bitstring(bs_subop::SCH1BSU)); // zero-length search

    let mut cpu = make_cpu_at(0x1000);
    // Start at word 0 bit 5, length 70 -> bit 35 (word 1 bit 3) is 30 bits away!
    cpu.set_gpr(reg::R30, 0x3000);
    cpu.set_gpr(reg::R27, 5);
    cpu.set_gpr(reg::R28, 70);
    cpu.set_gpr(reg::R29, 0xDEAD_BEEF); // must be overwritten with skip count!

    // 1. SCH1BSU finds bit 3 of word 1 after skipping 27 (bits 5..31) + 3 (bits 0..2) = 30 bits.
    cpu.step(&mut bus);
    assert_eq!(cpu.psw() & psw_bit::Z, 0);
    assert_eq!(cpu.gpr(reg::R29), 30);
    assert_eq!(cpu.gpr(reg::R28), 70 - 31);
    assert_eq!(cpu.gpr(reg::R30), 0x3004);
    assert_eq!(cpu.gpr(reg::R27), 4); // bit immediately after found bit 3

    // 2. Second SCH1BSU immediately continues from word 1 bit 4 -> finds bit 20 (skips 16 bits!).
    cpu.step(&mut bus);
    assert_eq!(cpu.psw() & psw_bit::Z, 0);
    assert_eq!(cpu.gpr(reg::R29), 16);
    assert_eq!(cpu.gpr(reg::R28), 39 - 17);
    assert_eq!(cpu.gpr(reg::R30), 0x3004);
    assert_eq!(cpu.gpr(reg::R27), 21);

    // 3. SCH0BSU starting at word 2 bit 1 (all 1s for 31 bits!) -> NOT FOUND!
    cpu.set_gpr(reg::R30, 0x3008);
    cpu.set_gpr(reg::R27, 1);
    cpu.set_gpr(reg::R28, 31);
    cpu.step(&mut bus);
    assert_ne!(cpu.psw() & psw_bit::Z, 0); // Z=1 not found
    assert_eq!(cpu.gpr(reg::R29), 31);
    assert_eq!(cpu.gpr(reg::R28), 0);
    assert_eq!(cpu.gpr(reg::R30), 0x300C);
    assert_eq!(cpu.gpr(reg::R27), 0);

    // 4. SCH1BSD starting at word 2 bit 0 (0) moving downward across word boundary into word 1 bit 20!
    // Bit 0 of word 2 is 0 (1), bits 31..21 of word 1 are 0 (11) -> total 12 skipped, bit 20 is 1!
    cpu.set_gpr(reg::R30, 0x3008);
    cpu.set_gpr(reg::R27, 0);
    cpu.set_gpr(reg::R28, 40);
    cpu.step(&mut bus);
    assert_eq!(cpu.psw() & psw_bit::Z, 0);
    assert_eq!(cpu.gpr(reg::R29), 12);
    assert_eq!(cpu.gpr(reg::R28), 40 - 13);
    assert_eq!(cpu.gpr(reg::R30), 0x3004);
    assert_eq!(cpu.gpr(reg::R27), 19);

    // 5. SCH0BSD starting at word 2 bit 5 (bits 5..1 are 1, bit 0 is 0 -> 5 skipped!).
    cpu.set_gpr(reg::R30, 0x3008);
    cpu.set_gpr(reg::R27, 5);
    cpu.set_gpr(reg::R28, 10);
    cpu.step(&mut bus);
    assert_eq!(cpu.psw() & psw_bit::Z, 0);
    assert_eq!(cpu.gpr(reg::R29), 5);
    assert_eq!(cpu.gpr(reg::R28), 4);
    assert_eq!(cpu.gpr(reg::R30), 0x3004); // wrapped past bit 0 to previous word bit 31
    assert_eq!(cpu.gpr(reg::R27), 31);

    // 6. Zero-length search: sets Z=1, leaves r27..r30 untouched!
    cpu.set_psw(0);
    cpu.set_gpr(reg::R27, 11);
    cpu.set_gpr(reg::R28, 0);
    cpu.set_gpr(reg::R29, 0x1234);
    cpu.set_gpr(reg::R30, 0x3004);
    cpu.step(&mut bus);
    assert_ne!(cpu.psw() & psw_bit::Z, 0);
    assert_eq!(cpu.gpr(reg::R27), 11);
    assert_eq!(cpu.gpr(reg::R28), 0);
    assert_eq!(cpu.gpr(reg::R29), 0x1234);
    assert_eq!(cpu.gpr(reg::R30), 0x3004);
}

#[test]
fn all_8_bitstring_transfer_logical_ops_aligned_unaligned_and_zero_len() {
    type BitOp = (u8, fn(bool, bool) -> bool);
    let ops: &[BitOp] = &[
        (bs_subop::ORBSU, |d, s| d | s),
        (bs_subop::ANDBSU, |d, s| d & s),
        (bs_subop::XORBSU, |d, s| d ^ s),
        (bs_subop::MOVBSU, |_d, s| s),
        (bs_subop::ORNBSU, |d, s| d | !s),
        (bs_subop::ANDNBSU, |d, s| d & !s),
        (bs_subop::XORNBSU, |d, s| d ^ !s),
        (bs_subop::NOTBSU, |_d, s| !s),
    ];

    let cases: &[(u32, u32, u32)] = &[
        (0, 0, 64),  // word-aligned multi-word
        (5, 13, 73), // arbitrary unaligned crossing 3 words
        (31, 0, 1),  // single bit at word boundary
        (0, 31, 33), // crossing boundary on both ends
        (7, 19, 0),  // zero-length no-op
    ];

    for &(subop, bit_fn) in ops {
        for &(src_off, dst_off, len) in cases {
            let mut bus = TestBus::new();
            let src_base = 0x4000u32;
            let dst_base = 0x5000u32;
            let src_words = [0xA5A5_5A5A, 0x1234_5678, 0xF0E1_D2C3, 0x89AB_CDEF];
            let init_dst = [0x5555_AAAA, 0xDEAD_BEEF, 0x0F0F_F0F0, 0x1357_2468];

            for i in 0..4 {
                bus.put_w32(src_base + (i as u32) * 4, src_words[i]);
                bus.put_w32(dst_base + (i as u32) * 4, init_dst[i]);
            }

            let mut expected = init_dst;
            for b in 0..len {
                let s_idx = src_off + b;
                let d_idx = dst_off + b;
                let s_bit = ((src_words[(s_idx / 32) as usize] >> (s_idx % 32)) & 1) != 0;
                let d_word = &mut expected[(d_idx / 32) as usize];
                let d_bit = ((*d_word >> (d_idx % 32)) & 1) != 0;
                if bit_fn(d_bit, s_bit) {
                    *d_word |= 1u32 << (d_idx % 32);
                } else {
                    *d_word &= !(1u32 << (d_idx % 32));
                }
            }

            let mut pc = 0x1000;
            bus.put_insn16(&mut pc, enc_bitstring(subop));

            let mut cpu = make_cpu_at(0x1000);
            cpu.set_gpr(reg::R26, dst_off);
            cpu.set_gpr(reg::R27, src_off);
            cpu.set_gpr(reg::R28, len);
            cpu.set_gpr(reg::R29, dst_base);
            cpu.set_gpr(reg::R30, src_base);

            cpu.step(&mut bus);

            for (i, &want) in expected.iter().enumerate() {
                assert_eq!(
                    bus.get_w32(dst_base + (i as u32) * 4),
                    want,
                    "subop={subop:#x} src_off={src_off} dst_off={dst_off} len={len} word={i}"
                );
            }
            assert_eq!(cpu.gpr(reg::R28), 0);
            if len > 0 {
                assert_eq!(cpu.gpr(reg::R26), (dst_off + len) % 32);
                assert_eq!(cpu.gpr(reg::R27), (src_off + len) % 32);
                assert_eq!(cpu.gpr(reg::R29), dst_base + ((dst_off + len) / 32) * 4);
                assert_eq!(cpu.gpr(reg::R30), src_base + ((src_off + len) / 32) * 4);
            } else {
                assert_eq!(cpu.gpr(reg::R26), dst_off);
                assert_eq!(cpu.gpr(reg::R27), src_off);
            }
        }
    }
}

#[test]
fn bitstring_interruptible_and_resumable_via_reti() {
    // 1. Resumable SCH1BSU across an ISR: ISR runs an ALU op + RETI, SCH1BSU must keep r29 skip count!
    let mut bus = TestBus::new();
    bus.put_w32(0x3000, 0x0000_0000);
    bus.put_w32(0x3004, 0x0000_0000);
    bus.put_w32(0x3008, 0x0000_0040); // bit 6 of word 2 -> 64 + 6 = 70 bits skipped!
                                      // Trigger IRQ level 4 after word 0 is read!
    bus.irq_after_reads = Some((1, (4, irq_vector(4))));

    let mut pc = 0x1000;
    bus.put_insn16(&mut pc, enc_bitstring(bs_subop::SCH1BSU));
    bus.put_insn16(&mut pc, enc_fmt2(0x1A, 0, 0)); // halt

    // ISR at 0xFFFF_FE40: increment r10 (non-bitstring op!), then RETI.
    let mut isr = irq_vector(4);
    bus.put_insn16(&mut isr, enc_fmt2(0x11, 1, 10)); // add 1, r10
    bus.put_insn16(&mut isr, enc_fmt2(0x19, 0, 0)); // reti

    let mut cpu = make_cpu_at(0x1000);
    cpu.set_gpr(reg::R30, 0x3000);
    cpu.set_gpr(reg::R27, 0);
    cpu.set_gpr(reg::R28, 96);

    // Step 1: pauses mid-SCH1BSU after word 0 (PC stays 0x1000, r29=32, r28=64).
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x1000);
    assert_eq!(cpu.gpr(reg::R29), 32);
    assert_eq!(cpu.gpr(reg::R28), 64);

    // Step 2: delivers IRQ 4 (EIPC = 0x1000).
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), irq_vector(4));
    assert_eq!(cpu.sys_reg(sys_reg::EIPC), 0x1000);

    // Step 3-4: ISR executes `add 1, r10` and `reti` back to 0x1000.
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x1000);
    assert_eq!(cpu.gpr(10), 1);

    // Step 5: SCH1BSU resumes cleanly and finishes with total skipped = 70!
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x1002);
    assert_eq!(cpu.psw() & psw_bit::Z, 0);
    assert_eq!(cpu.gpr(reg::R29), 70);
    assert_eq!(cpu.gpr(reg::R28), 96 - 71);
    assert_eq!(cpu.gpr(reg::R30), 0x3008);
    assert_eq!(cpu.gpr(reg::R27), 7);
}

// ============================================================================
// 6. ALL 8 IEEE-754 Single-Precision FPU Ops & Edge Cases
// ============================================================================

#[test]
fn fpu_arithmetic_matches_ieee754_single_precision() {
    let vals: &[f32] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.5,
        -3.75,
        0.125,
        1e-20,
        1e20,
        core::f32::consts::PI,
        f32::from_bits(0x3F80_0001), // 1 + 2^-23
        f32::from_bits(0x3300_0000), // 2^-25 (exact half-ULP of 1.0!)
        f32::from_bits(0x3300_0001), // 2^-25 + 2^-48
        123_456.78,
        -0.000_976_562_5,
    ];

    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::ADDF_S, 2, 1));
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::SUBF_S, 2, 3));
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::MULF_S, 2, 4));
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::DIVF_S, 2, 5));

    for &a in vals {
        for &b in vals {
            // ADDF.S (at 0x1000)
            {
                let mut cpu = make_cpu_at(0x1000);
                cpu.set_gpr(1, a.to_bits());
                cpu.set_gpr(2, b.to_bits());
                cpu.step(&mut bus);
                let want = a + b;
                if want.is_infinite() {
                    assert_eq!(cpu.pc(), vec_addr::FPU_EXCEPTION, "ADDF.S FOV {a} + {b}");
                    assert_ne!(cpu.psw() & psw_bit::FOV, 0);
                } else if want.is_subnormal() {
                    assert_eq!(cpu.gpr(1) & 0x7FFF_FFFF, 0);
                    assert_ne!(cpu.psw() & psw_bit::FUD, 0);
                } else {
                    assert_eq!(cpu.gpr(1), want.to_bits(), "ADDF.S {a} + {b}");
                }
            }

            // SUBF.S (at 0x1004)
            {
                let mut cpu = make_cpu_at(0x1004);
                cpu.set_gpr(3, a.to_bits());
                cpu.set_gpr(2, b.to_bits());
                cpu.step(&mut bus);
                let want = a - b;
                if want.is_infinite() {
                    assert_eq!(cpu.pc(), vec_addr::FPU_EXCEPTION, "SUBF.S FOV {a} - {b}");
                    assert_ne!(cpu.psw() & psw_bit::FOV, 0);
                } else if want.is_subnormal() {
                    assert_eq!(cpu.gpr(3) & 0x7FFF_FFFF, 0);
                    assert_ne!(cpu.psw() & psw_bit::FUD, 0);
                } else {
                    assert_eq!(cpu.gpr(3), want.to_bits(), "SUBF.S {a} - {b}");
                }
            }

            // MULF.S (at 0x1008)
            {
                let mut cpu = make_cpu_at(0x1008);
                cpu.set_gpr(4, a.to_bits());
                cpu.set_gpr(2, b.to_bits());
                cpu.step(&mut bus);
                let want = a * b;
                if want.is_infinite() {
                    assert_eq!(cpu.pc(), vec_addr::FPU_EXCEPTION, "MULF.S FOV {a} * {b}");
                    assert_ne!(cpu.psw() & psw_bit::FOV, 0);
                } else if want.is_subnormal() || (want == 0.0 && a != 0.0 && b != 0.0) {
                    assert_eq!(cpu.gpr(4) & 0x7FFF_FFFF, 0);
                    assert_ne!(cpu.psw() & psw_bit::FUD, 0);
                } else {
                    assert_eq!(cpu.gpr(4), want.to_bits(), "MULF.S {a} * {b}");
                }
            }

            // DIVF.S (at 0x100C, skip divide by 0 -> tested separately for FZD/FIV)
            if b != 0.0 {
                let mut cpu = make_cpu_at(0x100C);
                cpu.set_gpr(5, a.to_bits());
                cpu.set_gpr(2, b.to_bits());
                cpu.step(&mut bus);
                let want = a / b;
                if want.is_infinite() {
                    assert_eq!(cpu.pc(), vec_addr::FPU_EXCEPTION, "DIVF.S FOV {a} / {b}");
                    assert_ne!(cpu.psw() & psw_bit::FOV, 0);
                } else if want.is_subnormal() || (want == 0.0 && a != 0.0) {
                    assert_eq!(cpu.gpr(5) & 0x7FFF_FFFF, 0);
                    assert_ne!(cpu.psw() & psw_bit::FUD, 0);
                } else {
                    assert_eq!(cpu.gpr(5), want.to_bits(), "DIVF.S {a} / {b}");
                }
            }
        }
    }
}

#[test]
fn fpu_conversions_rounding_cmp_and_exception_flags() {
    let mut bus = TestBus::new();

    // Test CVT.SW (round-to-nearest-even) vs TRNC.SW (truncate) and CY preservation.
    let conv_cases: &[(f32, i32, i32, bool)] = &[
        (0.0, 0, 0, false),
        (-0.0, 0, 0, false),
        (0.5, 0, 0, true), // tie to even -> 0
        (1.5, 2, 1, true), // tie to even -> 2
        (2.5, 2, 2, true), // tie to even -> 2
        (3.5, 4, 3, true), // tie to even -> 4
        (-2.5, -2, -2, true),
        (-3.5, -4, -3, true),
        (42.0, 42, 42, false),
        (-2_147_483_648.0, i32::MIN, i32::MIN, false),
        (0.25, 0, 0, true),
    ];

    for &(val, want_rne, want_trnc, want_fpr) in conv_cases {
        let mut pc = 0x1000;
        bus.put_insn32(&mut pc, enc_fmt7(ext_subop::CVT_SW, 1, 2));
        bus.put_insn32(&mut pc, enc_fmt7(ext_subop::TRNC_SW, 1, 3));

        let mut cpu = make_cpu_at(0x1000);
        cpu.set_psw(psw_bit::CY); // CY must be preserved!
        cpu.set_gpr(1, val.to_bits());

        cpu.step(&mut bus);
        assert_eq!(cpu.gpr(2) as i32, want_rne, "CVT.SW {val}");
        assert_ne!(cpu.psw() & psw_bit::CY, 0);
        assert_eq!(
            (cpu.psw() & psw_bit::FPR) != 0,
            want_fpr,
            "CVT.SW FPR {val}"
        );

        cpu.set_psw(psw_bit::CY);
        cpu.step(&mut bus);
        assert_eq!(cpu.gpr(3) as i32, want_trnc, "TRNC.SW {val}");
        assert_ne!(cpu.psw() & psw_bit::CY, 0);
        assert_eq!(
            (cpu.psw() & psw_bit::FPR) != 0,
            want_fpr,
            "TRNC.SW FPR {val}"
        );
    }

    // Test CVT.WS exact vs precision degradation (FPR).
    let mut pc = 0x1000;
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::CVT_WS, 1, 2));
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::CVT_WS, 3, 4));
    let mut cpu = make_cpu_at(0x1000);
    cpu.set_gpr(1, 0x0100_0000); // exact 2^24
    cpu.set_gpr(3, 0x0100_0001); // 25-bit int -> rounds to 2^24 with FPR!
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(2), (16_777_216.0f32).to_bits());
    assert_eq!(cpu.psw() & psw_bit::FPR, 0);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(4), (16_777_216.0f32).to_bits());
    assert_ne!(cpu.psw() & psw_bit::FPR, 0);

    // Test CMPF.S: +0.0 == -0.0, -Inf < +Inf, 1.0 < 2.0, 2.0 > 1.0.
    let cmp_cases: &[(f32, f32, u32)] = &[
        (0.0, -0.0, psw_bit::Z),
        (1.0, 2.0, psw_bit::S | psw_bit::CY),
        (2.0, 1.0, 0),
        (f32::NEG_INFINITY, f32::INFINITY, psw_bit::S | psw_bit::CY),
        (f32::INFINITY, f32::INFINITY, psw_bit::Z),
    ];
    for &(a, b, want_flags) in cmp_cases {
        let mut p = 0x1000;
        bus.put_insn32(&mut p, enc_fmt7(ext_subop::CMPF_S, 1, 2)); // compares r2 vs r1
        let mut c = make_cpu_at(0x1000);
        c.set_gpr(2, a.to_bits());
        c.set_gpr(1, b.to_bits());
        c.step(&mut bus);
        assert_eq!(c.psw() & 0xF, want_flags, "CMPF.S {a} vs {b}");
    }

    // Test Underflow (FUD + FPR, no trap, flushes to signed zero).
    let mut p = 0x1000;
    bus.put_insn32(&mut p, enc_fmt7(ext_subop::MULF_S, 1, 2));
    let mut c = make_cpu_at(0x1000);
    c.set_gpr(2, 0x0080_0000); // smallest positive normal 2^-126
    c.set_gpr(1, (-0.5f32).to_bits());
    c.step(&mut bus);
    assert_eq!(c.pc(), 0x1004); // no trap!
    assert_eq!(c.gpr(2), 0x8000_0000); // -0.0
    assert_eq!(
        c.psw() & (psw_bit::FUD | psw_bit::FPR | psw_bit::Z),
        psw_bit::FUD | psw_bit::FPR | psw_bit::Z
    );

    // Test FPU trapping exceptions: FRO (NaN & subnormal), FZD (1/0), FOV (overflow), FIV (0/0 & Inf-Inf & CVT.SW overflow).
    type FpuTrapCase = ((u16, u16), u32, u32, u16, u32);
    let trap_cases: &[FpuTrapCase] = &[
        (
            enc_fmt7(ext_subop::ADDF_S, 1, 2),
            0x7FC0_0000,
            1.0f32.to_bits(),
            ecode::FPU_FRO,
            psw_bit::FRO,
        ), // qNaN
        (
            enc_fmt7(ext_subop::ADDF_S, 1, 2),
            0x0000_0001,
            1.0f32.to_bits(),
            ecode::FPU_FRO,
            psw_bit::FRO,
        ), // subnormal
        (
            enc_fmt7(ext_subop::DIVF_S, 1, 2),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            ecode::FPU_FZD,
            psw_bit::FZD,
        ), // 1.0 / 0.0
        (
            enc_fmt7(ext_subop::DIVF_S, 1, 2),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            ecode::FPU_FIV,
            psw_bit::FIV,
        ), // 0.0 / 0.0
        (
            enc_fmt7(ext_subop::MULF_S, 1, 2),
            1e30f32.to_bits(),
            1e30f32.to_bits(),
            ecode::FPU_FOV,
            psw_bit::FOV,
        ), // overflow
        (
            enc_fmt7(ext_subop::SUBF_S, 1, 2),
            f32::INFINITY.to_bits(),
            f32::INFINITY.to_bits(),
            ecode::FPU_FIV,
            psw_bit::FIV,
        ), // Inf - Inf
        (
            enc_fmt7(ext_subop::CVT_SW, 1, 2),
            (2_147_483_648.0f32).to_bits(),
            0,
            ecode::FPU_FIV,
            psw_bit::FIV,
        ), // +2^31 > i32::MAX
    ];
    for &(insn, r1, r2, want_ecode, want_flag) in trap_cases {
        let mut p = 0x1000;
        bus.put_insn32(&mut p, insn);
        let mut c = make_cpu_at(0x1000);
        c.set_gpr(1, r1);
        c.set_gpr(2, r2);
        c.step(&mut bus);
        assert_eq!(c.pc(), vec_addr::FPU_EXCEPTION);
        assert_eq!(c.sys_reg(sys_reg::EIPC), 0x1000);
        assert_eq!(c.sys_reg(sys_reg::ECR) & 0xFFFF, u32::from(want_ecode));
        assert_ne!(c.psw() & want_flag, 0);
        assert_eq!(c.gpr(2), r2); // destination untouched on trapping abort
    }
}

// ============================================================================
// 7. ALL 4 Nintendo Virtual Boy Extended Opcodes (XB, XH, REV, MPYHW)
// ============================================================================

#[test]
fn nintendo_vb_extended_opcodes() {
    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::XB, 0, 1));
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::XH, 0, 2));
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::REV, 3, 4));
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::MPYHW, 5, 6));
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::MPYHW, 7, 8));

    let mut cpu = make_cpu_at(0x1000);
    cpu.set_psw(psw_bit::Z | psw_bit::CY);
    cpu.set_gpr(1, 0x1234_5678);
    cpu.set_gpr(2, 0x1234_5678);
    cpu.set_gpr(3, 0x8000_000F);
    cpu.set_gpr(5, (-300i32) as u32);
    cpu.set_gpr(6, 1234);
    cpu.set_gpr(7, 0x0001_0000); // 17-bit signed = -65536
    cpu.set_gpr(8, 3);
    cpu.set_gpr(30, 0xAAAA_BBBB);

    for _ in 0..5 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(1), 0x1234_7856); // XB swaps low 2 bytes only
    assert_eq!(cpu.gpr(2), 0x5678_1234); // XH swaps halfwords
    assert_eq!(cpu.gpr(4), 0xF000_0001); // REV bit-reverses 32 bits
    assert_eq!(cpu.gpr(6) as i32, -370_200); // MPYHW signed 16x16->32
    assert_eq!(cpu.gpr(8) as i32, -196_608); // MPYHW hardware 17-bit sign-extension
    assert_eq!(cpu.gpr(30), 0xAAAA_BBBB); // MPYHW does not touch r30
    assert_eq!(cpu.psw(), psw_bit::Z | psw_bit::CY); // None of the 4 touch PSW flags
}

// ============================================================================
// 8. 1 KiB Hardware Instruction Cache (CHCW)
// ============================================================================

#[test]
fn icache_chcw_enable_hit_miss_clear_and_dump_restore() {
    let mut bus = TestBus::new();
    bus.fetch_wait = 4;

    // Tiny loop at 0x1000: add 1, r1; cmp 3, r1; blt -4 (loops 3 times)
    let mut pc = 0x1000;
    bus.put_insn16(&mut pc, enc_fmt2(0x11, 1, 1)); // 0x1000: add 1, r1
    bus.put_insn16(&mut pc, enc_fmt2(0x13, 3, 1)); // 0x1002: cmp 3, r1
    bus.put_insn16(&mut pc, enc_bcond(0x6, -4)); // 0x1004: blt 0x1000

    // Run once with I-Cache disabled (ICE = 0): every halfword fetch pays fetch_wait=4!
    let mut cpu_uncached = make_cpu_at(0x1000);
    for _ in 0..9 {
        cpu_uncached.step(&mut bus);
    }
    assert_eq!(cpu_uncached.gpr(1), 3);

    // Run with I-Cache enabled (ICE = 1): only 2 subblock misses (0x1000 & 0x1004), rest are hits!
    let mut cpu_cached = make_cpu_at(0x1000);
    cpu_cached.set_sys_reg(sys_reg::CHCW, chcw_bit::ICC | chcw_bit::ICE);
    assert_eq!(cpu_cached.sys_reg(sys_reg::CHCW), chcw_bit::ICE);
    for _ in 0..9 {
        cpu_cached.step(&mut bus);
    }
    assert_eq!(cpu_cached.gpr(1), 3);
    assert_eq!(cpu_cached.icache().misses(), 2); // 0x1000 (subblock 0) and 0x1004 (subblock 1)
    assert_eq!(cpu_cached.icache().hits(), 7);
    assert!(cpu_cached.cycles() < cpu_uncached.cycles());

    // Overwrite 0x1000 in RAM WITHOUT clearing I-Cache -> CPU still executes stale cached `add 1, r1`!
    bus.put_h16(0x1000, enc_fmt2(0x11, 5, 1)); // add 5, r1 in RAM
    cpu_cached.set_pc(0x1000);
    cpu_cached.step(&mut bus);
    assert_eq!(cpu_cached.gpr(1), 4); // stale +1 from I-Cache!

    // Selective clear of entry 0 (`CEN = 0`, `CEC = 1`) -> now fetches fresh `add 5, r1`!
    cpu_cached.set_sys_reg(
        sys_reg::CHCW,
        (1 << chcw_bit::CEC_SHIFT) | chcw_bit::ICC | chcw_bit::ICE,
    );
    cpu_cached.set_pc(0x1000);
    cpu_cached.step(&mut bus);
    assert_eq!(cpu_cached.gpr(1), 9); // fresh +5 from RAM!

    // Test ICD (dump entry 0 -> SR29/30/31) and ICR (restore to entry 1).
    cpu_cached.set_sys_reg(sys_reg::CHCW, chcw_bit::ICD | chcw_bit::ICE);
    let d0 = cpu_cached.sys_reg(sys_reg::SR29);
    let sr31 = cpu_cached.sys_reg(sys_reg::SR31);
    assert_ne!(sr31 & 1, 0);
    assert_eq!(d0 as u16, enc_fmt2(0x11, 5, 1));
    cpu_cached.set_sys_reg(
        sys_reg::CHCW,
        (1 << chcw_bit::CEN_SHIFT) | chcw_bit::ICR | chcw_bit::ICE,
    );
    assert_eq!(cpu_cached.icache().entries()[1].data[0], d0);
}

// ============================================================================
// 9. Exceptions, IRQ Priority, Duplexed Exceptions, NMI, TRAP, ADTRE, HALT, RETI
// ============================================================================

#[test]
fn irq_priority_masking_and_reti() {
    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    bus.put_insn16(&mut pc, enc_bcond(0xD, 0)); // nop
    bus.put_insn16(&mut pc, enc_fmt2(0x16, 0, 0)); // cli
    bus.put_insn16(&mut pc, enc_bcond(0xD, 0)); // nop

    let mut isr = irq_vector(4);
    bus.put_insn16(&mut isr, enc_fmt2(0x10, 9, 12)); // mov 9, r12
    bus.put_insn16(&mut isr, enc_fmt2(0x19, 0, 0)); // reti

    let mut cpu = make_cpu_at(0x1000);
    // Masked by PSW.ID = 1
    cpu.set_psw(psw_bit::ID);
    bus.irq = Some((4, irq_vector(4)));
    cpu.step(&mut bus); // executes nop, does not take IRQ
    assert_eq!(cpu.pc(), 0x1002);

    // Masked by PSW.I3..I0 = 5 (> level 4) even after CLI!
    cpu.set_psw((5 << psw_bit::IMASK_SHIFT) | psw_bit::ID);
    cpu.step(&mut bus); // executes cli -> ID=0, imask=5
    assert_eq!(cpu.pc(), 0x1004);
    cpu.step(&mut bus); // level 4 < imask 5 -> still masked!
    assert_eq!(cpu.pc(), 0x1006);

    // Lower imask to 4 (level 4 >= 4 -> ACCEPTED!)
    cpu.set_psw(4 << psw_bit::IMASK_SHIFT);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), irq_vector(4));
    assert_eq!(cpu.sys_reg(sys_reg::EIPC), 0x1006);
    assert_eq!(cpu.sys_reg(sys_reg::ECR) & 0xFFFF, u32::from(irq_ecode(4)));
    // Hardware raises I3..I0 to level+1 = 5 and sets ID=1, EP=0
    assert_eq!(cpu.state().int_mask_level(), 5);
    assert_ne!(cpu.psw() & psw_bit::ID, 0);
    assert_eq!(cpu.psw() & psw_bit::EP, 0);

    // Execute ISR & RETI -> returns cleanly to 0x1006 with original imask=4, ID=0
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(12), 9);
    assert_eq!(cpu.pc(), 0x1006);
    assert_eq!(cpu.psw(), 4 << psw_bit::IMASK_SHIFT);
}

#[test]
fn trap_duplexed_exception_nmi_invalid_opcode_adtre_and_halt() {
    let mut bus = TestBus::new();

    // TRAP 5 (low) -> inside handler execute TRAP 20 (high -> duplexed!) -> inner RETI -> outer RETI.
    let mut pc = 0x1000;
    bus.put_insn16(&mut pc, enc_fmt2(0x18, 5, 0)); // 0x1000: trap 5
    bus.put_insn16(&mut pc, enc_fmt2(0x10, 1, 20)); // 0x1002: mov 1, r20

    let mut tlow = vec_addr::TRAP_LOW;
    bus.put_insn16(&mut tlow, enc_fmt2(0x18, 20, 0)); // trap 20 while EP=1 -> duplexed to 0xFFFF_FFD0!
    bus.put_insn16(&mut tlow, enc_fmt2(0x19, 0, 0)); // outer reti

    let mut dup = vec_addr::DUPLEXED_EXCEPTION;
    bus.put_insn16(&mut dup, enc_fmt2(0x10, 7, 21)); // mov 7, r21
    bus.put_insn16(&mut dup, enc_fmt2(0x19, 0, 0)); // inner reti (pops FEPC/FEPSW)

    let mut cpu = make_cpu_at(0x1000);
    cpu.step(&mut bus); // trap 5
    assert_eq!(cpu.pc(), vec_addr::TRAP_LOW);
    assert_eq!(cpu.sys_reg(sys_reg::EIPC), 0x1002);
    assert_eq!(
        cpu.sys_reg(sys_reg::ECR) & 0xFFFF,
        u32::from(ecode::TRAP_LOW_BASE | 5)
    );

    cpu.step(&mut bus); // trap 20 while EP=1 -> duplexed!
    assert_eq!(cpu.pc(), vec_addr::DUPLEXED_EXCEPTION);
    assert_eq!(cpu.sys_reg(sys_reg::FEPC), vec_addr::TRAP_LOW + 2);
    assert_eq!(
        cpu.sys_reg(sys_reg::ECR) >> 16,
        u32::from(ecode::TRAP_HIGH_BASE | 4)
    );
    assert_ne!(cpu.psw() & psw_bit::NP, 0);

    cpu.step(&mut bus); // mov 7, r21
    cpu.step(&mut bus); // inner reti -> returns to TRAP_LOW + 2 with NP=0, EP=1
    assert_eq!(cpu.pc(), vec_addr::TRAP_LOW + 2);
    assert_eq!(cpu.psw() & psw_bit::NP, 0);
    assert_ne!(cpu.psw() & psw_bit::EP, 0);

    cpu.step(&mut bus); // outer reti -> returns to 0x1002 with EP=0
    assert_eq!(cpu.pc(), 0x1002);
    assert_eq!(cpu.psw() & psw_bit::EP, 0);

    cpu.step(&mut bus); // mov 1, r20
    assert_eq!(cpu.gpr(20), 1);
    assert_eq!(cpu.gpr(21), 7);

    // Invalid opcodes (0x1B, 0x32, 0x36, bad 0x1F subop 0x05, bad 0x3E subop 0x1F)
    for &(hw0, hw1) in &[
        (enc_fmt2(0x1B, 0, 0), 0),
        (enc_fmt1(0x32, 0, 0), 0),
        (enc_fmt1(0x36, 0, 0), 0),
        (enc_bitstring(0x05), 0),
        (enc_fmt7(0x1F, 1, 2).0, enc_fmt7(0x1F, 1, 2).1),
    ] {
        let mut c = make_cpu_at(0x2000);
        bus.put_h16(0x2000, hw0);
        bus.put_h16(0x2002, hw1);
        c.step(&mut bus);
        assert_eq!(c.pc(), vec_addr::INVALID_OPCODE);
        assert_eq!(c.sys_reg(sys_reg::EIPC), 0x2000);
        assert_eq!(
            c.sys_reg(sys_reg::ECR) & 0xFFFF,
            u32::from(ecode::INVALID_OPCODE)
        );
    }

    // ADTRE + PSW.AE address trap
    let mut p = 0x2100;
    bus.put_insn16(&mut p, enc_fmt2(0x10, 4, 1)); // 0x2100: mov 4, r1 (ADTRE matches!)
    bus.put_insn16(&mut p, enc_fmt2(0x10, 5, 2)); // 0x2102: mov 5, r2
    let mut at = vec_addr::ADDRESS_TRAP;
    bus.put_insn16(&mut at, enc_fmt2(0x19, 0, 0)); // reti
    let mut c = make_cpu_at(0x2100);
    c.set_sys_reg(sys_reg::ADTRE, 0x2100);
    c.set_psw(psw_bit::AE);
    c.step(&mut bus);
    assert_eq!(c.gpr(1), 4);
    assert_eq!(c.pc(), vec_addr::ADDRESS_TRAP);
    assert_eq!(c.sys_reg(sys_reg::EIPC), 0x2102);
    assert_eq!(
        c.sys_reg(sys_reg::ECR) & 0xFFFF,
        u32::from(ecode::ADDRESS_TRAP)
    );
    c.step(&mut bus); // reti -> resumes at 0x2102 without re-trapping!
    c.step(&mut bus);
    assert_eq!(c.gpr(2), 5);

    // HALT + wake on IRQ & NMI
    let mut p = 0x2200;
    bus.put_insn16(&mut p, enc_fmt2(0x1A, 0, 0)); // halt
    let mut c = make_cpu_at(0x2200);
    bus.idle_count = 0;
    bus.irq_after_idle = Some((3, (0, irq_vector(0))));
    c.step(&mut bus); // enters halt
    assert!(c.halted());
    for _ in 0..3 {
        c.step(&mut bus); // idles 3 cycles, triggering IRQ 0 on cycle 3
    }
    assert_eq!(bus.idle_count, 3);
    c.step(&mut bus); // wakes & dispatches IRQ 0
    assert!(!c.halted());
    assert_eq!(c.pc(), irq_vector(0));

    // NMI preempts ID=1 and EP=1, but is masked when NP=1
    let mut c = make_cpu_at(0x2200);
    c.set_psw(psw_bit::ID | psw_bit::EP);
    bus.nmi = true;
    c.step(&mut bus);
    assert_eq!(c.pc(), vec_addr::NMI);
    assert_eq!(c.sys_reg(sys_reg::FEPC), 0x2200);
    assert_ne!(c.psw() & psw_bit::NP, 0);
    assert_eq!(bus.acked_nmis, 1);
}

// ============================================================================
// 10. Stage 1 V810BlockCache 100% Parity vs Single-Step V810Interpreter
// ============================================================================

#[test]
fn stage1_block_cache_exact_parity_with_interpreter() {
    fn build_workload_bus() -> TestBus {
        let mut bus = TestBus::new();
        bus.data_wait = 1;
        bus.fetch_wait = 2;

        // Data for bitstrings and loads at 0x4000 / 0x5000.
        bus.put_w32(0x4000, 0xA5A5_1234);
        bus.put_w32(0x4004, 0xDEAD_BEEF);
        bus.put_w32(0x5000, 0x0F0F_0F0F);
        bus.put_w32(0x5004, 0x3333_CCCC);

        // MMIO write to 0x6000 triggers IRQ level 2!
        bus.trigger_write_addr = Some(0x6000);
        bus.trigger_irq = Some((2, irq_vector(2)));

        // ISR for IRQ 2: increment r20, RETI.
        let mut isr = irq_vector(2);
        bus.put_insn16(&mut isr, enc_fmt2(0x11, 1, 20));
        bus.put_insn16(&mut isr, enc_fmt2(0x19, 0, 0));

        // Program starting at 0x1000:
        // 1. Enable 1 KiB I-Cache (`CHCW = ICC | ICE = 3`).
        let mut pc = 0x1000;
        bus.put_insn16(&mut pc, enc_fmt2(0x10, 3, 1)); // mov 3, r1
        bus.put_insn16(&mut pc, enc_fmt2(0x1C, sys_reg::CHCW, 1)); // ldsr r1, chcw

        // 2. Hot arithmetic + FPU + VB extended loop (10 iterations) -> exercises block cache hits & I-cache fast path!
        bus.put_insn16(&mut pc, enc_fmt2(0x10, 10, 2)); // mov 10, r2 (counter)
        bus.put_insn16(&mut pc, enc_fmt2(0x10, 0, 3)); // mov 0, r3 (sum)
        bus.put_insn16(&mut pc, enc_fmt2(0x10, 1, 4)); // mov 1, r4
        bus.put_insn32(&mut pc, enc_fmt7(ext_subop::CVT_WS, 4, 5)); // r5 = 1.0f
        let loop_pc = pc;
        bus.put_insn16(&mut pc, enc_fmt1(0x01, 2, 3)); // add r2, r3
        bus.put_insn32(&mut pc, enc_fmt7(ext_subop::CVT_WS, 2, 6)); // r6 = f32(r2)
        bus.put_insn32(&mut pc, enc_fmt7(ext_subop::ADDF_S, 6, 5)); // r5 += r6
        bus.put_insn32(&mut pc, enc_fmt7(ext_subop::MPYHW, 2, 4)); // r4 *= r2
        bus.put_insn32(&mut pc, enc_fmt7(ext_subop::XB, 0, 3)); // xb r3
        bus.put_insn32(&mut pc, enc_fmt7(ext_subop::XB, 0, 3)); // xb r3 (restore)
        bus.put_insn16(&mut pc, enc_fmt2(0x11, 0x1F, 2)); // add -1, r2
        let disp = (loop_pc as i32 - pc as i32) as i16;
        bus.put_insn16(&mut pc, enc_bcond(0xA, disp)); // bne loop_pc

        // 3. Bitstring XORBSU unaligned copy.
        bus.put_insn32(&mut pc, enc_fmt5_6(0x28, 0, reg::R30 as u8, 0x4000));
        bus.put_insn32(&mut pc, enc_fmt5_6(0x28, 0, reg::R29 as u8, 0x5000));
        bus.put_insn16(&mut pc, enc_fmt2(0x10, 3, reg::R27 as u8));
        bus.put_insn16(&mut pc, enc_fmt2(0x10, 7, reg::R26 as u8));
        bus.put_insn32(&mut pc, enc_fmt5_6(0x28, 0, reg::R28 as u8, 45));
        bus.put_insn16(&mut pc, enc_bitstring(bs_subop::XORBSU));

        // 4. Trigger MMIO IRQ via ST.W to 0x6000!
        bus.put_insn32(&mut pc, enc_fmt5_6(0x37, 0, 3, 0x6000));

        // 5. Self-modifying code on the SAME page (with I-Cache disabled first so new bytes execute!).
        bus.put_insn16(&mut pc, enc_fmt2(0x1C, sys_reg::CHCW, 0)); // disable I-Cache
        bus.put_insn32(&mut pc, enc_fmt5_6(0x28, 0, 10, enc_fmt2(0x10, 15, 11))); // mov 15, r11 opcode
        let smc_target = pc + 4;
        bus.put_insn32(&mut pc, enc_fmt5_6(0x35, 0, 10, smc_target as u16)); // st.h r10, smc_target[r0]
        bus.put_insn16(&mut pc, enc_fmt2(0x10, 1, 11)); // overwritten to `mov 15, r11`!

        // 6. Jump to a 32-bit instruction straddling page boundary 0x1FFE..0x2002!
        let disp_cross = (0x1FFEu32.wrapping_sub(pc)) as i32;
        bus.put_insn32(&mut pc, enc_fmt4(0x2A, disp_cross));

        let mut cross = 0x1FFE;
        bus.put_insn32(&mut cross, enc_fmt5_6(0x29, 11, 12, 100)); // addi 100, r11, r12 -> 115
        bus.put_insn16(&mut cross, enc_fmt2(0x1A, 0, 0)); // halt

        bus
    }

    let mut bus_interp = build_workload_bus();
    let mut bus_cache = build_workload_bus();

    let mut cpu_interp = CpuV810::<V810Interpreter>::new_interpreter();
    let mut cpu_cache = CpuV810::<V810BlockCache>::new();
    cpu_interp.set_pc(0x1000);
    cpu_interp.set_psw(0);
    cpu_cache.set_pc(0x1000);
    cpu_cache.set_psw(0);

    // Step both with varied arbitrary cycle budgets until halted!
    let budgets = [1u32, 3, 7, 13, 29, 64, 150, 5, 19, 100, 250];
    let mut step_idx = 0usize;
    while !cpu_interp.halted() && step_idx < 500 {
        let budget = budgets[step_idx % budgets.len()];
        let c1 = cpu_interp.step_block(&mut bus_interp, budget);
        let c2 = cpu_cache.step_block(&mut bus_cache, budget);
        assert_eq!(
            c1, c2,
            "cycle mismatch at slice {step_idx} (budget={budget})"
        );
        assert_eq!(
            cpu_interp.state(),
            cpu_cache.state(),
            "state mismatch at slice {step_idx} (budget={budget})"
        );
        step_idx += 1;
    }

    assert!(cpu_interp.halted());
    assert!(cpu_cache.halted());
    assert_eq!(cpu_cache.gpr(3), 55); // sum 1..=10
    assert_eq!(cpu_cache.gpr(5), (56.0f32).to_bits()); // 1.0 + 55.0
    assert_eq!(cpu_cache.gpr(4), 3_628_800); // 10!
    assert_eq!(cpu_cache.gpr(11), 15); // SMC worked!
    assert_eq!(cpu_cache.gpr(12), 115); // cross-page 32-bit insn worked!
    assert_eq!(cpu_cache.gpr(20), 1); // MMIO IRQ fired cleanly!
    assert_eq!(bus_interp.ram, bus_cache.ram);
    assert!(
        cpu_cache.executor().hits() > 0,
        "Stage 1 block cache must hit on loops"
    );
}

// ============================================================================
// 11. Disassembler & Deterministic Serde V810Snapshot
// ============================================================================

#[test]
fn disassembler_covers_all_formats() {
    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    bus.put_insn16(&mut pc, enc_fmt1(0x01, 2, 3)); // add r2, r3
    bus.put_insn16(&mut pc, enc_fmt2(0x10, 0x1F, 4)); // mov -0x1, r4
    bus.put_insn16(&mut pc, enc_fmt2(0x1C, sys_reg::PSW, 5)); // ldsr r5, psw
    bus.put_insn16(&mut pc, enc_fmt2(0x1D, sys_reg::PIR, 6)); // stsr pir, r6
    bus.put_insn16(&mut pc, enc_bitstring(bs_subop::MOVBSU)); // movbsu
    bus.put_insn16(&mut pc, enc_bitstring(bs_subop::SCH0BSD)); // sch0bsd
    bus.put_insn16(&mut pc, enc_bcond(0x6, 0x10)); // blt 0x0000101C
    bus.put_insn16(&mut pc, enc_bcond(0xD, 0)); // nop
    bus.put_insn32(&mut pc, enc_fmt4(0x2B, 0x100)); // jal
    bus.put_insn32(&mut pc, enc_fmt5_6(0x29, 1, 2, 0x0010)); // addi 0x10, r1, r2
    bus.put_insn32(&mut pc, enc_fmt5_6(0x33, 3, 4, (-4i16) as u16)); // ld.w -0x4[r3], r4
    bus.put_insn32(&mut pc, enc_fmt5_6(0x3A, 5, 6, 0x0008)); // caxi 0x8[r5], r6
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::ADDF_S, 7, 8)); // addf.s r7, r8
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::TRNC_SW, 9, 10)); // trnc.sw r9, r10
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::XB, 0, 11)); // xb r11
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::MPYHW, 12, 13)); // mpyhw r12, r13

    let expected = [
        "add r2, r3",
        "mov -0x1, r4",
        "ldsr r5, psw",
        "stsr pir, r6",
        "movbsu",
        "sch0bsd",
        "blt 0x0000101C",
        "nop",
        "jal 0x00001110",
        "addi 0x10, r1, r2",
        "ld.w -0x4[r3], r4",
        "caxi 0x8[r5], r6",
        "addf.s r7, r8",
        "trnc.sw r9, r10",
        "xb r11",
        "mpyhw r12, r13",
    ];

    let mut cur = 0x1000u32;
    for want in expected {
        let d = disassemble_at(&bus, cur);
        assert_eq!(d.to_string(), want);
        #[cfg(feature = "alloc")]
        assert_eq!(d.format_text(), want);
        cur += u32::from(d.len);
    }

    let cpu = make_cpu_at(0x1000);
    assert_eq!(disassemble(&cpu, &bus).to_string(), "add r2, r3");
}

#[cfg(feature = "serde")]
#[test]
fn serde_snapshot_determinism_and_split_run_parity() {
    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    bus.put_insn16(&mut pc, enc_fmt2(0x10, 3, 1)); // mov 3, r1
    bus.put_insn16(&mut pc, enc_fmt2(0x1C, sys_reg::CHCW, 1)); // enable icache
    bus.put_insn16(&mut pc, enc_fmt2(0x10, 8, 2)); // mov 8, r2
    let lp = pc;
    bus.put_insn16(&mut pc, enc_fmt1(0x01, 2, 3)); // add r2, r3
    bus.put_insn16(&mut pc, enc_fmt2(0x11, 0x1F, 2)); // add -1, r2
    let disp_lp = (lp as i32 - pc as i32) as i16;
    bus.put_insn16(&mut pc, enc_bcond(0xA, disp_lp));
    bus.put_insn16(&mut pc, enc_fmt2(0x1A, 0, 0)); // halt

    let mut cpu_cont = make_cpu_at(0x1000);
    let mut bus_cont = bus.clone();

    // Run halfway, capture snapshot, serialize twice (must be byte-for-byte identical!).
    cpu_cont.step_block(&mut bus_cont, 25);
    let snap_a: V810Snapshot = cpu_cont.snapshot();
    let bytes1 = postcard::to_allocvec(&snap_a).expect("postcard serialize 1");
    let bytes2 = postcard::to_allocvec(&cpu_cont).expect("postcard serialize cpu");
    assert_eq!(
        bytes1, bytes2,
        "CpuV810 and V810Snapshot must serialize identically"
    );

    let json = serde_json::to_string(&snap_a).expect("json serialize");
    let snap_json: V810Snapshot = serde_json::from_str(&json).expect("json deserialize");
    assert_eq!(snap_a, snap_json);

    // Restore into a brand-new CpuV810 (fresh empty host block cache!) and finish both runs.
    let mut cpu_split: CpuV810 = postcard::from_bytes(&bytes1).expect("postcard deserialize");
    assert_eq!(cpu_split.executor().hits(), 0);
    assert_eq!(cpu_split.executor().misses(), 0);
    let mut bus_split = bus_cont.clone();

    cpu_cont.step_block(&mut bus_cont, 200);
    cpu_split.step_block(&mut bus_split, 200);

    assert_eq!(cpu_cont, cpu_split);
    assert_eq!(cpu_cont.gpr(3), 36); // sum 1..=8
}

#[test]
fn register_shifts_signed_imm5_and_div_signs() {
    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    // Shift by register masks to low 5 bits (32 -> 0 clears CY; 33 -> 1 shifts by 1).
    bus.put_insn16(&mut pc, enc_fmt1(0x04, 1, 2)); // shl r1(32->0), r2
    bus.put_insn16(&mut pc, enc_fmt1(0x04, 3, 2)); // shl r3(33->1), r2
    bus.put_insn16(&mut pc, enc_fmt1(0x05, 3, 2)); // shr r3(33->1), r2
    bus.put_insn16(&mut pc, enc_fmt1(0x07, 4, 5)); // sar r4(4), r5
                                                   // Signed imm5 boundaries (-16 = 0x10, +15 = 0x0F)
    bus.put_insn16(&mut pc, enc_fmt2(0x10, 0x10, 6)); // mov -16, r6
    bus.put_insn16(&mut pc, enc_fmt2(0x11, 0x0F, 6)); // add +15, r6 -> -1
    bus.put_insn16(&mut pc, enc_fmt2(0x13, 0x1F, 6)); // cmp -1, r6 -> Z=1
                                                      // DIV negative/negative and positive/negative + DIVU by zero
    bus.put_insn16(&mut pc, enc_fmt1(0x09, 8, 7)); // div -5, -17 -> q=3, r=-2
    bus.put_insn16(&mut pc, enc_fmt1(0x09, 8, 9)); // div -5, +17 -> q=-3, r=+2
    bus.put_insn16(&mut pc, enc_fmt1(0x0B, 0, 9)); // divu 0, r9 -> zero divide trap

    let mut cpu = make_cpu_at(0x1000);
    cpu.set_psw(psw_bit::CY);
    cpu.set_gpr(1, 32);
    cpu.set_gpr(2, 0x8000_0005);
    cpu.set_gpr(3, 33);
    cpu.set_gpr(4, 4);
    cpu.set_gpr(5, 0x7000_0008); // positive SAR -> zero fill, CY=1 (bit 3)
    cpu.set_gpr(7, (-17i32) as u32);
    cpu.set_gpr(8, (-5i32) as u32);
    cpu.set_gpr(9, 17);

    cpu.step(&mut bus); // shl 32->0
    assert_eq!(cpu.gpr(2), 0x8000_0005);
    assert_eq!(cpu.psw() & psw_bit::CY, 0);

    cpu.step(&mut bus); // shl 33->1
    assert_eq!(cpu.gpr(2), 0x0000_000A);
    assert_ne!(cpu.psw() & psw_bit::CY, 0);

    cpu.step(&mut bus); // shr 33->1
    assert_eq!(cpu.gpr(2), 0x0000_0005);
    assert_eq!(cpu.psw() & psw_bit::CY, 0);

    cpu.step(&mut bus); // sar 4 on positive 0x7000_0008
    assert_eq!(cpu.gpr(5), 0x0700_0000);
    assert_ne!(cpu.psw() & psw_bit::CY, 0);

    cpu.step(&mut bus); // mov -16, r6
    assert_eq!(cpu.gpr(6) as i32, -16);
    cpu.step(&mut bus); // add +15, r6
    assert_eq!(cpu.gpr(6) as i32, -1);
    cpu.step(&mut bus); // cmp -1, r6
    assert_ne!(cpu.psw() & psw_bit::Z, 0);

    cpu.step(&mut bus); // -17 / -5
    assert_eq!(cpu.gpr(7) as i32, 3);
    assert_eq!(cpu.gpr(30) as i32, -2);

    cpu.step(&mut bus); // +17 / -5
    assert_eq!(cpu.gpr(9) as i32, -3);
    assert_eq!(cpu.gpr(30) as i32, 2);

    let fault_pc = cpu.pc();
    cpu.step(&mut bus); // divu by 0
    assert_eq!(cpu.pc(), vec_addr::ZERO_DIVIDE);
    assert_eq!(cpu.sys_reg(sys_reg::EIPC), fault_pc);
    assert_eq!(
        cpu.sys_reg(sys_reg::ECR) & 0xFFFF,
        u32::from(ecode::ZERO_DIVIDE)
    );
}

#[test]
fn movbsu_interruptible_and_resumable_matches_uninterrupted() {
    let mut bus_ref = TestBus::new();
    let mut bus_irq = TestBus::new();

    for b in [&mut bus_ref, &mut bus_irq] {
        b.put_w32(0x4000, 0x1122_3344);
        b.put_w32(0x4004, 0x5566_7788);
        b.put_w32(0x4008, 0x99AA_BBCC);
        b.put_w32(0x5000, 0xFFFF_FFFF);
        b.put_w32(0x5004, 0xFFFF_FFFF);
        b.put_w32(0x5008, 0xFFFF_FFFF);

        let mut pc = 0x1000;
        b.put_insn16(&mut pc, enc_bitstring(bs_subop::MOVBSU));
        b.put_insn16(&mut pc, enc_fmt2(0x1A, 0, 0)); // halt

        let mut isr = irq_vector(1);
        b.put_insn16(&mut isr, enc_fmt2(0x11, 1, 15)); // add 1, r15
        b.put_insn16(&mut isr, enc_fmt2(0x19, 0, 0)); // reti
    }
    // Interrupt mid-MOVBSU after first source word read!
    bus_irq.irq_after_reads = Some((1, (1, irq_vector(1))));

    let mut cpu_ref = make_cpu_at(0x1000);
    let mut cpu_irq = make_cpu_at(0x1000);
    for c in [&mut cpu_ref, &mut cpu_irq] {
        c.set_gpr(reg::R26, 7);
        c.set_gpr(reg::R27, 3);
        c.set_gpr(reg::R28, 75);
        c.set_gpr(reg::R29, 0x5000);
        c.set_gpr(reg::R30, 0x4000);
    }

    cpu_ref.step_block(&mut bus_ref, 500);
    cpu_irq.step_block(&mut bus_irq, 500);

    assert!(cpu_ref.halted());
    assert!(cpu_irq.halted());
    assert_eq!(cpu_irq.gpr(15), 1); // ISR ran!
    for i in 0..3 {
        assert_eq!(
            bus_ref.get_w32(0x5000 + i * 4),
            bus_irq.get_w32(0x5000 + i * 4),
            "MOVBSU resumed word {i}"
        );
    }
    for r in [reg::R26, reg::R27, reg::R28, reg::R29, reg::R30] {
        assert_eq!(cpu_ref.gpr(r), cpu_irq.gpr(r));
    }
}

#[test]
fn fpu_special_infinities_signed_zeros_and_sticky_flags() {
    let mut bus = TestBus::new();
    let mut pc = 0x1000;
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::DIVF_S, 1, 2)); // 1.0 / 3.0 -> sets sticky FPR
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::ADDF_S, 3, 4)); // exact 1.0 + 2.0 -> FPR stays sticky!
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::ADDF_S, 5, 6)); // (-0.0) + (-0.0) = -0.0
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::ADDF_S, 7, 5)); // (+0.0) + (-0.0) = +0.0
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::DIVF_S, 7, 8)); // (+Inf) / (+0.0) = +Inf (no FZD!)
    bus.put_insn32(&mut pc, enc_fmt7(ext_subop::MULF_S, 7, 8)); // (+Inf) * (+0.0) = FIV trap!

    let mut cpu = make_cpu_at(0x1000);
    cpu.set_gpr(1, 3.0f32.to_bits());
    cpu.set_gpr(2, 1.0f32.to_bits());
    cpu.set_gpr(3, 2.0f32.to_bits());
    cpu.set_gpr(4, 1.0f32.to_bits());
    cpu.set_gpr(5, (-0.0f32).to_bits());
    cpu.set_gpr(6, (-0.0f32).to_bits());
    cpu.set_gpr(7, 0.0f32.to_bits());
    cpu.set_gpr(8, f32::INFINITY.to_bits());

    cpu.step(&mut bus); // 1/3
    assert_eq!(cpu.gpr(2), (1.0f32 / 3.0f32).to_bits());
    assert_ne!(cpu.psw() & psw_bit::FPR, 0);

    cpu.step(&mut bus); // 1+2 exact, FPR stays sticky!
    assert_eq!(cpu.gpr(4), 3.0f32.to_bits());
    assert_ne!(cpu.psw() & psw_bit::FPR, 0);

    cpu.step(&mut bus); // (-0.0) + (-0.0)
    assert_eq!(cpu.gpr(6), (-0.0f32).to_bits());
    assert_eq!(cpu.psw() & 0xF, psw_bit::Z);

    cpu.step(&mut bus); // (-0.0) + (+0.0) -> +0.0
    assert_eq!(cpu.gpr(5), 0.0f32.to_bits());

    cpu.step(&mut bus); // (+Inf) / (+0.0) -> +Inf
    assert_eq!(cpu.gpr(8), f32::INFINITY.to_bits());
    assert_eq!(cpu.psw() & psw_bit::FZD, 0);

    cpu.step(&mut bus); // (+Inf) * (+0.0) -> FIV trap!
    assert_eq!(cpu.pc(), vec_addr::FPU_EXCEPTION);
    assert_eq!(
        cpu.sys_reg(sys_reg::ECR) & 0xFFFF,
        u32::from(ecode::FPU_FIV)
    );
    assert_ne!(cpu.psw() & psw_bit::FIV, 0);
}

#[test]
fn icache_alias_eviction_and_stale_smc_parity_between_block_cache_and_interpreter() {
    fn build_bus() -> TestBus {
        let mut bus = TestBus::new();
        bus.fetch_wait = 3;
        // Enable I-Cache, run code at 0x1000, overwrite 0x1000 in RAM without clearing I-Cache,
        // jump back to 0x1000 (must execute stale cached instruction!), then jump to 0x1400
        // (1024-byte direct-mapped alias evicting entry 0!), then jump back to 0x1000 (must now
        // refill from RAM and execute the new instruction!).
        let mut pc = 0x1000;
        bus.put_insn16(&mut pc, enc_fmt2(0x11, 1, 1)); // 0x1000: add 1, r1 (will be overwritten to add 7, r1)
        bus.put_insn16(&mut pc, enc_fmt1(0x06, 31, 0)); // 0x1002: jmp [r31]

        let mut p = 0x1400; // aliases entry 0 in 1 KiB I-Cache!
        bus.put_insn16(&mut p, enc_fmt2(0x11, 2, 2)); // 0x1400: add 2, r2
        bus.put_insn16(&mut p, enc_fmt1(0x06, 31, 0)); // 0x1402: jmp [r31]

        let mut main = 0x2000;
        bus.put_insn16(&mut main, enc_fmt2(0x10, 3, 5)); // mov 3, r5
        bus.put_insn16(&mut main, enc_fmt2(0x1C, sys_reg::CHCW, 5)); // enable & clear I-Cache
                                                                     // Call 0x1000 (fills entry 0 with `add 1, r1`): r1 = 1
        let d1 = 0x1000i32 - main as i32;
        bus.put_insn32(&mut main, enc_fmt4(0x2B, d1));
        // Overwrite 0x1000 in RAM with `add 7, r1`
        bus.put_insn32(&mut main, enc_fmt5_6(0x28, 0, 6, enc_fmt2(0x11, 7, 1)));
        bus.put_insn32(&mut main, enc_fmt5_6(0x35, 0, 6, 0x1000));
        // Call 0x1000 again WITHOUT clearing I-Cache -> stale cache hit (`add 1, r1`): r1 = 2!
        let d2 = 0x1000i32 - main as i32;
        bus.put_insn32(&mut main, enc_fmt4(0x2B, d2));
        // Call 0x1400 -> evicts entry 0! r2 = 2
        let d3 = 0x1400i32 - main as i32;
        bus.put_insn32(&mut main, enc_fmt4(0x2B, d3));
        // Call 0x1000 again -> cache miss refills fresh `add 7, r1`! r1 = 9!
        let d4 = 0x1000i32 - main as i32;
        bus.put_insn32(&mut main, enc_fmt4(0x2B, d4));
        bus.put_insn16(&mut main, enc_fmt2(0x1A, 0, 0)); // halt
        bus
    }

    let mut bus_i = build_bus();
    let mut bus_c = build_bus();
    let mut cpu_i = CpuV810::<V810Interpreter>::new_interpreter();
    let mut cpu_c = CpuV810::<V810BlockCache>::new();
    cpu_i.set_pc(0x2000);
    cpu_i.set_psw(0);
    cpu_c.set_pc(0x2000);
    cpu_c.set_psw(0);

    for _ in 0..40 {
        let ci = cpu_i.step_block(&mut bus_i, 11);
        let cc = cpu_c.step_block(&mut bus_c, 11);
        assert_eq!(ci, cc);
        assert_eq!(cpu_i.state(), cpu_c.state());
        if cpu_i.halted() {
            break;
        }
    }

    assert!(cpu_c.halted());
    assert_eq!(cpu_c.gpr(1), 9); // 1 (cold) + 1 (stale cached!) + 7 (post-eviction refill!)
    assert_eq!(cpu_c.gpr(2), 2);
}

#[test]
fn fatal_triple_exception_halts_until_reset_and_trace_snapshot() {
    let mut bus = TestBus::new();
    bus.put_h16(0x1000, enc_fmt2(0x18, 0, 0)); // trap 0
    let mut cpu = make_cpu_at(0x1000);
    cpu.set_psw(psw_bit::NP | psw_bit::EP);

    let trace = cpu.trace_snapshot(&bus);
    assert_eq!(trace.pc, 0x1000);
    assert_eq!(trace.hw0, enc_fmt2(0x18, 0, 0));
    assert_eq!(trace.hw1, 0);
    assert!(!trace.halted);

    cpu.step(&mut bus);
    assert!(cpu.halted());
    assert!(cpu.state().fatal_halt);

    // Even an NMI cannot wake a fatal triple-exception halt; only reset() recovers.
    bus.nmi = true;
    cpu.step(&mut bus);
    assert!(cpu.halted());
    assert_eq!(bus.acked_nmis, 0);

    cpu.reset();
    assert!(!cpu.halted());
    assert_eq!(cpu.pc(), vec_addr::RESET);
}

#[derive(Clone)]
struct MirroredSmcBus {
    ram: Vec<u8>,
    store_cycle_log: Vec<u64>,
}

impl MirroredSmcBus {
    fn new() -> Self {
        Self {
            ram: vec![0u8; 64 * 1024],
            store_cycle_log: Vec::new(),
        }
    }

    fn put_h16(&mut self, addr: u32, hw: u16) {
        let off = (addr as usize) & 0xFFFF;
        let [lo, hi] = hw.to_le_bytes();
        self.ram[off] = lo;
        self.ram[(off + 1) & 0xFFFF] = hi;
    }
}

impl V810Bus for MirroredSmcBus {
    fn read8(&mut self, addr: u32) -> u8 {
        self.ram[(addr as usize) & 0xFFFF]
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let off = (addr as usize) & 0xFFFE;
        u16::from_le_bytes([self.ram[off], self.ram[off + 1]])
    }

    fn read32(&mut self, addr: u32) -> u32 {
        let off = (addr as usize) & 0xFFFC;
        u32::from_le_bytes([
            self.ram[off],
            self.ram[off + 1],
            self.ram[off + 2],
            self.ram[off + 3],
        ])
    }

    fn write8(&mut self, addr: u32, val: u8) {
        self.ram[(addr as usize) & 0xFFFF] = val;
    }

    fn write16(&mut self, addr: u32, val: u16) {
        let off = (addr as usize) & 0xFFFE;
        let [lo, hi] = val.to_le_bytes();
        self.ram[off] = lo;
        self.ram[off + 1] = hi;
    }

    fn write32(&mut self, addr: u32, val: u32) {
        let off = (addr as usize) & 0xFFFC;
        self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn peek16(&self, addr: u32) -> u16 {
        let off = (addr as usize) & 0xFFFE;
        u16::from_le_bytes([self.ram[off], self.ram[off + 1]])
    }

    fn canonical_smc_page(&self, addr: u32) -> u32 {
        // Mirror 64 KiB WRAM across Region 5 (`$0500_0000..$05FF_FFFF`) as on Virtual Boy.
        let masked = addr & 0x07FF_FFFF;
        if (masked >> 24) == 5 {
            0x0500_0000 | (masked & 0xF000)
        } else {
            masked & wasmulator_cpu_v810::PAGE_MASK
        }
    }

    fn on_store_cycles(&mut self, cycles: u64) {
        self.store_cycle_log.push(cycles);
    }
}

#[test]
fn mirrored_bus_canonical_smc_page_invalidates_cached_block_and_matches_interpreter() {
    fn build_bus() -> MirroredSmcBus {
        let mut bus = MirroredSmcBus::new();
        // Subroutine at $0500_1000: `add 1, r1; jmp [r31]`
        bus.put_h16(0x0500_1000, enc_fmt2(0x11, 1, 1));
        bus.put_h16(0x0500_1002, enc_fmt1(0x06, 31, 0));

        // Main program at $0500_2000 (CHCW.ICE == 0):
        // 1. JAL $0500_1000 -> executes `add 1, r1` (caches block at $0500_1000) -> r1 = 1
        // 2. Patch $0501_1000 (mirror of $0500_1000!) with `add 9, r1`
        // 3. JAL $0500_1000 -> MUST see patched instruction via canonical SMC invalidation -> r1 = 10
        // 4. HALT
        let mut pc = 0x0500_2000u32;
        let put16 = |b: &mut MirroredSmcBus, p: &mut u32, hw: u16| {
            b.put_h16(*p, hw);
            *p = p.wrapping_add(2);
        };
        let put32 = |b: &mut MirroredSmcBus, p: &mut u32, (h0, h1): (u16, u16)| {
            put16(b, p, h0);
            put16(b, p, h1);
        };

        let d1 = 0x0500_1000i32 - pc as i32;
        put32(&mut bus, &mut pc, enc_fmt4(0x2B, d1)); // jal $0500_1000
                                                      // r5 = $0501_1000 (mirror!)
        put32(&mut bus, &mut pc, enc_fmt5_6(0x2F, 0, 5, 0x0501)); // movhi 0x0501, r0, r5
        put32(&mut bus, &mut pc, enc_fmt5_6(0x2C, 5, 5, 0x1000)); // ori 0x1000, r5, r5
                                                                  // r6 = enc(`add 9, r1`)
        put32(
            &mut bus,
            &mut pc,
            enc_fmt5_6(0x2C, 0, 6, enc_fmt2(0x11, 9, 1)),
        );
        // st.h r6, 0[r5] -> writes to mirror $0501_1000!
        put32(&mut bus, &mut pc, enc_fmt5_6(0x35, 5, 6, 0));
        let d2 = 0x0500_1000i32 - pc as i32;
        put32(&mut bus, &mut pc, enc_fmt4(0x2B, d2)); // jal $0500_1000
        put16(&mut bus, &mut pc, enc_fmt2(0x1A, 0, 0)); // halt
        bus
    }

    let mut bus_i = build_bus();
    let mut bus_c = build_bus();
    let mut cpu_i = CpuV810::<V810Interpreter>::new_interpreter();
    let mut cpu_c = CpuV810::<V810BlockCache>::new();
    cpu_i.set_pc(0x0500_2000);
    cpu_i.set_psw(0);
    cpu_c.set_pc(0x0500_2000);
    cpu_c.set_psw(0);

    for _ in 0..20 {
        let ci = cpu_i.step_block(&mut bus_i, 100);
        let cc = cpu_c.step_block(&mut bus_c, 100);
        assert_eq!(ci, cc);
        assert_eq!(cpu_i.state(), cpu_c.state());
        if cpu_i.halted() {
            break;
        }
    }

    assert!(cpu_c.halted());
    assert_eq!(cpu_c.gpr(1), 10); // 1 + 9 (NOT 2 from stale block cache!)
    assert_eq!(bus_i.store_cycle_log, bus_c.store_cycle_log);
    assert_eq!(bus_c.store_cycle_log.len(), 1);
    assert!(bus_c.store_cycle_log[0] > 0);
}
