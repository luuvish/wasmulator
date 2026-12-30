// SPDX-License-Identifier: MIT
//! Comprehensive NEC VR4300i 64-bit MIPS III ISA, delay slot, branch-likely,
//! unaligned load/store, LL/SC, trap, disassembler, and SaveState tests.

mod common;

use common::*;
use wasmulator_cpu_mips_vr4300i::cop0::{cause, status, ExceptionCode};
#[cfg(feature = "serde")]
use wasmulator_cpu_mips_vr4300i::Vr4300State;
use wasmulator_cpu_mips_vr4300i::{disassemble_word, reg, sext32, Vr4300Cpu};

#[test]
fn test_alu_32bit_and_64bit_sign_extension_and_overflow() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    // 32-bit ADDIU sign-extends bit 31 to 64-bit, whereas DADDIU operates on full 64 bits.
    let prog = [
        lui(1, 0x7FFF),           // r1 = 0x0000_0000_7FFF_0000
        ori(1, 1, 0xFFFF),        // r1 = 0x0000_0000_7FFF_FFFF
        addiu(2, 1, 1),           // r2 = sign_extend(0x8000_0000) = 0xFFFF_FFFF_8000_0000
        daddiu(3, 1, 1),          // r3 = 0x0000_0000_8000_0000 (no sign-ext!)
        daddu(4, 3, 3),           // r4 = 0x0000_0001_0000_0000
        dsubu(5, 0, 4),           // r5 = 0xFFFF_FFFF_0000_0000
        subu(6, 0, 1),            // r6 = sign_extend(-0x7FFF_FFFF) = 0xFFFF_FFFF_8000_0001
        addu(7, 4, 1),            // r7 = sign_extend(0 + 0x7FFF_FFFF) = 0x0000_0000_7FFF_FFFF
        nor(8, 0, 0),             // r8 = 0xFFFF_FFFF_FFFF_FFFF
        slti(9, 8, 0),            // -1 < 0 -> 1
        sltiu(10, 8, 0),          // u64::MAX < 0 -> 0
        slt(11, 8, 3),            // -1 <s 0x8000_0000 -> 1
        sltu(12, 3, 8),           // 0x8000_0000 <u u64::MAX -> 1
        andi(13, 8, 0xA55A),      // zero-extended 0xA55A
        xori(14, 13, 0xFFFF),     // 0x5AA5
        add(15, 1, 1),            // OVERFLOW! (0x7FFF_FFFF + 0x7FFF_FFFF) -> traps, r15 unchanged
    ];
    bus.load_program(0x0400, &prog);
    cpu.set_gpr(15, 0xDEAD_BEEF);

    for _ in 0..prog.len() {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(0), 0);
    assert_eq!(cpu.gpr(1), 0x0000_0000_7FFF_FFFF);
    assert_eq!(cpu.gpr(2), 0xFFFF_FFFF_8000_0000);
    assert_eq!(cpu.gpr(3), 0x0000_0000_8000_0000);
    assert_eq!(cpu.gpr(4), 0x0000_0001_0000_0000);
    assert_eq!(cpu.gpr(5), 0xFFFF_FFFF_0000_0000);
    assert_eq!(cpu.gpr(6), 0xFFFF_FFFF_8000_0001);
    assert_eq!(cpu.gpr(7), 0x0000_0000_7FFF_FFFF);
    assert_eq!(cpu.gpr(8), u64::MAX);
    assert_eq!(cpu.gpr(9), 1);
    assert_eq!(cpu.gpr(10), 0);
    assert_eq!(cpu.gpr(11), 1);
    assert_eq!(cpu.gpr(12), 1);
    assert_eq!(cpu.gpr(13), 0xA55A);
    assert_eq!(cpu.gpr(14), 0x5AA5);
    assert_eq!(cpu.gpr(15), 0xDEAD_BEEF);
    assert_eq!(cpu.pc(), sext32(0x8000_0180));
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::Overflow as u32
    );
    assert_eq!(cpu.cop0().epc(), sext32(0x8000_0400 + 15 * 4));

    // Verify 64-bit signed overflow on DADD / DADDI / DSUB.
    cpu.reset();
    cpu.set_pc32(0x8000_0500);
    cpu.set_gpr(1, i64::MAX as u64);
    cpu.set_gpr(2, 0xCAFE);
    bus.load_program(0x0500, &[daddi(2, 1, 1)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(2), 0xCAFE);
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::Overflow as u32
    );

    cpu.reset();
    cpu.set_pc32(0x8000_0500);
    cpu.set_gpr(1, i64::MIN as u64);
    cpu.set_gpr(2, 1);
    cpu.set_gpr(3, 0x1234);
    bus.load_program(0x0500, &[dsub(3, 1, 2)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(3), 0x1234);
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::Overflow as u32
    );
}

#[test]
fn test_shifts_32bit_and_64bit() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);
    cpu.set_gpr(1, 0x0123_4567_89AB_CDEF);
    cpu.set_gpr(2, 36); // shift amount for variable 64-bit shifts (36) & 32-bit shifts (36 & 31 = 4)

    let prog = [
        sll(3, 1, 0),      // sign-extends low 32 bits (bit 31 == 1) -> 0xFFFF_FFFF_89AB_CDEF
        srl(4, 1, 4),      // 0x089A_BCDE -> 0x0000_0000_089A_BCDE
        sra(5, 1, 4),      // 0xF89A_BCDE -> 0xFFFF_FFFF_F89A_BCDE
        sllv(6, 1, 2),     // sh=4 -> low32 = 0x9ABC_DEF0 -> sext
        srlv(7, 1, 2),     // sh=4 -> 0x089A_BCDE
        srav(8, 1, 2),     // sh=4 -> 0xFFFF_FFFF_F89A_BCDE
        dsll(9, 1, 4),     // 0x1234_5678_9ABC_DEF0
        dsrl(10, 1, 4),    // 0x0012_3456_789A_BCDE
        dsll32(11, 1, 4),  // << 36 -> 0x9ABC_DEF0_0000_0000
        dsrl32(12, 1, 4),  // >> 36 -> 0x0000_0000_0012_3456
        dsra32(13, 11, 4), // (0x9ABC_DEF0_0000_0000 as i64) >> 36 -> 0xFFFF_FFFF_F9AB_CDEF
        dsllv(14, 1, 2),   // << 36
        dsrlv(15, 1, 2),   // >> 36
        dsrav(16, 11, 2),  // >>a 36
        dsra(17, 11, 8),   // >>a 8 -> 0xFF9A_BCDE_F000_0000
    ];
    bus.load_program(0x0400, &prog);
    cpu.step_block(&mut bus, prog.len() as u32);

    assert_eq!(cpu.gpr(3), 0xFFFF_FFFF_89AB_CDEF);
    assert_eq!(cpu.gpr(4), 0x0000_0000_089A_BCDE);
    assert_eq!(cpu.gpr(5), 0xFFFF_FFFF_F89A_BCDE);
    assert_eq!(cpu.gpr(6), 0xFFFF_FFFF_9ABC_DEF0);
    assert_eq!(cpu.gpr(7), 0x0000_0000_089A_BCDE);
    assert_eq!(cpu.gpr(8), 0xFFFF_FFFF_F89A_BCDE);
    assert_eq!(cpu.gpr(9), 0x1234_5678_9ABC_DEF0);
    assert_eq!(cpu.gpr(10), 0x0012_3456_789A_BCDE);
    assert_eq!(cpu.gpr(11), 0x9ABC_DEF0_0000_0000);
    assert_eq!(cpu.gpr(12), 0x0000_0000_0012_3456);
    assert_eq!(cpu.gpr(13), 0xFFFF_FFFF_F9AB_CDEF);
    assert_eq!(cpu.gpr(14), 0x9ABC_DEF0_0000_0000);
    assert_eq!(cpu.gpr(15), 0x0000_0000_0012_3456);
    assert_eq!(cpu.gpr(16), 0xFFFF_FFFF_F9AB_CDEF);
    assert_eq!(cpu.gpr(17), 0xFF9A_BCDE_F000_0000);
}

#[test]
fn test_mul_div_32bit_and_64bit_including_edge_cases() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    cpu.set_gpr(1, (-100_000i64) as u64);
    cpu.set_gpr(2, 50_000u64);
    cpu.set_gpr(3, 0xFFFF_FFFF_FFFF_FFFF); // -1 / u64::MAX
    cpu.set_gpr(4, i64::MIN as u64);
    cpu.set_gpr(5, 0xFFFF_FFFF_8000_0000); // i32::MIN sign-extended

    let prog = [
        // 32-bit signed MULT: -100_000 * 50_000 = -5_000_000_000 = 0xFFFF_FFFE_D5F6_F600
        mult(1, 2),
        mflo(10),
        mfhi(11),
        // 32-bit unsigned MULTU: 0xFFFF_FFFF * 2 = 0x0000_0001_FFFF_FFFE
        multu(3, 2), // 0xFFFF_FFFF * 50_000
        mflo(12),
        mfhi(13),
        // 64-bit signed DMULT: i64::MIN * -1 -> +2^63 -> hi=0, lo=0x8000_0000_0000_0000
        dmult(4, 3),
        mflo(14),
        mfhi(15),
        // 64-bit unsigned DMULTU: u64::MAX * u64::MAX = (2^64 - 1)^2 = hi: u64::MAX - 1, lo: 1
        dmultu(3, 3),
        mflo(16),
        mfhi(17),
        // 32-bit DIV overflow: i32::MIN / -1 -> lo = i32::MIN (sext), hi = 0
        div(5, 3),
        mflo(18),
        mfhi(19),
        // 32-bit DIV by zero (positive & negative)
        div(2, 0),
        mflo(20),
        mfhi(21),
        div(1, 0),
        mflo(22),
        mfhi(23),
        // 64-bit DDIV overflow: i64::MIN / -1 -> lo = i64::MIN, hi = 0
        ddiv(4, 3),
        mflo(24),
        mfhi(25),
        // 64-bit DDIV by zero (negative): lo = 1, hi = num
        ddiv(4, 0),
        mflo(26),
        mfhi(27),
        // 64-bit DDIVU by zero: lo = u64::MAX, hi = num
        ddivu(2, 0),
        mflo(28),
        mfhi(29),
    ];
    bus.load_program(0x0400, &prog);
    cpu.step_block(&mut bus, prog.len() as u32);

    let prod32 = (-100_000i64) * 50_000i64;
    assert_eq!(cpu.gpr(10), sext32(prod32 as u32));
    assert_eq!(cpu.gpr(11), sext32((prod32 >> 32) as u32));

    let produ32 = 0xFFFF_FFFFu64 * 50_000u64;
    assert_eq!(cpu.gpr(12), sext32(produ32 as u32));
    assert_eq!(cpu.gpr(13), sext32((produ32 >> 32) as u32));

    assert_eq!(cpu.gpr(14), 0x8000_0000_0000_0000);
    assert_eq!(cpu.gpr(15), 0);
    assert_eq!(cpu.gpr(16), 1);
    assert_eq!(cpu.gpr(17), u64::MAX - 1);
    assert_eq!(cpu.gpr(18), 0xFFFF_FFFF_8000_0000);
    assert_eq!(cpu.gpr(19), 0);
    assert_eq!(cpu.gpr(20), u64::MAX);
    assert_eq!(cpu.gpr(21), 50_000);
    assert_eq!(cpu.gpr(22), 1);
    assert_eq!(cpu.gpr(23), (-100_000i64) as u64);
    assert_eq!(cpu.gpr(24), i64::MIN as u64);
    assert_eq!(cpu.gpr(25), 0);
    assert_eq!(cpu.gpr(26), 1);
    assert_eq!(cpu.gpr(27), i64::MIN as u64);
    assert_eq!(cpu.gpr(28), u64::MAX);
    assert_eq!(cpu.gpr(29), 50_000);
}

#[test]
fn test_branch_delay_slots_and_branch_likely_nullification() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    // 1. Branch-likely NOT taken nullifies delay slot!
    // 2. Branch-likely TAKEN executes delay slot!
    // 3. BLTZALL NOT taken STILL writes $ra = PC + 8 and nullifies delay slot!
    let prog = [
        addiu(1, 0, 5),       // 0x400: r1 = 5
        beql(1, 0, 2),        // 0x404: NOT taken -> skips 0x408, jumps to 0x40C
        addiu(2, 0, 99),      // 0x408: NULLIFIED! r2 stays 0
        bnel(1, 0, 2),        // 0x40C: TAKEN -> runs 0x410, branches to 0x418
        addiu(3, 0, 42),      // 0x410: EXECUTED! r3 = 42
        addiu(4, 0, 77),      // 0x414: SKIPPED by branch
        bltzall(1, 2),        // 0x418: r1=5 >= 0 -> NOT taken; $ra = 0x8000_0420; 0x41C NULLIFIED
        addiu(5, 0, 88),      // 0x41C: NULLIFIED! r5 stays 0
        bgezall(1, 2),        // 0x420: TAKEN -> $ra = 0x8000_0428; runs 0x424; branches to 0x42C
        addiu(6, 0, 11),      // 0x424: EXECUTED! r6 = 11
        addiu(7, 0, 22),      // 0x428: SKIPPED
        jalr(8, 31),          // 0x42C: jump to $ra (0x428), r8 = 0x434
        addiu(9, 0, 33),      // 0x430: EXECUTED delay slot!
    ];
    bus.load_program(0x0400, &prog);

    // Run 8 steps:
    // 1: 0x400 (r1=5)
    // 2: 0x404 beql NT -> pc=0x40C
    // 3: 0x40C bnel T -> pc=0x410 (ds=0x418)
    // 4: 0x410 (r3=42) -> pc=0x418
    // 5: 0x418 bltzall NT -> ra=0x420, pc=0x420
    // 6: 0x420 bgezall T -> ra=0x428, pc=0x424 (ds=0x42C)
    // 7: 0x424 (r6=11) -> pc=0x42C
    // 8: 0x42C jalr -> r8=0x434, pc=0x430 (ds=0x428)
    // 9: 0x430 (r9=33) -> pc=0x428
    cpu.step_block(&mut bus, 9);

    assert_eq!(cpu.gpr(1), 5);
    assert_eq!(cpu.gpr(2), 0);
    assert_eq!(cpu.gpr(3), 42);
    assert_eq!(cpu.gpr(4), 0);
    assert_eq!(cpu.gpr(5), 0);
    assert_eq!(cpu.gpr(6), 11);
    assert_eq!(cpu.gpr(7), 0);
    assert_eq!(cpu.gpr(8), sext32(0x8000_0434));
    assert_eq!(cpu.gpr(9), 33);
    assert_eq!(cpu.gpr(reg::RA), sext32(0x8000_0428));
    assert_eq!(cpu.pc(), sext32(0x8000_0428));
}

#[test]
fn test_exception_in_branch_delay_slot_sets_bd_and_epc() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    let prog = [
        beq(0, 0, 10),    // 0x400: taken branch
        syscall(0x12345), // 0x404: exception INSIDE branch delay slot!
    ];
    bus.load_program(0x0400, &prog);

    cpu.step(&mut bus);
    assert!(cpu.in_delay_slot());
    cpu.step(&mut bus);

    assert!(!cpu.in_delay_slot());
    assert_eq!(cpu.pc(), sext32(0x8000_0180));
    assert_eq!(cpu.cop0().epc(), sext32(0x8000_0400)); // EPC points to branch, NOT delay slot!
    assert_ne!(cpu.cop0().cause() & cause::BD, 0);
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::Syscall as u32
    );
}

#[test]
fn test_unaligned_big_endian_lwl_lwr_swl_swr_and_ldl_ldr_sdl_sdr() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();

    // Test all 4 offsets for SWL/SWR + LWL/LWR.
    let val32: u32 = 0x89AB_CDEF;
    for off in 0..4i16 {
        bus.ram[0x2000..0x2020].fill(0x55);
        cpu.reset();
        cpu.set_pc32(0x8000_0400);
        cpu.set_gpr(1, sext32(0x8000_2000));
        cpu.set_gpr(2, sext32(val32));
        cpu.set_gpr(3, 0x1122_3344_5566_7788);

        let prog = [
            swl(2, off, 1),
            swr(2, off + 3, 1),
            lwl(3, off, 1),
            lwr(3, off + 3, 1),
        ];
        bus.load_program(0x0400, &prog);
        cpu.step_block(&mut bus, 4);

        // Verify exact Big-Endian bytes in RAM at 0x2000 + off..+4.
        let base = (0x2000 + off) as usize;
        assert_eq!(&bus.ram[base..base + 4], &val32.to_be_bytes(), "SWL/SWR off={off}");
        // Surrounding sentinel bytes must be untouched!
        if off > 0 {
            assert_eq!(bus.ram[base - 1], 0x55);
        }
        assert_eq!(bus.ram[base + 4], 0x55);
        // Loaded 32-bit word is sign-extended to 64 bits.
        assert_eq!(cpu.gpr(3), sext32(val32), "LWL/LWR off={off}");
    }

    // Test all 8 offsets for 64-bit SDL/SDR + LDL/LDR.
    let val64: u64 = 0x0123_4567_89AB_CDEF;
    for off in 0..8i16 {
        bus.ram[0x3000..0x3020].fill(0xAA);
        cpu.reset();
        cpu.set_pc32(0x8000_0400);
        cpu.set_gpr(1, sext32(0x8000_3000));
        cpu.set_gpr(2, val64);
        cpu.set_gpr(3, 0xDEAD_BEEF_CAFE_BABE);

        let prog = [
            sdl(2, off, 1),
            sdr(2, off + 7, 1),
            ldl(3, off, 1),
            ldr(3, off + 7, 1),
        ];
        bus.load_program(0x0400, &prog);
        cpu.step_block(&mut bus, 4);

        let base = (0x3000 + off) as usize;
        assert_eq!(&bus.ram[base..base + 8], &val64.to_be_bytes(), "SDL/SDR off={off}");
        if off > 0 {
            assert_eq!(bus.ram[base - 1], 0xAA);
        }
        assert_eq!(bus.ram[base + 8], 0xAA);
        assert_eq!(cpu.gpr(3), val64, "LDL/LDR off={off}");
    }
}

#[test]
fn test_lw_vs_lwu_ld_sd_and_ll_lld_sc_scd() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    bus.write_be64(0x1000, 0x8000_1234_FEDC_BA98);
    cpu.set_gpr(1, sext32(0x8000_1000));
    cpu.set_gpr(10, 0x1111_2222);
    cpu.set_gpr(11, 0x3333_4444);
    cpu.set_gpr(12, 0x1122_3344_5566_7788);

    let prog = [
        lw(2, 0, 1),     // sign-extended 0xFFFF_FFFF_8000_1234
        lwu(3, 0, 1),    // zero-extended 0x0000_0000_8000_1234
        ld(4, 0, 1),     // full 64-bit
        ll(5, 0, 1),     // loads word & sets ll_bit + LLAddr = 0x1000 >> 4 = 0x100
        sc(10, 0, 1),    // succeeds -> stores 0x1111_2222, r10 = 1, clears ll_bit
        sc(11, 0, 1),    // fails -> does NOT store, r11 = 0
        lld(6, 0, 1),    // loads 64-bit & sets ll_bit
        scd(12, 0, 1),   // succeeds -> stores 64-bit, r12 = 1
    ];
    bus.load_program(0x0400, &prog);
    cpu.step_block(&mut bus, prog.len() as u32);

    assert_eq!(cpu.gpr(2), 0xFFFF_FFFF_8000_1234);
    assert_eq!(cpu.gpr(3), 0x0000_0000_8000_1234);
    assert_eq!(cpu.gpr(4), 0x8000_1234_FEDC_BA98);
    assert_eq!(cpu.gpr(5), 0xFFFF_FFFF_8000_1234);
    assert_eq!(cpu.gpr(10), 1);
    assert_eq!(cpu.gpr(11), 0);
    assert_eq!(cpu.gpr(6), 0x1111_2222_FEDC_BA98);
    assert_eq!(cpu.gpr(12), 1);
    assert_eq!(bus.read_be64(0x1000), 0x1122_3344_5566_7788);
    assert_eq!(cpu.cop0().read32(wasmulator_cpu_mips_vr4300i::cop0::reg::LL_ADDR), 0x100);
}

#[test]
fn test_traps_break_eret_and_user_mode_64bit_gating() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);
    cpu.set_gpr(1, 10);
    cpu.set_gpr(2, 20);

    // Exception handler at 0x8000_0180: increment $k0, advance EPC by 4, ERET.
    let handler = [
        addiu(26, 26, 1),  // k0 += 1
        dmfc0(27, 14),     // k1 = EPC
        daddiu(27, 27, 4), // k1 += 4
        dmtc0(27, 14),     // EPC = k1
        eret(),
    ];
    bus.load_program(0x0180, &handler);

    let prog = [
        teq(1, 2),      // not taken (10 != 20)
        tne(1, 2),      // TRAP #1
        tlt(1, 2),      // TRAP #2
        tge(1, 2),      // not taken
        teqi(1, 10),    // TRAP #3
        tnei(1, 10),    // not taken
        break_op(7),    // BREAK #4
        sync_op(),      // nop
        addiu(3, 0, 9), // reached cleanly after ERET!
    ];
    bus.load_program(0x0400, &prog);

    // 4 traps × (1 trap insn + 5 handler insns) + 5 normal insns = 29 cycles.
    cpu.step_block(&mut bus, 29);
    assert_eq!(cpu.gpr(26), 4);
    assert_eq!(cpu.gpr(3), 9);

    // User mode with UX=0 rejects 64-bit instructions (`DADDIU`) with ReservedInstruction.
    cpu.reset();
    cpu.cop0_mut().set_status(status::KSU_USER);
    // Map KUSEG page 0x0000_1000 -> physical 0x0000_1000 so user mode can fetch.
    cpu.cop0_mut().write64(wasmulator_cpu_mips_vr4300i::cop0::reg::ENTRY_HI, 0x0000_0000_0000_0000);
    cpu.cop0_mut().write32(wasmulator_cpu_mips_vr4300i::cop0::reg::ENTRY_LO0, (0x0001 << 6) | 0x17);
    cpu.cop0_mut().write32(wasmulator_cpu_mips_vr4300i::cop0::reg::ENTRY_LO1, (0x0001 << 6) | 0x17);
    cpu.cop0_mut().write32(wasmulator_cpu_mips_vr4300i::cop0::reg::INDEX, 0);
    cpu.cop0_mut().tlb_write_indexed();
    cpu.set_pc(0x0000_1000);
    bus.load_program(0x1000, &[daddiu(1, 0, 1)]);
    cpu.step(&mut bus);
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::ReservedInstruction as u32
    );
}

#[test]
fn test_disassembler_and_serde_savestate_roundtrip() {
    assert_eq!(disassemble_word(0x8000_0000, NOP).text, "nop");
    assert_eq!(
        disassemble_word(0x8000_0000, daddiu(8, 9, -4)).text,
        "daddiu $t0, $t1, -4"
    );
    assert_eq!(
        disassemble_word(0x8000_0000, mfc0(8, 15)).text,
        "mfc0 $t0, PRId"
    );
    assert_eq!(disassemble_word(0x8000_0000, tlbwi()).text, "tlbwi");
    assert_eq!(disassemble_word(0x8000_0000, eret()).text, "eret");
    assert_eq!(
        disassemble_word(0x8000_0000, cop1_d(2, 4, 6, 0x00)).text,
        "add.d $f2, $f4, $f6"
    );
    assert_eq!(
        disassemble_word(0x8000_0000, ldl(4, 3, 29)).text,
        "ldl $a0, 3($sp)"
    );

    #[cfg(feature = "serde")]
    {
        let mut bus = TestBus::new(0x10000);
        let mut cpu = Vr4300Cpu::new();
        cpu.set_pc32(0x8000_0400);
        cpu.set_gpr(5, 0x0123_4567_89AB_CDEF);
        cpu.set_hi(0xAAAA_BBBB_CCCC_DDDD);
        cpu.set_lo(0x1111_2222_3333_4444);
        bus.load_program(0x0400, &[daddiu(5, 5, 1), NOP]);
        cpu.step_block(&mut bus, 2);

        let json = serde_json::to_string(&cpu).expect("serialize CpuVr4300");
        // Verify ephemeral cache fields are never present in serialized state.
        assert!(!json.contains("entries"));
        assert!(!json.contains("page_gens"));

        let restored: Vr4300Cpu = serde_json::from_str(&json).expect("deserialize CpuVr4300");
        assert_eq!(cpu, restored);
        assert_eq!(restored.state(), cpu.state());
        assert_eq!(restored.executor().hits(), 0);
        assert_eq!(restored.executor().misses(), 0);

        let saved: Vr4300State = cpu.save_state();
        let mut cpu2 = Vr4300Cpu::new();
        cpu2.load_state(saved);
        assert_eq!(cpu2.state(), cpu.state());
    }
}
