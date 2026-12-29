// SPDX-License-Identifier: MIT
//! Tier 1 MIPS32 R2 + Allegrex custom ISA, CP0, disassembler, and SaveState tests.

mod common;

use common::*;
use wasmulator_cpu_mips_allegrex::cp0::{cause, reg as cp0_reg, status, ExceptionCode};
use wasmulator_cpu_mips_allegrex::{
    disassemble_word, AllegrexCpu, BusMips, CpuMips, InterpreterExecutor, SyscallAction,
};

#[test]
fn gpr_zero_hardwired_and_alu_ops() {
    let mut bus = TestBus::default();
    let prog = [
        addiu(0, 0, 123),    // $zero must stay 0
        lui(8, 0x1234),      // $t0 = 0x1234_0000
        ori(8, 8, 0x5678),   // $t0 = 0x1234_5678
        andi(9, 8, 0x0FF0),  // $t1 = 0x0000_0670
        xori(10, 9, 0xFFFF), // $t2 = 0x0000_F98F
        addiu(11, 0, -5),    // $t3 = 0xFFFF_FFFB (-5)
        slti(12, 11, 0),     // $t4 = 1 (-5 < 0 signed)
        sltiu(13, 11, -1),   // $t5 = 1 (0xFFFF_FFFB < 0xFFFF_FFFF unsigned!)
        sltiu(14, 11, 10),   // $t6 = 0 (0xFFFF_FFFB < 10 unsigned is false!)
        addu(15, 8, 11),     // $t7 = 0x1234_5673
        subu(16, 15, 8),     // $s0 = -5 (0xFFFF_FFFB)
        and(17, 8, 10),      // $s1 = 0x5678 & 0xF98F = 0x5008
        or(18, 9, 10),       // $s2 = 0xFFFF
        xor(19, 18, 9),      // $s3 = 0xF98F
        nor(20, 0, 18),      // $s4 = 0xFFFF_0000
        slt(21, 11, 8),      // $s5 = 1
        sltu(22, 11, 8),     // $s6 = 0
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    cpu.step_block(&mut bus, prog.len() as u32);

    assert_eq!(cpu.gpr(0), 0);
    assert_eq!(cpu.gpr(8), 0x1234_5678);
    assert_eq!(cpu.gpr(9), 0x0000_0670);
    assert_eq!(cpu.gpr(10), 0x0000_F98F);
    assert_eq!(cpu.gpr(11), (-5i32) as u32);
    assert_eq!(cpu.gpr(12), 1);
    assert_eq!(cpu.gpr(13), 1);
    assert_eq!(cpu.gpr(14), 0);
    assert_eq!(cpu.gpr(15), 0x1234_5673);
    assert_eq!(cpu.gpr(16), (-5i32) as u32);
    assert_eq!(cpu.gpr(17), 0x0000_5008);
    assert_eq!(cpu.gpr(18), 0x0000_FFFF);
    assert_eq!(cpu.gpr(19), 0x0000_F98F);
    assert_eq!(cpu.gpr(20), 0xFFFF_0000);
    assert_eq!(cpu.gpr(21), 1);
    assert_eq!(cpu.gpr(22), 0);
}

#[test]
fn signed_overflow_traps_on_add_addi_sub() {
    let mut bus = TestBus::default();
    let prog = [
        lui(8, 0x7FFF),
        ori(8, 8, 0xFFFF), // $t0 = i32::MAX
        addiu(9, 0, 1),
        add(10, 8, 9), // overflows -> ExcCode::Overflow, $t2 unchanged!
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = CpuMips::<InterpreterExecutor>::default();
    cpu.cp0_mut().write(cp0_reg::PRID, 1, 0x8000_2000); // EBase = 0x8000_2000
    cpu.set_gpr(10, 0xDEAD_BEEF);
    cpu.set_pc(0x1000);
    for _ in 0..4 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(10), 0xDEAD_BEEF);
    assert_eq!(cpu.pc(), 0x8000_2180);
    assert_eq!(cpu.cp0().epc(), 0x100C);
    assert_eq!(
        (cpu.cp0().cause() >> 2) & 0x1F,
        ExceptionCode::Overflow as u32
    );
    assert_ne!(cpu.cp0().status() & status::EXL, 0);

    // Also test ADDI and SUB overflow.
    cpu.reset();
    bus.load_program(0x2000, &[lui(8, 0x8000), addi(10, 8, -1)]);
    cpu.set_pc(0x2000);
    cpu.set_gpr(10, 0x1111_2222);
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(10), 0x1111_2222);
    assert_eq!(
        (cpu.cp0().cause() >> 2) & 0x1F,
        ExceptionCode::Overflow as u32
    );

    cpu.reset();
    bus.load_program(0x2100, &[lui(8, 0x8000), addiu(9, 0, 1), sub(10, 8, 9)]);
    cpu.set_pc(0x2100);
    cpu.set_gpr(10, 0x3333_4444);
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(10), 0x3333_4444);
    assert_eq!(
        (cpu.cp0().cause() >> 2) & 0x1F,
        ExceptionCode::Overflow as u32
    );
}

#[test]
fn shifts_rotates_and_allegrex_custom_ops() {
    let mut bus = TestBus::default();
    let prog = [
        lui(8, 0x89AB),
        ori(8, 8, 0xCDEF),
        sll(9, 8, 4),   // 0x9ABC_DEF0
        srl(10, 8, 4),  // 0x089A_BCDE
        sra(11, 8, 4),  // 0xF89A_BCDE
        rotr(12, 8, 8), // 0xEF89_ABCD
        addiu(13, 0, 12),
        sllv(14, 8, 13),  // 0xBCDE_F000
        srlv(15, 8, 13),  // 0x0008_9ABC
        srav(16, 8, 13),  // 0xFFF8_9ABC
        rotrv(17, 8, 13), // 0xDEF8_9ABC
        // Allegrex custom bit/min/max/cmov ops
        clz_allegrex(18, 10), // clz(0x089A_BCDE) = 4
        clo_allegrex(19, 11), // clo(0xF89A_BCDE) = 5
        clz_mips32(20, 0),    // clz(0) = 32
        clo_mips32(21, 0),    // clo(0) = 0
        seb(22, 8),           // sext8(0xEF) = 0xFFFF_FFEF
        seh(23, 8),           // sext16(0xCDEF) = 0xFFFF_CDEF
        wsbh(24, 8),          // 0xAB89_EFCD
        wsbw(25, 8),          // 0xEFCD_AB89
        bitrev(26, 8),        // 0x89AB_CDEF.reverse_bits()
        min_op(27, 8, 10),    // signed min(-0x7654_3211, +0x089A_BCDE) = $t0
        max_op(28, 8, 10),    // signed max = $t2 (0x089A_BCDE)
        ext(29, 8, 8, 12),    // bits [19:8] of 0x89AB_CDEF = 0x0000_0BCD
        ori(30, 0, 0x0000),
        ins(30, 8, 4, 8), // insert low 8 bits (0xEF) at bit 4 -> 0x0000_0EF0
        movz(31, 12, 0),  // $zero == 0 -> $ra = $t4 (0xEF89_ABCD)
        movn(31, 9, 13),  // $t5 != 0 -> $ra = $t1 (0x9ABC_DEF0)
        sync(),
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    cpu.step_block(&mut bus, prog.len() as u32);

    assert_eq!(cpu.gpr(9), 0x9ABC_DEF0);
    assert_eq!(cpu.gpr(10), 0x089A_BCDE);
    assert_eq!(cpu.gpr(11), 0xF89A_BCDE);
    assert_eq!(cpu.gpr(12), 0xEF89_ABCD);
    assert_eq!(cpu.gpr(14), 0xBCDE_F000);
    assert_eq!(cpu.gpr(15), 0x0008_9ABC);
    assert_eq!(cpu.gpr(16), 0xFFF8_9ABC);
    assert_eq!(cpu.gpr(17), 0xDEF8_9ABC);
    assert_eq!(cpu.gpr(18), 4);
    assert_eq!(cpu.gpr(19), 5);
    assert_eq!(cpu.gpr(20), 32);
    assert_eq!(cpu.gpr(21), 0);
    assert_eq!(cpu.gpr(22), 0xFFFF_FFEF);
    assert_eq!(cpu.gpr(23), 0xFFFF_CDEF);
    assert_eq!(cpu.gpr(24), 0xAB89_EFCD);
    assert_eq!(cpu.gpr(25), 0xEFCD_AB89);
    assert_eq!(cpu.gpr(26), 0x89AB_CDEFu32.reverse_bits());
    assert_eq!(cpu.gpr(27), 0x89AB_CDEF);
    assert_eq!(cpu.gpr(28), 0x089A_BCDE);
    assert_eq!(cpu.gpr(29), 0x0000_0BCD);
    assert_eq!(cpu.gpr(30), 0x0000_0EF0);
    assert_eq!(cpu.gpr(31), 0x9ABC_DEF0);
}

#[test]
fn multiply_divide_madd_msub_edge_cases() {
    let mut bus = TestBus::default();
    let prog = [
        addiu(8, 0, -100),
        addiu(9, 0, 7),
        mult(8, 9), // -700 -> hi=-1, lo=-700
        mfhi(10),
        mflo(11),
        madd(9, 9), // -700 + 49 = -651
        mflo(12),
        msub(8, 9), // -651 - (-700) = +49
        mfhi(13),
        mflo(14),
        mul(15, 8, 9), // -700 in $t7, HI/LO untouched
        div(8, 9),     // -100 / 7 = -14 rem -2
        mflo(16),
        mfhi(17),
        divu(9, 0), // divu by zero safe (no panic!)
        mflo(18),
        mfhi(19),
        lui(20, 0x8000), // i32::MIN
        addiu(21, 0, -1),
        div(20, 21), // i32::MIN / -1 safe (no panic!)
        mflo(22),
        mfhi(23),
        // Test SPECIAL2 encodings as well
        mtlo(0),
        mthi(0),
        madd_sp2(9, 9), // +49
        msub_sp2(9, 8), // 49 - (-700) = 749
        mflo(24),
        // Unsigned maddu/msubu + multu
        lui(25, 0x8000),
        multu(25, 9), // 0x8000_0000 * 7 = 0x3_8000_0000
        maddu(25, 9), // 0x7_0000_0000
        msubu(25, 9), // 0x3_8000_0000
        mfhi(26),
        mflo(27),
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    cpu.step_block(&mut bus, prog.len() as u32);

    assert_eq!(cpu.gpr(10), u32::MAX);
    assert_eq!(cpu.gpr(11), (-700i32) as u32);
    assert_eq!(cpu.gpr(12), (-651i32) as u32);
    assert_eq!(cpu.gpr(13), 0);
    assert_eq!(cpu.gpr(14), 49);
    assert_eq!(cpu.gpr(15), (-700i32) as u32);
    assert_eq!(cpu.gpr(16), (-14i32) as u32);
    assert_eq!(cpu.gpr(17), (-2i32) as u32);
    assert_eq!(cpu.gpr(18), u32::MAX);
    assert_eq!(cpu.gpr(19), 7);
    assert_eq!(cpu.gpr(22), 0x8000_0000);
    assert_eq!(cpu.gpr(23), 0);
    assert_eq!(cpu.gpr(24), 749);
    assert_eq!(cpu.gpr(26), 3);
    assert_eq!(cpu.gpr(27), 0x8000_0000);
}

#[test]
fn branch_delay_slots_and_branch_likely_nullification() {
    let mut bus = TestBus::default();
    let prog = [
        addiu(8, 0, 1), // 0x1000: $t0 = 1
        addiu(9, 0, 2), // 0x1004: $t1 = 2
        // Branch-likely NOT taken -> delay slot MUST be nullified!
        beql(8, 9, 2),     // 0x1008: not taken -> skips 0x100C, lands at 0x1010
        addiu(10, 0, 999), // 0x100C: NULLIFIED! ($t2 must remain 0)
        // Branch-likely TAKEN -> delay slot MUST execute!
        bnel(8, 9, 1),    // 0x1010: taken -> delay at 0x1014, lands at 0x1018
        addiu(11, 0, 42), // 0x1014: EXECUTED! ($t3 = 42)
        // Normal branch NOT taken -> delay slot STILL executes!
        beq(8, 9, 2),     // 0x1018: not taken -> delay 0x101C runs, then 0x1020
        addiu(12, 0, 77), // 0x101C: EXECUTED! ($t4 = 77)
        // BGEZALL not taken (negative) -> sets $ra = PC+8, nullifies delay slot!
        addiu(13, 0, -1),  // 0x1020: $t5 = -1
        bgezall(13, 2),    // 0x1024: not taken -> $ra = 0x102C, skips 0x1028
        addiu(14, 0, 888), // 0x1028: NULLIFIED! ($t6 must remain 0)
        // JALR with same reg (`jalr $t7, $t7`): jumps to old $t7 while storing return addr!
        addiu(15, 0, 0x1040), // 0x102C: $t7 = 0x1040
        jalr(15, 15),         // 0x1030: target = 0x1040, $t7 = 0x1038
        addiu(16, 0, 55),     // 0x1034: delay slot -> $s0 = 55
        addiu(17, 0, 111),    // 0x1038: skipped
        NOP,                  // 0x103C
        addiu(18, 0, 222),    // 0x1040: landed! -> $s2 = 222
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    // Run exact cycle count to reach 0x1044:
    // 0x1000(1), 1004(2), 1008 beql nt(3), 1010 bnel t(4), 1014(5), 1018 beq nt(6),
    // 101C(7), 1020(8), 1024 bgezall nt(9), 102C(10), 1030 jalr(11), 1034(12), 1040(13).
    cpu.step_block(&mut bus, 13);

    assert_eq!(cpu.pc(), 0x1044);
    assert_eq!(cpu.gpr(10), 0);
    assert_eq!(cpu.gpr(11), 42);
    assert_eq!(cpu.gpr(12), 77);
    assert_eq!(cpu.gpr(31), 0x102C);
    assert_eq!(cpu.gpr(14), 0);
    assert_eq!(cpu.gpr(15), 0x1038);
    assert_eq!(cpu.gpr(16), 55);
    assert_eq!(cpu.gpr(17), 0);
    assert_eq!(cpu.gpr(18), 222);
}

#[test]
fn unaligned_lwl_lwr_swl_swr_all_four_alignments_and_ll_sc() {
    let mut bus = TestBus::default();
    let expected: u32 = 0x1122_3344;

    // Test unaligned SWL+SWR and LWL+LWR for every alignment 0, 1, 2, 3!
    for align in 0..4u32 {
        let base_addr = 0x4000u32 + align;
        // Fill sentinel guard bytes around target range.
        for a in 0x3FFCu32..0x4010u32 {
            bus.write8(a, 0xAA);
        }

        let prog = [
            lui(8, 0x1122),
            ori(8, 8, 0x3344),             // $t0 = 0x1122_3344
            addiu(9, 0, base_addr as i16), // $t1 = base_addr
            swl(8, 3, 9),                  // unaligned store left
            swr(8, 0, 9),                  // unaligned store right
            addiu(10, 0, 0x5555),          // poison dest reg
            lwl(10, 3, 9),                 // unaligned load left
            lwr(10, 0, 9),                 // unaligned load right
        ];
        bus.load_program(0x1000, &prog);

        let mut cpu = AllegrexCpu::new();
        cpu.set_pc(0x1000);
        cpu.step_block(&mut bus, prog.len() as u32);

        assert_eq!(cpu.gpr(10), expected, "LWL/LWR mismatch at align {align}");
        // Verify exact little-endian bytes written and surrounding sentinel bytes untouched!
        assert_eq!(
            bus.read8(base_addr - 1),
            0xAA,
            "before guard corrupted at align {align}"
        );
        assert_eq!(bus.read8(base_addr), 0x44);
        assert_eq!(bus.read8(base_addr + 1), 0x33);
        assert_eq!(bus.read8(base_addr + 2), 0x22);
        assert_eq!(bus.read8(base_addr + 3), 0x11);
        assert_eq!(
            bus.read8(base_addr + 4),
            0xAA,
            "after guard corrupted at align {align}"
        );
    }

    // Test LL/SC success and failure when reservation cleared.
    bus.write32(0x5000, 0xCAFE_BABE);
    let ll_prog = [
        addiu(8, 0, 0x5000),
        ll(9, 0, 8), // $t1 = 0xCAFE_BABE, ll_bit = true
        addiu(10, 0, 0x1234),
        sc(10, 0, 8), // succeeds -> mem[0x5000] = 0x1234, $t2 = 1, ll_bit = false
        addiu(11, 0, 0x5678),
        sc(11, 0, 8), // fails -> mem unchanged, $t3 = 0
    ];
    bus.load_program(0x2000, &ll_prog);
    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x2000);
    cpu.step_block(&mut bus, ll_prog.len() as u32);

    assert_eq!(cpu.gpr(9), 0xCAFE_BABE);
    assert_eq!(cpu.gpr(10), 1);
    assert_eq!(cpu.gpr(11), 0);
    assert_eq!(bus.read32(0x5000), 0x1234);
}

#[test]
fn cp0_timer_irq_eret_wait_and_psp_syscall_delay_slot_stub() {
    // 1. Test PSP import stub pattern: `jal stub; nop` where stub is `jr $ra; syscall 0x2001`!
    let mut bus = TestBus {
        syscall_mode: SyscallAction::Continue,
        ..Default::default()
    };
    let main_prog = [
        addiu(4, 0, 100), // 0x1000: $a0 = 100
        jal(0x1020),      // 0x1004: call import stub
        NOP,              // 0x1008: delay slot
        addu(5, 2, 4),    // 0x100C: $a1 = $v0 + $a0 = 0x2065 + 100 = 0x20C9
    ];
    let stub_prog = [
        jr(31),          // 0x1020: jr $ra
        syscall(0x2001), // 0x1024: IN DELAY SLOT!
    ];
    bus.load_program(0x1000, &main_prog);
    bus.load_program(0x1020, &stub_prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    cpu.step_block(&mut bus, 6);

    assert_eq!(bus.syscall_log, vec![0x2001]);
    assert_eq!(cpu.gpr(2), 0x2001 + 100);
    assert_eq!(cpu.gpr(5), 0x2001 + 200);
    assert_eq!(cpu.pc(), 0x1010);
    assert!(!cpu.in_delay_slot());

    // 2. Test CP0 Count/Compare timer IRQ + WAIT wakeup + ERET return!
    let mut bus2 = TestBus::default();
    let timer_prog = [
        mtc0(0, cp0_reg::COUNT as u32, 0), // Count = 0
        addiu(8, 0, 20),
        mtc0(8, cp0_reg::COMPARE as u32, 0), // Compare = 20
        lui(9, 0x0000),
        ori(9, 9, (status::IM7 | status::IE) as u16),
        mtc0(9, cp0_reg::STATUS as u32, 0), // Enable IM7 + IE
        wait(),                             // Halt until timer IRQ fires at Count == 20!
        addiu(10, 0, 0x777),                // Resumed here after ERET!
    ];
    // Exception handler at EBase(0x0000_2000) + 0x180 = 0x2180 (masked into 64 KiB TestBus)
    let handler = [
        mfc0(11, cp0_reg::CAUSE as u32, 0),  // Read Cause
        mtc0(0, cp0_reg::COMPARE as u32, 0), // Clear IP7
        addiu(12, 0, 0x999),                 // Mark handler ran
        eret(),                              // Return to EPC (after wait)
    ];
    bus2.load_program(0x1000, &timer_prog);
    bus2.load_program(0x2180, &handler);

    let mut cpu2 = AllegrexCpu::new();
    cpu2.cp0_mut().write(cp0_reg::PRID, 1, 0x8000_2000);
    cpu2.set_pc(0x1000);
    cpu2.step_block(&mut bus2, 40);

    assert_ne!(cpu2.gpr(11) & cause::IP7, 0);
    assert_eq!(cpu2.gpr(12), 0x999);
    assert_eq!(cpu2.gpr(10), 0x777);
    assert!(!cpu2.halted());
}

#[test]
fn disassembler_and_serde_guest_only_snapshot() {
    assert_eq!(disassemble_word(0x1000, NOP).format_text(), "nop");
    assert_eq!(
        disassemble_word(0x1000, addiu(2, 4, 16)).format_text(),
        "addiu $v0, $a0, 16"
    );
    assert_eq!(
        disassemble_word(0x1000, rotr(8, 9, 5)).format_text(),
        "rotr $t0, $t1, 5"
    );
    assert_eq!(
        disassemble_word(0x1000, bitrev(8, 9)).format_text(),
        "bitrev $t0, $t1"
    );
    assert_eq!(
        disassemble_word(0x1000, wsbw(8, 9)).format_text(),
        "wsbw $t0, $t1"
    );
    assert_eq!(
        disassemble_word(0x1000, cop1_s(0x00, 1, 2, 3)).format_text(),
        "add.s $f1, $f2, $f3"
    );
    assert_eq!(
        disassemble_word(
            0x1000,
            vfpu6(0, 4, vfpu_mtx(2), vfpu_mtx(0) ^ 0x20, vfpu_mtx(1))
        )
        .format_text(),
        "vmmul.q M200.q, M000.q, M100.q"
    );
    assert_eq!(
        disassemble_word(
            0x1000,
            vfpu6(3, 4, vfpu_col(2, 0, 0), vfpu_mtx(0), vfpu_col(1, 0, 0))
        )
        .format_text(),
        "vtfm4.q C200.q, M000.q, C100.q"
    );

    #[cfg(feature = "serde")]
    {
        let mut bus = TestBus::default();
        bus.load_program(0x1000, &[addiu(8, 0, 42), lui(9, 0xABCD)]);
        let mut cpu = AllegrexCpu::new();
        cpu.set_pc(0x1000);
        cpu.fpu_mut().write_f32(3, 1.5);
        cpu.vfpu_mut()
            .write_s_bits(vfpu_s(1, 2, 3) as u8, 3.25f32.to_bits());
        cpu.step_block(&mut bus, 2);
        assert!(cpu.executor().misses() > 0);

        let json = serde_json::to_string(&cpu).expect("serialize CpuMips");
        let mut restored: AllegrexCpu = serde_json::from_str(&json).expect("deserialize CpuMips");

        assert_eq!(cpu, restored);
        assert_eq!(restored.gpr(8), 42);
        assert_eq!(restored.gpr(9), 0xABCD_0000);
        assert_eq!(restored.fpu().read_f32(3), 1.5);
        assert_eq!(
            f32::from_bits(restored.vfpu().read_s_bits(vfpu_s(1, 2, 3) as u8)),
            3.25
        );
        // Caches must NOT have been persisted; restored cache starts cold and rebuilds cleanly!
        assert_eq!(restored.executor().hits(), 0);
        assert_eq!(restored.executor().misses(), 0);
        restored.set_pc(0x1000);
        restored.step_block(&mut bus, 2);
        assert_eq!(restored.executor().misses(), 1);
    }
}

#[test]
fn all_branch_and_branch_likely_opcodes_taken_and_not_taken() {
    // Helper to test a single branch instruction with a given rs/rt value.
    let run_branch = |branch_insn: u32, rs_val: u32, rt_val: u32| -> (u32, u32, u32, u32) {
        let mut bus = TestBus::default();
        let prog = [
            branch_insn,       // 0x1000: branch with word_off = 2 -> target = 0x100C
            addiu(10, 0, 111), // 0x1004: delay slot -> $t2 = 111 if executed
            addiu(11, 0, 222), // 0x1008: fallthrough -> $t3 = 222 if not taken
            addiu(12, 0, 333), // 0x100C: target -> $t4 = 333
        ];
        bus.load_program(0x1000, &prog);
        let mut cpu = AllegrexCpu::new();
        cpu.set_pc(0x1000);
        cpu.set_gpr(8, rs_val);
        cpu.set_gpr(9, rt_val);
        // Step 3 instructions max or until PC == 0x1010.
        for _ in 0..4 {
            if cpu.pc() == 0x1010 {
                break;
            }
            cpu.step(&mut bus);
        }
        (cpu.gpr(10), cpu.gpr(11), cpu.gpr(12), cpu.gpr(31))
    };

    // Normal branches: delay slot ALWAYS runs ($t2 == 111); $t3 == 0 if taken, 222 if not taken.
    assert_eq!(run_branch(beq(8, 9, 2), 5, 5), (111, 0, 333, 0));
    assert_eq!(run_branch(beq(8, 9, 2), 5, 6), (111, 222, 333, 0));
    assert_eq!(run_branch(bne(8, 9, 2), 5, 6), (111, 0, 333, 0));
    assert_eq!(run_branch(bne(8, 9, 2), 5, 5), (111, 222, 333, 0));
    assert_eq!(run_branch(blez(8, 2), 0, 0), (111, 0, 333, 0));
    assert_eq!(run_branch(blez(8, 2), (-1i32) as u32, 0), (111, 0, 333, 0));
    assert_eq!(run_branch(blez(8, 2), 1, 0), (111, 222, 333, 0));
    assert_eq!(run_branch(bgtz(8, 2), 1, 0), (111, 0, 333, 0));
    assert_eq!(run_branch(bgtz(8, 2), 0, 0), (111, 222, 333, 0));
    assert_eq!(run_branch(bltz(8, 2), (-5i32) as u32, 0), (111, 0, 333, 0));
    assert_eq!(run_branch(bltz(8, 2), 0, 0), (111, 222, 333, 0));
    assert_eq!(run_branch(bgez(8, 2), 0, 0), (111, 0, 333, 0));
    assert_eq!(
        run_branch(bgez(8, 2), (-1i32) as u32, 0),
        (111, 222, 333, 0)
    );
    assert_eq!(
        run_branch(bltzal(8, 2), (-1i32) as u32, 0),
        (111, 0, 333, 0x1008)
    );
    assert_eq!(run_branch(bltzal(8, 2), 0, 0), (111, 222, 333, 0x1008));
    assert_eq!(run_branch(bgezal(8, 2), 0, 0), (111, 0, 333, 0x1008));
    assert_eq!(
        run_branch(bgezal(8, 2), (-1i32) as u32, 0),
        (111, 222, 333, 0x1008)
    );

    // Branch-likely: delay slot runs ($t2 == 111) when TAKEN, NULLIFIED ($t2 == 0) when NOT TAKEN!
    assert_eq!(run_branch(beql(8, 9, 2), 5, 5), (111, 0, 333, 0));
    assert_eq!(run_branch(beql(8, 9, 2), 5, 6), (0, 222, 333, 0));
    assert_eq!(run_branch(bnel(8, 9, 2), 5, 6), (111, 0, 333, 0));
    assert_eq!(run_branch(bnel(8, 9, 2), 5, 5), (0, 222, 333, 0));
    assert_eq!(run_branch(blezl(8, 2), 0, 0), (111, 0, 333, 0));
    assert_eq!(run_branch(blezl(8, 2), 1, 0), (0, 222, 333, 0));
    assert_eq!(run_branch(bgtzl(8, 2), 1, 0), (111, 0, 333, 0));
    assert_eq!(run_branch(bgtzl(8, 2), 0, 0), (0, 222, 333, 0));
    assert_eq!(run_branch(bltzl(8, 2), (-1i32) as u32, 0), (111, 0, 333, 0));
    assert_eq!(run_branch(bltzl(8, 2), 0, 0), (0, 222, 333, 0));
    assert_eq!(run_branch(bgezl(8, 2), 0, 0), (111, 0, 333, 0));
    assert_eq!(run_branch(bgezl(8, 2), (-1i32) as u32, 0), (0, 222, 333, 0));
    assert_eq!(
        run_branch(bltzall(8, 2), (-1i32) as u32, 0),
        (111, 0, 333, 0x1008)
    );
    assert_eq!(run_branch(bltzall(8, 2), 0, 0), (0, 222, 333, 0x1008));
    assert_eq!(run_branch(bgezall(8, 2), 0, 0), (111, 0, 333, 0x1008));
    assert_eq!(
        run_branch(bgezall(8, 2), (-1i32) as u32, 0),
        (0, 222, 333, 0x1008)
    );
}

#[test]
fn cp0_registers_break_syscall_modes_and_external_irq() {
    let mut bus = TestBus {
        syscall_mode: SyscallAction::Yield,
        break_mode: SyscallAction::Exception,
        ..Default::default()
    };

    let prog = [
        // PRId is read-only; EBase masks to 0x8000_0000 | (val & 0x3FFF_F000).
        addiu(8, 0, 1234),
        mtc0(8, cp0_reg::PRID as u32, 0),
        mfc0(9, cp0_reg::PRID as u32, 0),
        lui(10, 0xFFFF),
        ori(10, 10, 0xFFFF),
        mtc0(10, cp0_reg::PRID as u32, 1), // EBase -> 0xBFFF_F000
        mfc0(11, cp0_reg::PRID as u32, 1),
        // Syscall returning Yield exits step_block immediately!
        syscall(0x42),
        addiu(12, 0, 999), // should NOT execute until next step_block!
        break_op(0x7),     // triggers hardware Breakpoint exception!
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    let c1 = cpu.step_block(&mut bus, 20);
    assert_eq!(c1, 8); // yielded right on syscall!
    assert_eq!(
        cpu.gpr(9),
        wasmulator_cpu_mips_allegrex::Cp0State::DEFAULT_PRID
    );
    assert_eq!(cpu.gpr(11), 0xBFFF_F000);
    assert_eq!(cpu.gpr(12), 0);
    assert_eq!(bus.syscall_log, vec![0x42]);

    // Resume: runs addiu $t4 = 999, then `break 0x7` -> hardware Breakpoint exception.
    cpu.cp0_mut().write(cp0_reg::PRID, 1, 0x8000_3000);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(12), 999);
    cpu.step(&mut bus);
    assert_eq!(bus.break_log, vec![0x7]);
    assert_eq!(cpu.pc(), 0x8000_3180);
    assert_eq!(
        (cpu.cp0().cause() >> 2) & 0x1F,
        ExceptionCode::Breakpoint as u32
    );

    // Test external IRQ (`bus.irq = true`) with `Cause.IV = 1` -> vector `+0x200`!
    cpu.reset();
    cpu.cp0_mut().write(cp0_reg::PRID, 1, 0x8000_4000);
    cpu.cp0_mut().write(cp0_reg::CAUSE, 0, cause::IV);
    cpu.cp0_mut().set_status(status::IE | status::IM2);
    cpu.set_pc(0x1000);
    bus.irq = true;
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x8000_4200);
    assert_eq!(cpu.cp0().epc(), 0x1000);
    assert_eq!(
        (cpu.cp0().cause() >> 2) & 0x1F,
        ExceptionCode::Interrupt as u32
    );
    assert_ne!(cpu.cp0().cause() & cause::IP2, 0);

    // Test `SyscallAction::Halt`.
    cpu.reset();
    bus.irq = false;
    bus.syscall_mode = SyscallAction::Halt;
    bus.load_program(0x1000, &[syscall(0x99), addiu(8, 0, 55)]);
    cpu.set_pc(0x1000);
    let c2 = cpu.step_block(&mut bus, 10);
    assert_eq!(c2, 1);
    assert!(cpu.halted());
    assert_eq!(cpu.gpr(8), 0);
}
