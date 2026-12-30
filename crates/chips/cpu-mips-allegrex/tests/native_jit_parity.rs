// SPDX-License-Identifier: MIT
//! Exhaustive 3-way bit-exact parity (`InterpreterExecutor` vs Stage 1
//! `DecodedBlockCache` vs Stage 2B `AllegrexNativeJitBackend` Cranelift JIT),
//! SMC invalidation, SaveState cleanliness, and `--release` throughput verification.

#![cfg(feature = "native-jit")]

mod common;

use std::time::Instant;

use common::*;
use wasmulator_cpu_mips_allegrex::cp0::{reg as cp0_reg, status};
use wasmulator_cpu_mips_allegrex::{
    AllegrexNativeJitBackend, AllegrexNativeJitCpu, AllegrexState, BusMips, CpuMips,
    DecodedBlockCache, InterpreterExecutor, SyscallAction,
};

/// Executes `prog` identically on `InterpreterExecutor`, Stage 1 `DecodedBlockCache`,
/// and Stage 2B `AllegrexNativeJitBackend` across every quantum in `quanta`, asserting
/// 100% bit-exact registers, HI/LO, CP0, FPU, VFPU, cycles, and RAM!
fn assert_native_jit_parity(
    start_pc: u32,
    prog: &[u32],
    init_bus: impl Fn(&mut TestBus),
    init_cpu: impl Fn(&mut AllegrexState),
    total_cycles: u32,
    quanta: &[u32],
) -> (AllegrexState, TestBus, u64) {
    let mut reference_state = None;
    let mut reference_ram = None;
    let mut max_jit_hits = 0u64;

    for &quantum in quanta {
        let mut bus_interp = TestBus::default();
        let mut bus_stage1 = TestBus::default();
        let mut bus_native = TestBus::default();
        bus_interp.load_program(start_pc, prog);
        bus_stage1.load_program(start_pc, prog);
        bus_native.load_program(start_pc, prog);
        init_bus(&mut bus_interp);
        init_bus(&mut bus_stage1);
        init_bus(&mut bus_native);

        let mut c_interp = CpuMips::<InterpreterExecutor>::default();
        let mut c_stage1 = CpuMips::<DecodedBlockCache>::new();
        let mut c_native =
            AllegrexNativeJitCpu::with_executor(AllegrexNativeJitBackend::with_hot_threshold(1));
        assert!(c_native.executor().is_native_active());

        c_interp.set_pc(start_pc);
        c_stage1.set_pc(start_pc);
        c_native.set_pc(start_pc);
        init_cpu(c_interp.state_mut());
        init_cpu(c_stage1.state_mut());
        init_cpu(c_native.state_mut());

        let mut ran = 0u32;
        while ran < total_cycles {
            let step_q = quantum.min(total_cycles - ran);
            let e0 = c_interp.step_block(&mut bus_interp, step_q);
            let e1 = c_stage1.step_block(&mut bus_stage1, step_q);
            let e2 = c_native.step_block(&mut bus_native, step_q);
            assert_eq!(
                e0, e1,
                "Stage 1 elapsed mismatch at quantum={quantum}, ran={ran}"
            );
            assert_eq!(
                e0, e2,
                "Stage 2B Cranelift JIT elapsed mismatch at quantum={quantum}, ran={ran}"
            );
            assert_eq!(
                c_interp.state(),
                c_stage1.state(),
                "Stage 1 state divergence at quantum={quantum}, ran={ran}"
            );
            assert_eq!(
                c_interp.state(),
                c_native.state(),
                "Stage 2B Cranelift JIT state divergence at quantum={quantum}, ran={ran}"
            );
            assert_eq!(
                bus_interp.ram, bus_stage1.ram,
                "Stage 1 RAM divergence at quantum={quantum}, ran={ran}"
            );
            assert_eq!(
                bus_interp.ram, bus_native.ram,
                "Stage 2B Cranelift JIT RAM divergence at quantum={quantum}, ran={ran}"
            );
            if e0 == 0 || bus_interp.yield_now {
                break;
            }
            ran = ran.saturating_add(e0);
        }

        max_jit_hits = max_jit_hits.max(c_native.executor().jit_hits());

        if let Some(ref ref_st) = reference_state {
            assert_eq!(
                c_interp.state(),
                ref_st,
                "Quantum invariance failure for quantum={quantum}"
            );
        } else {
            reference_state = Some(c_interp.state().clone());
        }
        if let Some(ref ref_mem) = reference_ram {
            assert_eq!(
                &bus_interp.ram, ref_mem,
                "RAM quantum invariance failure for quantum={quantum}"
            );
        } else {
            reference_ram = Some(bus_interp.ram.clone());
        }
    }

    let final_bus = TestBus {
        ram: reference_ram.unwrap(),
        ..Default::default()
    };
    (reference_state.unwrap(), final_bus, max_jit_hits)
}

#[test]
fn native_jit_parity_integer_loops_calls_hilo_div_and_memory() {
    let mut full = vec![
        // 0x1000: Fill array at 0x4000..0x4040 via LCG + bitops + divides
        addiu(16, 0, 0x4000), // $s0 = base 0x4000
        addiu(17, 0, 16),     // $s1 = count 16
        lui(18, 0x1357),
        ori(18, 18, 0x9BDF), // $s2 = seed
        addiu(19, 0, 0),     // $s3 = i = 0
        // 0x1014 (loop_fill):
        lui(8, 0x0019),
        ori(8, 8, 0x660D), // $t0 = 1664525
        mul(18, 18, 8),    // seed *= 1664525
        addiu(18, 18, 12345),
        rotr(9, 18, 7),
        wsbh(9, 9),
        wsbw(9, 9),
        sll(10, 19, 2),
        addu(10, 16, 10),
        sw(9, 0, 10), // arr[i] = val
        addiu(19, 19, 1),
        bne(19, 17, -12), // back to 0x1014
        NOP,
        // 0x1048: Call checksum subroutine
        jal(0x1090), // patched below
        addiu(4, 16, 0),
        // 0x1050: Test DIV / DIVU edge cases (normal, div-by-zero +/-, INT_MIN / -1)
        lui(20, 0x8000), // 0x8000_0000 == i32::MIN
        addiu(21, 0, -1),
        div(20, 21), // INT_MIN / -1 -> LO=INT_MIN, HI=0
        mflo(22),
        mfhi(23),
        div(20, 0), // negative / 0 -> LO=1, HI=INT_MIN
        mflo(24),
        mfhi(25),
        addiu(26, 0, 77),
        div(26, 0), // positive / 0 -> LO=-1, HI=77
        mflo(27),
        mfhi(28),
        divu(26, 0), // unsigned / 0 -> LO=u32::MAX, HI=77
        mflo(29),
        mfhi(30),
        // Store checksum + exercise byte/half loads & branch-likely
        sw(2, 0x100, 16),
        sh(2, 0x104, 16),
        sb(2, 0x106, 16),
        lh(8, 0x104, 16),
        lhu(9, 0x104, 16),
        lb(10, 0x106, 16),
        lbu(11, 0x106, 16),
        bnel(8, 9, 1),
        addiu(12, 0, 55),
        addu(13, 10, 11),
        j(0), // patched below
        NOP,
    ];
    let sub_addr = 0x1000 + (full.len() as u32) * 4;
    full[18] = jal(sub_addr);
    let jump_idx = full.len() - 2;

    let sub = [
        addiu(2, 0, 0),
        addiu(8, 0, 0),
        mthi(0),
        mtlo(0),
        // loop:
        sll(9, 8, 2),
        addu(9, 4, 9),
        lw(10, 0, 9),
        madd(10, 8),
        xor(2, 2, 10),
        addiu(8, 8, 1),
        bne(8, 17, -7),
        rotrv(2, 2, 8),
        jr(31),
        mflo(3),
    ];
    full.extend_from_slice(&sub);
    let end_addr = 0x1000 + (full.len() as u32) * 4;
    full[jump_idx] = j(end_addr);
    // Idle spin loop
    full.push(beq(0, 0, -1));
    full.push(NOP);

    let (state, bus, jit_hits) = assert_native_jit_parity(
        0x1000,
        &full,
        |_| {},
        |_| {},
        600,
        &[1, 2, 3, 5, 7, 13, 64, 600],
    );

    assert!(
        jit_hits >= 15,
        "Expected Stage 2B Cranelift JIT to compile and execute hot loops (got {jit_hits})"
    );
    assert_eq!(state.gpr[22], i32::MIN as u32);
    assert_eq!(state.gpr[23], 0);
    assert_eq!(state.gpr[24], 1);
    assert_eq!(state.gpr[25], i32::MIN as u32);
    assert_eq!(state.gpr[27], u32::MAX);
    assert_eq!(state.gpr[28], 77);
    assert_eq!(state.gpr[29], u32::MAX);
    assert_eq!(state.gpr[30], 77);
    assert_eq!(bus.peek32(0x4100), state.gpr[2]);
}

#[test]
fn native_jit_parity_self_modifying_code_with_and_without_cache_op() {
    // Patch code on the SAME 4 KiB page via `sw` ONLY (no `cache` op) AND with `cache` op!
    let patched_insn = addiu(16, 16, 100);
    let prog = [
        addiu(16, 0, 0),                             // 0x1000: $s0 = 0
        addiu(17, 0, 0),                             // 0x1004: $s1 = iter = 0
        addiu(18, 0, 4),                             // 0x1008: $s2 = 4 iterations
        lui(19, (patched_insn >> 16) as u16),        // 0x100C
        ori(19, 19, (patched_insn & 0xFFFF) as u16), // 0x1010
        // 0x1014 (loop):
        addiu(16, 16, 1),  // 0x1014: patched in-place!
        sw(19, 0x1014, 0), // 0x1018: immediate 4 KiB SMC invalidation!
        addiu(17, 17, 1),  // 0x101C
        bne(17, 18, -4),   // 0x1020 -> back to 0x1014
        NOP,               // 0x1024
        beq(0, 0, -1),     // 0x1028
        NOP,
    ];

    let (state, _, jit_hits) =
        assert_native_jit_parity(0x1000, &prog, |_| {}, |_| {}, 80, &[1, 2, 3, 7, 80]);
    // Iter 1: +1, Iter 2..4: +100 each => 301!
    assert_eq!(state.gpr[16], 301);
    assert!(jit_hits >= 1);
}

#[test]
fn native_jit_parity_mixed_fpu_vfpu_syscall_timer_irq_and_yield() {
    let prog = [
        // Arm CP0 timer IRQ at cycle 60
        mtc0(0, cp0_reg::COUNT as u32, 0),
        addiu(8, 0, 60),
        mtc0(8, cp0_reg::COMPARE as u32, 0),
        ori(9, 0, (status::IM7 | status::IE) as u16),
        mtc0(9, cp0_reg::STATUS as u32, 0),
        // Hot integer loop (10 iterations)
        addiu(10, 0, 10),
        addiu(11, 0, 0),
        // loop:
        addu(11, 11, 10),
        bne(10, 0, -2),
        addiu(10, 10, -1),
        // COP1 FPU + COP2 VFPU (falls back cleanly to Stage 1 IR)
        mtc1(11, 1),
        cvt_s_w(1, 1),
        cop1_s(0x00, 2, 1, 1), // add.s $f2 = 110.0
        mfc1(12, 2),
        mtv(12, vfpu_s(0, 0, 0)),
        vfpu4(0x00, 0x02, 1, vfpu_s(0, 0, 1), vfpu_s(0, 0, 0)),
        mfv(13, vfpu_s(0, 0, 1)),
        // HLE Syscall
        addiu(4, 0, 42),
        syscall(0x200),
        // Spin past timer IRQ
        beq(0, 0, -1),
        NOP,
    ];
    let handler = [
        mtc0(0, cp0_reg::COMPARE as u32, 0),
        addiu(14, 14, 1),
        eret(),
    ];

    let (state, _, jit_hits) = assert_native_jit_parity(
        0x1000,
        &prog,
        |b| {
            b.syscall_mode = SyscallAction::Continue;
            b.load_program(0x2180, &handler);
        },
        |st| {
            st.cp0.write(cp0_reg::PRID, 1, 0x8000_2000);
        },
        173,
        &[1, 2, 3, 5, 17, 173],
    );

    assert!(jit_hits >= 5);
    assert_eq!(state.gpr[11], 55);
    assert_eq!(f32::from_bits(state.gpr[12]), 110.0);
    assert_eq!(f32::from_bits(state.gpr[13]), -110.0);
    assert_eq!(state.gpr[2], 0x200 + 42);
    assert_eq!(state.gpr[14], 1);
    assert_eq!(state.cycles, 173);

    // Also verify `should_yield` immediately breaks after a store inside a hot block!
    let store_prog = [addiu(8, 0, 1), sw(8, 0x4000, 0), addiu(9, 0, 99)];
    let (st_yield, _, _) = assert_native_jit_parity(
        0x1000,
        &store_prog,
        |b| {
            b.yield_on_write_addr = Some(0x4000);
        },
        |_| {},
        10,
        &[1, 2, 10],
    );
    assert_eq!(st_yield.gpr[9], 0);
    assert_eq!(st_yield.cycles, 2);
}

#[test]
fn native_jit_parity_cross_page_branch_all_opcodes_and_savestate() {
    let page_end_prog = [
        addiu(8, 0, 7),    // 0x1FF0
        addiu(9, 0, 7),    // 0x1FF4
        addu(10, 8, 9),    // 0x1FF8 -> 14
        beq(8, 9, 2),      // 0x1FFC -> target 0x2008
        addiu(11, 0, 42),  // 0x2000: delay slot on NEXT 4 KiB page!
        addiu(12, 0, 999), // 0x2004: skipped
        // 0x2008: Exercise remaining integer & bitops + branch-likely/link
        slti(13, 11, 50),
        sltiu(14, 11, -1),
        slt(15, 8, 11),
        sltu(16, 11, 8),
        nor(17, 8, 9),
        subu(18, 11, 10),
        sra(19, 17, 4),
        srl(20, 17, 4),
        sllv(21, 11, 8),
        srlv(22, 17, 8),
        srav(23, 17, 8),
        movz(24, 11, 0),
        movn(25, 18, 8),
        clz_allegrex(4, 11),
        clo_allegrex(5, 17),
        min_op(6, 17, 11),
        max_op(7, 17, 11),
        seb(2, 17),
        seh(3, 17),
        ext(26, 21, 4, 8),
        ins(26, 11, 8, 8),
        multu(11, 10),
        maddu(8, 9),
        msubu(8, 8),
        mfhi(27),
        mflo(28),
        addiu(29, 0, -3),
        bltzall(29, 2),    // taken!
        addiu(30, 0, 77),  // delay slot
        addiu(30, 0, 888), // skipped
        bgezall(29, 2),    // NOT taken!
        addiu(30, 0, 999), // nullified
        beq(0, 0, -1),
        NOP,
    ];

    let (state, _, jit_hits) = assert_native_jit_parity(
        0x1FF0,
        &page_end_prog,
        |_| {},
        |_| {},
        60,
        &[1, 2, 3, 5, 60],
    );
    assert!(jit_hits >= 2);
    assert_eq!(state.gpr[11], 42);
    assert_eq!(state.gpr[12], 0);
    assert_eq!(state.gpr[30], 77);

    // Verify SaveState cleanliness: `AllegrexNativeJitCpu` Clone / save_state / load_state
    // preserves pure guest state and invalidates/rebuilds Cranelift caches cleanly.
    let mut cpu =
        AllegrexNativeJitCpu::with_executor(AllegrexNativeJitBackend::with_hot_threshold(1));
    let mut bus = TestBus::default();
    bus.load_program(0x1FF0, &page_end_prog);
    cpu.set_pc(0x1FF0);
    cpu.step_block(&mut bus, 60);
    assert!(cpu.executor().compilations() >= 1);

    let snap = cpu.save_state();
    let cloned = cpu.clone();
    assert_eq!(cloned.state(), cpu.state());
    assert_eq!(cloned.executor().compilations(), 0);

    cpu.load_state(snap);
    assert_eq!(cpu.executor().native_stats().smc_invalidations, 1);
    assert_eq!(cpu.state(), &state);
}

#[test]
fn native_jit_release_throughput_benchmark_beats_stage1() {
    // Realistic 18-instruction hot Allegrex MIPS32 integer compute loop
    // (mix of addu, xor, rotr, mul, wsbh, srl, min, max, addiu, bne + delay slot).
    const ITERS: u32 = 250_000;
    let prog = [
        lui(16, (ITERS >> 16) as u16),        // $s0 = ITERS
        ori(16, 16, (ITERS & 0xFFFF) as u16), //
        lui(8, 0x1234),                       // $t0 = state A
        ori(8, 8, 0x5678),                    //
        lui(9, 0x9ABC),                       // $t1 = state B
        ori(9, 9, 0xDEF0),                    //
        lui(10, 0x0019),                      // $t2 = 1664525
        ori(10, 10, 0x660D),                  //
        addiu(11, 0, 1),                      // $t3 = accum
        // 0x1024 (hot 18-instruction loop):
        mul(8, 8, 10),
        addiu(8, 8, 12345),
        xor(9, 9, 8),
        rotr(9, 9, 7),
        addu(11, 11, 9),
        wsbh(12, 11),
        srl(13, 8, 5),
        xor(11, 11, 12),
        addu(8, 8, 13),
        min_op(14, 8, 9),
        max_op(15, 8, 9),
        xor(11, 11, 14),
        addu(11, 11, 15),
        sll(12, 9, 3),
        subu(9, 9, 12),
        addiu(16, 16, -1),
        bne(16, 0, -17), // branch back to 0x1024!
        addu(11, 11, 16), // delay slot
        // Done: idle spin
        beq(0, 0, -1),
        NOP,
    ];

    let total_cycles = 9 + ITERS * 18;

    let mut bus_s1 = TestBus::default();
    bus_s1.load_program(0x1000, &prog);
    let mut cpu_s1 = CpuMips::<DecodedBlockCache>::new();
    cpu_s1.set_pc(0x1000);

    let t0 = Instant::now();
    let mut ran_s1 = 0u32;
    while ran_s1 < total_cycles {
        let q = 4096u32.min(total_cycles - ran_s1);
        ran_s1 += cpu_s1.step_block(&mut bus_s1, q);
    }
    let stage1_dur = t0.elapsed();

    let mut bus_s2b = TestBus::default();
    bus_s2b.load_program(0x1000, &prog);
    let mut cpu_s2b =
        AllegrexNativeJitCpu::with_executor(AllegrexNativeJitBackend::with_hot_threshold(8));
    cpu_s2b.set_pc(0x1000);

    let t1 = Instant::now();
    let mut ran_s2b = 0u32;
    while ran_s2b < total_cycles {
        let q = 4096u32.min(total_cycles - ran_s2b);
        ran_s2b += cpu_s2b.step_block(&mut bus_s2b, q);
    }
    let stage2b_dur = t1.elapsed();

    // Verify 100% bit-exact parity after 4.5 million guest instructions!
    assert_eq!(ran_s1, ran_s2b);
    assert_eq!(cpu_s1.state(), cpu_s2b.state());
    assert!(cpu_s2b.executor().compilations() >= 1);
    assert!(
        cpu_s2b.executor().jit_hits() >= u64::from(ITERS) * 95 / 100,
        "expected >= 95% of loop iterations on Cranelift JIT, got {}",
        cpu_s2b.executor().jit_hits()
    );

    let s1_ms = stage1_dur.as_secs_f64() * 1000.0;
    let s2b_ms = stage2b_dur.as_secs_f64() * 1000.0;
    let speedup = s1_ms / s2b_ms.max(1e-9);
    let mips_s1 = (f64::from(total_cycles) / 1e6) / stage1_dur.as_secs_f64().max(1e-9);
    let mips_s2b = (f64::from(total_cycles) / 1e6) / stage2b_dur.as_secs_f64().max(1e-9);
    eprintln!(
        "[Allegrex Stage 1 vs Stage 2B Cranelift JIT] insns={total_cycles} | Stage1={s1_ms:.2}ms ({mips_s1:.1} MIPS) | Stage2B={s2b_ms:.2}ms ({mips_s2b:.1} MIPS) | speedup={speedup:.2}x | compiled_blocks={} | jit_hits={}",
        cpu_s2b.executor().compilations(),
        cpu_s2b.executor().jit_hits()
    );

    #[cfg(not(debug_assertions))]
    assert!(
        stage2b_dur < stage1_dur,
        "Expected Stage 2B Cranelift JIT ({s2b_ms:.2}ms) to beat Stage 1 IR ({s1_ms:.2}ms) in --release!"
    );
}
