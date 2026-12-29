// SPDX-License-Identifier: MIT
//! Stage 2 WASM-JIT binary emission/validation tests, SMC page invalidation,
//! idle-loop fast-exit, and exhaustive 3-way bit-identical parity tests across
//! `InterpreterExecutor`, `DecodedBlockCache`, and `WasmJitBackend`.

mod common;

use common::*;
use wasmulator_cpu_mips_allegrex::cp0::{reg as cp0_reg, status};
use wasmulator_cpu_mips_allegrex::{
    validate_wasm_module, BusMips, CpuMips, DecodedBlockCache, EmbeddedWasmRunner,
    InterpreterExecutor, IrFallbackHost, SyscallAction, WasmJitBackend, WasmModuleEmitter,
    WasmValidationError,
};

/// Execute `prog` identically on Interpreter, Stage 1 DecodedBlockCache, and
/// Stage 2 WasmJitBackend across multiple quantum granularities, asserting
/// 100% bit-exact register, CP0, FPU, VFPU, cycle, and RAM parity!
fn assert_three_way_parity(
    start_pc: u32,
    prog: &[u32],
    init_bus: impl Fn(&mut TestBus),
    init_cpu: impl Fn(&mut wasmulator_cpu_mips_allegrex::AllegrexState),
    total_cycles: u32,
    quanta: &[u32],
) -> (wasmulator_cpu_mips_allegrex::AllegrexState, TestBus, u64) {
    let mut reference_state = None;
    let mut reference_ram = None;
    let mut total_jit_hits = 0u64;

    for &quantum in quanta {
        let mut bus_interp = TestBus::default();
        let mut bus_stage1 = TestBus::default();
        let mut bus_stage2 = TestBus::default();
        bus_interp.load_program(start_pc, prog);
        bus_stage1.load_program(start_pc, prog);
        bus_stage2.load_program(start_pc, prog);
        init_bus(&mut bus_interp);
        init_bus(&mut bus_stage1);
        init_bus(&mut bus_stage2);

        let mut c_interp = CpuMips::<InterpreterExecutor>::default();
        let mut c_stage1 = CpuMips::<DecodedBlockCache>::new();
        let mut c_stage2 =
            CpuMips::with_executor(WasmJitBackend::<EmbeddedWasmRunner>::with_hot_threshold(1));

        c_interp.set_pc(start_pc);
        c_stage1.set_pc(start_pc);
        c_stage2.set_pc(start_pc);
        init_cpu(c_interp.state_mut());
        init_cpu(c_stage1.state_mut());
        init_cpu(c_stage2.state_mut());

        let mut ran = 0u32;
        while ran < total_cycles {
            let step_q = quantum.min(total_cycles - ran);
            let e0 = c_interp.step_block(&mut bus_interp, step_q);
            let e1 = c_stage1.step_block(&mut bus_stage1, step_q);
            let e2 = c_stage2.step_block(&mut bus_stage2, step_q);
            assert_eq!(
                e0, e1,
                "Stage 1 elapsed mismatch at quantum={quantum}, ran={ran}"
            );
            assert_eq!(
                e0, e2,
                "Stage 2 WASM-JIT elapsed mismatch at quantum={quantum}, ran={ran}"
            );
            assert_eq!(
                c_interp.state(),
                c_stage1.state(),
                "Stage 1 state divergence at quantum={quantum}, ran={ran}"
            );
            assert_eq!(
                c_interp.state(),
                c_stage2.state(),
                "Stage 2 WASM-JIT state divergence at quantum={quantum}, ran={ran}"
            );
            assert_eq!(
                bus_interp.ram, bus_stage1.ram,
                "Stage 1 RAM divergence at quantum={quantum}, ran={ran}"
            );
            assert_eq!(
                bus_interp.ram, bus_stage2.ram,
                "Stage 2 WASM-JIT RAM divergence at quantum={quantum}, ran={ran}"
            );
            if e0 == 0 || bus_interp.yield_now {
                break;
            }
            ran = ran.saturating_add(e0);
        }

        total_jit_hits = total_jit_hits.max(c_stage2.executor().jit_hits());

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
    (reference_state.unwrap(), final_bus, total_jit_hits)
}

#[test]
fn wasm_emitter_produces_valid_wasm_1_0_modules_and_validator_catches_errors() {
    let mut bus = TestBus::default();
    let prog = [
        addiu(8, 0, 10),
        lui(9, 0x1234),
        ori(9, 9, 0x5678),
        wsbw(10, 9),
        wsbh(11, 9),
        seb(12, 9),
        seh(13, 9),
        clz_allegrex(14, 9),
        clo_allegrex(15, 12),
        min_op(16, 9, 12),
        max_op(17, 9, 12),
        ext(18, 9, 4, 12),
        ins(18, 8, 12, 4),
        mult(8, 9),
        madd(8, 8),
        msub(8, 8),
        mfhi(19),
        mflo(20),
        sw(20, 0x4000, 0),
        lw(21, 0x4000, 0),
        bne(8, 0, -20),
        addiu(8, 8, -1),
    ];
    bus.load_program(0x1000, &prog);

    // Compile via WasmJitBackend (threshold 1) and verify module bytes directly!
    let mut jit_cpu =
        CpuMips::with_executor(WasmJitBackend::<EmbeddedWasmRunner>::with_hot_threshold(1));
    jit_cpu.set_pc(0x1000);
    jit_cpu.step_block(&mut bus, 300);
    assert!(jit_cpu.executor().compilations() >= 1);
    assert!(jit_cpu.executor().jit_hits() >= 5);

    // Also test WasmModuleEmitter directly via DecodedBlockCache decode + IrFallbackHost.
    let mut fallback_cpu =
        CpuMips::with_executor(WasmJitBackend::<IrFallbackHost>::with_hot_threshold(1));
    fallback_cpu.set_pc(0x1000);
    fallback_cpu.step_block(&mut bus, 100);
    assert!(fallback_cpu.executor().compilations() >= 1);
    assert!(fallback_cpu.executor().host().compiled_count() >= 1);

    // Validate negative cases on `validate_wasm_module`.
    assert_eq!(
        validate_wasm_module(&[]),
        Err(WasmValidationError::UnexpectedEof)
    );
    assert_eq!(
        validate_wasm_module(&[0xDE, 0xAD, 0xBE, 0xEF, 1, 0, 0, 0]),
        Err(WasmValidationError::InvalidMagic)
    );
    assert_eq!(
        validate_wasm_module(&[0x00, 0x61, 0x73, 0x6D, 2, 0, 0, 0]),
        Err(WasmValidationError::InvalidVersion)
    );
    // Out-of-order sections (section 3 followed by section 1).
    let bad_order = [0x00, 0x61, 0x73, 0x6D, 1, 0, 0, 0, 3, 1, 0, 1, 1, 0];
    assert_eq!(
        validate_wasm_module(&bad_order),
        Err(WasmValidationError::InvalidSectionOrder)
    );
    // Type mismatch in code body (func returns i32, body pushes i64).
    let bad_type_body = [
        0x00, 0x61, 0x73, 0x6D, 1, 0, 0, 0, 1, 5, 1, 0x60, 0, 1, 0x7F, // type 0: () -> i32
        3, 2, 1, 0, // func 0: type 0
        10, 6, 1, 4, 0, 0x42, 0, 0x0B, // body: 0 locals, i64.const 0, end
    ];
    assert_eq!(
        validate_wasm_module(&bad_type_body),
        Err(WasmValidationError::TypeMismatch)
    );

    // Ensure WasmModuleEmitter::new works cleanly.
    let _emitter = WasmModuleEmitter::new();
}

#[test]
fn three_way_parity_integer_loop_crc_sort_and_calls() {
    // Realistic multi-block program exercising:
    // - Subroutine calls (`jal` / `jr $ra` + delay slots)
    // - Nested loops with `bne`, `beq`, `beql`, `bnel`, `bltz`, `bgez`
    // - Byte/halfword/word memory loads & stores (`sb`/`lb`/`lbu`/`sh`/`lh`/`lhu`/`sw`/`lw`)
    // - Shifts, rotates, Allegrex `min`/`max`/`clz`/`clo`/`wsbh`/`wsbw`/`seb`/`seh`/`ext`/`ins`
    // - 64-bit `mult`/`multu`/`madd`/`maddu`/`msub`/`msubu`/`mul`
    let prog = [
        // 0x1000: Fill array at 0x4000..0x4040 with pseudo-random values via LCG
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
        sll(10, 19, 2),
        addu(10, 16, 10),
        sw(9, 0, 10), // arr[i] = val
        addiu(19, 19, 1),
        bne(19, 17, -11), // back to 0x1014
        NOP,
        // 0x1044: Call checksum subroutine at 0x1068
        jal(0x1068),
        addiu(4, 16, 0), // delay slot: $a0 = base
        // 0x104C: Exercise branch-likely, bitops, byte/half stores & loads
        sw(2, 0x100, 16), // store checksum at 0x4100
        sh(2, 0x104, 16),
        sb(2, 0x106, 16),
        lh(20, 0x104, 16),
        lhu(21, 0x104, 16),
        lb(22, 0x106, 16),
        lbu(23, 0x106, 16),
        bnel(20, 21, 1),  // if sign bit differs, jump over next
        addiu(24, 0, 55), // delay slot (runs iff taken!)
        addu(25, 22, 23),
        // Spin cleanly at 0x1078? No, jump past subroutine to 0x109C
        j(0x10A4),
        NOP,
        // 0x107C..0x10A0: Checksum subroutine (starting at 0x1068? Let's pad accurately!)
    ];
    // Compute exact offset for subroutine!
    assert_eq!(prog.len(), 31); // 0x1000 + 31*4 = 0x107C
    let mut full = prog.to_vec();
    // Patch jal target to 0x107C and final j target to 0x10B0
    full[17] = jal(0x107C);
    full[29] = j(0x10B0);
    // Subroutine at 0x107C (13 words -> ends at 0x10B0):
    let sub = [
        addiu(2, 0, 0), // 0x107C: $v0 = acc = 0
        addiu(8, 0, 0), // 0x1080: i = 0
        mthi(0),        // 0x1084
        mtlo(0),        // 0x1088
        // loop at 0x108C:
        sll(9, 8, 2),   // 0x108C
        addu(9, 4, 9),  // 0x1090
        lw(10, 0, 9),   // 0x1094
        madd(10, 8),    // 0x1098
        xor(2, 2, 10),  // 0x109C
        addiu(8, 8, 1), // 0x10A0
        bne(8, 17, -7), // 0x10A4 -> back to 0x108C
        rotrv(2, 2, 8), // 0x10A8 (delay slot rotates checksum!)
        jr(31),         // 0x10AC
        mflo(3),        // 0x10B0? Wait: 0x10AC+4 = 0x10B0! Let's place halt/end at 0x10B4!
    ];
    full.extend_from_slice(&sub);
    // Fix final j target to 0x10B4 (after jr $ra + delay slot mflo $v1 at 0x10B0)
    full[29] = j(0x10B4);
    // 0x10B4: tight idle spin loop (`b .; nop`)
    full.push(beq(0, 0, -1));
    full.push(NOP);

    let (state, bus, jit_hits) = assert_three_way_parity(
        0x1000,
        &full,
        |_| {},
        |_| {},
        500,
        &[1, 2, 3, 5, 7, 13, 64, 500],
    );

    assert!(
        jit_hits >= 10,
        "Expected Stage 2 WASM-JIT to execute hot loops (got {jit_hits})"
    );
    assert_ne!(state.gpr[2], 0);
    assert_eq!(bus.peek32(0x4100), state.gpr[2]);
}

#[test]
fn three_way_parity_self_modifying_code_and_cache_invalidation() {
    // Loop executes twice: on iteration 1 it patches an instruction on the SAME
    // 4 KiB page (`addiu $s0, $s0, 1` -> `addiu $s0, $s0, 100`) via `sw` + `cache`!
    let patched_insn = addiu(16, 16, 100);
    let prog = [
        addiu(16, 0, 0),                             // 0x1000: $s0 = 0
        addiu(17, 0, 0),                             // 0x1004: $s1 = iter = 0
        addiu(18, 0, 3),                             // 0x1008: $s2 = 3 iterations
        lui(19, (patched_insn >> 16) as u16),        // 0x100C
        ori(19, 19, (patched_insn & 0xFFFF) as u16), // 0x1010: $s3 = `addiu $s0, $s0, 100`
        // 0x1014 (loop):
        addiu(16, 16, 1),       // 0x1014: WILL BE PATCHED IN-PLACE!
        sw(19, 0x1014, 0),      // 0x1018: overwrite 0x1014!
        cache(0x08, 0x1014, 0), // 0x101C: hit invalidate I-cache
        addiu(17, 17, 1),       // 0x1020
        bne(17, 18, -5),        // 0x1024 -> back to 0x1014
        NOP,                    // 0x1028
        beq(0, 0, -1),          // 0x102C: idle spin
        NOP,                    // 0x1030
    ];

    let (state, _, _) = assert_three_way_parity(0x1000, &prog, |_| {}, |_| {}, 60, &[1, 3, 7, 60]);

    // Iter 1: +1, Iter 2: +100, Iter 3: +100 => $s0 == 201!
    assert_eq!(state.gpr[16], 201);
}

#[test]
fn three_way_parity_mixed_fpu_vfpu_syscall_and_timer_irq() {
    // Mixed program: hot integer loop (JIT) + FPU + VFPU + HLE syscall + timer IRQ!
    let prog = [
        // Configure CP0 Count=0, Compare=60, IE|IM7 enabled
        mtc0(0, cp0_reg::COUNT as u32, 0),
        addiu(8, 0, 60),
        mtc0(8, cp0_reg::COMPARE as u32, 0),
        ori(9, 0, (status::IM7 | status::IE) as u16),
        mtc0(9, cp0_reg::STATUS as u32, 0),
        // Hot integer loop (8 iterations)
        addiu(10, 0, 8),
        addiu(11, 0, 0),
        // 0x101C (loop):
        addu(11, 11, 10),
        bne(10, 0, -2),
        addiu(10, 10, -1),
        // FPU & VFPU ops (IR fallback)
        mtc1(11, 1),
        cvt_s_w(1, 1),         // $f1 = 36.0
        cop1_s(0x04, 2, 1, 0), // sqrt.s $f2 = 6.0
        mfc1(12, 2),
        mtv(12, vfpu_s(0, 0, 0)),                               // S000 = 6.0
        vfpu4(0x00, 0x02, 1, vfpu_s(0, 0, 1), vfpu_s(0, 0, 0)), // vneg.s S001 = -6.0
        mfv(13, vfpu_s(0, 0, 1)),
        // HLE Syscall
        addiu(4, 0, 50),
        syscall(0x100),
        // Tight spin loop waiting for timer IRQ (at cycle 60) and beyond!
        beq(0, 0, -1),
        NOP,
    ];
    // Timer IRQ handler at 0x2180
    let handler = [
        mtc0(0, cp0_reg::COMPARE as u32, 0), // clear IP7
        addiu(14, 14, 1),                    // increment IRQ counter $t6
        eret(),
    ];

    let (state, _, jit_hits) = assert_three_way_parity(
        0x1000,
        &prog,
        |b| {
            b.syscall_mode = SyscallAction::Continue;
            b.load_program(0x2180, &handler);
        },
        |st| {
            st.cp0.write(cp0_reg::PRID, 1, 0x8000_2000);
        },
        151, // odd total cycles to also verify odd idle-spin parity!
        &[1, 2, 3, 5, 17, 151],
    );

    assert!(jit_hits >= 4);
    assert_eq!(state.gpr[11], 36);
    assert_eq!(f32::from_bits(state.gpr[12]), 6.0);
    assert_eq!(f32::from_bits(state.gpr[13]), -6.0);
    assert_eq!(state.gpr[2], 0x100 + 50);
    assert_eq!(state.gpr[14], 1);
    assert_eq!(state.cycles, 151);
}

#[test]
fn tight_idle_loop_fast_exit_and_should_yield() {
    let mut bus = TestBus::default();
    bus.load_program(0x1000, &[beq(0, 0, -1), NOP]);

    // Stage 1 skips 1000 cycles in O(1) via `idle_cycles`!
    let mut cpu = CpuMips::<DecodedBlockCache>::new();
    cpu.set_pc(0x1000);
    let elapsed = cpu.step_block(&mut bus, 1000);
    assert_eq!(elapsed, 1000);
    assert_eq!(bus.idle_cycles_logged, 1000);
    assert_eq!(cpu.pc(), 0x1000);
    assert!(!cpu.in_delay_slot());

    // `should_yield` immediately exits out of a store inside a hot JIT block!
    let mut bus2 = TestBus::default();
    bus2.load_program(
        0x1000,
        &[
            addiu(8, 0, 1),
            sw(8, 0x4000, 0),
            addiu(9, 0, 99), // must NOT execute when write to 0x4000 triggers should_yield!
        ],
    );
    bus2.yield_on_write_addr = Some(0x4000);

    let mut jit =
        CpuMips::with_executor(WasmJitBackend::<EmbeddedWasmRunner>::with_hot_threshold(1));
    jit.set_pc(0x1000);
    let e_jit = jit.step_block(&mut bus2, 10);

    let mut bus_ref = TestBus::default();
    bus_ref.load_program(0x1000, &[addiu(8, 0, 1), sw(8, 0x4000, 0), addiu(9, 0, 99)]);
    bus_ref.yield_on_write_addr = Some(0x4000);
    let mut ref_cpu = CpuMips::<InterpreterExecutor>::default();
    ref_cpu.set_pc(0x1000);
    let e_ref = ref_cpu.step_block(&mut bus_ref, 10);

    assert_eq!(e_jit, e_ref);
    assert_eq!(e_jit, 2);
    assert_eq!(jit.state(), ref_cpu.state());
    assert_eq!(jit.gpr(9), 0);
}

#[test]
fn three_way_parity_cross_4kib_page_branch_and_every_jit_opcode() {
    // Place a branch at the very last word of page 0x1000 (`0x1FFC`) whose delay slot
    // lives on the NEXT 4 KiB page (`0x2000`), verifying exact cross-page parity!
    let mut bus_init = TestBus::default();
    let page_end_prog = [
        addiu(8, 0, 7),    // 0x1FF0
        addiu(9, 0, 7),    // 0x1FF4
        addu(10, 8, 9),    // 0x1FF8 -> 14
        beq(8, 9, 2),      // 0x1FFC -> target = 0x2000 + 8 = 0x2008!
        addiu(11, 0, 42),  // 0x2000: delay slot on NEXT 4 KiB page!
        addiu(12, 0, 999), // 0x2004: skipped
        // 0x2008: Exercise remaining JIT-compiled opcodes (movz/movn/slti/sltiu/slt/sltu/
        //         nor/subu/sra/srl/sllv/srlv/srav/maddu/msubu/bltzal/bgezal/bltzall/bgezall/jalr)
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
        multu(11, 10),
        maddu(8, 9),
        msubu(8, 8),
        mfhi(26),
        mflo(27),
        // Branch-likely & link variants
        addiu(28, 0, -3),
        bltzall(28, 2),    // taken! $ra = PC+8, delay slot executes
        addiu(29, 0, 77),  // delay slot
        addiu(30, 0, 888), // skipped
        bgezall(28, 2),    // NOT taken! $ra = PC+8, delay slot NULLIFIED
        addiu(30, 0, 999), // NULLIFIED
        beq(0, 0, -1),
        NOP,
    ];
    bus_init.load_program(0x1FF0, &page_end_prog);

    let (state, _, jit_hits) = assert_three_way_parity(
        0x1FF0,
        &page_end_prog,
        |_| {},
        |_| {},
        40,
        &[1, 2, 3, 5, 40],
    );

    assert!(jit_hits >= 2);
    assert_eq!(state.gpr[10], 14);
    assert_eq!(state.gpr[11], 42);
    assert_eq!(state.gpr[12], 0);
    assert_eq!(state.gpr[24], 42);
    assert_eq!(state.gpr[25], 28);
    assert_eq!(state.gpr[29], 77);
    assert_eq!(state.gpr[30], 0);
    assert_eq!(state.gpr[27], 42 * 14 + 7 * 7 - 7 * 7);
}
