// SPDX-License-Identifier: MIT
//! 100% Bit-Exact Differential Parity Tests across ALL VR4300i Execution Engines:
//! - Exact reference [`InterpreterExecutor`]
//! - Stage 1 [`DecodedBlockCache`]
//! - Stage 2A [`Vr4300WasmJitBackend`] (`wasmulator-jit-wasm` + `EmbeddedWasmRunner` +
//!   `validate_wasm_module` + `IrReferenceRunner`)
//! - Stage 2B [`Vr4300NativeJitBackend`] (`wasmulator-jit-native` Cranelift ARM64/x86-64)

#![cfg(feature = "jit-wasm")]

mod common;

use common::*;
use wasmulator_cpu_mips_vr4300i::cop0::{cause, reg as c0, status, ExceptionCode};
use wasmulator_cpu_mips_vr4300i::{
    compile_block_to_wasm, execute_ir_reference, lower_vr4300_block_to_ir, sext32,
    BlockExecutor, CpuVr4300, DecodedBlockCache, InterpreterExecutor, Vr4300State,
    Vr4300WasmJitBackend,
};
use wasmulator_jit_wasm::{validate_wasm_module, EmbeddedWasmRunner, WasmJitCompiler};

#[cfg(feature = "native-jit")]
use wasmulator_cpu_mips_vr4300i::Vr4300NativeJitBackend;

/// Run `setup` + `cycles` across Interpreter, Stage 1 IR, Stage 2A WASM-JIT, and
/// Stage 2B Native Cranelift JIT (when enabled), asserting 100% bit-exact state & RAM parity.
fn assert_all_backends_bit_exact<F>(
    ram_size: usize,
    init: F,
    quanta: &[u32],
    require_jit_hits: bool,
) where
    F: Fn(&mut Vr4300State, &mut TestBus),
{
    let mut bus_interp = TestBus::new(ram_size);
    let mut cpu_interp = CpuVr4300::with_executor(InterpreterExecutor);
    init(cpu_interp.state_mut(), &mut bus_interp);

    let mut bus_s1 = bus_interp.clone();
    let mut cpu_s1 = CpuVr4300::with_executor(DecodedBlockCache::new());
    cpu_s1.load_state(cpu_interp.save_state());

    let mut bus_wasm = bus_interp.clone();
    let mut cpu_wasm = CpuVr4300::with_executor(Vr4300WasmJitBackend::with_hot_threshold(
        EmbeddedWasmRunner::new(),
        2,
    ));
    cpu_wasm.load_state(cpu_interp.save_state());

    #[cfg(feature = "native-jit")]
    let (mut bus_native, mut cpu_native) = {
        let b = bus_interp.clone();
        let mut c = CpuVr4300::with_executor(Vr4300NativeJitBackend::with_hot_threshold(2));
        c.load_state(cpu_interp.save_state());
        (b, c)
    };

    for (q_idx, &q) in quanta.iter().enumerate() {
        let c_interp = cpu_interp.step_block(&mut bus_interp, q);
        let c_s1 = cpu_s1.step_block(&mut bus_s1, q);
        let c_wasm = cpu_wasm.step_block(&mut bus_wasm, q);

        assert_eq!(c_s1, c_interp, "Stage 1 cycle mismatch at quantum {q_idx}");
        assert_eq!(cpu_s1.state(), cpu_interp.state(), "Stage 1 state mismatch at quantum {q_idx}");
        assert_eq!(bus_s1.ram, bus_interp.ram, "Stage 1 RAM mismatch at quantum {q_idx}");

        assert_eq!(c_wasm, c_interp, "Stage 2A WASM-JIT cycle mismatch at quantum {q_idx}");
        assert_eq!(
            cpu_wasm.state(),
            cpu_interp.state(),
            "Stage 2A WASM-JIT state mismatch at quantum {q_idx}"
        );
        assert_eq!(
            bus_wasm.ram, bus_interp.ram,
            "Stage 2A WASM-JIT RAM mismatch at quantum {q_idx}"
        );

        #[cfg(feature = "native-jit")]
        {
            let c_native = cpu_native.step_block(&mut bus_native, q);
            assert_eq!(
                c_native, c_interp,
                "Stage 2B Native-JIT cycle mismatch at quantum {q_idx}"
            );
            assert_eq!(
                cpu_native.state(),
                cpu_interp.state(),
                "Stage 2B Native-JIT state mismatch at quantum {q_idx}"
            );
            assert_eq!(
                bus_native.ram, bus_interp.ram,
                "Stage 2B Native-JIT RAM mismatch at quantum {q_idx}"
            );
        }
    }

    if require_jit_hits {
        assert!(
            cpu_wasm.executor().jit_hits() > 0,
            "expected Stage 2A WASM-JIT hits, stats={:?}",
            cpu_wasm.executor().stats()
        );
        assert!(cpu_wasm.executor().compilations() > 0);
        #[cfg(feature = "native-jit")]
        if cpu_native.executor().is_native_active() {
            assert!(
                cpu_native.executor().jit_hits() > 0,
                "expected Stage 2B Native-JIT hits, stats={:?}",
                cpu_native.executor().stats()
            );
            assert!(cpu_native.executor().compilations() > 0);
        }
    }
}

#[test]
fn parity_64bit_alu_shifts_mul_div_and_memory_checksum_loop() {
    // Hot loop exercising 32-bit/64-bit ALU, shifts, DMULT/DMULTU/DDIV/DDIVU,
    // MULT/DIV, LD/SD/LW/LWU/LH/LHU/LB/LBU/SW/SH/SB, and branch delay slots.
    let prog = [
        // 0x400: init
        daddiu(1, 0, 24),          // loop counter = 24
        lui(2, 0x8000),            // base = 0xFFFF_FFFF_8000_2000
        ori(2, 2, 0x2000),
        daddiu(3, 0, 0x1234),      // 64-bit accumulator
        dsll32(4, 3, 4),           // r4 = 0x0001_2340_0000_0000
        daddu(3, 3, 4),            // r3 = 0x0001_2340_0000_1234
        daddiu(5, 0, -7),          // negative 64-bit divisor/multiplier
        // 0x41C: hot loop body (PC = 0x8000_041C)
        daddu(6, 3, 1),
        dsubu(7, 6, 5),
        dsll(8, 7, 3),
        dsrl(9, 8, 1),
        dsra32(10, 5, 2),
        dsllv(11, 7, 1),
        dsrlv(12, 11, 1),
        xor(3, 3, 12),
        nor(13, 9, 10),
        addu(14, 13, 1),
        subu(15, 14, 5),
        sll(16, 15, 5),
        sra(17, 16, 3),
        srl(18, 17, 2),
        mult(17, 5),
        mflo(19),
        mfhi(20),
        div(17, 5),
        mflo(21),
        mfhi(22),
        dmult(3, 5),
        mflo(23),
        mfhi(24),
        dmultu(3, 13),
        mflo(25),
        ddiv(23, 5),
        mflo(26),
        mfhi(27),
        ddivu(25, 1),
        mflo(28),
        sd(3, 0, 2),               // 64-bit store to KSEG0 0x8000_2000
        ld(29, 0, 2),              // 64-bit load back
        lwu(30, 4, 2),             // 32-bit zero-extended load
        lw(14, 0, 2),              // 32-bit sign-extended load
        daddu(3, 29, 30),
        daddu(3, 3, 14),
        daddu(3, 3, 24),
        daddu(3, 3, 26),
        daddu(3, 3, 28),
        bnel(1, 0, -40),           // branch-likely back to 0x41C
        daddiu(1, 1, -1),          // delay slot (nullified when r1 == 0!)
        // 0x4DC: post-loop
        sw(3, 8, 2),
        sh(3, 12, 2),
        sb(3, 14, 2),
        lbu(19, 14, 2),
        lb(20, 14, 2),
        lhu(21, 12, 2),
        lh(22, 12, 2),
        beq(0, 0, -1),             // idle spin
        NOP,
    ];

    assert_all_backends_bit_exact(
        0x10000,
        |state, bus| {
            state.pc = sext32(0x8000_0400);
            bus.load_program(0x0400, &prog);
        },
        &[150, 200, 300, 500, 400],
        true,
    );
}

#[test]
fn parity_div_ddiv_by_zero_and_min_overflow_in_jit() {
    // Exercise DIV/DIVU/DDIV/DDIVU with 0 and -1 in hot JIT blocks.
    let prog = [
        // 0x400: counter = 6
        daddiu(1, 0, 6),
        daddiu(2, 0, -1),         // -1
        daddiu(3, 0, 1),
        dsll32(4, 3, 31),         // i64::MIN = 0x8000_0000_0000_0000
        lui(5, 0x8000),           // i32::MIN sign-extended
        daddiu(6, 0, 12345),
        daddiu(7, 0, -12345),
        // 0x41C: hot loop
        div(5, 2),                // i32::MIN / -1
        mflo(8),
        mfhi(9),
        div(6, 0),                // + / 0
        mflo(10),
        mfhi(11),
        div(7, 0),                // - / 0
        mflo(12),
        mfhi(13),
        divu(6, 0),               // u / 0
        mflo(14),
        mfhi(15),
        ddiv(4, 2),               // i64::MIN / -1
        mflo(16),
        mfhi(17),
        ddiv(4, 0),               // -64 / 0
        mflo(18),
        mfhi(19),
        ddiv(6, 0),               // +64 / 0
        mflo(20),
        mfhi(21),
        ddivu(6, 0),              // u64 / 0
        mflo(22),
        mfhi(23),
        dmult(4, 4),              // i64::MIN * i64::MIN
        mflo(24),
        mfhi(25),
        bne(1, 0, -28),
        daddiu(1, 1, -1),
        beq(0, 0, -1),
        NOP,
    ];

    assert_all_backends_bit_exact(
        0x10000,
        |state, bus| {
            state.pc = sext32(0x8000_0400);
            bus.load_program(0x0400, &prog);
        },
        &[80, 80, 120, 120],
        true,
    );
}

#[test]
fn parity_smc_kseg1_write_invalidates_kseg0_hot_jit_code() {
    // Hot loop runs in KSEG0 (`0x8000_0400`), modifies its own instruction at `0x8000_0410`
    // via KSEG1 alias (`0xA000_0410` -> same physical page `0x0000_0000`!) after 4 iterations!
    let prog = [
        // 0x400: setup
        daddiu(1, 0, 8),            // 0x400: loop counter
        lui(2, 0xA000),             // 0x404: KSEG1 alias 0xA000_0410
        ori(2, 2, 0x0410),          // 0x408
        lui(3, 0x6484),             // 0x40C: patch insn = daddiu(4, 4, 10) (0x6484_000A)
        // 0x410: PATCHED TARGET IN HOT LOOP! Initially `daddiu(4, 4, 1)`.
        daddiu(4, 4, 1),            // 0x410
        ori(3, 3, 0x000A),          // 0x414
        daddiu(5, 0, 4),            // 0x418
        bne(1, 5, 2),               // 0x41C: on iter == 4, patch 0xA000_0410!
        NOP,                        // 0x420
        sw(3, 0, 2),                // 0x424: SMC write via KSEG1!
        bne(1, 0, -7),              // 0x428: loop back to 0x410
        daddiu(1, 1, -1),           // 0x42C
        beq(0, 0, -1),              // 0x430
        NOP,                        // 0x434
    ];

    assert_all_backends_bit_exact(
        0x10000,
        |state, bus| {
            state.pc = sext32(0x8000_0400);
            bus.load_program(0x0400, &prog);
        },
        &[30, 30, 30, 30, 30],
        true,
    );
}

#[test]
fn parity_runtime_tlb_and_misaligned_guard_fallback_plus_timer_irq() {
    // 1. Hot block reads via pointer `r2`: first 4 iterations read KSEG0 `0x8000_2000`
    //    (fast JIT path), then switches `r2` to TLB-mapped KUSEG `0x0000_4000` (runtime guard
    //    exits to Stage 1 cleanly!), then switches to misaligned `0x8000_2001` (AdEL trap!).
    // 2. Also arm `Count`/`Compare` timer IRQ (`IP7`) to fire cleanly mid-quantum!
    let handler = [
        addiu(26, 26, 1), // k0 += 1 (exception count)
        dmfc0(27, 14),    // k1 = EPC
        daddiu(27, 27, 4),
        dmtc0(27, 14),
        eret(),
    ];

    let prog = [
        // 0x400: setup
        daddiu(1, 0, 6),        // counter
        lui(2, 0x8000),
        ori(2, 2, 0x2000),      // initial KSEG0 ptr
        daddiu(5, 0, 2),
        daddiu(6, 0, 1),
        // 0x414: hot loop (compiled at iter 2!)
        lw(3, 0, 2),            // 0x414: guarded load!
        daddu(4, 4, 3),         // 0x418
        bne(1, 5, 2),           // 0x41C: when counter == 2, switch r2 to TLB KUSEG 0x4000!
        NOP,
        ori(2, 0, 0x4000),      // 0x424
        bne(1, 6, 3),           // 0x428: when counter == 1, switch r2 to misaligned 0x8000_2001!
        NOP,
        lui(2, 0x8000),         // 0x430
        ori(2, 2, 0x2001),      // 0x434
        bne(1, 0, -10),         // 0x438: loop back to 0x414
        daddiu(1, 1, -1),       // 0x43C
        beq(0, 0, -1),
        NOP,
    ];

    assert_all_backends_bit_exact(
        0x10000,
        |state, bus| {
            state.pc = sext32(0x8000_0400);
            bus.load_program(0x0180, &handler);
            bus.load_program(0x0400, &prog);
            bus.write_be32(0x2000, 100);
            bus.write_be32(0x6000, 777);
            // Map KUSEG 0x0000_4000 -> physical 0x0000_6000.
            state.cop0.write32(c0::INDEX, 0);
            state.cop0.write32(c0::PAGE_MASK, 0);
            state.cop0.write64(c0::ENTRY_HI, 0x0000_4000);
            state.cop0.write32(c0::ENTRY_LO0, (0x0006 << 6) | 0x1F);
            state.cop0.write32(c0::ENTRY_LO1, (0x0007 << 6) | 0x1F);
            state.cop0.tlb_write_indexed();
        },
        &[25, 25, 25, 25, 50],
        true,
    );

    // Timer IRQ firing inside a hot JIT loop at exact cycle boundary!
    let timer_handler = [
        addiu(26, 26, 1),    // count timer IRQs
        mfc0(27, c0::COMPARE as u32),
        addiu(27, 27, 20),   // re-arm Compare += 20 (40 PClock cycles later)
        mtc0(27, c0::COMPARE as u32),
        eret(),
    ];
    let loop_prog = [
        daddiu(1, 0, 50),
        // 0x404: hot loop
        daddiu(2, 2, 3),
        bne(1, 0, -2),
        daddiu(1, 1, -1),
        beq(0, 0, -1),
        NOP,
    ];

    assert_all_backends_bit_exact(
        0x10000,
        |state, bus| {
            state.pc = sext32(0x8000_0400);
            state
                .cop0
                .set_status(status::CU0 | status::CU1 | status::FR | status::IE | status::IM7);
            state.cop0.write32(c0::COUNT, 0);
            state.cop0.write32(c0::COMPARE, 15); // fires after 30 PClock cycles!
            bus.load_program(0x0180, &timer_handler);
            bus.load_program(0x0400, &loop_prog);
        },
        &[45, 45, 45, 45],
        true,
    );
}

#[test]
fn parity_direct_ir_reference_runner_and_wasm_module_validation() {
    let mut bus = TestBus::new(0x10000);
    let prog = [
        daddiu(1, 0, 100),
        daddiu(2, 0, -25),
        daddu(3, 1, 2),
        dmult(1, 2),
        mflo(4),
        mfhi(5),
        dsll32(6, 3, 2),
        jal(0x8000_0500),
        daddiu(7, 3, 5), // delay slot
    ];
    bus.load_program(0x0400, &prog);

    // 1. Exact Interpreter reference
    let mut interp_cpu = CpuVr4300::with_executor(InterpreterExecutor);
    interp_cpu.set_pc32(0x8000_0400);
    let mut bus_interp = bus.clone();
    interp_cpu.step_block(&mut bus_interp, prog.len() as u32);

    // 2. Stage 1 DecodedBlockCache
    let mut s1_cpu = CpuVr4300::with_executor(DecodedBlockCache::new());
    s1_cpu.set_pc32(0x8000_0400);
    let mut bus_s1 = bus.clone();
    s1_cpu.step_block(&mut bus_s1, prog.len() as u32);
    assert_eq!(s1_cpu.state(), interp_cpu.state());

    // 3. Direct decode -> lower -> IrReferenceRunner + compile_block_to_wasm + validate_wasm_module!
    let decoded =
        wasmulator_cpu_mips_vr4300i::decode_block_at(&bus, sext32(0x8000_0400), 0x0400);
    let ir_block = lower_vr4300_block_to_ir(&decoded).expect("block lowers to JitIrBlock");
    assert_eq!(ir_block.guest_cycles, prog.len() as u32);

    let mut bus_ref = bus.clone();
    let mut ref_state = Vr4300State::new();
    ref_state.pc = sext32(0x8000_0400);
    let outcome = execute_ir_reference(&ir_block, &mut ref_state, &mut bus_ref, prog.len() as u32)
        .expect("IrReferenceRunner executes lowered VR4300i block");
    assert_eq!(outcome.cycles, prog.len() as u32);
    assert_eq!(ref_state, *interp_cpu.state());

    let compiled = compile_block_to_wasm(&decoded)
        .expect("block compiles to WASM")
        .expect("WASM compilation succeeds");
    let info = validate_wasm_module(&compiled.wasm_bytes).expect("valid WebAssembly 1.0 module");
    assert_eq!(&compiled.wasm_bytes[0..4], b"\0asm");
    assert_eq!(&compiled.wasm_bytes[4..8], &[1, 0, 0, 0]);
    assert!(info.code_body_len > 0);

    // 4. Stage 2A Vr4300WasmJitBackend (threshold = 1)
    let mut bus_wasm = bus.clone();
    let mut wasm_backend = Vr4300WasmJitBackend::with_hot_threshold(EmbeddedWasmRunner::new(), 1);
    let mut wasm_state = Vr4300State::new();
    wasm_state.pc = sext32(0x8000_0400);
    wasm_backend.execute_block(&mut wasm_state, &mut bus_wasm, prog.len() as u32);
    assert_eq!(wasm_state, *interp_cpu.state());
    assert_eq!(wasm_backend.compilations(), 1);
    assert_eq!(wasm_backend.jit_hits(), 1);

    let cached_inst = wasm_backend
        .code_cache()
        .lookup(0x8000_0400)
        .expect("compiled WASM instance cached");
    assert_eq!(cached_inst.wasm_bytes(), compiled.wasm_bytes.as_slice());

    // 5. Stage 2B Cranelift Native JIT (when native-jit enabled)
    #[cfg(feature = "native-jit")]
    {
        let mut bus_native = bus.clone();
        let mut native_backend = Vr4300NativeJitBackend::with_hot_threshold(1);
        let mut native_state = Vr4300State::new();
        native_state.pc = sext32(0x8000_0400);
        native_backend.execute_block(&mut native_state, &mut bus_native, prog.len() as u32);
        assert_eq!(native_state, *interp_cpu.state());
        if native_backend.is_native_active() {
            assert_eq!(native_backend.compilations(), 1);
            assert_eq!(native_backend.jit_hits(), 1);
        }
    }

    let _ = (WasmJitCompiler, ExceptionCode::AddressErrorLoad, cause::IP7);
}

#[test]
fn parity_cross_page_branch_jalr_aliasing_and_all_branch_kinds() {
    // Exercises:
    // 1. Cross-4KiB-page branch at `0x8000_0FFC` with delay slot at `0x8000_1000`
    // 2. `JALR rd, rs` with `rd == rs`
    // 3. `BLEZ`/`BGTZ`/`BLTZ`/`BGEZ`/`BLTZAL`/`BGEZAL` + `-L` likely variants
    // 4. Non-canonical 64-bit `JR` target (`XKPHYS`) guard exit!
    assert_all_backends_bit_exact(
        0x10000,
        |state, bus| {
            state.pc = sext32(0x8000_0FE8);
            state
                .cop0
                .set_status(status::CU0 | status::CU1 | status::FR | status::KX);
            state.gpr[1] = 4; // loop count
            state.gpr[2] = (-5i64) as u64;
            state.gpr[3] = 5;

            // Block ending at 4 KiB page boundary `0x0FFC`:
            bus.load_program(
                0x0FE8,
                &[
                    blez(2, 1),          // 0x0FE8: taken -> 0x0FF0
                    daddiu(10, 10, 1),   // 0x0FEC: delay slot
                    bgtzl(2, 2),         // 0x0FF0: NOT taken -> nullifies 0x0FF4, skips to 0x0FF8
                    daddiu(11, 11, 99),  // 0x0FF4: nullified
                    bltzal(2, 1),        // 0x0FF8: taken -> 0x1000! (wait: delay slot at 0x0FFC!)
                    daddiu(12, 12, 1),   // 0x0FFC: delay slot right at page boundary
                ],
            );
            // Cross-page branch right on `0x0FFC` in second section at `0x1000`:
            bus.load_program(
                0x1000,
                &[
                    bgezal(3, 1),        // 0x1000: taken -> 0x1008
                    daddiu(13, 13, 1),   // 0x1004: delay slot
                    lui(4, 0x8000),      // 0x1008: r4 = 0x8000_1020
                    ori(4, 4, 0x1020),   // 0x100C
                    jalr(4, 4),          // 0x1010: rd == rs == r4! jumps to 0x1020, writes r4 = 0x1018
                    daddiu(14, 14, 1),   // 0x1014: delay slot
                    NOP,                 // 0x1018
                    NOP,                 // 0x101C
                    daddiu(1, 1, -1),    // 0x1020
                    bnel(1, 0, -15),     // 0x1024: loop back to 0x0FE8!
                    daddiu(15, 15, 1),   // 0x1028: delay slot (nullified on last iter)
                    // Jump via 64-bit XKPHYS address `0x9000_0000_0000_1050`!
                    daddiu(6, 0, 9),     // 0x102C
                    dsll32(6, 6, 28),    // 0x1030: 0x9000_0000_0000_0000
                    ori(6, 6, 0x1050),   // 0x1034: 0x9000_0000_0000_1050
                    jr(6),               // 0x1038: non-canonical 64-bit JR -> guard exits to Stage 1!
                    daddiu(16, 16, 7),   // 0x103C: delay slot
                ],
            );
            bus.load_program(
                0x1050,
                &[
                    daddiu(17, 0, 0x555),
                    beq(0, 0, -1),
                    NOP,
                ],
            );
        },
        &[40, 40, 40, 40, 40],
        true,
    );
}

#[test]
fn parity_branch_in_delay_slot_taken_and_not_taken() {
    // Hardware VR4300i branch-in-delay-slot semantics (used by `small64` custom IPL3):
    // When branch B2 sits in the delay slot of taken branch B1 (targeting L1):
    // - B2's delay slot IS the instruction at L1 (`branch_delay_pc = L1`)!
    // - B2's relative target is `L1 + offset`, and if B2 is NOT taken, execution
    //   continues at `L1 + 4` (after executing the instruction at L1!).
    assert_all_backends_bit_exact(
        0x10000,
        |state, bus| {
            state.pc = sext32(0x8000_0400);
            state.gpr[1] = (-1i64) as u64; // negative -> bltz TAKEN
            state.gpr[2] = 5;              // positive -> bltz NOT taken

            // Case A: B1 taken -> L1 (0x410); B2 (bltz $1, +2) TAKEN -> target = 0x410 + 8 = 0x418!
            // Instruction at L1 (0x410) executes as B2's delay slot, then PC jumps to 0x418!
            bus.load_program(
                0x0400,
                &[
                    beq(0, 0, 3),        // 0x400: taken -> L1 = 0x410
                    bltz(1, 2),          // 0x404: delay slot of B1! TAKEN -> 0x410 + 8 = 0x418
                    addiu(10, 10, 99),   // 0x408: skipped
                    addiu(10, 10, 99),   // 0x40C: skipped
                    // L1 = 0x410:
                    addiu(11, 11, 1),    // 0x410: executes as B2's delay slot!
                    addiu(12, 12, 99),   // 0x414: skipped because B2 was taken!
                    // Target of B2 = 0x418:
                    addiu(13, 13, 7),    // 0x418: executed!
                    // Case B: B1 taken -> L2 (0x428); B2 (bltz $2, +2) NOT taken ->
                    // executes L2 (0x428) as B2's delay slot, then falls through to 0x42C!
                    beq(0, 0, 3),        // 0x41C: taken -> L2 = 0x42C? Wait: 0x420 + 3*4 = 0x42C!
                    bltz(2, 2),          // 0x420: delay slot of B1! NOT taken -> falls through to L2+4
                    addiu(14, 14, 99),   // 0x424: skipped
                    addiu(14, 14, 99),   // 0x428: skipped
                    // L2 = 0x42C:
                    addiu(15, 15, 2),    // 0x42C: executed!
                    addiu(16, 16, 3),    // 0x430: executed (B2 not taken falls through here)!
                    // Case C: B1 taken -> L3 (0x440); B2 = bltzl $2 (NOT taken) nullifies L3 (0x440) and goes to L3+4 (0x444)!
                    beq(0, 0, 2),        // 0x434: taken -> L3 = 0x438 + 8 = 0x440
                    bltzl(2, 3),         // 0x438: NOT taken -> nullifies L3 (0x440), sets PC = L3 + 4 (0x444)
                    addiu(17, 17, 99),   // 0x43C: skipped
                    // L3 = 0x440:
                    addiu(18, 18, 99),   // 0x440: NULLIFIED by bltzl!
                    addiu(19, 19, 4),    // 0x444: executed!
                    beq(0, 0, -1),       // 0x448: idle
                    NOP,
                ],
            );
        },
        &[40, 40],
        false,
    );

    // Explicitly verify the exact architectural register results on Interpreter & Stage 1!
    let mut bus = TestBus::new(0x10000);
    let mut cpu = CpuVr4300::with_executor(InterpreterExecutor);
    cpu.set_pc32(0x8000_0400);
    cpu.set_gpr(1, (-1i64) as u64);
    cpu.set_gpr(2, 5);
    bus.load_program(
        0x0400,
        &[
            beq(0, 0, 3),
            bltz(1, 2),
            addiu(10, 10, 99),
            addiu(10, 10, 99),
            addiu(11, 11, 1),
            addiu(12, 12, 99),
            addiu(13, 13, 7),
            beq(0, 0, 3),
            bltz(2, 2),
            addiu(14, 14, 99),
            addiu(14, 14, 99),
            addiu(15, 15, 2),
            addiu(16, 16, 3),
            beq(0, 0, 2),
            bltzl(2, 3),
            addiu(17, 17, 99),
            addiu(18, 18, 99),
            addiu(19, 19, 4),
            beq(0, 0, -1),
            NOP,
        ],
    );
    cpu.step_block(&mut bus, 30);
    assert_eq!(cpu.gpr(10), 0);
    assert_eq!(cpu.gpr(11), 1);
    assert_eq!(cpu.gpr(12), 0);
    assert_eq!(cpu.gpr(13), 7);
    assert_eq!(cpu.gpr(14), 0);
    assert_eq!(cpu.gpr(15), 2);
    assert_eq!(cpu.gpr(16), 3);
    assert_eq!(cpu.gpr(17), 0);
    assert_eq!(cpu.gpr(18), 0);
    assert_eq!(cpu.gpr(19), 4);
}

#[test]
fn parity_count_wait_loop_fast_skip_wraparound_and_timer_irq() {
    // 1. Libdragon `wait_ticks` (`SubuSltuBne`) across 32-bit Count wraparound AND odd/even count_half!
    for &start_half in &[0u8, 1u8] {
        assert_all_backends_bit_exact(
            0x10000,
            |state, bus| {
                state.pc = sext32(0x8000_0400);
                state.cop0.write32(c0::COUNT, 0xFFFF_FFF6);
                state.cop0.count_half = start_half;
                state.gpr[3] = sext32(0xFFFF_FFF6); // start_reg ($v1)
                state.gpr[4] = 40;                 // limit_reg ($a0) = 40 Count ticks (80 PClocks)
                bus.load_program(
                    0x0400,
                    &[
                        mfc0(2, c0::COUNT as u32), // 0x400: $v0 = Count
                        subu(2, 2, 3),             // 0x404: $v0 = Count - start
                        sltu(2, 2, 4),             // 0x408: $v0 = ($v0 < limit)
                        bne(2, 0, -4),             // 0x40C: loop back to 0x400
                        NOP,                       // 0x410
                        addiu(5, 5, 1),            // 0x414: completed wait!
                        // SubuBgtz pattern: target = Count + 25
                        mfc0(6, c0::COUNT as u32),
                        addiu(6, 6, 25),
                        mfc0(7, c0::COUNT as u32), // 0x420
                        subu(8, 6, 7),             // 0x424: target - Count
                        bgtz(8, -3),               // 0x428: loop back to 0x420
                        NOP,                       // 0x42C
                        addiu(5, 5, 2),            // 0x430
                        // SubuBltz pattern: target = Count + 27
                        mfc0(9, c0::COUNT as u32),
                        addiu(9, 9, 27),
                        mfc0(10, c0::COUNT as u32), // 0x43C
                        subu(11, 10, 9),            // 0x440: Count - target
                        bltz(11, -3),               // 0x444: loop back to 0x43C
                        NOP,                        // 0x448
                        addiu(5, 5, 4),             // 0x44C
                        beq(0, 0, -1),
                        NOP,
                    ],
                );
            },
            &[17, 23, 50, 41, 70, 80, 60],
            false,
        );
    }

    // 2. Timer IRQ firing strictly mid-way inside `CountWaitLoop::SubuSltuBne`!
    let timer_handler = [
        addiu(26, 26, 1),
        mfc0(27, c0::COMPARE as u32),
        addiu(27, 27, 15),
        mtc0(27, c0::COMPARE as u32),
        eret(),
    ];
    assert_all_backends_bit_exact(
        0x10000,
        |state, bus| {
            state.pc = sext32(0x8000_0400);
            state
                .cop0
                .set_status(status::CU0 | status::CU1 | status::FR | status::IE | status::IM7);
            state.cop0.write32(c0::COUNT, 100);
            state.cop0.write32(c0::COMPARE, 112); // fires during wait_ticks!
            state.gpr[3] = 100;
            state.gpr[4] = 50;
            bus.load_program(0x0180, &timer_handler);
            bus.load_program(
                0x0400,
                &[
                    mfc0(2, c0::COUNT as u32),
                    subu(2, 2, 3),
                    sltu(2, 2, 4),
                    bne(2, 0, -4),
                    NOP,
                    addiu(5, 5, 1),
                    beq(0, 0, -1),
                    NOP,
                ],
            );
        },
        &[31, 47, 63, 80],
        false,
    );
}

#[test]
fn parity_unaligned_mem_trapping_alu_and_trap_insns() {
    // 1. Unaligned Big-Endian LWL/LWR/SWL/SWR (offsets 0..=3) & LDL/LDR/SDL/SDR (offsets 0..=7)
    //    inside hot JIT loops.
    assert_all_backends_bit_exact(
        0x10000,
        |state, bus| {
            state.pc = sext32(0x8000_0400);
            for i in 0..32u32 {
                bus.ram[0x2000 + i as usize] = (0x11u8).wrapping_add((i as u8).wrapping_mul(7));
            }
            let mut prog = vec![
                daddiu(1, 0, 5), // loop counter
                lui(2, 0x8000),
                ori(2, 2, 0x2000), // src base
                lui(3, 0x8000),
                ori(3, 3, 0x3000), // dst base
                lui(4, 0x1234),
                ori(4, 4, 0x5678),
                dsll32(5, 4, 0),
                ori(5, 5, 0x9ABC),
            ];
            let loop_start = prog.len();
            // Exercise every byte offset 0..=3 for 32-bit and 0..=7 for 64-bit:
            for off in 0..4i16 {
                prog.push(addiu(6, 4, off));
                prog.push(lwl(6, off, 2));
                prog.push(lwr(6, off + 3, 2));
                prog.push(swl(6, off, 3));
                prog.push(swr(6, off + 3, 3));
                prog.push(daddu(7, 7, 6));
            }
            for off in 0..8i16 {
                prog.push(daddiu(8, 5, off));
                prog.push(ldl(8, off, 2));
                prog.push(ldr(8, off + 7, 2));
                prog.push(sdl(8, 16 + off, 3));
                prog.push(sdr(8, 16 + off + 7, 3));
                prog.push(daddu(9, 9, 8));
            }
            let back = -((prog.len() - loop_start + 1) as i16);
            prog.push(bne(1, 0, back));
            prog.push(daddiu(1, 1, -1));
            prog.push(beq(0, 0, -1));
            prog.push(NOP);
            bus.load_program(0x0400, &prog);
        },
        &[120, 120, 200, 300],
        true,
    );

    // 2. Overflow-trapping ADD/ADDI/SUB/DADD/DADDI/DSUB + TrapReg/TrapImm (both non-trapping
    //    fast path AND trapping exception path, including in branch delay slot with JAL link!).
    let trap_handler = [
        addiu(26, 26, 1), // exception counter
        mfc0(27, c0::CAUSE as u32),
        andi(27, 27, 0x007C),
        addu(28, 28, 27), // accumulate ExcCode checksum
        dmfc0(29, c0::EPC as u32),
        // If BD bit set (Cause[31] < 0), skip branch+delay (+8), else skip single insn (+4).
        mfc0(27, c0::CAUSE as u32),
        bgez(27, 1),
        daddiu(29, 29, 4),
        daddiu(29, 29, 4),
        dmtc0(29, c0::EPC as u32),
        eret(),
    ];
    assert_all_backends_bit_exact(
        0x10000,
        |state, bus| {
            state.pc = sext32(0x8000_0400);
            bus.load_program(0x0180, &trap_handler);
            bus.load_program(
                0x0400,
                &[
                    daddiu(1, 0, 4),       // loop counter
                    lui(2, 0x7FFF),
                    ori(2, 2, 0xFFFF),     // r2 = i32::MAX (0x7FFF_FFFF)
                    daddiu(3, 0, 1),
                    dsll32(4, 3, 31),      // r4 = i64::MIN
                    daddiu(5, 4, -1),      // r5 = i64::MAX
                    // 0x418: hot loop
                    add(6, 3, 3),          // non-overflow -> 2
                    addi(7, 6, 5),         // non-overflow -> 7
                    sub(8, 7, 3),          // non-overflow -> 6
                    dadd(9, 8, 3),         // non-overflow -> 7
                    daddi(10, 9, -2),      // non-overflow -> 5
                    dsub(11, 10, 3),       // non-overflow -> 4
                    teq(11, 0),            // 4 != 0 -> no trap
                    tne(11, 11),           // 4 == 4 -> no trap
                    tlt(3, 0),             // 1 < 0 false -> no trap
                    tltu(3, 0),            // 1 <u 0 false -> no trap
                    tge(0, 3),             // 0 >= 1 false -> no trap
                    tgeu(0, 3),            // 0 >=u 1 false -> no trap
                    teqi(11, 99),          // no trap
                    tnei(11, 4),           // no trap
                    tlti(11, 0),           // no trap
                    tgei(0, 5),            // no trap
                    // Now trigger real traps on last iteration (r1 == 1):
                    bne(1, 3, 9),          // skip traps while r1 != 1 -> lands on bne(1, 0, -27)
                    NOP,
                    add(12, 2, 3),         // 32-bit ADD overflow!
                    addi(13, 2, 1),        // 32-bit ADDI overflow!
                    sub(14, 0, 4),         // low32(0) - low32(i64::MIN) = 0 (no ovf)
                    dadd(15, 5, 3),        // 64-bit DADD overflow!
                    dsub(16, 4, 3),        // 64-bit DSUB overflow!
                    teq(11, 11),           // TrapReg TEQ trap!
                    jal(0x8000_0500),      // JAL with trapping delay slot reading $ra!
                    teq(31, 31),           // traps in delay slot -> BD=1, EPC=jal_pc!
                    bne(1, 0, -27),        // back to 0x418
                    daddiu(1, 1, -1),
                    beq(0, 0, -1),
                    NOP,
                ],
            );
        },
        &[60, 60, 60, 120, 120],
        true,
    );
}

#[test]
fn parity_delay_slot_mem_multi_store_burst_and_self_loop_unroll() {
    // 1. Delay-slot memory ops (LW/SW/SH/LD/SD) in JAL/JR/BEQ/BNE/BEQL/BNEL,
    //    including `jal fn; sw $ra, 0($sp)` (link override in delay slot!),
    //    nullified faulting delay-slot load on NOT-taken branch-likely,
    //    and faulting delay-slot misaligned load (verifying exact BD=1, EPC=branch_pc)!
    let fault_handler = [
        addiu(26, 26, 1),
        mfc0(27, c0::CAUSE as u32),
        ori(28, 28, 0),
        addu(28, 28, 27), // captures BD bit (bit 31) and ExcCode!
        dmfc0(29, c0::EPC as u32),
        daddiu(29, 29, 8), // skip branch + faulting delay slot
        dmtc0(29, c0::EPC as u32),
        eret(),
    ];
    assert_all_backends_bit_exact(
        0x10000,
        |state, bus| {
            state.pc = sext32(0x8000_0400);
            bus.load_program(0x0180, &fault_handler);
            bus.load_program(
                0x0400,
                &[
                    daddiu(1, 0, 5),       // counter
                    lui(29, 0x8000),
                    ori(29, 29, 0x3000),   // $sp = 0x8000_3000
                    lui(4, 0x8000),
                    ori(4, 4, 0x3001),     // misaligned addr
                    // 0x414: hot loop calling subroutine with delay-slot store of $ra!
                    jal(0x8000_0450),      // 0x414
                    sw(31, 0, 29),         // 0x418: delay slot stores NEW $ra (0x8000_041C)!
                    lw(5, 0, 29),          // 0x41C: load back stored $ra
                    // Branch-likely NOT taken with misaligned load in delay slot -> MUST nullify!
                    beql(1, 0, 2),         // 0x420: r1 != 0 -> NOT taken!
                    lw(6, 0, 4),           // 0x424: NULLIFIED! Must NOT raise AdEL!
                    // On r1 == 1, take branch with misaligned load in delay slot -> MUST raise AdEL with BD=1!
                    daddiu(7, 0, 1),       // 0x428
                    bne(1, 7, 3),          // 0x42C -> skips to 0x43C while r1 != 1!
                    NOP,                   // 0x430
                    beq(0, 0, 2),          // 0x434: TAKEN -> runs delay slot at 0x438!
                    lw(8, 0, 4),           // 0x438: AdEL in delay slot -> BD=1, EPC=0x8000_0434!
                    bne(1, 0, -11),        // 0x43C: back to 0x414 (delay at 0x440)
                    daddiu(1, 1, -1),      // 0x440
                    beq(0, 0, -1),         // 0x444
                    NOP,                   // 0x448
                    NOP,                   // 0x44C
                    // Subroutine at 0x450: returns with delay-slot `sh`!
                    lw(9, 0, 29),          // 0x450
                    daddu(10, 10, 9),      // 0x454
                    jr(31),                // 0x458
                    sh(1, 8, 29),          // 0x45C: delay-slot store!
                ],
            );
        },
        &[40, 40, 60, 80, 100],
        true,
    );

    // 2. Coalesced multi-store `memset` burst (16 consecutive `sw`s off same base!)
    //    AND tight conditional self-loop unrolling (`4×` for len<=8, `2×` for 9..=16)
    //    with mid-loop timer IRQ!
    let timer_handler = [
        addiu(26, 26, 1),
        mfc0(27, c0::COMPARE as u32),
        addiu(27, 27, 40),
        mtc0(27, c0::COMPARE as u32),
        eret(),
    ];
    assert_all_backends_bit_exact(
        0x20000,
        |state, bus| {
            state.pc = sext32(0x8000_0400);
            state
                .cop0
                .set_status(status::CU0 | status::CU1 | status::FR | status::IE | status::IM7);
            state.cop0.write32(c0::COUNT, 0);
            state.cop0.write32(c0::COMPARE, 35);
            bus.load_program(0x0180, &timer_handler);

            let mut prog = vec![
                lui(2, 0x8000),
                ori(2, 2, 0x4000), // dst = 0x8000_4000
                lui(3, 0xDEAD),
                ori(3, 3, 0xBEEF),
                daddiu(1, 0, 12), // 12 iterations of 16-store burst (768 bytes)
            ];
            // 16-store coalesced loop (`len = 19`, > 16 so tests multi-store without unroll):
            let burst_start = prog.len();
            for i in 0..16i16 {
                prog.push(sw(3, i * 4, 2));
            }
            prog.push(addiu(2, 2, 64));
            let back1 = -((prog.len() - burst_start + 1) as i16);
            prog.push(bne(1, 0, back1));
            prog.push(daddiu(1, 1, -1));

            // Tight 4x-unrolled self-loop WITH advancing-pointer store (`len = 5`):
            prog.push(daddiu(1, 0, 23));
            let unroll4_start = prog.len();
            prog.push(addu(4, 4, 1));
            prog.push(sw(4, 0, 2));
            prog.push(addiu(2, 2, 4));
            let back2 = -((prog.len() - unroll4_start + 1) as i16);
            prog.push(bne(1, 0, back2));
            prog.push(daddiu(1, 1, -1));

            // 2x-unrolled store-free self-loop (`len = 10`):
            prog.push(daddiu(1, 0, 17));
            let unroll2_start = prog.len();
            prog.push(addu(5, 5, 1));
            prog.push(xor(5, 5, 4));
            prog.push(sll(6, 5, 3));
            prog.push(srl(7, 5, 2));
            prog.push(addu(5, 6, 7));
            prog.push(daddu(8, 8, 5));
            prog.push(subu(9, 8, 1));
            prog.push(xor(5, 5, 9));
            let back3 = -((prog.len() - unroll2_start + 1) as i16);
            prog.push(bne(1, 0, back3));
            prog.push(daddiu(1, 1, -1));

            prog.push(beq(0, 0, -1));
            prog.push(NOP);
            bus.load_program(0x0400, &prog);
        },
        &[83, 127, 211, 307, 401],
        true,
    );
}
