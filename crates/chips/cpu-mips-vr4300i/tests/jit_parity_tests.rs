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
