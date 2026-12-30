// SPDX-License-Identifier: MIT
//! 100% Bit-Exact 4-Way Parity Tests for Hitachi SH-4:
//! Interpreter (`InterpreterExecutor`) ↔ Stage 1 IR (`DecodedBlockCache`) ↔
//! Stage 2A `jit-wasm` (`Sh4WasmJitBackend` + `IrReferenceRunner` + `validate_wasm_module`) ↔
//! Stage 2B Cranelift `native-jit` (`Sh4NativeJitBackend`).

#![cfg(feature = "jit-wasm")]

use wasmulator_cpu_sh4::{
    compile_block_to_wasm, decode_block_at, execute_ir_reference, lower_sh4_block_to_ir, sr_bit,
    BusSh4, CpuSh4, DecodedBlockCache, InterpreterExecutor, Sh4WasmJitBackend,
};
use wasmulator_jit_wasm::{validate_wasm_module, EmbeddedWasmRunner};

#[cfg(feature = "native-jit")]
use wasmulator_cpu_sh4::Sh4NativeJitBackend;

#[derive(Clone, PartialEq, Eq)]
struct ParityBus {
    ram: Vec<u8>,
    sq_bursts: Vec<(u32, [u8; 32])>,
}

impl ParityBus {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
            sq_bursts: Vec::new(),
        }
    }

    fn load_code(&mut self, paddr: u32, ops: &[u16]) {
        for (i, &op) in ops.iter().enumerate() {
            let off = (paddr as usize) + i * 2;
            self.ram[off..off + 2].copy_from_slice(&op.to_le_bytes());
        }
    }

    fn put_u32(&mut self, paddr: u32, val: u32) {
        let o = paddr as usize;
        self.ram[o..o + 4].copy_from_slice(&val.to_le_bytes());
    }
}

impl BusSh4 for ParityBus {
    fn read8(&mut self, paddr: u32) -> u8 {
        self.ram.get(paddr as usize).copied().unwrap_or(0)
    }
    fn read16(&mut self, paddr: u32) -> u16 {
        let o = paddr as usize;
        if o + 2 <= self.ram.len() {
            u16::from_le_bytes([self.ram[o], self.ram[o + 1]])
        } else {
            0
        }
    }
    fn read32(&mut self, paddr: u32) -> u32 {
        let o = paddr as usize;
        if o + 4 <= self.ram.len() {
            u32::from_le_bytes([
                self.ram[o],
                self.ram[o + 1],
                self.ram[o + 2],
                self.ram[o + 3],
            ])
        } else {
            0
        }
    }
    fn write8(&mut self, paddr: u32, val: u8) {
        if let Some(b) = self.ram.get_mut(paddr as usize) {
            *b = val;
        }
    }
    fn write16(&mut self, paddr: u32, val: u16) {
        let o = paddr as usize;
        if o + 2 <= self.ram.len() {
            self.ram[o..o + 2].copy_from_slice(&val.to_le_bytes());
        }
    }
    fn write32(&mut self, paddr: u32, val: u32) {
        let o = paddr as usize;
        if o + 4 <= self.ram.len() {
            self.ram[o..o + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    fn peek16(&self, paddr: u32) -> u16 {
        let o = paddr as usize;
        if o + 2 <= self.ram.len() {
            u16::from_le_bytes([self.ram[o], self.ram[o + 1]])
        } else {
            0
        }
    }
    fn write_store_queue(&mut self, paddr: u32, data: &[u8; 32]) {
        self.sq_bursts.push((paddr, *data));
    }
}

/// Run the exact same initial CPU state and bus across all 4 engines:
/// 1. Interpreter (`InterpreterExecutor`)
/// 2. Stage 1 IR (`DecodedBlockCache`)
/// 3. Stage 2A `jit-wasm` (`Sh4WasmJitBackend` with `hot_threshold = 2`)
/// 4. Stage 2B Cranelift `native-jit` (`Sh4NativeJitBackend` with `hot_threshold = 2`)
///
/// Asserts 100% bit-exact parity of `Sh4State`, RAM, Store Queue bursts, and cycle counts!
fn assert_four_way_parity<F>(init_bus: ParityBus, start_pc: u32, quantums: &[u32], init_cpu: F)
where
    F: Fn(&mut CpuSh4<InterpreterExecutor>),
{
    let mut base_interp = CpuSh4::with_executor(InterpreterExecutor);
    base_interp.set_sr(sr_bit::MD);
    base_interp.set_pc(start_pc);
    init_cpu(&mut base_interp);
    let init_state = base_interp.save_state();

    // 1. Interpreter
    let mut cpu_interp = base_interp;
    let mut bus_interp = init_bus.clone();

    // 2. Stage 1 IR
    let mut cpu_ir = CpuSh4::with_executor(DecodedBlockCache::new());
    cpu_ir.load_state(init_state.clone());
    let mut bus_ir = init_bus.clone();

    // 3. Stage 2A WASM-JIT (low threshold so hot blocks compile immediately!)
    let mut cpu_wasm = CpuSh4::with_executor(Sh4WasmJitBackend::with_hot_threshold(
        EmbeddedWasmRunner::default(),
        2,
    ));
    cpu_wasm.load_state(init_state.clone());
    let mut bus_wasm = init_bus.clone();

    // 4. Stage 2B Cranelift Native JIT
    #[cfg(feature = "native-jit")]
    let (mut cpu_native, mut bus_native) = {
        let mut c = CpuSh4::with_executor(Sh4NativeJitBackend::with_hot_threshold(2));
        c.load_state(init_state);
        (c, init_bus)
    };

    for (q_idx, &cycles) in quantums.iter().enumerate() {
        let c0 = cpu_interp.step_block(&mut bus_interp, cycles);
        let c1 = cpu_ir.step_block(&mut bus_ir, cycles);
        let c2 = cpu_wasm.step_block(&mut bus_wasm, cycles);

        assert_eq!(c0, c1, "quantum {q_idx}: interp vs Stage 1 IR cycle mismatch");
        assert_eq!(
            cpu_interp.state(),
            cpu_ir.state(),
            "quantum {q_idx}: interp vs Stage 1 IR state mismatch"
        );
        assert_eq!(
            bus_interp.ram, bus_ir.ram,
            "quantum {q_idx}: interp vs Stage 1 IR RAM mismatch"
        );
        assert_eq!(
            bus_interp.sq_bursts, bus_ir.sq_bursts,
            "quantum {q_idx}: interp vs Stage 1 IR SQ burst mismatch"
        );

        assert_eq!(
            c0, c2,
            "quantum {q_idx}: interp vs Stage 2A WASM-JIT cycle mismatch"
        );
        assert_eq!(
            cpu_interp.state(),
            cpu_wasm.state(),
            "quantum {q_idx}: interp vs Stage 2A WASM-JIT state mismatch"
        );
        assert_eq!(
            bus_interp.ram, bus_wasm.ram,
            "quantum {q_idx}: interp vs Stage 2A WASM-JIT RAM mismatch"
        );
        assert_eq!(
            bus_interp.sq_bursts, bus_wasm.sq_bursts,
            "quantum {q_idx}: interp vs Stage 2A WASM-JIT SQ burst mismatch"
        );

        #[cfg(feature = "native-jit")]
        {
            let c3 = cpu_native.step_block(&mut bus_native, cycles);
            assert_eq!(
                c0, c3,
                "quantum {q_idx}: interp vs Stage 2B Cranelift JIT cycle mismatch"
            );
            assert_eq!(
                cpu_interp.state(),
                cpu_native.state(),
                "quantum {q_idx}: interp vs Stage 2B Cranelift JIT state mismatch"
            );
            assert_eq!(
                bus_interp.ram, bus_native.ram,
                "quantum {q_idx}: interp vs Stage 2B Cranelift JIT RAM mismatch"
            );
            assert_eq!(
                bus_interp.sq_bursts, bus_native.sq_bursts,
                "quantum {q_idx}: interp vs Stage 2B Cranelift JIT SQ burst mismatch"
            );
        }
    }

    assert!(
        cpu_wasm.executor().jit_hits() > 0,
        "expected Stage 2A WASM-JIT to execute compiled blocks"
    );
    #[cfg(feature = "native-jit")]
    if cpu_native.executor().is_native_active() {
        assert!(
            cpu_native.executor().jit_hits() > 0,
            "expected Stage 2B Cranelift native-jit to execute compiled blocks"
        );
        assert_eq!(
            cpu_native.executor().native_stats().arena_resets,
            0,
            "expected zero false arena resets"
        );
    }
}

#[test]
fn test_four_way_parity_unrolled_dt_bfs_and_bt_loops_with_multi_store() {
    let mut bus = ParityBus::new(0x20000);
    // Input array at 0x0000_4000 (32 words)
    for i in 0..32u32 {
        bus.put_u32(0x4000 + i * 4, 0x1000_0001u32.wrapping_mul(i + 1));
    }

    // Loop 1 at 0x8000_1000 (tight 5-op delayed DT + BF/S loop, unrolled 4x!):
    //   1000: MOV.L @R4+, R0
    //   1002: ADD R0, R1
    //   1004: MOV.L R0, @R5
    //   1006: DT R6
    //   1008: BF/S 1000  (disp = (1000 - (1008+4))/2 = -6 -> 0xFA)
    //   100A: ADD #4, R5 (delay slot!)
    // Loop 2 at 0x8000_100C (tight non-delayed DT + BF loop, unrolled 4x!):
    //   100C: ADD #3, R2
    //   100E: XOR R2, R1
    //   1010: DT R7
    //   1012: BF 100C   (disp = (100C - (1012+4))/2 = -5 -> 0xFB)
    // End: BRA -2; NOP
    let ops: [u16; 12] = [
        0x6046, // MOV.L @R4+, R0
        0x310C, // ADD R0, R1
        0x2502, // MOV.L R0, @R5
        0x4610, // DT R6
        0x8FFA, // BF/S 0x8000_1000
        0x7504, // ADD #4, R5 (delay slot)
        0x7203, // ADD #3, R2
        0x212A, // XOR R2, R1
        0x4710, // DT R7
        0x8BFB, // BF 0x8000_100C
        0xAFFE, // BRA -2 (idle spin)
        0x0009, // NOP
    ];
    bus.load_code(0x1000, &ops);

    // Verify WASM 1.0 module validation & IrReferenceRunner directly on Loop 1!
    let block = decode_block_at(&bus, 0x8000_1000, 0x1000);
    let ir = lower_sh4_block_to_ir(&block).expect("lower Loop 1");
    let compiled = compile_block_to_wasm(&block)
        .expect("eligible")
        .expect("compile to wasm");
    validate_wasm_module(&compiled.wasm_bytes).expect("valid WASM 1.0 MVP module");

    // Verify IrReferenceRunner matches single-step Interpreter for one unrolled invocation
    let mut ref_cpu = CpuSh4::with_executor(InterpreterExecutor);
    ref_cpu.set_sr(sr_bit::MD);
    ref_cpu.set_pc(0x8000_1000);
    ref_cpu.set_gpr(4, 0x8000_4000);
    ref_cpu.set_gpr(5, 0x8000_5000);
    ref_cpu.set_gpr(6, 10);
    let mut ref_bus = bus.clone();
    let mut ir_state = ref_cpu.save_state();
    let mut ir_bus = bus.clone();

    let outcome = execute_ir_reference(&ir, &mut ir_state, &mut ir_bus, 1000).expect("IR ref run");
    let interp_cyc = ref_cpu.step_block(&mut ref_bus, outcome.cycles);
    assert_eq!(interp_cyc, outcome.cycles);
    assert_eq!(ref_cpu.state(), &ir_state);
    assert_eq!(ref_bus.ram, ir_bus.ram);

    // Full 4-way parity across varied quantum sizes!
    assert_four_way_parity(
        bus,
        0x8000_1000,
        &[19, 37, 64, 113, 250, 500],
        |cpu| {
            cpu.set_gpr(4, 0x8000_4000);
            cpu.set_gpr(5, 0x8000_5000);
            cpu.set_gpr(6, 32);
            cpu.set_gpr(7, 25);
        },
    );
}

#[test]
fn test_four_way_parity_alu_div1_mul_shifts_coalesced_stores_and_branches() {
    let mut bus = ParityBus::new(0x20000);
    bus.put_u32(0x1080, 0x89AB_CDEF);

    // Exercises: coalesced multi-store/load on unmodified base R8, DMULS.L, DMULU.L,
    // ADDC/SUBC/ADDV/SUBV/NEGC, SHAD/SHLD, ROTCL/ROTCR, CMP/STR, DIV0U+DIV1, BSR/RTS!
    let ops: [u16; 32] = [
        // 1000: loop body
        0xD01F, // MOV.L @(0x1080), R0  (1000+4=1004; + 0x1F*4 = 1080)
        0x1800, // MOV.L R0, @(0, R8)
        0x1811, // MOV.L R1, @(4, R8)
        0x1822, // MOV.L R2, @(8, R8)
        0x5380, // MOV.L @(0, R8), R3
        0x5481, // MOV.L @(4, R8), R4
        0x334E, // ADDC R4, R3
        0x334F, // ADDV R4, R3
        0x334A, // SUBC R4, R3
        0x334B, // SUBV R4, R3
        0x653A, // NEGC R3, R5
        0x354D, // DMULS.L R4, R5
        0x060A, // STS MACH, R6
        0x071A, // STS MACL, R7
        0x3675, // DMULU.L R7, R6
        0x465C, // SHAD R5, R6
        0x475D, // SHLD R5, R7
        0x4624, // ROTCL R6
        0x4725, // ROTCR R7
        0x267C, // CMP/STR R7, R6
        0x0019, // DIV0U
        0x3624, // DIV1 R2, R6
        0x3624, // DIV1 R2, R6
        0x316C, // ADD R6, R1
        0x217A, // XOR R7, R1
        0xB003, // BSR +6 -> calls subroutine at 103C!
        0x7205, // ADD #5, R2 (delay slot)
        0x4910, // DT R9
        0x8FE2, // BF/S 0x8000_1000 (disp = (1000 - (1038+4))/2 = -30 = 0xE2)
        0x0009, // NOP (delay slot)
        0xAFFE, // BRA -2 (done)
        0x0009, // NOP
    ];
    bus.load_code(0x1000, &ops);

    // Subroutine at 0x8000_103C (phys 0x103C; wait: BSR at 1032 -> 1032+4+6 = 103C):
    //   103C: SWAP.W R1, R1
    //   103E: XTRCT R2, R1
    //   1040: RTS
    //   1042: MOV.L R1, @(12, R8)  (memory store in RTS delay slot!)
    let sub: [u16; 4] = [0x6119, 0x212D, 0x000B, 0x1813];
    bus.load_code(0x103C, &sub);

    assert_four_way_parity(
        bus,
        0x8000_1000,
        &[29, 71, 130, 300, 1000],
        |cpu| {
            cpu.set_gpr(1, 0x1357_9BDF);
            cpu.set_gpr(2, 0x0012_3456);
            cpu.set_gpr(8, 0x8000_6000);
            cpu.set_gpr(9, 24);
        },
    );
}

#[test]
fn test_four_way_parity_self_modifying_code() {
    let mut bus = ParityBus::new(0x10000);
    // Loop runs 6 times so block at 0x8000_1000 gets JIT-compiled (threshold=2),
    // then overwrites instruction at 0x8000_1004 (`ADD #1, R1` -> `ADD #10, R1`)
    // and runs 6 more times — verifying SMC invalidation across all 4 engines!
    let ops: [u16; 14] = [
        0x7101, // 1000: ADD #1, R1
        0x4210, // 1002: DT R2
        0x8FFD, // 1004: BF/S 0x8000_1000 (1004+4 - 6 = 1002? Wait: 1004+4 - 8 = 1000 -> disp=-4 = 0xFC)
        0x0009, // 1006: NOP
        // Patch 0x8000_1000 from 0x7101 (ADD #1, R1) to 0x710A (ADD #10, R1)!
        0x2341, // 1008: MOV.W R4, @R3
        0x4510, // 100A: DT R5 (outer loop counter = 2)
        0x8FF8, // 100C: BF/S 0x8000_1000 (100C+4 - 16 = 1000 -> disp=-8 = 0xF8)
        0xE206, // 100E: MOV #6, R2 (delay slot reloads inner loop count!)
        0xAFFE, // 1010: BRA -2
        0x0009, // 1012: NOP
        0x0009, 0x0009, 0x0009, 0x0009,
    ];
    let mut fixed = ops;
    fixed[2] = 0x8FFC;
    bus.load_code(0x1000, &fixed);

    assert_four_way_parity(bus, 0x8000_1000, &[40, 80, 120, 200], |cpu| {
        cpu.set_gpr(1, 0);
        cpu.set_gpr(2, 6);
        cpu.set_gpr(3, 0x8000_1000);
        cpu.set_gpr(4, 0x710A); // ADD #10, R1
        cpu.set_gpr(5, 2);
    });
}

#[test]
fn test_four_way_parity_mixed_fpu_sq_tmu_irq_and_guarded_delay_slot() {
    let mut bus = ParityBus::new(0x20000);

    // Mixed kernel running hot JIT loops interleaved with:
    //  - FPU FTRV + FIPR (Stage 1 fallback)
    //  - Store Queue writes (`0xE000_0000`) + `PREF @Rn` burst (triggers JIT guard exit cleanly!)
    //  - TMU0 timer underflow IRQ mid-execution (tests exact budget capping across all 4 engines!)
    //  - Delay-slot store targeting Store Queue (tests guard-before-commit rollback!)
    let ops: [u16; 16] = [
        // 1000: Hot integer loop (runs 8x per outer iter)
        0x7103, // 1000: ADD #3, R1
        0x2612, // 1002: MOV.L R1, @R6  (RAM store)
        0x4210, // 1004: DT R2
        0x8FFB, // 1006: BF/S 0x8000_1000 (disp=-5 -> 1006+4 - 10 = 1000)
        0x7604, // 1008: ADD #4, R6 (delay slot)
        // 100A: Stage 1 fallback ops: FPU FTRV + Store Queue write in BRA delay slot + PREF!
        0xF1FD, // 100A: FTRV XMTRX, FV0
        0xA000, // 100C: BRA +0 -> next insn is 1010
        0x2712, // 100E: MOV.L R1, @R7 (delay slot writes to SQ0 0xE000_0000!)
        0x0783, // 1010: PREF @R7 (flushes SQ0 burst!)
        0x4310, // 1012: DT R3 (outer count)
        0x8FF4, // 1014: BF/S 0x8000_1000 (1014+4 - 24 = 1000 -> disp=-12 = 0xF4)
        0xE208, // 1016: MOV #8, R2 (delay slot)
        0xAFFE, // 1018: BRA -2
        0x0009, // 101A: NOP
        0x0009, 0x0009,
    ];
    bus.load_code(0x1000, &ops);

    // TMU0 IRQ handler at VBR + 0x600 = 0x8000_5600:
    //   Clears TMU0.TCR.UNF (writes 0x0020 to 0xFFD8_0010), increments R12, RTE!
    let irq_ops: [u16; 6] = [
        0xE020, // MOV #0x20, R0
        0x2D01, // MOV.W R0, @R13 (R13 = 0xFFD8_0010 = TCR0)
        0x7C01, // ADD #1, R12 (Bank 1/shared R12 counter!)
        0x002B, // RTE
        0x0009, // NOP
        0x0009,
    ];
    bus.load_code(0x5600, &irq_ops);

    assert_four_way_parity(
        bus,
        0x8000_1000,
        &[31, 47, 83, 127, 256, 512],
        |cpu| {
            cpu.set_vbr(0x8000_5000);
            cpu.set_gpr(1, 1);
            cpu.set_gpr(2, 8);
            cpu.set_gpr(3, 6);
            cpu.set_gpr(6, 0x8000_7000);
            cpu.set_gpr(7, 0xE000_0000); // SQ0
            cpu.set_gpr(12, 0);
            cpu.set_gpr(13, 0xFFD8_0010); // TMU0 TCR0
            cpu.mmu_mut().write_qacr(0, 0x10); // TA 0x1000_0000

            // Identity * 2 matrix in XF for FTRV
            for i in 0..4 {
                cpu.fpu_mut().set_xf_f32(i * 4 + i, 2.0);
                cpu.fpu_mut().set_fr_f32(i, (i + 1) as f32);
            }

            // Enable TMU0 timer underflow IRQ every 64 cycles (TCNT=3, TCOR=3, TPSC=0 -> 4*16=64 cyc)
            cpu.periph_mut().intc.ipra = 0x4000; // prio 4 > IMASK 0
            cpu.periph_mut().tmu.channels[0].tcor = 3;
            cpu.periph_mut().tmu.channels[0].tcnt = 3;
            cpu.periph_mut().tmu.channels[0].tcr = 0x0020; // UNIE=1, TPSC=0
            cpu.periph_mut().tmu.tstr = 1;
        },
    );
}

#[test]
fn test_four_way_parity_stage1_dirty_pages_dedup_and_gbr_indexed_ops() {
    let mut bus = ParityBus::new(0x20000);
    // Repeated Stage 1 fallback `FMOV.S` stores (32 writes to the same RAM page!) mixed with
    // hot JIT GBR/indexed/pre-dec/post-inc/shift/compare loops: verifies zero false arena resets
    // (`dirty_pages` dedup) AND 100% 4-way bit-exact parity!
    let ops: [u16; 26] = [
        // Hot JIT loop: GBR & R0-indexed byte/word/long loads/stores, pre-dec, shifts, compares
        0xC201, // MOV.L R0, @(4, GBR)
        0xC601, // MOV.L @(4, GBR), R0
        0x0516, // MOV.L R1, @(R0, R5)
        0x025E, // MOV.L @(R0, R5), R2
        0x2426, // MOV.L R2, @-R4
        0x6346, // MOV.L @R4+, R3
        0x4308, // SHLL2 R3
        0x4309, // SHLR2 R3
        0x4318, // SHLL8 R3
        0x4319, // SHLR8 R3
        0x4328, // SHLL16 R3
        0x4329, // SHLR16 R3
        0x3312, // CMP/HS R1, R3
        0x0629, // MOVT R6
        0x3316, // CMP/HI R1, R3
        0x3317, // CMP/GT R1, R3
        0x4311, // CMP/PZ R3
        0x4315, // CMP/PL R3
        0x2139, // AND R3, R1
        0xC9FF, // AND #0xFF, R0
        0xCB04, // OR #0x04, R0
        0xCA04, // XOR #0x04, R0
        // Stage 1 fallback: FPU store repeated to the same RAM page (deduplicated dirty_pages!)
        0xF70A, // FMOV.S FR0, @R7
        0x4810, // DT R8
        0x8FE6, // BF/S 0x8000_1000 (1030+4 - 52 = 1000 -> disp=-26 = 0xE6)
        0x7107, // ADD #7, R1 (delay slot)
    ];
    bus.load_code(0x1000, &ops);
    bus.load_code(0x1034, &[0xAFFE, 0x0009]); // BRA -2; NOP

    assert_four_way_parity(
        bus,
        0x8000_1000,
        &[40, 90, 200, 600, 1200],
        |cpu| {
            cpu.set_gbr(0x8000_8000);
            cpu.set_gpr(0, 0x0000_0008);
            cpu.set_gpr(1, 0x0123_4567);
            cpu.set_gpr(4, 0x8000_9040);
            cpu.set_gpr(5, 0x8000_9000);
            cpu.set_gpr(7, 0x8000_A000);
            cpu.set_gpr(8, 32);
            cpu.fpu_mut().set_fr_f32(0, 3.5);
        },
    );
}

#[test]
fn test_four_way_parity_guarded_misaligned_and_oc_ram_fallback() {
    let mut bus = ParityBus::new(0x10000);
    // Block accesses OC RAM (`0x7C00_0010`) and then intentionally triggers a misaligned
    // word read (`0x8000_3001`) inside a hot JIT block -> verifies exact guard exit & exception parity!
    let ops: [u16; 10] = [
        0x7101, // 1000: ADD #1, R1
        0x2212, // 1002: MOV.L R1, @R2  (R2 = OC RAM 0x7C00_0010 -> JIT guard exit to Stage 1!)
        0x6322, // 1004: MOV.L @R2, R3  (reads back from OC RAM!)
        0x4410, // 1006: DT R4
        0x8FFB, // 1008: BF/S 1000 (disp=-5)
        0x0009, // 100A: NOP
        0x6561, // 100C: MOV.W @R6, R5  (R6 = 0x8000_3001 misaligned -> Address Error Load 0x0E0!)
        0x0009, // 100E: NOP
        0xAFFE, // 1010: BRA -2
        0x0009, // 1012: NOP
    ];
    bus.load_code(0x1000, &ops);
    // Exception handler at VBR + 0x100 = 0x8000_4100: record R7 = 0x99 and spin!
    bus.load_code(0x4100, &[0xE77F, 0xAFFE, 0x0009]);

    assert_four_way_parity(bus, 0x8000_1000, &[25, 50, 100], |cpu| {
        cpu.set_vbr(0x8000_4000);
        cpu.mmu_mut().write_ccr(wasmulator_cpu_sh4::ccr_bit::ORA);
        cpu.set_gpr(1, 10);
        cpu.set_gpr(2, 0x7C00_0010);
        cpu.set_gpr(4, 6);
        cpu.set_gpr(6, 0x8000_3001); // misaligned!
    });
}

#[test]
fn test_four_way_parity_rte_to_user_mode_from_p1_p2_p3_and_cross_page() {
    // Verify `RTE` returning from P1 (`0x8000_xxxx`), P2 (`0xA000_xxxx`), and P3 (`0xC000_xxxx`)
    // handlers to `SSR.MD == 0` user mode (`0x0000_2000`) succeeds identically across all 4 engines
    // (Interpreter, Stage 1 IR, Stage 2A WASM-JIT, Stage 2B Cranelift Native JIT) across all
    // quantum boundaries (including quantum = 1 splitting right between `RTE` and its delay slot!).
    for &(handler_pc, delay_op, expected_r0, expected_r1) in &[
        // Intra-page P1 handler: RTE; NOP -> U0 MOV #0x42, R0
        (0x8000_1000u32, 0x0009u16, 0x42u32, 0x00u32),
        // Intra-page P2 handler: RTE; MOV #0x19, R1 (writes user Bank 0 R1 under restored SSR.RB=0!)
        (0xA000_1000u32, 0xE119u16, 0x42u32, 0x19u32),
        // Intra-page P3 handler: RTE; NOP -> U0 MOV #0x42, R0
        (0xC000_1000u32, 0x0009u16, 0x42u32, 0x00u32),
        // Cross-page P1 handler: RTE at 0x8000_1FFE, delay slot at 0x8000_2000!
        (0x8000_1FFEu32, 0xE12Au16, 0x42u32, 0x2Au32),
    ] {
        let mut bus = ParityBus::new(0x10000);
        let h_paddr = handler_pc & 0x1FFF_FFFF;
        bus.load_code(h_paddr, &[0x002B, delay_op]); // RTE; delay_op

        // User-mode target at U0 0x0000_3000 (phys 0x3000):
        //   3000: MOV #0x42, R0
        //   3002: ADD #1, R3
        //   3004: DT R4
        //   3006: BF 0x0000_3002
        //   3008: BRA -2; NOP
        bus.load_code(0x3000, &[0xE042, 0x7301, 0x4410, 0x8BFC, 0xAFFE, 0x0009]);

        // Test BOTH single-cycle quantum (splits RTE from its delay slot!) and larger quantums!
        for quantums in [&[1u32, 1, 1, 10, 20][..], &[3u32, 15, 21][..]] {
            let mut base_interp = CpuSh4::with_executor(InterpreterExecutor);
            base_interp.set_vbr(0x8000_5000);
            base_interp.set_sr(sr_bit::MD | sr_bit::BL | sr_bit::RB);
            base_interp.set_pc(handler_pc);
            base_interp.state_mut().spc = 0x0000_3000;
            base_interp.state_mut().ssr = 0x0000_0000; // MD = 0 (User mode), BL = 0, RB = 0
            base_interp.set_gpr_bank(4, 6); // Bank 0 R4 = 6 (becomes active R4 after RTE!)
            let init_state = base_interp.save_state();

            let mut cpu_interp = base_interp;
            let mut bus_interp = bus.clone();

            let mut cpu_ir = CpuSh4::with_executor(DecodedBlockCache::new());
            cpu_ir.load_state(init_state.clone());
            let mut bus_ir = bus.clone();

            let mut cpu_wasm = CpuSh4::with_executor(Sh4WasmJitBackend::with_hot_threshold(
                EmbeddedWasmRunner::default(),
                2,
            ));
            cpu_wasm.load_state(init_state.clone());
            let mut bus_wasm = bus.clone();

            #[cfg(feature = "native-jit")]
            let (mut cpu_native, mut bus_native) = {
                let mut c = CpuSh4::with_executor(Sh4NativeJitBackend::with_hot_threshold(2));
                c.load_state(init_state);
                (c, bus.clone())
            };

            for (q_idx, &cycles) in quantums.iter().enumerate() {
                let c0 = cpu_interp.step_block(&mut bus_interp, cycles);
                let c1 = cpu_ir.step_block(&mut bus_ir, cycles);
                let c2 = cpu_wasm.step_block(&mut bus_wasm, cycles);

                assert_eq!(c0, c1, "handler=0x{handler_pc:08X} q={q_idx} interp vs IR cycles");
                assert_eq!(
                    cpu_interp.state(),
                    cpu_ir.state(),
                    "handler=0x{handler_pc:08X} q={q_idx} interp vs IR state"
                );
                assert_eq!(c0, c2, "handler=0x{handler_pc:08X} q={q_idx} interp vs wasm cycles");
                assert_eq!(
                    cpu_interp.state(),
                    cpu_wasm.state(),
                    "handler=0x{handler_pc:08X} q={q_idx} interp vs wasm state"
                );

                #[cfg(feature = "native-jit")]
                {
                    let c3 = cpu_native.step_block(&mut bus_native, cycles);
                    assert_eq!(c0, c3, "handler=0x{handler_pc:08X} q={q_idx} interp vs native cycles");
                    assert_eq!(
                        cpu_interp.state(),
                        cpu_native.state(),
                        "handler=0x{handler_pc:08X} q={q_idx} interp vs native state"
                    );
                }
            }

            // Verify user-mode execution succeeded cleanly with zero faults!
            // (`DT R4` down to 0 leaves `SR.T == 1`, `SR.MD == 0`, `SR.BL == 0`, `SR.RB == 0`.)
            assert_eq!(
                cpu_interp.sr(),
                sr_bit::T,
                "handler=0x{handler_pc:08X} must end in MD=0 user mode with T=1"
            );
            assert_eq!(cpu_interp.gpr(0), expected_r0);
            assert_eq!(cpu_interp.gpr(1), expected_r1);
            assert_eq!(cpu_interp.gpr(3), 6);
            assert_eq!(cpu_interp.pc(), 0x0000_3008);
        }
    }
}
