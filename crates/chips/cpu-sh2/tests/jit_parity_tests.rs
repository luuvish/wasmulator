// SPDX-License-Identifier: MIT
//! 100% Bit-Exact 4-Way Parity & Exact Page/Sub-Page SMC Invalidation Tests for Hitachi SH-2:
//! `Sh2Interpreter` ↔ Stage 1 IR (`DecodedBlockCache`) ↔
//! Stage 2A `jit-wasm` (`Sh2WasmJitBackend` + `IrReferenceRunner` + `validate_wasm_module`) ↔
//! Stage 2B Cranelift `native-jit` (`Sh2NativeJitBackend`).

#![cfg(feature = "jit-wasm")]

use wasmulator_cpu_sh2::{
    ccr_bit, compile_block_to_wasm, decode_block_at, execute_ir_reference, lower_sh2_block_to_ir,
    reg, CpuSh2, DecodedBlockCache, FrtState, Sh2Bus, Sh2Interpreter, Sh2WasmJitBackend,
};
use wasmulator_jit_wasm::{validate_wasm_module, EmbeddedWasmRunner};

#[cfg(feature = "native-jit")]
use wasmulator_cpu_sh2::Sh2NativeJitBackend;

/// Big-Endian Work RAM / SDRAM test bus mapped at `0x0600_0000` (with alias in `0x0000_0000`)
/// matching both Sega Saturn Work RAM High and Sega 32X SDRAM!
#[derive(Clone, PartialEq, Eq)]
struct ParityBus {
    ram: Vec<u8>,
}

impl ParityBus {
    fn new(size: usize) -> Self {
        Self { ram: vec![0; size] }
    }

    #[inline]
    fn idx(&self, addr: u32) -> usize {
        (addr & 0x000F_FFFF) as usize
    }

    fn load_code(&mut self, addr: u32, ops: &[u16]) {
        for (i, &op) in ops.iter().enumerate() {
            let off = self.idx(addr) + i * 2;
            self.ram[off..off + 2].copy_from_slice(&op.to_be_bytes());
        }
    }

    fn put_u32(&mut self, addr: u32, val: u32) {
        let off = self.idx(addr);
        self.ram[off..off + 4].copy_from_slice(&val.to_be_bytes());
    }
}

impl Sh2Bus for ParityBus {
    fn read8(&mut self, addr: u32) -> u8 {
        let o = self.idx(addr);
        self.ram.get(o).copied().unwrap_or(0)
    }
    fn read16(&mut self, addr: u32) -> u16 {
        let o = self.idx(addr);
        if o + 2 <= self.ram.len() {
            u16::from_be_bytes([self.ram[o], self.ram[o + 1]])
        } else {
            0
        }
    }
    fn read32(&mut self, addr: u32) -> u32 {
        let o = self.idx(addr);
        if o + 4 <= self.ram.len() {
            u32::from_be_bytes([
                self.ram[o],
                self.ram[o + 1],
                self.ram[o + 2],
                self.ram[o + 3],
            ])
        } else {
            0
        }
    }
    fn write8(&mut self, addr: u32, val: u8) {
        let o = self.idx(addr);
        if let Some(b) = self.ram.get_mut(o) {
            *b = val;
        }
    }
    fn write16(&mut self, addr: u32, val: u16) {
        let o = self.idx(addr);
        if o + 2 <= self.ram.len() {
            self.ram[o..o + 2].copy_from_slice(&val.to_be_bytes());
        }
    }
    fn write32(&mut self, addr: u32, val: u32) {
        let o = self.idx(addr);
        if o + 4 <= self.ram.len() {
            self.ram[o..o + 4].copy_from_slice(&val.to_be_bytes());
        }
    }
    fn read_code16(&self, addr: u32) -> u16 {
        let o = self.idx(addr);
        if o + 2 <= self.ram.len() {
            u16::from_be_bytes([self.ram[o], self.ram[o + 1]])
        } else {
            0
        }
    }
}

/// Run the exact same initial CPU state and bus across all 4 engines:
/// 1. `Sh2Interpreter`
/// 2. Stage 1 IR (`DecodedBlockCache`)
/// 3. Stage 2A `jit-wasm` (`Sh2WasmJitBackend` with `hot_threshold = 2`)
/// 4. Stage 2B Cranelift `native-jit` (`Sh2NativeJitBackend` with `hot_threshold = 2`)
///
/// Asserts 100% bit-exact parity of `Sh2State` (including `Sh2Cache` tags/LRU/data &
/// `OnChipPeripherals`!), RAM, and exact SH-2 cycle counts!
fn assert_four_way_parity<F>(
    init_bus: ParityBus,
    start_pc: u32,
    quantums: &[u32],
    require_jit_hits: bool,
    init_cpu: F,
) where
    F: Fn(&mut CpuSh2<Sh2Interpreter>),
{
    let mut base_interp = CpuSh2::with_executor(Sh2Interpreter);
    base_interp.set_sr(0x0000_0000);
    base_interp.set_pc(start_pc);
    init_cpu(&mut base_interp);
    let init_state = base_interp.save_state();

    // 1. Interpreter
    let mut cpu_interp = base_interp;
    let mut bus_interp = init_bus.clone();

    // 2. Stage 1 IR
    let mut cpu_ir = CpuSh2::with_executor(DecodedBlockCache::new());
    cpu_ir.load_state(init_state.clone());
    let mut bus_ir = init_bus.clone();

    // 3. Stage 2A WASM-JIT
    let mut cpu_wasm = CpuSh2::with_executor(Sh2WasmJitBackend::with_hot_threshold(
        EmbeddedWasmRunner::default(),
        2,
    ));
    cpu_wasm.load_state(init_state.clone());
    let mut bus_wasm = init_bus.clone();

    // 4. Stage 2B Cranelift Native JIT
    #[cfg(feature = "native-jit")]
    let (mut cpu_native, mut bus_native) = {
        let mut c = CpuSh2::with_executor(Sh2NativeJitBackend::with_hot_threshold(2));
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
        }
    }

    if require_jit_hits {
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
}

#[test]
fn test_four_way_parity_unrolled_dt_bfs_and_bf_loops_cached_and_uncached() {
    let mut bus = ParityBus::new(0x20000);
    for i in 0..32u32 {
        bus.put_u32(0x0600_4000 + i * 4, 0x1000_0001u32.wrapping_mul(i + 1));
    }

    // Loop 1 at 0x0600_1000 (tight 6-op delayed DT + BF/S loop, unrolled 4×!):
    //   1000: MOV.L @R4+, R0
    //   1002: ADD R0, R1
    //   1004: MOV.L R0, @R5
    //   1006: DT R6
    //   1008: BF/S 0x0600_1000 (disp = -6 = 0xFA)
    //   100A: ADD #4, R5 (delay slot)
    // Loop 2 at 0x0600_100C (tight non-delayed DT + BF loop, unrolled 4×!):
    //   100C: ADD #3, R2
    //   100E: XOR R2, R1
    //   1010: DT R7
    //   1012: BF 0x0600_100C   (disp = -5 = 0xFB)
    // End: BRA -2; NOP
    let ops: [u16; 12] = [
        0x6046, 0x310C, 0x2502, 0x4610, 0x8FFA, 0x7504, 0x7203, 0x212A, 0x4710, 0x8BFB, 0xAFFE,
        0x0009,
    ];
    bus.load_code(0x0600_1000, &ops);

    // Validate emitted WASM 1.0 MVP module & IrReferenceRunner directly!
    let block = decode_block_at(&bus, 0x0600_1000);
    let ir = lower_sh2_block_to_ir(&block).expect("lower Loop 1");
    let compiled = compile_block_to_wasm(&block)
        .expect("eligible")
        .expect("compile to wasm");
    validate_wasm_module(&compiled.wasm_bytes).expect("valid WASM 1.0 MVP module");

    let mut ref_cpu = CpuSh2::with_executor(Sh2Interpreter);
    ref_cpu.set_sr(0);
    ref_cpu.set_pc(0x0600_1000);
    ref_cpu.set_gpr(4, 0x0600_4000);
    ref_cpu.set_gpr(5, 0x0600_5000);
    ref_cpu.set_gpr(6, 10);
    let mut ref_bus = bus.clone();
    let mut ir_state = ref_cpu.save_state();
    let mut ir_bus = bus.clone();

    let outcome = execute_ir_reference(&ir, &mut ir_state, &mut ir_bus, 1000).expect("IR ref run");
    let interp_cyc = ref_cpu.step_block(&mut ref_bus, outcome.cycles);
    assert_eq!(interp_cyc, outcome.cycles);
    assert_eq!(ref_cpu.state(), &ir_state);
    assert_eq!(ref_bus.ram, ir_bus.ram);

    // Verify 4-way parity BOTH with `CCR.CE == 0` AND with `CCR.CE == 1` (4 KiB cache ON)!
    for cache_en in [false, true] {
        assert_four_way_parity(
            bus.clone(),
            0x0600_1000,
            &[19, 37, 64, 113, 250, 500],
            true,
            |cpu| {
                if cache_en {
                    cpu.cache_mut().write_ccr(ccr_bit::CE | ccr_bit::CP);
                }
                cpu.set_gpr(4, 0x0600_4000);
                cpu.set_gpr(5, 0x0600_5000);
                cpu.set_gpr(6, 32);
                cpu.set_gpr(7, 25);
            },
        );
    }
}

#[test]
fn test_four_way_parity_alu_div1_m_eq_n_mul_shifts_coalesced_stores_and_subroutine() {
    let mut bus = ParityBus::new(0x20000);
    bus.put_u32(0x0600_1080, 0x89AB_CDEF);

    let ops: [u16; 32] = [
        0xD01F, // 1000: MOV.L @(0x0600_1080), R0
        0x1800, // 1002: MOV.L R0, @(0, R8)
        0x1811, // 1004: MOV.L R1, @(4, R8)
        0x1822, // 1006: MOV.L R2, @(8, R8)
        0x5380, // 1008: MOV.L @(0, R8), R3
        0x5481, // 100A: MOV.L @(4, R8), R4
        0x334E, // 100C: ADDC R4, R3
        0x334F, // 100E: ADDV R4, R3
        0x334A, // 1010: SUBC R4, R3
        0x334B, // 1012: SUBV R4, R3
        0x653A, // 1014: NEGC R3, R5
        0x354D, // 1016: DMULS.L R4, R5 (2 cyc)
        0x060A, // 1018: STS MACH, R6
        0x071A, // 101A: STS MACL, R7
        0x3675, // 101C: DMULU.L R7, R6 (2 cyc)
        0x267E, // 101E: MULU.W R7, R6 (2 cyc)
        0x267F, // 1020: MULS.W R7, R6 (2 cyc)
        0x4624, // 1022: ROTCL R6
        0x4725, // 1024: ROTCR R7
        0x267C, // 1026: CMP/STR R7, R6
        0x0019, // 1028: DIV0U
        0x3624, // 102A: DIV1 R2, R6
        0x3664, // 102C: DIV1 R6, R6 (m == n Renesas edge case inside JIT!)
        0x316C, // 102E: ADD R6, R1
        0x217A, // 1030: XOR R7, R1
        0xB003, // 1032: BSR +6 -> calls subroutine at 103C!
        0x7205, // 1034: ADD #5, R2 (delay slot)
        0x4910, // 1036: DT R9
        0x8FE2, // 1038: BF/S 0x0600_1000
        0x0009, // 103A: NOP
        0xAFFE, // 103C.. wait: BSR at 1032 -> 1032+4+6 = 103C! Put end at 103C? No, BSR +4 = 103E!
        0x0009,
    ];
    let mut fixed = ops;
    fixed[25] = 0xB005; // BSR at 1032 -> 1032+4 + 10 = 1040!
    bus.load_code(0x0600_1000, &fixed);

    // Subroutine at 0x0600_1040:
    //   1040: SWAP.W R1, R1
    //   1042: XTRCT R2, R1
    //   1044: RTS
    //   1046: MOV.L R1, @(12, R8) (delay-slot store!)
    bus.load_code(0x0600_1040, &[0x6119, 0x212D, 0x000B, 0x1813]);

    assert_four_way_parity(
        bus,
        0x0600_1000,
        &[29, 71, 130, 300, 1000],
        true,
        |cpu| {
            cpu.set_gpr(1, 0x1357_9BDF);
            cpu.set_gpr(2, 0x0012_3456);
            cpu.set_gpr(8, 0x0600_6000);
            cpu.set_gpr(9, 24);
        },
    );
}

#[test]
fn test_exact_subpage_smc_invalidation_and_cache_through_smc_parity() {
    // 1. Exact page/sub-page SMC check:
    //    Hot loop code resides at 0x0600_1000..0x0600_100C (64B line 0).
    //    Loop writes data to 0x0600_1800 (SAME 4 KiB page, 64B line 32!).
    //    Must incur ZERO false SMC invalidations in Stage 1, Stage 2A, and Stage 2B!
    let mut bus = ParityBus::new(0x20000);
    let ops: [u16; 8] = [
        0x7101, // 1000: ADD #1, R1
        0x2312, // 1002: MOV.L R1, @R3  (R3 = 0x0600_1800, same 4 KiB page, different 64B line!)
        0x4210, // 1004: DT R2
        0x8FFB, // 1006: BF/S 0x0600_1000 (disp=-5 -> 1006+4 - 10 = 1000)
        0x0009, // 1008: NOP
        0xAFFE, // 100A: BRA -2
        0x0009, // 100C: NOP
        0x0009,
    ];
    bus.load_code(0x0600_1000, &ops);

    let mut cpu_ir = CpuSh2::with_executor(DecodedBlockCache::new());
    cpu_ir.set_pc(0x0600_1000);
    cpu_ir.set_gpr(2, 20);
    cpu_ir.set_gpr(3, 0x0600_1800);
    let mut b_ir = bus.clone();
    cpu_ir.step_block(&mut b_ir, 500);
    assert_eq!(cpu_ir.gpr(1), 20);
    assert_eq!(
        cpu_ir.executor().smc_invalidations(),
        0,
        "non-overlapping same-page data write must cause ZERO Stage 1 SMC invalidations!"
    );

    let mut cpu_wasm = CpuSh2::with_executor(Sh2WasmJitBackend::with_hot_threshold(
        EmbeddedWasmRunner::default(),
        2,
    ));
    cpu_wasm.set_pc(0x0600_1000);
    cpu_wasm.set_gpr(2, 20);
    cpu_wasm.set_gpr(3, 0x0600_1800);
    let mut b_wasm = bus.clone();
    cpu_wasm.step_block(&mut b_wasm, 500);
    assert_eq!(cpu_wasm.gpr(1), 20);
    assert!(cpu_wasm.executor().jit_hits() > 0);
    assert_eq!(
        cpu_wasm.executor().wasm_stats().smc_invalidations,
        0,
        "non-overlapping same-page data write must cause ZERO WASM-JIT SMC invalidations!"
    );

    #[cfg(feature = "native-jit")]
    {
        let mut cpu_nat = CpuSh2::with_executor(Sh2NativeJitBackend::with_hot_threshold(2));
        cpu_nat.set_pc(0x0600_1000);
        cpu_nat.set_gpr(2, 20);
        cpu_nat.set_gpr(3, 0x0600_1800);
        let mut b_nat = bus.clone();
        cpu_nat.step_block(&mut b_nat, 500);
        assert_eq!(cpu_nat.gpr(1), 20);
        if cpu_nat.executor().is_native_active() {
            assert!(cpu_nat.executor().jit_hits() > 0);
            assert_eq!(cpu_nat.executor().native_stats().smc_invalidations, 0);
            assert_eq!(cpu_nat.executor().native_stats().arena_resets, 0);
        }
    }

    // 2. True SMC via BOTH cached `0x0600_1000` AND cache-through `0x2600_1000` across all 4 engines!
    for &patch_addr in &[0x0600_1000u32, 0x2600_1000u32] {
        let mut smc_bus = ParityBus::new(0x20000);
        let smc_ops: [u16; 10] = [
            0x7101, // 1000: ADD #1, R1  (patched to 0x710A = ADD #10, R1!)
            0x4210, // 1002: DT R2
            0x8FFC, // 1004: BF/S 0x0600_1000 (disp=-4)
            0x0009, // 1006: NOP
            0x2341, // 1008: MOV.W R4, @R3  (patches 0x0600_1000 via `patch_addr`!)
            0x4510, // 100A: DT R5
            0x8FF8, // 100C: BF/S 0x0600_1000 (disp=-8)
            0xE206, // 100E: MOV #6, R2 (delay slot)
            0xAFFE, // 1010: BRA -2
            0x0009, // 1012: NOP
        ];
        smc_bus.load_code(0x0600_1000, &smc_ops);

        assert_four_way_parity(
            smc_bus,
            0x0600_1000,
            &[40, 80, 120, 200],
            true,
            |cpu| {
                cpu.set_gpr(1, 0);
                cpu.set_gpr(2, 6);
                cpu.set_gpr(3, patch_addr);
                cpu.set_gpr(4, 0x710A); // ADD #10, R1
                cpu.set_gpr(5, 2);
            },
        );
    }
}

#[test]
fn test_four_way_parity_mixed_divu_mac_tas_scratchpad_frt_irq_and_rte_quantum_1() {
    let mut bus = ParityBus::new(0x20000);
    // MAC.W operands at 0x0600_7000
    bus.put_u32(0x0600_7000, 0x0003_0004); // 3 and 4
    // FRT OCI vector 0x50 at VBR (0x0600_5000) + 0x50 * 4 = 0x0600_5140 -> 0x0600_5600
    bus.put_u32(0x0600_5140, 0x0600_5600);

    // Mixed kernel: hot JIT loop + DIVU + MAC.W + TAS.B + Scratchpad 0xC000_0010 + FRT IRQ + RTE!
    let ops: [u16; 18] = [
        // 1000: Hot JIT loop (6× per outer iter)
        0x7103, // 1000: ADD #3, R1
        0x2612, // 1002: MOV.L R1, @R6  (SDRAM store)
        0x4210, // 1004: DT R2
        0x8FFB, // 1006: BF/S 0x0600_1000 (disp=-5)
        0x7604, // 1008: ADD #4, R6 (delay slot)
        // 100A: Stage 1 fallback ops: Scratchpad write in BRA delay slot + DIVU + TAS.B + MAC.W!
        0xA000, // 100A: BRA +0 -> 100E
        0x2712, // 100C: MOV.L R1, @R7  (writes to Scratchpad 0xC000_0010 -> guard-before-commit!)
        0x2892, // 100E: MOV.L R9, @R8  (writes DIVU DVSR = 7)
        0x1811, // 1010: MOV.L R1, @(4, R8) (writes DIVU DVDNT -> triggers 32/32 div!)
        0x5A81, // 1012: MOV.L @(4, R8), R10 (reads quotient!)
        0x4B1B, // 1014: TAS.B @R11
        0x4CCF, // 1016: MAC.W @R12+, @R12+
        0x4310, // 1018: DT R3
        0x8FF2, // 101A: BF/S 0x0600_1000 (101A+4 - 28 = 1000 -> disp=-14 = 0xF2)
        0xE206, // 101C: MOV #6, R2 (delay slot)
        0xAFFE, // 101E: BRA -2
        0x0009, // 1020: NOP
        0x0009,
    ];
    bus.load_code(0x0600_1000, &ops);

    // FRT OCI ISR at 0x0600_5600: clears FTCSR.OCFA, increments R13, RTE with `SETT` in delay slot!
    // (Tests that RTE commits popped SR AFTER delay slot even across arbitrary quantum splits!)
    let isr: [u16; 6] = [
        0xE001, // MOV #1, R0 (CCLRA=1, OCFA=0)
        0x2E00, // MOV.B R0, @R14 (0xFFFF_FE11 = FTCSR)
        0x7D01, // ADD #1, R13
        0x002B, // RTE
        0x0018, // SETT (delay slot! Overwritten when popped SR commits!)
        0x0009,
    ];
    bus.load_code(0x0600_5600, &isr);

    // Test with BOTH varied quantums AND a quantum=1 sequence splitting RTE from its delay slot!
    for quantums in [
        &[31u32, 47, 83, 127, 256, 512][..],
        &[1u32, 1, 1, 1, 1, 1, 1, 1, 1, 1, 80, 1, 1, 1, 1, 1, 1, 1, 1, 200][..],
    ] {
        assert_four_way_parity(
            bus.clone(),
            0x0600_1000,
            quantums,
            true,
            |cpu| {
                cpu.set_vbr(0x0600_5000);
                cpu.set_gpr(reg::SP, 0x0600_9000);
                cpu.set_gpr(1, 10);
                cpu.set_gpr(2, 6);
                cpu.set_gpr(3, 5);
                cpu.set_gpr(6, 0x0600_8000);
                cpu.set_gpr(7, 0xC000_0010); // 2 KiB Scratchpad
                cpu.set_gpr(8, 0xFFFF_FF00); // DIVU base
                cpu.set_gpr(9, 7);
                cpu.set_gpr(11, 0x0600_7100); // TAS.B byte
                cpu.set_gpr(12, 0x0600_7000); // MAC.W ptr
                cpu.set_gpr(13, 0);
                cpu.set_gpr(14, 0xFFFF_FE11); // FRT FTCSR
                // Enable 2-way cache + 2 KiB scratchpad!
                cpu.cache_mut()
                    .write_ccr(ccr_bit::CE | ccr_bit::TW | ccr_bit::CP);
                // Enable FRT OCRA IRQ every 80 cycles (OCRA=10, ÷8, CCLRA=1)
                cpu.periph_mut().intc.iprb = 0x0600; // FRT prio 6
                cpu.periph_mut().intc.vcrc = 0x0050; // OCI vec 0x50
                cpu.periph_mut().frt.ocra = 10;
                cpu.periph_mut().frt.tcr = 0; // ÷8
                cpu.periph_mut().frt.ftcsr = FrtState::FTCSR_CCLRA;
                cpu.periph_mut().frt.tier = FrtState::TIER_OCIAE | 1;
            },
        );
    }
}

#[cfg(feature = "serde")]
#[test]
fn test_savestate_serde_roundtrip() {
    let mut cpu = CpuSh2::new_slave();
    cpu.set_pc(0x0600_1234);
    cpu.set_sr(0x0000_0351);
    cpu.set_gpr(4, 0xDEAD_BEEF);
    cpu.cache_mut().write_ccr(ccr_bit::CE | ccr_bit::TW);
    cpu.cache_mut().data_array_write32(0x10, 0xCAFE_BABE);
    cpu.periph_mut().frt.frc = 0x4321;
    cpu.periph_mut().divu.dvsr = 7;

    let json = serde_json::to_string(&cpu).expect("serialize CpuSh2");
    let restored: CpuSh2 = serde_json::from_str(&json).expect("deserialize CpuSh2");
    assert_eq!(cpu, restored);
    assert_eq!(restored.cache().data_array_read32(0x10), 0xCAFE_BABE);
    assert_eq!(restored.periph().frt.frc, 0x4321);
}

#[test]
fn test_four_way_parity_ftcsr_icf_poll_loops_and_zero_cycle_bailout_backoff() {
    // Test all three O(1)-accelerated `FRT.FTCSR` (`0xFFFF_FE11`) `ICF` wait-loop shapes:
    // 1. `MOV.B @R1, R0; TST #0x80, R0; BT -4` (non-delayed imm8)
    // 2. `MOV.B @R1, R0; TST #0x80, R0; BT/S -4; NOP` (delayed imm8)
    // 3. `MOV.B @R1, R2; TST R3, R2;    BT -4` (register mask `R3 = 0x80`)
    // plus FTI wake-up mid-run AND FRT `OCFA`/`OCFB`/`OVF` changing lower FTCSR bits mid-skip!
    let variants: &[(&str, &[u16])] = &[
        (
            "ftcsr_imm_bt",
            &[
                0x6010, // 1000: MOV.B @R1, R0
                0xC880, // 1002: TST #0x80, R0
                0x89FC, // 1004: BT 0x0600_1000 (disp=-4)
                0x7401, // 1006: ADD #1, R4 (executed after FTI wake!)
                0xE500, // 1008: MOV #0, R5
                0x2150, // 100A: MOV.B R5, @R1 (clear ICF)
                0xAFFE, // 100C: BRA -2
                0x0009, // 100E: NOP
            ],
        ),
        (
            "ftcsr_imm_bts",
            &[
                0x6010, // 1000: MOV.B @R1, R0
                0xC880, // 1002: TST #0x80, R0
                0x8DFC, // 1004: BT/S 0x0600_1000 (disp=-4)
                0x0009, // 1006: NOP
                0x7401, // 1008: ADD #1, R4
                0xE500, // 100A: MOV #0, R5
                0x2150, // 100C: MOV.B R5, @R1
                0xAFFE, // 100E: BRA -2
                0x0009, // 1010: NOP
            ],
        ),
        (
            "ftcsr_reg_bt",
            &[
                0x6210, // 1000: MOV.B @R1, R2
                0x2238, // 1002: TST R3, R2
                0x89FC, // 1004: BT 0x0600_1000 (disp=-4)
                0x7401, // 1006: ADD #1, R4
                0xE500, // 1008: MOV #0, R5
                0x2150, // 100A: MOV.B R5, @R1
                0xAFFE, // 100C: BRA -2
                0x0009, // 100E: NOP
            ],
        ),
    ];

    for &(label, ops) in variants {
        for &cclra in &[false, true] {
            let mut bus = ParityBus::new(0x10000);
            bus.load_code(0x0600_1000, ops);

            let mut base = CpuSh2::with_executor(Sh2Interpreter);
            base.set_sr(0);
            base.set_pc(0x0600_1000);
            base.set_gpr(1, 0xFFFF_FE11);
            base.set_gpr(3, 0x0000_0080);
            base.periph_mut().frt.tcr = 0; // ÷8
            base.periph_mut().frt.ocra = 40;
            base.periph_mut().frt.ocrb = 25;
            if cclra {
                base.periph_mut().frt.ftcsr = FrtState::FTCSR_CCLRA;
            }
            let init_state = base.save_state();

            let mut c_interp = base;
            let mut b_interp = bus.clone();

            let mut c_ir = CpuSh2::with_executor(DecodedBlockCache::new());
            c_ir.load_state(init_state.clone());
            let mut b_ir = bus.clone();

            let mut c_wasm = CpuSh2::with_executor(Sh2WasmJitBackend::with_hot_threshold(
                EmbeddedWasmRunner::default(),
                2,
            ));
            c_wasm.load_state(init_state.clone());
            let mut b_wasm = bus.clone();

            #[cfg(feature = "native-jit")]
            let (mut c_nat, mut b_nat) = {
                let mut c = CpuSh2::with_executor(Sh2NativeJitBackend::with_hot_threshold(2));
                c.load_state(init_state);
                (c, bus)
            };

            // Quanta intentionally include non-multiples of 5, tiny quanta, and full 512-cycle
            // Saturn quanta; trigger FTI halfway through to verify exact wake-up parity!
            let quanta = [1u32, 3, 5, 7, 10, 13, 512, 512, 512, 512, 512, 64, 128];
            for (qi, &q) in quanta.iter().enumerate() {
                if qi == 10 {
                    c_interp.trigger_fti();
                    c_ir.trigger_fti();
                    c_wasm.trigger_fti();
                    #[cfg(feature = "native-jit")]
                    c_nat.trigger_fti();
                }

                let r0 = c_interp.step_block(&mut b_interp, q);
                let r1 = c_ir.step_block(&mut b_ir, q);
                let r2 = c_wasm.step_block(&mut b_wasm, q);
                assert_eq!(r0, r1, "{label} cclra={cclra} q={qi}: interp vs IR cycles");
                assert_eq!(
                    c_interp.state(),
                    c_ir.state(),
                    "{label} cclra={cclra} q={qi}: interp vs IR state"
                );
                assert_eq!(r0, r2, "{label} cclra={cclra} q={qi}: interp vs wasm cycles");
                assert_eq!(
                    c_interp.state(),
                    c_wasm.state(),
                    "{label} cclra={cclra} q={qi}: interp vs wasm state"
                );

                #[cfg(feature = "native-jit")]
                {
                    let r3 = c_nat.step_block(&mut b_nat, q);
                    assert_eq!(
                        r0, r3,
                        "{label} cclra={cclra} q={qi}: interp vs native cycles"
                    );
                    assert_eq!(
                        c_interp.state(),
                        c_nat.state(),
                        "{label} cclra={cclra} q={qi}: interp vs native state"
                    );
                }
            }
            assert_eq!(
                c_interp.gpr(4),
                1,
                "{label}: expected FTI wake-up to increment R4"
            );
        }
    }
}

#[test]
fn test_four_way_parity_inlined_byte_word_mem_ops_and_scratchpad() {
    let mut bus = ParityBus::new(0x10000);
    bus.put_u32(0x0600_4000, 0x817F_FF02);
    bus.put_u32(0x0600_4004, 0xAABB_CCDD);

    // Exercises inlined `MOV.B`/`MOV.W` load, post-inc, disp, store, pre-dec (`n==m` & `n!=m`),
    // plus 2 KiB Scratchpad (`0xC000_0000`) byte/word/long reads & writes!
    let ops: [u16; 24] = [
        0x6144, // 1000: MOV.B @R4+, R1  (0x81 -> sign-ext 0xFFFF_FF81, R4 += 1)
        0x6344, // 1002: MOV.B @R4+, R3  (0x7F -> 0x0000_007F, R4 += 1 -> even!)
        0x8441, // 1004: MOV.B @(1, R4), R0 (0x02)
        0x2510, // 1006: MOV.B R1, @R5
        0x8051, // 1008: MOV.B R0, @(1, R5)
        0x6245, // 100A: MOV.W @R4+, R2  (0xFF02 -> sign-ext, R4 += 2)
        0x8541, // 100C: MOV.W @(2, R4), R0 (0xCCDD -> sign-ext)
        0x2521, // 100E: MOV.W R2, @R5
        0x8151, // 1010: MOV.W R0, @(2, R5)
        0x2625, // 1012: MOV.W R2, @-R6  (R6 -= 2)
        0x2614, // 1014: MOV.B R1, @-R6  (R6 -= 1)
        0x76FF, // 1016: ADD #-1, R6     (re-align R6 even for next iter!)
        0x2774, // 1018: MOV.B R7, @-R7  (n == m pre-decrement edge case!)
        0x2885, // 101A: MOV.W R8, @-R8  (n == m pre-decrement edge case!)
        0x69A0, // 101C: MOV.B @R10, R9  (Scratchpad byte read)
        0x6BA1, // 101E: MOV.W @R10, R11 (Scratchpad word read)
        0x6CA2, // 1020: MOV.L @R10, R12 (Scratchpad long read)
        0x319C, // 1022: ADD R9, R1
        0x31BC, // 1024: ADD R11, R1
        0x31CC, // 1026: ADD R12, R1
        0x4D10, // 1028: DT R13
        0x8FED, // 102A: BF/S 0x0600_1008 -> wait: 102A+4 - 38 = 1008? Let's loop to 100C: 102A+4 - 34 = 100C (disp=-17 = 0xEF)!
        0x7504, // 102C: ADD #4, R5 (delay slot)
        0xAFFE, // 102E: BRA -2
    ];
    let mut full = [0u16; 25];
    full[..24].copy_from_slice(&ops);
    full[21] = 0x8FEF; // BF/S 0x0600_100C (102A+4 - 34 = 100C)
    full[24] = 0x0009; // NOP
    bus.load_code(0x0600_1000, &full);

    for cache_en in [false, true] {
        assert_four_way_parity(
            bus.clone(),
            0x0600_1000,
            &[17, 29, 53, 97, 256, 512],
            true,
            |cpu| {
                if cache_en {
                    cpu.cache_mut()
                        .write_ccr(ccr_bit::CE | ccr_bit::TW | ccr_bit::CP);
                }
                cpu.cache_mut().data_array_write32(0x20, 0xFE12_3456);
                cpu.set_gpr(4, 0x0600_4000);
                cpu.set_gpr(5, 0x0600_5000);
                cpu.set_gpr(6, 0x0600_6100);
                cpu.set_gpr(7, 0x0600_6200);
                cpu.set_gpr(8, 0x0600_6300);
                cpu.set_gpr(10, 0xC000_0020);
                cpu.set_gpr(13, 8);
            },
        );
    }
}
