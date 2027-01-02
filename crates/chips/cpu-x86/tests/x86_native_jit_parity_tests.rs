// SPDX-License-Identifier: MIT
//! 100% Bit-Exact 4-Way Execution Parity & 4 KiB SMC Page Invalidation Tests for `wasmulator-cpu-x86`:
//! 1. [`InterpreterExecutor`] (exact single-instruction reference)
//! 2. Stage 1 [`DecodedBlockCache`] (pre-decoded IR superblocks)
//! 3. Stage 2A `WasmJitExecutor` (`jit-wasm`, `wasmulator-jit-wasm`)
//! 4. Stage 2B Cranelift `NativeJitExecutor` (`native-jit`, `wasmulator-jit-native`)
//!
//! Covers Real Mode (8086, 80286, 80386, NEC V30, NEC V30MZ), 16/32-bit Protected Mode,
//! 32-bit ALU, shifts/rotates (1 / imm8 / variable CL), `LEA` SIB, `MOVZX`/`MOVSX`,
//! `SETcc`, `BSWAP`, branches (`Jcc rel8`, `0F Jcc rel32`, `JMP`, `LOOP`/`LOOPE`/`LOOPNE`/`JECXZ`),
//! guarded memory loads & stores (including FM Towns `0x8000_0000+` high physical windows),
//! 4 KiB paging + `#PF` restart + x87 FPU, SaveState split-run, and 4 KiB SMC page invalidation.

#![forbid(unsafe_code)]

use wasmulator_cpu_x86::{
    cr0, reg, seg, CpuModel, DescriptorTableReg, SegmentReg, X86Bus, X86Cpu, X86InterpreterCpu,
    X86Snapshot, X86State,
};

#[cfg(any(feature = "jit-wasm", feature = "native-jit"))]
use wasmulator_cpu_x86::CpuX86;
#[cfg(feature = "jit-wasm")]
use wasmulator_cpu_x86::WasmJitExecutor;
#[cfg(feature = "native-jit")]
use wasmulator_cpu_x86::{NativeJitExecutor, X86NativeJitBackend, X86NativeJitCpu};

/// Physical bus supporting both conventional/extended RAM and FM Towns-style high
/// 32-bit physical memory windows (`0x8000_0000` VRAM & `0x8100_0000` Sprite RAM).
#[derive(Clone, PartialEq, Eq)]
struct FourWayBus {
    ram: Vec<u8>,
    vram_hi: Vec<u8>,
    a20: bool,
    io_log: Vec<(u16, u8)>,
    idle_total: u32,
}

impl FourWayBus {
    const VRAM_HI_BASE: u32 = 0x8000_0000;

    fn new(ram_size: usize) -> Self {
        Self {
            ram: vec![0u8; ram_size],
            vram_hi: vec![0u8; 0x10000],
            a20: true,
            io_log: Vec::new(),
            idle_total: 0,
        }
    }

    fn load(&mut self, addr: u32, bytes: &[u8]) {
        if addr >= Self::VRAM_HI_BASE {
            let off = (addr - Self::VRAM_HI_BASE) as usize;
            self.vram_hi[off..off + bytes.len()].copy_from_slice(bytes);
        } else {
            let a = addr as usize;
            self.ram[a..a + bytes.len()].copy_from_slice(bytes);
        }
    }

    fn w32(&mut self, addr: u32, v: u32) {
        self.load(addr, &v.to_le_bytes());
    }

    fn w64(&mut self, addr: u32, v: u64) {
        self.load(addr, &v.to_le_bytes());
    }

    fn r32(&self, addr: u32) -> u32 {
        if addr >= Self::VRAM_HI_BASE {
            let off = (addr - Self::VRAM_HI_BASE) as usize;
            u32::from_le_bytes([
                self.vram_hi[off],
                self.vram_hi[off + 1],
                self.vram_hi[off + 2],
                self.vram_hi[off + 3],
            ])
        } else {
            let a = addr as usize;
            u32::from_le_bytes([
                self.ram[a],
                self.ram[a + 1],
                self.ram[a + 2],
                self.ram[a + 3],
            ])
        }
    }
}

impl X86Bus for FourWayBus {
    fn read8(&mut self, phys_addr: u32) -> u8 {
        if phys_addr >= Self::VRAM_HI_BASE {
            let off = (phys_addr - Self::VRAM_HI_BASE) as usize;
            self.vram_hi.get(off).copied().unwrap_or(0xFF)
        } else {
            self.ram.get(phys_addr as usize).copied().unwrap_or(0xFF)
        }
    }

    fn write8(&mut self, phys_addr: u32, val: u8) {
        if phys_addr >= Self::VRAM_HI_BASE {
            let off = (phys_addr - Self::VRAM_HI_BASE) as usize;
            if let Some(slot) = self.vram_hi.get_mut(off) {
                *slot = val;
            }
        } else if let Some(slot) = self.ram.get_mut(phys_addr as usize) {
            *slot = val;
        }
    }

    fn peek8(&self, phys_addr: u32) -> u8 {
        if phys_addr >= Self::VRAM_HI_BASE {
            let off = (phys_addr - Self::VRAM_HI_BASE) as usize;
            self.vram_hi.get(off).copied().unwrap_or(0xFF)
        } else {
            self.ram.get(phys_addr as usize).copied().unwrap_or(0xFF)
        }
    }

    fn io_write8(&mut self, port: u16, val: u8) {
        self.io_log.push((port, val));
    }

    fn a20_enabled(&self) -> bool {
        self.a20
    }

    fn idle_cycles(&mut self, cycles: u32) {
        self.idle_total = self.idle_total.wrapping_add(cycles);
    }
}

const fn make_seg(base: u32, limit: u32, acc: u8, gran: u8) -> u64 {
    (limit as u64 & 0xFFFF)
        | ((base as u64 & 0xFFFF) << 16)
        | (((base as u64 >> 16) & 0xFF) << 32)
        | ((acc as u64) << 40)
        | ((((gran as u64) & 0xF0) | ((limit as u64 >> 16) & 0x0F)) << 48)
        | (((base as u64 >> 24) & 0xFF) << 56)
}

const fn make_gate(sel: u16, off: u32, acc: u8) -> u64 {
    (off as u64 & 0xFFFF)
        | ((sel as u64) << 16)
        | ((acc as u64) << 40)
        | (((off as u64 >> 16) & 0xFFFF) << 48)
}

/// Summary returned by [`assert_four_way_parity`] for additional engine telemetry assertions.
struct FourWayOutcome {
    final_snap: X86Snapshot,
    final_bus: FourWayBus,
    #[cfg(feature = "jit-wasm")]
    wasm_blocks_compiled: u64,
    #[cfg(feature = "jit-wasm")]
    wasm_blocks_executed: u64,
    #[cfg(feature = "jit-wasm")]
    wasm_smc_invalidations: u64,
    #[cfg(feature = "native-jit")]
    native_active: bool,
    #[cfg(feature = "native-jit")]
    native_jit_hits: u64,
    #[cfg(feature = "native-jit")]
    native_blocks_compiled: u64,
    #[cfg(feature = "native-jit")]
    native_smc_invalidations: u64,
    #[cfg(feature = "native-jit")]
    native_arena_resets: u64,
}

/// Runs the exact same initial CPU state and bus across all 4 execution engines
/// and asserts 100% bit-exact parity of `X86Snapshot`, RAM, high VRAM window,
/// I/O log, and exact returned cycle counts on every budget slice.
fn assert_four_way_parity(
    label: &str,
    model: CpuModel,
    bus_init: FourWayBus,
    init_state: impl Fn(&mut X86State),
    budgets: &[u32],
    hot_threshold: u32,
) -> FourWayOutcome {
    let mut interp = X86InterpreterCpu::new(model);
    let mut stage1 = X86Cpu::new(model);
    init_state(&mut interp.state);
    init_state(&mut stage1.state);

    let mut bus_i = bus_init.clone();
    let mut bus_1 = bus_init.clone();

    #[cfg(feature = "jit-wasm")]
    let (mut stage2a, mut bus_2a) = {
        let mut c = CpuX86 {
            state: X86State::new(model),
            executor: WasmJitExecutor::with_hot_threshold(hot_threshold),
        };
        init_state(&mut c.state);
        (c, bus_init.clone())
    };

    #[cfg(feature = "native-jit")]
    let (mut stage2b, mut bus_2b) = {
        let mut c = CpuX86 {
            state: X86State::new(model),
            executor: NativeJitExecutor::with_hot_threshold(hot_threshold),
        };
        init_state(&mut c.state);
        (c, bus_init)
    };
    #[cfg(not(feature = "native-jit"))]
    let _ = (hot_threshold, bus_init);

    for (ci, &budget) in budgets.iter().enumerate() {
        let cyc_i = interp.step_block(&mut bus_i, budget);
        let cyc_1 = stage1.step_block(&mut bus_1, budget);

        assert_eq!(
            cyc_i, cyc_1,
            "[{label}] chunk {ci}: interp != stage1 cycles"
        );
        assert_eq!(
            interp.snapshot(),
            stage1.snapshot(),
            "[{label}] chunk {ci}: interp != stage1 snapshot"
        );
        assert_eq!(
            bus_i.ram, bus_1.ram,
            "[{label}] chunk {ci}: interp != stage1 RAM"
        );
        assert_eq!(
            bus_i.vram_hi, bus_1.vram_hi,
            "[{label}] chunk {ci}: interp != stage1 high VRAM"
        );
        assert_eq!(
            bus_i.io_log, bus_1.io_log,
            "[{label}] chunk {ci}: interp != stage1 I/O"
        );

        #[cfg(feature = "jit-wasm")]
        {
            let cyc_2a = stage2a.step_block(&mut bus_2a, budget);
            assert_eq!(
                cyc_i, cyc_2a,
                "[{label}] chunk {ci}: interp != stage2a jit-wasm cycles"
            );
            assert_eq!(
                interp.snapshot(),
                stage2a.snapshot(),
                "[{label}] chunk {ci}: interp != stage2a jit-wasm snapshot"
            );
            assert_eq!(
                bus_i.ram, bus_2a.ram,
                "[{label}] chunk {ci}: interp != stage2a jit-wasm RAM"
            );
            assert_eq!(
                bus_i.vram_hi, bus_2a.vram_hi,
                "[{label}] chunk {ci}: interp != stage2a jit-wasm high VRAM"
            );
            assert_eq!(
                bus_i.io_log, bus_2a.io_log,
                "[{label}] chunk {ci}: interp != stage2a jit-wasm I/O"
            );
        }

        #[cfg(feature = "native-jit")]
        {
            let cyc_2b = stage2b.step_block(&mut bus_2b, budget);
            assert_eq!(
                cyc_i, cyc_2b,
                "[{label}] chunk {ci}: interp != stage2b native-jit cycles"
            );
            assert_eq!(
                interp.snapshot(),
                stage2b.snapshot(),
                "[{label}] chunk {ci}: interp != stage2b native-jit snapshot"
            );
            assert_eq!(
                bus_i.ram, bus_2b.ram,
                "[{label}] chunk {ci}: interp != stage2b native-jit RAM"
            );
            assert_eq!(
                bus_i.vram_hi, bus_2b.vram_hi,
                "[{label}] chunk {ci}: interp != stage2b native-jit high VRAM"
            );
            assert_eq!(
                bus_i.io_log, bus_2b.io_log,
                "[{label}] chunk {ci}: interp != stage2b native-jit I/O"
            );
        }
    }

    FourWayOutcome {
        final_snap: interp.snapshot(),
        final_bus: bus_i,
        #[cfg(feature = "jit-wasm")]
        wasm_blocks_compiled: stage2a.executor.jit_stats().blocks_compiled,
        #[cfg(feature = "jit-wasm")]
        wasm_blocks_executed: stage2a.executor.jit_stats().blocks_executed,
        #[cfg(feature = "jit-wasm")]
        wasm_smc_invalidations: stage2a.executor.jit_stats().smc_invalidations,
        #[cfg(feature = "native-jit")]
        native_active: stage2b.executor.is_native_active(),
        #[cfg(feature = "native-jit")]
        native_jit_hits: stage2b.executor.jit_hits(),
        #[cfg(feature = "native-jit")]
        native_blocks_compiled: stage2b.executor.compilations(),
        #[cfg(feature = "native-jit")]
        native_smc_invalidations: stage2b.executor.native_stats().smc_invalidations,
        #[cfg(feature = "native-jit")]
        native_arena_resets: stage2b.executor.native_stats().arena_resets,
    }
}

#[test]
fn test_four_way_parity_real_mode_models_alu_shifts_branches_and_memory() {
    // Exercise Real Mode across 8086, 80286, 80386, NEC V30, and NEC V30MZ!
    // Program at 0x1000:
    //   Uses 16-bit ALU, shifts (by 1 on all models; by imm8 on non-8086), LEA,
    //   XCHG, NOT/NEG, CBW/CWD, memory loads & stores via [BX+SI+disp] and moffs,
    //   Jcc rel8, LOOP, and 16-bit segment wraparound guard at [0xFFFF] on 8086/V30MZ!
    for model in [
        CpuModel::I8086,
        CpuModel::I80286,
        CpuModel::I80386,
        CpuModel::NecV30,
        CpuModel::NecV30Mz,
    ] {
        let mut bus = FourWayBus::new(0x40000);
        // Seed 16-word table at 0x3000
        for i in 0..16u16 {
            let val = 0x1001u16.wrapping_mul(i + 1) ^ 0x5A3C;
            bus.load(0x3000 + u32::from(i) * 2, &val.to_le_bytes());
        }
        // Seed wraparound bytes at 0xFFFF and 0x0000 (for 8086/V30/V30MZ 16-bit wraparound)
        bus.write8(0xFFFF, 0x34);
        bus.write8(0x0000, 0x12);

        let mut code: Vec<u8> = vec![
            0xBB, 0x00, 0x30, // MOV BX, 0x3000
            0xBE, 0x00, 0x00, // MOV SI, 0
            0xBF, 0x00, 0x40, // MOV DI, 0x4000
            0xB9, 0x10, 0x00, // MOV CX, 16
            0x31, 0xC0, // XOR AX, AX
            0x31, 0xD2, // XOR DX, DX
        ];
        let loop_start = code.len();
        code.extend_from_slice(&[
            0x03, 0x00, // ADD AX, [BX+SI]
            0xD1, 0xE0, // SHL AX, 1
            0xD1, 0xC8, // ROR AX, 1
            0xD1, 0xE8, // SHR AX, 1
            0xD1, 0xF8, // SAR AX, 1
            0xD1, 0xC0, // ROL AX, 1
            0xF7, 0xD0, // NOT AX
            0xF7, 0xD8, // NEG AX
            0x13, 0xD0, // ADC DX, AX
            0x89, 0x05, // MOV [DI], AX
            0x8D, 0x74, 0x02, // LEA SI, [SI+2]
            0x83, 0xC7, 0x02, // ADD DI, 2
            0x98, // CBW
            0x99, // CWD
            0x33, 0xC2, // XOR AX, DX
            0xA8, 0x01, // TEST AL, 1
            0x74, 0x01, // JZ +1 (skip INC DX)
            0x42, // INC DX
        ]);
        // Add imm8 shifts on 186+/V30/286/386 models (8086 uses 0xC0/0xC1 as RET aliases!).
        if !model.is_8086_class() {
            code.extend_from_slice(&[
                0xC1, 0xE0, 0x03, // SHL AX, 3
                0xC1, 0xF8, 0x02, // SAR AX, 2
                0xC1, 0xC2, 0x05, // ROL DX, 5
                0xC1, 0xCA, 0x03, // ROR DX, 3
            ]);
        }
        // LOOP back to loop_start
        let rel = (loop_start as isize) - ((code.len() + 2) as isize);
        code.push(0xE2);
        code.push(rel as i8 as u8);
        // Store final AX & DX via moffs + [mem]
        code.extend_from_slice(&[
            0xA3, 0x00, 0x50, // MOV [0x5000], AX
            0x89, 0x16, 0x02, 0x50, // MOV [0x5002], DX
            0x01, 0x06, 0x00, 0x50, // ADD [0x5000], AX
            0xFE, 0x06, 0x04, 0x50, // INC BYTE PTR [0x5004]
        ]);
        // On 20-bit real-mode-only models, exercise 0xFFFF segment wraparound load!
        if model.is_real_mode_only() {
            code.extend_from_slice(&[
                0xA1, 0xFF, 0xFF, // MOV AX, [0xFFFF] -> wraps to 0x1234!
            ]);
        }
        code.push(0xF4); // HLT

        bus.load(0x1000, &code);

        let out = assert_four_way_parity(
            &format!("real_mode_{model:?}"),
            model,
            bus,
            |s| {
                for seg_i in 0..4 {
                    s.segs[seg_i] = SegmentReg::new_real(0);
                }
                s.eip = 0x1000;
                s.set_reg16(reg::SP, 0x6000);
            },
            &[19, 37, 61, 113, 251, 509, 2048],
            2,
        );

        assert!(out.final_snap.halted, "{model:?} did not halt");
        assert_eq!(out.final_bus.peek8(0x5004), 1);
        if model.is_real_mode_only() {
            assert_eq!(out.final_snap.gpr[reg::EAX] as u16, 0x1234);
        }
        #[cfg(feature = "jit-wasm")]
        assert!(
            out.wasm_blocks_executed >= 10,
            "{model:?}: expected Stage 2A WASM-JIT hits, got {}",
            out.wasm_blocks_executed
        );
        #[cfg(feature = "native-jit")]
        if out.native_active {
            assert!(
                out.native_jit_hits >= 10,
                "{model:?}: expected Stage 2B Cranelift native-jit hits, got {}",
                out.native_jit_hits
            );
            assert_eq!(out.native_arena_resets, 0);
        }
    }
}

#[test]
fn test_four_way_parity_386_flat_pm_32bit_alu_shifts_cl_branches_and_fmtowns_high_mmio() {
    // Full 32-bit flat protected-mode workload modeling MS-DOS DPMI & FM Towns 386DX:
    // - 32-bit ALU (ADD/ADC/SUB/SBB/AND/OR/XOR/CMP/INC/DEC/NOT/NEG/TEST)
    // - 32-bit shifts & rotates by 1, imm8, and variable CL (0, 1, 5, 17, 31, 32->0, 35->3)
    // - LEA with SIB ([EBX + ECX*4 + 0x10]), MOVZX/MOVSX (reg & mem8/16), SETcc (reg & mem8), BSWAP
    // - 0x0F Jcc rel32, Jcc rel8, LOOP/LOOPE/LOOPNE/JECXZ
    // - Direct 32-bit memory reads & writes to BOTH low RAM (0x0001_0000) AND FM Towns high
    //   32-bit physical window (0x8000_0000 VRAM)!
    let mut bus = FourWayBus::new(0x40000);
    bus.w64(0x1008, make_seg(0, 0xF_FFFF, 0x9A, 0xC0)); // Flat 4 GiB 32-bit Code
    bus.w64(0x1010, make_seg(0, 0xF_FFFF, 0x92, 0xC0)); // Flat 4 GiB 32-bit Data

    // Seed input arrays at 0x0001_0000 (32 dwords) and high VRAM at 0x8000_0000
    for i in 0..32u32 {
        let v = 0x9E37_79B9u32.wrapping_mul(i + 1) ^ 0xA55A_3CC3;
        bus.w32(0x10000 + i * 4, v);
        bus.w32(FourWayBus::VRAM_HI_BASE + i * 4, v.rotate_left(7));
    }

    // Build 32-bit protected-mode kernel at 0x2000:
    let mut code: Vec<u8> = vec![
        0xB8, 0x78, 0x56, 0x34, 0x12, // MOV EAX, 0x12345678
        0xBB, 0x00, 0x00, 0x01, 0x00, // MOV EBX, 0x0001_0000 (RAM src)
        0xBF, 0x00, 0x00, 0x00, 0x80, // MOV EDI, 0x8000_0000 (FM Towns high VRAM!)
        0xBE, 0x00, 0x00, 0x00, 0x00, // MOV ESI, 0 (index)
        0xBA, 0xEF, 0xBE, 0xAD, 0xDE, // MOV EDX, 0xDEADBEEF
        0xB9, 0x20, 0x00, 0x00, 0x00, // MOV ECX, 32
    ];
    let loop_top = code.len();
    code.extend_from_slice(&[
        // Load from RAM via SIB [EBX + ESI*4] and from high VRAM [EDI + ESI*4]
        0x8B, 0x2C, 0xB3, // MOV EBP, [EBX + ESI*4]
        0x03, 0x04, 0xB7, // ADD EAX, [EDI + ESI*4]
        0x13, 0xC5, // ADC EAX, EBP
        0x0F, 0xC8, // BSWAP EAX
        // Shifts by 1, imm8, and variable CL (CL = ECX low byte: 32..=1 -> tests CL=32 (->0), 31, ..., 1!)
        0xD1, 0xE0, // SHL EAX, 1
        0xD1, 0xF8, // SAR EAX, 1
        0xC1, 0xC0, 0x07, // ROL EAX, 7
        0xC1, 0xCA, 0x05, // ROR EDX, 5
        0xD3, 0xE0, // SHL EAX, CL
        0xD3, 0xE8, // SHR EAX, CL
        0xD3, 0xFA, // SAR EDX, CL
        0xD3, 0xC2, // ROL EDX, CL
        0xD3, 0xC8, // ROR EAX, CL
        // LEA SIB, MOVZX/MOVSX (reg & mem), SETcc (reg & mem), NOT/NEG/CDQ/CWDE
        0x8D, 0x6C, 0xB3, 0x10, // LEA EBP, [EBX + ESI*4 + 0x10]
        0x0F, 0xB6, 0x2C, 0x33, // MOVZX EBP, BYTE PTR [EBX + ESI]
        0x03, 0xC5, // ADD EAX, EBP
        0x0F, 0xBF, 0x2C, 0x73, // MOVSX EBP, WORD PTR [EBX + ESI*2]
        0x33, 0xD5, // XOR EDX, EBP
        0xF7, 0xD2, // NOT EDX
        0xF7, 0xDA, // NEG EDX
        0x3B, 0xC2, // CMP EAX, EDX
        0x0F, 0x9C, 0xC6, // SETL DH (mod=11, rm=6 -> DH)
        // Write to high VRAM [EDI + ESI*4 + 0x1000] and update RAM counter
        0x89, 0x84, 0xB7, 0x00, 0x10, 0x00, 0x00, // MOV [EDI + ESI*4 + 0x1000], EAX
        0x01, 0x94, 0xB3, 0x00, 0x20, 0x00, 0x00, // ADD [EBX + ESI*4 + 0x2000], EDX
        0x0F, 0x95, 0x84, 0x33, 0x00, 0x30, 0x00, 0x00, // SETNZ BYTE PTR [EBX + ESI + 0x3000]
        0x46, // INC ESI
        0x49, // DEC ECX
        // 0x0F 0x85 rel32 (JNZ loop_top)
        0x0F, 0x85,
    ]);
    let jnz_rel = (loop_top as i32) - ((code.len() + 4) as i32);
    code.extend_from_slice(&jnz_rel.to_le_bytes());

    // Exercise JECXZ (taken when ECX == 0 -> skips poison MOV) + final stores + HLT!
    code.extend_from_slice(&[
        0xE3, 0x05, // JECXZ +5 (taken!)
        0xB8, 0x00, 0x00, 0x00, 0x00, // skipped!
        0xF9, // STC
        0xF5, // CMC (CF=0)
        0xFC, // CLD
        0xA3, 0x00, 0x80, 0x00, 0x00, // MOV [0x8000], EAX
        0x89, 0x15, 0x04, 0x80, 0x00, 0x00, // MOV [0x8004], EDX
        0xC7, 0x05, 0x08, 0x80, 0x00, 0x00, 0xAA, 0xBB, 0xCC,
        0xDD, // MOV DWORD [0x8008], 0xDDCCBBAA
        0xFF, 0x05, 0x08, 0x80, 0x00, 0x00, // INC DWORD [0x8008] -> 0xDDCCBBAB
        0xF4, // HLT
    ]);

    bus.load(0x2000, &code);

    let cs32 = SegmentReg::from_descriptor(0x08, make_seg(0, 0xF_FFFF, 0x9A, 0xC0), true);
    let ds32 = SegmentReg::from_descriptor(0x10, make_seg(0, 0xF_FFFF, 0x92, 0xC0), true);

    let out = assert_four_way_parity(
        "386_flat_pm_alu_shifts_cl_mem_fmtowns_vram",
        CpuModel::I80386,
        bus,
        |s| {
            s.gdtr = DescriptorTableReg::new(0x1000, 0x18);
            s.cr0 = cr0::PE | cr0::ET;
            s.cpl = 0;
            s.segs[seg::CS] = cs32;
            s.segs[seg::DS] = ds32;
            s.segs[seg::ES] = ds32;
            s.segs[seg::SS] = ds32;
            s.eip = 0x2000;
            s.set_reg32(reg::ESP, 0x9000);
        },
        &[13, 29, 47, 89, 151, 263, 503, 1021, 4096],
        2,
    );

    assert!(out.final_snap.halted);
    assert_eq!(out.final_bus.r32(0x8008), 0xDDCC_BBAB);
    assert_eq!(out.final_bus.r32(0x8000), out.final_snap.gpr[reg::EAX]);
    assert_eq!(out.final_bus.r32(0x8004), out.final_snap.gpr[reg::EDX]);
    // Verify high FM Towns VRAM window received 32-bit writes!
    assert_ne!(out.final_bus.r32(FourWayBus::VRAM_HI_BASE + 0x1000), 0);

    #[cfg(feature = "jit-wasm")]
    {
        assert!(out.wasm_blocks_compiled >= 2);
        assert!(out.wasm_blocks_executed >= 40);
    }
    #[cfg(feature = "native-jit")]
    if out.native_active {
        assert!(
            out.native_blocks_compiled >= 2,
            "Stage 2B Cranelift JIT must compile hot 32-bit blocks"
        );
        assert!(
            out.native_jit_hits >= 40,
            "Stage 2B Cranelift JIT must execute compiled native blocks"
        );
        assert_eq!(out.native_arena_resets, 0);
    }
}

#[test]
fn test_four_way_parity_4kib_smc_invalidation_same_page_data_and_external_dma() {
    let cs32 = SegmentReg::from_descriptor(0x08, make_seg(0, 0xF_FFFF, 0x9A, 0xC0), true);
    let ds32 = SegmentReg::from_descriptor(0x10, make_seg(0, 0xF_FFFF, 0x92, 0xC0), true);

    // 1. True self-modifying code inside a hot 32-bit PM loop:
    //    `ADD EAX, imm8` at 0x200A is patched by `INC BYTE PTR [0x200C]` on every iteration!
    //    Both `ADD` AND `INC BYTE PTR [mem]` are JIT-lowered, so the JIT GuestWrite8 itself
    //    must invalidate the compiled block on its own 4 KiB page!
    {
        let mut bus = FourWayBus::new(0x40000);
        bus.w64(0x1008, make_seg(0, 0xF_FFFF, 0x9A, 0xC0));
        bus.w64(0x1010, make_seg(0, 0xF_FFFF, 0x92, 0xC0));
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x31, 0xC0,                         // 2000: XOR EAX, EAX
            0xB9, 0x10, 0x00, 0x00, 0x00,       // 2002: MOV ECX, 16
            0x90, 0x90, 0x90,                   // 2007: NOP x3
            // smc_loop @ 0x200A:
            0x83, 0xC0, 0x01,                   // 200A: ADD EAX, 1 (imm8 @ 0x200C: 1,2,...,16)
            0xFE, 0x05, 0x0C, 0x20, 0x00, 0x00, // 200D: INC BYTE PTR [0x200C] (SMC!)
            0xE2, 0xF5,                         // 2013: LOOP 0x200A (0x2015 - 11 = 0x200A)
            0xA3, 0x00, 0x60, 0x00, 0x00,       // 2015: MOV [0x6000], EAX
            0xF4,                               // 201A: HLT
        ];
        bus.load(0x2000, code);

        let out = assert_four_way_parity(
            "386_pm_self_modifying_code",
            CpuModel::I80386,
            bus,
            |s| {
                s.gdtr = DescriptorTableReg::new(0x1000, 0x18);
                s.cr0 = cr0::PE | cr0::ET;
                s.segs[seg::CS] = cs32;
                s.segs[seg::DS] = ds32;
                s.segs[seg::ES] = ds32;
                s.segs[seg::SS] = ds32;
                s.eip = 0x2000;
            },
            &[17, 31, 53, 97, 256, 1024],
            2,
        );
        // Sum 1..=16 = 136!
        assert!(out.final_snap.halted);
        assert_eq!(out.final_snap.gpr[reg::EAX], 136);
        assert_eq!(out.final_bus.r32(0x6000), 136);
        #[cfg(feature = "jit-wasm")]
        assert!(
            out.wasm_smc_invalidations >= 1,
            "Stage 2A must record SMC invalidation"
        );
        #[cfg(feature = "native-jit")]
        if out.native_active {
            assert!(
                out.native_smc_invalidations >= 1,
                "Stage 2B Cranelift native-jit must record SMC invalidation"
            );
        }
    }

    // 2. Disjoint data write on the SAME 4 KiB page (`0x2800` vs code at `0x2000..0x2018`):
    //    Stage 2B Cranelift native-jit uses 64-byte sub-page occupancy masks so disjoint data
    //    writes on the same 4 KiB page (common in DOS `.COM` binaries!) cause ZERO false
    //    native SMC invalidations while preserving 4-way bit-exact parity!
    {
        let mut bus = FourWayBus::new(0x40000);
        bus.w64(0x1008, make_seg(0, 0xF_FFFF, 0x9A, 0xC0));
        bus.w64(0x1010, make_seg(0, 0xF_FFFF, 0x92, 0xC0));
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x31, 0xC0,                         // 2000: XOR EAX, EAX
            0xB9, 0x20, 0x00, 0x00, 0x00,       // 2002: MOV ECX, 32
            // loop @ 0x2007:
            0x01, 0xC8,                         // 2007: ADD EAX, ECX
            0xA3, 0x00, 0x28, 0x00, 0x00,       // 2009: MOV [0x2800], EAX (same 4 KiB page, different 64B line!)
            0xE2, 0xF7,                         // 200E: LOOP 0x2007 (0x2010 - 9 = 0x2007)
            0xF4,                               // 2010: HLT
        ];
        bus.load(0x2000, code);

        let out = assert_four_way_parity(
            "386_pm_same_page_disjoint_data",
            CpuModel::I80386,
            bus,
            |s| {
                s.gdtr = DescriptorTableReg::new(0x1000, 0x18);
                s.cr0 = cr0::PE | cr0::ET;
                s.segs[seg::CS] = cs32;
                s.segs[seg::DS] = ds32;
                s.segs[seg::ES] = ds32;
                s.segs[seg::SS] = ds32;
                s.eip = 0x2000;
            },
            &[23, 59, 127, 512, 2048],
            2,
        );
        // Sum 1..=32 = 528
        assert!(out.final_snap.halted);
        assert_eq!(out.final_snap.gpr[reg::EAX], 528);
        assert_eq!(out.final_bus.r32(0x2800), 528);
        #[cfg(feature = "native-jit")]
        if out.native_active {
            assert!(out.native_jit_hits >= 20);
            assert_eq!(
                out.native_smc_invalidations, 0,
                "disjoint same-page data writes must not falsely evict Cranelift native blocks"
            );
        }
    }

    // 3. External DMA code patch + explicit `invalidate_page(phys_addr)` across all 4 engines!
    {
        let mut bus = FourWayBus::new(0x40000);
        bus.w64(0x1008, make_seg(0, 0xF_FFFF, 0x9A, 0xC0));
        bus.w64(0x1010, make_seg(0, 0xF_FFFF, 0x92, 0xC0));
        // Tight loop at 0x2000: `ADD EAX, 1` (83 C0 01); `JMP 0x2000` (EB FB)
        // After warming up & compiling, DMA patches `0x2002` from `1` -> `10` and calls `invalidate_page(0x2002)`.
        bus.load(0x2000, &[0x83, 0xC0, 0x01, 0xEB, 0xFB]);

        let init = |s: &mut X86State| {
            s.gdtr = DescriptorTableReg::new(0x1000, 0x18);
            s.cr0 = cr0::PE | cr0::ET;
            s.segs[seg::CS] = cs32;
            s.segs[seg::DS] = ds32;
            s.segs[seg::ES] = ds32;
            s.segs[seg::SS] = ds32;
            s.eip = 0x2000;
        };

        let mut c0 = X86InterpreterCpu::new(CpuModel::I80386);
        let mut c1 = X86Cpu::new(CpuModel::I80386);
        init(&mut c0.state);
        init(&mut c1.state);
        let mut b0 = bus.clone();
        let mut b1 = bus.clone();

        #[cfg(feature = "jit-wasm")]
        let (mut c2a, mut b2a) = {
            let mut c = CpuX86 {
                state: X86State::new(CpuModel::I80386),
                executor: WasmJitExecutor::with_hot_threshold(2),
            };
            init(&mut c.state);
            (c, bus.clone())
        };
        #[cfg(feature = "native-jit")]
        let (mut c2b, mut b2b) = {
            let mut c = CpuX86 {
                state: X86State::new(CpuModel::I80386),
                executor: X86NativeJitBackend::with_hot_threshold(2),
            };
            init(&mut c.state);
            (c, bus)
        };

        // Phase 1: warm up (100 cycles = 10 iterations of 10 cycles each -> EAX = 10)
        assert_eq!(c0.step_block(&mut b0, 100), 100);
        assert_eq!(c1.step_block(&mut b1, 100), 100);
        assert_eq!(c0.state.reg32(reg::EAX), 10);
        assert_eq!(c1.snapshot(), c0.snapshot());
        #[cfg(feature = "jit-wasm")]
        {
            assert_eq!(c2a.step_block(&mut b2a, 100), 100);
            assert_eq!(c2a.snapshot(), c0.snapshot());
        }
        #[cfg(feature = "native-jit")]
        {
            assert_eq!(c2b.step_block(&mut b2b, 100), 100);
            assert_eq!(c2b.snapshot(), c0.snapshot());
            if c2b.executor.is_native_active() {
                assert!(c2b.executor.has_compiled_block(0x2000));
            }
        }

        // Phase 2: External DMA overwrites imm8 at 0x2002 (1 -> 10) + `invalidate_page(0x2002)`!
        b0.write8(0x2002, 10);
        c0.invalidate_page(0x2002);
        b1.write8(0x2002, 10);
        c1.invalidate_page(0x2002);
        #[cfg(feature = "jit-wasm")]
        {
            b2a.write8(0x2002, 10);
            c2a.invalidate_page(0x2002);
        }
        #[cfg(feature = "native-jit")]
        {
            b2b.write8(0x2002, 10);
            c2b.invalidate_page(0x2002);
            assert!(!c2b.executor.has_compiled_block(0x2000));
        }

        // Phase 3: Run 100 more cycles -> must add 10 * 10 = 100 -> EAX = 110 across all 4!
        assert_eq!(c0.step_block(&mut b0, 100), 100);
        assert_eq!(c1.step_block(&mut b1, 100), 100);
        assert_eq!(c0.state.reg32(reg::EAX), 110);
        assert_eq!(c1.snapshot(), c0.snapshot());
        #[cfg(feature = "jit-wasm")]
        {
            assert_eq!(c2a.step_block(&mut b2a, 100), 100);
            assert_eq!(c2a.snapshot(), c0.snapshot());
        }
        #[cfg(feature = "native-jit")]
        {
            assert_eq!(c2b.step_block(&mut b2b, 100), 100);
            assert_eq!(c2b.snapshot(), c0.snapshot());
        }
    }
}

#[test]
fn test_four_way_parity_386_paging_pf_restart_x87_fpu_and_savestate_split_run() {
    let mut bus = FourWayBus::new(0x40000);
    bus.w64(0x1008, make_seg(0, 0xF_FFFF, 0x9A, 0xC0));
    bus.w64(0x1010, make_seg(0, 0xF_FFFF, 0x92, 0xC0));
    bus.w64(0x1800 + 14 * 8, make_gate(0x0008, 0x5000, 0x8E));

    // PD at 0x2000 -> PT0 (0x3000) identity maps 0..16, PT1 (0x4000) has entry 0 unmapped
    bus.w32(0x2000, 0x3000 | 0x07);
    bus.w32(0x2004, 0x4000 | 0x07);
    for i in 0..16u32 {
        bus.w32(0x3000 + i * 4, (i * 0x1000) | 0x03);
    }
    bus.w32(0x4000, 0);

    // #PF handler at 0x5000 maps 0x0040_0000 -> phys 0x20000 and restarts!
    bus.load(
        0x5000,
        &[
            0x83, 0xC4, 0x04, // ADD ESP, 4
            0xC7, 0x05, 0x00, 0x40, 0x00, 0x00, 0x03, 0x00, 0x02, 0x00, 0x0F, 0x01, 0x3D, 0x00,
            0x00, 0x40, 0x00, // INVLPG [0x0040_0000]
            0xCF, // IRETD
        ],
    );

    // Paged 32-bit workload at 0x7000 mixing hot register/shift loops (JIT-compiled!)
    // + demand-paged memory write (#PF restart!) + x87 FPU!
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xB8, 0x00, 0x20, 0x00, 0x00,       // MOV EAX, 0x2000
        0x0F, 0x22, 0xD8,                   // MOV CR3, EAX
        0x0F, 0x20, 0xC0,                   // MOV EAX, CR0
        0x0D, 0x00, 0x00, 0x00, 0x80,       // OR EAX, PG
        0x0F, 0x22, 0xC0,                   // MOV CR0, EAX
        0xDB, 0xE3,                         // FNINIT
        0xD9, 0xEE,                         // FLDZ
        0x31, 0xC0,                         // XOR EAX, EAX
        0xB9, 0x10, 0x00, 0x00, 0x00,       // MOV ECX, 16
        // hot_reg_loop (runs under paging in Stage 2A & Stage 2B!):
        0x01, 0xC8,                         // ADD EAX, ECX
        0xC1, 0xC0, 0x01,                   // ROL EAX, 1
        0xE2, 0xF9,                         // LOOP -7
        // Demand-paged write -> triggers #PF -> restarts cleanly!
        0xA3, 0x00, 0x00, 0x40, 0x00,       // MOV [0x0040_0000], EAX
        // x87 FPU ops + FFREEP
        0xD9, 0xE8,                         // FLD1
        0xD9, 0xE8,                         // FLD1
        0xDE, 0xC1,                         // FADDP ST(1), ST(0) (2.0)
        0xDB, 0x1D, 0x04, 0x00, 0x40, 0x00, // FISTP DWORD [0x0040_0004]
        0xDF, 0xC0,                         // FFREEP ST(0) (frees and pops remaining 0.0)
        0xF4,                               // HLT
    ];
    bus.load(0x7000, code);

    let cs32 = SegmentReg::from_descriptor(0x08, make_seg(0, 0xF_FFFF, 0x9A, 0xC0), true);
    let ds32 = SegmentReg::from_descriptor(0x10, make_seg(0, 0xF_FFFF, 0x92, 0xC0), true);
    let setup = |s: &mut X86State| {
        s.gdtr = DescriptorTableReg::new(0x1000, 0x18);
        s.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
        s.cr0 = cr0::PE | cr0::ET;
        s.cpl = 0;
        s.segs[seg::CS] = cs32;
        s.segs[seg::DS] = ds32;
        s.segs[seg::ES] = ds32;
        s.segs[seg::SS] = ds32;
        s.eip = 0x7000;
        s.set_reg32(reg::ESP, 0x9000);
    };

    let out = assert_four_way_parity(
        "386_paging_pf_x87_four_way",
        CpuModel::I80386,
        bus.clone(),
        setup,
        &[31, 59, 97, 181, 401, 1024],
        2,
    );

    assert!(out.final_snap.halted);
    assert_eq!(out.final_bus.r32(0x20000), out.final_snap.gpr[reg::EAX]);
    assert_eq!(out.final_bus.r32(0x20004), 2);
    #[cfg(feature = "native-jit")]
    if out.native_active {
        assert!(
            out.native_jit_hits >= 10,
            "Stage 2B must compile & execute pure-register hot loops even with paging ON"
        );
    }

    // Verify SaveState split-run restore into a fresh `X86NativeJitCpu` matches bit-for-bit!
    #[cfg(feature = "native-jit")]
    {
        let mut split_cpu = X86NativeJitCpu::new(CpuModel::I80386);
        setup(&mut split_cpu.state);
        let mut split_bus = bus;
        let _ = split_cpu.step_block(&mut split_bus, 31);
        let _ = split_cpu.step_block(&mut split_bus, 59);
        let snap = split_cpu.snapshot();

        let mut resumed = X86NativeJitCpu::new(CpuModel::I80386);
        resumed.restore(&snap);
        for &b in &[97u32, 181, 401, 1024] {
            let _ = resumed.step_block(&mut split_bus, b);
        }
        assert_eq!(resumed.snapshot(), out.final_snap);
        assert_eq!(split_bus.ram, out.final_bus.ram);
    }
}

#[test]
fn test_four_way_parity_memory_limit_a20_wrap_and_cs_limit_guards() {
    // 1. Memory limit guard inside a hot JIT block:
    //    DS has limit = 0x00FF; loop reads [DS:ESI] up to ESI=0xFD (valid 3-byte? wait: dword at 0xFC valid),
    //    then ESI=0xFD triggers 4-byte read spanning 0xFD..0x100 (> 0xFF) -> MUST exit JIT guard cleanly
    //    and raise #GP(0) with ZERO partial mutation across all 4 engines!
    {
        let mut bus = FourWayBus::new(0x40000);
        bus.w64(0x1008, make_seg(0, 0xF_FFFF, 0x9A, 0xC0)); // Flat 32-bit Code
        bus.w64(0x1010, make_seg(0x3000, 0x00FF, 0x92, 0x40)); // 256-byte DS at 0x3000 (limit=0xFF)
        bus.w64(0x1018, make_seg(0, 0xF_FFFF, 0x92, 0xC0)); // Flat 32-bit SS
        bus.w64(0x1800 + 13 * 8, make_gate(0x0008, 0x5000, 0x8E)); // #GP handler at 0x5000

        for i in 0..64u32 {
            bus.w32(0x3000 + i * 4, i + 1);
        }
        // #GP handler at 0x5000: MOV EBX, 0xCAFEBABE; HLT
        bus.load(0x5000, &[0xBB, 0xBE, 0xBA, 0xFE, 0xCA, 0xF4]);
        // Main at 0x2000:
        //   XOR EAX, EAX; MOV ESI, 0xF0
        //   loop @ 0x2007: ADD EAX, [ESI] (03 06); ADD ESI, 4 (83 C6 04); JMP loop (EB F9)
        //   -> reads 0xF0, 0xF4, 0xF8, 0xFC (4 valid reads -> warms up & runs in JIT!), then 0x100 -> #GP(0)!
        bus.load(
            0x2000,
            &[
                0x31, 0xC0, // XOR EAX, EAX
                0xBE, 0xF0, 0x00, 0x00, 0x00, // MOV ESI, 0xF0
                0x03, 0x06, // ADD EAX, [ESI]
                0x83, 0xC6, 0x04, // ADD ESI, 4
                0xEB, 0xF9, // JMP 0x2007
            ],
        );

        let cs32 = SegmentReg::from_descriptor(0x08, make_seg(0, 0xF_FFFF, 0x9A, 0xC0), true);
        let ds_small =
            SegmentReg::from_descriptor(0x10, make_seg(0x3000, 0x00FF, 0x92, 0x40), true);
        let ss32 = SegmentReg::from_descriptor(0x18, make_seg(0, 0xF_FFFF, 0x92, 0xC0), true);

        let out = assert_four_way_parity(
            "386_pm_ds_limit_guard_bailout",
            CpuModel::I80386,
            bus,
            |s| {
                s.gdtr = DescriptorTableReg::new(0x1000, 0x20);
                s.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
                s.cr0 = cr0::PE | cr0::ET;
                s.segs[seg::CS] = cs32;
                s.segs[seg::DS] = ds_small;
                s.segs[seg::ES] = ds_small;
                s.segs[seg::SS] = ss32;
                s.eip = 0x2000;
                s.set_reg32(reg::ESP, 0x9000);
            },
            &[19, 31, 61, 200],
            2,
        );
        assert!(out.final_snap.halted);
        assert_eq!(out.final_snap.gpr[reg::EBX], 0xCAFE_BABE);
        assert_eq!(out.final_snap.gpr[reg::ESI], 0x100);
        // Valid dwords at 0xF0(idx 60)=61, 0xF4(61)=62, 0xF8(62)=63, 0xFC(63)=64 -> sum = 250!
        assert_eq!(out.final_snap.gpr[reg::EAX], 250);
    }

    // 2. A20 disabled on 80386 real/flat mode: multi-byte access straddling 0x000F_FFFE -> 0x0010_0001
    //    must wrap bit 20 identically across all 4 engines!
    {
        let mut bus = FourWayBus::new(0x20_0000);
        bus.a20 = false;
        bus.w64(0x1008, make_seg(0, 0xF_FFFF, 0x9A, 0xC0));
        bus.w64(0x1010, make_seg(0, 0xF_FFFF, 0x92, 0xC0));
        bus.load(0x000F_FFFE, &[0x11, 0x22]);
        bus.load(0x0000_0000, &[0x33, 0x44]); // A20=0 wraps 0x0010_0000..1 -> 0x0000_0000..1!
        bus.load(0x0010_0000, &[0xAA, 0xBB]); // must NOT be read when A20=0!
        bus.load(
            0x2000,
            &[
                0xB9, 0x06, 0x00, 0x00, 0x00, // MOV ECX, 6
                0xBE, 0xFE, 0xFF, 0x0F, 0x00, // MOV ESI, 0x000F_FFFE
                0x8B, 0x06, // MOV EAX, [ESI] -> straddles A20 wrap boundary!
                0xE2, 0xFC, // LOOP -4
                0xF4, // HLT
            ],
        );

        let cs32 = SegmentReg::from_descriptor(0x08, make_seg(0, 0xF_FFFF, 0x9A, 0xC0), true);
        let ds32 = SegmentReg::from_descriptor(0x10, make_seg(0, 0xF_FFFF, 0x92, 0xC0), true);

        let out = assert_four_way_parity(
            "386_a20_off_straddle_guard",
            CpuModel::I80386,
            bus,
            |s| {
                s.gdtr = DescriptorTableReg::new(0x1000, 0x18);
                s.cr0 = cr0::PE | cr0::ET;
                s.segs[seg::CS] = cs32;
                s.segs[seg::DS] = ds32;
                s.segs[seg::ES] = ds32;
                s.segs[seg::SS] = ds32;
                s.eip = 0x2000;
            },
            &[25, 64, 256],
            2,
        );
        assert!(out.final_snap.halted);
        assert_eq!(out.final_snap.gpr[reg::EAX], 0x4433_2211);
    }

    // 3. PM `Jcc rel8` jumping beyond `CS.limit` must raise `#GP(0)` across all 4 engines!
    {
        let mut bus = FourWayBus::new(0x40000);
        bus.w64(0x1008, make_seg(0x2000, 0x000F, 0x9A, 0x40)); // 16-byte CS at 0x2000 (limit=0x0F)
        bus.w64(0x1010, make_seg(0, 0xF_FFFF, 0x9A, 0xC0)); // Flat CS for #GP handler
        bus.w64(0x1018, make_seg(0, 0xF_FFFF, 0x92, 0xC0)); // Flat SS/DS
        bus.w64(0x1800 + 13 * 8, make_gate(0x0010, 0x5000, 0x8E));
        bus.load(0x5000, &[0xB8, 0x42, 0x00, 0x00, 0x00, 0xF4]); // MOV EAX, 0x42; HLT
                                                                 // At CS:0x0000 (phys 0x2000): `XOR EAX, EAX` (31 C0 -> ZF=1); `JZ +0x20` (74 20 -> target 0x24 > 0x0F -> #GP(0)!)
        bus.load(0x2000, &[0x31, 0xC0, 0x74, 0x20]);

        let cs_small =
            SegmentReg::from_descriptor(0x08, make_seg(0x2000, 0x000F, 0x9A, 0x40), true);
        let ds32 = SegmentReg::from_descriptor(0x18, make_seg(0, 0xF_FFFF, 0x92, 0xC0), true);

        let out = assert_four_way_parity(
            "386_pm_jcc_cs_limit_gp",
            CpuModel::I80386,
            bus,
            |s| {
                s.gdtr = DescriptorTableReg::new(0x1000, 0x20);
                s.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
                s.cr0 = cr0::PE | cr0::ET;
                s.segs[seg::CS] = cs_small;
                s.segs[seg::DS] = ds32;
                s.segs[seg::ES] = ds32;
                s.segs[seg::SS] = ds32;
                s.eip = 0x0000;
                s.set_reg32(reg::ESP, 0x9000);
            },
            &[100],
            1,
        );
        assert!(out.final_snap.halted);
        assert_eq!(out.final_snap.gpr[reg::EAX], 0x42);
    }

    // 4. Verify NativeJitExecutor control/telemetry API (`set_enabled`, `Clone`, `Debug`, `stats`).
    #[cfg(feature = "native-jit")]
    {
        let mut exec = NativeJitExecutor::with_hot_threshold(3);
        assert_eq!(exec.hot_threshold(), 3);
        assert!(exec.enabled());
        exec.set_enabled(false);
        assert!(!exec.enabled());
        let cloned = exec.clone();
        assert!(!cloned.enabled());
        assert_eq!(cloned.hot_threshold(), 3);
        assert!(!format!("{cloned:?}").is_empty());
        exec.set_enabled(true);
        assert!(exec.enabled());
        let st = exec.stats();
        assert_eq!(st.jit_hits, 0);
        assert_eq!(st.ir_hits, 0);
        assert_eq!(exec.stage1_hits(), 0);
        assert_eq!(exec.stage1_misses(), 0);
    }
}

#[cfg(feature = "native-jit")]
#[test]
fn test_dos01_hle_int_and_dma_smc_invalidation_stage2b_cranelift() {
    #[derive(Clone)]
    struct MbrNativeBus {
        ram: Vec<u8>,
    }

    impl X86Bus for MbrNativeBus {
        fn read8(&mut self, phys_addr: u32) -> u8 {
            self.ram.get(phys_addr as usize).copied().unwrap_or(0)
        }
        fn write8(&mut self, phys_addr: u32, val: u8) {
            if let Some(slot) = self.ram.get_mut(phys_addr as usize) {
                *slot = val;
            }
        }
        fn peek8(&self, phys_addr: u32) -> u8 {
            self.ram.get(phys_addr as usize).copied().unwrap_or(0)
        }
        fn on_bios_int(&mut self, vector: u8, cpu: &mut wasmulator_cpu_x86::X86State) -> bool {
            if vector == 0x13 {
                // Overwrite 0x7C00 with VBR: `MOV AX, 0xBEEF; HLT`
                self.ram[0x7C00..0x7C04].copy_from_slice(&[0xB8, 0xEF, 0xBE, 0xF4]);
                cpu.mark_smc_range(0x7C00, 512);
                true
            } else {
                false
            }
        }
    }

    let mut bus = MbrNativeBus {
        ram: vec![0u8; 0x20000],
    };
    // MBR hot loop at 0000:7C00 (promotes to Cranelift Stage 2B!), then jumps to 0000:0600 -> INT 13h -> JMP 0000:7C00!
    bus.ram[0x7C00..0x7C06].copy_from_slice(&[0x49, 0x75, 0xFD, 0xE9, 0xFA, 0x89]);
    bus.ram[0x0600..0x0605].copy_from_slice(&[0xCD, 0x13, 0xE9, 0xFB, 0x75]);

    let mut native = CpuX86 {
        state: wasmulator_cpu_x86::X86State::new(CpuModel::I80386),
        executor: NativeJitExecutor::with_hot_threshold(2),
    };
    for seg_i in 0..6 {
        native.state.segs[seg_i] = SegmentReg::new_real(0);
    }
    native.state.segs[seg::CS] = SegmentReg::new_real_code(0);
    native.state.eip = 0x7C00;
    native.state.set_reg16(reg::CX, 20);
    native.state.set_reg16(reg::SP, 0x7000);

    native.step_block(&mut bus, 3000);
    assert!(native.state.halted);
    assert_eq!(
        native.state.reg16(reg::AX),
        0xBEEF,
        "Stage 2B Cranelift JIT must invalidate 0x7C00 on HLE on_bios_int mark_smc_range"
    );
    assert!(
        native.executor.stats().jit_hits > 0,
        "expected hot MBR loop to promote to Stage 2B Cranelift JIT before invalidation"
    );

    // Pre-slice DMA overwrite + mark_smc_all before next step_block!
    bus.ram[0x7C00..0x7C04].copy_from_slice(&[0xB8, 0x77, 0x55, 0xF4]); // MOV AX, 0x5577; HLT
    native.state.halted = false;
    native.state.eip = 0x7C00;
    native.state.mark_smc_all();
    native.step_block(&mut bus, 200);
    assert!(native.state.halted);
    assert_eq!(
        native.state.reg16(reg::AX),
        0x5577,
        "Stage 2B Cranelift JIT must flush pre-slice mark_smc_all before executing cached code"
    );
}
