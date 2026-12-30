// SPDX-License-Identifier: MIT
//! Comprehensive unit, validator, SMC cache, and randomized differential parity
//! tests for `wasmulator-runtime-jit`.

use std::collections::BTreeMap;

use wasmulator_runtime_jit::{
    validate_wasm_module, BlockCodeCache, CacheCompileError, CacheProbe, CompiledWasmBlock,
    EmbeddedWasmRunner, IrReferenceRunner, JitCompileError, JitContextLayout, JitExecError,
    JitExecOutcome, JitIrBlock, JitMemoryBus, JitOp, VReg, WasmBlockHost, WasmJitCompiler,
    WasmTrap, WasmValidateError, DEFAULT_HOT_THRESHOLD, PAGE_MASK,
};

/// Standard guest context layout for tests:
/// - `0..64`: general guest registers / scratch (8 x u64 or 16 x u32)
/// - `64`: `pc_off`
/// - `68`: `store_flag_off`
/// - `72`: `store_min_off`
/// - `76`: `store_max_off`
/// - `80`: `block_page_off`
/// - total size: `96` bytes
const TEST_LAYOUT: JitContextLayout = JitContextLayout {
    ctx_size: 96,
    pc_off: 64,
    store_flag_off: 68,
    store_min_off: 72,
    store_max_off: 76,
    block_page_off: 80,
};

/// Sparse little-endian byte-addressed guest memory bus for testing arbitrary 32-bit addresses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct SparseBus {
    mem: BTreeMap<u32, u8>,
    read_count: usize,
    write_count: usize,
}

impl SparseBus {
    fn new() -> Self {
        Self::default()
    }

    fn seed_bytes(&mut self, base: u32, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            self.mem.insert(base.wrapping_add(i as u32), b);
        }
    }
}

impl JitMemoryBus for SparseBus {
    fn read8(&mut self, addr: u32) -> u8 {
        self.read_count += 1;
        *self.mem.get(&addr).unwrap_or(&0)
    }

    fn read16(&mut self, addr: u32) -> u16 {
        self.read_count += 1;
        let b0 = *self.mem.get(&addr).unwrap_or(&0);
        let b1 = *self.mem.get(&addr.wrapping_add(1)).unwrap_or(&0);
        u16::from_le_bytes([b0, b1])
    }

    fn read32(&mut self, addr: u32) -> u32 {
        self.read_count += 1;
        let b0 = *self.mem.get(&addr).unwrap_or(&0);
        let b1 = *self.mem.get(&addr.wrapping_add(1)).unwrap_or(&0);
        let b2 = *self.mem.get(&addr.wrapping_add(2)).unwrap_or(&0);
        let b3 = *self.mem.get(&addr.wrapping_add(3)).unwrap_or(&0);
        u32::from_le_bytes([b0, b1, b2, b3])
    }

    fn write8(&mut self, addr: u32, val: u8) {
        self.write_count += 1;
        self.mem.insert(addr, val);
    }

    fn write16(&mut self, addr: u32, val: u16) {
        self.write_count += 1;
        let bytes = val.to_le_bytes();
        self.mem.insert(addr, bytes[0]);
        self.mem.insert(addr.wrapping_add(1), bytes[1]);
    }

    fn write32(&mut self, addr: u32, val: u32) {
        self.write_count += 1;
        let bytes = val.to_le_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            self.mem.insert(addr.wrapping_add(i as u32), b);
        }
    }
}

fn read_u32(buf: &[u8], off: u32) -> u32 {
    let o = off as usize;
    u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
}

fn write_u32(buf: &mut [u8], off: u32, val: u32) {
    let o = off as usize;
    buf[o..o + 4].copy_from_slice(&val.to_le_bytes());
}

fn read_u64(buf: &[u8], off: u32) -> u64 {
    let o = off as usize;
    u64::from_le_bytes([
        buf[o],
        buf[o + 1],
        buf[o + 2],
        buf[o + 3],
        buf[o + 4],
        buf[o + 5],
        buf[o + 6],
        buf[o + 7],
    ])
}

/// Compiles, validates, checks determinism, runs BOTH `EmbeddedWasmRunner` and
/// `IrReferenceRunner`, asserts 100% bit-exact parity of `(outcome, ctx, bus)`,
/// and returns `(outcome, final_ctx, final_bus, compiled)`.
fn compile_validate_and_assert_parity(
    block: &JitIrBlock,
    layout: &JitContextLayout,
    initial_ctx: &[u8],
    initial_bus: &SparseBus,
    max_cycles: u32,
) -> (JitExecOutcome, Vec<u8>, SparseBus, CompiledWasmBlock) {
    let compiled_a = WasmJitCompiler::compile(block, layout).expect("compile_a failed");
    let compiled_b = WasmJitCompiler::compile(block, layout).expect("compile_b failed");
    assert_eq!(
        compiled_a.wasm_bytes, compiled_b.wasm_bytes,
        "WASM emission must be 100% deterministic"
    );
    assert_eq!(&compiled_a.wasm_bytes[0..8], b"\0asm\x01\0\0\0");

    let info = validate_wasm_module(&compiled_a.wasm_bytes).expect("WASM validation failed");
    assert_eq!(info.num_types, 3);
    assert_eq!(info.num_imports, 7);
    assert_eq!(info.num_defined_funcs, 1);
    assert_eq!(info.num_exports, 1);
    assert!(info.code_body_len > 0);

    let mut runner = EmbeddedWasmRunner::new();
    let instance = runner.instantiate(&compiled_a).expect("instantiate failed");

    let mut ctx_wasm = initial_ctx.to_vec();
    let mut bus_wasm = initial_bus.clone();
    let out_wasm = runner
        .execute(&instance, &mut ctx_wasm, layout, &mut bus_wasm, max_cycles)
        .expect("wasm execute failed");

    let mut ctx_ref = initial_ctx.to_vec();
    let mut bus_ref = initial_bus.clone();
    let out_ref = IrReferenceRunner::execute(block, &mut ctx_ref, layout, &mut bus_ref, max_cycles)
        .expect("ir ref execute failed");

    assert_eq!(
        out_wasm, out_ref,
        "JitExecOutcome mismatch between WASM and IR ref"
    );
    assert_eq!(
        ctx_wasm, ctx_ref,
        "Context bytes mismatch between WASM and IR ref"
    );
    assert_eq!(
        bus_wasm, bus_ref,
        "Guest bus state mismatch between WASM and IR ref"
    );

    (out_wasm, ctx_wasm, bus_wasm, compiled_a)
}

#[test]
fn test_context_load_store_all_widths_and_unaligned() {
    let mut ctx = vec![0xAAu8; TEST_LAYOUT.ctx_size];
    // Seed unaligned & signed bytes at offsets 0..24.
    ctx[0] = 0x80; // -128 as i8, 128 as u8
    ctx[1] = 0x7F; // +127
    ctx[2..4].copy_from_slice(&0x8001u16.to_le_bytes()); // -32767 as i16, 32769 as u16
    ctx[5..9].copy_from_slice(&0x1234_5678u32.to_le_bytes()); // unaligned u32
    ctx[11..19].copy_from_slice(&0xFEDC_BA98_7654_3210u64.to_le_bytes()); // unaligned u64

    let mut block = JitIrBlock::new(0x1000);
    block.ops = vec![
        JitOp::LoadCtx8U {
            dst: VReg(0),
            offset: 0,
        },
        JitOp::LoadCtx8S {
            dst: VReg(1),
            offset: 0,
        },
        JitOp::LoadCtx16U {
            dst: VReg(2),
            offset: 2,
        },
        JitOp::LoadCtx16S {
            dst: VReg(3),
            offset: 2,
        },
        JitOp::LoadCtx32 {
            dst: VReg(4),
            offset: 5,
        },
        JitOp::LoadCtx64 {
            dst: VReg(5),
            offset: 11,
        },
        // Store back into separate slots; verify narrow stores don't clobber neighbors.
        JitOp::StoreCtx32 {
            offset: 20,
            src: VReg(0),
        },
        JitOp::StoreCtx32 {
            offset: 24,
            src: VReg(1),
        },
        JitOp::StoreCtx32 {
            offset: 28,
            src: VReg(2),
        },
        JitOp::StoreCtx32 {
            offset: 32,
            src: VReg(3),
        },
        JitOp::StoreCtx32 {
            offset: 36,
            src: VReg(4),
        },
        JitOp::StoreCtx64 {
            offset: 40,
            src: VReg(5),
        },
        // Narrow stores into sentinel-filled region 48..56 (originally 0xAA).
        JitOp::StoreCtx8 {
            offset: 49,
            src: VReg(4), // 0x78
        },
        JitOp::StoreCtx16 {
            offset: 51,
            src: VReg(4), // 0x5678
        },
        JitOp::AddCycles(7),
        JitOp::Exit { next_pc: 0x1010 },
    ];

    let (out, final_ctx, _, _) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 100);

    assert_eq!(out.cycles, 7);
    assert_eq!(out.next_pc, 0x1010);
    assert!(!out.bailed_out);
    assert!(!out.wrote_memory);

    assert_eq!(read_u32(&final_ctx, 20), 0x0000_0080);
    assert_eq!(read_u32(&final_ctx, 24), 0xFFFF_FF80);
    assert_eq!(read_u32(&final_ctx, 28), 0x0000_8001);
    assert_eq!(read_u32(&final_ctx, 32), 0xFFFF_8001);
    assert_eq!(read_u32(&final_ctx, 36), 0x1234_5678);
    assert_eq!(read_u64(&final_ctx, 40), 0xFEDC_BA98_7654_3210);
    // Sentinel neighbors untouched!
    assert_eq!(final_ctx[48], 0xAA);
    assert_eq!(final_ctx[49], 0x78);
    assert_eq!(final_ctx[50], 0xAA);
    assert_eq!(final_ctx[51], 0x78);
    assert_eq!(final_ctx[52], 0x56);
    assert_eq!(final_ctx[53], 0xAA);
}

#[test]
fn test_all_32bit_alu_bit_cmp_select_and_signext_ops() {
    let ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut block = JitIrBlock::new(0x2000);
    block.ops = vec![
        JitOp::Const32 {
            dst: VReg(0),
            value: 0x8000_00F0,
        },
        JitOp::Const32 {
            dst: VReg(1),
            value: 0x0000_0005,
        },
        JitOp::Mov32 {
            dst: VReg(2),
            src: VReg(0),
        },
        JitOp::Add32 {
            dst: VReg(3),
            lhs: VReg(2),
            rhs: VReg(1),
        },
        JitOp::StoreCtx32 {
            offset: 0,
            src: VReg(3),
        },
        JitOp::Sub32 {
            dst: VReg(3),
            lhs: VReg(0),
            rhs: VReg(1),
        },
        JitOp::StoreCtx32 {
            offset: 4,
            src: VReg(3),
        },
        JitOp::Mul32 {
            dst: VReg(3),
            lhs: VReg(0),
            rhs: VReg(1),
        },
        JitOp::StoreCtx32 {
            offset: 8,
            src: VReg(3),
        },
        JitOp::And32 {
            dst: VReg(3),
            lhs: VReg(0),
            rhs: VReg(1),
        },
        JitOp::Or32 {
            dst: VReg(4),
            lhs: VReg(0),
            rhs: VReg(1),
        },
        JitOp::Xor32 {
            dst: VReg(5),
            lhs: VReg(4),
            rhs: VReg(3),
        },
        JitOp::StoreCtx32 {
            offset: 12,
            src: VReg(5),
        },
        // Shifts & rotates with counts >= 32 (masked by & 31 in WASM)
        JitOp::Const32 {
            dst: VReg(6),
            value: 37, // 37 & 31 == 5
        },
        JitOp::Shl32 {
            dst: VReg(7),
            lhs: VReg(0),
            rhs: VReg(6),
        },
        JitOp::ShrU32 {
            dst: VReg(8),
            lhs: VReg(0),
            rhs: VReg(6),
        },
        JitOp::ShrS32 {
            dst: VReg(9),
            lhs: VReg(0),
            rhs: VReg(6),
        },
        JitOp::Rotl32 {
            dst: VReg(10),
            lhs: VReg(0),
            rhs: VReg(6),
        },
        JitOp::Rotr32 {
            dst: VReg(11),
            lhs: VReg(0),
            rhs: VReg(6),
        },
        JitOp::StoreCtx32 {
            offset: 16,
            src: VReg(7),
        },
        JitOp::StoreCtx32 {
            offset: 20,
            src: VReg(8),
        },
        JitOp::StoreCtx32 {
            offset: 24,
            src: VReg(9),
        },
        JitOp::StoreCtx32 {
            offset: 28,
            src: VReg(10),
        },
        JitOp::StoreCtx32 {
            offset: 32,
            src: VReg(11),
        },
        // Bit counts
        JitOp::Clz32 {
            dst: VReg(12),
            src: VReg(1), // 5 => 29 leading zeros
        },
        JitOp::Ctz32 {
            dst: VReg(13),
            src: VReg(0), // 0x8000_00F0 => 4 trailing zeros
        },
        JitOp::Popcnt32 {
            dst: VReg(14),
            src: VReg(0), // 5 ones
        },
        JitOp::StoreCtx32 {
            offset: 36,
            src: VReg(12),
        },
        JitOp::StoreCtx32 {
            offset: 40,
            src: VReg(13),
        },
        JitOp::StoreCtx32 {
            offset: 44,
            src: VReg(14),
        },
        // Sign extensions & Select32
        JitOp::SignExt8To32 {
            dst: VReg(12),
            src: VReg(0), // 0xF0 => -16
        },
        JitOp::SignExt16To32 {
            dst: VReg(13),
            src: VReg(0), // 0x00F0 => +240
        },
        JitOp::StoreCtx32 {
            offset: 48,
            src: VReg(12),
        },
        JitOp::StoreCtx32 {
            offset: 52,
            src: VReg(13),
        },
        // All 10 comparisons packed as bits into VReg(15)
        JitOp::Eq32 {
            dst: VReg(15),
            lhs: VReg(0),
            rhs: VReg(2),
        }, // 1
        JitOp::Ne32 {
            dst: VReg(14),
            lhs: VReg(0),
            rhs: VReg(1),
        }, // 1
        JitOp::LtU32 {
            dst: VReg(11),
            lhs: VReg(0),
            rhs: VReg(1),
        }, // 0
        JitOp::LtS32 {
            dst: VReg(10),
            lhs: VReg(0),
            rhs: VReg(1),
        }, // 1 (negative < positive)
        JitOp::GtU32 {
            dst: VReg(9),
            lhs: VReg(0),
            rhs: VReg(1),
        }, // 1
        JitOp::GtS32 {
            dst: VReg(8),
            lhs: VReg(0),
            rhs: VReg(1),
        }, // 0
        JitOp::LeU32 {
            dst: VReg(7),
            lhs: VReg(1),
            rhs: VReg(1),
        }, // 1
        JitOp::LeS32 {
            dst: VReg(6),
            lhs: VReg(0),
            rhs: VReg(1),
        }, // 1
        JitOp::GeU32 {
            dst: VReg(5),
            lhs: VReg(0),
            rhs: VReg(1),
        }, // 1
        JitOp::GeS32 {
            dst: VReg(4),
            lhs: VReg(0),
            rhs: VReg(1),
        }, // 0
        // Select32 tests both cond != 0 and cond == 0
        JitOp::Select32 {
            dst: VReg(3),
            cond: VReg(10), // 1 => choose VReg(12) (-16)
            if_true: VReg(12),
            if_false: VReg(13),
        },
        JitOp::Select32 {
            dst: VReg(2),
            cond: VReg(11), // 0 => choose VReg(13) (+240)
            if_true: VReg(12),
            if_false: VReg(13),
        },
        JitOp::Add32 {
            dst: VReg(3),
            lhs: VReg(3),
            rhs: VReg(2), // -16 + 240 = 224
        },
        // Also combine comparison outputs so all 10 are observable in ctx[60]
        JitOp::Add32 {
            dst: VReg(15),
            lhs: VReg(15),
            rhs: VReg(14),
        },
        JitOp::Add32 {
            dst: VReg(15),
            lhs: VReg(15),
            rhs: VReg(11),
        },
        JitOp::Add32 {
            dst: VReg(15),
            lhs: VReg(15),
            rhs: VReg(10),
        },
        JitOp::Add32 {
            dst: VReg(15),
            lhs: VReg(15),
            rhs: VReg(9),
        },
        JitOp::Add32 {
            dst: VReg(15),
            lhs: VReg(15),
            rhs: VReg(8),
        },
        JitOp::Add32 {
            dst: VReg(15),
            lhs: VReg(15),
            rhs: VReg(7),
        },
        JitOp::Add32 {
            dst: VReg(15),
            lhs: VReg(15),
            rhs: VReg(6),
        },
        JitOp::Add32 {
            dst: VReg(15),
            lhs: VReg(15),
            rhs: VReg(5),
        },
        JitOp::Add32 {
            dst: VReg(15),
            lhs: VReg(15),
            rhs: VReg(4),
        },
        JitOp::StoreCtx32 {
            offset: 56,
            src: VReg(3),
        },
        JitOp::StoreCtx32 {
            offset: 60,
            src: VReg(15),
        },
        JitOp::AddCycles(25),
        JitOp::Exit { next_pc: 0x2080 },
    ];

    let (out, final_ctx, _, _) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 100);

    assert_eq!(out.cycles, 25);
    assert_eq!(out.next_pc, 0x2080);
    assert_eq!(read_u32(&final_ctx, 36), 29);
    assert_eq!(read_u32(&final_ctx, 40), 4);
    assert_eq!(read_u32(&final_ctx, 44), 5);
    assert_eq!(read_u32(&final_ctx, 48), (-16i32) as u32);
    assert_eq!(read_u32(&final_ctx, 52), 240);
    assert_eq!(read_u32(&final_ctx, 56), 224);
    assert_eq!(read_u32(&final_ctx, 60), 7); // 7 of 10 comparisons are true
}

#[test]
fn test_all_64bit_alu_conversions_and_compares() {
    let ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut block = JitIrBlock::new(0x3000);
    block.ops = vec![
        JitOp::Const32 {
            dst: VReg(0),
            value: 0xFFFF_FFFE, // -2 as i32
        },
        // Reuse same VReg(0) when extending u32->u64 and s32->i64 into VReg(1)
        JitOp::ExtendU32To64 {
            dst: VReg(0),
            src: VReg(0),
        },
        JitOp::ExtendS32To64 {
            dst: VReg(1),
            src: VReg(0), // reads v32[0] = 0xFFFF_FFFE -> 0xFFFF_FFFF_FFFF_FFFE
        },
        JitOp::StoreCtx64 {
            offset: 0,
            src: VReg(0),
        },
        JitOp::StoreCtx64 {
            offset: 8,
            src: VReg(1),
        },
        JitOp::Const64 {
            dst: VReg(2),
            value: 0x0123_4567_89AB_CDEF,
        },
        JitOp::Mov64 {
            dst: VReg(3),
            src: VReg(2),
        },
        JitOp::Add64 {
            dst: VReg(4),
            lhs: VReg(2),
            rhs: VReg(1),
        },
        JitOp::Sub64 {
            dst: VReg(5),
            lhs: VReg(4),
            rhs: VReg(0),
        },
        JitOp::Mul64 {
            dst: VReg(6),
            lhs: VReg(2),
            rhs: VReg(1),
        },
        JitOp::And64 {
            dst: VReg(7),
            lhs: VReg(5),
            rhs: VReg(6),
        },
        JitOp::Or64 {
            dst: VReg(8),
            lhs: VReg(5),
            rhs: VReg(6),
        },
        JitOp::Xor64 {
            dst: VReg(9),
            lhs: VReg(7),
            rhs: VReg(8),
        },
        // 64-bit shifts with count >= 64
        JitOp::Const64 {
            dst: VReg(10),
            value: 71, // 71 & 63 == 7
        },
        JitOp::Shl64 {
            dst: VReg(11),
            lhs: VReg(9),
            rhs: VReg(10),
        },
        JitOp::ShrU64 {
            dst: VReg(12),
            lhs: VReg(1),
            rhs: VReg(10),
        },
        JitOp::ShrS64 {
            dst: VReg(13),
            lhs: VReg(1),
            rhs: VReg(10),
        },
        JitOp::StoreCtx64 {
            offset: 16,
            src: VReg(11),
        },
        JitOp::StoreCtx64 {
            offset: 24,
            src: VReg(12),
        },
        JitOp::StoreCtx64 {
            offset: 32,
            src: VReg(13),
        },
        JitOp::Wrap64To32 {
            dst: VReg(11),
            src: VReg(11),
        },
        JitOp::StoreCtx32 {
            offset: 40,
            src: VReg(11),
        },
        // 64-bit comparisons write into v32 bank
        JitOp::Eq64 {
            dst: VReg(4),
            lhs: VReg(2),
            rhs: VReg(3),
        }, // 1
        JitOp::Ne64 {
            dst: VReg(5),
            lhs: VReg(2),
            rhs: VReg(1),
        }, // 1
        JitOp::LtU64 {
            dst: VReg(6),
            lhs: VReg(1),
            rhs: VReg(2),
        }, // 0 (u64::MAX-1 > 0x0123...)
        JitOp::LtS64 {
            dst: VReg(7),
            lhs: VReg(1),
            rhs: VReg(2),
        }, // 1 (-2 < +0x0123...)
        JitOp::StoreCtx32 {
            offset: 44,
            src: VReg(4),
        },
        JitOp::StoreCtx32 {
            offset: 48,
            src: VReg(5),
        },
        JitOp::StoreCtx32 {
            offset: 52,
            src: VReg(6),
        },
        JitOp::StoreCtx32 {
            offset: 56,
            src: VReg(7),
        },
        JitOp::AddCycles(14),
        JitOp::Exit { next_pc: 0x3040 },
    ];

    let (out, final_ctx, _, _) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 100);

    assert_eq!(out.cycles, 14);
    assert_eq!(read_u64(&final_ctx, 0), 0x0000_0000_FFFF_FFFE);
    assert_eq!(read_u64(&final_ctx, 8), 0xFFFF_FFFF_FFFF_FFFE);
    assert_eq!(read_u32(&final_ctx, 44), 1);
    assert_eq!(read_u32(&final_ctx, 48), 1);
    assert_eq!(read_u32(&final_ctx, 52), 0);
    assert_eq!(read_u32(&final_ctx, 56), 1);
}

#[test]
fn test_division_and_remainder_edge_cases_never_trap() {
    // Tests div-by-zero, INT_MIN / -1, INT_MIN % -1, and normal signed/unsigned
    // division/remainder across both 32-bit and 64-bit ops, including dst aliasing!
    let ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut block = JitIrBlock::new(0x4000);
    block.ops = vec![
        // 32-bit edge values
        JitOp::Const32 {
            dst: VReg(0),
            value: i32::MIN as u32,
        },
        JitOp::Const32 {
            dst: VReg(1),
            value: (-1i32) as u32,
        },
        JitOp::Const32 {
            dst: VReg(2),
            value: 0,
        },
        JitOp::Const32 {
            dst: VReg(3),
            value: (-100i32) as u32,
        },
        JitOp::Const32 {
            dst: VReg(4),
            value: 7,
        },
        // Div/Rem by zero -> 0
        JitOp::DivU32 {
            dst: VReg(5),
            lhs: VReg(0),
            rhs: VReg(2),
        },
        JitOp::RemU32 {
            dst: VReg(6),
            lhs: VReg(0),
            rhs: VReg(2),
        },
        JitOp::DivS32 {
            dst: VReg(7),
            lhs: VReg(0),
            rhs: VReg(2),
        },
        JitOp::RemS32 {
            dst: VReg(8),
            lhs: VReg(0),
            rhs: VReg(2),
        },
        // INT32_MIN / -1 -> INT32_MIN; INT32_MIN % -1 -> 0
        JitOp::DivS32 {
            dst: VReg(9),
            lhs: VReg(0),
            rhs: VReg(1),
        },
        JitOp::RemS32 {
            dst: VReg(10),
            lhs: VReg(0),
            rhs: VReg(1),
        },
        // Normal signed & unsigned div/rem with dst aliasing lhs
        JitOp::Mov32 {
            dst: VReg(11),
            src: VReg(3),
        },
        JitOp::DivS32 {
            dst: VReg(11),
            lhs: VReg(11),
            rhs: VReg(4),
        }, // -100 / 7 = -14
        JitOp::RemS32 {
            dst: VReg(12),
            lhs: VReg(3),
            rhs: VReg(4),
        }, // -100 % 7 = -2
        JitOp::DivU32 {
            dst: VReg(13),
            lhs: VReg(3),
            rhs: VReg(4),
        },
        JitOp::RemU32 {
            dst: VReg(14),
            lhs: VReg(3),
            rhs: VReg(4),
        },
        JitOp::StoreCtx32 {
            offset: 0,
            src: VReg(5),
        },
        JitOp::StoreCtx32 {
            offset: 4,
            src: VReg(6),
        },
        JitOp::StoreCtx32 {
            offset: 8,
            src: VReg(7),
        },
        JitOp::StoreCtx32 {
            offset: 12,
            src: VReg(8),
        },
        JitOp::StoreCtx32 {
            offset: 16,
            src: VReg(9),
        },
        JitOp::StoreCtx32 {
            offset: 20,
            src: VReg(10),
        },
        JitOp::StoreCtx32 {
            offset: 24,
            src: VReg(11),
        },
        JitOp::StoreCtx32 {
            offset: 28,
            src: VReg(12),
        },
        // 64-bit edge values
        JitOp::Const64 {
            dst: VReg(0),
            value: i64::MIN as u64,
        },
        JitOp::Const64 {
            dst: VReg(1),
            value: (-1i64) as u64,
        },
        JitOp::Const64 {
            dst: VReg(2),
            value: 0,
        },
        JitOp::Const64 {
            dst: VReg(3),
            value: (-1_000_000_000_000i64) as u64,
        },
        JitOp::Const64 {
            dst: VReg(4),
            value: 13,
        },
        JitOp::DivU64 {
            dst: VReg(5),
            lhs: VReg(0),
            rhs: VReg(2),
        },
        JitOp::RemU64 {
            dst: VReg(6),
            lhs: VReg(0),
            rhs: VReg(2),
        },
        JitOp::DivS64 {
            dst: VReg(7),
            lhs: VReg(0),
            rhs: VReg(2),
        },
        JitOp::RemS64 {
            dst: VReg(8),
            lhs: VReg(0),
            rhs: VReg(2),
        },
        JitOp::DivS64 {
            dst: VReg(9),
            lhs: VReg(0),
            rhs: VReg(1),
        },
        JitOp::RemS64 {
            dst: VReg(10),
            lhs: VReg(0),
            rhs: VReg(1),
        },
        JitOp::DivS64 {
            dst: VReg(11),
            lhs: VReg(3),
            rhs: VReg(4),
        },
        JitOp::RemS64 {
            dst: VReg(12),
            lhs: VReg(3),
            rhs: VReg(4),
        },
        JitOp::DivU64 {
            dst: VReg(13),
            lhs: VReg(3),
            rhs: VReg(4),
        },
        JitOp::RemU64 {
            dst: VReg(14),
            lhs: VReg(3),
            rhs: VReg(4),
        },
        JitOp::StoreCtx64 {
            offset: 32,
            src: VReg(9),
        },
        JitOp::StoreCtx64 {
            offset: 40,
            src: VReg(10),
        },
        JitOp::StoreCtx64 {
            offset: 48,
            src: VReg(11),
        },
        JitOp::StoreCtx64 {
            offset: 56,
            src: VReg(12),
        },
        JitOp::AddCycles(40),
        JitOp::Exit { next_pc: 0x4100 },
    ];

    let (_, final_ctx, _, _) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 100);

    assert_eq!(read_u32(&final_ctx, 0), 0);
    assert_eq!(read_u32(&final_ctx, 4), 0);
    assert_eq!(read_u32(&final_ctx, 8), 0);
    assert_eq!(read_u32(&final_ctx, 12), 0);
    assert_eq!(read_u32(&final_ctx, 16), i32::MIN as u32);
    assert_eq!(read_u32(&final_ctx, 20), 0);
    assert_eq!(read_u32(&final_ctx, 24), (-14i32) as u32);
    assert_eq!(read_u32(&final_ctx, 28), (-2i32) as u32);
    assert_eq!(read_u64(&final_ctx, 32), i64::MIN as u64);
    assert_eq!(read_u64(&final_ctx, 40), 0);
    assert_eq!(
        read_u64(&final_ctx, 48),
        (-1_000_000_000_000i64 / 13) as u64
    );
    assert_eq!(
        read_u64(&final_ctx, 56),
        (-1_000_000_000_000i64 % 13) as u64
    );
}

#[test]
fn test_guest_memory_ops_and_smc_dirty_range_tracking() {
    let ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut bus = SparseBus::new();
    bus.seed_bytes(0x0010_0000, &[0xDE, 0xAD, 0xBE, 0xEF, 0x55, 0xAA, 0x11]);

    let mut block = JitIrBlock::new(0x5000);
    block.ops = vec![
        JitOp::Const32 {
            dst: VReg(0),
            value: 0x0010_0000,
        },
        JitOp::Const32 {
            dst: VReg(1),
            value: 0x0010_0004,
        },
        JitOp::Const32 {
            dst: VReg(2),
            value: 0x0010_0006,
        },
        JitOp::GuestRead32 {
            dst: VReg(3),
            addr: VReg(0),
        },
        JitOp::GuestRead16 {
            dst: VReg(4),
            addr: VReg(1),
        },
        JitOp::GuestRead8 {
            dst: VReg(5),
            addr: VReg(2),
        },
        JitOp::StoreCtx32 {
            offset: 0,
            src: VReg(3),
        },
        JitOp::StoreCtx32 {
            offset: 4,
            src: VReg(4),
        },
        JitOp::StoreCtx32 {
            offset: 8,
            src: VReg(5),
        },
        // Write out-of-order addresses to test min/max span expansion:
        // 1. write32 at 0x0020_0100 (covers 0x0020_0100..=0x0020_0103)
        // 2. write8  at 0x0020_0020 (expands min -> 0x0020_0020)
        // 3. write16 at 0x0020_01FC (expands max -> 0x0020_01FD)
        JitOp::Const32 {
            dst: VReg(6),
            value: 0x0020_0100,
        },
        JitOp::GuestWrite32 {
            addr: VReg(6),
            val: VReg(3),
        },
        JitOp::Const32 {
            dst: VReg(7),
            value: 0x0020_0020,
        },
        JitOp::GuestWrite8 {
            addr: VReg(7),
            val: VReg(5),
        },
        JitOp::Const32 {
            dst: VReg(8),
            value: 0x0020_01FC,
        },
        JitOp::GuestWrite16 {
            addr: VReg(8),
            val: VReg(4),
        },
        JitOp::AddCycles(18),
        JitOp::Exit { next_pc: 0x5020 },
    ];

    let (out, final_ctx, mut final_bus, _) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &bus, 100);

    assert_eq!(out.cycles, 18);
    assert_eq!(out.next_pc, 0x5020);
    assert!(out.wrote_memory);
    assert_eq!(out.write_min, 0x0020_0020);
    assert_eq!(out.write_max, 0x0020_01FD);
    assert!(!out.bailed_out);

    assert_eq!(read_u32(&final_ctx, 0), 0xEFBE_ADDE);
    assert_eq!(read_u32(&final_ctx, 4), 0x0000_AA55);
    assert_eq!(read_u32(&final_ctx, 8), 0x0000_0011);
    assert_eq!(final_bus.read32(0x0020_0100), 0xEFBE_ADDE);
    assert_eq!(final_bus.read8(0x0020_0020), 0x11);
    assert_eq!(final_bus.read16(0x0020_01FC), 0xAA55);
}

#[test]
fn test_guest_write_high_address_saturating_span() {
    let ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut block = JitIrBlock::new(0x5200);
    block.ops = vec![
        JitOp::Const32 {
            dst: VReg(0),
            value: 0xFFFF_FFFE,
        },
        JitOp::Const32 {
            dst: VReg(1),
            value: 0xCAFE_BABE,
        },
        JitOp::GuestWrite32 {
            addr: VReg(0),
            val: VReg(1),
        },
        JitOp::Exit { next_pc: 0x5204 },
    ];

    let (out, _, _, _) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 100);
    assert!(out.wrote_memory);
    assert_eq!(out.write_min, 0xFFFF_FFFE);
    assert_eq!(out.write_max, 0xFFFF_FFFF);
}

#[test]
fn test_control_flow_exits_indirect_bailout_and_zero_budget() {
    let mut block = JitIrBlock::new(0x6000);
    block.ops = vec![
        JitOp::LoadCtx32 {
            dst: VReg(0),
            offset: 0,
        },
        JitOp::AddCycles(3),
        JitOp::ExitIfZero {
            cond: VReg(0),
            next_pc: 0x6010,
        },
        JitOp::LoadCtx32 {
            dst: VReg(1),
            offset: 4,
        },
        JitOp::AddCycles(5),
        JitOp::ExitIfNonZero {
            cond: VReg(1),
            next_pc: 0x6020,
        },
        JitOp::LoadCtx32 {
            dst: VReg(2),
            offset: 8,
        },
        JitOp::AddCycles(7),
        JitOp::ExitIndirect { target: VReg(2) },
        // Dead op after unconditional ExitIndirect must never run
        JitOp::AddCycles(999),
    ];

    // Path 1: ExitIfZero taken
    let mut ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    write_u32(&mut ctx, 0, 0);
    let (out, _, _, _) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 100);
    assert_eq!(out.cycles, 3);
    assert_eq!(out.next_pc, 0x6010);
    assert!(!out.bailed_out);

    // Path 2: ExitIfNonZero taken
    write_u32(&mut ctx, 0, 1);
    write_u32(&mut ctx, 4, 42);
    let (out, _, _, _) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 100);
    assert_eq!(out.cycles, 8);
    assert_eq!(out.next_pc, 0x6020);
    assert!(!out.bailed_out);

    // Path 3: ExitIndirect taken
    write_u32(&mut ctx, 0, 1);
    write_u32(&mut ctx, 4, 0);
    write_u32(&mut ctx, 8, 0xDEAD_C0DE);
    let (out, _, _, _) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 100);
    assert_eq!(out.cycles, 15);
    assert_eq!(out.next_pc, 0xDEAD_C0DE);
    assert!(!out.bailed_out);

    // Path 4: max_cycles == 0 -> skips execution completely
    write_u32(&mut ctx, TEST_LAYOUT.pc_off, 0x6000);
    let (out, _, _, _) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 0);
    assert_eq!(out.cycles, 0);
    assert_eq!(out.next_pc, 0x6000);
    assert!(!out.wrote_memory);
    assert!(!out.bailed_out);

    // Path 5: GuestWrite followed by Bailout preserves BOTH store span and bailout reason!
    let mut bail_block = JitIrBlock::new(0x7000);
    bail_block.ops = vec![
        JitOp::Const32 {
            dst: VReg(0),
            value: 0x0008_0040,
        },
        JitOp::Const32 {
            dst: VReg(1),
            value: 0x1122_3344,
        },
        JitOp::GuestWrite32 {
            addr: VReg(0),
            val: VReg(1),
        },
        JitOp::AddCycles(9),
        JitOp::Bailout {
            pc: 0x700C,
            reason: 0x0000_000E, // e.g. x86 #PF vector 14
        },
        JitOp::AddCycles(100),
    ];
    let (out, _, mut bus, _) =
        compile_validate_and_assert_parity(&bail_block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 100);
    assert_eq!(out.cycles, 9);
    assert_eq!(out.next_pc, 0x700C);
    assert!(out.bailed_out);
    assert_eq!(out.bailout_reason, 0x0000_000E);
    assert!(out.wrote_memory);
    assert_eq!(out.write_min, 0x0008_0040);
    assert_eq!(out.write_max, 0x0008_0043);
    assert_eq!(bus.read32(0x0008_0040), 0x1122_3344);
}

#[test]
fn test_empty_block_compiles_validates_and_runs() {
    let mut ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    write_u32(&mut ctx, TEST_LAYOUT.pc_off, 0x1234);
    let block = JitIrBlock::new(0x1234);
    let (out, _, _, _) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 100);
    assert_eq!(out.cycles, 0);
    assert_eq!(out.next_pc, 0x1234);
    assert!(!out.bailed_out);
    assert!(!out.wrote_memory);
}

// ============================================================================
// Randomized Property-Style Differential Parity Suite (WASM vs IR Reference)
// ============================================================================

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_u32(&mut self) -> u32 {
        self.next() as u32
    }

    fn vreg(&mut self) -> VReg {
        VReg((self.next() % 16) as u8)
    }

    fn interesting_u32(&mut self) -> u32 {
        match self.next() % 12 {
            0 => 0,
            1 => 1,
            2 => u32::MAX,
            3 => i32::MIN as u32,
            4 => i32::MAX as u32,
            5 => 0x8000_0001,
            6 => 0x0000_0080,
            7 => 0x0000_8000,
            8 => 31,
            9 => 32,
            10 => 63,
            _ => self.next_u32(),
        }
    }

    fn interesting_u64(&mut self) -> u64 {
        match self.next() % 10 {
            0 => 0,
            1 => 1,
            2 => u64::MAX,
            3 => i64::MIN as u64,
            4 => i64::MAX as u64,
            5 => 0xFFFF_FFFF_0000_0000,
            6 => 0x0000_0000_FFFF_FFFF,
            7 => 63,
            8 => 64,
            _ => self.next(),
        }
    }
}

#[test]
fn test_randomized_256_blocks_bit_exact_parity() {
    let mut rng = XorShift64(0x5EED_CAFE_1234_9876);

    for trial in 0..256u32 {
        let pc = 0x10000 + trial * 0x13; // intentionally includes unaligned x86 PCs
        let mut block = JitIrBlock::new(pc);
        block.guest_insns = 16;

        let mut initial_ctx = vec![0u8; TEST_LAYOUT.ctx_size];
        for b in initial_ctx.iter_mut().take(64) {
            *b = rng.next() as u8;
        }
        write_u32(&mut initial_ctx, TEST_LAYOUT.pc_off, pc);

        let mut initial_bus = SparseBus::new();
        for addr in (0x2000u32..0x2040).step_by(4) {
            initial_bus.write32(addr, rng.next_u32());
        }
        initial_bus.read_count = 0;
        initial_bus.write_count = 0;

        let num_ops = 12 + (rng.next() % 36) as usize;
        for _ in 0..num_ops {
            let dst = rng.vreg();
            let lhs = rng.vreg();
            let rhs = rng.vreg();
            let src = rng.vreg();
            let op = match rng.next() % 72 {
                0 => JitOp::LoadCtx8U {
                    dst,
                    offset: (rng.next() % 64) as u32,
                },
                1 => JitOp::LoadCtx8S {
                    dst,
                    offset: (rng.next() % 64) as u32,
                },
                2 => JitOp::LoadCtx16U {
                    dst,
                    offset: (rng.next() % 63) as u32,
                },
                3 => JitOp::LoadCtx16S {
                    dst,
                    offset: (rng.next() % 63) as u32,
                },
                4 => JitOp::LoadCtx32 {
                    dst,
                    offset: (rng.next() % 61) as u32,
                },
                5 => JitOp::LoadCtx64 {
                    dst,
                    offset: (rng.next() % 57) as u32,
                },
                6 => JitOp::StoreCtx8 {
                    offset: (rng.next() % 64) as u32,
                    src,
                },
                7 => JitOp::StoreCtx16 {
                    offset: (rng.next() % 63) as u32,
                    src,
                },
                8 => JitOp::StoreCtx32 {
                    offset: (rng.next() % 61) as u32,
                    src,
                },
                9 => JitOp::StoreCtx64 {
                    offset: (rng.next() % 57) as u32,
                    src,
                },
                10 => JitOp::Const32 {
                    dst,
                    value: rng.interesting_u32(),
                },
                11 => JitOp::Const64 {
                    dst,
                    value: rng.interesting_u64(),
                },
                12 => JitOp::Mov32 { dst, src },
                13 => JitOp::Mov64 { dst, src },
                14 => JitOp::Add32 { dst, lhs, rhs },
                15 => JitOp::Sub32 { dst, lhs, rhs },
                16 => JitOp::Mul32 { dst, lhs, rhs },
                17 => JitOp::DivU32 { dst, lhs, rhs },
                18 => JitOp::DivS32 { dst, lhs, rhs },
                19 => JitOp::RemU32 { dst, lhs, rhs },
                20 => JitOp::RemS32 { dst, lhs, rhs },
                21 => JitOp::And32 { dst, lhs, rhs },
                22 => JitOp::Or32 { dst, lhs, rhs },
                23 => JitOp::Xor32 { dst, lhs, rhs },
                24 => JitOp::Shl32 { dst, lhs, rhs },
                25 => JitOp::ShrU32 { dst, lhs, rhs },
                26 => JitOp::ShrS32 { dst, lhs, rhs },
                27 => JitOp::Rotl32 { dst, lhs, rhs },
                28 => JitOp::Rotr32 { dst, lhs, rhs },
                29 => JitOp::Clz32 { dst, src },
                30 => JitOp::Ctz32 { dst, src },
                31 => JitOp::Popcnt32 { dst, src },
                32 => JitOp::Eq32 { dst, lhs, rhs },
                33 => JitOp::Ne32 { dst, lhs, rhs },
                34 => JitOp::LtU32 { dst, lhs, rhs },
                35 => JitOp::LtS32 { dst, lhs, rhs },
                36 => JitOp::GtU32 { dst, lhs, rhs },
                37 => JitOp::GtS32 { dst, lhs, rhs },
                38 => JitOp::LeU32 { dst, lhs, rhs },
                39 => JitOp::LeS32 { dst, lhs, rhs },
                40 => JitOp::GeU32 { dst, lhs, rhs },
                41 => JitOp::GeS32 { dst, lhs, rhs },
                42 => JitOp::Select32 {
                    dst,
                    cond: src,
                    if_true: lhs,
                    if_false: rhs,
                },
                43 => JitOp::SignExt8To32 { dst, src },
                44 => JitOp::SignExt16To32 { dst, src },
                45 => JitOp::Add64 { dst, lhs, rhs },
                46 => JitOp::Sub64 { dst, lhs, rhs },
                47 => JitOp::Mul64 { dst, lhs, rhs },
                48 => JitOp::DivU64 { dst, lhs, rhs },
                49 => JitOp::DivS64 { dst, lhs, rhs },
                50 => JitOp::RemU64 { dst, lhs, rhs },
                51 => JitOp::RemS64 { dst, lhs, rhs },
                52 => JitOp::And64 { dst, lhs, rhs },
                53 => JitOp::Or64 { dst, lhs, rhs },
                54 => JitOp::Xor64 { dst, lhs, rhs },
                55 => JitOp::Shl64 { dst, lhs, rhs },
                56 => JitOp::ShrU64 { dst, lhs, rhs },
                57 => JitOp::ShrS64 { dst, lhs, rhs },
                58 => JitOp::ExtendU32To64 { dst, src },
                59 => JitOp::ExtendS32To64 { dst, src },
                60 => JitOp::Wrap64To32 { dst, src },
                61 => JitOp::Eq64 { dst, lhs, rhs },
                62 => JitOp::Ne64 { dst, lhs, rhs },
                63 => JitOp::LtU64 { dst, lhs, rhs },
                64 => JitOp::LtS64 { dst, lhs, rhs },
                65 => {
                    // Normalize address into seeded bus page so reads/writes exercise real memory
                    block.push(JitOp::Const32 {
                        dst: VReg(15),
                        value: 0x2000 + (rng.next() % 0x3C) as u32,
                    });
                    JitOp::GuestRead8 {
                        dst,
                        addr: VReg(15),
                    }
                }
                66 => {
                    block.push(JitOp::Const32 {
                        dst: VReg(15),
                        value: 0x2000 + (rng.next() % 0x3C) as u32,
                    });
                    JitOp::GuestRead16 {
                        dst,
                        addr: VReg(15),
                    }
                }
                67 => {
                    block.push(JitOp::Const32 {
                        dst: VReg(15),
                        value: 0x2000 + (rng.next() % 0x3C) as u32,
                    });
                    JitOp::GuestRead32 {
                        dst,
                        addr: VReg(15),
                    }
                }
                68 => {
                    block.push(JitOp::Const32 {
                        dst: VReg(15),
                        value: 0x2000 + (rng.next() % 0x3C) as u32,
                    });
                    match rng.next() % 3 {
                        0 => JitOp::GuestWrite8 {
                            addr: VReg(15),
                            val: src,
                        },
                        1 => JitOp::GuestWrite16 {
                            addr: VReg(15),
                            val: src,
                        },
                        _ => JitOp::GuestWrite32 {
                            addr: VReg(15),
                            val: src,
                        },
                    }
                }
                69 => JitOp::AddCycles(1 + (rng.next() % 11) as u32),
                70 => JitOp::ExitIfZero {
                    cond: src,
                    next_pc: pc.wrapping_add(0x40),
                },
                _ => JitOp::ExitIfNonZero {
                    cond: src,
                    next_pc: pc.wrapping_add(0x80),
                },
            };
            block.push(op);
        }

        // Flush a couple of VRegs into ctx so internal arithmetic differences are always observable.
        block.push(JitOp::StoreCtx32 {
            offset: 0,
            src: VReg(0),
        });
        block.push(JitOp::StoreCtx32 {
            offset: 4,
            src: VReg(1),
        });
        block.push(JitOp::StoreCtx64 {
            offset: 8,
            src: VReg(2),
        });
        block.push(JitOp::StoreCtx64 {
            offset: 16,
            src: VReg(3),
        });
        block.push(JitOp::AddCycles(2));

        match trial % 4 {
            0 => block.push(JitOp::Exit {
                next_pc: pc.wrapping_add(0x100),
            }),
            1 => block.push(JitOp::ExitIndirect { target: VReg(4) }),
            2 => block.push(JitOp::Bailout {
                pc: pc.wrapping_add(0x08),
                reason: 0xA000 + trial,
            }),
            _ => {} // fallthrough exit
        }

        let max_cycles = if trial % 31 == 0 { 0 } else { 1000 };
        compile_validate_and_assert_parity(
            &block,
            &TEST_LAYOUT,
            &initial_ctx,
            &initial_bus,
            max_cycles,
        );
    }
}

// ============================================================================
// Compiler & Validator Negative / Error-Path Tests
// ============================================================================

#[test]
fn test_compiler_rejects_invalid_layouts_vregs_and_offsets() {
    let valid_block = JitIrBlock::new(0x1000);

    // Overlapping ABI fields
    let overlapping = JitContextLayout {
        ctx_size: 64,
        pc_off: 0,
        store_flag_off: 2, // overlaps pc_off [0..4)
        store_min_off: 8,
        store_max_off: 12,
        block_page_off: 16,
    };
    assert_eq!(
        WasmJitCompiler::compile(&valid_block, &overlapping),
        Err(JitCompileError::InvalidContextLayout)
    );

    // Out-of-bounds ABI field
    let too_small = JitContextLayout {
        ctx_size: 20,
        pc_off: 0,
        store_flag_off: 4,
        store_min_off: 8,
        store_max_off: 12,
        block_page_off: 18, // 18 + 4 > 20
    };
    assert_eq!(
        WasmJitCompiler::compile(&valid_block, &too_small),
        Err(JitCompileError::InvalidContextLayout)
    );

    // Invalid VReg(16)
    let mut bad_vreg = JitIrBlock::new(0x1000);
    bad_vreg.push(JitOp::Const32 {
        dst: VReg(16),
        value: 1,
    });
    assert_eq!(
        WasmJitCompiler::compile(&bad_vreg, &TEST_LAYOUT),
        Err(JitCompileError::InvalidVReg(16))
    );

    // Context offset out of bounds
    let mut bad_off = JitIrBlock::new(0x1000);
    bad_off.push(JitOp::LoadCtx64 {
        dst: VReg(0),
        offset: 92, // 92 + 8 > 96
    });
    assert_eq!(
        WasmJitCompiler::compile(&bad_off, &TEST_LAYOUT),
        Err(JitCompileError::CtxOffsetOutOfBounds {
            offset: 92,
            width: 8,
            ctx_size: 96,
        })
    );
}

#[test]
fn test_validator_rejects_malformed_wasm_modules() {
    // Bad magic
    assert_eq!(
        validate_wasm_module(b"BAD!\x01\0\0\0"),
        Err(WasmValidateError::InvalidMagic)
    );
    // Bad version
    assert_eq!(
        validate_wasm_module(b"\0asm\x02\0\0\0"),
        Err(WasmValidateError::InvalidVersion)
    );
    // Truncated header
    assert_eq!(
        validate_wasm_module(b"\0asm\x01"),
        Err(WasmValidateError::UnexpectedEof)
    );
    // Minimal empty module is valid!
    let empty = validate_wasm_module(b"\0asm\x01\0\0\0").expect("empty module should be valid");
    assert_eq!(empty.num_defined_funcs, 0);

    // Duplicate / out-of-order section (Type section twice)
    let dup_type = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x01, 0x00, // Type section (0 types)
        0x01, 0x01, 0x00, // Duplicate Type section!
    ];
    assert_eq!(
        validate_wasm_module(&dup_type),
        Err(WasmValidateError::InvalidSectionOrder)
    );

    // `if (result i32)` without `else` must fail validation!
    let if_without_else = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F, // Type 0: () -> i32
        0x03, 0x02, 0x01, 0x00, // Function 0: Type 0
        0x0A, 0x0A, 0x01, 0x08, 0x00, // Code: 1 body, len 8, 0 locals
        0x41, 0x01, // i32.const 1
        0x04, 0x7F, // if (result i32)
        0x41, 0x2A, // i32.const 42
        0x0B, // end (missing else!)
        0x0B, // end func
    ];
    assert_eq!(
        validate_wasm_module(&if_without_else),
        Err(WasmValidateError::TypeMismatch)
    );

    // Type mismatch on stack: i64 passed to i32.add
    let type_mismatch = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F, // Type 0: () -> i32
        0x03, 0x02, 0x01, 0x00, // Function 0: Type 0
        0x0A, 0x09, 0x01, 0x07, 0x00, // Code: 1 body, len 7, 0 locals
        0x41, 0x01, // i32.const 1
        0x42, 0x02, // i64.const 2
        0x6A, // i32.add (type mismatch!)
        0x0B, // end
    ];
    assert_eq!(
        validate_wasm_module(&type_mismatch),
        Err(WasmValidateError::TypeMismatch)
    );

    // Memory load without declared/imported memory
    let missing_memory = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F, // Type 0: () -> i32
        0x03, 0x02, 0x01, 0x00, // Function 0
        0x0A, 0x09, 0x01, 0x07, 0x00, // Code: len 7
        0x41, 0x00, // i32.const 0
        0x28, 0x02, 0x00, // i32.load align=2 offset=0
        0x0B, // end
    ];
    assert_eq!(
        validate_wasm_module(&missing_memory),
        Err(WasmValidateError::MissingMemory)
    );

    // Duplicate export name
    let dup_export = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // Type 0: () -> ()
        0x03, 0x02, 0x01, 0x00, // Func 0
        0x07, 0x09, 0x02, 0x01, b'a', 0x00, 0x00, 0x01, b'a', 0x00, 0x00, // dup "a"
        0x0A, 0x04, 0x01, 0x02, 0x00, 0x0B, // Code
    ];
    assert_eq!(
        validate_wasm_module(&dup_export),
        Err(WasmValidateError::DuplicateExport)
    );

    // Invalid branch depth
    let bad_branch = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // Type 0: () -> ()
        0x03, 0x02, 0x01, 0x00, // Func 0
        0x0A, 0x06, 0x01, 0x04, 0x00, 0x0C, 0x05, 0x0B, // br 5
    ];
    assert_eq!(
        validate_wasm_module(&bad_branch),
        Err(WasmValidateError::InvalidBranchDepth)
    );
}

// ============================================================================
// BlockCodeCache: Hot Promotion, x86 1-Byte Alignment, and SMC Invalidation
// ============================================================================

fn make_inc_block(pc: u32, delta: u32) -> JitIrBlock {
    let mut b = JitIrBlock::new(pc);
    b.guest_cycles = 4;
    b.guest_insns = 2;
    b.ops = vec![
        JitOp::LoadCtx32 {
            dst: VReg(0),
            offset: 0,
        },
        JitOp::Const32 {
            dst: VReg(1),
            value: delta,
        },
        JitOp::Add32 {
            dst: VReg(0),
            lhs: VReg(0),
            rhs: VReg(1),
        },
        JitOp::StoreCtx32 {
            offset: 0,
            src: VReg(0),
        },
        JitOp::AddCycles(4),
        JitOp::Exit {
            next_pc: pc.wrapping_add(4),
        },
    ];
    b
}

#[test]
fn test_block_code_cache_hot_promotion_and_stats() {
    let mut cache = BlockCodeCache::with_hot_threshold(EmbeddedWasmRunner::new(), 4);
    assert_eq!(cache.hot_threshold(), 4);

    let default_cache = BlockCodeCache::<EmbeddedWasmRunner>::default();
    assert_eq!(default_cache.hot_threshold(), DEFAULT_HOT_THRESHOLD);

    let mut ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut bus = SparseBus::new();
    let pc = 0x0001_1000;

    // Hits 1..=3 stay cold (Stage 1 IR / interpreter path).
    for expected in 1..=3u32 {
        let mut built = false;
        let res = cache
            .execute_or_promote(pc, &mut ctx, &TEST_LAYOUT, &mut bus, 100, || {
                built = true;
                Some(make_inc_block(pc, 10))
            })
            .unwrap();
        assert!(res.is_none(), "hit {expected} should remain cold");
        assert!(!built, "builder must not be invoked while cold");
    }
    assert_eq!(cache.stats().blocks_compiled, 0);
    assert_eq!(cache.stats().blocks_executed, 0);

    // Hit 4 reaches threshold -> compiles & executes!
    let mut build_calls = 0usize;
    let out = cache
        .execute_or_promote(pc, &mut ctx, &TEST_LAYOUT, &mut bus, 100, || {
            build_calls += 1;
            Some(make_inc_block(pc, 10))
        })
        .unwrap()
        .expect("hit 4 must promote and execute");
    assert_eq!(build_calls, 1);
    assert_eq!(out.cycles, 4);
    assert_eq!(out.next_pc, pc + 4);
    assert_eq!(read_u32(&ctx, 0), 10);
    assert_eq!(cache.stats().blocks_compiled, 1);
    assert_eq!(cache.stats().blocks_executed, 1);
    assert!(cache.stats().wasm_bytes_emitted > 0);

    // Hits 5..=10 reuse compiled block with zero recompilation!
    for i in 2..=7u32 {
        let out = cache
            .execute_or_promote(pc, &mut ctx, &TEST_LAYOUT, &mut bus, 100, || {
                panic!("cached hit must not rebuild IR");
            })
            .unwrap()
            .expect("cached hit must execute");
        assert_eq!(out.cycles, 4);
        assert_eq!(read_u32(&ctx, 0), i * 10);
    }
    assert_eq!(cache.stats().blocks_compiled, 1);
    assert_eq!(cache.stats().blocks_executed, 7);
}

#[test]
fn test_block_code_cache_smc_invalidation_page_range_and_self_modify() {
    let mut cache = BlockCodeCache::with_hot_threshold(EmbeddedWasmRunner::new(), 1);
    let mut ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut bus = SparseBus::new();

    // Install blocks on three distinct 4 KiB pages + 1-byte-aligned x86 PCs on page 0x1000.
    let pc_p1_a = 0x1000;
    let pc_p1_b = 0x1001; // 1-byte aligned x86 neighbor!
    let pc_p2 = 0x2000;
    let pc_p3 = 0x3000;

    for pc in [pc_p1_a, pc_p1_b, pc_p2, pc_p3] {
        cache
            .compile_and_insert(&make_inc_block(pc, 1), &TEST_LAYOUT)
            .unwrap();
    }
    assert!(cache.lookup(pc_p1_a).is_some());
    assert!(cache.lookup(pc_p1_b).is_some());
    assert!(cache.lookup(pc_p2).is_some());
    assert!(cache.lookup(pc_p3).is_some());

    // Single-page invalidation hits both PCs on 0x1000, leaves 0x2000 and 0x3000 live!
    cache.invalidate_page(0x1234 & PAGE_MASK);
    assert!(cache.lookup(pc_p1_a).is_none());
    assert!(cache.lookup(pc_p1_b).is_none());
    assert!(cache.lookup(pc_p2).is_some());
    assert!(cache.lookup(pc_p3).is_some());
    assert_eq!(cache.stats().smc_invalidations, 1);

    // Cross-page range invalidation [0x1FFE..=0x2001] invalidates pages 0x1000 and 0x2000,
    // leaving 0x3000 intact!
    cache
        .compile_and_insert(&make_inc_block(pc_p1_a, 1), &TEST_LAYOUT)
        .unwrap();
    cache.invalidate_range(0x1FFE, 0x2001);
    assert!(cache.lookup(pc_p1_a).is_none());
    assert!(cache.lookup(pc_p2).is_none());
    assert!(cache.lookup(pc_p3).is_some());

    // High-address range near u32::MAX must not overflow or panic.
    let high_pc = 0xFFFF_F010;
    cache
        .compile_and_insert(&make_inc_block(high_pc, 1), &TEST_LAYOUT)
        .unwrap();
    assert!(cache.lookup(high_pc).is_some());
    cache.invalidate_range(0xFFFF_F000, 0xFFFF_FFFF);
    assert!(cache.lookup(high_pc).is_none());

    // Large range (> 16 pages) escalates to global invalidate_all.
    cache
        .compile_and_insert(&make_inc_block(pc_p3, 1), &TEST_LAYOUT)
        .unwrap();
    cache.invalidate_range(0x0000_0000, 0x0002_0000);
    assert!(cache.lookup(pc_p3).is_none());

    // Self-modifying block writing to its own 4 KiB page automatically invalidates itself!
    let smc_pc = 0x8000;
    let mut smc_block = JitIrBlock::new(smc_pc);
    smc_block.ops = vec![
        JitOp::Const32 {
            dst: VReg(0),
            value: 0x8010, // same 4 KiB page as smc_pc!
        },
        JitOp::Const32 {
            dst: VReg(1),
            value: 0x90, // x86 NOP patch
        },
        JitOp::GuestWrite8 {
            addr: VReg(0),
            val: VReg(1),
        },
        JitOp::AddCycles(6),
        JitOp::Exit { next_pc: 0x8010 },
    ];
    cache.compile_and_insert(&smc_block, &TEST_LAYOUT).unwrap();
    assert!(cache.lookup(smc_pc).is_some());

    let out = cache
        .execute_cached(smc_pc, &mut ctx, &TEST_LAYOUT, &mut bus, 100)
        .expect("smc_pc must be cached before execution")
        .expect("smc block execution must succeed");
    assert!(out.wrote_memory);
    assert_eq!(out.write_min, 0x8010);
    assert_eq!(out.write_max, 0x8010);
    // After writing to its own page, the block MUST be invalidated!
    assert!(cache.lookup(smc_pc).is_none());
    assert_eq!(cache.probe_and_count(smc_pc), CacheProbe::PromoteNeeded);

    // Bailout telemetry increments stats.bailouts.
    let bail_pc = 0x9000;
    let mut bail_block = JitIrBlock::new(bail_pc);
    bail_block.ops = vec![
        JitOp::AddCycles(2),
        JitOp::Bailout {
            pc: bail_pc,
            reason: 7,
        },
    ];
    cache.compile_and_insert(&bail_block, &TEST_LAYOUT).unwrap();
    let bail_out = cache
        .execute_cached(bail_pc, &mut ctx, &TEST_LAYOUT, &mut bus, 100)
        .unwrap()
        .unwrap();
    assert!(bail_out.bailed_out);
    assert_eq!(bail_out.bailout_reason, 7);
    assert_eq!(cache.stats().bailouts, 1);

    // Failed compilation marks slot as attempted and returns error cleanly.
    let mut bad_block = JitIrBlock::new(0xA000);
    bad_block.push(JitOp::Const32 {
        dst: VReg(99),
        value: 0,
    });
    assert_eq!(
        cache.compile_and_insert(&bad_block, &TEST_LAYOUT),
        Err(CacheCompileError::Compile(JitCompileError::InvalidVReg(99)))
    );
}

#[test]
fn test_custom_wasm_block_host_static_dispatch() {
    /// Minimal custom host proving `WasmBlockHost` works cleanly for external
    /// (e.g. browser `WebAssembly.Module`) hosts with zero dynamic dispatch.
    #[derive(Default)]
    struct CountingHost {
        inner: EmbeddedWasmRunner,
        custom_calls: usize,
    }

    impl WasmBlockHost for CountingHost {
        type Instance = <EmbeddedWasmRunner as WasmBlockHost>::Instance;

        fn instantiate(
            &mut self,
            block: &CompiledWasmBlock,
        ) -> Result<Self::Instance, JitExecError> {
            self.inner.instantiate(block)
        }

        fn execute<B: JitMemoryBus>(
            &mut self,
            instance: &Self::Instance,
            ctx: &mut [u8],
            layout: &JitContextLayout,
            bus: &mut B,
            max_cycles: u32,
        ) -> Result<JitExecOutcome, JitExecError> {
            self.custom_calls += 1;
            self.inner.execute(instance, ctx, layout, bus, max_cycles)
        }
    }

    let mut cache = BlockCodeCache::with_hot_threshold(CountingHost::default(), 1);
    let mut ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut bus = SparseBus::new();
    let pc = 0xB000;

    let out = cache
        .execute_or_promote(pc, &mut ctx, &TEST_LAYOUT, &mut bus, 100, || {
            Some(make_inc_block(pc, 5))
        })
        .unwrap()
        .unwrap();
    assert_eq!(out.cycles, 4);
    assert_eq!(read_u32(&ctx, 0), 5);
    assert_eq!(cache.host().custom_calls, 1);
    assert_eq!(cache.host().inner.instantiated_count(), 1);
    assert_eq!(cache.host().inner.executed_count(), 1);
}

#[test]
fn test_leb128_boundary_constants_and_large_multibyte_block() {
    let ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut block = JitIrBlock::new(0xC000);

    let edge_i32: [u32; 16] = [
        0,
        1,
        u32::MAX,
        63,
        64,
        (-64i32) as u32,
        (-65i32) as u32,
        127,
        128,
        (-128i32) as u32,
        (-129i32) as u32,
        8191,
        8192,
        (-8192i32) as u32,
        i32::MIN as u32,
        i32::MAX as u32,
    ];
    for (i, &val) in edge_i32.iter().enumerate() {
        block.push(JitOp::Const32 {
            dst: VReg(0),
            value: val,
        });
        block.push(JitOp::StoreCtx32 {
            offset: ((i % 8) * 4) as u32,
            src: VReg(0),
        });
        // Accumulate into VReg(1) so every single constant affects the final output!
        block.push(JitOp::Xor32 {
            dst: VReg(1),
            lhs: VReg(1),
            rhs: VReg(0),
        });
        block.push(JitOp::AddCycles(1));
    }
    block.push(JitOp::StoreCtx32 {
        offset: 32,
        src: VReg(1),
    });

    let edge_i64: [u64; 14] = [
        0,
        1,
        u64::MAX,
        63,
        64,
        (-64i64) as u64,
        (-65i64) as u64,
        0x7FFF_FFFF,
        0x8000_0000,
        (1i64 << 62) as u64,
        (-(1i64 << 62)) as u64,
        i64::MIN as u64,
        i64::MAX as u64,
        0xA5A5_5A5A_1234_5678,
    ];
    for &val in &edge_i64 {
        block.push(JitOp::Const64 {
            dst: VReg(2),
            value: val,
        });
        block.push(JitOp::Xor64 {
            dst: VReg(3),
            lhs: VReg(3),
            rhs: VReg(2),
        });
        block.push(JitOp::AddCycles(1));
    }
    block.push(JitOp::StoreCtx64 {
        offset: 40,
        src: VReg(3),
    });
    block.push(JitOp::Exit { next_pc: 0xC400 });

    let (out, final_ctx, _, compiled) =
        compile_validate_and_assert_parity(&block, &TEST_LAYOUT, &ctx, &SparseBus::new(), 1000);
    assert!(
        compiled.wasm_bytes.len() > 300,
        "large block should exercise multi-byte LEB128 section/body lengths"
    );
    assert_eq!(out.cycles, (edge_i32.len() + edge_i64.len()) as u32);
    let expected_xor32 = edge_i32.iter().fold(0u32, |a, &b| a ^ b);
    let expected_xor64 = edge_i64.iter().fold(0u64, |a, &b| a ^ b);
    assert_eq!(read_u32(&final_ctx, 32), expected_xor32);
    assert_eq!(read_u64(&final_ctx, 40), expected_xor64);
}

#[test]
fn test_validator_extra_negative_cases() {
    // Invalid alignment (align=3 on i32.load, max allowed is 2)
    let bad_align = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F, // Type 0: () -> i32
        0x03, 0x02, 0x01, 0x00, // Func 0
        0x05, 0x03, 0x01, 0x00, 0x01, // Memory min=1
        0x0A, 0x09, 0x01, 0x07, 0x00, // Code body len=7, 0 locals
        0x41, 0x00, // i32.const 0
        0x28, 0x03, 0x00, // i32.load align=3 (invalid!) offset=0
        0x0B, // end
    ];
    assert_eq!(
        validate_wasm_module(&bad_align),
        Err(WasmValidateError::InvalidMemAlign)
    );

    // Invalid LEB128 i32 (5th byte 0x08 has sign bit set without upper bits sign-extended)
    let bad_leb = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7F, // Type 0: () -> i32
        0x03, 0x02, 0x01, 0x00, // Func 0
        0x0A, 0x0A, 0x01, 0x08, 0x00, // Code len=8
        0x41, 0x80, 0x80, 0x80, 0x80, 0x08, // malformed i32.const SLEB128
        0x0B, // end
    ];
    assert_eq!(
        validate_wasm_module(&bad_leb),
        Err(WasmValidateError::InvalidLeb128)
    );

    // Trailing bytes after function end
    let trailing = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // Type 0: () -> ()
        0x03, 0x02, 0x01, 0x00, // Func 0
        0x0A, 0x05, 0x01, 0x03, 0x00, 0x0B, 0x01, // end followed by nop!
    ];
    assert_eq!(
        validate_wasm_module(&trailing),
        Err(WasmValidateError::TrailingBytes)
    );

    // Invalid UTF-8 in export name
    let bad_utf8 = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // Type 0
        0x03, 0x02, 0x01, 0x00, // Func 0
        0x07, 0x05, 0x01, 0x01, 0xFF, 0x00, 0x00, // invalid UTF-8 byte 0xFF
        0x0A, 0x04, 0x01, 0x02, 0x00, 0x0B,
    ];
    assert_eq!(
        validate_wasm_module(&bad_utf8),
        Err(WasmValidateError::InvalidUtf8)
    );

    // Unclosed block
    let unclosed = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // Type 0
        0x03, 0x02, 0x01, 0x00, // Func 0
        0x0A, 0x06, 0x01, 0x04, 0x00, 0x02, 0x40, 0x0B, // block without matching func end
    ];
    assert_eq!(
        validate_wasm_module(&unclosed),
        Err(WasmValidateError::UnclosedControlBlock)
    );

    // Stack underflow
    let underflow = [
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // Type 0
        0x03, 0x02, 0x01, 0x00, // Func 0
        0x0A, 0x05, 0x01, 0x03, 0x00, 0x1A, 0x0B, // drop on empty stack
    ];
    assert_eq!(
        validate_wasm_module(&underflow),
        Err(WasmValidateError::TypeStackUnderflow)
    );
}

#[test]
fn test_embedded_runner_wasm_spec_traps() {
    // Helper wrapping a raw function body `(i32, i32) -> i32` exporting `"exec_block"`.
    fn wrap_exec_block_body(body: &[u8]) -> CompiledWasmBlock {
        let mut wasm = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
        // Type 0: (i32, i32) -> i32
        wasm.extend_from_slice(&[0x01, 0x07, 0x01, 0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F]);
        // Import env.memory min=1 (15 bytes payload)
        wasm.extend_from_slice(&[
            0x02, 0x0F, 0x01, 0x03, b'e', b'n', b'v', 0x06, b'm', b'e', b'm', b'o', b'r', b'y',
            0x02, 0x00, 0x01,
        ]);
        // Func 0: Type 0
        wasm.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        // Export "exec_block" -> func 0
        wasm.extend_from_slice(&[
            0x07, 0x0E, 0x01, 0x0A, b'e', b'x', b'e', b'c', b'_', b'b', b'l', b'o', b'c', b'k',
            0x00, 0x00,
        ]);
        // Code section
        let body_len = 1 + body.len(); // 0 local groups + body
        let sec_len = 2 + body_len;
        wasm.extend_from_slice(&[0x0A, sec_len as u8, 0x01, body_len as u8, 0x00]);
        wasm.extend_from_slice(body);
        CompiledWasmBlock {
            guest_pc: 0,
            block_page: 0,
            guest_cycles: 0,
            guest_insns: 0,
            wasm_bytes: wasm,
        }
    }

    let mut runner = EmbeddedWasmRunner::new();
    let mut ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut bus = SparseBus::new();

    // 1. Raw `i32.div_s(10, 0)` traps with IntegerDivideByZero
    let div0 = wrap_exec_block_body(&[0x41, 0x0A, 0x41, 0x00, 0x6D, 0x0B]);
    let inst = runner.instantiate(&div0).unwrap();
    assert_eq!(
        runner.execute(&inst, &mut ctx, &TEST_LAYOUT, &mut bus, 10),
        Err(JitExecError::Trap(WasmTrap::IntegerDivideByZero))
    );

    // 2. Raw `i32.div_s(i32::MIN, -1)` traps with IntegerOverflow
    let div_ovf = wrap_exec_block_body(&[
        0x41, 0x80, 0x80, 0x80, 0x80, 0x78, // i32.const i32::MIN
        0x41, 0x7F, // i32.const -1
        0x6D, // i32.div_s
        0x0B,
    ]);
    let inst = runner.instantiate(&div_ovf).unwrap();
    assert_eq!(
        runner.execute(&inst, &mut ctx, &TEST_LAYOUT, &mut bus, 10),
        Err(JitExecError::Trap(WasmTrap::IntegerOverflow))
    );

    // 3. Raw `unreachable` traps with Unreachable
    let unreach = wrap_exec_block_body(&[0x00, 0x0B]);
    let inst = runner.instantiate(&unreach).unwrap();
    assert_eq!(
        runner.execute(&inst, &mut ctx, &TEST_LAYOUT, &mut bus, 10),
        Err(JitExecError::Trap(WasmTrap::Unreachable))
    );

    // 4. Out-of-bounds linear memory load traps with MemoryOutOfBounds
    let oob = wrap_exec_block_body(&[0x41, 0x80, 0x02, 0x28, 0x02, 0x00, 0x0B]); // load at 256 > 96
    let inst = runner.instantiate(&oob).unwrap();
    assert_eq!(
        runner.execute(&inst, &mut ctx, &TEST_LAYOUT, &mut bus, 10),
        Err(JitExecError::Trap(WasmTrap::MemoryOutOfBounds))
    );
}

#[test]
fn test_block_code_cache_skips_empty_page_invalidation_and_remembers_rejected_blocks() {
    let mut cache = BlockCodeCache::with_hot_threshold(EmbeddedWasmRunner::new(), 2);

    // Invalidating empty cache / empty pages must be a zero-cost no-op (0 SMC invalidations).
    for page in (0u32..64).map(|p| p << 12) {
        cache.invalidate_page(page);
    }
    cache.invalidate_range(0x0000, 0x10_0000);
    cache.invalidate_all();
    assert_eq!(cache.stats().smc_invalidations, 0);

    // Compile one block on page 0x1000; invalidating unrelated page 0x2000 must NOT count as SMC.
    cache
        .compile_and_insert(&make_inc_block(0x1000, 1), &TEST_LAYOUT)
        .unwrap();
    cache.invalidate_page(0x2000);
    assert!(cache.lookup(0x1000).is_some());
    assert_eq!(cache.stats().smc_invalidations, 0);

    // Invalidating page 0x1000 (where the live block resides) counts once; repeating is a no-op!
    cache.invalidate_page(0x1000);
    assert!(cache.lookup(0x1000).is_none());
    assert_eq!(cache.stats().smc_invalidations, 1);
    cache.invalidate_page(0x1000);
    assert_eq!(cache.stats().smc_invalidations, 1);

    // `mark_rejected` keeps hot non-JIT-able blocks cold instead of returning PromoteNeeded forever.
    let pc = 0x3010;
    assert_eq!(
        cache.probe_and_count(pc),
        CacheProbe::Cold { exec_count: 1 }
    );
    assert_eq!(cache.probe_and_count(pc), CacheProbe::PromoteNeeded);
    cache.mark_rejected(pc);
    for _ in 0..10 {
        assert!(matches!(cache.probe_and_count(pc), CacheProbe::Cold { .. }));
    }
}
