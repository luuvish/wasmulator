// SPDX-License-Identifier: MIT
//! Exhaustive differential tests verifying 100% bit-exact parity between
//! `wasmulator-runtime-native-jit` (Cranelift) and `wasmulator-runtime-jit`
//! (`IrReferenceRunner`) across every `JitOp` variant, SMC 4 KiB page
//! invalidation, cache eviction, memory lifetime, and error handling.

use std::collections::BTreeMap;

use wasmulator_runtime_jit::{
    IrReferenceRunner, JitContextLayout, JitExecOutcome, JitIrBlock, JitMemoryBus, JitOp, VReg,
    MAX_VREGS, PAGE_MASK, PAGE_SIZE, STORE_FLAG_BAILED_OUT, STORE_FLAG_WROTE_MEMORY,
};
use wasmulator_runtime_native_jit::{
    host_architecture_name, is_native_jit_supported, CompiledNativeBlock, CraneliftJitCompiler,
    NativeBlockCodeCache, NativeCacheProbe, NativeJitError, MAX_IR_OPS,
};

/// Standard 256-byte context layout for tests:
/// - `0..128`: guest scratch/register area
/// - `128..200`: 64-bit test slots & unaligned byte/half/word slots
/// - `200`: `pc_off`
/// - `204`: `store_flag_off`
/// - `208`: `store_min_off`
/// - `212`: `store_max_off`
/// - `216`: `block_page_off`
const TEST_LAYOUT: JitContextLayout = JitContextLayout {
    ctx_size: 256,
    pc_off: 200,
    store_flag_off: 204,
    store_min_off: 208,
    store_max_off: 212,
    block_page_off: 216,
};

/// Deterministic sparse memory bus recording all byte/half/word accesses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct SparseTestBus {
    mem: BTreeMap<u32, u8>,
    ops: Vec<(char, u32, u32)>,
}

impl SparseTestBus {
    fn write_bytes(&mut self, addr: u32, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.mem.insert(addr.wrapping_add(i as u32), b);
        }
    }

    fn peek8(&self, addr: u32) -> u8 {
        self.mem.get(&addr).copied().unwrap_or(0)
    }
}

impl JitMemoryBus for SparseTestBus {
    fn read8(&mut self, addr: u32) -> u8 {
        let v = self.peek8(addr);
        self.ops.push(('b', addr, u32::from(v)));
        v
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let b0 = u16::from(self.peek8(addr));
        let b1 = u16::from(self.peek8(addr.wrapping_add(1)));
        let v = b0 | (b1 << 8);
        self.ops.push(('h', addr, u32::from(v)));
        v
    }

    fn read32(&mut self, addr: u32) -> u32 {
        let b0 = u32::from(self.peek8(addr));
        let b1 = u32::from(self.peek8(addr.wrapping_add(1)));
        let b2 = u32::from(self.peek8(addr.wrapping_add(2)));
        let b3 = u32::from(self.peek8(addr.wrapping_add(3)));
        let v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        self.ops.push(('w', addr, v));
        v
    }

    fn write8(&mut self, addr: u32, val: u8) {
        self.mem.insert(addr, val);
        self.ops.push(('B', addr, u32::from(val)));
    }

    fn write16(&mut self, addr: u32, val: u16) {
        let [b0, b1] = val.to_le_bytes();
        self.mem.insert(addr, b0);
        self.mem.insert(addr.wrapping_add(1), b1);
        self.ops.push(('H', addr, u32::from(val)));
    }

    fn write32(&mut self, addr: u32, val: u32) {
        let [b0, b1, b2, b3] = val.to_le_bytes();
        self.mem.insert(addr, b0);
        self.mem.insert(addr.wrapping_add(1), b1);
        self.mem.insert(addr.wrapping_add(2), b2);
        self.mem.insert(addr.wrapping_add(3), b3);
        self.ops.push(('W', addr, val));
    }
}

fn read_u32(ctx: &[u8], off: u32) -> u32 {
    let o = off as usize;
    u32::from_le_bytes([ctx[o], ctx[o + 1], ctx[o + 2], ctx[o + 3]])
}

fn read_u64(ctx: &[u8], off: u32) -> u64 {
    let o = off as usize;
    u64::from_le_bytes([
        ctx[o],
        ctx[o + 1],
        ctx[o + 2],
        ctx[o + 3],
        ctx[o + 4],
        ctx[o + 5],
        ctx[o + 6],
        ctx[o + 7],
    ])
}

/// Runs `block` on BOTH `IrReferenceRunner` and `CraneliftJitCompiler` and asserts
/// 100% bit-exact parity of `JitExecOutcome`, full `ctx` bytes, and full `bus` state/trace!
fn assert_ir_parity(
    compiler: &mut CraneliftJitCompiler,
    block: &JitIrBlock,
    layout: &JitContextLayout,
    initial_ctx: &[u8],
    initial_bus: &SparseTestBus,
    max_cycles: u32,
) -> (JitExecOutcome, Vec<u8>, SparseTestBus) {
    let mut ctx_ref = initial_ctx.to_vec();
    let mut bus_ref = initial_bus.clone();
    let out_ref = IrReferenceRunner::execute(block, &mut ctx_ref, layout, &mut bus_ref, max_cycles)
        .expect("IrReferenceRunner execution failed");

    let compiled = compiler
        .compile(block, layout)
        .expect("CraneliftJitCompiler compilation failed");
    assert!(compiled.code_size_bytes() > 0);
    assert_eq!(compiled.guest_pc(), block.guest_pc);
    assert_eq!(compiled.block_page(), block.block_page);

    let mut ctx_jit = initial_ctx.to_vec();
    let mut bus_jit = initial_bus.clone();
    let out_jit = compiled
        .execute(&mut ctx_jit, layout, &mut bus_jit, max_cycles)
        .expect("CompiledNativeBlock execution failed");

    assert_eq!(out_jit, out_ref, "JitExecOutcome mismatch");
    assert_eq!(ctx_jit, ctx_ref, "Context buffer byte mismatch");
    assert_eq!(bus_jit, bus_ref, "Memory bus state/trace mismatch");

    (out_jit, ctx_jit, bus_jit)
}

#[test]
fn host_architecture_supported() {
    assert!(is_native_jit_supported());
    assert!(matches!(host_architecture_name(), "aarch64" | "x86_64"));
}

#[test]
fn parity_ctx_loads_stores_aligned_and_unaligned() {
    let mut compiler = CraneliftJitCompiler::new().unwrap();
    let mut init_ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    // Fill offsets 0..64 with deterministic bytes covering sign bits.
    for (i, byte) in init_ctx[..64].iter_mut().enumerate() {
        *byte = (i as u8).wrapping_mul(37).wrapping_add(0x75);
    }
    init_ctx[1] = 0x80; // negative i8
    init_ctx[2] = 0x7F; // positive i8
    init_ctx[3] = 0xFF;
    init_ctx[4] = 0x80; // unaligned i16 at offset 3 = 0x80FF (negative)
    init_ctx[5] = 0x34;
    init_ctx[6] = 0x12; // unaligned i16 at offset 5 = 0x1234 (positive)

    let mut blk = JitIrBlock::new(0x1000);
    // Test all 6 LoadCtx variants + all 4 StoreCtx variants at both aligned and unaligned offsets
    blk.push(JitOp::LoadCtx8U {
        dst: VReg(0),
        offset: 1,
    });
    blk.push(JitOp::LoadCtx8S {
        dst: VReg(1),
        offset: 1,
    });
    blk.push(JitOp::LoadCtx8S {
        dst: VReg(2),
        offset: 2,
    });
    blk.push(JitOp::LoadCtx16U {
        dst: VReg(3),
        offset: 3,
    });
    blk.push(JitOp::LoadCtx16S {
        dst: VReg(4),
        offset: 3,
    });
    blk.push(JitOp::LoadCtx16S {
        dst: VReg(5),
        offset: 5,
    });
    blk.push(JitOp::LoadCtx32 {
        dst: VReg(6),
        offset: 7, // intentionally unaligned!
    });
    blk.push(JitOp::LoadCtx64 {
        dst: VReg(7),
        offset: 11, // intentionally unaligned!
    });
    // Store results back into 64..144 (aligned & unaligned)
    blk.push(JitOp::StoreCtx32 {
        offset: 64,
        src: VReg(0),
    });
    blk.push(JitOp::StoreCtx32 {
        offset: 68,
        src: VReg(1),
    });
    blk.push(JitOp::StoreCtx32 {
        offset: 72,
        src: VReg(2),
    });
    blk.push(JitOp::StoreCtx32 {
        offset: 76,
        src: VReg(3),
    });
    blk.push(JitOp::StoreCtx32 {
        offset: 80,
        src: VReg(4),
    });
    blk.push(JitOp::StoreCtx32 {
        offset: 84,
        src: VReg(5),
    });
    blk.push(JitOp::StoreCtx32 {
        offset: 89, // unaligned store32
        src: VReg(6),
    });
    blk.push(JitOp::StoreCtx64 {
        offset: 97, // unaligned store64
        src: VReg(7),
    });
    blk.push(JitOp::StoreCtx8 {
        offset: 110,
        src: VReg(6),
    });
    blk.push(JitOp::StoreCtx16 {
        offset: 113, // unaligned store16
        src: VReg(6),
    });
    // Also verify default zero-initialization of untouched VRegs (v32[15], v64[15])
    blk.push(JitOp::StoreCtx32 {
        offset: 120,
        src: VReg(15),
    });
    blk.push(JitOp::StoreCtx64 {
        offset: 128,
        src: VReg(15),
    });
    blk.push(JitOp::AddCycles(10));
    blk.push(JitOp::Exit { next_pc: 0x1040 });

    let (out, ctx, _) = assert_ir_parity(
        &mut compiler,
        &blk,
        &TEST_LAYOUT,
        &init_ctx,
        &SparseTestBus::default(),
        100,
    );
    assert_eq!(out.cycles, 10);
    assert_eq!(out.next_pc, 0x1040);
    assert_eq!(read_u32(&ctx, 64), 0x80);
    assert_eq!(read_u32(&ctx, 68), 0xFFFF_FF80);
    assert_eq!(read_u32(&ctx, 72), 0x7F);
    assert_eq!(read_u32(&ctx, 76), 0x80FF);
    assert_eq!(read_u32(&ctx, 80), 0xFFFF_80FF);
    assert_eq!(read_u32(&ctx, 84), 0x1234);
    assert_eq!(read_u32(&ctx, 120), 0);
    assert_eq!(read_u64(&ctx, 128), 0);
}

#[test]
fn parity_all_32bit_alu_div_rem_shifts_bitops_compares_select() {
    let mut compiler = CraneliftJitCompiler::new().unwrap();
    let pairs: &[(u32, u32)] = &[
        (0, 0),
        (0, 1),
        (1, 0),
        (42, 7),
        (u32::MAX, 1),
        (u32::MAX, u32::MAX),
        (i32::MIN as u32, u32::MAX), // INT_MIN / -1 and INT_MIN % -1!
        (i32::MIN as u32, 0),
        (i32::MIN as u32, 2),
        (i32::MAX as u32, i32::MIN as u32),
        (0x8000_0001, 31),
        (0x8000_0001, 32), // shift masking >= 32!
        (0x8000_0001, 33),
        (0x8000_0001, 63),
        (0xDEAD_BEEF, 0x1234_5678),
        (0x0000_0080, 0x0000_8000),
        (0x0000_007F, 0x0000_7FFF),
        (0xA5A5_5A5A, 0x0100),
    ];

    for &(a, b) in pairs {
        let mut blk = JitIrBlock::new(0x2000);
        blk.push(JitOp::Const32 {
            dst: VReg(0),
            value: a,
        });
        blk.push(JitOp::Const32 {
            dst: VReg(1),
            value: b,
        });
        blk.push(JitOp::Mov32 {
            dst: VReg(2),
            src: VReg(0),
        });

        let ops: &[(JitOp, u32)] = &[
            (
                JitOp::Add32 {
                    dst: VReg(3),
                    lhs: VReg(2),
                    rhs: VReg(1),
                },
                0,
            ),
            (
                JitOp::Sub32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                4,
            ),
            (
                JitOp::Mul32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                8,
            ),
            (
                JitOp::DivU32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                12,
            ),
            (
                JitOp::DivS32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                16,
            ),
            (
                JitOp::RemU32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                20,
            ),
            (
                JitOp::RemS32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                24,
            ),
            (
                JitOp::And32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                28,
            ),
            (
                JitOp::Or32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                32,
            ),
            (
                JitOp::Xor32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                36,
            ),
            (
                JitOp::Shl32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                40,
            ),
            (
                JitOp::ShrU32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                44,
            ),
            (
                JitOp::ShrS32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                48,
            ),
            (
                JitOp::Rotl32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                52,
            ),
            (
                JitOp::Rotr32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                56,
            ),
            (
                JitOp::Clz32 {
                    dst: VReg(3),
                    src: VReg(0),
                },
                60,
            ),
            (
                JitOp::Ctz32 {
                    dst: VReg(3),
                    src: VReg(0),
                },
                64,
            ),
            (
                JitOp::Popcnt32 {
                    dst: VReg(3),
                    src: VReg(0),
                },
                68,
            ),
            (
                JitOp::Eq32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                72,
            ),
            (
                JitOp::Ne32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                76,
            ),
            (
                JitOp::LtU32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                80,
            ),
            (
                JitOp::LtS32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                84,
            ),
            (
                JitOp::GtU32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                88,
            ),
            (
                JitOp::GtS32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                92,
            ),
            (
                JitOp::LeU32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                96,
            ),
            (
                JitOp::LeS32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                100,
            ),
            (
                JitOp::GeU32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                104,
            ),
            (
                JitOp::GeS32 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                108,
            ),
            (
                JitOp::Select32 {
                    dst: VReg(3),
                    cond: VReg(1),
                    if_true: VReg(0),
                    if_false: VReg(1),
                },
                112,
            ),
            (
                JitOp::SignExt8To32 {
                    dst: VReg(3),
                    src: VReg(0),
                },
                116,
            ),
            (
                JitOp::SignExt16To32 {
                    dst: VReg(3),
                    src: VReg(0),
                },
                120,
            ),
        ];

        for &(op, off) in ops {
            blk.push(op);
            blk.push(JitOp::StoreCtx32 {
                offset: off,
                src: VReg(3),
            });
        }
        blk.push(JitOp::AddCycles(31));
        blk.push(JitOp::Exit { next_pc: 0x2080 });

        assert_ir_parity(
            &mut compiler,
            &blk,
            &TEST_LAYOUT,
            &vec![0u8; TEST_LAYOUT.ctx_size],
            &SparseTestBus::default(),
            100,
        );
    }
}

#[test]
fn parity_all_64bit_alu_div_rem_shifts_conversions_compares() {
    let mut compiler = CraneliftJitCompiler::new().unwrap();
    let pairs: &[(u64, u64)] = &[
        (0, 0),
        (0, 1),
        (1, 0),
        (u64::MAX, 1),
        (u64::MAX, u64::MAX),
        (i64::MIN as u64, u64::MAX), // i64::MIN / -1 and i64::MIN % -1!
        (i64::MIN as u64, 0),
        (i64::MIN as u64, 3),
        (i64::MAX as u64, i64::MIN as u64),
        (0xFEDC_BA98_7654_3210, 63),
        (0xFEDC_BA98_7654_3210, 64), // shift masking >= 64!
        (0xFEDC_BA98_7654_3210, 65),
        (0x8000_0000_8000_0001, 0x0000_0001_FFFF_FFFF),
    ];

    for &(a, b) in pairs {
        let mut blk = JitIrBlock::new(0x3000);
        blk.push(JitOp::Const64 {
            dst: VReg(0),
            value: a,
        });
        blk.push(JitOp::Const64 {
            dst: VReg(1),
            value: b,
        });
        blk.push(JitOp::Mov64 {
            dst: VReg(2),
            src: VReg(0),
        });

        let ops64: &[(JitOp, u32)] = &[
            (
                JitOp::Add64 {
                    dst: VReg(3),
                    lhs: VReg(2),
                    rhs: VReg(1),
                },
                0,
            ),
            (
                JitOp::Sub64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                8,
            ),
            (
                JitOp::Mul64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                16,
            ),
            (
                JitOp::DivU64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                24,
            ),
            (
                JitOp::DivS64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                32,
            ),
            (
                JitOp::RemU64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                40,
            ),
            (
                JitOp::RemS64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                48,
            ),
            (
                JitOp::And64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                56,
            ),
            (
                JitOp::Or64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                64,
            ),
            (
                JitOp::Xor64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                72,
            ),
            (
                JitOp::Shl64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                80,
            ),
            (
                JitOp::ShrU64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                88,
            ),
            (
                JitOp::ShrS64 {
                    dst: VReg(3),
                    lhs: VReg(0),
                    rhs: VReg(1),
                },
                96,
            ),
        ];

        for &(op, off) in ops64 {
            blk.push(op);
            blk.push(JitOp::StoreCtx64 {
                offset: off,
                src: VReg(3),
            });
        }

        // Conversions + 64-bit comparisons
        blk.push(JitOp::Wrap64To32 {
            dst: VReg(4),
            src: VReg(0),
        });
        blk.push(JitOp::StoreCtx32 {
            offset: 104,
            src: VReg(4),
        });
        blk.push(JitOp::ExtendU32To64 {
            dst: VReg(5),
            src: VReg(4),
        });
        blk.push(JitOp::StoreCtx64 {
            offset: 112,
            src: VReg(5),
        });
        blk.push(JitOp::ExtendS32To64 {
            dst: VReg(6),
            src: VReg(4),
        });
        blk.push(JitOp::StoreCtx64 {
            offset: 120,
            src: VReg(6),
        });

        blk.push(JitOp::Eq64 {
            dst: VReg(7),
            lhs: VReg(0),
            rhs: VReg(1),
        });
        blk.push(JitOp::StoreCtx32 {
            offset: 128,
            src: VReg(7),
        });
        blk.push(JitOp::Ne64 {
            dst: VReg(7),
            lhs: VReg(0),
            rhs: VReg(1),
        });
        blk.push(JitOp::StoreCtx32 {
            offset: 132,
            src: VReg(7),
        });
        blk.push(JitOp::LtU64 {
            dst: VReg(7),
            lhs: VReg(0),
            rhs: VReg(1),
        });
        blk.push(JitOp::StoreCtx32 {
            offset: 136,
            src: VReg(7),
        });
        blk.push(JitOp::LtS64 {
            dst: VReg(7),
            lhs: VReg(0),
            rhs: VReg(1),
        });
        blk.push(JitOp::StoreCtx32 {
            offset: 140,
            src: VReg(7),
        });

        blk.push(JitOp::AddCycles(20));
        blk.push(JitOp::Exit { next_pc: 0x3050 });

        assert_ir_parity(
            &mut compiler,
            &blk,
            &TEST_LAYOUT,
            &vec![0u8; TEST_LAYOUT.ctx_size],
            &SparseTestBus::default(),
            100,
        );
    }
}

#[test]
fn parity_guest_memory_reads_writes_and_store_span_saturation() {
    let mut compiler = CraneliftJitCompiler::new().unwrap();
    let mut init_bus = SparseTestBus::default();
    init_bus.write_bytes(0x4000, &[0xAB, 0xCD, 0xEF, 0x12, 0x34, 0x56, 0x78, 0x9A]);

    let mut blk = JitIrBlock::new(0x5000);
    // Read 8/16/32
    blk.push(JitOp::Const32 {
        dst: VReg(0),
        value: 0x4000,
    });
    blk.push(JitOp::GuestRead8 {
        dst: VReg(1),
        addr: VReg(0),
    });
    blk.push(JitOp::Const32 {
        dst: VReg(2),
        value: 0x4002,
    });
    blk.push(JitOp::GuestRead16 {
        dst: VReg(3),
        addr: VReg(2),
    });
    blk.push(JitOp::Const32 {
        dst: VReg(4),
        value: 0x4004,
    });
    blk.push(JitOp::GuestRead32 {
        dst: VReg(5),
        addr: VReg(4),
    });
    blk.push(JitOp::StoreCtx32 {
        offset: 0,
        src: VReg(1),
    });
    blk.push(JitOp::StoreCtx32 {
        offset: 4,
        src: VReg(3),
    });
    blk.push(JitOp::StoreCtx32 {
        offset: 8,
        src: VReg(5),
    });

    // Out-of-order writes to test min/max span expansion (high -> low -> middle -> saturate u32::MAX)
    blk.push(JitOp::Const32 {
        dst: VReg(6),
        value: 0x8020,
    });
    blk.push(JitOp::GuestWrite16 {
        addr: VReg(6),
        val: VReg(3),
    });
    blk.push(JitOp::Const32 {
        dst: VReg(7),
        value: 0x7004,
    });
    blk.push(JitOp::GuestWrite8 {
        addr: VReg(7),
        val: VReg(1),
    });
    blk.push(JitOp::Const32 {
        dst: VReg(8),
        value: 0xFFFF_FFFE,
    });
    blk.push(JitOp::GuestWrite32 {
        addr: VReg(8),
        val: VReg(5),
    });
    blk.push(JitOp::AddCycles(12));
    blk.push(JitOp::Exit { next_pc: 0x5040 });

    let (out, ctx, _) = assert_ir_parity(
        &mut compiler,
        &blk,
        &TEST_LAYOUT,
        &vec![0u8; TEST_LAYOUT.ctx_size],
        &init_bus,
        100,
    );
    assert!(out.wrote_memory);
    assert_eq!(out.write_min, 0x7004);
    assert_eq!(out.write_max, u32::MAX);
    assert_eq!(read_u32(&ctx, 0), 0xAB);
    assert_eq!(read_u32(&ctx, 4), 0x12EF);
    assert_eq!(read_u32(&ctx, 8), 0x9A78_5634);
}

#[test]
fn parity_control_flow_exits_bailout_fallthrough_and_zero_budget() {
    let mut compiler = CraneliftJitCompiler::new().unwrap();

    // 1. ExitIfZero taken vs not-taken, ExitIfNonZero taken vs not-taken, ExitIndirect
    for &(c0, c1, target) in &[
        (0u32, 0u32, 0x9000u32),
        (1u32, 0u32, 0x9004u32),
        (1u32, 7u32, 0x9008u32),
        (0u32, 9u32, 0x900Cu32),
    ] {
        let mut init_ctx = vec![0u8; TEST_LAYOUT.ctx_size];
        init_ctx[0..4].copy_from_slice(&c0.to_le_bytes());
        init_ctx[4..8].copy_from_slice(&c1.to_le_bytes());
        init_ctx[8..12].copy_from_slice(&target.to_le_bytes());

        let mut blk = JitIrBlock::new(0x6000);
        blk.push(JitOp::LoadCtx32 {
            dst: VReg(0),
            offset: 0,
        });
        blk.push(JitOp::LoadCtx32 {
            dst: VReg(1),
            offset: 4,
        });
        blk.push(JitOp::LoadCtx32 {
            dst: VReg(2),
            offset: 8,
        });
        blk.push(JitOp::AddCycles(3));
        blk.push(JitOp::ExitIfZero {
            cond: VReg(0),
            next_pc: 0x6100,
        });
        blk.push(JitOp::AddCycles(5));
        blk.push(JitOp::ExitIfNonZero {
            cond: VReg(1),
            next_pc: 0x6200,
        });
        blk.push(JitOp::AddCycles(7));
        blk.push(JitOp::ExitIndirect { target: VReg(2) });
        // Dead op after ExitIndirect must never run
        blk.push(JitOp::Const32 {
            dst: VReg(9),
            value: 0xDEAD,
        });
        blk.push(JitOp::StoreCtx32 {
            offset: 16,
            src: VReg(9),
        });

        assert_ir_parity(
            &mut compiler,
            &blk,
            &TEST_LAYOUT,
            &init_ctx,
            &SparseTestBus::default(),
            100,
        );
    }

    // 2. Bailout AFTER GuestWrite32 must preserve BOTH STORE_FLAG_WROTE_MEMORY and STORE_FLAG_BAILED_OUT!
    let mut blk_bail = JitIrBlock::new(0x7000);
    blk_bail.push(JitOp::Const32 {
        dst: VReg(0),
        value: 0x2000,
    });
    blk_bail.push(JitOp::Const32 {
        dst: VReg(1),
        value: 0xCAFE_BABE,
    });
    blk_bail.push(JitOp::GuestWrite32 {
        addr: VReg(0),
        val: VReg(1),
    });
    blk_bail.push(JitOp::AddCycles(4));
    blk_bail.push(JitOp::Bailout {
        pc: 0x7014,
        reason: 0x0042_1337,
    });
    blk_bail.push(JitOp::AddCycles(99)); // dead

    let (out_bail, ctx_bail, _) = assert_ir_parity(
        &mut compiler,
        &blk_bail,
        &TEST_LAYOUT,
        &vec![0u8; TEST_LAYOUT.ctx_size],
        &SparseTestBus::default(),
        100,
    );
    assert!(out_bail.bailed_out);
    assert_eq!(out_bail.bailout_reason, 0x0042_1337);
    assert_eq!(out_bail.next_pc, 0x7014);
    assert_eq!(out_bail.cycles, 4);
    assert!(out_bail.wrote_memory);
    assert_eq!(out_bail.write_min, 0x2000);
    assert_eq!(out_bail.write_max, 0x2003);
    assert_eq!(
        read_u32(&ctx_bail, TEST_LAYOUT.store_flag_off),
        STORE_FLAG_WROTE_MEMORY | STORE_FLAG_BAILED_OUT
    );

    // 3. Fallthrough block without Exit leaves ctx[pc_off] untouched
    let mut init_ft = vec![0u8; TEST_LAYOUT.ctx_size];
    init_ft[TEST_LAYOUT.pc_off as usize..TEST_LAYOUT.pc_off as usize + 4]
        .copy_from_slice(&0x8888_0000u32.to_le_bytes());
    let mut blk_ft = JitIrBlock::new(0x8000);
    blk_ft.push(JitOp::Const32 {
        dst: VReg(0),
        value: 77,
    });
    blk_ft.push(JitOp::StoreCtx32 {
        offset: 0,
        src: VReg(0),
    });
    blk_ft.push(JitOp::AddCycles(2));

    let (out_ft, ctx_ft, _) = assert_ir_parity(
        &mut compiler,
        &blk_ft,
        &TEST_LAYOUT,
        &init_ft,
        &SparseTestBus::default(),
        100,
    );
    assert_eq!(out_ft.next_pc, 0x8888_0000);
    assert_eq!(out_ft.cycles, 2);
    assert_eq!(read_u32(&ctx_ft, 0), 77);

    // 4. max_cycles == 0 executes zero side effects on ctx or bus!
    let (out_zero, ctx_zero, bus_zero) = assert_ir_parity(
        &mut compiler,
        &blk_bail,
        &TEST_LAYOUT,
        &init_ft,
        &SparseTestBus::default(),
        0,
    );
    assert_eq!(out_zero.cycles, 0);
    assert!(!out_zero.wrote_memory);
    assert!(!out_zero.bailed_out);
    assert_eq!(out_zero.next_pc, 0x8888_0000);
    assert!(bus_zero.ops.is_empty());
    assert_eq!(read_u32(&ctx_zero, TEST_LAYOUT.block_page_off), 0x7000);
}

#[test]
fn cache_hot_promotion_smc_4kib_invalidation_and_eviction() {
    let mut cache = NativeBlockCodeCache::with_hot_threshold(3).unwrap();
    let mut ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut bus = SparseTestBus::default();

    let pc_page_a = 0x0880_1000u32;
    let pc_page_b = 0x0880_2000u32;

    let make_add_block = |pc: u32, delta: u32| {
        let mut b = JitIrBlock::new(pc);
        b.guest_cycles = 4;
        b.guest_insns = 4;
        b.push(JitOp::LoadCtx32 {
            dst: VReg(0),
            offset: 0,
        });
        b.push(JitOp::Const32 {
            dst: VReg(1),
            value: delta,
        });
        b.push(JitOp::Add32 {
            dst: VReg(0),
            lhs: VReg(0),
            rhs: VReg(1),
        });
        b.push(JitOp::StoreCtx32 {
            offset: 0,
            src: VReg(0),
        });
        b.push(JitOp::AddCycles(4));
        b.push(JitOp::Exit { next_pc: pc + 16 });
        b
    };

    // Cold -> Cold -> PromoteNeeded -> CompiledHit
    assert_eq!(
        cache.probe_and_count(pc_page_a),
        NativeCacheProbe::Cold { exec_count: 1 }
    );
    assert_eq!(
        cache.probe_and_count(pc_page_a),
        NativeCacheProbe::Cold { exec_count: 2 }
    );
    assert_eq!(
        cache.probe_and_count(pc_page_a),
        NativeCacheProbe::PromoteNeeded
    );

    let slot_a = cache
        .compile_and_insert(&make_add_block(pc_page_a, 10), &TEST_LAYOUT)
        .unwrap();
    assert_eq!(
        cache.probe_and_count(pc_page_a),
        NativeCacheProbe::CompiledHit(slot_a)
    );

    // Compile a second block on page B
    let _ = cache
        .compile_and_insert(&make_add_block(pc_page_b, 100), &TEST_LAYOUT)
        .unwrap();
    assert!(cache.contains(pc_page_a));
    assert!(cache.contains(pc_page_b));
    assert_eq!(cache.compiled_live_count(), 2);

    // Execute block A -> ctx[0] == 10
    let out = cache
        .execute_cached(pc_page_a, &mut ctx, &TEST_LAYOUT, &mut bus, 10)
        .unwrap()
        .unwrap();
    assert_eq!(out.cycles, 4);
    assert_eq!(read_u32(&ctx, 0), 10);

    // SMC: invalidate page A only -> page B MUST remain live!
    cache.invalidate_page(pc_page_a + 0x123);
    assert!(!cache.contains(pc_page_a));
    assert!(cache.contains(pc_page_b));
    assert_eq!(cache.compiled_live_count(), 1);
    assert_eq!(cache.stats().smc_invalidations, 1);

    // Invalidating an empty page must be a no-op (no counter bump)
    cache.invalidate_page(0x0880_9000);
    assert_eq!(cache.stats().smc_invalidations, 1);

    // Execute self-modifying block that writes to page B -> automatically invalidates page B!
    let mut smc_blk = JitIrBlock::new(0x0880_3000);
    smc_blk.push(JitOp::Const32 {
        dst: VReg(0),
        value: pc_page_b + 0x40,
    });
    smc_blk.push(JitOp::Const32 {
        dst: VReg(1),
        value: 0x1234_5678,
    });
    smc_blk.push(JitOp::GuestWrite32 {
        addr: VReg(0),
        val: VReg(1),
    });
    smc_blk.push(JitOp::AddCycles(2));
    smc_blk.push(JitOp::Exit {
        next_pc: 0x0880_3010,
    });
    cache.compile_and_insert(&smc_blk, &TEST_LAYOUT).unwrap();
    let smc_out = cache
        .execute_cached(0x0880_3000, &mut ctx, &TEST_LAYOUT, &mut bus, 10)
        .unwrap()
        .unwrap();
    assert!(smc_out.wrote_memory);
    assert!(!cache.contains(pc_page_b));
    assert!(cache.contains(0x0880_3000));

    // Direct-mapped slot collision / eviction: find two PCs with the same slot index
    let target_slot = NativeBlockCodeCache::slot_index(0x0880_3000);
    let mut colliding_pc = 0x0881_0000u32;
    while NativeBlockCodeCache::slot_index(colliding_pc) != target_slot {
        colliding_pc = colliding_pc.wrapping_add(4);
    }
    cache
        .compile_and_insert(&make_add_block(colliding_pc, 7), &TEST_LAYOUT)
        .unwrap();
    assert!(!cache.contains(0x0880_3000));
    assert!(cache.contains(colliding_pc));
    assert_eq!(cache.compiled_live_count(), 1);

    // invalidate_all clears all blocks and reclaims arena cleanly
    cache.invalidate_all();
    assert!(!cache.contains(colliding_pc));
    assert_eq!(cache.compiled_live_count(), 0);
    assert_eq!(cache.stats().arena_resets, 1);

    // Still works cleanly after arena reset via `execute_or_promote`
    let mut promoted_called = 0u32;
    let pc_fresh = 0x0880_4000;
    for _ in 0..2 {
        let r = cache
            .execute_or_promote(pc_fresh, &mut ctx, &TEST_LAYOUT, &mut bus, 10, || {
                promoted_called += 1;
                Some(make_add_block(pc_fresh, 5))
            })
            .unwrap();
        assert!(r.is_none());
    }
    assert_eq!(promoted_called, 0);
    let r = cache
        .execute_or_promote(pc_fresh, &mut ctx, &TEST_LAYOUT, &mut bus, 10, || {
            promoted_called += 1;
            Some(make_add_block(pc_fresh, 5))
        })
        .unwrap();
    assert_eq!(promoted_called, 1);
    assert_eq!(r.unwrap().cycles, 4);
    assert_eq!(read_u32(&ctx, 0), 15);
}

#[test]
fn standalone_compiled_block_outlives_compiler_and_supports_clone() {
    let compiled: CompiledNativeBlock = {
        let mut compiler = CraneliftJitCompiler::new().unwrap();
        let mut blk = JitIrBlock::new(0x1000);
        blk.push(JitOp::Const32 {
            dst: VReg(0),
            value: 0x1337_C0DE,
        });
        blk.push(JitOp::StoreCtx32 {
            offset: 0,
            src: VReg(0),
        });
        blk.push(JitOp::AddCycles(1));
        blk.push(JitOp::Exit { next_pc: 0x1004 });
        compiler.compile(&blk, &TEST_LAYOUT).unwrap()
    };
    // `compiler` is now dropped; `compiled` and its clone MUST remain valid!
    let cloned = compiled.clone();
    drop(compiled);

    let mut ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    let mut bus = SparseTestBus::default();
    let out = cloned.execute(&mut ctx, &TEST_LAYOUT, &mut bus, 10).unwrap();
    assert_eq!(out.cycles, 1);
    assert_eq!(out.next_pc, 0x1004);
    assert_eq!(read_u32(&ctx, 0), 0x1337_C0DE);

    // Also test inserting a standalone block into `NativeBlockCodeCache`.
    let mut cache = NativeBlockCodeCache::new().unwrap();
    cache.insert_compiled(cloned);
    assert!(cache.contains(0x1000));
    let out2 = cache
        .execute_cached(0x1000, &mut ctx, &TEST_LAYOUT, &mut bus, 10)
        .unwrap()
        .unwrap();
    assert_eq!(out2.next_pc, 0x1004);
}

#[test]
fn error_handling_invalid_layout_vreg_offset_buffer_and_size() {
    let mut compiler = CraneliftJitCompiler::new().unwrap();

    // 1. Overlapping/invalid layout
    let bad_layout = JitContextLayout {
        ctx_size: 64,
        pc_off: 0,
        store_flag_off: 2, // overlaps pc_off!
        store_min_off: 8,
        store_max_off: 12,
        block_page_off: 16,
    };
    assert_eq!(
        compiler.compile(&JitIrBlock::new(0x1000), &bad_layout).unwrap_err(),
        NativeJitError::InvalidContextLayout
    );

    // 2. Invalid VReg >= MAX_VREGS
    let mut bad_vreg = JitIrBlock::new(0x1000);
    bad_vreg.push(JitOp::Const32 {
        dst: VReg(MAX_VREGS),
        value: 1,
    });
    assert_eq!(
        compiler.compile(&bad_vreg, &TEST_LAYOUT).unwrap_err(),
        NativeJitError::InvalidVReg(MAX_VREGS)
    );

    // 3. Context offset out of bounds
    let mut bad_off = JitIrBlock::new(0x1000);
    bad_off.push(JitOp::LoadCtx64 {
        dst: VReg(0),
        offset: (TEST_LAYOUT.ctx_size as u32) - 4,
    });
    assert_eq!(
        compiler.compile(&bad_off, &TEST_LAYOUT).unwrap_err(),
        NativeJitError::CtxOffsetOutOfBounds {
            offset: (TEST_LAYOUT.ctx_size as u32) - 4,
            width: 8,
            ctx_size: TEST_LAYOUT.ctx_size,
        }
    );

    // 4. Block too large
    let mut huge = JitIrBlock::new(0x1000);
    huge.ops = vec![JitOp::AddCycles(1); MAX_IR_OPS + 1];
    assert_eq!(
        compiler.compile(&huge, &TEST_LAYOUT).unwrap_err(),
        NativeJitError::BlockTooLarge {
            op_count: MAX_IR_OPS + 1,
            max_ops: MAX_IR_OPS,
        }
    );

    // 5. ContextBufferTooSmall and LayoutMismatch at execute time
    let compiled = compiler
        .compile(&JitIrBlock::new(0x1000), &TEST_LAYOUT)
        .unwrap();
    let mut tiny_ctx = vec![0u8; 32];
    let mut bus = SparseTestBus::default();
    assert_eq!(
        compiled
            .execute(&mut tiny_ctx, &TEST_LAYOUT, &mut bus, 10)
            .unwrap_err(),
        NativeJitError::ContextBufferTooSmall {
            actual: 32,
            required: TEST_LAYOUT.ctx_size,
        }
    );

    let other_layout = JitContextLayout {
        ctx_size: 128,
        pc_off: 0,
        store_flag_off: 4,
        store_min_off: 8,
        store_max_off: 12,
        block_page_off: 16,
    };
    let mut full_ctx = vec![0u8; TEST_LAYOUT.ctx_size];
    assert_eq!(
        compiled
            .execute(&mut full_ctx, &other_layout, &mut bus, 10)
            .unwrap_err(),
        NativeJitError::LayoutMismatch {
            expected: TEST_LAYOUT,
            actual: other_layout,
        }
    );

    // 6. Range invalidation spanning > 16 pages escalates cleanly to invalidate_all
    let mut cache = NativeBlockCodeCache::new().unwrap();
    cache
        .compile_and_insert(&JitIrBlock::new(0x1000), &TEST_LAYOUT)
        .unwrap();
    cache
        .compile_and_insert(&JitIrBlock::new(0x9_0000), &TEST_LAYOUT)
        .unwrap();
    cache.invalidate_range(0x1000 & PAGE_MASK, 0x1000 + PAGE_SIZE * 20);
    assert!(!cache.contains(0x1000));
    assert!(!cache.contains(0x9_0000));
}
