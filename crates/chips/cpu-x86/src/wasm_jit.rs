// SPDX-License-Identifier: MIT
//! Stage 2 dynamic WebAssembly 1.0 JIT executor (`WasmJitExecutor`) for [`crate::CpuX86`],
//! backed by shared [`wasmulator_jit_wasm::BlockCodeCache`] and
//! [`wasmulator_jit_wasm::EmbeddedWasmRunner`].
//!
//! Executes cold blocks via Stage 1 [`DecodedBlockCache`] and promotes hot
//! integer/branch basic blocks to compiled WebAssembly 1.0 MVP bytecode while
//! preserving 100% bit-exact parity (registers, flags, EIP, memory, and exact
//! cycle counts) with [`crate::InterpreterExecutor`] and [`DecodedBlockCache`].

use alloc::boxed::Box;
use alloc::vec;

use wasmulator_jit_wasm::{
    BlockCodeCache, CacheProbe, EmbeddedWasmRunner, JitContextLayout, JitIrBlock, JitMemoryBus,
    JitOp, JitStats, VReg, CACHE_SLOTS, DEFAULT_HOT_THRESHOLD,
};

use crate::bus::X86Bus;
use crate::cache::{BlockExecutor, DecodedBlockCache};
use crate::decode::DecodedInsn;
use crate::ir::{BlockKey, DecodedBlock};
use crate::jit_lower::{ctx_off, lower_single_insn, JitIrOp, JitWidth};
use crate::state::{eflags, seg, X86State};

/// Linear-memory ABI layout shared between [`X86JitContext`] and `wasmulator-jit-wasm`.
pub const X86_JIT_LAYOUT: JitContextLayout = JitContextLayout {
    ctx_size: ctx_off::SIZE,
    pc_off: ctx_off::EIP,
    store_flag_off: ctx_off::STORE_FLAG,
    store_min_off: ctx_off::STORE_MIN,
    store_max_off: ctx_off::STORE_MAX,
    block_page_off: ctx_off::BLOCK_PAGE,
};

// Virtual register allocation for x86 -> jit-wasm lowering (16 i32/i64 VRegs).
const R_A: VReg = VReg(0);
const R_B: VReg = VReg(1);
const R_RES: VReg = VReg(2);
const R_FL: VReg = VReg(3);
const R_T0: VReg = VReg(4);
const R_T1: VReg = VReg(5);
const R_T2: VReg = VReg(6);
const R_T3: VReg = VReg(7);
const R_T4: VReg = VReg(8);
const R_T5: VReg = VReg(9);
const R_T6: VReg = VReg(10);

/// Static-dispatch adapter bridging [`X86Bus`] to [`JitMemoryBus`].
struct X86JitBusAdapter<'a, B: X86Bus>(&'a mut B);

impl<B: X86Bus> JitMemoryBus for X86JitBusAdapter<'_, B> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.0.read8(addr)
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        self.0.read16(addr)
    }

    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        self.0.read32(addr)
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        self.0.write8(addr, val);
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        self.0.write16(addr, val);
    }

    #[inline]
    fn write32(&mut self, addr: u32, val: u32) {
        self.0.write32(addr, val);
    }
}

/// Per-slot metadata ensuring exact cycle-budget and virtual-EIP match before
/// invoking a cached Stage 2 WebAssembly block.
#[derive(Copy, Clone, Debug, Default)]
struct JitSlotMeta {
    valid: bool,
    phys_pc: u32,
    start_eip: u32,
    mode_key: u32,
    /// Minimum remaining cycle budget strictly required so every instruction in
    /// the compiled block would also execute in [`crate::InterpreterExecutor`].
    min_budget_required: u32,
}

/// Result of lowering a Stage 1 [`DecodedBlock`] to a `jit-wasm` [`JitIrBlock`].
struct LoweredWasmBlock {
    ir: JitIrBlock,
    min_budget_required: u32,
}

/// Emits a read of x86 GPR `reg` at `width` into virtual register `dst`.
fn emit_load_gpr(ir: &mut JitIrBlock, dst: VReg, reg_idx: u8, width: JitWidth) {
    match width {
        JitWidth::U8 => {
            let off = if reg_idx < 4 {
                ctx_off::GPR_BASE + u32::from(reg_idx) * 4
            } else {
                ctx_off::GPR_BASE + u32::from(reg_idx - 4) * 4 + 1
            };
            ir.push(JitOp::LoadCtx8U { dst, offset: off });
        }
        JitWidth::U16 => {
            ir.push(JitOp::LoadCtx16U {
                dst,
                offset: ctx_off::GPR_BASE + u32::from(reg_idx & 7) * 4,
            });
        }
        JitWidth::U32 => {
            ir.push(JitOp::LoadCtx32 {
                dst,
                offset: ctx_off::GPR_BASE + u32::from(reg_idx & 7) * 4,
            });
        }
    }
}

/// Emits a write of virtual register `src` into x86 GPR `reg` at `width`.
fn emit_store_gpr(ir: &mut JitIrBlock, reg_idx: u8, width: JitWidth, src: VReg) {
    match width {
        JitWidth::U8 => {
            let off = if reg_idx < 4 {
                ctx_off::GPR_BASE + u32::from(reg_idx) * 4
            } else {
                ctx_off::GPR_BASE + u32::from(reg_idx - 4) * 4 + 1
            };
            ir.push(JitOp::StoreCtx8 { offset: off, src });
        }
        JitWidth::U16 => {
            ir.push(JitOp::StoreCtx16 {
                offset: ctx_off::GPR_BASE + u32::from(reg_idx & 7) * 4,
                src,
            });
        }
        JitWidth::U32 => {
            ir.push(JitOp::StoreCtx32 {
                offset: ctx_off::GPR_BASE + u32::from(reg_idx & 7) * 4,
                src,
            });
        }
    }
}

/// Computes `SF | ZF | PF` for `R_RES` (already masked to `width`) into `R_T0`.
fn emit_szp(ir: &mut JitIrBlock, width: JitWidth) {
    // SF (bit 7 = 0x80)
    match width {
        JitWidth::U8 => {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0x80,
            });
            ir.push(JitOp::And32 {
                dst: R_T0,
                lhs: R_RES,
                rhs: R_T1,
            });
        }
        JitWidth::U16 => {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 8,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T0,
                lhs: R_RES,
                rhs: R_T1,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0x80,
            });
            ir.push(JitOp::And32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T1,
            });
        }
        JitWidth::U32 => {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 24,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T0,
                lhs: R_RES,
                rhs: R_T1,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0x80,
            });
            ir.push(JitOp::And32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T1,
            });
        }
    }

    // ZF (bit 6 = 0x40)
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 0,
    });
    ir.push(JitOp::Eq32 {
        dst: R_T2,
        lhs: R_RES,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 6,
    });
    ir.push(JitOp::Shl32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });

    // PF (bit 2 = 0x04): even parity of low 8 bits
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 0xFF,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_RES,
        rhs: R_T1,
    });
    ir.push(JitOp::Popcnt32 {
        dst: R_T2,
        src: R_T2,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 1,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 2,
    });
    ir.push(JitOp::Shl32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });
}

/// Replaces arithmetic flags (`ARITH_MASK`) in `R_FL` with `R_T0`.
fn emit_replace_arith(ir: &mut JitIrBlock) {
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: !eflags::ARITH_MASK,
    });
    ir.push(JitOp::And32 {
        dst: R_FL,
        lhs: R_FL,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_FL,
        lhs: R_FL,
        rhs: R_T0,
    });
}

/// Emits x86 `ADD`/`ADC` on `R_A` and `R_B` at `width`, writing masked result to `R_RES`
/// and updating `R_FL` (optionally preserving `CF` for `INC`).
fn emit_add_flags(ir: &mut JitIrBlock, width: JitWidth, with_carry: bool, preserve_cf: bool) {
    if preserve_cf {
        ir.push(JitOp::Const32 {
            dst: R_T1,
            value: eflags::CF,
        });
        ir.push(JitOp::And32 {
            dst: R_T6,
            lhs: R_FL,
            rhs: R_T1,
        });
    }

    let (sign_shift, cf_reg) = match width {
        JitWidth::U8 => {
            ir.push(JitOp::Add32 {
                dst: R_T5,
                lhs: R_A,
                rhs: R_B,
            });
            if with_carry {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::Add32 {
                    dst: R_T5,
                    lhs: R_T5,
                    rhs: R_T4,
                });
            }
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0xFF,
            });
            ir.push(JitOp::And32 {
                dst: R_RES,
                lhs: R_T5,
                rhs: R_T1,
            });
            ir.push(JitOp::GtU32 {
                dst: R_T4,
                lhs: R_T5,
                rhs: R_T1,
            });
            (7u32, R_T4)
        }
        JitWidth::U16 => {
            ir.push(JitOp::Add32 {
                dst: R_T5,
                lhs: R_A,
                rhs: R_B,
            });
            if with_carry {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::Add32 {
                    dst: R_T5,
                    lhs: R_T5,
                    rhs: R_T4,
                });
            }
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0xFFFF,
            });
            ir.push(JitOp::And32 {
                dst: R_RES,
                lhs: R_T5,
                rhs: R_T1,
            });
            ir.push(JitOp::GtU32 {
                dst: R_T4,
                lhs: R_T5,
                rhs: R_T1,
            });
            (15u32, R_T4)
        }
        JitWidth::U32 => {
            ir.push(JitOp::ExtendU32To64 {
                dst: R_T1,
                src: R_A,
            });
            ir.push(JitOp::ExtendU32To64 {
                dst: R_T2,
                src: R_B,
            });
            ir.push(JitOp::Add64 {
                dst: R_T3,
                lhs: R_T1,
                rhs: R_T2,
            });
            if with_carry {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::ExtendU32To64 {
                    dst: R_T2,
                    src: R_T4,
                });
                ir.push(JitOp::Add64 {
                    dst: R_T3,
                    lhs: R_T3,
                    rhs: R_T2,
                });
            }
            ir.push(JitOp::Wrap64To32 {
                dst: R_RES,
                src: R_T3,
            });
            ir.push(JitOp::Const64 {
                dst: R_T2,
                value: 32,
            });
            ir.push(JitOp::ShrU64 {
                dst: R_T3,
                lhs: R_T3,
                rhs: R_T2,
            });
            ir.push(JitOp::Wrap64To32 {
                dst: R_T4,
                src: R_T3,
            });
            (31u32, R_T4)
        }
    };

    emit_szp(ir, width);

    // CF
    if preserve_cf {
        ir.push(JitOp::Or32 {
            dst: R_T0,
            lhs: R_T0,
            rhs: R_T6,
        });
    } else {
        ir.push(JitOp::Or32 {
            dst: R_T0,
            lhs: R_T0,
            rhs: cf_reg,
        });
    }

    // AF = (a ^ b ^ res) & 0x10
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_A,
        rhs: R_B,
    });
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_RES,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 0x10,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });

    // OF = ((((a ^ res) & (b ^ res)) >> sign_shift) & 1) << 11
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_A,
        rhs: R_RES,
    });
    ir.push(JitOp::Xor32 {
        dst: R_T3,
        lhs: R_B,
        rhs: R_RES,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T3,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: sign_shift,
    });
    ir.push(JitOp::ShrU32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 1,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 11,
    });
    ir.push(JitOp::Shl32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });

    emit_replace_arith(ir);
}

/// Emits x86 `SUB`/`SBB`/`CMP`/`DEC` on `R_A` and `R_B` at `width`.
fn emit_sub_flags(ir: &mut JitIrBlock, width: JitWidth, with_borrow: bool, preserve_cf: bool) {
    if preserve_cf {
        ir.push(JitOp::Const32 {
            dst: R_T1,
            value: eflags::CF,
        });
        ir.push(JitOp::And32 {
            dst: R_T6,
            lhs: R_FL,
            rhs: R_T1,
        });
    }

    let (sign_shift, cf_reg) = match width {
        JitWidth::U8 => {
            ir.push(JitOp::Sub32 {
                dst: R_T5,
                lhs: R_A,
                rhs: R_B,
            });
            if with_borrow {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::Sub32 {
                    dst: R_T5,
                    lhs: R_T5,
                    rhs: R_T4,
                });
            }
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0xFF,
            });
            ir.push(JitOp::And32 {
                dst: R_RES,
                lhs: R_T5,
                rhs: R_T1,
            });
            ir.push(JitOp::GtU32 {
                dst: R_T4,
                lhs: R_T5,
                rhs: R_T1,
            });
            (7u32, R_T4)
        }
        JitWidth::U16 => {
            ir.push(JitOp::Sub32 {
                dst: R_T5,
                lhs: R_A,
                rhs: R_B,
            });
            if with_borrow {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::Sub32 {
                    dst: R_T5,
                    lhs: R_T5,
                    rhs: R_T4,
                });
            }
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0xFFFF,
            });
            ir.push(JitOp::And32 {
                dst: R_RES,
                lhs: R_T5,
                rhs: R_T1,
            });
            ir.push(JitOp::GtU32 {
                dst: R_T4,
                lhs: R_T5,
                rhs: R_T1,
            });
            (15u32, R_T4)
        }
        JitWidth::U32 => {
            ir.push(JitOp::ExtendU32To64 {
                dst: R_T1,
                src: R_A,
            });
            ir.push(JitOp::ExtendU32To64 {
                dst: R_T2,
                src: R_B,
            });
            ir.push(JitOp::Sub64 {
                dst: R_T3,
                lhs: R_T1,
                rhs: R_T2,
            });
            if with_borrow {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::ExtendU32To64 {
                    dst: R_T2,
                    src: R_T4,
                });
                ir.push(JitOp::Sub64 {
                    dst: R_T3,
                    lhs: R_T3,
                    rhs: R_T2,
                });
            }
            ir.push(JitOp::Wrap64To32 {
                dst: R_RES,
                src: R_T3,
            });
            ir.push(JitOp::Const64 {
                dst: R_T2,
                value: 0xFFFF_FFFF,
            });
            // borrow occurred iff diff64 > 0xFFFF_FFFF (i.e. upper 32 bits != 0)
            ir.push(JitOp::Const64 {
                dst: R_T1,
                value: 32,
            });
            ir.push(JitOp::ShrU64 {
                dst: R_T3,
                lhs: R_T3,
                rhs: R_T1,
            });
            ir.push(JitOp::Wrap64To32 {
                dst: R_T4,
                src: R_T3,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0,
            });
            ir.push(JitOp::Ne32 {
                dst: R_T4,
                lhs: R_T4,
                rhs: R_T1,
            });
            (31u32, R_T4)
        }
    };

    emit_szp(ir, width);

    if preserve_cf {
        ir.push(JitOp::Or32 {
            dst: R_T0,
            lhs: R_T0,
            rhs: R_T6,
        });
    } else {
        ir.push(JitOp::Or32 {
            dst: R_T0,
            lhs: R_T0,
            rhs: cf_reg,
        });
    }

    // AF = (a ^ b ^ res) & 0x10
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_A,
        rhs: R_B,
    });
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_RES,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 0x10,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });

    // OF = ((((a ^ b) & (a ^ res)) >> sign_shift) & 1) << 11
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_A,
        rhs: R_B,
    });
    ir.push(JitOp::Xor32 {
        dst: R_T3,
        lhs: R_A,
        rhs: R_RES,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T3,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: sign_shift,
    });
    ir.push(JitOp::ShrU32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 1,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 11,
    });
    ir.push(JitOp::Shl32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });

    emit_replace_arith(ir);
}

/// Emits x86 ALU op (`0=ADD, 1=OR, 2=ADC, 3=SBB, 4=AND, 5=SUB, 6=XOR, 7=CMP`) on `R_A`, `R_B`.
fn emit_alu_op(ir: &mut JitIrBlock, alu_op: u8, width: JitWidth) {
    match alu_op {
        0 => emit_add_flags(ir, width, false, false),
        1 => {
            ir.push(JitOp::Or32 {
                dst: R_RES,
                lhs: R_A,
                rhs: R_B,
            });
            emit_szp(ir, width);
            emit_replace_arith(ir);
        }
        2 => emit_add_flags(ir, width, true, false),
        3 => emit_sub_flags(ir, width, true, false),
        4 => {
            ir.push(JitOp::And32 {
                dst: R_RES,
                lhs: R_A,
                rhs: R_B,
            });
            emit_szp(ir, width);
            emit_replace_arith(ir);
        }
        5 | 7 => emit_sub_flags(ir, width, false, false),
        _ => {
            ir.push(JitOp::Xor32 {
                dst: R_RES,
                lhs: R_A,
                rhs: R_B,
            });
            emit_szp(ir, width);
            emit_replace_arith(ir);
        }
    }
}

/// Evaluates x86 4-bit condition code `cc` (`0..=15`) from `R_FL` into `R_T0` (`0` or `1`).
fn emit_eval_cc(ir: &mut JitIrBlock, cc: u8) {
    let shift_bit = |ir: &mut JitIrBlock, dst: VReg, bit: u32| {
        if bit > 0 {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: bit,
            });
            ir.push(JitOp::ShrU32 {
                dst,
                lhs: R_FL,
                rhs: R_T1,
            });
        } else {
            ir.push(JitOp::Mov32 { dst, src: R_FL });
        }
        ir.push(JitOp::Const32 {
            dst: R_T1,
            value: 1,
        });
        ir.push(JitOp::And32 {
            dst,
            lhs: dst,
            rhs: R_T1,
        });
    };

    match cc & 0x0E {
        0x0 => shift_bit(ir, R_T0, 11), // OF
        0x2 => shift_bit(ir, R_T0, 0),  // CF
        0x4 => shift_bit(ir, R_T0, 6),  // ZF
        0x6 => {
            shift_bit(ir, R_T0, 0);
            shift_bit(ir, R_T2, 6);
            ir.push(JitOp::Or32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T2,
            });
        }
        0x8 => shift_bit(ir, R_T0, 7), // SF
        0xA => shift_bit(ir, R_T0, 2), // PF
        0xC => {
            shift_bit(ir, R_T0, 7);
            shift_bit(ir, R_T2, 11);
            ir.push(JitOp::Xor32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T2,
            });
        }
        _ => {
            shift_bit(ir, R_T0, 7);
            shift_bit(ir, R_T2, 11);
            ir.push(JitOp::Xor32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T2,
            });
            shift_bit(ir, R_T2, 6);
            ir.push(JitOp::Or32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T2,
            });
        }
    }

    if (cc & 1) != 0 {
        ir.push(JitOp::Const32 {
            dst: R_T1,
            value: 1,
        });
        ir.push(JitOp::Xor32 {
            dst: R_T0,
            lhs: R_T0,
            rhs: R_T1,
        });
    }
}

/// Lowers a single Stage 1 [`DecodedBlock`] into a `wasmulator-jit-wasm` [`JitIrBlock`]
/// covering pure-register ALU/MOV/INC/DEC/XCHG/NOP/TEST instructions plus control-flow
/// terminators (`Jcc rel8`, `JMP rel8`, `JMP rel16/32`, `LOOP rel8`).
///
/// Returns `None` if zero leading instructions can be lowered (avoiding zero-progress bailouts).
fn lower_decoded_block_to_wasm_ir(
    block: &DecodedBlock,
    start_eip: u32,
    cs_is_32: bool,
    cs_limit: u32,
    is_pm_non_v86: bool,
) -> Option<LoweredWasmBlock> {
    if block.is_empty() || block.is_idle_loop() {
        return None;
    }

    // Fast zero-allocation pre-check: if the leading instruction cannot be lowered,
    // reject immediately without allocating a `JitIrBlock` vector!
    let first = block.insns()[0];
    let first_lowerable = lower_single_insn(first).is_some()
        || (!first.is_0f()
            && matches!(first.opcode, 0x70..=0x7F | 0xA8 | 0xA9 | 0xE2 | 0xE9 | 0xEB))
        || (!first.is_0f() && matches!(first.opcode, 0x84 | 0x85) && (first.modrm >> 6) == 3);
    if !first_lowerable {
        return None;
    }

    let mut ir = JitIrBlock::new(block.key().phys_pc);
    ir.push(JitOp::LoadCtx32 {
        dst: R_FL,
        offset: ctx_off::EFLAGS,
    });

    let mut cur_eip = start_eip;
    let mut emitted_insns = 0u32;
    let mut total_prefix_cycles = 0u32;
    let mut last_op_cycles = 0u32;
    let mut terminated = false;

    for &insn in block.insns() {
        let next_eip = if cs_is_32 {
            cur_eip.wrapping_add(u32::from(insn.len))
        } else {
            cur_eip.wrapping_add(u32::from(insn.len)) & 0xFFFF
        };

        // 1. Check standard straight-line pure-register ops from `jit_lower::lower_single_insn`.
        if let Some((op, cycles)) = lower_single_insn(insn) {
            match op {
                JitIrOp::Nop { .. } => {}
                JitIrOp::MovImm {
                    dst, width, imm, ..
                } => {
                    let masked = match width {
                        JitWidth::U8 => imm & 0xFF,
                        JitWidth::U16 => imm & 0xFFFF,
                        JitWidth::U32 => imm,
                    };
                    ir.push(JitOp::Const32 {
                        dst: R_RES,
                        value: masked,
                    });
                    emit_store_gpr(&mut ir, dst, width, R_RES);
                }
                JitIrOp::MovReg {
                    dst, src, width, ..
                } => {
                    emit_load_gpr(&mut ir, R_RES, src, width);
                    emit_store_gpr(&mut ir, dst, width, R_RES);
                }
                JitIrOp::XchgReg { a, b, width, .. } => {
                    emit_load_gpr(&mut ir, R_A, a, width);
                    emit_load_gpr(&mut ir, R_B, b, width);
                    emit_store_gpr(&mut ir, a, width, R_B);
                    emit_store_gpr(&mut ir, b, width, R_A);
                }
                JitIrOp::IncDec {
                    dst, is_dec, width, ..
                } => {
                    emit_load_gpr(&mut ir, R_A, dst, width);
                    ir.push(JitOp::Const32 { dst: R_B, value: 1 });
                    if is_dec {
                        emit_sub_flags(&mut ir, width, false, true);
                    } else {
                        emit_add_flags(&mut ir, width, false, true);
                    }
                    emit_store_gpr(&mut ir, dst, width, R_RES);
                }
                JitIrOp::AluReg {
                    alu_op,
                    dst,
                    src,
                    width,
                    ..
                } => {
                    emit_load_gpr(&mut ir, R_A, dst, width);
                    emit_load_gpr(&mut ir, R_B, src, width);
                    emit_alu_op(&mut ir, alu_op, width);
                    if alu_op != 7 {
                        emit_store_gpr(&mut ir, dst, width, R_RES);
                    }
                }
                JitIrOp::AluImm {
                    alu_op,
                    dst,
                    imm,
                    width,
                    ..
                } => {
                    emit_load_gpr(&mut ir, R_A, dst, width);
                    let masked = match width {
                        JitWidth::U8 => imm & 0xFF,
                        JitWidth::U16 => imm & 0xFFFF,
                        JitWidth::U32 => imm,
                    };
                    ir.push(JitOp::Const32 {
                        dst: R_B,
                        value: masked,
                    });
                    emit_alu_op(&mut ir, alu_op, width);
                    if alu_op != 7 {
                        emit_store_gpr(&mut ir, dst, width, R_RES);
                    }
                }
                JitIrOp::AdvanceEip { .. } | JitIrOp::InterpreterBailout { .. } => unreachable!(),
            }

            let c = u32::from(cycles);
            ir.push(JitOp::AddCycles(c));
            total_prefix_cycles = total_prefix_cycles.saturating_add(c);
            last_op_cycles = c;
            emitted_insns += 1;
            cur_eip = next_eip;
            continue;
        }

        // 2. Check register-only `TEST r, r` (`0x84`/`0x85`) and `TEST AL/AX/EAX, imm` (`0xA8`/`0xA9`).
        if let Some(c) = try_emit_test_op(&mut ir, insn) {
            ir.push(JitOp::AddCycles(c));
            total_prefix_cycles = total_prefix_cycles.saturating_add(c);
            last_op_cycles = c;
            emitted_insns += 1;
            cur_eip = next_eip;
            continue;
        }

        // 3. Check branch terminators (`Jcc rel8`, `JMP rel8`, `JMP rel16/32`, `LOOP rel8`)!
        if !insn.is_0f() {
            match insn.opcode {
                0x70..=0x7F => {
                    let target = next_eip.wrapping_add(insn.imm);
                    let taken_eip = if insn.op32 { target } else { target & 0xFFFF };
                    if !is_pm_non_v86 || taken_eip <= cs_limit {
                        ir.push(JitOp::StoreCtx32 {
                            offset: ctx_off::EFLAGS,
                            src: R_FL,
                        });
                        emit_eval_cc(&mut ir, insn.opcode & 0x0F);
                        ir.push(JitOp::AddCycles(3));
                        ir.push(JitOp::ExitIfZero {
                            cond: R_T0,
                            next_pc: next_eip,
                        });
                        ir.push(JitOp::AddCycles(5));
                        ir.push(JitOp::Exit { next_pc: taken_eip });
                        total_prefix_cycles = total_prefix_cycles.saturating_add(3);
                        last_op_cycles = 3;
                        emitted_insns += 1;
                        terminated = true;
                        break;
                    }
                }
                0xE9 | 0xEB => {
                    let target = next_eip.wrapping_add(insn.imm);
                    let taken_eip = if insn.op32 { target } else { target & 0xFFFF };
                    if !is_pm_non_v86 || taken_eip <= cs_limit {
                        ir.push(JitOp::StoreCtx32 {
                            offset: ctx_off::EFLAGS,
                            src: R_FL,
                        });
                        ir.push(JitOp::AddCycles(8));
                        ir.push(JitOp::Exit { next_pc: taken_eip });
                        total_prefix_cycles = total_prefix_cycles.saturating_add(8);
                        last_op_cycles = 8;
                        emitted_insns += 1;
                        terminated = true;
                        break;
                    }
                }
                0xE2 => {
                    let target = next_eip.wrapping_add(insn.imm);
                    let taken_eip = if insn.op32 { target } else { target & 0xFFFF };
                    if !is_pm_non_v86 || taken_eip <= cs_limit {
                        ir.push(JitOp::StoreCtx32 {
                            offset: ctx_off::EFLAGS,
                            src: R_FL,
                        });
                        let cx_width = if insn.addr32 {
                            JitWidth::U32
                        } else {
                            JitWidth::U16
                        };
                        emit_load_gpr(&mut ir, R_T0, 1, cx_width);
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: 1,
                        });
                        ir.push(JitOp::Sub32 {
                            dst: R_T0,
                            lhs: R_T0,
                            rhs: R_T1,
                        });
                        if !insn.addr32 {
                            ir.push(JitOp::Const32 {
                                dst: R_T1,
                                value: 0xFFFF,
                            });
                            ir.push(JitOp::And32 {
                                dst: R_T0,
                                lhs: R_T0,
                                rhs: R_T1,
                            });
                        }
                        emit_store_gpr(&mut ir, 1, cx_width, R_T0);
                        ir.push(JitOp::AddCycles(5));
                        ir.push(JitOp::ExitIfZero {
                            cond: R_T0,
                            next_pc: next_eip,
                        });
                        ir.push(JitOp::AddCycles(6));
                        ir.push(JitOp::Exit { next_pc: taken_eip });
                        total_prefix_cycles = total_prefix_cycles.saturating_add(5);
                        last_op_cycles = 5;
                        emitted_insns += 1;
                        terminated = true;
                        break;
                    }
                }
                _ => {}
            }
        }

        // Unsupported instruction -> emit clean Bailout if we already lowered >= 1 op!
        if emitted_insns == 0 {
            return None;
        }
        ir.push(JitOp::StoreCtx32 {
            offset: ctx_off::EFLAGS,
            src: R_FL,
        });
        let reason = u32::from(insn.opcode) | (u32::from(insn.is_0f()) << 8);
        ir.push(JitOp::Bailout {
            pc: cur_eip,
            reason,
        });
        terminated = true;
        break;
    }

    if emitted_insns == 0 {
        return None;
    }

    if !terminated {
        ir.push(JitOp::StoreCtx32 {
            offset: ctx_off::EFLAGS,
            src: R_FL,
        });
        ir.push(JitOp::Exit { next_pc: cur_eip });
    }

    ir.guest_cycles = total_prefix_cycles;
    ir.guest_insns = emitted_insns;

    // Exact cycle-stopping parity condition with InterpreterExecutor:
    // Before the final instruction executes, `elapsed` must still be `< max_cycles`,
    // i.e. `remaining_budget > (total_prefix_cycles - last_op_cycles)`.
    let min_budget_required = total_prefix_cycles
        .saturating_sub(last_op_cycles)
        .saturating_add(1);

    Some(LoweredWasmBlock {
        ir,
        min_budget_required,
    })
}

fn try_emit_test_op(ir: &mut JitIrBlock, insn: DecodedInsn) -> Option<u32> {
    if insn.is_0f() {
        return None;
    }
    let width = if insn.op32 {
        JitWidth::U32
    } else {
        JitWidth::U16
    };
    let reg_f = (insn.modrm >> 3) & 7;
    let rm_f = insn.modrm & 7;
    match insn.opcode {
        0x84 if (insn.modrm >> 6) == 3 => {
            emit_load_gpr(ir, R_A, rm_f, JitWidth::U8);
            emit_load_gpr(ir, R_B, reg_f, JitWidth::U8);
            emit_alu_op(ir, 4, JitWidth::U8);
            Some(2)
        }
        0x85 if (insn.modrm >> 6) == 3 => {
            emit_load_gpr(ir, R_A, rm_f, width);
            emit_load_gpr(ir, R_B, reg_f, width);
            emit_alu_op(ir, 4, width);
            Some(2)
        }
        0xA8 => {
            emit_load_gpr(ir, R_A, 0, JitWidth::U8);
            ir.push(JitOp::Const32 {
                dst: R_B,
                value: insn.imm & 0xFF,
            });
            emit_alu_op(ir, 4, JitWidth::U8);
            Some(2)
        }
        0xA9 => {
            emit_load_gpr(ir, R_A, 0, width);
            let masked = if insn.op32 {
                insn.imm
            } else {
                insn.imm & 0xFFFF
            };
            ir.push(JitOp::Const32 {
                dst: R_B,
                value: masked,
            });
            emit_alu_op(ir, 4, width);
            Some(2)
        }
        _ => None,
    }
}

/// Stage 2 dynamic WebAssembly 1.0 JIT executor implementing [`BlockExecutor`].
///
/// Combines Stage 1 [`DecodedBlockCache`] (for cold, memory, privileged, and FPU
/// basic blocks) with Stage 2 [`BlockCodeCache<EmbeddedWasmRunner>`] (promoting
/// hot x86 basic blocks into validated WebAssembly 1.0 MVP bytecode modules with
/// O(1) 4 KiB physical page-generation SMC invalidation).
#[derive(Clone, Debug)]
pub struct WasmJitExecutor {
    stage1: DecodedBlockCache,
    jit_cache: BlockCodeCache<EmbeddedWasmRunner>,
    slot_meta: Box<[JitSlotMeta]>,
    ctx_buf: [u8; ctx_off::SIZE],
    enabled: bool,
    last_mode_key: u32,
}

impl Default for WasmJitExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl WasmJitExecutor {
    /// Creates a new [`WasmJitExecutor`] enabled with [`DEFAULT_HOT_THRESHOLD`].
    pub fn new() -> Self {
        Self::with_hot_threshold(DEFAULT_HOT_THRESHOLD)
    }

    /// Creates a new [`WasmJitExecutor`] with a custom hot-block promotion threshold.
    pub fn with_hot_threshold(hot_threshold: u32) -> Self {
        Self {
            stage1: DecodedBlockCache::new(),
            jit_cache: BlockCodeCache::with_hot_threshold(EmbeddedWasmRunner::new(), hot_threshold),
            slot_meta: vec![JitSlotMeta::default(); CACHE_SLOTS].into_boxed_slice(),
            ctx_buf: [0u8; ctx_off::SIZE],
            enabled: true,
            last_mode_key: u32::MAX,
        }
    }

    /// Returns whether Stage 2 WASM-JIT promotion/execution is currently enabled.
    #[inline]
    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    /// Enables or disables Stage 2 WASM-JIT promotion/execution (when disabled,
    /// delegates cleanly to Stage 1 [`DecodedBlockCache`]).
    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        if !self.enabled && enabled {
            self.jit_cache.invalidate_all();
        }
        self.enabled = enabled;
    }

    /// Returns accumulated Stage 2 [`JitStats`] telemetry from [`BlockCodeCache`].
    #[inline]
    pub const fn jit_stats(&self) -> JitStats {
        self.jit_cache.stats()
    }

    /// Returns Stage 1 [`DecodedBlockCache`] hit count.
    #[inline]
    pub const fn stage1_hits(&self) -> u64 {
        self.stage1.hits()
    }

    /// Returns Stage 1 [`DecodedBlockCache`] miss count.
    #[inline]
    pub const fn stage1_misses(&self) -> u64 {
        self.stage1.misses()
    }

    /// Returns the configured hot-block promotion threshold.
    #[inline]
    pub const fn hot_threshold(&self) -> u32 {
        self.jit_cache.hot_threshold()
    }

    #[inline]
    fn process_dirty_pages(&mut self, state: &X86State, block_phys_page: u32) -> bool {
        if state.dirty_overflow {
            self.invalidate_all();
            return true;
        }
        let mut self_mod = false;
        let count = usize::from(state.dirty_page_count);
        for i in 0..count {
            let p = state.dirty_pages[i];
            self.invalidate_page(p);
            if p == block_phys_page {
                self_mod = true;
            }
        }
        self_mod
    }

    /// Attempts to execute or promote a Stage 2 WASM-JIT block at `(phys_pc, start_eip)`.
    /// Returns `Some(cycles)` if Stage 2 executed the block, or `None` to fall back to Stage 1.
    #[allow(clippy::too_many_arguments)]
    fn try_execute_stage2<B: X86Bus>(
        &mut self,
        state: &mut X86State,
        bus: &mut B,
        s1_idx: usize,
        phys_pc: u32,
        start_eip: u32,
        mode_key: u32,
        rem_budget: u32,
    ) -> Option<u32> {
        if !self.enabled
            || state.inhibit_irq != 0
            || state.trap_pending
            || (state.eflags & eflags::TF) != 0
        {
            return None;
        }

        if self.last_mode_key != mode_key {
            self.jit_cache.invalidate_all();
            self.last_mode_key = mode_key;
        }

        let slot_idx = BlockCodeCache::<EmbeddedWasmRunner>::slot_index(phys_pc);
        let probe = self.jit_cache.probe_and_count(phys_pc);

        match probe {
            CacheProbe::Cold { .. } => return None,
            CacheProbe::PromoteNeeded => {
                let cs_is_32 = state.cs_is_32();
                let is_pm_non_v86 = state.is_pm() && !state.is_v86();
                let cs_limit =
                    if (!state.is_pm() && state.model.is_real_mode_only()) || state.is_v86() {
                        0xFFFF
                    } else {
                        state.segs[seg::CS].limit
                    };

                let lowered = lower_decoded_block_to_wasm_ir(
                    self.stage1.block_at(s1_idx),
                    start_eip,
                    cs_is_32,
                    cs_limit,
                    is_pm_non_v86,
                );
                let Some(lowered) = lowered else {
                    self.jit_cache.mark_rejected(phys_pc);
                    self.slot_meta[slot_idx].valid = false;
                    return None;
                };

                if self
                    .jit_cache
                    .compile_and_insert(&lowered.ir, &X86_JIT_LAYOUT)
                    .is_err()
                {
                    self.slot_meta[slot_idx].valid = false;
                    return None;
                }

                self.slot_meta[slot_idx] = JitSlotMeta {
                    valid: true,
                    phys_pc,
                    start_eip,
                    mode_key,
                    min_budget_required: lowered.min_budget_required,
                };
            }
            CacheProbe::CompiledHit(idx) => {
                let meta = self.slot_meta[idx];
                if !meta.valid
                    || meta.phys_pc != phys_pc
                    || meta.start_eip != start_eip
                    || meta.mode_key != mode_key
                {
                    // Different virtual EIP aliased the same physical PC -> invalidate and let Stage 1 run.
                    self.jit_cache.invalidate_page(phys_pc);
                    self.slot_meta[idx].valid = false;
                    return None;
                }
            }
        }

        let meta = self.slot_meta[slot_idx];
        if !meta.valid || rem_budget < meta.min_budget_required {
            return None;
        }

        // Synchronize only the active GPR[0..8], EIP, and EFLAGS fields (40 bytes)
        // into `ctx_buf` instead of copying the full 128-byte context struct.
        for (i, &g) in state.gpr.iter().enumerate() {
            let off = i * 4;
            self.ctx_buf[off..off + 4].copy_from_slice(&g.to_le_bytes());
        }
        self.ctx_buf[32..36].copy_from_slice(&state.eip.to_le_bytes());
        self.ctx_buf[36..40].copy_from_slice(&state.eflags.to_le_bytes());

        let mut adapter = X86JitBusAdapter(bus);
        let outcome = self
            .jit_cache
            .execute_cached(
                phys_pc,
                &mut self.ctx_buf,
                &X86_JIT_LAYOUT,
                &mut adapter,
                rem_budget,
            )?
            .ok()?;

        for (i, g) in state.gpr.iter_mut().enumerate() {
            let off = i * 4;
            *g = u32::from_le_bytes([
                self.ctx_buf[off],
                self.ctx_buf[off + 1],
                self.ctx_buf[off + 2],
                self.ctx_buf[off + 3],
            ]);
        }
        let out_eflags = u32::from_le_bytes([
            self.ctx_buf[36],
            self.ctx_buf[37],
            self.ctx_buf[38],
            self.ctx_buf[39],
        ]);
        state.eip = outcome.next_pc;
        state.eflags = state.normalize_eflags(out_eflags & !eflags::RF);
        state.cycles = state.cycles.wrapping_add(u64::from(outcome.cycles));

        Some(outcome.cycles)
    }
}

impl BlockExecutor for WasmJitExecutor {
    fn execute_block<B: X86Bus>(
        &mut self,
        state: &mut X86State,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        if max_cycles == 0 {
            return 0;
        }

        let mut elapsed = 0u32;

        while elapsed < max_cycles {
            if state.shutdown {
                let rem = max_cycles - elapsed;
                state.cycles = state.cycles.wrapping_add(u64::from(rem));
                elapsed = elapsed.saturating_add(rem);
                break;
            }

            if state.halted {
                if let Some(c) = state.check_pending_interrupt(bus) {
                    elapsed = elapsed.saturating_add(c);
                    if bus.should_yield() {
                        break;
                    }
                    continue;
                }
                let rem = max_cycles - elapsed;
                bus.idle_cycles(rem);
                state.cycles = state.cycles.wrapping_add(u64::from(rem));
                elapsed = elapsed.saturating_add(rem);
                break;
            }

            if let Some(c) = state.check_pending_interrupt(bus) {
                elapsed = elapsed.saturating_add(c);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            let start_eip = state.effective_eip();
            let lin = match state.check_seg_linear(seg::CS, start_eip, 1, false, true) {
                Ok(l) => l,
                Err(_) => {
                    let res = state.step_one(bus);
                    let _ = self.process_dirty_pages(state, u32::MAX);
                    elapsed = elapsed.saturating_add(res.cycles);
                    if bus.should_yield() {
                        break;
                    }
                    continue;
                }
            };
            let phys_pc = match state.translate_linear(bus, lin, false, state.cpl == 3) {
                Ok(p) => p,
                Err(_) => {
                    let res = state.step_one(bus);
                    let _ = self.process_dirty_pages(state, u32::MAX);
                    elapsed = elapsed.saturating_add(res.cycles);
                    if bus.should_yield() {
                        break;
                    }
                    continue;
                }
            };

            let mode_key = state.mode_key(bus.a20_enabled());
            let key = BlockKey::new(phys_pc, mode_key);
            let s1_idx = self.stage1.lookup_or_decode(state, bus, key, start_eip);
            let block_len = self.stage1.block_at(s1_idx).len();

            if block_len == 0 {
                let rem = max_cycles.saturating_sub(elapsed).max(1);
                let res = state.step_one_budgeted(bus, rem);
                let _ = self.process_dirty_pages(state, u32::MAX);
                elapsed = elapsed.saturating_add(res.cycles);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            let block_page = self.stage1.block_at(s1_idx).phys_page();

            // O(1) tight self-spin jump (`JMP $`) idle fusion (matches DecodedBlockCache).
            if self.stage1.block_at(s1_idx).is_idle_loop()
                && state.inhibit_irq == 0
                && !state.trap_pending
                && (state.eflags & eflags::TF) == 0
            {
                let insn = self.stage1.block_at(s1_idx).insns()[0];
                let res = state.exec_decoded(bus, insn);
                elapsed = elapsed.saturating_add(res.cycles);
                if bus.should_yield() {
                    break;
                }
                if elapsed < max_cycles && state.effective_eip() == start_eip && !state.halted {
                    if let Some(c) = state.check_pending_interrupt(bus) {
                        elapsed = elapsed.saturating_add(c);
                        if bus.should_yield() {
                            break;
                        }
                        continue;
                    }
                    let iter_c = res.cycles.max(1);
                    let rem = max_cycles - elapsed;
                    let iters = rem.div_ceil(iter_c);
                    let skip = iters.saturating_mul(iter_c);
                    bus.idle_cycles(skip);
                    state.cycles = state.cycles.wrapping_add(u64::from(skip));
                    elapsed = elapsed.saturating_add(skip);
                    break;
                }
                continue;
            }

            // Stage 2 dynamic WebAssembly 1.0 JIT hot path.
            let rem_budget = max_cycles - elapsed;
            if let Some(jit_cycles) = self
                .try_execute_stage2(state, bus, s1_idx, phys_pc, start_eip, mode_key, rem_budget)
            {
                elapsed = elapsed.saturating_add(jit_cycles);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // Stage 1 pre-decoded IR superblock fallback.
            for op_i in 0..block_len {
                if elapsed >= max_cycles {
                    break;
                }
                if op_i > 0 {
                    if let Some(c) = state.check_pending_interrupt(bus) {
                        elapsed = elapsed.saturating_add(c);
                        if bus.should_yield() {
                            return elapsed;
                        }
                        break;
                    }
                }

                let insn = self.stage1.block_at(s1_idx).insns()[op_i];
                let rem = max_cycles.saturating_sub(elapsed).max(1);
                let res = state.exec_decoded_budgeted(bus, insn, rem);
                elapsed = elapsed.saturating_add(res.cycles);

                let self_mod = self.process_dirty_pages(state, block_page);

                if bus.should_yield() {
                    return elapsed;
                }
                if res.broke_block || self_mod {
                    break;
                }
            }
        }

        elapsed
    }

    #[inline]
    fn invalidate_page(&mut self, phys_addr: u32) {
        self.stage1.invalidate_page(phys_addr);
        if self.enabled {
            self.jit_cache.invalidate_page(phys_addr);
        }
    }

    #[inline]
    fn invalidate_all(&mut self) {
        self.stage1.invalidate_all();
        self.jit_cache.invalidate_all();
    }
}
