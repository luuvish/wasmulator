// SPDX-License-Identifier: MIT
//! Compact ISA-agnostic linear intermediate representation (IR) for Stage 2
//! dynamic WebAssembly 1.0 JIT compilation.
//!
//! Guest CPU frontends (x86 386, MIPS VR4300i, SH-4, SH-2, etc.) lower hot
//! basic blocks into a [`JitIrBlock`] operating over up to 16 virtual registers
//! ([`VReg`]) and a flat linear-memory guest context buffer described by
//! [`JitContextLayout`].
//!
//! ## Virtual Register Semantics
//! Each [`VReg`] index `0..16` addresses an independent `i32` slot (used by
//! 32-bit operations, memory addresses, branch conditions, and comparison
//! outputs) and an independent `i64` slot (used by 64-bit operations).
//! Values move explicitly between widths via [`JitOp::ExtendU32To64`],
//! [`JitOp::ExtendS32To64`], and [`JitOp::Wrap64To32`]. All virtual registers
//! start zero-initialized on block entry, matching WebAssembly local semantics.
//!
//! ## Context ABI Contract
//! Within the guest linear context buffer (`0..ctx_size`):
//! - `pc_off` (`u32`): updated with `next_pc` on exit or `pc` on bailout.
//! - `store_flag_off` (`u32`): bit 0 ([`STORE_FLAG_WROTE_MEMORY`]) is set if
//!   any [`JitOp::GuestWrite8`]/[`JitOp::GuestWrite16`]/[`JitOp::GuestWrite32`]
//!   executed; bit 1 ([`STORE_FLAG_BAILED_OUT`]) is set if [`JitOp::Bailout`]
//!   executed.
//! - `store_min_off` / `store_max_off` (`u32`): inclusive guest byte address
//!   span `[min, max]` covering all guest stores in this invocation.
//! - `block_page_off` (`u32`): initialized on entry to `block.block_page`
//!   (4 KiB page base `guest_pc & PAGE_MASK`). On [`JitOp::Bailout`], carries
//!   the 32-bit `reason` back to the host before exit.

use alloc::vec::Vec;

/// Maximum number of virtual registers (`VReg(0)..VReg(15)`).
pub const MAX_VREGS: u8 = 16;

/// Log2 of the 4 KiB SMC invalidation page size.
pub const PAGE_SHIFT: u32 = 12;

/// 4 KiB SMC invalidation page size in bytes.
pub const PAGE_SIZE: u32 = 1 << PAGE_SHIFT;

/// Bitmask extracting the 4 KiB page base address from a 32-bit guest address.
pub const PAGE_MASK: u32 = !(PAGE_SIZE - 1);

/// Bit 0 of `ctx[store_flag_off]`: set when at least one guest memory write occurred.
pub const STORE_FLAG_WROTE_MEMORY: u32 = 1 << 0;

/// Bit 1 of `ctx[store_flag_off]`: set when execution terminated via [`JitOp::Bailout`].
pub const STORE_FLAG_BAILED_OUT: u32 = 1 << 1;

/// Virtual register identifier (`0..16`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct VReg(pub u8);

impl VReg {
    /// Returns the register index as `usize`.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns `true` if this register index is within `0..MAX_VREGS`.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 < MAX_VREGS
    }
}

/// Linear-memory ABI layout of the guest CPU context buffer shared between the
/// host and compiled WebAssembly 1.0 block modules.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct JitContextLayout {
    /// Total size of the context buffer in bytes.
    pub ctx_size: usize,
    /// Byte offset of the `u32` guest program counter (`next_pc`) field.
    pub pc_off: u32,
    /// Byte offset of the `u32` store/bailout flags field.
    pub store_flag_off: u32,
    /// Byte offset of the `u32` lowest written guest address field.
    pub store_min_off: u32,
    /// Byte offset of the `u32` highest written guest address field.
    pub store_max_off: u32,
    /// Byte offset of the `u32` compiled block 4 KiB page base (and bailout reason) field.
    pub block_page_off: u32,
}

impl JitContextLayout {
    /// Validates that all five ABI `u32` fields fit strictly within `0..ctx_size`
    /// and do not overlap one another.
    pub const fn is_valid(&self) -> bool {
        if self.ctx_size < 20 {
            return false;
        }
        let fields = [
            self.pc_off,
            self.store_flag_off,
            self.store_min_off,
            self.store_max_off,
            self.block_page_off,
        ];
        let mut i = 0;
        while i < fields.len() {
            let off = fields[i] as usize;
            let Some(end) = off.checked_add(4) else {
                return false;
            };
            if end > self.ctx_size {
                return false;
            }
            let mut j = i + 1;
            while j < fields.len() {
                let other = fields[j] as usize;
                // Overlap check for two 4-byte spans `[off, off+4)` and `[other, other+4)`.
                if off < other + 4 && other < off + 4 {
                    return false;
                }
                j += 1;
            }
            i += 1;
        }
        true
    }
}

/// ISA-agnostic linear IR basic block lowered by a guest CPU frontend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JitIrBlock {
    /// Guest start program counter of this block.
    pub guest_pc: u32,
    /// 4 KiB page base address of this block (`guest_pc & PAGE_MASK`).
    pub block_page: u32,
    /// Nominal static cycle count of the decoded block.
    pub guest_cycles: u32,
    /// Number of guest instructions represented by this block.
    pub guest_insns: u32,
    /// Linear sequence of IR operations.
    pub ops: Vec<JitOp>,
}

impl JitIrBlock {
    /// Creates an empty [`JitIrBlock`] starting at `guest_pc`.
    pub fn new(guest_pc: u32) -> Self {
        Self {
            guest_pc,
            block_page: guest_pc & PAGE_MASK,
            guest_cycles: 0,
            guest_insns: 0,
            ops: Vec::new(),
        }
    }

    /// Appends an IR operation to this block.
    #[inline]
    pub fn push(&mut self, op: JitOp) {
        self.ops.push(op);
    }
}

/// Compact ISA-agnostic IR operation lowered to WebAssembly 1.0 MVP bytecode.
///
/// ## Division & Remainder Edge Cases
/// All integer division and remainder ops (`DivU*`, `DivS*`, `RemU*`, `RemS*`)
/// are defined to be strictly non-trapping:
/// - Dividing or taking remainder by `0` yields `0`.
/// - Signed minimum divided by `-1` yields the signed minimum (`wrapping_div`).
/// - Signed minimum remainder by `-1` yields `0` (`wrapping_rem`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum JitOp {
    // ---- Context Load / Store ----
    /// Zero-extending 8-bit load from `ctx + offset` into `dst` (`i32`).
    LoadCtx8U {
        dst: VReg,
        offset: u32,
    },
    /// Sign-extending 8-bit load from `ctx + offset` into `dst` (`i32`).
    LoadCtx8S {
        dst: VReg,
        offset: u32,
    },
    /// Zero-extending little-endian 16-bit load from `ctx + offset` into `dst` (`i32`).
    LoadCtx16U {
        dst: VReg,
        offset: u32,
    },
    /// Sign-extending little-endian 16-bit load from `ctx + offset` into `dst` (`i32`).
    LoadCtx16S {
        dst: VReg,
        offset: u32,
    },
    /// Little-endian 32-bit load from `ctx + offset` into `dst` (`i32`).
    LoadCtx32 {
        dst: VReg,
        offset: u32,
    },
    /// Little-endian 64-bit load from `ctx + offset` into `dst` (`i64`).
    LoadCtx64 {
        dst: VReg,
        offset: u32,
    },
    /// Stores low 8 bits of `src` (`i32`) to `ctx + offset`.
    StoreCtx8 {
        offset: u32,
        src: VReg,
    },
    /// Stores low 16 bits of `src` (`i32`, little-endian) to `ctx + offset`.
    StoreCtx16 {
        offset: u32,
        src: VReg,
    },
    /// Stores 32 bits of `src` (`i32`, little-endian) to `ctx + offset`.
    StoreCtx32 {
        offset: u32,
        src: VReg,
    },
    /// Stores 64 bits of `src` (`i64`, little-endian) to `ctx + offset`.
    StoreCtx64 {
        offset: u32,
        src: VReg,
    },

    // ---- Constants & Moves ----
    /// Loads a 32-bit constant into `dst` (`i32`).
    Const32 {
        dst: VReg,
        value: u32,
    },
    /// Loads a 64-bit constant into `dst` (`i64`).
    Const64 {
        dst: VReg,
        value: u64,
    },
    /// Copies `src` (`i32`) to `dst` (`i32`).
    Mov32 {
        dst: VReg,
        src: VReg,
    },
    /// Copies `src` (`i64`) to `dst` (`i64`).
    Mov64 {
        dst: VReg,
        src: VReg,
    },

    // ---- 32-bit ALU / Bit / Compare / Select ----
    Add32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Sub32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Mul32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    DivU32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    DivS32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    RemU32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    RemS32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    And32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Or32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Xor32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Shl32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    ShrU32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    ShrS32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Rotl32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Rotr32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Clz32 {
        dst: VReg,
        src: VReg,
    },
    Ctz32 {
        dst: VReg,
        src: VReg,
    },
    Popcnt32 {
        dst: VReg,
        src: VReg,
    },
    Eq32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Ne32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    LtU32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    LtS32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    GtU32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    GtS32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    LeU32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    LeS32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    GeU32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    GeS32 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    /// Selects `if_true` if `cond != 0`, else `if_false`.
    Select32 {
        dst: VReg,
        cond: VReg,
        if_true: VReg,
        if_false: VReg,
    },
    /// Sign-extends low 8 bits of `src` to 32 bits.
    SignExt8To32 {
        dst: VReg,
        src: VReg,
    },
    /// Sign-extends low 16 bits of `src` to 32 bits.
    SignExt16To32 {
        dst: VReg,
        src: VReg,
    },

    // ---- 64-bit ALU / Conversions / Compares ----
    Add64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Sub64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Mul64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    DivU64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    DivS64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    RemU64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    RemS64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    And64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Or64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Xor64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Shl64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    ShrU64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    ShrS64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    /// Zero-extends `src` (`i32`) into `dst` (`i64`).
    ExtendU32To64 {
        dst: VReg,
        src: VReg,
    },
    /// Sign-extends `src` (`i32`) into `dst` (`i64`).
    ExtendS32To64 {
        dst: VReg,
        src: VReg,
    },
    /// Wraps low 32 bits of `src` (`i64`) into `dst` (`i32`).
    Wrap64To32 {
        dst: VReg,
        src: VReg,
    },
    /// Compares `lhs == rhs` (`i64`), writing `0` or `1` into `dst` (`i32`).
    Eq64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    /// Compares `lhs != rhs` (`i64`), writing `0` or `1` into `dst` (`i32`).
    Ne64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    /// Unsigned comparison `lhs < rhs` (`i64`), writing `0` or `1` into `dst` (`i32`).
    LtU64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    /// Signed comparison `lhs < rhs` (`i64`), writing `0` or `1` into `dst` (`i32`).
    LtS64 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },

    // ---- Guest Memory Ops (lowered to imported `env.read*/write*`) ----
    /// Reads 8-bit unsigned value from guest bus at `addr` into `dst` (`i32`).
    GuestRead8 {
        dst: VReg,
        addr: VReg,
    },
    /// Reads 16-bit unsigned value from guest bus at `addr` into `dst` (`i32`).
    GuestRead16 {
        dst: VReg,
        addr: VReg,
    },
    /// Reads 32-bit value from guest bus at `addr` into `dst` (`i32`).
    GuestRead32 {
        dst: VReg,
        addr: VReg,
    },
    /// Writes low 8 bits of `val` to guest bus at `addr`, recording SMC dirty range.
    GuestWrite8 {
        addr: VReg,
        val: VReg,
    },
    /// Writes low 16 bits of `val` to guest bus at `addr`, recording SMC dirty range.
    GuestWrite16 {
        addr: VReg,
        val: VReg,
    },
    /// Writes 32 bits of `val` to guest bus at `addr`, recording SMC dirty range.
    GuestWrite32 {
        addr: VReg,
        val: VReg,
    },

    // ---- Control Flow & Cycle Accounting ----
    /// Adds `cycles` to the block's elapsed cycle accumulator.
    AddCycles(u32),
    /// If `cond == 0`, writes `next_pc` to `ctx[pc_off]` and exits the block.
    ExitIfZero {
        cond: VReg,
        next_pc: u32,
    },
    /// If `cond != 0`, writes `next_pc` to `ctx[pc_off]` and exits the block.
    ExitIfNonZero {
        cond: VReg,
        next_pc: u32,
    },
    /// Unconditionally writes `next_pc` to `ctx[pc_off]` and exits the block.
    Exit {
        next_pc: u32,
    },
    /// Unconditionally writes `target` (`i32`) to `ctx[pc_off]` and exits the block.
    ExitIndirect {
        target: VReg,
    },
    /// Sets `ctx[pc_off] = pc`, marks bailout with `reason`, and returns immediately.
    Bailout {
        pc: u32,
        reason: u32,
    },
}
