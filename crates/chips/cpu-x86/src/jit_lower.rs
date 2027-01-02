// SPDX-License-Identifier: MIT
//! Linear-memory [`X86JitContext`] ABI layout constants and SSA-friendly IR
//! lowering helpers enabling Wave 2 `crates/core/jit-wasm` to compile hot 386
//! protected-mode basic blocks directly to WebAssembly with minimal glue.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::decode::DecodedInsn;
#[cfg(feature = "alloc")]
use crate::ir::DecodedBlock;
use crate::state::X86State;

/// Linear-memory byte offsets of [`X86JitContext`] shared between the host CPU
/// state and Wave 2 `crates/core/jit-wasm` compiled WebAssembly block functions.
pub mod ctx_off {
    /// `gpr[0..8]` (`EAX..EDI`, `8 × u32` = 32 bytes at offsets `0..32`).
    pub const GPR_BASE: u32 = 0;
    /// `EIP` (`u32` at offset `32`).
    pub const EIP: u32 = 32;
    /// `EFLAGS` (`u32` at offset `36`).
    pub const EFLAGS: u32 = 36;
    /// Cached segment bases `ES..GS` (`6 × u32` = 24 bytes at offsets `40..64`).
    pub const SEG_BASE: u32 = 40;
    /// Cached segment limits `ES..GS` (`6 × u32` = 24 bytes at offsets `64..88`).
    pub const SEG_LIMIT: u32 = 64;
    /// Control registers `CR0`, `CR2`, `CR3` (`3 × u32` = 12 bytes at offsets `88..100`).
    pub const CR0: u32 = 88;
    pub const CR2: u32 = 92;
    pub const CR3: u32 = 96;
    /// Current Privilege Level (`u32` at offset `100`).
    pub const CPL: u32 = 100;
    /// Accumulated cycles during compiled block invocation (`u32` at offset `104`).
    pub const CYCLES: u32 = 104;
    /// Exit reason code (`0 = normal`, `1 = bailout/fallback`, `2 = fault`, `3 = smc`) at `108`.
    pub const EXIT_REASON: u32 = 108;
    /// Non-zero if a guest store occurred during this block invocation (`112`).
    pub const STORE_FLAG: u32 = 112;
    /// Lowest physical address written during this block (`116`).
    pub const STORE_MIN: u32 = 116;
    /// Highest physical address written during this block (`120`).
    pub const STORE_MAX: u32 = 120;
    /// Physical 4 KiB page base of this compiled block for SMC checks (`124`).
    pub const BLOCK_PAGE: u32 = 124;
    /// Total byte size of [`X86JitContext`] (`128` bytes, 16-byte aligned).
    pub const SIZE: usize = 128;
}

/// Flat `#[repr(C)]` linear-memory context synchronized before/after a Stage 2
/// `crates/core/jit-wasm` compiled block invocation.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct X86JitContext {
    pub gpr: [u32; 8],
    pub eip: u32,
    pub eflags: u32,
    pub seg_base: [u32; 6],
    pub seg_limit: [u32; 6],
    pub cr0: u32,
    pub cr2: u32,
    pub cr3: u32,
    pub cpl: u32,
    pub cycles: u32,
    pub exit_reason: u32,
    pub store_flag: u32,
    pub store_min: u32,
    pub store_max: u32,
    pub block_page: u32,
}

impl X86JitContext {
    /// Populate an [`X86JitContext`] from architectural [`X86State`].
    #[inline]
    pub fn from_state(state: &X86State, block_page: u32) -> Self {
        Self {
            gpr: state.gpr,
            eip: state.eip,
            eflags: state.eflags,
            seg_base: [
                state.segs[0].base,
                state.segs[1].base,
                state.segs[2].base,
                state.segs[3].base,
                state.segs[4].base,
                state.segs[5].base,
            ],
            seg_limit: [
                state.segs[0].limit,
                state.segs[1].limit,
                state.segs[2].limit,
                state.segs[3].limit,
                state.segs[4].limit,
                state.segs[5].limit,
            ],
            cr0: state.cr0,
            cr2: state.cr2,
            cr3: state.cr3,
            cpl: u32::from(state.cpl),
            cycles: 0,
            exit_reason: 0,
            store_flag: 0,
            store_min: u32::MAX,
            store_max: 0,
            block_page,
        }
    }

    /// Commit modified integer/control state back into [`X86State`].
    #[inline]
    pub fn commit_to_state(&self, state: &mut X86State) {
        state.gpr = self.gpr;
        state.eip = self.eip;
        state.eflags = state.normalize_eflags(self.eflags);
        state.cycles = state.cycles.wrapping_add(u64::from(self.cycles));
    }

    /// Encode this context into a 128-byte little-endian linear-memory image.
    pub fn to_le_bytes(&self) -> [u8; ctx_off::SIZE] {
        let mut buf = [0u8; ctx_off::SIZE];
        let mut write_u32 = |off: u32, v: u32| {
            let i = off as usize;
            buf[i..i + 4].copy_from_slice(&v.to_le_bytes());
        };
        for (i, &g) in self.gpr.iter().enumerate() {
            write_u32(ctx_off::GPR_BASE + (i as u32) * 4, g);
        }
        write_u32(ctx_off::EIP, self.eip);
        write_u32(ctx_off::EFLAGS, self.eflags);
        for (i, &b) in self.seg_base.iter().enumerate() {
            write_u32(ctx_off::SEG_BASE + (i as u32) * 4, b);
        }
        for (i, &l) in self.seg_limit.iter().enumerate() {
            write_u32(ctx_off::SEG_LIMIT + (i as u32) * 4, l);
        }
        write_u32(ctx_off::CR0, self.cr0);
        write_u32(ctx_off::CR2, self.cr2);
        write_u32(ctx_off::CR3, self.cr3);
        write_u32(ctx_off::CPL, self.cpl);
        write_u32(ctx_off::CYCLES, self.cycles);
        write_u32(ctx_off::EXIT_REASON, self.exit_reason);
        write_u32(ctx_off::STORE_FLAG, self.store_flag);
        write_u32(ctx_off::STORE_MIN, self.store_min);
        write_u32(ctx_off::STORE_MAX, self.store_max);
        write_u32(ctx_off::BLOCK_PAGE, self.block_page);
        buf
    }

    /// Decode a 128-byte little-endian linear-memory image back into [`X86JitContext`].
    pub fn from_le_bytes(buf: &[u8; ctx_off::SIZE]) -> Self {
        let read_u32 = |off: u32| -> u32 {
            let i = off as usize;
            u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]])
        };
        let mut gpr = [0u32; 8];
        for (i, slot) in gpr.iter_mut().enumerate() {
            *slot = read_u32(ctx_off::GPR_BASE + (i as u32) * 4);
        }
        let mut seg_base = [0u32; 6];
        let mut seg_limit = [0u32; 6];
        for i in 0..6 {
            seg_base[i] = read_u32(ctx_off::SEG_BASE + (i as u32) * 4);
            seg_limit[i] = read_u32(ctx_off::SEG_LIMIT + (i as u32) * 4);
        }
        Self {
            gpr,
            eip: read_u32(ctx_off::EIP),
            eflags: read_u32(ctx_off::EFLAGS),
            seg_base,
            seg_limit,
            cr0: read_u32(ctx_off::CR0),
            cr2: read_u32(ctx_off::CR2),
            cr3: read_u32(ctx_off::CR3),
            cpl: read_u32(ctx_off::CPL),
            cycles: read_u32(ctx_off::CYCLES),
            exit_reason: read_u32(ctx_off::EXIT_REASON),
            store_flag: read_u32(ctx_off::STORE_FLAG),
            store_min: read_u32(ctx_off::STORE_MIN),
            store_max: read_u32(ctx_off::STORE_MAX),
            block_page: read_u32(ctx_off::BLOCK_PAGE),
        }
    }
}

/// Operand width for lowered JIT micro-IR operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum JitWidth {
    U8 = 1,
    U16 = 2,
    U32 = 4,
}

/// ISA-agnostic flat micro-IR operations lowered from x86 [`DecodedBlock`]s
/// for direct consumption by Wave 2 `crates/core/jit-wasm`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum JitIrOp {
    /// No-op (`NOP`).
    Nop { cycles: u8 },
    /// Move immediate into GPR (`dst = imm`).
    MovImm {
        dst: u8,
        width: JitWidth,
        imm: u32,
        cycles: u8,
    },
    /// Move register to register (`dst = src`).
    MovReg {
        dst: u8,
        src: u8,
        width: JitWidth,
        cycles: u8,
    },
    /// Register-to-register ALU operation (`alu_op` in `0..=7`: ADD,OR,ADC,SBB,AND,SUB,XOR,CMP).
    AluReg {
        alu_op: u8,
        dst: u8,
        src: u8,
        width: JitWidth,
        cycles: u8,
    },
    /// Register-immediate ALU operation (`alu_op` in `0..=7`).
    AluImm {
        alu_op: u8,
        dst: u8,
        imm: u32,
        width: JitWidth,
        cycles: u8,
    },
    /// Increment/Decrement register preserving `CF`.
    IncDec {
        dst: u8,
        is_dec: bool,
        width: JitWidth,
        cycles: u8,
    },
    /// Exchange two registers (`XCHG AX/EAX, reg`).
    XchgReg {
        a: u8,
        b: u8,
        width: JitWidth,
        cycles: u8,
    },
    /// Advance `EIP` by `delta` bytes.
    AdvanceEip { delta: u32 },
    /// Bailout to Stage 1 interpreter for complex / memory / privileged / FPU op.
    InterpreterBailout { raw_opcode: u8, is_0f: bool },
}

/// Lowered IR block ready for Wave 2 `crates/core/jit-wasm` WebAssembly emission.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JitLoweredBlock {
    pub phys_pc: u32,
    pub mode_key: u32,
    pub fully_lowered: bool,
    pub total_cycles: u32,
    pub ops: Vec<JitIrOp>,
}

/// Lower a Stage 1 [`DecodedBlock`] into flat [`JitIrOp`]s for Wave 2 `jit-wasm`.
#[cfg(feature = "alloc")]
pub fn lower_block_to_jit_ir(block: &DecodedBlock) -> JitLoweredBlock {
    let mut ops = Vec::with_capacity(block.len() * 2);
    let mut fully_lowered = !block.is_empty();
    let mut total_cycles = 0u32;

    for &insn in block.insns() {
        if let Some((ir_op, cycles)) = lower_single_insn(insn) {
            ops.push(ir_op);
            ops.push(JitIrOp::AdvanceEip {
                delta: u32::from(insn.len),
            });
            total_cycles = total_cycles.saturating_add(u32::from(cycles));
        } else {
            fully_lowered = false;
            ops.push(JitIrOp::InterpreterBailout {
                raw_opcode: insn.opcode,
                is_0f: insn.is_0f(),
            });
            break;
        }
    }

    JitLoweredBlock {
        phys_pc: block.key().phys_pc,
        mode_key: block.key().mode_key,
        fully_lowered,
        total_cycles,
        ops,
    }
}

/// Attempt to lower one [`DecodedInsn`] into a pure register/immediate [`JitIrOp`].
pub fn lower_single_insn(insn: DecodedInsn) -> Option<(JitIrOp, u8)> {
    if insn.is_0f() || !insn.is_jit_supported() {
        return None;
    }
    let width = if insn.op32 {
        JitWidth::U32
    } else {
        JitWidth::U16
    };
    let op = insn.opcode;
    let reg_f = (insn.modrm >> 3) & 7;
    let rm_f = insn.modrm & 7;

    match op {
        0x90 => Some((JitIrOp::Nop { cycles: 3 }, 3)),
        0x91..=0x97 => Some((
            JitIrOp::XchgReg {
                a: 0,
                b: op & 7,
                width,
                cycles: 3,
            },
            3,
        )),
        0x40..=0x47 => Some((
            JitIrOp::IncDec {
                dst: op & 7,
                is_dec: false,
                width,
                cycles: 2,
            },
            2,
        )),
        0x48..=0x4F => Some((
            JitIrOp::IncDec {
                dst: op & 7,
                is_dec: true,
                width,
                cycles: 2,
            },
            2,
        )),
        0xB0..=0xB7 => Some((
            JitIrOp::MovImm {
                dst: op & 7,
                width: JitWidth::U8,
                imm: insn.imm,
                cycles: 2,
            },
            2,
        )),
        0xB8..=0xBF => Some((
            JitIrOp::MovImm {
                dst: op & 7,
                width,
                imm: insn.imm,
                cycles: 2,
            },
            2,
        )),
        0x88 if (insn.modrm >> 6) == 3 => Some((
            JitIrOp::MovReg {
                dst: rm_f,
                src: reg_f,
                width: JitWidth::U8,
                cycles: 2,
            },
            2,
        )),
        0x89 if (insn.modrm >> 6) == 3 => Some((
            JitIrOp::MovReg {
                dst: rm_f,
                src: reg_f,
                width,
                cycles: 2,
            },
            2,
        )),
        0x8A if (insn.modrm >> 6) == 3 => Some((
            JitIrOp::MovReg {
                dst: reg_f,
                src: rm_f,
                width: JitWidth::U8,
                cycles: 2,
            },
            2,
        )),
        0x8B if (insn.modrm >> 6) == 3 => Some((
            JitIrOp::MovReg {
                dst: reg_f,
                src: rm_f,
                width,
                cycles: 2,
            },
            2,
        )),
        0x00 | 0x08 | 0x10 | 0x18 | 0x20 | 0x28 | 0x30 | 0x38 if (insn.modrm >> 6) == 3 => Some((
            JitIrOp::AluReg {
                alu_op: (op >> 3) & 7,
                dst: rm_f,
                src: reg_f,
                width: JitWidth::U8,
                cycles: 2,
            },
            2,
        )),
        0x01 | 0x09 | 0x11 | 0x19 | 0x21 | 0x29 | 0x31 | 0x39 if (insn.modrm >> 6) == 3 => Some((
            JitIrOp::AluReg {
                alu_op: (op >> 3) & 7,
                dst: rm_f,
                src: reg_f,
                width,
                cycles: 2,
            },
            2,
        )),
        0x02 | 0x0A | 0x12 | 0x1A | 0x22 | 0x2A | 0x32 | 0x3A if (insn.modrm >> 6) == 3 => Some((
            JitIrOp::AluReg {
                alu_op: (op >> 3) & 7,
                dst: reg_f,
                src: rm_f,
                width: JitWidth::U8,
                cycles: 2,
            },
            2,
        )),
        0x03 | 0x0B | 0x13 | 0x1B | 0x23 | 0x2B | 0x33 | 0x3B if (insn.modrm >> 6) == 3 => Some((
            JitIrOp::AluReg {
                alu_op: (op >> 3) & 7,
                dst: reg_f,
                src: rm_f,
                width,
                cycles: 2,
            },
            2,
        )),
        0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => Some((
            JitIrOp::AluImm {
                alu_op: (op >> 3) & 7,
                dst: 0,
                imm: insn.imm,
                width: JitWidth::U8,
                cycles: 2,
            },
            2,
        )),
        0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => Some((
            JitIrOp::AluImm {
                alu_op: (op >> 3) & 7,
                dst: 0,
                imm: insn.imm,
                width,
                cycles: 2,
            },
            2,
        )),
        0x80 | 0x82 if (insn.modrm >> 6) == 3 => Some((
            JitIrOp::AluImm {
                alu_op: reg_f,
                dst: rm_f,
                imm: insn.imm,
                width: JitWidth::U8,
                cycles: 2,
            },
            2,
        )),
        0x81 | 0x83 if (insn.modrm >> 6) == 3 => Some((
            JitIrOp::AluImm {
                alu_op: reg_f,
                dst: rm_f,
                imm: insn.imm,
                width,
                cycles: 2,
            },
            2,
        )),
        _ => None,
    }
}
