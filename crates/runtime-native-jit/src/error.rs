// SPDX-License-Identifier: MIT
//! Error types returned by [`crate::CraneliftJitCompiler`],
//! [`crate::CompiledNativeBlock`], and [`crate::NativeBlockCodeCache`].

use core::fmt;

use wasmulator_runtime_jit::JitContextLayout;

/// Errors produced when initializing, compiling, or executing native Cranelift
/// JIT blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeJitError {
    /// Current host architecture or OS is not supported by the Cranelift JIT.
    UnsupportedTarget(String),
    /// Guest context layout has out-of-bounds or overlapping ABI fields.
    InvalidContextLayout,
    /// Block was compiled for a different [`JitContextLayout`] than supplied at execution.
    LayoutMismatch {
        expected: JitContextLayout,
        actual: JitContextLayout,
    },
    /// Guest context byte slice is smaller than `layout.ctx_size`.
    ContextBufferTooSmall { actual: usize, required: usize },
    /// An IR instruction referenced a virtual register index `>= MAX_VREGS`.
    InvalidVReg(u8),
    /// A context load/store offset exceeded `layout.ctx_size`.
    CtxOffsetOutOfBounds {
        offset: u32,
        width: u32,
        ctx_size: usize,
    },
    /// IR block exceeded the maximum supported instruction count.
    BlockTooLarge { op_count: usize, max_ops: usize },
    /// Cranelift ISA or compiler setting configuration failed.
    CraneliftSetting(String),
    /// Cranelift IR verification or machine code generation failed.
    CraneliftCompile(String),
    /// Cranelift `JITModule` symbol declaration or finalization failed.
    CraneliftModule(String),
}

impl fmt::Display for NativeJitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedTarget(msg) => {
                write!(f, "native Cranelift JIT unsupported on host target: {msg}")
            }
            Self::InvalidContextLayout => {
                write!(f, "invalid JIT context layout (out-of-bounds or overlapping ABI fields)")
            }
            Self::LayoutMismatch { expected, actual } => {
                write!(
                    f,
                    "JIT context layout mismatch: compiled for ctx_size={}, executed with ctx_size={}",
                    expected.ctx_size, actual.ctx_size
                )
            }
            Self::ContextBufferTooSmall { actual, required } => {
                write!(
                    f,
                    "guest context buffer too small: got {actual} bytes, need at least {required}"
                )
            }
            Self::InvalidVReg(idx) => {
                write!(f, "IR instruction referenced invalid VReg({idx})")
            }
            Self::CtxOffsetOutOfBounds {
                offset,
                width,
                ctx_size,
            } => {
                write!(
                    f,
                    "context access [offset={offset}, width={width}] exceeds ctx_size={ctx_size}"
                )
            }
            Self::BlockTooLarge { op_count, max_ops } => {
                write!(
                    f,
                    "IR block has {op_count} ops, exceeding maximum of {max_ops}"
                )
            }
            Self::CraneliftSetting(msg) => write!(f, "Cranelift setting error: {msg}"),
            Self::CraneliftCompile(msg) => write!(f, "Cranelift compilation error: {msg}"),
            Self::CraneliftModule(msg) => write!(f, "Cranelift module error: {msg}"),
        }
    }
}

impl std::error::Error for NativeJitError {}
