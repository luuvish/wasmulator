// SPDX-License-Identifier: MIT
//! Shared Stage 1 decoded basic-block IR types and cache keys for `wasmulator-cpu-x86`.

use crate::decode::DecodedInsn;

/// Maximum pre-decoded instructions stored in a single Stage 1 basic block.
pub const MAX_BLOCK_OPS: usize = 32;

/// 4 KiB physical page shift (`4096` bytes).
pub const PAGE_SHIFT: u32 = 12;

/// 4 KiB physical page base mask (`!0xFFF`).
pub const PAGE_MASK: u32 = !((1u32 << PAGE_SHIFT) - 1);

/// Lookup key uniquely identifying an x86 basic block's physical location and
/// architectural decode mode (`CpuModel`, PM/V86/Paging, CS/SS 32-bit, CPL, A20).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct BlockKey {
    /// Physical address of the first instruction byte (A20/bus-width masked).
    pub phys_pc: u32,
    /// Architectural decode/execution mode bitmask from [`crate::X86State::mode_key`].
    pub mode_key: u32,
}

impl BlockKey {
    #[inline(always)]
    pub const fn new(phys_pc: u32, mode_key: u32) -> Self {
        Self { phys_pc, mode_key }
    }
}

/// One pre-decoded x86 basic block residing strictly within a single 4 KiB physical page.
#[derive(Clone, Debug)]
pub struct DecodedBlock {
    pub(crate) key: BlockKey,
    pub(crate) phys_page: u32,
    pub(crate) global_epoch: u32,
    pub(crate) page_gen: u32,
    pub(crate) len: u8,
    pub(crate) is_idle_loop: bool,
    pub(crate) all_jit_supported: bool,
    pub(crate) valid: bool,
    pub(crate) insns: [DecodedInsn; MAX_BLOCK_OPS],
}

impl DecodedBlock {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            key: BlockKey {
                phys_pc: 0,
                mode_key: 0,
            },
            phys_page: 0,
            global_epoch: 0,
            page_gen: 0,
            len: 0,
            is_idle_loop: false,
            all_jit_supported: false,
            valid: false,
            insns: [DecodedInsn::empty(); MAX_BLOCK_OPS],
        }
    }

    #[inline]
    pub const fn key(&self) -> BlockKey {
        self.key
    }

    #[inline]
    pub const fn phys_page(&self) -> u32 {
        self.phys_page
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn is_idle_loop(&self) -> bool {
        self.is_idle_loop
    }

    #[inline]
    pub const fn all_jit_supported(&self) -> bool {
        self.all_jit_supported
    }

    #[inline]
    pub fn insns(&self) -> &[DecodedInsn] {
        &self.insns[..usize::from(self.len)]
    }
}
