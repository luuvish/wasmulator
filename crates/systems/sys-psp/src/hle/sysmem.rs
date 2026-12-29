// SPDX-License-Identifier: MIT
//! Clean-room HLE `SysMemUserForUser` partition allocator and `LoadExecForUser` lifecycle state.

use serde::{Deserialize, Serialize};

/// PSP firmware/devkit version reported by `sceKernelDevkitVersion` (`6.60`).
pub const PSP_DEVKIT_VERSION: u32 = 0x0606_0010;

/// PSP 4 MiB volatile memory base address (`sceSuspendForUser::sceKernelVolatileMemLock`).
pub const PSP_VOLATILE_MEM_BASE: u32 = 0x0840_0000;
/// PSP 4 MiB volatile memory size in bytes.
pub const PSP_VOLATILE_MEM_SIZE: u32 = 0x0040_0000;

/// PSP error code: out of memory.
pub const SCE_KERNEL_ERROR_NO_MEMORY: i32 = 0x8002_00D9u32 as i32;
/// PSP error code: unknown UID / invalid memory block ID.
pub const SCE_KERNEL_ERROR_UNKNOWN_UID: i32 = 0x8002_00CBu32 as i32;
/// PSP error code: illegal argument.
pub const SCE_KERNEL_ERROR_ILLEGAL_ARGUMENT: i32 = 0x8002_00FEu32 as i32;
/// PSP error code: volatile memory already locked (`SCE_POWER_ERROR_TAKEN_SLOT`).
pub const SCE_KERNEL_ERROR_VMEM_INUSE: i32 = 0x802B_0200u32 as i32;

/// PSP partition allocation strategy (`sceKernelAllocPartitionMemory` `type` argument).
pub const PSP_SMEM_LOW: i32 = 0;
pub const PSP_SMEM_HIGH: i32 = 1;
pub const PSP_SMEM_ADDR: i32 = 2;
pub const PSP_SMEM_LOW_ALIGNED: i32 = 3;
pub const PSP_SMEM_HIGH_ALIGNED: i32 = 4;

/// A single allocated memory block inside a PSP partition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemBlock {
    pub uid: i32,
    pub partition_id: i32,
    pub name: String,
    pub addr: u32,
    pub size: u32,
}

/// Clean-room PSP `SysMemUserForUser` + `LoadExecForUser` + `sceSuspendForUser` manager.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SysMemState {
    pub user_base: u32,
    pub user_end: u32,
    pub kernel_base: u32,
    pub kernel_end: u32,
    pub blocks: Vec<MemBlock>,
    pub next_uid: i32,
    pub exit_callback_id: Option<i32>,
    pub exit_requested: bool,
    #[serde(default)]
    pub volatile_mem_locked: bool,
    #[serde(default)]
    pub compiled_sdk_version: u32,
}

impl Default for SysMemState {
    fn default() -> Self {
        Self::new(32 * 1024 * 1024)
    }
}

impl SysMemState {
    /// Initializes partition bounds for a `ram_bytes` Main RAM configuration (`32` or `64` MiB).
    pub fn new(ram_bytes: usize) -> Self {
        let ram_end = 0x0800_0000u32.saturating_add(ram_bytes as u32);
        Self {
            user_base: 0x0880_0000,
            user_end: ram_end,
            kernel_base: 0x0801_0000,
            kernel_end: PSP_VOLATILE_MEM_BASE,
            blocks: Vec::with_capacity(32),
            next_uid: 0x100,
            exit_callback_id: None,
            exit_requested: false,
            volatile_mem_locked: false,
            compiled_sdk_version: 0,
        }
    }

    pub fn reset(&mut self, ram_bytes: usize) {
        *self = Self::new(ram_bytes);
    }

    #[inline]
    fn align_up(val: u32, align: u32) -> u32 {
        let a = align.max(64);
        val.wrapping_add(a - 1) & !(a - 1)
    }

    #[inline]
    fn align_down(val: u32, align: u32) -> u32 {
        let a = align.max(64);
        val & !(a - 1)
    }

    fn partition_bounds(&self, partition_id: i32) -> (u32, u32) {
        match partition_id {
            1 => (self.kernel_base, self.kernel_end),
            // Partition 5 = 4 MiB Volatile Memory (0x0840_0000..0x0880_0000)
            5 => (
                PSP_VOLATILE_MEM_BASE,
                PSP_VOLATILE_MEM_BASE + PSP_VOLATILE_MEM_SIZE,
            ),
            // Partition 2 = Main User RAM, 6 = User mirror / extra
            _ => (self.user_base, self.user_end),
        }
    }

    /// Implements `sceKernelVolatileMemLock` / `sceKernelVolatileMemTryLock`.
    pub fn volatile_mem_lock(&mut self, unk: i32, try_only: bool) -> Result<(u32, u32), i32> {
        if unk != 0 {
            return Err(SCE_KERNEL_ERROR_ILLEGAL_ARGUMENT);
        }
        if self.volatile_mem_locked && try_only {
            return Err(SCE_KERNEL_ERROR_VMEM_INUSE);
        }
        self.volatile_mem_locked = true;
        Ok((PSP_VOLATILE_MEM_BASE, PSP_VOLATILE_MEM_SIZE))
    }

    /// Implements `sceKernelVolatileMemUnlock`.
    pub fn volatile_mem_unlock(&mut self, unk: i32) -> i32 {
        if unk != 0 {
            return SCE_KERNEL_ERROR_ILLEGAL_ARGUMENT;
        }
        self.volatile_mem_locked = false;
        0
    }

    /// Reserves a fixed range (e.g., loaded ELF/PRX image or thread stack) without failing if
    /// already clean.
    pub fn reserve_fixed(&mut self, partition_id: i32, name: &str, addr: u32, size: u32) -> i32 {
        if size == 0 {
            return SCE_KERNEL_ERROR_ILLEGAL_ARGUMENT;
        }
        let aligned_start = addr & !0x3F;
        let aligned_end = Self::align_up(addr.saturating_add(size), 64);
        let uid = self.next_uid;
        self.next_uid = self.next_uid.saturating_add(1);
        self.blocks.push(MemBlock {
            uid,
            partition_id,
            name: name.to_string(),
            addr: aligned_start,
            size: aligned_end.saturating_sub(aligned_start),
        });
        self.blocks.sort_by_key(|b| b.addr);
        uid
    }

    /// Computes sorted free `[start, end)` gaps inside `partition_id`.
    fn free_gaps(&self, partition_id: i32) -> Vec<(u32, u32)> {
        let (p_start, p_end) = self.partition_bounds(partition_id);
        let mut used: Vec<(u32, u32)> = self
            .blocks
            .iter()
            .filter(|b| b.addr < p_end && b.addr.saturating_add(b.size) > p_start)
            .map(|b| {
                (
                    b.addr.max(p_start),
                    b.addr.saturating_add(b.size).min(p_end),
                )
            })
            .collect();
        used.sort_by_key(|&(s, _)| s);

        let mut gaps = Vec::new();
        let mut cursor = p_start;
        for (s, e) in used {
            if s > cursor {
                gaps.push((cursor, s));
            }
            if e > cursor {
                cursor = e;
            }
        }
        if cursor < p_end {
            gaps.push((cursor, p_end));
        }
        gaps
    }

    /// Implements `sceKernelAllocPartitionMemory(partitionid, name, type, size, addr)`.
    pub fn alloc_partition_memory(
        &mut self,
        partition_id: i32,
        name: &str,
        alloc_type: i32,
        size: u32,
        addr_or_align: u32,
    ) -> i32 {
        if size == 0 {
            return SCE_KERNEL_ERROR_ILLEGAL_ARGUMENT;
        }
        let alloc_size = Self::align_up(size, 64);
        let align = match alloc_type {
            PSP_SMEM_LOW_ALIGNED | PSP_SMEM_HIGH_ALIGNED
                if addr_or_align.is_power_of_two() && addr_or_align >= 64 =>
            {
                addr_or_align
            }
            _ => 64,
        };

        let gaps = self.free_gaps(partition_id);
        let chosen_addr = match alloc_type {
            PSP_SMEM_LOW | PSP_SMEM_LOW_ALIGNED => gaps.iter().find_map(|&(s, e)| {
                let cand = Self::align_up(s, align);
                (cand.checked_add(alloc_size).is_some_and(|end| end <= e)).then_some(cand)
            }),
            PSP_SMEM_HIGH | PSP_SMEM_HIGH_ALIGNED => gaps.iter().rev().find_map(|&(s, e)| {
                if e < alloc_size {
                    return None;
                }
                let cand = Self::align_down(e - alloc_size, align);
                (cand >= s).then_some(cand)
            }),
            PSP_SMEM_ADDR => {
                let target = addr_or_align & !0x3F;
                let target_end = target.saturating_add(alloc_size);
                gaps.iter()
                    .any(|&(s, e)| target >= s && target_end <= e)
                    .then_some(target)
            }
            _ => return SCE_KERNEL_ERROR_ILLEGAL_ARGUMENT,
        };

        let Some(addr) = chosen_addr else {
            return SCE_KERNEL_ERROR_NO_MEMORY;
        };

        let uid = self.next_uid;
        self.next_uid = self.next_uid.saturating_add(1);
        self.blocks.push(MemBlock {
            uid,
            partition_id,
            name: name.to_string(),
            addr,
            size: alloc_size,
        });
        self.blocks.sort_by_key(|b| b.addr);
        uid
    }

    /// Implements `sceKernelFreePartitionMemory(blockid)`.
    pub fn free_partition_memory(&mut self, uid: i32) -> i32 {
        if let Some(pos) = self.blocks.iter().position(|b| b.uid == uid) {
            self.blocks.remove(pos);
            0
        } else {
            SCE_KERNEL_ERROR_UNKNOWN_UID
        }
    }

    /// Implements `sceKernelGetBlockHeadAddr(blockid)`.
    pub fn get_block_head_addr(&self, uid: i32) -> u32 {
        self.blocks
            .iter()
            .find(|b| b.uid == uid)
            .map_or(0, |b| b.addr)
    }

    /// Implements `sceKernelMaxFreeMemSize()` (largest contiguous free block in User Partition 2).
    pub fn max_free_mem_size(&self) -> u32 {
        self.free_gaps(2)
            .into_iter()
            .map(|(s, e)| e.saturating_sub(s))
            .max()
            .unwrap_or(0)
    }

    /// Implements `sceKernelTotalFreeMemSize()` (sum of free gaps in User Partition 2).
    pub fn total_free_mem_size(&self) -> u32 {
        self.free_gaps(2)
            .into_iter()
            .map(|(s, e)| e.saturating_sub(s))
            .fold(0u32, u32::saturating_add)
    }
}
