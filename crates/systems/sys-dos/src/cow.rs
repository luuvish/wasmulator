// SPDX-License-Identifier: MIT
//! Clean-room sparse 4 KiB Copy-on-Write (`WCOV` v1) [`BlockStorage`] overlay for
//! writable IBM PC / MS-DOS IDE hard disk images (`.img` / `.vhd`).
//!
//! Delegates directly to [`wasmulator_runtime::CowBlockStorage`], ensuring 100%
//! binary compatibility across `sys-dos`, `wasmulator-runtime`, and
//! `apps/web/src/storage/cow-overlay.ts`.

use wasmulator_core_api::{BlockStorage, StorageError};
use wasmulator_runtime::{
    CowBlockStorage as SharedCowBlockStorage, DEFAULT_COW_BLOCK_SIZE, WCOV_FORMAT_VERSION,
    WCOV_HEADER_LEN, WCOV_MAGIC as SHARED_WCOV_MAGIC,
};

/// Sparse Copy-on-Write overlay container magic (`"WCOV"`).
pub const WCOV_MAGIC: [u8; 4] = SHARED_WCOV_MAGIC;
/// Current `WCOV` container format version (`1`).
pub const WCOV_VERSION: u16 = WCOV_FORMAT_VERSION;
/// Fixed CoW block granularity (`4 KiB`).
pub const COW_BLOCK_SIZE: usize = DEFAULT_COW_BLOCK_SIZE;
/// Canonical 32-byte `WCOV` v1 header size in bytes.
pub const WCOV_HEADER_BYTES: usize = WCOV_HEADER_LEN;
/// Per-block entry header size inside the `WCOV` v1 payload (`u64 block_index + u32 data_len`).
pub const WCOV_ENTRY_HEADER_BYTES: usize = 12;

/// Telemetry summary exposed via `WasmulatorDos::dos_cow_stats_json`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CowOverlayStats {
    pub mounted: bool,
    pub dirty_blocks: u32,
    pub total_overlay_bytes: u64,
    pub base_size_bytes: u64,
}

impl CowOverlayStats {
    /// Serializes telemetry matching the locked Web UI JSON schema (`#12`):
    /// `{"mounted":bool,"dirtyBlocks":u32,"totalOverlayBytes":u64,"baseSizeBytes":u64}`.
    pub fn to_json_string(self) -> String {
        format!(
            "{{\"mounted\":{},\"dirtyBlocks\":{},\"totalOverlayBytes\":{},\"baseSizeBytes\":{}}}",
            self.mounted, self.dirty_blocks, self.total_overlay_bytes, self.base_size_bytes
        )
    }
}

/// Sparse 4 KiB Copy-on-Write [`BlockStorage`] wrapping an immutable base storage
/// via the canonical [`wasmulator_runtime::CowBlockStorage`] `WCOV` v1 codec.
pub struct CowBlockStorage {
    inner: SharedCowBlockStorage,
}

impl CowBlockStorage {
    /// Wraps an immutable `base` storage inside a clean empty CoW overlay.
    pub fn new(base: Box<dyn BlockStorage>) -> Self {
        Self {
            inner: SharedCowBlockStorage::new(base),
        }
    }

    /// Number of modified 4 KiB blocks currently stored in the sparse overlay.
    #[inline]
    pub fn block_count(&self) -> usize {
        self.inner.dirty_block_count()
    }

    /// Clears all sparse overlay blocks and resets dirty state.
    pub fn clear_overlay(&mut self) {
        self.inner.reset_overlay();
    }

    /// Returns telemetry matching `dos_cow_stats_json()`.
    pub fn stats(&self) -> CowOverlayStats {
        let count = self.inner.dirty_block_count();
        let dirty_blocks = count.min(u32::MAX as usize) as u32;
        let total_overlay_bytes = if count == 0 {
            0
        } else {
            (WCOV_HEADER_BYTES as u64)
                + (count as u64) * (WCOV_ENTRY_HEADER_BYTES as u64)
                + (self.inner.overlay_bytes() as u64)
        };
        CowOverlayStats {
            mounted: true,
            dirty_blocks,
            total_overlay_bytes,
            base_size_bytes: self.inner.base_len(),
        }
    }

    /// Exports the sparse CoW overlay as a canonical 32-byte-header `WCOV` v1 binary blob
    /// (`flags = 0` uncompressed, embedded CRC32C) compatible with both
    /// `wasmulator-runtime::CowBlockStorage` and `apps/web/src/storage/cow-overlay.ts`.
    ///
    /// Returns an empty `Vec<u8>` when zero blocks have been modified.
    pub fn export_overlay_bytes(&self) -> Vec<u8> {
        if self.inner.dirty_block_count() == 0 {
            return Vec::new();
        }
        self.inner.export_overlay_with_compression(false)
    }

    /// Replaces the active sparse overlay from canonical 32-byte-header `WCOV` v1 binary bytes
    /// (supporting both `flags = 0` uncompressed and `flags = 1` LZ4-compressed payloads).
    ///
    /// Passing empty `bytes` resets the overlay cleanly to 0 dirty blocks.
    pub fn import_overlay_bytes(&mut self, bytes: &[u8]) -> Result<(), StorageError> {
        if bytes.is_empty() {
            self.inner.reset_overlay();
            return Ok(());
        }
        self.inner.import_overlay(bytes)
    }
}

impl BlockStorage for CowBlockStorage {
    #[inline]
    fn len(&self) -> u64 {
        self.inner.len()
    }

    #[inline]
    fn is_writable(&self) -> bool {
        self.inner.is_writable()
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        self.inner.read_at(offset, out)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        self.inner.write_at(offset, data)
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.inner.flush()
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.inner.is_dirty()
    }
}
