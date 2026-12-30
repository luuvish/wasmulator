// SPDX-License-Identifier: MIT
//! Clean-room sparse 4 KiB Copy-on-Write (`WCOV`) [`BlockStorage`] overlay for
//! writable NEC PC-9801 / PC-9821 SASI/IDE hard disk images (`.hdi`/`.nhd`/`.thd`).
//!
//! Delegates directly to the canonical 32-byte-header + embedded CRC32C `WCOV` v1
//! codec in [`wasmulator_runtime_common::CowBlockStorage`], ensuring 100% binary
//! interoperability across `sys-pc98`, `runtime-common`, `sys-x68k`, and
//! `apps/web/src/storage/cow-overlay.ts`.

use wasmulator_core_api::{BlockStorage, StorageError};
use wasmulator_runtime_common::{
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

/// Telemetry summary exposed via `WasmulatorPc98::pc98_cow_stats_json`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CowOverlayStats {
    pub mounted: bool,
    pub dirty_blocks: u32,
    pub total_overlay_bytes: u32,
    pub base_size_bytes: u64,
}

impl CowOverlayStats {
    /// Serializes telemetry matching the locked Web UI JSON schema:
    /// `{"mounted":bool,"dirtyBlocks":u32,"totalOverlayBytes":u32,"baseSizeBytes":u64}`.
    pub fn to_json_string(self) -> String {
        format!(
            "{{\"mounted\":{},\"dirtyBlocks\":{},\"totalOverlayBytes\":{},\"baseSizeBytes\":{}}}",
            self.mounted, self.dirty_blocks, self.total_overlay_bytes, self.base_size_bytes
        )
    }
}

/// Sparse 4 KiB Copy-on-Write [`BlockStorage`] wrapping an immutable base storage
/// via the canonical [`wasmulator_runtime_common::CowBlockStorage`] `WCOV` v1 codec.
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

    /// Returns telemetry matching `pc98_cow_stats_json()`.
    pub fn stats(&self) -> CowOverlayStats {
        let count = self.inner.dirty_block_count();
        let dirty_blocks = count.min(u32::MAX as usize) as u32;
        let total_overlay_bytes = if count == 0 {
            0
        } else {
            (WCOV_HEADER_BYTES + count * WCOV_ENTRY_HEADER_BYTES + self.inner.overlay_bytes())
                .min(u32::MAX as usize) as u32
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
    /// `runtime-common::CowBlockStorage` and `apps/web/src/storage/cow-overlay.ts`.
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

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::MemoryBlockStorage;
    use wasmulator_runtime_common::WcovHeader;

    #[test]
    fn cow_overlay_sparse_writes_and_canonical_32b_wcov_roundtrip() {
        let mut base_bytes = vec![0x11u8; 32 * 1024];
        base_bytes[4096..8192].fill(0x22);
        let base = Box::new(MemoryBlockStorage::new_read_only(base_bytes.clone()));
        let mut cow = CowBlockStorage::new(base);

        assert!(!cow.is_dirty());
        assert_eq!(cow.export_overlay_bytes(), Vec::<u8>::new());
        assert_eq!(cow.stats().total_overlay_bytes, 0);

        // Cross-block write spanning block 0 and block 1
        cow.write_at(4094, &[0xAA, 0xBB, 0xCC, 0xDD]).unwrap();
        assert!(cow.is_dirty());
        assert_eq!(cow.block_count(), 2);

        let mut check = [0u8; 6];
        cow.read_exact_at(4093, &mut check).unwrap();
        assert_eq!(check, [0x11, 0xAA, 0xBB, 0xCC, 0xDD, 0x22]);

        let exported = cow.export_overlay_bytes();
        assert_eq!(&exported[0..4], b"WCOV");
        assert_eq!(exported.len(), 32 + 2 * (12 + 4096));
        assert_eq!(cow.stats().total_overlay_bytes as usize, exported.len());

        // Verify canonical 32-byte WCOV v1 header parses cleanly in `runtime-common`!
        let hdr = WcovHeader::from_bytes(&exported).unwrap();
        assert_eq!(hdr.version, 1);
        assert_eq!(hdr.flags, 0);
        assert_eq!(hdr.block_size, 4096);
        assert_eq!(hdr.base_len, base_bytes.len() as u64);
        assert_eq!(hdr.block_count, 2);
        assert_eq!(hdr.uncompressed_payload_len, (2 * (12 + 4096)) as u32);

        // Import onto a fresh base image and confirm identical readback
        let fresh_base = Box::new(MemoryBlockStorage::new_read_only(base_bytes.clone()));
        let mut cow2 = CowBlockStorage::new(fresh_base);
        cow2.import_overlay_bytes(&exported).unwrap();
        assert!(!cow2.is_dirty());
        assert_eq!(cow2.block_count(), 2);

        let mut check2 = [0u8; 6];
        cow2.read_exact_at(4093, &mut check2).unwrap();
        assert_eq!(check2, [0x11, 0xAA, 0xBB, 0xCC, 0xDD, 0x22]);

        // Also accept LZ4-compressed canonical WCOV v1 produced by `runtime-common::CowBlockStorage`
        let mut shared = SharedCowBlockStorage::new(Box::new(MemoryBlockStorage::new_read_only(
            base_bytes.clone(),
        )));
        shared.import_overlay(&exported).unwrap();
        let compressed = shared.export_overlay();
        assert_eq!(WcovHeader::from_bytes(&compressed).unwrap().flags, 1);
        let mut cow3 =
            CowBlockStorage::new(Box::new(MemoryBlockStorage::new_read_only(base_bytes)));
        cow3.import_overlay_bytes(&compressed).unwrap();
        cow3.read_exact_at(4093, &mut check2).unwrap();
        assert_eq!(check2, [0x11, 0xAA, 0xBB, 0xCC, 0xDD, 0x22]);

        // Corrupt CRC rejected cleanly
        let mut bad = exported.clone();
        bad[100] ^= 0xFF;
        assert!(cow2.import_overlay_bytes(&bad).is_err());

        // Empty slice resets overlay cleanly
        cow2.import_overlay_bytes(&[]).unwrap();
        assert_eq!(cow2.block_count(), 0);
        cow2.read_exact_at(4093, &mut check2).unwrap();
        assert_eq!(check2, [0x11, 0x11, 0x11, 0x22, 0x22, 0x22]);
    }
}
