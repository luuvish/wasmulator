// SPDX-License-Identifier: MIT
//! Clean-room sparse 4 KiB Copy-on-Write (`WCOV`) [`BlockStorage`] overlay for
//! writable NEC PC-9801 / PC-9821 SASI/IDE hard disk images (`.hdi`/`.nhd`/`.thd`).
//!
//! Wraps any immutable base [`BlockStorage`] (including `>64 MiB` `FileReaderSync`
//! or LRU-cached host streaming storage) so guest writes are stored strictly in a
//! sparse `BTreeMap<u64, Box<[u8; 4096]>>` with deterministic `WCOV` binary
//! import/export and CRC32C integrity verification.

use std::collections::BTreeMap;

use wasmulator_core_api::{BlockStorage, StorageError};
use wasmulator_runtime_common::crc32c;

/// Sparse Copy-on-Write overlay container magic (`"WCOV"`).
pub const WCOV_MAGIC: [u8; 4] = *b"WCOV";
/// Current `WCOV` container format version.
pub const WCOV_VERSION: u16 = 1;
/// Fixed CoW block granularity (`4 KiB`).
pub const COW_BLOCK_SIZE: usize = 4096;
/// Fixed `WCOV` header size in bytes (`4 + 2 + 2 + 4 + 8 + 4 = 24`).
pub const WCOV_HEADER_BYTES: usize = 24;
/// Fixed `WCOV` entry size (`8-byte LE block index + 4096-byte block`).
pub const WCOV_ENTRY_BYTES: usize = 8 + COW_BLOCK_SIZE;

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

/// Sparse 4 KiB Copy-on-Write [`BlockStorage`] wrapping an immutable base storage.
pub struct CowBlockStorage {
    base: Box<dyn BlockStorage>,
    blocks: BTreeMap<u64, Box<[u8; COW_BLOCK_SIZE]>>,
    dirty: bool,
}

impl CowBlockStorage {
    /// Wraps an immutable `base` storage inside a clean empty CoW overlay.
    pub fn new(base: Box<dyn BlockStorage>) -> Self {
        Self {
            base,
            blocks: BTreeMap::new(),
            dirty: false,
        }
    }

    /// Number of modified 4 KiB blocks currently stored in the sparse overlay.
    #[inline]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Clears all sparse overlay blocks and resets dirty state.
    pub fn clear_overlay(&mut self) {
        self.blocks.clear();
        self.dirty = false;
    }

    /// Returns telemetry matching `pc98_cow_stats_json()`.
    pub fn stats(&self) -> CowOverlayStats {
        let dirty_blocks = self.blocks.len().min(u32::MAX as usize) as u32;
        let total_overlay_bytes = if self.blocks.is_empty() {
            0
        } else {
            (WCOV_HEADER_BYTES + self.blocks.len() * WCOV_ENTRY_BYTES + 4).min(u32::MAX as usize)
                as u32
        };
        CowOverlayStats {
            mounted: true,
            dirty_blocks,
            total_overlay_bytes,
            base_size_bytes: self.base.len(),
        }
    }

    /// Exports the sparse CoW overlay as a deterministic `WCOV` binary blob with CRC32C.
    ///
    /// Returns an empty `Vec<u8>` when zero blocks have been modified.
    pub fn export_overlay_bytes(&self) -> Vec<u8> {
        if self.blocks.is_empty() {
            return Vec::new();
        }
        let block_count = self.blocks.len() as u32;
        let total = WCOV_HEADER_BYTES + self.blocks.len() * WCOV_ENTRY_BYTES + 4;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&WCOV_MAGIC);
        out.extend_from_slice(&WCOV_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(COW_BLOCK_SIZE as u32).to_le_bytes());
        out.extend_from_slice(&self.base.len().to_le_bytes());
        out.extend_from_slice(&block_count.to_le_bytes());

        for (&block_idx, block_data) in &self.blocks {
            out.extend_from_slice(&block_idx.to_le_bytes());
            out.extend_from_slice(block_data.as_slice());
        }

        let checksum = crc32c(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Replaces the active sparse overlay from `WCOV` binary bytes.
    ///
    /// Passing empty `bytes` resets the overlay cleanly to 0 dirty blocks.
    pub fn import_overlay_bytes(&mut self, bytes: &[u8]) -> Result<(), StorageError> {
        if bytes.is_empty() {
            self.clear_overlay();
            return Ok(());
        }
        if bytes.len() < WCOV_HEADER_BYTES + 4 {
            return Err(StorageError::CorruptedData(String::from(
                "WCOV overlay shorter than header+CRC",
            )));
        }
        if bytes[0..4] != WCOV_MAGIC {
            return Err(StorageError::CorruptedData(String::from(
                "invalid WCOV magic",
            )));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != WCOV_VERSION {
            return Err(StorageError::CorruptedData(format!(
                "unsupported WCOV version {version}"
            )));
        }
        let block_size = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if block_size != COW_BLOCK_SIZE {
            return Err(StorageError::CorruptedData(format!(
                "unsupported WCOV block size {block_size} (expected {COW_BLOCK_SIZE})"
            )));
        }
        let base_size = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
        if base_size != 0 && base_size != self.base.len() {
            return Err(StorageError::CorruptedData(format!(
                "WCOV overlay base size {base_size} does not match mounted image size {}",
                self.base.len()
            )));
        }
        let block_count = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        let expected_len =
            WCOV_HEADER_BYTES
                .checked_add(block_count.checked_mul(WCOV_ENTRY_BYTES).ok_or_else(|| {
                    StorageError::CorruptedData(String::from("WCOV length overflow"))
                })?)
                .and_then(|v| v.checked_add(4))
                .ok_or_else(|| StorageError::CorruptedData(String::from("WCOV length overflow")))?;

        if bytes.len() != expected_len {
            return Err(StorageError::CorruptedData(format!(
                "WCOV overlay length {} does not match expected {expected_len}",
                bytes.len()
            )));
        }

        let payload_end = bytes.len() - 4;
        let expected_crc = u32::from_le_bytes(bytes[payload_end..].try_into().unwrap());
        let actual_crc = crc32c(&bytes[..payload_end]);
        if actual_crc != expected_crc {
            return Err(StorageError::CorruptedData(format!(
                "WCOV CRC32C mismatch (expected 0x{expected_crc:08X}, got 0x{actual_crc:08X})"
            )));
        }

        let max_blocks = self.base.len().div_ceil(COW_BLOCK_SIZE as u64);
        let mut parsed = BTreeMap::new();
        let mut cursor = WCOV_HEADER_BYTES;
        for _ in 0..block_count {
            let block_idx = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
            if block_idx >= max_blocks {
                return Err(StorageError::CorruptedData(format!(
                    "WCOV block index {block_idx} exceeds base image block count {max_blocks}"
                )));
            }
            cursor += 8;
            let mut block = Box::new([0u8; COW_BLOCK_SIZE]);
            block.copy_from_slice(&bytes[cursor..cursor + COW_BLOCK_SIZE]);
            cursor += COW_BLOCK_SIZE;
            parsed.insert(block_idx, block);
        }

        self.blocks = parsed;
        self.dirty = false;
        Ok(())
    }

    fn load_base_block(
        &mut self,
        block_idx: u64,
    ) -> Result<Box<[u8; COW_BLOCK_SIZE]>, StorageError> {
        let mut buf = Box::new([0u8; COW_BLOCK_SIZE]);
        let start = block_idx.saturating_mul(COW_BLOCK_SIZE as u64);
        let total = self.base.len();
        if start < total {
            let avail = ((total - start).min(COW_BLOCK_SIZE as u64)) as usize;
            self.base.read_exact_at(start, &mut buf[..avail])?;
        }
        Ok(buf)
    }
}

impl BlockStorage for CowBlockStorage {
    #[inline]
    fn len(&self) -> u64 {
        self.base.len()
    }

    #[inline]
    fn is_writable(&self) -> bool {
        true
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        let total = self.base.len();
        if offset > total {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: total,
            });
        }
        if out.is_empty() || offset == total {
            return Ok(0);
        }

        let target = out.len().min((total - offset) as usize);
        let mut done = 0usize;
        while done < target {
            let cur = offset + done as u64;
            let block_idx = cur / COW_BLOCK_SIZE as u64;
            let in_block = (cur % COW_BLOCK_SIZE as u64) as usize;
            let take = (target - done).min(COW_BLOCK_SIZE - in_block);

            if let Some(overlay) = self.blocks.get(&block_idx) {
                out[done..done + take].copy_from_slice(&overlay[in_block..in_block + take]);
            } else {
                self.base.read_exact_at(cur, &mut out[done..done + take])?;
            }
            done += take;
        }
        Ok(done)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        let total = self.base.len();
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: total,
            })?;
        if end > total {
            return Err(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: total,
            });
        }
        if data.is_empty() {
            return Ok(0);
        }

        let mut done = 0usize;
        while done < data.len() {
            let cur = offset + done as u64;
            let block_idx = cur / COW_BLOCK_SIZE as u64;
            let in_block = (cur % COW_BLOCK_SIZE as u64) as usize;
            let take = (data.len() - done).min(COW_BLOCK_SIZE - in_block);

            if !self.blocks.contains_key(&block_idx) {
                let base_copy = self.load_base_block(block_idx)?;
                self.blocks.insert(block_idx, base_copy);
            }
            let block = self
                .blocks
                .get_mut(&block_idx)
                .expect("overlay block must exist");
            block[in_block..in_block + take].copy_from_slice(&data[done..done + take]);
            done += take;
        }
        self.dirty = true;
        Ok(data.len())
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.dirty = false;
        Ok(())
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::MemoryBlockStorage;

    #[test]
    fn cow_overlay_sparse_writes_and_wcov_roundtrip() {
        let mut base_bytes = vec![0x11u8; 32 * 1024];
        base_bytes[4096..8192].fill(0x22);
        let base = Box::new(MemoryBlockStorage::new_read_only(base_bytes.clone()));
        let mut cow = CowBlockStorage::new(base);

        assert!(!cow.is_dirty());
        assert_eq!(cow.export_overlay_bytes(), Vec::<u8>::new());

        // Cross-block write spanning block 0 and block 1
        cow.write_at(4094, &[0xAA, 0xBB, 0xCC, 0xDD]).unwrap();
        assert!(cow.is_dirty());
        assert_eq!(cow.block_count(), 2);

        let mut check = [0u8; 6];
        cow.read_exact_at(4093, &mut check).unwrap();
        assert_eq!(check, [0x11, 0xAA, 0xBB, 0xCC, 0xDD, 0x22]);

        let exported = cow.export_overlay_bytes();
        assert_eq!(&exported[0..4], b"WCOV");

        // Import onto a fresh base image and confirm identical readback
        let fresh_base = Box::new(MemoryBlockStorage::new_read_only(base_bytes));
        let mut cow2 = CowBlockStorage::new(fresh_base);
        cow2.import_overlay_bytes(&exported).unwrap();
        assert!(!cow2.is_dirty());
        assert_eq!(cow2.block_count(), 2);

        let mut check2 = [0u8; 6];
        cow2.read_exact_at(4093, &mut check2).unwrap();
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
