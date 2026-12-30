// SPDX-License-Identifier: MIT
//! Shared sparse Copy-on-Write [`BlockStorage`] overlay for `>64 MiB` writable retro-PC HDDs
//! (Sharp X68000/X68030 `.hdf`/`.hds` SASI/SCSI, NEC PC-9801/PC-9821 `.hdi`/`.nhd`, etc.).
//!
//! Wraps an immutable base `Box<dyn BlockStorage>` (e.g. Web Worker `FileReaderSync`, OPFS
//! `FileSystemSyncAccessHandle`, or native `FileBlockStorage` behind an `LruBlockCache`) so
//! multi-hundred-MiB HDD images boot instantaneously with zero whole-image RAM duplication.
//! Only blocks actually modified by guest writes are allocated in an in-memory sparse
//! `BTreeMap<u64, Vec<u8>>` overlay and persisted via the compact `WCOV` binary container format
//! (CRC32C verified, optionally LZ4 compressed).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use wasmulator_core_api::{BlockStorage, StorageError};

use crate::hash::crc32c;

/// 4-byte `WCOV` Copy-on-Write overlay container magic (`0x57, 0x43, 0x4F, 0x56`).
pub const WCOV_MAGIC: [u8; 4] = *b"WCOV";
/// Current `WCOV` container format version.
pub const WCOV_FORMAT_VERSION: u16 = 1;
/// Exact fixed `WCOV` binary header size in bytes.
pub const WCOV_HEADER_LEN: usize = 32;
/// Header flag bit 0: payload is compressed with `lz4_flex` raw block compression.
pub const WCOV_FLAG_LZ4_COMPRESSED: u16 = 1 << 0;
/// Hard safety cap on uncompressed `WCOV` payload length (256 MiB) to guard against corrupt files.
pub const WCOV_MAX_UNCOMPRESSED_BYTES: usize = 256 * 1024 * 1024;

/// Default CoW overlay block size (4 KiB).
pub const DEFAULT_COW_BLOCK_SIZE: usize = 4_096;
/// Large CoW overlay block size (64 KiB, aligned with `LRU_BLOCK_SIZE`).
pub const LARGE_COW_BLOCK_SIZE: usize = 65_536;
/// Minimum allowed power-of-two CoW block size (512 B).
pub const MIN_COW_BLOCK_SIZE: usize = 512;
/// Maximum allowed power-of-two CoW block size (1 MiB).
pub const MAX_COW_BLOCK_SIZE: usize = 1024 * 1024;

/// Per-block entry header size inside the uncompressed `WCOV` payload (`block_index: u64` + `len: u32`).
const WCOV_ENTRY_HEADER_LEN: usize = 12;

/// Parsed 32-byte `WCOV` sparse overlay container header.
///
/// ```text
/// Offset  Size  Field
/// 0       4     Magic: b"WCOV"
/// 4       2     Format version (u16 LE, currently 1)
/// 6       2     Flags (u16 LE: bit 0 = LZ4 compressed payload)
/// 8       4     block_size (u32 LE, power-of-two in 512..=1_048_576)
/// 12      8     base_len (u64 LE, byte length of the immutable base image)
/// 20      4     block_count (u32 LE, number of dirty blocks in payload)
/// 24      4     uncompressed_payload_len (u32 LE)
/// 28      4     payload_crc32c (u32 LE, CRC32C of uncompressed payload)
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WcovHeader {
    pub version: u16,
    pub flags: u16,
    pub block_size: u32,
    pub base_len: u64,
    pub block_count: u32,
    pub uncompressed_payload_len: u32,
    pub payload_crc32c: u32,
}

impl WcovHeader {
    #[inline]
    pub const fn is_compressed(&self) -> bool {
        (self.flags & WCOV_FLAG_LZ4_COMPRESSED) != 0
    }

    pub fn to_bytes(&self) -> [u8; WCOV_HEADER_LEN] {
        let mut out = [0u8; WCOV_HEADER_LEN];
        out[0..4].copy_from_slice(&WCOV_MAGIC);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.block_size.to_le_bytes());
        out[12..20].copy_from_slice(&self.base_len.to_le_bytes());
        out[20..24].copy_from_slice(&self.block_count.to_le_bytes());
        out[24..28].copy_from_slice(&self.uncompressed_payload_len.to_le_bytes());
        out[28..32].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, StorageError> {
        if raw.len() < WCOV_HEADER_LEN {
            return Err(StorageError::CorruptedData(format!(
                "WCOV header truncated: got {} bytes, need {WCOV_HEADER_LEN}",
                raw.len()
            )));
        }
        if raw[0..4] != WCOV_MAGIC {
            return Err(StorageError::CorruptedData(String::from(
                "invalid WCOV overlay magic",
            )));
        }
        let version = u16::from_le_bytes([raw[4], raw[5]]);
        if version != WCOV_FORMAT_VERSION {
            return Err(StorageError::CorruptedData(format!(
                "unsupported WCOV overlay version {version}"
            )));
        }
        let flags = u16::from_le_bytes([raw[6], raw[7]]);
        if (flags & !WCOV_FLAG_LZ4_COMPRESSED) != 0 {
            return Err(StorageError::CorruptedData(format!(
                "unsupported WCOV overlay flags 0x{flags:04X}"
            )));
        }
        let block_size = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        validate_block_size(block_size as usize)?;
        let base_len = u64::from_le_bytes([
            raw[12], raw[13], raw[14], raw[15], raw[16], raw[17], raw[18], raw[19],
        ]);
        let block_count = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
        let uncompressed_payload_len = u32::from_le_bytes([raw[24], raw[25], raw[26], raw[27]]);
        let payload_crc32c = u32::from_le_bytes([raw[28], raw[29], raw[30], raw[31]]);

        Ok(Self {
            version,
            flags,
            block_size,
            base_len,
            block_count,
            uncompressed_payload_len,
            payload_crc32c,
        })
    }
}

fn validate_block_size(block_size: usize) -> Result<(), StorageError> {
    if !(MIN_COW_BLOCK_SIZE..=MAX_COW_BLOCK_SIZE).contains(&block_size)
        || !block_size.is_power_of_two()
    {
        return Err(StorageError::CorruptedData(format!(
            "invalid CoW block size {block_size} (expected power of two in {MIN_COW_BLOCK_SIZE}..={MAX_COW_BLOCK_SIZE})"
        )));
    }
    Ok(())
}

/// Sparse Copy-on-Write [`BlockStorage`] wrapping an immutable base image.
///
/// - Clean reads fall straight through to `base` without copying the base image into RAM.
/// - Writes mutate only touched power-of-two blocks (default `4096` B, also supporting `65536` B)
///   in an in-memory sparse `BTreeMap<u64, Vec<u8>>`.
/// - Persists cleanly via the `WCOV` binary overlay format (`export_overlay` / `import_overlay`).
pub struct CowBlockStorage {
    base: Box<dyn BlockStorage>,
    base_len: u64,
    block_size: usize,
    block_shift: u32,
    block_mask: u64,
    overlay: BTreeMap<u64, Vec<u8>>,
    dirty: bool,
}

impl CowBlockStorage {
    /// Creates a new CoW overlay wrapping immutable `base` with the default `4096`-byte block size.
    pub fn new(base: Box<dyn BlockStorage>) -> Self {
        let base_len = base.len();
        Self {
            base,
            base_len,
            block_size: DEFAULT_COW_BLOCK_SIZE,
            block_shift: DEFAULT_COW_BLOCK_SIZE.trailing_zeros(),
            block_mask: (DEFAULT_COW_BLOCK_SIZE as u64) - 1,
            overlay: BTreeMap::new(),
            dirty: false,
        }
    }

    /// Creates a new CoW overlay wrapping immutable `base` with an explicit power-of-two
    /// `block_size` (e.g. `4096` or `65536`, within `512..=1_048_576`).
    pub fn with_block_size(
        base: Box<dyn BlockStorage>,
        block_size: usize,
    ) -> Result<Self, StorageError> {
        validate_block_size(block_size)?;
        let base_len = base.len();
        Ok(Self {
            base,
            base_len,
            block_size,
            block_shift: block_size.trailing_zeros(),
            block_mask: (block_size as u64) - 1,
            overlay: BTreeMap::new(),
            dirty: false,
        })
    }

    /// Configured CoW block size in bytes.
    #[inline]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Immutable base image byte length.
    #[inline]
    pub const fn base_len(&self) -> u64 {
        self.base_len
    }

    /// Number of modified blocks currently stored in the sparse CoW overlay.
    #[inline]
    pub fn dirty_block_count(&self) -> usize {
        self.overlay.len()
    }

    /// Total payload bytes currently allocated in the sparse CoW overlay.
    #[inline]
    pub fn overlay_bytes(&self) -> usize {
        self.overlay.values().map(Vec::len).sum()
    }

    /// Returns `true` if `block_index` has been modified in the CoW overlay.
    #[inline]
    pub fn is_block_dirty(&self, block_index: u64) -> bool {
        self.overlay.contains_key(&block_index)
    }

    /// Marks the overlay as persisted (clears [`BlockStorage::is_dirty`]) after the host has
    /// durably saved [`Self::export_overlay`] to OPFS or disk, while retaining all overlay data.
    #[inline]
    pub fn mark_persisted(&mut self) {
        self.dirty = false;
    }

    /// Discards all overlay blocks, reverting reads to the clean immutable base image.
    pub fn reset_overlay(&mut self) {
        self.overlay.clear();
        self.dirty = false;
    }

    /// Borrows the underlying immutable base [`BlockStorage`].
    #[inline]
    pub fn base(&self) -> &dyn BlockStorage {
        self.base.as_ref()
    }

    /// Consumes this wrapper and returns the immutable base [`BlockStorage`].
    #[inline]
    pub fn into_base(self) -> Box<dyn BlockStorage> {
        self.base
    }

    /// Exact byte length of `block_index` (equals `block_size`, or shorter for a trailing
    /// partial block when `base_len` is not a multiple of `block_size`).
    #[inline]
    fn expected_block_len(&self, block_index: u64) -> Option<usize> {
        let start = block_index.checked_mul(self.block_size as u64)?;
        if start >= self.base_len {
            return None;
        }
        let rem = self.base_len - start;
        Some(rem.min(self.block_size as u64) as usize)
    }

    /// Serializes all modified overlay blocks into the sparse `WCOV` binary container format
    /// (LZ4-compressed with CRC32C integrity check).
    pub fn export_overlay(&self) -> Vec<u8> {
        self.export_overlay_with_compression(true)
    }

    /// Serializes all modified overlay blocks into the sparse `WCOV` binary container format,
    /// with caller-controlled LZ4 compression (`compress = true` for compact OPFS/disk storage).
    pub fn export_overlay_with_compression(&self, compress: bool) -> Vec<u8> {
        let payload_len: usize = self
            .overlay
            .values()
            .map(|b| WCOV_ENTRY_HEADER_LEN + b.len())
            .sum();
        let mut payload = Vec::with_capacity(payload_len);
        // `BTreeMap` iterates in strictly ascending `block_index` order.
        for (&block_index, block_bytes) in &self.overlay {
            payload.extend_from_slice(&block_index.to_le_bytes());
            payload.extend_from_slice(&(block_bytes.len() as u32).to_le_bytes());
            payload.extend_from_slice(block_bytes);
        }

        let checksum = crc32c(&payload);
        let (flags, body) = if compress && !payload.is_empty() {
            (
                WCOV_FLAG_LZ4_COMPRESSED,
                lz4_flex::block::compress(&payload),
            )
        } else {
            (0u16, payload)
        };

        let header = WcovHeader {
            version: WCOV_FORMAT_VERSION,
            flags,
            block_size: self.block_size as u32,
            base_len: self.base_len,
            block_count: self.overlay.len() as u32,
            uncompressed_payload_len: payload_len as u32,
            payload_crc32c: checksum,
        };

        let mut out = Vec::with_capacity(WCOV_HEADER_LEN + body.len());
        out.extend_from_slice(&header.to_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// Validates and restores a sparse `WCOV` overlay blob exported by [`Self::export_overlay`].
    ///
    /// Performs full header, `block_size`, `base_len`, CRC32C, ordering, and bounds verification
    /// before atomically replacing the in-memory overlay (leaving existing state untouched on
    /// error) and marks the restored overlay as clean/persisted.
    pub fn import_overlay(&mut self, bytes: &[u8]) -> Result<(), StorageError> {
        let header = WcovHeader::from_bytes(bytes)?;
        if header.block_size as usize != self.block_size {
            return Err(StorageError::CorruptedData(format!(
                "WCOV block_size mismatch: overlay has {}, storage expects {}",
                header.block_size, self.block_size
            )));
        }
        if header.base_len != self.base_len {
            return Err(StorageError::CorruptedData(format!(
                "WCOV base_len mismatch: overlay has {}, base has {}",
                header.base_len, self.base_len
            )));
        }

        let expected_len = header.uncompressed_payload_len as usize;
        if expected_len > WCOV_MAX_UNCOMPRESSED_BYTES {
            return Err(StorageError::CorruptedData(format!(
                "WCOV payload length {expected_len} exceeds safety cap {WCOV_MAX_UNCOMPRESSED_BYTES}"
            )));
        }

        let body = &bytes[WCOV_HEADER_LEN..];
        let payload = if header.is_compressed() {
            if expected_len == 0 {
                if !body.is_empty() {
                    return Err(StorageError::CorruptedData(String::from(
                        "WCOV compressed payload non-empty for zero uncompressed length",
                    )));
                }
                Vec::new()
            } else {
                lz4_flex::block::decompress(body, expected_len).map_err(|e| {
                    StorageError::CorruptedData(format!("WCOV lz4 decompression failed: {e}"))
                })?
            }
        } else {
            if body.len() != expected_len {
                return Err(StorageError::CorruptedData(format!(
                    "WCOV uncompressed payload length mismatch: got {}, expected {expected_len}",
                    body.len()
                )));
            }
            body.to_vec()
        };

        if payload.len() != expected_len {
            return Err(StorageError::CorruptedData(format!(
                "WCOV decompressed length mismatch: got {}, expected {expected_len}",
                payload.len()
            )));
        }

        let actual_crc = crc32c(&payload);
        if actual_crc != header.payload_crc32c {
            return Err(StorageError::CorruptedData(format!(
                "WCOV CRC32C mismatch: expected 0x{:08X}, got 0x{actual_crc:08X}",
                header.payload_crc32c
            )));
        }

        let mut parsed = BTreeMap::new();
        let mut cursor = 0usize;
        let mut prev_block_index: Option<u64> = None;

        for entry_idx in 0..header.block_count {
            let hdr_end = cursor
                .checked_add(WCOV_ENTRY_HEADER_LEN)
                .ok_or_else(|| StorageError::CorruptedData(String::from("WCOV entry overflow")))?;
            if hdr_end > payload.len() {
                return Err(StorageError::CorruptedData(format!(
                    "WCOV entry {entry_idx} header truncated"
                )));
            }
            let block_index = u64::from_le_bytes([
                payload[cursor],
                payload[cursor + 1],
                payload[cursor + 2],
                payload[cursor + 3],
                payload[cursor + 4],
                payload[cursor + 5],
                payload[cursor + 6],
                payload[cursor + 7],
            ]);
            let data_len = u32::from_le_bytes([
                payload[cursor + 8],
                payload[cursor + 9],
                payload[cursor + 10],
                payload[cursor + 11],
            ]) as usize;
            cursor = hdr_end;

            if let Some(prev) = prev_block_index {
                if block_index <= prev {
                    return Err(StorageError::CorruptedData(format!(
                        "WCOV block indices not strictly ascending: {block_index} after {prev}"
                    )));
                }
            }
            prev_block_index = Some(block_index);

            let expected_block_len = self.expected_block_len(block_index).ok_or_else(|| {
                StorageError::CorruptedData(format!(
                    "WCOV block index {block_index} out of bounds for base_len={}",
                    self.base_len
                ))
            })?;
            if data_len != expected_block_len {
                return Err(StorageError::CorruptedData(format!(
                    "WCOV block {block_index} length mismatch: got {data_len}, expected {expected_block_len}"
                )));
            }

            let data_end = cursor
                .checked_add(data_len)
                .ok_or_else(|| StorageError::CorruptedData(String::from("WCOV data overflow")))?;
            if data_end > payload.len() {
                return Err(StorageError::CorruptedData(format!(
                    "WCOV block {block_index} payload truncated"
                )));
            }

            parsed.insert(block_index, payload[cursor..data_end].to_vec());
            cursor = data_end;
        }

        if cursor != payload.len() {
            return Err(StorageError::CorruptedData(format!(
                "WCOV trailing bytes after entries: consumed {cursor} of {}",
                payload.len()
            )));
        }

        self.overlay = parsed;
        self.dirty = false;
        Ok(())
    }
}

impl BlockStorage for CowBlockStorage {
    #[inline]
    fn len(&self) -> u64 {
        self.base_len
    }

    #[inline]
    fn is_writable(&self) -> bool {
        true
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset > self.base_len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.base_len,
            });
        }
        if out.is_empty() || offset == self.base_len {
            return Ok(0);
        }

        let target = out.len().min((self.base_len - offset) as usize);
        let mut done = 0usize;

        while done < target {
            let cur_off = offset + (done as u64);
            let block_idx = cur_off >> self.block_shift;
            let in_block = (cur_off & self.block_mask) as usize;

            if let Some(dirty_block) = self.overlay.get(&block_idx) {
                let avail = dirty_block.len() - in_block;
                let take = (target - done).min(avail);
                out[done..done + take].copy_from_slice(&dirty_block[in_block..in_block + take]);
                done += take;
            } else {
                // Coalesce consecutive clean blocks up to the next dirty block or end of request.
                let req_end = offset + (target as u64);
                let clean_end = match self.overlay.range((block_idx + 1)..).next() {
                    Some((&next_dirty_block, _)) => {
                        let dirty_byte_off =
                            next_dirty_block.saturating_mul(self.block_size as u64);
                        req_end.min(dirty_byte_off)
                    }
                    None => req_end,
                };
                let take = (clean_end - cur_off) as usize;
                self.base
                    .read_exact_at(cur_off, &mut out[done..done + take])?;
                done += take;
            }
        }

        Ok(done)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.base_len,
            })?;
        if end > self.base_len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.base_len,
            });
        }
        if data.is_empty() {
            return Ok(0);
        }

        let mut pos = 0usize;
        while pos < data.len() {
            let cur_off = offset + (pos as u64);
            let block_idx = cur_off >> self.block_shift;
            let in_block = (cur_off & self.block_mask) as usize;
            let valid_len =
                self.expected_block_len(block_idx)
                    .ok_or(StorageError::OutOfBounds {
                        offset: cur_off,
                        len: data.len() - pos,
                        capacity: self.base_len,
                    })?;
            let take = (data.len() - pos).min(valid_len - in_block);

            if let Some(existing) = self.overlay.get_mut(&block_idx) {
                existing[in_block..in_block + take].copy_from_slice(&data[pos..pos + take]);
            } else if in_block == 0 && take == valid_len {
                // Full-block overwrite: skip reading the clean base block.
                self.overlay
                    .insert(block_idx, data[pos..pos + take].to_vec());
            } else {
                // Partial-block first write: hydrate clean bytes from immutable base first.
                let block_start = block_idx * (self.block_size as u64);
                let mut buf = vec![0u8; valid_len];
                self.base.read_exact_at(block_start, &mut buf)?;
                buf[in_block..in_block + take].copy_from_slice(&data[pos..pos + take]);
                self.overlay.insert(block_idx, buf);
            }

            pos += take;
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
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    };
    use wasmulator_core_api::MemoryBlockStorage;

    /// Deterministic virtual read-only storage supporting multi-hundred-MiB sizes without
    /// allocating backing memory, while counting base read operations.
    struct VirtualSparseBase {
        len: u64,
        read_calls: Arc<AtomicU64>,
        bytes_read: Arc<AtomicU64>,
    }

    impl VirtualSparseBase {
        fn new(len: u64) -> (Self, Arc<AtomicU64>, Arc<AtomicU64>) {
            let calls = Arc::new(AtomicU64::new(0));
            let bytes = Arc::new(AtomicU64::new(0));
            (
                Self {
                    len,
                    read_calls: Arc::clone(&calls),
                    bytes_read: Arc::clone(&bytes),
                },
                calls,
                bytes,
            )
        }

        #[inline]
        fn byte_at(offset: u64) -> u8 {
            ((offset.wrapping_mul(31) ^ (offset >> 8) ^ (offset >> 17) ^ 0x5A) & 0xFF) as u8
        }
    }

    impl BlockStorage for VirtualSparseBase {
        fn len(&self) -> u64 {
            self.len
        }

        fn is_writable(&self) -> bool {
            false
        }

        fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
            if offset > self.len {
                return Err(StorageError::OutOfBounds {
                    offset,
                    len: out.len(),
                    capacity: self.len,
                });
            }
            let take = out.len().min((self.len - offset) as usize);
            for (i, dst) in out[..take].iter_mut().enumerate() {
                *dst = Self::byte_at(offset + i as u64);
            }
            self.read_calls.fetch_add(1, Ordering::Relaxed);
            self.bytes_read.fetch_add(take as u64, Ordering::Relaxed);
            Ok(take)
        }
    }

    #[test]
    fn clean_reads_cross_block_writes_and_unaligned_clean_dirty_spans() {
        // Non-block-aligned base length (3 full 4 KiB blocks + 777 trailing bytes = 13,065 B).
        let base_len = DEFAULT_COW_BLOCK_SIZE * 3 + 777;
        let base_data: Vec<u8> = (0..base_len)
            .map(|i| ((i.wrapping_mul(17) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        let mut expected = base_data.clone();

        let (base_virt, calls, _bytes) = VirtualSparseBase::new(base_len as u64);
        let mut cow_virt = CowBlockStorage::new(Box::new(base_virt));
        assert!(cow_virt.is_writable());
        assert_eq!(cow_virt.len(), base_len as u64);
        assert_eq!(cow_virt.block_size(), DEFAULT_COW_BLOCK_SIZE);
        assert!(!cow_virt.is_dirty());
        assert_eq!(cow_virt.dirty_block_count(), 0);
        assert_eq!(cow_virt.overlay_bytes(), 0);

        // Full-block aligned overwrite on block 1 MUST NOT read from immutable base!
        let full_block = vec![0xCCu8; DEFAULT_COW_BLOCK_SIZE];
        cow_virt
            .write_at(DEFAULT_COW_BLOCK_SIZE as u64, &full_block)
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(cow_virt.dirty_block_count(), 1);
        assert!(cow_virt.is_dirty());

        // Now test detailed byte-exact read/write behavior against a MemoryBlockStorage base.
        let mut cow = CowBlockStorage::new(Box::new(MemoryBlockStorage::new_read_only(
            base_data.clone(),
        )));

        // 1. Clean read spanning all blocks.
        let mut buf = vec![0u8; base_len];
        cow.read_exact_at(0, &mut buf).unwrap();
        assert_eq!(buf, expected);
        assert_eq!(cow.dirty_block_count(), 0);

        // 2. Partial write crossing boundary of block 0 -> block 1.
        let patch_a: Vec<u8> = (0..600).map(|i| (0xA0u8).wrapping_add(i as u8)).collect();
        let off_a = DEFAULT_COW_BLOCK_SIZE - 250;
        assert_eq!(cow.write_at(off_a as u64, &patch_a).unwrap(), patch_a.len());
        expected[off_a..off_a + patch_a.len()].copy_from_slice(&patch_a);
        assert_eq!(cow.dirty_block_count(), 2);
        assert_eq!(cow.overlay_bytes(), DEFAULT_COW_BLOCK_SIZE * 2);
        assert!(cow.is_block_dirty(0));
        assert!(cow.is_block_dirty(1));
        assert!(!cow.is_block_dirty(2));
        assert!(!cow.is_block_dirty(3));

        // 3. Partial write inside the trailing non-full block 3 (only 777 bytes long).
        let patch_tail = [0xDE, 0xAD, 0xBE, 0xEF, 0x42];
        let off_tail = DEFAULT_COW_BLOCK_SIZE * 3 + 700;
        cow.write_at(off_tail as u64, &patch_tail).unwrap();
        expected[off_tail..off_tail + patch_tail.len()].copy_from_slice(&patch_tail);
        assert_eq!(cow.dirty_block_count(), 3);
        assert_eq!(cow.overlay_bytes(), DEFAULT_COW_BLOCK_SIZE * 2 + 777);

        // 4. Unaligned reads spanning dirty(0) -> dirty(1) -> clean(2) -> dirty(3).
        let mut span = vec![0u8; base_len - 137];
        cow.read_exact_at(137, &mut span).unwrap();
        assert_eq!(span, expected[137..]);

        // 5. Partial read at EOF truncates cleanly; out-of-bounds write fails atomically.
        let mut eof_buf = [0u8; 32];
        assert_eq!(
            cow.read_at((base_len - 10) as u64, &mut eof_buf).unwrap(),
            10
        );
        assert_eq!(&eof_buf[..10], &expected[base_len - 10..]);
        assert!(matches!(
            cow.write_at((base_len - 4) as u64, &[1, 2, 3, 4, 5]),
            Err(StorageError::OutOfBounds { .. })
        ));
        // Failed OOB write must not alter existing contents.
        let mut check_tail = [0u8; 4];
        cow.read_exact_at((base_len - 4) as u64, &mut check_tail)
            .unwrap();
        assert_eq!(&check_tail, &expected[base_len - 4..]);

        // 6. Immutable base was never mutated.
        assert_eq!(cow.base().len(), base_len as u64);
        assert!(!cow.base().is_writable());
    }

    #[test]
    fn large_over_64mib_sparse_hdd_without_oom_and_64k_block_size() {
        // 256 MiB virtual SASI/SCSI HDD base: zero 256 MiB RAM allocation!
        const HDD_LEN: u64 = 256 * 1024 * 1024;
        for block_size in [DEFAULT_COW_BLOCK_SIZE, LARGE_COW_BLOCK_SIZE] {
            let (base, _calls, _bytes) = VirtualSparseBase::new(HDD_LEN);
            let mut cow = CowBlockStorage::with_block_size(Box::new(base), block_size).unwrap();
            assert_eq!(cow.len(), HDD_LEN);
            assert_eq!(cow.block_size(), block_size);

            // Write Human68k partition header at offset 0 and a file sector at 200 MiB + 123.
            let hdr = *b"X68SCSI1-HUMAN68K-BOOT";
            let far_off: u64 = 200 * 1024 * 1024 + 123;
            let far_data = *b"SPARSE-COW-SECTOR-PAYLOAD!";
            cow.write_at(0, &hdr).unwrap();
            cow.write_at(far_off, &far_data).unwrap();

            assert_eq!(cow.dirty_block_count(), 2);
            assert_eq!(cow.overlay_bytes(), block_size * 2);

            // Verify reads spanning clean base + dirty bytes at both 0 and 200 MiB.
            let mut check_hdr = [0u8; 64];
            cow.read_exact_at(0, &mut check_hdr).unwrap();
            assert_eq!(&check_hdr[..hdr.len()], &hdr);
            for (i, &b) in check_hdr[hdr.len()..].iter().enumerate() {
                assert_eq!(b, VirtualSparseBase::byte_at((hdr.len() + i) as u64));
            }

            let mut check_far = [0u8; 64];
            cow.read_exact_at(far_off - 16, &mut check_far).unwrap();
            for (i, &b) in check_far[..16].iter().enumerate() {
                assert_eq!(b, VirtualSparseBase::byte_at(far_off - 16 + i as u64));
            }
            assert_eq!(&check_far[16..16 + far_data.len()], &far_data);

            // Export compressed WCOV and import into a fresh 256 MiB CowBlockStorage.
            let blob = cow.export_overlay();
            assert!(
                blob.len() < block_size * 3,
                "WCOV overlay unexpectedly large: {} bytes",
                blob.len()
            );

            let (base2, _, _) = VirtualSparseBase::new(HDD_LEN);
            let mut restored =
                CowBlockStorage::with_block_size(Box::new(base2), block_size).unwrap();
            restored.import_overlay(&blob).unwrap();
            assert!(!restored.is_dirty());
            assert_eq!(restored.dirty_block_count(), 2);
            assert_eq!(restored.overlay_bytes(), block_size * 2);

            let mut verify_far = [0u8; 26];
            restored.read_exact_at(far_off, &mut verify_far).unwrap();
            assert_eq!(&verify_far, &far_data);
        }

        // Invalid block sizes rejected cleanly.
        for bad_bs in [0usize, 256, 3000, 12_288, 2 * 1024 * 1024] {
            let (base, _, _) = VirtualSparseBase::new(65_536);
            assert!(CowBlockStorage::with_block_size(Box::new(base), bad_bs).is_err());
        }
    }

    #[test]
    fn wcov_round_trip_mark_persisted_reset_and_corruption_rejection() {
        let base_data: Vec<u8> = (0..32_768).map(|i| (i & 0xFF) as u8).collect();
        let mut cow = CowBlockStorage::new(Box::new(MemoryBlockStorage::new_read_only(
            base_data.clone(),
        )));

        // Empty overlay exports/imports cleanly.
        let empty_blob = cow.export_overlay();
        assert_eq!(empty_blob.len(), WCOV_HEADER_LEN);
        cow.import_overlay(&empty_blob).unwrap();
        assert_eq!(cow.dirty_block_count(), 0);
        assert!(!cow.is_dirty());

        // Mutate blocks 1 and 5.
        cow.write_at(4096 + 10, &[0x11, 0x22, 0x33, 0x44]).unwrap();
        cow.write_at(5 * 4096 + 200, &[0xAA; 128]).unwrap();
        assert!(cow.is_dirty());
        assert_eq!(cow.dirty_block_count(), 2);

        let compressed = cow.export_overlay();
        let uncompressed = cow.export_overlay_with_compression(false);
        assert!(compressed.len() < uncompressed.len());

        // `mark_persisted` clears `is_dirty()` while keeping all overlay blocks intact.
        cow.mark_persisted();
        assert!(!cow.is_dirty());
        assert_eq!(cow.dirty_block_count(), 2);
        let mut check = [0u8; 4];
        cow.read_exact_at(4096 + 10, &mut check).unwrap();
        assert_eq!(check, [0x11, 0x22, 0x33, 0x44]);

        // `reset_overlay` discards all blocks and reverts reads to clean base.
        cow.reset_overlay();
        assert!(!cow.is_dirty());
        assert_eq!(cow.dirty_block_count(), 0);
        assert_eq!(cow.overlay_bytes(), 0);
        cow.read_exact_at(4096 + 10, &mut check).unwrap();
        assert_eq!(&check, &base_data[4096 + 10..4096 + 14]);

        // Import both compressed and uncompressed blobs back cleanly.
        for blob in [&compressed, &uncompressed] {
            cow.reset_overlay();
            cow.import_overlay(blob).unwrap();
            assert!(!cow.is_dirty());
            assert_eq!(cow.dirty_block_count(), 2);
            cow.read_exact_at(4096 + 10, &mut check).unwrap();
            assert_eq!(check, [0x11, 0x22, 0x33, 0x44]);
        }

        // Rejection tests: existing valid overlay MUST remain intact when import fails.
        // 1. Bad magic
        let mut bad_magic = uncompressed.clone();
        bad_magic[0] = b'X';
        assert!(cow.import_overlay(&bad_magic).is_err());

        // 2. Unsupported version
        let mut bad_ver = uncompressed.clone();
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(cow.import_overlay(&bad_ver).is_err());

        // 3. Unsupported flags
        let mut bad_flags = uncompressed.clone();
        bad_flags[6..8].copy_from_slice(&0x0004u16.to_le_bytes());
        assert!(cow.import_overlay(&bad_flags).is_err());

        // 4. Mismatched block_size
        let mut bad_bs = uncompressed.clone();
        bad_bs[8..12].copy_from_slice(&(LARGE_COW_BLOCK_SIZE as u32).to_le_bytes());
        assert!(cow.import_overlay(&bad_bs).is_err());

        // 5. Mismatched base_len
        let mut bad_len = uncompressed.clone();
        bad_len[12..20].copy_from_slice(&65_536u64.to_le_bytes());
        assert!(cow.import_overlay(&bad_len).is_err());

        // 6. Corrupted payload byte (CRC mismatch)
        let mut bad_crc = uncompressed.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xFF;
        assert!(cow.import_overlay(&bad_crc).is_err());

        // 7. Corrupted compressed stream
        let mut bad_lz4 = compressed.clone();
        let c_last = bad_lz4.len() - 1;
        bad_lz4[c_last] ^= 0x55;
        assert!(cow.import_overlay(&bad_lz4).is_err());

        // 8. Truncated header
        assert!(cow.import_overlay(&compressed[..16]).is_err());

        // 9. Unsorted / duplicate block index (recompute valid CRC to test parser check)
        let mut dup_payload = Vec::new();
        dup_payload.extend_from_slice(&2u64.to_le_bytes());
        dup_payload.extend_from_slice(&(DEFAULT_COW_BLOCK_SIZE as u32).to_le_bytes());
        dup_payload.extend_from_slice(&vec![0u8; DEFAULT_COW_BLOCK_SIZE]);
        dup_payload.extend_from_slice(&2u64.to_le_bytes());
        dup_payload.extend_from_slice(&(DEFAULT_COW_BLOCK_SIZE as u32).to_le_bytes());
        dup_payload.extend_from_slice(&vec![0u8; DEFAULT_COW_BLOCK_SIZE]);
        let dup_hdr = WcovHeader {
            version: WCOV_FORMAT_VERSION,
            flags: 0,
            block_size: DEFAULT_COW_BLOCK_SIZE as u32,
            base_len: base_data.len() as u64,
            block_count: 2,
            uncompressed_payload_len: dup_payload.len() as u32,
            payload_crc32c: crc32c(&dup_payload),
        };
        let mut dup_blob = dup_hdr.to_bytes().to_vec();
        dup_blob.extend_from_slice(&dup_payload);
        assert!(cow.import_overlay(&dup_blob).is_err());

        // 10. Out-of-bounds block index
        let mut oob_payload = Vec::new();
        oob_payload.extend_from_slice(&99u64.to_le_bytes());
        oob_payload.extend_from_slice(&(DEFAULT_COW_BLOCK_SIZE as u32).to_le_bytes());
        oob_payload.extend_from_slice(&vec![0u8; DEFAULT_COW_BLOCK_SIZE]);
        let oob_hdr = WcovHeader {
            version: WCOV_FORMAT_VERSION,
            flags: 0,
            block_size: DEFAULT_COW_BLOCK_SIZE as u32,
            base_len: base_data.len() as u64,
            block_count: 1,
            uncompressed_payload_len: oob_payload.len() as u32,
            payload_crc32c: crc32c(&oob_payload),
        };
        let mut oob_blob = oob_hdr.to_bytes().to_vec();
        oob_blob.extend_from_slice(&oob_payload);
        assert!(cow.import_overlay(&oob_blob).is_err());

        // Verify original valid overlay survived all failed imports untouched.
        assert_eq!(cow.dirty_block_count(), 2);
        cow.read_exact_at(4096 + 10, &mut check).unwrap();
        assert_eq!(check, [0x11, 0x22, 0x33, 0x44]);
    }
}
