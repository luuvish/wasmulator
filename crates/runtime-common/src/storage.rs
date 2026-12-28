// SPDX-License-Identifier: MIT
//! 64 KiB LRU block cache and clean-room CSO v1 compressed disc `BlockStorage` wrapper.

use std::collections::HashMap;

use wasmulator_core_api::{BlockStorage, StorageError};

/// Canonical 64 KiB LRU cache block size (`32 × 2048`-byte ISO9660 sectors).
pub const LRU_BLOCK_SIZE: usize = 65_536;
/// Default WASM LRU cache block count (`256 × 64 KiB = 16 MiB`).
pub const DEFAULT_WASM_CACHE_BLOCKS: usize = 256;

/// Runtime hit/miss telemetry for [`LruBlockCache`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LruCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub resident_blocks: usize,
    pub capacity_blocks: usize,
}

#[derive(Clone, Debug)]
struct CacheSlot {
    block_id: u64,
    valid_len: usize,
    data: Vec<u8>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// O(1) LRU block cache wrapping any synchronous [`BlockStorage`].
///
/// Uses a pre-allocated slot table with an intrusive doubly-linked list so lookups, promotions,
/// and evictions perform zero heap allocations once the cache reaches steady state.
pub struct LruBlockCache<S: BlockStorage> {
    inner: S,
    block_size: usize,
    max_blocks: usize,
    index: HashMap<u64, usize>,
    slots: Vec<CacheSlot>,
    head: Option<usize>, // Most recently used
    tail: Option<usize>, // Least recently used
    stats: LruCacheStats,
}

impl<S: BlockStorage> LruBlockCache<S> {
    /// Creates an LRU cache using the default 64 KiB block size and `max_blocks` capacity.
    pub fn new(inner: S, max_blocks: usize) -> Self {
        Self::with_block_size(inner, LRU_BLOCK_SIZE, max_blocks)
    }

    /// Creates an LRU cache with explicit `block_size` (must be >= 512) and `max_blocks` (>= 1).
    pub fn with_block_size(inner: S, block_size: usize, max_blocks: usize) -> Self {
        let block_size = block_size.max(512);
        let max_blocks = max_blocks.max(1);
        Self {
            inner,
            block_size,
            max_blocks,
            index: HashMap::with_capacity(max_blocks),
            slots: Vec::with_capacity(max_blocks),
            head: None,
            tail: None,
            stats: LruCacheStats {
                hits: 0,
                misses: 0,
                evictions: 0,
                resident_blocks: 0,
                capacity_blocks: max_blocks,
            },
        }
    }

    #[inline]
    pub fn stats(&self) -> LruCacheStats {
        self.stats
    }

    #[inline]
    pub fn inner(&self) -> &S {
        &self.inner
    }

    #[inline]
    pub fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }

    pub fn into_inner(self) -> S {
        self.inner
    }

    /// Evicts all cached blocks without touching underlying storage.
    pub fn clear_cache(&mut self) {
        self.index.clear();
        self.slots.clear();
        self.head = None;
        self.tail = None;
        self.stats.resident_blocks = 0;
    }

    fn detach(&mut self, slot_idx: usize) {
        let prev = self.slots[slot_idx].prev;
        let next = self.slots[slot_idx].next;
        if let Some(p) = prev {
            self.slots[p].next = next;
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            self.slots[n].prev = prev;
        } else {
            self.tail = prev;
        }
        self.slots[slot_idx].prev = None;
        self.slots[slot_idx].next = None;
    }

    fn push_front(&mut self, slot_idx: usize) {
        self.slots[slot_idx].prev = None;
        self.slots[slot_idx].next = self.head;
        if let Some(old_head) = self.head {
            self.slots[old_head].prev = Some(slot_idx);
        } else {
            self.tail = Some(slot_idx);
        }
        self.head = Some(slot_idx);
    }

    fn move_to_front(&mut self, slot_idx: usize) {
        if self.head == Some(slot_idx) {
            return;
        }
        self.detach(slot_idx);
        self.push_front(slot_idx);
    }

    fn fetch_block(&mut self, block_id: u64) -> Result<usize, StorageError> {
        if let Some(&slot_idx) = self.index.get(&block_id) {
            self.stats.hits += 1;
            self.move_to_front(slot_idx);
            return Ok(slot_idx);
        }

        self.stats.misses += 1;
        let block_offset = block_id.saturating_mul(self.block_size as u64);
        let total_len = self.inner.len();
        let expected_len = total_len
            .saturating_sub(block_offset)
            .min(self.block_size as u64) as usize;

        let slot_idx = if self.slots.len() < self.max_blocks {
            let idx = self.slots.len();
            self.slots.push(CacheSlot {
                block_id,
                valid_len: 0,
                data: vec![0u8; self.block_size],
                prev: None,
                next: None,
            });
            self.stats.resident_blocks = self.slots.len();
            idx
        } else {
            let victim = self.tail.expect("non-empty LRU must have a tail");
            let old_id = self.slots[victim].block_id;
            self.index.remove(&old_id);
            self.detach(victim);
            self.stats.evictions += 1;
            victim
        };

        // Read the full block slice from inner storage.
        let mut read_done = 0usize;
        while read_done < expected_len {
            let n = self.inner.read_at(
                block_offset + read_done as u64,
                &mut self.slots[slot_idx].data[read_done..expected_len],
            )?;
            if n == 0 {
                break;
            }
            read_done += n;
        }

        self.slots[slot_idx].block_id = block_id;
        self.slots[slot_idx].valid_len = read_done;
        self.index.insert(block_id, slot_idx);
        self.push_front(slot_idx);
        Ok(slot_idx)
    }
}

impl<S: BlockStorage> BlockStorage for LruBlockCache<S> {
    #[inline]
    fn len(&self) -> u64 {
        self.inner.len()
    }

    #[inline]
    fn is_writable(&self) -> bool {
        self.inner.is_writable()
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        let total = self.inner.len();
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
        let mut copied = 0usize;
        while copied < target {
            let cur_off = offset + copied as u64;
            let block_id = cur_off / self.block_size as u64;
            let in_block = (cur_off % self.block_size as u64) as usize;
            let slot_idx = self.fetch_block(block_id)?;
            let valid_len = self.slots[slot_idx].valid_len;
            if in_block >= valid_len {
                break;
            }
            let avail = valid_len - in_block;
            let take = (target - copied).min(avail);
            out[copied..copied + take]
                .copy_from_slice(&self.slots[slot_idx].data[in_block..in_block + take]);
            copied += take;
        }
        Ok(copied)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        let written = self.inner.write_at(offset, data)?;
        // Update any resident cache blocks overlapping `[offset..offset+written]`.
        let mut pos = 0usize;
        while pos < written {
            let cur_off = offset + pos as u64;
            let block_id = cur_off / self.block_size as u64;
            let in_block = (cur_off % self.block_size as u64) as usize;
            let take = (written - pos).min(self.block_size - in_block);
            if let Some(&slot_idx) = self.index.get(&block_id) {
                self.slots[slot_idx].data[in_block..in_block + take]
                    .copy_from_slice(&data[pos..pos + take]);
                if in_block + take > self.slots[slot_idx].valid_len {
                    self.slots[slot_idx].valid_len = in_block + take;
                }
            }
            pos += take;
        }
        Ok(written)
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.inner.flush()
    }

    fn is_dirty(&self) -> bool {
        self.inner.is_dirty()
    }
}

/// CSO v1 magic 4CC (`b"CISO"`).
pub const CSO_MAGIC: [u8; 4] = *b"CISO";
/// CSO v1 fixed header size in bytes.
pub const CSO_HEADER_LEN: usize = 24;
/// Bit 31 of a CSO index entry indicates an uncompressed raw block.
const CSO_UNCOMPRESSED_FLAG: u32 = 0x8000_0000;

/// Clean-room CSO v1 compressed optical disc reader implementing [`BlockStorage`].
///
/// Designed to be wrapped inside [`LruBlockCache`] for high-throughput UMD streaming without
/// loading full multi-gigabyte images into memory.
pub struct CsoBlockStorage<S: BlockStorage> {
    inner: S,
    uncompressed_size: u64,
    block_size: u32,
    align: u8,
    index: Vec<u32>,
    compressed_scratch: Vec<u8>,
    decompressed_scratch: Vec<u8>,
    cached_block: Option<u32>,
}

impl<S: BlockStorage> CsoBlockStorage<S> {
    /// Parses the 24-byte CSO v1 header and block offset index table once at mount time.
    pub fn open(mut inner: S) -> Result<Self, StorageError> {
        if inner.len() < CSO_HEADER_LEN as u64 {
            return Err(StorageError::CorruptedData(String::from(
                "CSO image smaller than 24-byte header",
            )));
        }
        let mut hdr = [0u8; CSO_HEADER_LEN];
        inner.read_exact_at(0, &mut hdr)?;
        if hdr[0..4] != CSO_MAGIC {
            return Err(StorageError::CorruptedData(String::from(
                "invalid CISO magic",
            )));
        }
        let uncompressed_size = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let block_size = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
        let version = hdr[20];
        let align = hdr[21];

        if version > 1 {
            return Err(StorageError::CorruptedData(format!(
                "unsupported CSO version {version}"
            )));
        }
        if block_size == 0 || !block_size.is_power_of_two() || block_size > 1_048_576 {
            return Err(StorageError::CorruptedData(format!(
                "invalid CSO block size {block_size}"
            )));
        }
        if align > 16 {
            return Err(StorageError::CorruptedData(format!(
                "invalid CSO alignment shift {align}"
            )));
        }

        let num_blocks = uncompressed_size.div_ceil(block_size as u64);
        let entry_count = usize::try_from(num_blocks + 1)
            .map_err(|_| StorageError::CorruptedData(String::from("CSO block index overflow")))?;
        let index_bytes_len = entry_count
            .checked_mul(4)
            .ok_or_else(|| StorageError::CorruptedData(String::from("CSO index byte overflow")))?;
        let mut raw_index = vec![0u8; index_bytes_len];
        inner.read_exact_at(CSO_HEADER_LEN as u64, &mut raw_index)?;

        let mut index = Vec::with_capacity(entry_count);
        for chunk in raw_index.chunks_exact(4) {
            index.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        Ok(Self {
            inner,
            uncompressed_size,
            block_size,
            align,
            index,
            compressed_scratch: Vec::with_capacity(block_size as usize + 64),
            decompressed_scratch: vec![0u8; block_size as usize],
            cached_block: None,
        })
    }

    #[inline]
    pub const fn block_size(&self) -> u32 {
        self.block_size
    }

    #[inline]
    pub fn block_count(&self) -> usize {
        self.index.len().saturating_sub(1)
    }

    fn load_block(&mut self, block_idx: u32) -> Result<(), StorageError> {
        if self.cached_block == Some(block_idx) {
            return Ok(());
        }
        let idx = block_idx as usize;
        if idx + 1 >= self.index.len() {
            return Err(StorageError::OutOfBounds {
                offset: block_idx as u64 * self.block_size as u64,
                len: self.block_size as usize,
                capacity: self.uncompressed_size,
            });
        }

        let raw_entry = self.index[idx];
        let next_entry = self.index[idx + 1];
        let is_uncompressed = (raw_entry & CSO_UNCOMPRESSED_FLAG) != 0;
        let start = ((raw_entry & !CSO_UNCOMPRESSED_FLAG) as u64) << self.align;
        let end = ((next_entry & !CSO_UNCOMPRESSED_FLAG) as u64) << self.align;
        let bs = self.block_size as usize;

        if is_uncompressed {
            self.decompressed_scratch.resize(bs, 0);
            self.inner
                .read_exact_at(start, &mut self.decompressed_scratch)?;
        } else {
            if end < start {
                return Err(StorageError::CorruptedData(format!(
                    "CSO block {block_idx} has inverted offset range"
                )));
            }
            let comp_len = (end - start) as usize;
            // Some CSO encoders pad aligned blocks; cap read at available file length.
            let max_avail = self.inner.len().saturating_sub(start) as usize;
            let to_read = comp_len.min(max_avail);
            self.compressed_scratch.resize(to_read, 0);
            self.inner
                .read_exact_at(start, &mut self.compressed_scratch)?;

            let inflated =
                miniz_oxide::inflate::decompress_to_vec_with_limit(&self.compressed_scratch, bs)
                    .map_err(|e| {
                        StorageError::CorruptedData(format!(
                            "CSO deflate error at block {block_idx}: {e:?}"
                        ))
                    })?;
            if inflated.len() != bs {
                return Err(StorageError::CorruptedData(format!(
                    "CSO block {block_idx} inflated to {} bytes (expected {bs})",
                    inflated.len()
                )));
            }
            self.decompressed_scratch.copy_from_slice(&inflated);
        }

        self.cached_block = Some(block_idx);
        Ok(())
    }
}

impl<S: BlockStorage> BlockStorage for CsoBlockStorage<S> {
    #[inline]
    fn len(&self) -> u64 {
        self.uncompressed_size
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset > self.uncompressed_size {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.uncompressed_size,
            });
        }
        if out.is_empty() || offset == self.uncompressed_size {
            return Ok(0);
        }

        let target = out.len().min((self.uncompressed_size - offset) as usize);
        let bs = self.block_size as u64;
        let mut done = 0usize;
        while done < target {
            let cur = offset + done as u64;
            let block_idx = (cur / bs) as u32;
            let in_block = (cur % bs) as usize;
            self.load_block(block_idx)?;
            let take = (target - done).min(self.block_size as usize - in_block);
            out[done..done + take]
                .copy_from_slice(&self.decompressed_scratch[in_block..in_block + take]);
            done += take;
        }
        Ok(done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::MemoryBlockStorage;

    #[test]
    fn lru_block_cache_hits_evictions_and_write_through() {
        let mut backing = vec![0u8; 4096];
        for (i, b) in backing.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37) & 0xFF) as u8;
        }
        let mem = MemoryBlockStorage::new_writable(backing.clone());
        let mut cache = LruBlockCache::with_block_size(mem, 512, 2);

        let mut buf = [0u8; 600];
        // Spans blocks 0 and 1 -> 2 misses.
        cache.read_exact_at(100, &mut buf).unwrap();
        assert_eq!(&buf[..], &backing[100..700]);
        assert_eq!(cache.stats().misses, 2);
        assert_eq!(cache.stats().hits, 0);

        // Re-reading inside block 0 -> hit.
        let mut small = [0u8; 32];
        cache.read_exact_at(20, &mut small).unwrap();
        assert_eq!(cache.stats().hits, 1);

        // Reading block 2 evicts LRU block (block 1, since block 0 was just touched).
        cache.read_exact_at(1024, &mut small).unwrap();
        assert_eq!(cache.stats().evictions, 1);

        // Write-through updates cached block 0 immediately.
        cache.write_at(20, &[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
        let mut verify = [0u8; 4];
        cache.read_exact_at(20, &mut verify).unwrap();
        assert_eq!(verify, [0xDE, 0xAD, 0xBE, 0xEF]);
    }

    #[test]
    fn cso_storage_reads_compressed_and_uncompressed_blocks_through_lru() {
        // Build a valid 3-block (3 * 2048 = 6144 byte) CSO v1 image:
        // block 0 compressed, block 1 uncompressed, block 2 compressed.
        let block_size = 2048usize;
        let mut plain = vec![0u8; block_size * 3];
        for (i, b) in plain.iter_mut().enumerate() {
            *b = ((i / 17) ^ (i & 0x3F)) as u8;
        }

        let b0 = miniz_oxide::deflate::compress_to_vec(&plain[0..block_size], 6);
        let b1 = &plain[block_size..block_size * 2]; // uncompressed
        let b2 = miniz_oxide::deflate::compress_to_vec(&plain[block_size * 2..], 6);

        let mut cso = Vec::new();
        cso.extend_from_slice(&CSO_MAGIC);
        cso.extend_from_slice(&(CSO_HEADER_LEN as u32).to_le_bytes());
        cso.extend_from_slice(&(plain.len() as u64).to_le_bytes());
        cso.extend_from_slice(&(block_size as u32).to_le_bytes());
        cso.push(1); // version
        cso.push(0); // align = 0
        cso.extend_from_slice(&[0, 0]);

        let data_start = (CSO_HEADER_LEN + 4 * 4) as u32;
        let off0 = data_start;
        let off1 = off0 + b0.len() as u32;
        let off2 = off1 + b1.len() as u32;
        let off3 = off2 + b2.len() as u32;

        cso.extend_from_slice(&off0.to_le_bytes());
        cso.extend_from_slice(&(off1 | CSO_UNCOMPRESSED_FLAG).to_le_bytes());
        cso.extend_from_slice(&off2.to_le_bytes());
        cso.extend_from_slice(&off3.to_le_bytes());
        cso.extend_from_slice(&b0);
        cso.extend_from_slice(b1);
        cso.extend_from_slice(&b2);

        let cso_store = CsoBlockStorage::open(MemoryBlockStorage::new_read_only(cso)).unwrap();
        let mut cached = LruBlockCache::with_block_size(cso_store, 4096, 4);

        // Cross-block unaligned read spanning all 3 CSO blocks.
        let mut out = vec![0u8; 4500];
        cached.read_exact_at(1234, &mut out).unwrap();
        assert_eq!(&out[..], &plain[1234..1234 + 4500]);
    }
}
