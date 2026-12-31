// SPDX-License-Identifier: MIT
//! Clean-room SNK Neo Geo cartridge media loader & `> 64 MiB` streaming `BlockStorage` LRU cache.
//!
//! Strictly unencrypted media only (ZERO proprietary decryption keys or CMC42/CMC50/PCM2/PVC/SMA):
//! - Unencrypted **`.neo`** single-file containers (`NEO\x01` and `NEO\x00`, 4096-byte header)
//! - Unencrypted **PKZIP** (`STORE` method 0 zero-copy streaming and `DEFLATE` method 8 via
//!   `miniz_oxide`) multi-file P/C/S/M/V MAME & Darksoft bundles
//! - Unencrypted raw 68000 P-ROM images (auto-normalizing half-swapped `>= 2 MiB` layouts and
//!   16-bit byte-swapped `"EN-OEG"` endianness)
//! - Explicitly encrypted containers (encrypted ZIP flags/AES method 99, encrypted `.neo` version,
//!   or CMC/PCM2/PVC/SMA markers) are cleanly rejected with [`CoreError::EncryptedMediaUnsupported`].
//!
//! Large C-ROM (sprite tiles, up to >64 MiB) and V-ROM (YM2610 ADPCM-A/B samples) NEVER copy into
//! heap RAM: they stream synchronously from [`BlockStorage`] through a fast, `#![no_std]`-clean
//! 64 KiB set-associative Rust LRU cache with zero `dyn` dispatch on cache hits and zero `dyn` in
//! [`VromLruReader`]'s [`AdpcmRomRead`] implementation.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

use wasmulator_core_api::{
    BlockStorage, CheatEntry, CheatKind, CoreError, MemoryBlockStorage, StorageError,
};
use wasmulator_runtime::Sha256;
use wasmulator_sound_opn::AdpcmRomRead;

/// Fixed 4096-byte header size of the unencrypted `.neo` container format.
pub const NEO_HEADER_BYTES: usize = 4096;

/// LRU cache line size (`1024` bytes = 8 complete `16×16` C-ROM sprite tiles per line).
pub const LRU_LINE_BYTES: usize = 1024;
/// Bit shift corresponding to [`LRU_LINE_BYTES`].
const LRU_LINE_SHIFT: u32 = 10;
/// Associativity ways per cache set.
const LRU_WAYS: usize = 4;

/// Maximum resident P-ROM bytes loaded directly into RAM (`16 MiB`).
const MAX_RESIDENT_P_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum resident S-ROM bytes loaded directly into RAM (`2 MiB`).
const MAX_RESIDENT_S_BYTES: u64 = 2 * 1024 * 1024;
/// Maximum resident M-ROM bytes loaded directly into RAM (`4 MiB`).
const MAX_RESIDENT_M_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum total inflated bytes allowed for DEFLATE-compressed C/V ROM entries (`128 MiB`).
const MAX_INFLATED_CV_BYTES: u64 = 128 * 1024 * 1024;

/// Runtime hit/miss/eviction telemetry for [`RomLruCache`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RomLruStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub capacity_bytes: usize,
}

/// Shared interior-mutable owner for the synchronous [`BlockStorage`] backing a mounted cartridge.
///
/// `RefCell<Box<dyn BlockStorage>>` is `Send` (since `BlockStorage: Send`) and is ONLY borrowed
/// briefly during LRU cache misses (never held across calls, zero `unsafe`).
pub struct SharedBlockSource {
    storage: RefCell<Box<dyn BlockStorage>>,
    total_len: u64,
}

impl SharedBlockSource {
    pub fn new(storage: Box<dyn BlockStorage>) -> Self {
        let total_len = storage.len();
        Self {
            storage: RefCell::new(storage),
            total_len,
        }
    }

    pub fn empty() -> Self {
        Self::new(Box::new(MemoryBlockStorage::new_read_only(Vec::new())))
    }

    #[inline]
    pub const fn total_len(&self) -> u64 {
        self.total_len
    }

    /// Reads up to `out.len()` bytes starting at `offset`, zero-padding any tail beyond EOF.
    fn read_padded(&self, offset: u64, out: &mut [u8]) {
        if offset >= self.total_len || out.is_empty() {
            out.fill(0);
            return;
        }
        let avail = (self.total_len - offset).min(out.len() as u64) as usize;
        let mut done = 0usize;
        {
            let mut guard = self.storage.borrow_mut();
            while done < avail {
                match guard.read_at(offset + done as u64, &mut out[done..avail]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => done += n,
                }
            }
        }
        if done < out.len() {
            out[done..].fill(0);
        }
    }
}

/// Fast, `#![no_std]`, zero-`HashMap` set-associative Rust LRU cache over [`SharedBlockSource`].
///
/// Capacity = `SETS * 4 * 1024` bytes (`SETS = 16` => exact **64 KiB**; `SETS = 8` => **32 KiB**).
/// Includes a 1-entry hot-line MRU register so sequential tile/ADPCM reads hit in a single compare.
pub struct RomLruCache<const SETS: usize> {
    /// Flattened line storage (`SETS * LRU_WAYS * LRU_LINE_BYTES` bytes).
    data: Box<[u8]>,
    /// Block ID tag (`offset >> 10`) per slot; `u64::MAX` marks an invalid slot.
    tags: Vec<u64>,
    /// Per-set MRU→LRU way order (`order[set][0]` = MRU, `order[set][3]` = LRU).
    order: [[u8; LRU_WAYS]; SETS],
    /// Fast-path single-entry hot-block tag (`u64::MAX` = none).
    last_block_id: u64,
    /// Fast-path slot index matching `last_block_id`.
    last_slot: usize,
    stats: RomLruStats,
}

impl<const SETS: usize> RomLruCache<SETS> {
    /// Allocates an empty set-associative LRU cache (`SETS` must be a power of two).
    pub fn new() -> Self {
        debug_assert!(SETS.is_power_of_two() && SETS >= 1);
        let total_slots = SETS * LRU_WAYS;
        let capacity_bytes = total_slots * LRU_LINE_BYTES;
        let mut order = [[0u8; LRU_WAYS]; SETS];
        order.fill([0, 1, 2, 3]);
        Self {
            data: vec![0u8; capacity_bytes].into_boxed_slice(),
            tags: vec![u64::MAX; total_slots],
            order,
            last_block_id: u64::MAX,
            last_slot: 0,
            stats: RomLruStats {
                hits: 0,
                misses: 0,
                evictions: 0,
                capacity_bytes,
            },
        }
    }

    /// Invalidates all cached lines and clears hit/miss statistics.
    pub fn clear(&mut self) {
        self.tags.fill(u64::MAX);
        self.order.fill([0, 1, 2, 3]);
        self.last_block_id = u64::MAX;
        self.last_slot = 0;
        self.stats.hits = 0;
        self.stats.misses = 0;
        self.stats.evictions = 0;
    }

    #[inline]
    pub const fn stats(&self) -> RomLruStats {
        self.stats
    }

    /// Fetches the slot index containing `block_id`, refilling from `source` on cache miss.
    #[inline]
    fn fetch_slot(&mut self, source: &SharedBlockSource, block_id: u64) -> usize {
        if block_id == self.last_block_id {
            self.stats.hits += 1;
            return self.last_slot;
        }

        let set = (block_id as usize) & (SETS - 1);
        let base_slot = set * LRU_WAYS;

        // Check all 4 ways in the set (unrolled by LLVM).
        for way in 0..LRU_WAYS {
            let slot = base_slot + way;
            if self.tags[slot] == block_id {
                self.stats.hits += 1;
                self.promote_way(set, way as u8);
                self.last_block_id = block_id;
                self.last_slot = slot;
                return slot;
            }
        }

        // Cache miss: evict the LRU way (`order[set][3]`) and refill 1 KiB from BlockStorage.
        self.stats.misses += 1;
        let victim_way = self.order[set][LRU_WAYS - 1];
        let slot = base_slot + usize::from(victim_way);
        if self.tags[slot] != u64::MAX {
            self.stats.evictions += 1;
        }

        let line_off = slot * LRU_LINE_BYTES;
        source.read_padded(
            block_id << LRU_LINE_SHIFT,
            &mut self.data[line_off..line_off + LRU_LINE_BYTES],
        );
        self.tags[slot] = block_id;
        self.promote_way(set, victim_way);
        self.last_block_id = block_id;
        self.last_slot = slot;
        slot
    }

    #[inline]
    fn promote_way(&mut self, set: usize, way: u8) {
        let ord = &mut self.order[set];
        if ord[0] == way {
            return;
        }
        if ord[1] == way {
            ord[1] = ord[0];
            ord[0] = way;
        } else if ord[2] == way {
            ord[2] = ord[1];
            ord[1] = ord[0];
            ord[0] = way;
        } else {
            ord[3] = ord[2];
            ord[2] = ord[1];
            ord[1] = ord[0];
            ord[0] = way;
        }
    }

    /// Reads one byte from absolute file `offset` via the LRU cache.
    #[inline]
    pub fn read_byte(&mut self, source: &SharedBlockSource, offset: u64) -> u8 {
        let block_id = offset >> LRU_LINE_SHIFT;
        let in_line = (offset as usize) & (LRU_LINE_BYTES - 1);
        let slot = self.fetch_slot(source, block_id);
        self.data[slot * LRU_LINE_BYTES + in_line]
    }

    /// Reads `out.len()` bytes starting at absolute file `offset` via the LRU cache.
    #[inline]
    pub fn read_slice(&mut self, source: &SharedBlockSource, mut offset: u64, mut out: &mut [u8]) {
        while !out.is_empty() {
            let block_id = offset >> LRU_LINE_SHIFT;
            let in_line = (offset as usize) & (LRU_LINE_BYTES - 1);
            let slot = self.fetch_slot(source, block_id);
            let avail = LRU_LINE_BYTES - in_line;
            let take = out.len().min(avail);
            let base = slot * LRU_LINE_BYTES + in_line;
            out[..take].copy_from_slice(&self.data[base..base + take]);
            offset += take as u64;
            out = &mut out[take..];
        }
    }
}

impl<const SETS: usize> Default for RomLruCache<SETS> {
    fn default() -> Self {
        Self::new()
    }
}

/// Contiguous byte extent inside the backing [`BlockStorage`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RomExtent {
    pub file_offset: u64,
    pub len: u64,
}

/// Logical contiguous ROM region mapped onto 0, 1, or many [`RomExtent`]s in [`BlockStorage`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamRegion {
    pub extents: Vec<RomExtent>,
    pub total_len: u64,
}

impl StreamRegion {
    pub fn empty() -> Self {
        Self {
            extents: Vec::new(),
            total_len: 0,
        }
    }

    pub fn single(file_offset: u64, len: u64) -> Self {
        if len == 0 {
            Self::empty()
        } else {
            Self {
                extents: vec![RomExtent { file_offset, len }],
                total_len: len,
            }
        }
    }

    pub fn from_extents(extents: Vec<RomExtent>) -> Self {
        let total_len = extents
            .iter()
            .fold(0u64, |acc, e| acc.saturating_add(e.len));
        Self { extents, total_len }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    /// Translates a logical region byte offset into `(absolute_file_offset, contiguous_remaining)`.
    #[inline]
    pub fn translate(&self, logical_offset: u64) -> Option<(u64, u64)> {
        if self.total_len == 0 {
            return None;
        }
        let mut rem = logical_offset % self.total_len;
        if self.extents.len() == 1 {
            let e = self.extents[0];
            return Some((e.file_offset + rem, e.len - rem));
        }
        for e in &self.extents {
            if rem < e.len {
                return Some((e.file_offset + rem, e.len - rem));
            }
            rem -= e.len;
        }
        None
    }
}

/// C-ROM storage layout inside [`BlockStorage`].
#[derive(Clone, Debug)]
pub enum CromLayout {
    /// No C-ROM mounted.
    Empty,
    /// Pre-interleaved NeoSD `.neo` or Darksoft `.crom`/`crom*` stream where each 4-byte quad is
    /// stored in authentic byte-interleaved `[c_odd[0], c_even[0], c_odd[1], c_even[1]]` =
    /// `[bp0, bp2, bp1, bp3]` order.
    LinearInterleaved(StreamRegion),
    /// Paired odd/even Neo Geo C-ROM chips (`(c1, c2)`, `(c3, c4)`, ...) where each pair contributes
    /// `odd[2*k], odd[2*k+1]` (bitplanes 0..1) and `even[2*k], even[2*k+1]` (bitplanes 2..3).
    PairedChips {
        pairs: Vec<(RomExtent, RomExtent)>,
        total_len: u64,
    },
}

impl CromLayout {
    #[inline]
    pub fn total_len(&self) -> u64 {
        match self {
            Self::Empty => 0,
            Self::LinearInterleaved(r) => r.total_len,
            Self::PairedChips { total_len, .. } => *total_len,
        }
    }

    /// Total number of `16×16` (128-byte) sprite tiles available.
    #[inline]
    pub fn tile_count(&self) -> u32 {
        (self.total_len() / 128) as u32
    }

    /// Reads the 4 bitplane bytes (`[bp0, bp1, bp2, bp3]`) for one 8-pixel half-row of a `16×16`
    /// sprite tile (`tile_byte_offset` is a multiple of 4 within `tile * 128 .. tile * 128 + 128`).
    #[inline]
    pub fn read_bitplane_quad<const SETS: usize>(
        &self,
        source: &SharedBlockSource,
        cache: &mut RomLruCache<SETS>,
        tile_byte_offset: u64,
    ) -> [u8; 4] {
        match self {
            Self::Empty => [0; 4],
            Self::LinearInterleaved(region) => {
                let mut quad = [0u8; 4];
                if let Some((abs_off, avail)) = region.translate(tile_byte_offset) {
                    if avail >= 4 {
                        cache.read_slice(source, abs_off, &mut quad);
                    } else {
                        for (i, slot) in quad.iter_mut().enumerate() {
                            if let Some((b_off, _)) = region.translate(tile_byte_offset + i as u64)
                            {
                                *slot = cache.read_byte(source, b_off);
                            }
                        }
                    }
                }
                // Authentic `.neo` / `ROM_LOAD16_BYTE` interleave stores `[bp0, bp2, bp1, bp3]`;
                // reorder middle two bytes to `[bp0, bp1, bp2, bp3]` for LSPC2 decoding.
                [quad[0], quad[2], quad[1], quad[3]]
            }
            Self::PairedChips { pairs, total_len } => {
                if *total_len == 0 || pairs.is_empty() {
                    return [0; 4];
                }
                let mut rem = (tile_byte_offset % *total_len) & !3u64;
                for &(odd, even) in pairs {
                    let pair_len = odd.len.min(even.len) * 2;
                    if rem < pair_len {
                        let chip_off = rem >> 1; // 2 bytes from odd + 2 bytes from even per 4 bytes
                        let mut lo = [0u8; 2];
                        let mut hi = [0u8; 2];
                        cache.read_slice(source, odd.file_offset + chip_off, &mut lo);
                        cache.read_slice(source, even.file_offset + chip_off, &mut hi);
                        return [lo[0], lo[1], hi[0], hi[1]];
                    }
                    rem -= pair_len;
                }
                [0; 4]
            }
        }
    }
}

/// Zero-`dyn` V-ROM streaming reader implementing [`AdpcmRomRead`] directly over [`RomLruCache`].
pub struct VromLruReader<'a, const SETS: usize> {
    source: &'a SharedBlockSource,
    region: &'a StreamRegion,
    cache: &'a mut RomLruCache<SETS>,
}

impl<'a, const SETS: usize> VromLruReader<'a, SETS> {
    #[inline]
    pub fn new(
        source: &'a SharedBlockSource,
        region: &'a StreamRegion,
        cache: &'a mut RomLruCache<SETS>,
    ) -> Self {
        Self {
            source,
            region,
            cache,
        }
    }
}

impl<const SETS: usize> AdpcmRomRead for VromLruReader<'_, SETS> {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        if let Some((abs_off, _)) = self.region.translate(u64::from(addr)) {
            self.cache.read_byte(self.source, abs_off)
        } else {
            0
        }
    }
}

/// Metadata extracted from an unencrypted `.neo`, `.zip`, or raw P-ROM cartridge.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NeoGeoCartMetadata {
    pub format: &'static str,
    pub name: String,
    pub manufacturer: String,
    pub year: u32,
    pub genre: u32,
    pub screenshot: u32,
    pub ngh: u32,
    pub p_size: u64,
    pub s_size: u64,
    pub m_size: u64,
    pub v1_size: u64,
    pub v2_size: u64,
    pub c_size: u64,
}

/// Complete mounted SNK Neo Geo cartridge (resident P/S/M + zero-copy `BlockStorage` LRU C/V).
pub struct NeoGeoCartridge {
    pub meta: NeoGeoCartMetadata,
    pub fingerprint: [u8; 32],

    /// Resident 68000 P-ROM (big-endian normalized).
    pub p_rom: Vec<u8>,
    /// Sparse CoW P-ROM cheat overlay (`(addr, patched_byte)` sorted by `addr`).
    p_rom_patches: Vec<(u32, u8)>,
    /// Resident Cartridge S-ROM (`8×8` Fix layer tiles).
    pub s_rom: Vec<u8>,
    /// Resident Z80 M-ROM (sound program ROM).
    pub m_rom: Vec<u8>,

    /// Backing synchronous `BlockStorage` for >64 MiB C-ROM and V-ROM streaming.
    pub source: SharedBlockSource,
    /// C-ROM sprite tile streaming layout (never copied into heap RAM).
    pub c_layout: CromLayout,
    /// V1-ROM (YM2610 ADPCM-A) streaming region.
    pub v1_region: StreamRegion,
    /// V2-ROM (YM2610 ADPCM-B) streaming region (aliases `v1_region` if V2 absent).
    pub v2_region: StreamRegion,
    /// Dedicated **64 KiB** (`16 sets × 4 ways × 1 KiB`) Rust LRU cache for C-ROM sprites.
    pub c_cache: RomLruCache<16>,
    /// Dedicated **32 KiB** (`8 sets × 4 ways × 1 KiB`) Rust LRU cache for V1 ADPCM-A samples.
    pub v1_cache: RomLruCache<8>,
    /// Dedicated **32 KiB** (`8 sets × 4 ways × 1 KiB`) Rust LRU cache for V2 ADPCM-B samples.
    pub v2_cache: RomLruCache<8>,
}

impl NeoGeoCartridge {
    /// Creates an empty unmounted cartridge stub.
    pub fn empty() -> Self {
        Self {
            meta: NeoGeoCartMetadata {
                format: "empty",
                ..NeoGeoCartMetadata::default()
            },
            fingerprint: [0u8; 32],
            p_rom: Vec::new(),
            p_rom_patches: Vec::new(),
            s_rom: Vec::new(),
            m_rom: Vec::new(),
            source: SharedBlockSource::empty(),
            c_layout: CromLayout::Empty,
            v1_region: StreamRegion::empty(),
            v2_region: StreamRegion::empty(),
            c_cache: RomLruCache::new(),
            v1_cache: RomLruCache::new(),
            v2_cache: RomLruCache::new(),
        }
    }

    /// Mounts an unencrypted `.neo` container, uncompressed PKZIP STORE bundle, or raw P-ROM
    /// from any synchronous [`BlockStorage`] without copying large C-ROM or V-ROM into heap RAM.
    pub fn from_storage(mut storage: Box<dyn BlockStorage>) -> Result<Self, CoreError> {
        let total_len = storage.len();
        if total_len < 16 {
            return Err(CoreError::InvalidMedia(format!(
                "Neo Geo media too small ({total_len} bytes)"
            )));
        }

        let probe_len = (total_len as usize).min(NEO_HEADER_BYTES);
        let mut head = vec![0u8; probe_len];
        storage.read_exact_at(0, &mut head)?;

        // Reject explicitly encrypted proprietary container signatures immediately.
        if let Some(reason) = detect_encrypted_magic(&head) {
            return Err(CoreError::EncryptedMediaUnsupported(reason));
        }

        // 1. Unencrypted `.neo` container (`NEO\x01` or `NEO\x00`).
        if head.len() >= 4 && &head[0..3] == b"NEO" {
            let ver = head[3];
            if ver > 1 {
                return Err(CoreError::EncryptedMediaUnsupported(
                    "encrypted or unsupported .neo container version",
                ));
            }
            return Self::open_neo_container(storage, &head);
        }

        // 2. Unencrypted PKZIP STORE bundle (`PK\x03\x04`).
        if head.len() >= 4 && &head[0..4] == b"PK\x03\x04" {
            return Self::open_zip_bundle(storage);
        }

        // 3. Raw unencrypted 68000 P-ROM binary.
        Self::open_raw_prom(storage)
    }

    /// Convenience helper mounting a byte slice via [`MemoryBlockStorage`].
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, CoreError> {
        Self::from_storage(Box::new(MemoryBlockStorage::new_read_only(bytes)))
    }

    fn open_neo_container(
        mut storage: Box<dyn BlockStorage>,
        head: &[u8],
    ) -> Result<Self, CoreError> {
        let total_len = storage.len();
        if total_len < NEO_HEADER_BYTES as u64 || head.len() < NEO_HEADER_BYTES {
            return Err(CoreError::InvalidMedia(String::from(
                ".neo container smaller than 4096-byte header",
            )));
        }

        // Reject explicit encryption marker in reserved `.neo` metadata area if set.
        if &head[0x03FC..0x0400] == b"ENC\0" || &head[0x03FC..0x0400] == b"CMC4" {
            return Err(CoreError::EncryptedMediaUnsupported(
                "encrypted .neo container is not supported",
            ));
        }

        let p_size = u64::from(read_u32_le(head, 4));
        let s_size = u64::from(read_u32_le(head, 8));
        let m_size = u64::from(read_u32_le(head, 12));
        let v1_size = u64::from(read_u32_le(head, 16));
        let v2_size = u64::from(read_u32_le(head, 20));
        let c_size = u64::from(read_u32_le(head, 24));
        let year = read_u32_le(head, 28);
        let genre = read_u32_le(head, 32);
        let screenshot = read_u32_le(head, 36);
        let ngh = read_u32_le(head, 40);
        let name = read_cstr_ascii(&head[44..77]);
        let manufacturer = read_cstr_ascii(&head[77..94]);

        let p_off = NEO_HEADER_BYTES as u64;
        let s_off = p_off.checked_add(p_size).ok_or_else(overflow_err)?;
        let m_off = s_off.checked_add(s_size).ok_or_else(overflow_err)?;
        let v1_off = m_off.checked_add(m_size).ok_or_else(overflow_err)?;
        let v2_off = v1_off.checked_add(v1_size).ok_or_else(overflow_err)?;
        let c_off = v2_off.checked_add(v2_size).ok_or_else(overflow_err)?;
        let end_off = c_off.checked_add(c_size).ok_or_else(overflow_err)?;

        if end_off > total_len {
            return Err(CoreError::InvalidMedia(format!(
                ".neo payload extends beyond file end (declared {end_off} B, actual {total_len} B)"
            )));
        }
        if p_size > MAX_RESIDENT_P_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                ".neo P-ROM too large ({p_size} B)"
            )));
        }
        if s_size > MAX_RESIDENT_S_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                ".neo S-ROM too large ({s_size} B)"
            )));
        }
        if m_size > MAX_RESIDENT_M_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                ".neo M-ROM too large ({m_size} B)"
            )));
        }

        let mut p_rom = read_exact_vec(&mut *storage, p_off, p_size as usize)?;
        normalize_prom_endianness(&mut p_rom);
        let s_rom = read_exact_vec(&mut *storage, s_off, s_size as usize)?;
        let m_rom = read_exact_vec(&mut *storage, m_off, m_size as usize)?;

        let fingerprint = compute_fast_fingerprint(&mut *storage, head, &p_rom, &s_rom, &m_rom);

        let v1_region = StreamRegion::single(v1_off, v1_size);
        let v2_region = if v2_size > 0 {
            StreamRegion::single(v2_off, v2_size)
        } else {
            v1_region.clone()
        };
        let c_layout = if c_size > 0 {
            CromLayout::LinearInterleaved(StreamRegion::single(c_off, c_size))
        } else {
            CromLayout::Empty
        };

        Ok(Self {
            meta: NeoGeoCartMetadata {
                format: "neo",
                name,
                manufacturer,
                year,
                genre,
                screenshot,
                ngh,
                p_size,
                s_size,
                m_size,
                v1_size,
                v2_size,
                c_size,
            },
            fingerprint,
            p_rom,
            p_rom_patches: Vec::new(),
            s_rom,
            m_rom,
            source: SharedBlockSource::new(storage),
            c_layout,
            v1_region,
            v2_region,
            c_cache: RomLruCache::new(),
            v1_cache: RomLruCache::new(),
            v2_cache: RomLruCache::new(),
        })
    }

    fn open_zip_bundle(mut storage: Box<dyn BlockStorage>) -> Result<Self, CoreError> {
        let total_len = storage.len();
        if total_len < 22 {
            return Err(CoreError::InvalidMedia(String::from(
                "truncated ZIP archive",
            )));
        }

        // Locate End of Central Directory (PK\x05\x06) near the tail of the stream.
        let tail_len = (total_len.min(65_557)) as usize;
        let tail_off = total_len - tail_len as u64;
        let mut tail = vec![0u8; tail_len];
        storage.read_exact_at(tail_off, &mut tail)?;

        let eocd_rel = find_zip_eocd(&tail).ok_or_else(|| {
            CoreError::InvalidMedia(String::from("ZIP End of Central Directory not found"))
        })?;
        let eocd = &tail[eocd_rel..];
        let entry_count = usize::from(read_u16_le(eocd, 10));
        let cd_size = u64::from(read_u32_le(eocd, 12));
        let cd_offset = u64::from(read_u32_le(eocd, 16));

        if cd_offset.saturating_add(cd_size) > total_len || cd_size > 16 * 1024 * 1024 {
            return Err(CoreError::InvalidMedia(String::from(
                "ZIP Central Directory out of bounds",
            )));
        }

        let mut cd = vec![0u8; cd_size as usize];
        storage.read_exact_at(cd_offset, &mut cd)?;

        let mut p_entries: Vec<ZipEntry> = Vec::new();
        let mut c_entries: Vec<ZipEntry> = Vec::new();
        let mut s_entries: Vec<ZipEntry> = Vec::new();
        let mut m_entries: Vec<ZipEntry> = Vec::new();
        let mut v1_entries: Vec<ZipEntry> = Vec::new();
        let mut v2_entries: Vec<ZipEntry> = Vec::new();

        let mut cursor = 0usize;
        for _ in 0..entry_count {
            if cursor + 46 > cd.len() || &cd[cursor..cursor + 4] != b"PK\x01\x02" {
                return Err(CoreError::InvalidMedia(String::from(
                    "corrupted ZIP Central Directory header",
                )));
            }
            let flags = read_u16_le(&cd, cursor + 8);
            let method = read_u16_le(&cd, cursor + 10);
            let comp_size = u64::from(read_u32_le(&cd, cursor + 20));
            let uncomp_size = u64::from(read_u32_le(&cd, cursor + 24));
            let name_len = usize::from(read_u16_le(&cd, cursor + 28));
            let extra_len = usize::from(read_u16_le(&cd, cursor + 30));
            let comment_len = usize::from(read_u16_le(&cd, cursor + 32));
            let local_off = u64::from(read_u32_le(&cd, cursor + 42));

            let name_end = cursor + 46 + name_len;
            if name_end + extra_len + comment_len > cd.len() {
                return Err(CoreError::InvalidMedia(String::from(
                    "truncated ZIP Central Directory entry",
                )));
            }
            let name = String::from_utf8_lossy(&cd[cursor + 46..name_end]).into_owned();
            cursor = name_end + extra_len + comment_len;

            // Reject any encrypted ZIP entry (standard PKZIP bit 0, strong bit 6, or WinZip AES 99).
            if (flags & 0x0001) != 0 || (flags & 0x0040) != 0 || method == 99 {
                return Err(CoreError::EncryptedMediaUnsupported(
                    "encrypted ZIP ROM bundle is not supported",
                ));
            }
            // Skip directory entries.
            if name.ends_with('/') || (uncomp_size == 0 && comp_size == 0) {
                continue;
            }
            if method != 0 && method != 8 {
                return Err(CoreError::UnsupportedFormat(format!(
                    "ZIP entry '{name}' uses unsupported compression method {method}; only STORE (0) and DEFLATE (8) are supported"
                )));
            }

            // Read 30-byte Local File Header to obtain exact raw data offset inside BlockStorage.
            if local_off.saturating_add(30) > total_len {
                return Err(CoreError::InvalidMedia(String::from(
                    "ZIP Local File Header out of bounds",
                )));
            }
            let mut lfh = [0u8; 30];
            storage.read_exact_at(local_off, &mut lfh)?;
            if &lfh[0..4] != b"PK\x03\x04" {
                return Err(CoreError::InvalidMedia(String::from(
                    "invalid ZIP Local File Header magic",
                )));
            }
            let lfh_flags = read_u16_le(&lfh, 6);
            if (lfh_flags & 0x0001) != 0 || (lfh_flags & 0x0040) != 0 {
                return Err(CoreError::EncryptedMediaUnsupported(
                    "encrypted ZIP ROM entry is not supported",
                ));
            }
            let lfh_name_len = u64::from(read_u16_le(&lfh, 26));
            let lfh_extra_len = u64::from(read_u16_le(&lfh, 28));
            let data_off = local_off
                .checked_add(30)
                .and_then(|v| v.checked_add(lfh_name_len))
                .and_then(|v| v.checked_add(lfh_extra_len))
                .ok_or_else(overflow_err)?;
            let stored_len = if method == 0 {
                comp_size.min(uncomp_size)
            } else {
                comp_size
            };
            if data_off.saturating_add(stored_len) > total_len {
                return Err(CoreError::InvalidMedia(format!(
                    "ZIP entry '{name}' payload out of bounds"
                )));
            }

            let part_kind = classify_zip_rom_part(&name);
            let entry = ZipEntry {
                name,
                method,
                comp_offset: data_off,
                comp_size: stored_len,
                uncomp_size,
                pre_interleaved_c: matches!(part_kind, RomPartKind::CPreInterleaved),
            };
            match part_kind {
                RomPartKind::P => p_entries.push(entry),
                RomPartKind::C | RomPartKind::CPreInterleaved => c_entries.push(entry),
                RomPartKind::S => s_entries.push(entry),
                RomPartKind::M => m_entries.push(entry),
                RomPartKind::V1 => v1_entries.push(entry),
                RomPartKind::V2 => v2_entries.push(entry),
                RomPartKind::Other => {}
            }
        }

        if p_entries.is_empty() && c_entries.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "ZIP archive contains no recognized Neo Geo P/C/S/M/V ROM entries",
            )));
        }

        p_entries.sort_by(|a, b| natural_cmp_rom_name(&a.name, &b.name));
        c_entries.sort_by(|a, b| natural_cmp_rom_name(&a.name, &b.name));
        s_entries.sort_by(|a, b| natural_cmp_rom_name(&a.name, &b.name));
        m_entries.sort_by(|a, b| natural_cmp_rom_name(&a.name, &b.name));
        v1_entries.sort_by(|a, b| natural_cmp_rom_name(&a.name, &b.name));
        v2_entries.sort_by(|a, b| natural_cmp_rom_name(&a.name, &b.name));

        // Load resident P, S, and M directly into RAM (inflating DEFLATE entries if needed).
        // When a multi-chip P-ROM bundle has a `< 1 MiB` first chip (`p1`), mirror-pad `p1` to
        // `1 MiB` so `p2` lands at `$200000` (offset `0x10_0000`) instead of `0x08_0000`.
        let mut p_rom = read_zip_prom_entries(&mut *storage, &p_entries, MAX_RESIDENT_P_BYTES)?;
        normalize_prom_endianness(&mut p_rom);
        let s_rom = read_zip_entries_vec(&mut *storage, &s_entries, MAX_RESIDENT_S_BYTES)?;
        let m_rom = read_zip_entries_vec(&mut *storage, &m_entries, MAX_RESIDENT_M_BYTES)?;

        // Keep STORE C/V streaming zero-copy directly from `BlockStorage`; inflate DEFLATE C/V
        // entries into a read-only backing buffer when compressed MAME `.zip` sets are mounted.
        let any_cv_deflated = c_entries
            .iter()
            .chain(v1_entries.iter())
            .chain(v2_entries.iter())
            .any(|e| e.method == 8);

        let (cv_source, c_extents, v1_extents, v2_extents) = if !any_cv_deflated {
            let c_exts: Vec<RomExtent> = c_entries
                .iter()
                .map(|e| RomExtent {
                    file_offset: e.comp_offset,
                    len: e.comp_size,
                })
                .collect();
            let v1_exts: Vec<RomExtent> = v1_entries
                .iter()
                .map(|e| RomExtent {
                    file_offset: e.comp_offset,
                    len: e.comp_size,
                })
                .collect();
            let v2_exts: Vec<RomExtent> = v2_entries
                .iter()
                .map(|e| RomExtent {
                    file_offset: e.comp_offset,
                    len: e.comp_size,
                })
                .collect();
            let fp = compute_fast_fingerprint(&mut *storage, &cd, &p_rom, &s_rom, &m_rom);
            (
                (SharedBlockSource::new(storage), fp),
                c_exts,
                v1_exts,
                v2_exts,
            )
        } else {
            let fp = compute_fast_fingerprint(&mut *storage, &cd, &p_rom, &s_rom, &m_rom);
            let mut inflated = Vec::new();
            let mut c_exts = Vec::with_capacity(c_entries.len());
            let mut v1_exts = Vec::with_capacity(v1_entries.len());
            let mut v2_exts = Vec::with_capacity(v2_entries.len());
            for entry in &c_entries {
                c_exts.push(append_zip_entry_to_buf(
                    &mut *storage,
                    entry,
                    &mut inflated,
                    MAX_INFLATED_CV_BYTES,
                )?);
            }
            for entry in &v1_entries {
                v1_exts.push(append_zip_entry_to_buf(
                    &mut *storage,
                    entry,
                    &mut inflated,
                    MAX_INFLATED_CV_BYTES,
                )?);
            }
            for entry in &v2_entries {
                v2_exts.push(append_zip_entry_to_buf(
                    &mut *storage,
                    entry,
                    &mut inflated,
                    MAX_INFLATED_CV_BYTES,
                )?);
            }
            (
                (
                    SharedBlockSource::new(Box::new(MemoryBlockStorage::new_read_only(inflated))),
                    fp,
                ),
                c_exts,
                v1_exts,
                v2_exts,
            )
        };
        let (source, fingerprint) = cv_source;

        let v1_raw = StreamRegion::from_extents(v1_extents);
        let v2_raw = StreamRegion::from_extents(v2_extents);
        let (v1_region, v2_region, v1_size, v2_size) =
            match (!v1_raw.is_empty(), !v2_raw.is_empty()) {
                (true, true) => {
                    let s1 = v1_raw.total_len;
                    let s2 = v2_raw.total_len;
                    (v1_raw, v2_raw, s1, s2)
                }
                (true, false) => {
                    let s1 = v1_raw.total_len;
                    let v2_clone = v1_raw.clone();
                    (v1_raw, v2_clone, s1, 0)
                }
                (false, true) => {
                    let s2 = v2_raw.total_len;
                    let v1_clone = v2_raw.clone();
                    (v1_clone, v2_raw, 0, s2)
                }
                (false, false) => (StreamRegion::empty(), StreamRegion::empty(), 0, 0),
            };

        let all_pre_interleaved =
            !c_entries.is_empty() && c_entries.iter().all(|e| e.pre_interleaved_c);
        let c_layout = if c_extents.is_empty() {
            CromLayout::Empty
        } else if all_pre_interleaved || c_extents.len() == 1 || !c_extents.len().is_multiple_of(2)
        {
            CromLayout::LinearInterleaved(StreamRegion::from_extents(c_extents))
        } else {
            let mut pairs = Vec::with_capacity(c_extents.len() / 2);
            let mut total_c = 0u64;
            for pair in c_extents.chunks_exact(2) {
                let odd = pair[0];
                let even = pair[1];
                total_c = total_c.saturating_add(odd.len.min(even.len) * 2);
                pairs.push((odd, even));
            }
            CromLayout::PairedChips {
                pairs,
                total_len: total_c,
            }
        };

        let c_size = c_layout.total_len();
        let p_size = p_rom.len() as u64;
        let s_size = s_rom.len() as u64;
        let m_size = m_rom.len() as u64;

        Ok(Self {
            meta: NeoGeoCartMetadata {
                format: "zip",
                name: String::from("ZIP Bundle"),
                manufacturer: String::new(),
                year: 0,
                genre: 0,
                screenshot: 0,
                ngh: 0,
                p_size,
                s_size,
                m_size,
                v1_size,
                v2_size,
                c_size,
            },
            fingerprint,
            p_rom,
            p_rom_patches: Vec::new(),
            s_rom,
            m_rom,
            source,
            c_layout,
            v1_region,
            v2_region,
            c_cache: RomLruCache::new(),
            v1_cache: RomLruCache::new(),
            v2_cache: RomLruCache::new(),
        })
    }

    fn open_raw_prom(mut storage: Box<dyn BlockStorage>) -> Result<Self, CoreError> {
        let total_len = storage.len();
        if total_len > MAX_RESIDENT_P_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "raw P-ROM exceeds {MAX_RESIDENT_P_BYTES} bytes ({total_len} B)"
            )));
        }
        let mut p_rom = read_exact_vec(&mut *storage, 0, total_len as usize)?;
        normalize_prom_endianness(&mut p_rom);
        let fingerprint = compute_fast_fingerprint(&mut *storage, &[], &p_rom, &[], &[]);
        let p_size = p_rom.len() as u64;
        Ok(Self {
            meta: NeoGeoCartMetadata {
                format: "rom",
                name: String::from("Raw P-ROM"),
                manufacturer: String::new(),
                year: 0,
                genre: 0,
                screenshot: 0,
                ngh: 0,
                p_size,
                s_size: 0,
                m_size: 0,
                v1_size: 0,
                v2_size: 0,
                c_size: 0,
            },
            fingerprint,
            p_rom,
            p_rom_patches: Vec::new(),
            s_rom: Vec::new(),
            m_rom: Vec::new(),
            source: SharedBlockSource::empty(),
            c_layout: CromLayout::Empty,
            v1_region: StreamRegion::empty(),
            v2_region: StreamRegion::empty(),
            c_cache: RomLruCache::new(),
            v1_cache: RomLruCache::new(),
            v2_cache: RomLruCache::new(),
        })
    }

    /// Synchronizes CoW P-ROM cheat patches from `CheatTable`.
    pub fn sync_rom_cheats(&mut self, entries: &[CheatEntry]) {
        self.p_rom_patches.clear();
        for entry in entries {
            if !entry.enabled {
                continue;
            }
            if let CheatKind::RomCompareReplace {
                addr,
                value,
                compare,
            } = entry.kind
            {
                let idx = addr as usize;
                if let Some(&orig) = self.p_rom.get(idx) {
                    if compare.is_none_or(|c| c == orig) {
                        self.p_rom_patches.push((addr, value));
                    }
                }
            }
        }
        self.p_rom_patches.sort_unstable_by_key(|&(a, _)| a);
    }

    /// Reads one byte from P-ROM at logical byte offset `off`, honoring CoW ROM cheats.
    #[inline]
    pub fn read_p8(&self, off: usize) -> u8 {
        if self.p_rom.is_empty() {
            return 0xFF;
        }
        let idx = off % self.p_rom.len();
        if !self.p_rom_patches.is_empty() {
            if let Ok(pos) = self
                .p_rom_patches
                .binary_search_by_key(&(idx as u32), |&(a, _)| a)
            {
                return self.p_rom_patches[pos].1;
            }
        }
        self.p_rom[idx]
    }

    /// Reads a big-endian 16-bit word from P-ROM at even logical byte offset `off`.
    #[inline]
    pub fn read_p16(&self, off: usize) -> u16 {
        let hi = self.read_p8(off);
        let lo = self.read_p8(off.wrapping_add(1));
        u16::from_be_bytes([hi, lo])
    }

    /// Reads one byte from Z80 M-ROM at logical offset `off` (wrapping cleanly).
    #[inline]
    pub fn read_m8(&self, off: usize) -> u8 {
        if self.m_rom.is_empty() {
            0x00
        } else {
            self.m_rom[off % self.m_rom.len()]
        }
    }

    /// Reads one byte from Cartridge S-ROM (or returns `None` when no S-ROM is present).
    #[inline]
    pub fn read_s8(&self, off: usize) -> Option<u8> {
        if self.s_rom.is_empty() {
            None
        } else {
            Some(self.s_rom[off % self.s_rom.len()])
        }
    }

    /// Reads 4 bitplane bytes (`[bp0, bp1, bp2, bp3]`) for a C-ROM sprite tile half-row
    /// through the dedicated 64 KiB Rust LRU cache.
    #[inline]
    pub fn read_c_bitplanes(&mut self, tile_byte_offset: u64) -> [u8; 4] {
        self.c_layout
            .read_bitplane_quad(&self.source, &mut self.c_cache, tile_byte_offset)
    }

    /// Returns a zero-`dyn` pair of [`VromLruReader`]s (`ADPCM-A` over V1, `ADPCM-B` over V2/V1)
    /// suitable for passing directly to [`wasmulator_sound_opn::OpnChip::step_cycles_with_rom`].
    #[inline]
    pub fn vrom_readers(&mut self) -> (VromLruReader<'_, 8>, VromLruReader<'_, 8>) {
        (
            VromLruReader::new(&self.source, &self.v1_region, &mut self.v1_cache),
            VromLruReader::new(&self.source, &self.v2_region, &mut self.v2_cache),
        )
    }

    /// Clears all streaming LRU caches (used on reset / diagnostics).
    pub fn clear_lru_caches(&mut self) {
        self.c_cache.clear();
        self.v1_cache.clear();
        self.v2_cache.clear();
    }

    #[inline]
    pub const fn c_cache_stats(&self) -> RomLruStats {
        self.c_cache.stats()
    }

    #[inline]
    pub const fn v1_cache_stats(&self) -> RomLruStats {
        self.v1_cache.stats()
    }

    #[inline]
    pub const fn v2_cache_stats(&self) -> RomLruStats {
        self.v2_cache.stats()
    }
}

struct ZipEntry {
    name: String,
    method: u16,
    comp_offset: u64,
    comp_size: u64,
    uncomp_size: u64,
    pre_interleaved_c: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RomPartKind {
    P,
    C,
    CPreInterleaved,
    S,
    M,
    V1,
    V2,
    Other,
}

/// Classifies a ZIP bundle entry filename covering standard MAME extensions (`.p*`/`.sp*`/`.ep*`/
/// `.c*`/`.s*`/`.m*`/`.v*`), `.bin`/`.rom` chip suffixes, and extensionless Darksoft filenames
/// (`prom`, `crom*`, `srom`, `m1rom`, `vroma*`, `vromb*`).
fn classify_zip_rom_part(path: &str) -> RomPartKind {
    let base = path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(path)
        .trim()
        .to_ascii_lowercase();

    // Check Darksoft-style names (both extensionless and `.bin`/`.rom` suffixed).
    let stem_for_darksoft = base
        .strip_suffix(".bin")
        .or_else(|| base.strip_suffix(".rom"))
        .unwrap_or(base.as_str());
    if stem_for_darksoft == "prom" || is_prefix_digits(stem_for_darksoft, b"prom") {
        return RomPartKind::P;
    }
    if stem_for_darksoft == "crom" || is_prefix_digits(stem_for_darksoft, b"crom") {
        return RomPartKind::CPreInterleaved;
    }
    if stem_for_darksoft == "srom" || is_prefix_digits(stem_for_darksoft, b"srom") {
        return RomPartKind::S;
    }
    if stem_for_darksoft == "m1rom"
        || stem_for_darksoft == "mrom"
        || is_prefix_digits(stem_for_darksoft, b"m1rom")
        || is_prefix_digits(stem_for_darksoft, b"mrom")
    {
        return RomPartKind::M;
    }
    if stem_for_darksoft == "vroma" || is_prefix_digits(stem_for_darksoft, b"vroma") {
        return RomPartKind::V1;
    }
    if stem_for_darksoft == "vromb" || is_prefix_digits(stem_for_darksoft, b"vromb") {
        return RomPartKind::V2;
    }

    if let Some((stem, ext)) = base.rsplit_once('.') {
        if ext == "prom"
            || is_letter_digits(ext, b'p')
            || is_prefix_digits(ext, b"sp")
            || is_prefix_digits(ext, b"ep")
        {
            return RomPartKind::P;
        }
        if ext == "crom" {
            return RomPartKind::CPreInterleaved;
        }
        if is_letter_digits(ext, b'c') {
            return RomPartKind::C;
        }
        if ext == "srom" || is_letter_digits(ext, b's') {
            return RomPartKind::S;
        }
        if ext == "mrom" || is_letter_digits(ext, b'm') {
            return RomPartKind::M;
        }
        if ext == "vrom" || is_letter_digits(ext, b'v') {
            return RomPartKind::V1;
        }
        if ext == "bin" || ext == "rom" {
            let tail = stem.rsplit(['-', '_', '.']).next().unwrap_or(stem);
            if is_letter_digits(tail, b'p')
                || is_prefix_digits(tail, b"sp")
                || is_prefix_digits(tail, b"ep")
            {
                return RomPartKind::P;
            }
            if is_letter_digits(tail, b'c') {
                return RomPartKind::C;
            }
            if is_letter_digits(tail, b's') {
                return RomPartKind::S;
            }
            if is_letter_digits(tail, b'm') {
                return RomPartKind::M;
            }
            if is_letter_digits(tail, b'v') {
                return RomPartKind::V1;
            }
        }
    }
    RomPartKind::Other
}

fn is_letter_digits(s: &str, letter: u8) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 2 && bytes[0] == letter && bytes[1..].iter().all(u8::is_ascii_digit)
}

fn is_prefix_digits(s: &str, prefix: &[u8]) -> bool {
    let bytes = s.as_bytes();
    bytes.len() > prefix.len()
        && bytes.starts_with(prefix)
        && bytes[prefix.len()..].iter().all(u8::is_ascii_digit)
}

/// Natural numeric filename comparator (`c2` before `c10`, case-insensitive on ASCII).
fn natural_cmp_rom_name(a: &str, b: &str) -> core::cmp::Ordering {
    let ba = a.rsplit(['/', '\\']).next().unwrap_or(a).as_bytes();
    let bb = b.rsplit(['/', '\\']).next().unwrap_or(b).as_bytes();
    let mut ia = 0usize;
    let mut ib = 0usize;
    while ia < ba.len() && ib < bb.len() {
        let ca = ba[ia];
        let cb = bb[ib];
        if ca.is_ascii_digit() && cb.is_ascii_digit() {
            let sa = ia;
            while ia < ba.len() && ba[ia].is_ascii_digit() {
                ia += 1;
            }
            let sb = ib;
            while ib < bb.len() && bb[ib].is_ascii_digit() {
                ib += 1;
            }
            let da = &ba[sa..ia];
            let db = &bb[sb..ib];
            let ta = &da[da.iter().position(|&c| c != b'0').unwrap_or(da.len())..];
            let tb = &db[db.iter().position(|&c| c != b'0').unwrap_or(db.len())..];
            let ord = ta
                .len()
                .cmp(&tb.len())
                .then_with(|| ta.cmp(tb))
                .then_with(|| da.len().cmp(&db.len()));
            if ord != core::cmp::Ordering::Equal {
                return ord;
            }
        } else {
            let ord = ca.to_ascii_lowercase().cmp(&cb.to_ascii_lowercase());
            if ord != core::cmp::Ordering::Equal {
                return ord;
            }
            ia += 1;
            ib += 1;
        }
    }
    ba.len().cmp(&bb.len()).then_with(|| a.cmp(b))
}

fn detect_encrypted_magic(head: &[u8]) -> Option<&'static str> {
    if head.len() < 4 {
        return None;
    }
    match &head[0..4] {
        b"NEOE" => Some("encrypted NEOE container is not supported"),
        b"CMC4" | b"CMC5" => Some("CMC42/CMC50 encrypted graphics ROM is not supported"),
        b"PCM2" => Some("PCM2 encrypted sound ROM is not supported"),
        b"SMA\0" | b"PVC\0" => Some("SMA/PVC encrypted program ROM is not supported"),
        _ => None,
    }
}

#[inline]
fn has_neogeo_header_sig(slice: &[u8]) -> bool {
    slice.len() >= 0x108
        && (&slice[0x100..0x107] == b"NEO-GEO"
            || (&slice[0x100..0x106] == b"EN-OEG" && slice[0x107] == b'O'))
}

/// Normalizes half-swapped `>= 2 MiB` P-ROMs (`"NEO-GEO"`/`"EN-OEG"` at `0x100100` instead of
/// `0x100`) and 16-bit byte-swapped raw P-ROM dumps (`"EN-OEG"` + `'O'`) into native big-endian
/// 68000 byte order (`"NEO-GEO"` at `0x100`). Strictly pure layout/endianness normalization.
fn normalize_prom_endianness(p_rom: &mut [u8]) {
    if p_rom.len() >= 0x20_0000
        && !has_neogeo_header_sig(&p_rom[..0x10_0000])
        && has_neogeo_header_sig(&p_rom[0x10_0000..0x20_0000])
    {
        let (first, rest) = p_rom.split_at_mut(0x10_0000);
        first.swap_with_slice(&mut rest[..0x10_0000]);
    }
    if p_rom.len() >= 0x108
        && &p_rom[0x100..0x107] != b"NEO-GEO"
        && &p_rom[0x100..0x106] == b"EN-OEG"
        && p_rom[0x107] == b'O'
    {
        for pair in p_rom.chunks_exact_mut(2) {
            pair.swap(0, 1);
        }
    }
}

fn read_exact_vec(
    storage: &mut dyn BlockStorage,
    offset: u64,
    len: usize,
) -> Result<Vec<u8>, CoreError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut buf = vec![0u8; len];
    storage.read_exact_at(offset, &mut buf)?;
    Ok(buf)
}

fn read_single_zip_entry(
    storage: &mut dyn BlockStorage,
    entry: &ZipEntry,
    max_bytes: u64,
) -> Result<Vec<u8>, CoreError> {
    if entry.method == 0 {
        if entry.comp_size > max_bytes {
            return Err(CoreError::InvalidMedia(format!(
                "ZIP entry '{}' exceeds limit ({} B > {max_bytes} B)",
                entry.name, entry.comp_size
            )));
        }
        return read_exact_vec(storage, entry.comp_offset, entry.comp_size as usize);
    }
    if entry.uncomp_size > max_bytes {
        return Err(CoreError::InvalidMedia(format!(
            "ZIP entry '{}' uncompressed size exceeds limit ({} B > {max_bytes} B)",
            entry.name, entry.uncomp_size
        )));
    }
    if entry.comp_size > max_bytes {
        return Err(CoreError::InvalidMedia(format!(
            "ZIP entry '{}' compressed size exceeds limit ({} B > {max_bytes} B)",
            entry.name, entry.comp_size
        )));
    }
    let comp = read_exact_vec(storage, entry.comp_offset, entry.comp_size as usize)?;
    let limit = (max_bytes as usize).max(entry.uncomp_size as usize);
    miniz_oxide::inflate::decompress_to_vec_with_limit(&comp, limit).map_err(|_| {
        CoreError::InvalidMedia(format!(
            "failed to inflate DEFLATE ZIP entry '{}'",
            entry.name
        ))
    })
}

fn read_zip_entries_vec(
    storage: &mut dyn BlockStorage,
    entries: &[ZipEntry],
    max_bytes: u64,
) -> Result<Vec<u8>, CoreError> {
    let mut out = Vec::new();
    for entry in entries {
        let remaining = max_bytes.saturating_sub(out.len() as u64);
        let chunk = read_single_zip_entry(storage, entry, remaining)?;
        if (out.len() as u64).saturating_add(chunk.len() as u64) > max_bytes {
            return Err(CoreError::InvalidMedia(format!(
                "resident ROM region exceeds limit (> {max_bytes} B)"
            )));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

fn read_zip_prom_entries(
    storage: &mut dyn BlockStorage,
    entries: &[ZipEntry],
    max_bytes: u64,
) -> Result<Vec<u8>, CoreError> {
    let mut out = Vec::new();
    for (idx, entry) in entries.iter().enumerate() {
        let remaining = max_bytes.saturating_sub(out.len() as u64);
        let chunk = read_single_zip_entry(storage, entry, remaining)?;
        if idx == 0 && entries.len() >= 2 && !chunk.is_empty() && chunk.len() < 0x10_0000 {
            // Mirror-pad `< 1 MiB` p1 up to `1 MiB` so p2 starts cleanly at banked offset `0x10_0000`.
            if 0x10_0000u64 > max_bytes {
                return Err(CoreError::InvalidMedia(format!(
                    "P-ROM exceeds limit (> {max_bytes} B)"
                )));
            }
            out.reserve(0x10_0000);
            while out.len() < 0x10_0000 {
                let take = (0x10_0000 - out.len()).min(chunk.len());
                out.extend_from_slice(&chunk[..take]);
            }
        } else {
            if (out.len() as u64).saturating_add(chunk.len() as u64) > max_bytes {
                return Err(CoreError::InvalidMedia(format!(
                    "P-ROM exceeds limit (> {max_bytes} B)"
                )));
            }
            out.extend_from_slice(&chunk);
        }
    }
    Ok(out)
}

fn append_zip_entry_to_buf(
    storage: &mut dyn BlockStorage,
    entry: &ZipEntry,
    dst: &mut Vec<u8>,
    max_total: u64,
) -> Result<RomExtent, CoreError> {
    let remaining = max_total.saturating_sub(dst.len() as u64);
    let chunk = read_single_zip_entry(storage, entry, remaining)?;
    let offset = dst.len() as u64;
    let len = chunk.len() as u64;
    if offset.saturating_add(len) > max_total {
        return Err(CoreError::InvalidMedia(format!(
            "inflated ZIP C/V ROM exceeds {max_total} byte limit"
        )));
    }
    dst.extend_from_slice(&chunk);
    Ok(RomExtent {
        file_offset: offset,
        len,
    })
}

fn find_zip_eocd(tail: &[u8]) -> Option<usize> {
    if tail.len() < 22 {
        return None;
    }
    let mut i = tail.len() - 22;
    loop {
        if &tail[i..i + 4] == b"PK\x05\x06" {
            let comment_len = usize::from(read_u16_le(tail, i + 20));
            if i + 22 + comment_len == tail.len() {
                return Some(i);
            }
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }
    None
}

fn compute_fast_fingerprint(
    storage: &mut dyn BlockStorage,
    header_or_cd: &[u8],
    p_rom: &[u8],
    s_rom: &[u8],
    m_rom: &[u8],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"WMLT-NEOGEO-V1");
    hasher.update(&storage.len().to_le_bytes());
    hasher.update(header_or_cd);
    hasher.update(p_rom);
    hasher.update(s_rom);
    hasher.update(m_rom);
    // Sample first and last 4 KiB of the backing container so large >64 MiB C/V edits
    // affect the fingerprint without ever reading 100 MiB into heap RAM.
    let len = storage.len();
    let sample_len = (len.min(4096)) as usize;
    if sample_len > 0 {
        let mut buf = [0u8; 4096];
        if storage.read_exact_at(0, &mut buf[..sample_len]).is_ok() {
            hasher.update(&buf[..sample_len]);
        }
        if len > 4096
            && storage
                .read_exact_at(len - sample_len as u64, &mut buf[..sample_len])
                .is_ok()
        {
            hasher.update(&buf[..sample_len]);
        }
    }
    hasher.finalize()
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_cstr_ascii(raw: &[u8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).trim().into()
}

fn overflow_err() -> CoreError {
    CoreError::Storage(StorageError::CorruptedData(String::from(
        "integer overflow parsing Neo Geo container offsets",
    )))
}
