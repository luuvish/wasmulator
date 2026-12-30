// SPDX-License-Identifier: MIT
//! Clean-room CHD v4 and v5 compressed optical disc reader over synchronous [`BlockStorage`].
//!
//! Supports uncompressed, copy/self, parent-error/chaining, Zlib/Deflate (`zlib`, `cdzl`),
//! LZ4 raw blocks (`lz4 `, `cdl4`, and `cdlz` fallback), pure-Rust clean-room LZMA (`lzma`,
//! `cdlz`), pure-Rust clean-room CD-FLAC (`flac`, `cdfl`), and 96-byte subchannel deflate
//! reassembly with an internal `no_std` LRU hunk cache.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::BlockStorage;

use crate::cue::{compute_disc_fingerprint, DiscToc, TrackDescriptor, TrackMode};
use crate::error::CdError;
use crate::flac::decode_flac_pcm_bytes;
use crate::hash::{crc16_ccitt, crc32_ieee};
use crate::lzma::{decode_lzma_raw, LzmaProps};
use crate::msf::{
    MODE2_FORM2_DATA_SIZE, MODE2_RAW_SIZE, RAW_SECTOR_SIZE, RAW_SECTOR_WITH_SUB_SIZE,
    SUBCHANNEL_SIZE, USER_DATA_SIZE,
};
use crate::sector::{
    chd_restore_ecc, synthesize_pregap_sector, synthesize_sector_from_2048,
    synthesize_sector_from_2324, synthesize_sector_from_2336,
};
use crate::CdImage;

/// CHD container magic signature (`b"MComprHD"`).
pub const CHD_MAGIC: [u8; 8] = *b"MComprHD";
/// CHD v4 fixed header length in bytes.
pub const CHD_V4_HEADER_LEN: usize = 108;
/// CHD v5 fixed header length in bytes.
pub const CHD_V5_HEADER_LEN: usize = 124;
/// CHD CD track padding alignment in frames.
pub const CHD_CD_TRACK_PADDING: u32 = 4;
/// Default internal LRU hunk cache capacity (in hunks).
pub const DEFAULT_CHD_CACHE_HUNKS: usize = 16;

// CHD v5 compressed map symbols
const COMP_TYPE_0: u8 = 0;
const COMP_TYPE_3: u8 = 3;
const COMP_NONE: u8 = 4;
const COMP_SELF: u8 = 5;
const COMP_PARENT: u8 = 6;
const COMP_RLE_SMALL: u8 = 7;
const COMP_RLE_LARGE: u8 = 8;
const COMP_SELF_0: u8 = 9;
const COMP_SELF_1: u8 = 10;
const COMP_PARENT_SELF: u8 = 11;
const COMP_PARENT_0: u8 = 12;
const COMP_PARENT_1: u8 = 13;

// CHD v4 map entry types (lower 4 bits of flags byte)
const V4_MAP_COMPRESSED: u8 = 1;
const V4_MAP_UNCOMPRESSED: u8 = 2;
const V4_MAP_MINI: u8 = 3;
const V4_MAP_SELF_HUNK: u8 = 4;
const V4_MAP_PARENT_HUNK: u8 = 5;
const V4_MAP_2ND_COMPRESSED: u8 = 6;
const V4_MAP_FLAG_NO_CRC: u8 = 0x10;

/// Supported CHD container versions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChdVersion {
    V4,
    V5,
}

/// Identified CHD hunk compression codec.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChdCodec {
    None,
    Zlib,
    Lzma,
    Lz4,
    Flac,
    CdZlib,
    CdLzma,
    CdLz4,
    CdFlac,
    Unknown([u8; 4]),
}

impl ChdCodec {
    /// Parses a CHD v5 4-byte compressor tag.
    pub const fn from_tag(tag: [u8; 4]) -> Self {
        match &tag {
            [0, 0, 0, 0] => Self::None,
            b"zlib" => Self::Zlib,
            b"lzma" => Self::Lzma,
            b"lz4 " | b"lz4\0" => Self::Lz4,
            b"flac" => Self::Flac,
            b"cdzl" => Self::CdZlib,
            b"cdlz" => Self::CdLzma,
            b"cdl4" => Self::CdLz4,
            b"cdfl" => Self::CdFlac,
            _ => Self::Unknown(tag),
        }
    }

    /// Parses a CHD v4 numeric compression ID.
    pub const fn from_v4_id(id: u32) -> Self {
        match id {
            0 => Self::None,
            1 | 2 => Self::Zlib,
            _ => Self::Unknown(id.to_be_bytes()),
        }
    }
}

/// Parsed CHD v4 or v5 header fields.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChdHeader {
    pub version: ChdVersion,
    pub codecs: [ChdCodec; 4],
    pub logical_bytes: u64,
    pub map_offset: u64,
    pub meta_offset: u64,
    pub hunk_bytes: u32,
    pub unit_bytes: u32,
    pub hunk_count: u32,
    pub sha1: [u8; 20],
    pub raw_sha1: [u8; 20],
    pub parent_sha1: [u8; 20],
}

/// Single metadata record parsed from the CHD metadata linked list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChdMetadataEntry {
    pub tag: [u8; 4],
    pub flags: u8,
    pub data: Vec<u8>,
}

/// Decoded hunk map entry (normalized across CHD v4 and v5).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HunkEntry {
    Zero,
    Uncompressed {
        offset: u64,
        crc_v4: Option<u32>,
        crc_v5: Option<u16>,
    },
    Compressed {
        codec_idx: u8,
        offset: u64,
        comp_len: u32,
        crc_v4: Option<u32>,
        crc_v5: Option<u16>,
    },
    Mini {
        pattern: [u8; 8],
    },
    SelfHunk {
        hunk_index: u32,
    },
    ParentUnit {
        unit_index: u64,
    },
}

/// Internal `no_std`-compatible LRU hunk cache.
struct HunkCacheSlot {
    hunk_idx: u32,
    data: Vec<u8>,
    prev: Option<usize>,
    next: Option<usize>,
}

struct HunkLruCache {
    hunk_bytes: usize,
    max_hunks: usize,
    index: BTreeMap<u32, usize>,
    slots: Vec<HunkCacheSlot>,
    head: Option<usize>,
    tail: Option<usize>,
    hits: u64,
    misses: u64,
}

impl HunkLruCache {
    fn new(hunk_bytes: usize, max_hunks: usize) -> Self {
        let cap = max_hunks.max(1);
        Self {
            hunk_bytes,
            max_hunks: cap,
            index: BTreeMap::new(),
            slots: Vec::with_capacity(cap),
            head: None,
            tail: None,
            hits: 0,
            misses: 0,
        }
    }

    fn detach(&mut self, slot: usize) {
        let prev = self.slots[slot].prev;
        let next = self.slots[slot].next;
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
        self.slots[slot].prev = None;
        self.slots[slot].next = None;
    }

    fn push_front(&mut self, slot: usize) {
        self.slots[slot].prev = None;
        self.slots[slot].next = self.head;
        if let Some(h) = self.head {
            self.slots[h].prev = Some(slot);
        } else {
            self.tail = Some(slot);
        }
        self.head = Some(slot);
    }

    fn promote(&mut self, slot: usize) {
        if self.head != Some(slot) {
            self.detach(slot);
            self.push_front(slot);
        }
    }

    fn get_slot(&mut self, hunk_idx: u32) -> Option<usize> {
        if let Some(&slot) = self.index.get(&hunk_idx) {
            self.hits += 1;
            self.promote(slot);
            Some(slot)
        } else {
            None
        }
    }

    fn allocate_slot(&mut self, hunk_idx: u32) -> usize {
        self.misses += 1;
        let slot = if self.slots.len() < self.max_hunks {
            let idx = self.slots.len();
            self.slots.push(HunkCacheSlot {
                hunk_idx,
                data: vec![0u8; self.hunk_bytes],
                prev: None,
                next: None,
            });
            idx
        } else {
            let victim = self.tail.expect("non-empty LRU cache must have tail");
            let old_hunk = self.slots[victim].hunk_idx;
            self.index.remove(&old_hunk);
            self.detach(victim);
            self.slots[victim].hunk_idx = hunk_idx;
            victim
        };
        self.index.insert(hunk_idx, slot);
        self.push_front(slot);
        slot
    }

    #[inline]
    fn slot_data(&self, slot: usize) -> &[u8] {
        &self.slots[slot].data
    }

    #[inline]
    fn slot_data_mut(&mut self, slot: usize) -> &mut [u8] {
        &mut self.slots[slot].data
    }
}

/// MSB-first bit reader for CHD v5 compressed map streams.
struct MapBitReader<'a> {
    src: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bits_in_buf: u32,
}

impl<'a> MapBitReader<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            byte_pos: 0,
            bit_buf: 0,
            bits_in_buf: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        while self.bits_in_buf <= 56 && self.byte_pos < self.src.len() {
            self.bit_buf = (self.bit_buf << 8) | (self.src[self.byte_pos] as u64);
            self.byte_pos += 1;
            self.bits_in_buf += 8;
        }
    }

    #[inline]
    fn peek(&mut self, count: u32) -> u32 {
        self.refill();
        if count == 0 {
            return 0;
        }
        if self.bits_in_buf >= count {
            ((self.bit_buf >> (self.bits_in_buf - count)) & ((1u64 << count) - 1)) as u32
        } else {
            let missing = count - self.bits_in_buf;
            ((self.bit_buf << missing) & ((1u64 << count) - 1)) as u32
        }
    }

    #[inline]
    fn consume(&mut self, count: u32) {
        if count >= self.bits_in_buf {
            self.bits_in_buf = 0;
            self.bit_buf = 0;
        } else {
            self.bits_in_buf -= count;
            self.bit_buf &= (1u64 << self.bits_in_buf) - 1;
        }
    }

    fn read_u64(&mut self, mut count: u32) -> u64 {
        let mut out = 0u64;
        while count > 0 {
            let step = count.min(32);
            let val = self.peek(step) as u64;
            self.consume(step);
            out = (out << step) | val;
            count -= step;
        }
        out
    }

    #[inline]
    fn read_u32(&mut self, count: u32) -> u32 {
        self.read_u64(count) as u32
    }
}

/// 16-symbol, max-8-bit canonical Huffman decoder for CHD v5 compressed maps.
struct MapHuffman {
    lookup: [(u8, u8); 256], // (symbol, bit_len)
}

impl MapHuffman {
    fn import_tree_rle(br: &mut MapBitReader<'_>) -> Result<Self, CdError> {
        const NUM_CODES: usize = 16;
        const MAX_BITS: u8 = 8;
        const NUM_BITS: u32 = 4; // max_bits == 8 -> 4-bit length tokens

        let mut lengths = [0u8; NUM_CODES];
        let mut cur = 0usize;
        while cur < NUM_CODES {
            let node_bits = br.read_u32(NUM_BITS) as u8;
            if node_bits != 1 {
                lengths[cur] = node_bits;
                cur += 1;
            } else {
                let next_bits = br.read_u32(NUM_BITS) as u8;
                if next_bits == 1 {
                    lengths[cur] = 1;
                    cur += 1;
                } else {
                    let rep = (br.read_u32(NUM_BITS) as usize) + 3;
                    if cur + rep > NUM_CODES {
                        return Err(CdError::CorruptedData(String::from(
                            "CHD v5 Huffman RLE tree overflows 16 symbols",
                        )));
                    }
                    for _ in 0..rep {
                        lengths[cur] = next_bits;
                        cur += 1;
                    }
                }
            }
        }

        for &len in &lengths {
            if len > MAX_BITS {
                return Err(CdError::CorruptedData(format!(
                    "CHD v5 Huffman code length {len} exceeds {MAX_BITS}"
                )));
            }
        }

        let mut lookup = [(0u8, 0u8); 256];
        let mut code = 0u32;
        for len in 1..=MAX_BITS {
            for (sym, &bit_len) in lengths.iter().enumerate() {
                if bit_len == len {
                    let shift = (MAX_BITS - len) as u32;
                    let start = (code << shift) as usize;
                    let count = 1usize << shift;
                    if start + count > lookup.len() {
                        return Err(CdError::CorruptedData(String::from(
                            "invalid canonical Huffman code table in CHD v5 map",
                        )));
                    }
                    for slot in &mut lookup[start..start + count] {
                        *slot = (sym as u8, len);
                    }
                    code += 1;
                }
            }
            code <<= 1;
        }

        Ok(Self { lookup })
    }

    #[inline]
    fn decode_one(&self, br: &mut MapBitReader<'_>) -> Result<u8, CdError> {
        let idx = br.peek(8) as usize;
        let (sym, bits) = self.lookup[idx];
        if bits == 0 {
            return Err(CdError::CorruptedData(String::from(
                "invalid Huffman symbol in CHD v5 map",
            )));
        }
        br.consume(bits as u32);
        Ok(sym)
    }
}

/// Returns `true` if `storage` begins with the 8-byte `"MComprHD"` magic signature.
pub fn is_chd_storage(storage: &mut dyn BlockStorage) -> bool {
    if storage.len() < 16 {
        return false;
    }
    let mut magic = [0u8; 8];
    storage.read_exact_at(0, &mut magic).is_ok() && magic == CHD_MAGIC
}

#[inline]
fn be_u16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

#[inline]
fn be_u24(b: &[u8]) -> u32 {
    ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32)
}

#[inline]
fn be_u32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn be_u48(b: &[u8]) -> u64 {
    ((b[0] as u64) << 40)
        | ((b[1] as u64) << 32)
        | ((b[2] as u64) << 24)
        | ((b[3] as u64) << 16)
        | ((b[4] as u64) << 8)
        | (b[5] as u64)
}

#[inline]
fn be_u64(b: &[u8]) -> u64 {
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Parses a CHD v4 or v5 header from the start of `storage`.
pub fn parse_chd_header(storage: &mut dyn BlockStorage) -> Result<ChdHeader, CdError> {
    if storage.len() < 16 {
        return Err(CdError::InvalidFormat(String::from(
            "CHD file smaller than 16 bytes",
        )));
    }
    let mut prefix = [0u8; 16];
    storage.read_exact_at(0, &mut prefix)?;
    if prefix[0..8] != CHD_MAGIC {
        return Err(CdError::InvalidFormat(String::from("invalid CHD magic")));
    }
    let header_len = be_u32(&prefix[8..12]) as usize;
    let version = be_u32(&prefix[12..16]);

    match version {
        4 => {
            if header_len != CHD_V4_HEADER_LEN {
                return Err(CdError::InvalidFormat(format!(
                    "unexpected CHD v4 header length {header_len}"
                )));
            }
            let mut hdr = [0u8; CHD_V4_HEADER_LEN];
            storage.read_exact_at(0, &mut hdr)?;
            let comp_id = be_u32(&hdr[20..24]);
            let total_hunks = be_u32(&hdr[24..28]);
            let logical_bytes = be_u64(&hdr[28..36]);
            let meta_offset = be_u64(&hdr[36..44]);
            let hunk_bytes = be_u32(&hdr[44..48]);
            if hunk_bytes == 0 {
                return Err(CdError::InvalidFormat(String::from(
                    "CHD v4 hunk_bytes is zero",
                )));
            }
            let mut sha1 = [0u8; 20];
            let mut parent_sha1 = [0u8; 20];
            let mut raw_sha1 = [0u8; 20];
            sha1.copy_from_slice(&hdr[48..68]);
            parent_sha1.copy_from_slice(&hdr[68..88]);
            raw_sha1.copy_from_slice(&hdr[88..108]);

            // Standard CHD v4 CD images use 2448-byte frames when hunk_bytes is a multiple of 2448.
            let unit_bytes = if (hunk_bytes as usize).is_multiple_of(RAW_SECTOR_WITH_SUB_SIZE) {
                RAW_SECTOR_WITH_SUB_SIZE as u32
            } else if (hunk_bytes as usize).is_multiple_of(USER_DATA_SIZE) {
                USER_DATA_SIZE as u32
            } else {
                hunk_bytes
            };

            Ok(ChdHeader {
                version: ChdVersion::V4,
                codecs: [
                    ChdCodec::from_v4_id(comp_id),
                    ChdCodec::None,
                    ChdCodec::None,
                    ChdCodec::None,
                ],
                logical_bytes,
                map_offset: CHD_V4_HEADER_LEN as u64,
                meta_offset,
                hunk_bytes,
                unit_bytes,
                hunk_count: total_hunks,
                sha1,
                raw_sha1,
                parent_sha1,
            })
        }
        5 => {
            if header_len != CHD_V5_HEADER_LEN {
                return Err(CdError::InvalidFormat(format!(
                    "unexpected CHD v5 header length {header_len}"
                )));
            }
            let mut hdr = [0u8; CHD_V5_HEADER_LEN];
            storage.read_exact_at(0, &mut hdr)?;
            let codecs = [
                ChdCodec::from_tag([hdr[16], hdr[17], hdr[18], hdr[19]]),
                ChdCodec::from_tag([hdr[20], hdr[21], hdr[22], hdr[23]]),
                ChdCodec::from_tag([hdr[24], hdr[25], hdr[26], hdr[27]]),
                ChdCodec::from_tag([hdr[28], hdr[29], hdr[30], hdr[31]]),
            ];
            let logical_bytes = be_u64(&hdr[32..40]);
            let map_offset = be_u64(&hdr[40..48]);
            let meta_offset = be_u64(&hdr[48..56]);
            let hunk_bytes = be_u32(&hdr[56..60]);
            let unit_bytes = be_u32(&hdr[60..64]);
            if hunk_bytes == 0 || unit_bytes == 0 {
                return Err(CdError::InvalidFormat(String::from(
                    "CHD v5 hunk_bytes or unit_bytes is zero",
                )));
            }
            let hunk_count = logical_bytes.div_ceil(hunk_bytes as u64) as u32;
            let mut raw_sha1 = [0u8; 20];
            let mut sha1 = [0u8; 20];
            let mut parent_sha1 = [0u8; 20];
            raw_sha1.copy_from_slice(&hdr[64..84]);
            sha1.copy_from_slice(&hdr[84..104]);
            parent_sha1.copy_from_slice(&hdr[104..124]);

            Ok(ChdHeader {
                version: ChdVersion::V5,
                codecs,
                logical_bytes,
                map_offset,
                meta_offset,
                hunk_bytes,
                unit_bytes,
                hunk_count,
                sha1,
                raw_sha1,
                parent_sha1,
            })
        }
        other => Err(CdError::InvalidFormat(format!(
            "unsupported CHD version {other} (supported: v4, v5)"
        ))),
    }
}

/// Parses the CHD metadata linked list starting at `meta_offset`.
fn parse_chd_metadata(
    storage: &mut dyn BlockStorage,
    mut offset: u64,
) -> Result<Vec<ChdMetadataEntry>, CdError> {
    let mut entries = Vec::new();
    let mut visited = 0usize;
    while offset != 0 {
        visited += 1;
        if visited > 1024 {
            return Err(CdError::CorruptedData(String::from(
                "cycle detected in CHD metadata linked list",
            )));
        }
        let mut meta_hdr = [0u8; 16];
        storage.read_exact_at(offset, &mut meta_hdr)?;
        let tag = [meta_hdr[0], meta_hdr[1], meta_hdr[2], meta_hdr[3]];
        let flags = meta_hdr[4];
        let length = be_u24(&meta_hdr[5..8]) as usize;
        let next = be_u64(&meta_hdr[8..16]);
        if length > 16 * 1024 * 1024 {
            return Err(CdError::CorruptedData(format!(
                "CHD metadata entry length {length} exceeds safety limit"
            )));
        }
        let mut data = vec![0u8; length];
        if length > 0 {
            storage.read_exact_at(offset + 16, &mut data)?;
        }
        entries.push(ChdMetadataEntry { tag, flags, data });
        offset = next;
    }
    Ok(entries)
}

/// Parses CHD v4 16-byte-per-hunk map entries.
fn parse_v4_map(
    storage: &mut dyn BlockStorage,
    header: &ChdHeader,
) -> Result<Vec<HunkEntry>, CdError> {
    let count = header.hunk_count as usize;
    let total_bytes = count
        .checked_mul(16)
        .ok_or_else(|| CdError::CorruptedData(String::from("CHD v4 map size overflow")))?;
    let mut raw = vec![0u8; total_bytes];
    storage.read_exact_at(header.map_offset, &mut raw)?;

    let mut entries = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(16) {
        let offset = be_u64(&chunk[0..8]);
        let crc32 = be_u32(&chunk[8..12]);
        let length = (be_u16(&chunk[12..14]) as u32) | ((chunk[14] as u32) << 16);
        let flags = chunk[15];
        let entry_type = flags & 0x0F;
        let check_crc = (flags & V4_MAP_FLAG_NO_CRC) == 0;
        let crc_v4 = if check_crc { Some(crc32) } else { None };

        let entry = match entry_type {
            V4_MAP_COMPRESSED => HunkEntry::Compressed {
                codec_idx: 0,
                offset,
                comp_len: length,
                crc_v4,
                crc_v5: None,
            },
            V4_MAP_2ND_COMPRESSED => HunkEntry::Compressed {
                codec_idx: 1,
                offset,
                comp_len: length,
                crc_v4,
                crc_v5: None,
            },
            V4_MAP_UNCOMPRESSED => HunkEntry::Uncompressed {
                offset,
                crc_v4,
                crc_v5: None,
            },
            V4_MAP_MINI => HunkEntry::Mini {
                pattern: offset.to_be_bytes(),
            },
            V4_MAP_SELF_HUNK => HunkEntry::SelfHunk {
                hunk_index: offset as u32,
            },
            V4_MAP_PARENT_HUNK => HunkEntry::ParentUnit { unit_index: offset },
            other => {
                return Err(CdError::CorruptedData(format!(
                    "unknown CHD v4 map entry type {other}"
                )));
            }
        };
        entries.push(entry);
    }
    Ok(entries)
}

/// Parses CHD v5 uncompressed or Huffman+RLE compressed hunk map.
fn parse_v5_map(
    storage: &mut dyn BlockStorage,
    header: &ChdHeader,
) -> Result<Vec<HunkEntry>, CdError> {
    let count = header.hunk_count as usize;
    if header.codecs[0] == ChdCodec::None {
        // Uncompressed v5 map: `hunk_count` u32 BE block indices.
        let mut raw = vec![0u8; count * 4];
        storage.read_exact_at(header.map_offset, &mut raw)?;
        let mut entries = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            let block_idx = be_u32(chunk);
            if block_idx == 0 {
                entries.push(HunkEntry::Zero);
            } else {
                entries.push(HunkEntry::Uncompressed {
                    offset: (block_idx as u64) * (header.hunk_bytes as u64),
                    crc_v4: None,
                    crc_v5: None,
                });
            }
        }
        return Ok(entries);
    }

    // Compressed v5 map header (16 bytes).
    let mut map_hdr = [0u8; 16];
    storage.read_exact_at(header.map_offset, &mut map_hdr)?;
    let map_bytes = be_u32(&map_hdr[0..4]) as usize;
    let first_offs = be_u48(&map_hdr[4..10]);
    let expected_map_crc = be_u16(&map_hdr[10..12]);
    let length_bits = map_hdr[12] as u32;
    let hunk_bits = map_hdr[13] as u32;
    let parent_unit_bits = map_hdr[14] as u32;

    if length_bits > 32 || hunk_bits > 32 || parent_unit_bits > 48 {
        return Err(CdError::CorruptedData(String::from(
            "invalid bit widths in CHD v5 compressed map header",
        )));
    }

    let mut comp_map = vec![0u8; map_bytes];
    storage.read_exact_at(header.map_offset + 16, &mut comp_map)?;

    let mut br = MapBitReader::new(&comp_map);
    let huff = MapHuffman::import_tree_rle(&mut br)?;

    // Pass 1: decode raw compression types with RLE expansion.
    let mut raw_types = vec![0u8; count];
    let mut last_comp = 0u8;
    let mut rep_count = 0usize;
    for slot in &mut raw_types {
        if rep_count > 0 {
            *slot = last_comp;
            rep_count -= 1;
        } else {
            let val = huff.decode_one(&mut br)?;
            if val == COMP_RLE_SMALL {
                *slot = last_comp;
                rep_count = 2 + (huff.decode_one(&mut br)? as usize);
            } else if val == COMP_RLE_LARGE {
                *slot = last_comp;
                let hi = huff.decode_one(&mut br)? as usize;
                let lo = huff.decode_one(&mut br)? as usize;
                rep_count = 2 + 16 + (hi << 4) + lo;
            } else {
                last_comp = val;
                *slot = val;
            }
        }
    }

    // Pass 2: decode lengths, offsets, CRCs and build canonical 12-byte map for CRC-16 check.
    let units_per_hunk = (header.hunk_bytes / header.unit_bytes).max(1) as u64;
    let mut cur_offset = first_offs;
    let mut last_self = 0u64;
    let mut last_parent = 0u64;
    let mut entries = Vec::with_capacity(count);
    let mut raw_map_12 = vec![0u8; count * 12];

    for (h, &raw_comp) in raw_types.iter().enumerate() {
        let (norm_comp, comp_len, offset, crc16, entry) = match raw_comp {
            COMP_TYPE_0..=COMP_TYPE_3 => {
                let len = br.read_u32(length_bits);
                let off = cur_offset;
                cur_offset = cur_offset.saturating_add(len as u64);
                let crc = br.read_u32(16) as u16;
                (
                    raw_comp,
                    len,
                    off,
                    crc,
                    HunkEntry::Compressed {
                        codec_idx: raw_comp,
                        offset: off,
                        comp_len: len,
                        crc_v4: None,
                        crc_v5: Some(crc),
                    },
                )
            }
            COMP_NONE => {
                let len = header.hunk_bytes;
                let off = cur_offset;
                cur_offset = cur_offset.saturating_add(len as u64);
                let crc = br.read_u32(16) as u16;
                (
                    COMP_NONE,
                    len,
                    off,
                    crc,
                    HunkEntry::Uncompressed {
                        offset: off,
                        crc_v4: None,
                        crc_v5: Some(crc),
                    },
                )
            }
            COMP_SELF => {
                let off = br.read_u64(hunk_bits);
                last_self = off;
                (
                    COMP_SELF,
                    0,
                    off,
                    0,
                    HunkEntry::SelfHunk {
                        hunk_index: off as u32,
                    },
                )
            }
            COMP_SELF_0 => (
                COMP_SELF,
                0,
                last_self,
                0,
                HunkEntry::SelfHunk {
                    hunk_index: last_self as u32,
                },
            ),
            COMP_SELF_1 => {
                last_self = last_self.saturating_add(1);
                (
                    COMP_SELF,
                    0,
                    last_self,
                    0,
                    HunkEntry::SelfHunk {
                        hunk_index: last_self as u32,
                    },
                )
            }
            COMP_PARENT => {
                let off = br.read_u64(parent_unit_bits);
                last_parent = off;
                (
                    COMP_PARENT,
                    0,
                    off,
                    0,
                    HunkEntry::ParentUnit { unit_index: off },
                )
            }
            COMP_PARENT_SELF => {
                let off = (h as u64) * units_per_hunk;
                last_parent = off;
                (
                    COMP_PARENT,
                    0,
                    off,
                    0,
                    HunkEntry::ParentUnit { unit_index: off },
                )
            }
            COMP_PARENT_0 => (
                COMP_PARENT,
                0,
                last_parent,
                0,
                HunkEntry::ParentUnit {
                    unit_index: last_parent,
                },
            ),
            COMP_PARENT_1 => {
                last_parent = last_parent.saturating_add(units_per_hunk);
                (
                    COMP_PARENT,
                    0,
                    last_parent,
                    0,
                    HunkEntry::ParentUnit {
                        unit_index: last_parent,
                    },
                )
            }
            other => {
                return Err(CdError::CorruptedData(format!(
                    "unknown CHD v5 map compression code {other}"
                )));
            }
        };

        let dst = &mut raw_map_12[h * 12..(h + 1) * 12];
        dst[0] = norm_comp;
        dst[1] = ((comp_len >> 16) & 0xFF) as u8;
        dst[2] = ((comp_len >> 8) & 0xFF) as u8;
        dst[3] = (comp_len & 0xFF) as u8;
        dst[4] = ((offset >> 40) & 0xFF) as u8;
        dst[5] = ((offset >> 32) & 0xFF) as u8;
        dst[6] = ((offset >> 24) & 0xFF) as u8;
        dst[7] = ((offset >> 16) & 0xFF) as u8;
        dst[8] = ((offset >> 8) & 0xFF) as u8;
        dst[9] = (offset & 0xFF) as u8;
        dst[10] = ((crc16 >> 8) & 0xFF) as u8;
        dst[11] = (crc16 & 0xFF) as u8;

        entries.push(entry);
    }

    let actual_crc = crc16_ccitt(&raw_map_12);
    if expected_map_crc != 0 && actual_crc != expected_map_crc {
        return Err(CdError::CorruptedData(format!(
            "CHD v5 map CRC-16 mismatch: expected 0x{expected_map_crc:04X}, got 0x{actual_crc:04X}"
        )));
    }

    Ok(entries)
}

/// Parses CHD track `TYPE:` keyword into [`TrackMode`].
fn parse_chd_track_type(token: &str) -> Result<TrackMode, CdError> {
    match token.to_ascii_uppercase().as_str() {
        "MODE1" => Ok(TrackMode::Mode1_2048),
        "MODE1_RAW" => Ok(TrackMode::Mode1_2352),
        "MODE2" | "MODE2_FORM_MIX" => Ok(TrackMode::Mode2_2336),
        "MODE2_FORM1" => Ok(TrackMode::Mode2_2048),
        "MODE2_FORM2" => Ok(TrackMode::Mode2_2324),
        "MODE2_RAW" => Ok(TrackMode::Mode2_2352),
        "AUDIO" => Ok(TrackMode::Audio),
        other => Err(CdError::InvalidFormat(format!(
            "unsupported CHD track type '{other}'"
        ))),
    }
}

/// Parsed intermediate CHD track metadata.
struct ParsedChdTrack {
    number: u8,
    mode: TrackMode,
    subchannel_size: usize,
    frames: u32,
    pad: u32,
    pregap: u32,
    pregap_in_file: bool,
    postgap: u32,
    is_gdrom: bool,
}

fn parse_ascii_track_meta(bytes: &[u8], is_gdrom: bool) -> Result<ParsedChdTrack, CdError> {
    let trimmed = bytes.split(|&b| b == 0).next().unwrap_or(bytes);
    let text = core::str::from_utf8(trimmed)
        .map_err(|_| CdError::InvalidFormat(String::from("non-UTF8 CHD track metadata")))?;

    let mut number = None;
    let mut mode = None;
    let mut subchannel_size = 0usize;
    let mut frames = None;
    let mut pad = 0u32;
    let mut pregap = 0u32;
    let mut pregap_in_file = false;
    let mut postgap = 0u32;

    for token in text.split_ascii_whitespace() {
        let Some((key, val)) = token.split_once(':') else {
            continue;
        };
        match key.to_ascii_uppercase().as_str() {
            "TRACK" => {
                number = Some(val.parse::<u8>().map_err(|_| {
                    CdError::InvalidFormat(format!("invalid CHD TRACK value '{val}'"))
                })?);
            }
            "TYPE" => {
                mode = Some(parse_chd_track_type(val)?);
            }
            "SUBTYPE" => {
                subchannel_size = match val.to_ascii_uppercase().as_str() {
                    "NONE" => 0,
                    "RW" | "RW_RAW" => SUBCHANNEL_SIZE,
                    _ => 0,
                };
            }
            "FRAMES" => {
                frames = Some(val.parse::<u32>().map_err(|_| {
                    CdError::InvalidFormat(format!("invalid CHD FRAMES value '{val}'"))
                })?);
            }
            "PAD" => {
                pad = val.parse::<u32>().unwrap_or(0);
            }
            "PREGAP" => {
                pregap = val.parse::<u32>().unwrap_or(0);
            }
            "PGTYPE" => {
                // MAME prefixes in-file pregap types with 'V' (e.g. VAUDIO, VMODE1, VMODE2_RAW).
                pregap_in_file = val.starts_with('V') || val.starts_with('v');
            }
            "POSTGAP" => {
                postgap = val.parse::<u32>().unwrap_or(0);
            }
            _ => {}
        }
    }

    Ok(ParsedChdTrack {
        number: number.ok_or_else(|| {
            CdError::InvalidFormat(String::from("CHD track metadata missing TRACK"))
        })?,
        mode: mode.ok_or_else(|| {
            CdError::InvalidFormat(String::from("CHD track metadata missing TYPE"))
        })?,
        subchannel_size,
        frames: frames.ok_or_else(|| {
            CdError::InvalidFormat(String::from("CHD track metadata missing FRAMES"))
        })?,
        pad,
        pregap,
        pregap_in_file,
        postgap,
        is_gdrom,
    })
}

/// Parses legacy binary `CHCD` metadata (`numtracks: u32 BE` + track records).
fn parse_binary_chcd_meta(data: &[u8]) -> Result<Vec<ParsedChdTrack>, CdError> {
    if data.len() < 4 {
        return Err(CdError::InvalidFormat(String::from(
            "CHCD binary metadata truncated",
        )));
    }
    let num_tracks = be_u32(&data[0..4]) as usize;
    if num_tracks == 0 || num_tracks > 99 {
        return Err(CdError::InvalidFormat(format!(
            "invalid CHCD track count {num_tracks}"
        )));
    }
    let mut out = Vec::with_capacity(num_tracks);
    for i in 0..num_tracks {
        let off = 4 + i * 24;
        if off + 24 > data.len() {
            return Err(CdError::InvalidFormat(String::from(
                "CHCD binary track record truncated",
            )));
        }
        let trktype = be_u32(&data[off..off + 4]);
        let _subtype = be_u32(&data[off + 4..off + 8]);
        let _datasize = be_u32(&data[off + 8..off + 12]);
        let subsize = be_u32(&data[off + 12..off + 16]) as usize;
        let frames = be_u32(&data[off + 16..off + 20]);
        let pad = be_u32(&data[off + 20..off + 24]);

        let mode = match trktype {
            0 => TrackMode::Mode1_2048,
            1 => TrackMode::Mode1_2352,
            2 => TrackMode::Mode2_2336,
            3 => TrackMode::Mode2_2048,
            4 => TrackMode::Mode2_2324,
            5 => TrackMode::Mode2_2336,
            6 => TrackMode::Mode2_2352,
            7 => TrackMode::Audio,
            other => {
                return Err(CdError::InvalidFormat(format!(
                    "unsupported CHCD binary track type {other}"
                )));
            }
        };

        out.push(ParsedChdTrack {
            number: (i + 1) as u8,
            mode,
            subchannel_size: subsize,
            frames,
            pad,
            pregap: 0,
            pregap_in_file: false,
            postgap: 0,
            is_gdrom: false,
        });
    }
    Ok(out)
}

/// Builds a [`DiscToc`] from parsed CHD metadata entries (or falls back to raw single-track TOC).
fn build_toc_from_chd_metadata(
    header: &ChdHeader,
    metadata: &[ChdMetadataEntry],
) -> Result<DiscToc, CdError> {
    let mut parsed_tracks: Vec<ParsedChdTrack> = Vec::new();
    for entry in metadata {
        match &entry.tag {
            b"CHT2" | b"CHTR" | b"CDTR" => {
                parsed_tracks.push(parse_ascii_track_meta(&entry.data, false)?);
            }
            b"CHGD" => {
                parsed_tracks.push(parse_ascii_track_meta(&entry.data, true)?);
            }
            b"CHCD" if parsed_tracks.is_empty() => {
                parsed_tracks = parse_binary_chcd_meta(&entry.data)?;
            }
            _ => {}
        }
    }

    if parsed_tracks.is_empty() {
        // Non-CD or metadata-less CHD fallback.
        let unit = header.unit_bytes as usize;
        let (mode, sub) = if unit == RAW_SECTOR_WITH_SUB_SIZE {
            (TrackMode::Mode2_2352, SUBCHANNEL_SIZE)
        } else if unit == RAW_SECTOR_SIZE {
            (TrackMode::Mode2_2352, 0)
        } else {
            (TrackMode::Mode1_2048, 0)
        };
        let total_sectors = (header.logical_bytes / header.unit_bytes as u64) as u32;
        return Ok(DiscToc::single_track(mode, total_sectors, sub));
    }

    parsed_tracks.sort_by_key(|t| t.number);
    let unit_bytes = header.unit_bytes as usize;
    let mut tracks = Vec::with_capacity(parsed_tracks.len());
    let mut disc_lba = 0u32;
    let mut chd_frame_cursor = 0u32;

    for t in &parsed_tracks {
        // Dreamcast GD-ROM high-density area (track 3+) begins at LBA 45000.
        if t.is_gdrom && t.number == 3 && disc_lba < 45_000 {
            disc_lba = 45_000;
        }

        let (virtual_pregap, file_pregap) = if t.pregap_in_file {
            (0, t.pregap)
        } else {
            (t.pregap, 0)
        };

        let start_lba = disc_lba;
        let index1_lba = start_lba
            .saturating_add(virtual_pregap)
            .saturating_add(file_pregap);
        let end_lba = start_lba
            .saturating_add(virtual_pregap)
            .saturating_add(t.frames)
            .saturating_add(t.postgap);

        tracks.push(TrackDescriptor {
            number: t.number,
            session: if start_lba >= 45_000 { 2 } else { 1 },
            mode: t.mode,
            start_lba,
            index1_lba,
            end_lba,
            virtual_pregap,
            file_pregap,
            backed_sectors: t.frames,
            file_index: 0,
            file_byte_offset: chd_frame_cursor as u64 * unit_bytes as u64,
            subchannel_size: if unit_bytes >= RAW_SECTOR_WITH_SUB_SIZE {
                SUBCHANNEL_SIZE
            } else {
                t.subchannel_size
            },
            sector_stride: unit_bytes,
            // MAME CHD stores CD-DA audio tracks byte-swapped in big-endian 16-bit PCM.
            swap_audio_bytes: t.mode.is_audio(),
            control: t.mode.default_control(),
        });

        // CHD aligns every track's stored frames up to a 4-frame boundary (`CD_TRACK_PADDING`).
        let padded_frames = if t.pad > 0 {
            t.frames.saturating_add(t.pad)
        } else {
            let rem = t.frames % CHD_CD_TRACK_PADDING;
            if rem == 0 {
                t.frames
            } else {
                t.frames.saturating_add(CHD_CD_TRACK_PADDING - rem)
            }
        };
        chd_frame_cursor = chd_frame_cursor.saturating_add(padded_frames);
        disc_lba = end_lba;
    }

    Ok(DiscToc {
        tracks,
        total_sectors: disc_lba,
    })
}

/// Decompresses raw deflate (with zlib-header fallback if present) into exact `expected_len` bytes.
fn inflate_exact(src: &[u8], expected_len: usize) -> Result<Vec<u8>, CdError> {
    if expected_len == 0 {
        return Ok(Vec::new());
    }
    match miniz_oxide::inflate::decompress_to_vec_with_limit(src, expected_len) {
        Ok(v) if v.len() == expected_len => Ok(v),
        Ok(v) => Err(CdError::CorruptedData(format!(
            "CHD deflate produced {} bytes (expected {expected_len})",
            v.len()
        ))),
        Err(raw_err) => {
            // Fallback for zlib-header wrapped streams (e.g. legacy tools).
            if let Ok(v) =
                miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(src, expected_len)
            {
                if v.len() == expected_len {
                    return Ok(v);
                }
            }
            Err(CdError::CorruptedData(format!(
                "CHD deflate error: {raw_err:?}"
            )))
        }
    }
}

/// Reassembles CD-ROM `frames * 2352` sector data + `frames * 96` subcode data into `dest`
/// (`frames * 2448`), restoring stripped sync + Mode 1 ECC on frames indicated by `ecc_bitmap`.
fn reassemble_cd_frames(
    base_sectors: &[u8],
    subcodes: &[u8],
    ecc_bitmap: Option<&[u8]>,
    frames: usize,
    dest: &mut [u8],
) -> Result<(), CdError> {
    if base_sectors.len() < frames * RAW_SECTOR_SIZE
        || dest.len() < frames * RAW_SECTOR_WITH_SUB_SIZE
    {
        return Err(CdError::CorruptedData(String::from(
            "CD hunk reassembly buffer size mismatch",
        )));
    }
    for f in 0..frames {
        let dst_off = f * RAW_SECTOR_WITH_SUB_SIZE;
        let src_sec = &base_sectors[f * RAW_SECTOR_SIZE..(f + 1) * RAW_SECTOR_SIZE];
        let sector_dst: &mut [u8; RAW_SECTOR_SIZE] = (&mut dest
            [dst_off..dst_off + RAW_SECTOR_SIZE])
            .try_into()
            .expect("2352-byte sector slice");
        sector_dst.copy_from_slice(src_sec);

        if let Some(bitmap) = ecc_bitmap {
            let bit = (bitmap[f / 8] >> (f % 8)) & 1;
            if bit != 0 {
                chd_restore_ecc(sector_dst);
            }
        }

        let sub_dst = &mut dest[dst_off + RAW_SECTOR_SIZE..dst_off + RAW_SECTOR_WITH_SUB_SIZE];
        if subcodes.len() >= (f + 1) * SUBCHANNEL_SIZE {
            sub_dst.copy_from_slice(&subcodes[f * SUBCHANNEL_SIZE..(f + 1) * SUBCHANNEL_SIZE]);
        } else {
            sub_dst.fill(0);
        }
    }
    Ok(())
}

/// Parsed components of a split CD compressed hunk (`cdzl`, `cdlz`, `cdl4`).
struct SplitCdHunk<'a> {
    frames: usize,
    ecc_bitmap: &'a [u8],
    base_comp: &'a [u8],
    sub_comp: &'a [u8],
}

/// Parses the CD split header (`ecc_bitmap` + `complen_base`) used by `cdzl`, `cdlz`, and `cdl4`.
fn split_cd_compressed_hunk(src: &[u8], hunk_bytes: usize) -> Result<SplitCdHunk<'_>, CdError> {
    if !hunk_bytes.is_multiple_of(RAW_SECTOR_WITH_SUB_SIZE) {
        return Err(CdError::InvalidFormat(format!(
            "CD CHD hunk_bytes {hunk_bytes} is not a multiple of 2448"
        )));
    }
    let frames = hunk_bytes / RAW_SECTOR_WITH_SUB_SIZE;
    let ecc_bytes = frames.div_ceil(8);
    let complen_bytes = if hunk_bytes < 65_536 { 2 } else { 3 };
    let header_len = ecc_bytes + complen_bytes;
    if src.len() < header_len {
        return Err(CdError::CorruptedData(String::from(
            "CD compressed hunk truncated before split header",
        )));
    }
    let ecc_bitmap = &src[..ecc_bytes];
    let complen_base = if complen_bytes == 2 {
        be_u16(&src[ecc_bytes..ecc_bytes + 2]) as usize
    } else {
        be_u24(&src[ecc_bytes..ecc_bytes + 3]) as usize
    };
    let base_end = header_len
        .checked_add(complen_base)
        .ok_or_else(|| CdError::CorruptedData(String::from("CD hunk base length overflow")))?;
    if base_end > src.len() {
        return Err(CdError::CorruptedData(format!(
            "CD hunk base stream {base_end} exceeds compressed length {}",
            src.len()
        )));
    }
    let base_comp = &src[header_len..base_end];
    let sub_comp = &src[base_end..];
    Ok(SplitCdHunk {
        frames,
        ecc_bitmap,
        base_comp,
        sub_comp,
    })
}

/// Decompresses a single CHD hunk payload into `dest` (`dest.len() == hunk_bytes`).
fn decompress_hunk_payload(codec: ChdCodec, src: &[u8], dest: &mut [u8]) -> Result<(), CdError> {
    let hunk_bytes = dest.len();
    match codec {
        ChdCodec::None => {
            if src.len() != hunk_bytes {
                return Err(CdError::CorruptedData(format!(
                    "uncompressed hunk length {} != {hunk_bytes}",
                    src.len()
                )));
            }
            dest.copy_from_slice(src);
            Ok(())
        }
        ChdCodec::Zlib => {
            let inflated = inflate_exact(src, hunk_bytes)?;
            dest.copy_from_slice(&inflated);
            Ok(())
        }
        ChdCodec::Lzma => {
            let decoded = decode_lzma_raw(src, LzmaProps::CHD_DEFAULT, hunk_bytes)?;
            dest.copy_from_slice(&decoded);
            Ok(())
        }
        ChdCodec::Lz4 => {
            let decoded = lz4_flex::block::decompress(src, hunk_bytes)
                .map_err(|e| CdError::CorruptedData(format!("CHD LZ4 decompress error: {e}")))?;
            if decoded.len() != hunk_bytes {
                return Err(CdError::CorruptedData(format!(
                    "CHD LZ4 produced {} bytes (expected {hunk_bytes})",
                    decoded.len()
                )));
            }
            dest.copy_from_slice(&decoded);
            Ok(())
        }
        ChdCodec::Flac => {
            if src.is_empty() {
                return Err(CdError::CorruptedData(String::from("empty FLAC hunk")));
            }
            let big_endian = match src[0] {
                b'B' => true,
                b'L' => false,
                other => {
                    return Err(CdError::CorruptedData(format!(
                        "invalid CHD FLAC endianness tag 0x{other:02X}"
                    )));
                }
            };
            let _consumed = decode_flac_pcm_bytes(&src[1..], dest, big_endian)?;
            Ok(())
        }
        ChdCodec::CdZlib => {
            let split = split_cd_compressed_hunk(src, hunk_bytes)?;
            let base = inflate_exact(split.base_comp, split.frames * RAW_SECTOR_SIZE)?;
            let sub = if split.sub_comp.is_empty() {
                vec![0u8; split.frames * SUBCHANNEL_SIZE]
            } else {
                inflate_exact(split.sub_comp, split.frames * SUBCHANNEL_SIZE)?
            };
            reassemble_cd_frames(&base, &sub, Some(split.ecc_bitmap), split.frames, dest)
        }
        ChdCodec::CdLzma => {
            let split = split_cd_compressed_hunk(src, hunk_bytes)?;
            let base_expected = split.frames * RAW_SECTOR_SIZE;
            // Standard CHD v5 `cdlz` uses raw LZMA (first byte 0x00); support LZ4 raw block fallback.
            let base = match decode_lzma_raw(split.base_comp, LzmaProps::CHD_DEFAULT, base_expected)
            {
                Ok(v) => v,
                Err(lzma_err) => {
                    if let Ok(v) = lz4_flex::block::decompress(split.base_comp, base_expected) {
                        if v.len() == base_expected {
                            v
                        } else {
                            return Err(lzma_err);
                        }
                    } else {
                        return Err(lzma_err);
                    }
                }
            };
            let sub = if split.sub_comp.is_empty() {
                vec![0u8; split.frames * SUBCHANNEL_SIZE]
            } else {
                inflate_exact(split.sub_comp, split.frames * SUBCHANNEL_SIZE)?
            };
            reassemble_cd_frames(&base, &sub, Some(split.ecc_bitmap), split.frames, dest)
        }
        ChdCodec::CdLz4 => {
            let split = split_cd_compressed_hunk(src, hunk_bytes)?;
            let base_expected = split.frames * RAW_SECTOR_SIZE;
            let base = lz4_flex::block::decompress(split.base_comp, base_expected)
                .map_err(|e| CdError::CorruptedData(format!("CHD cdl4 LZ4 error: {e}")))?;
            if base.len() != base_expected {
                return Err(CdError::CorruptedData(format!(
                    "CHD cdl4 produced {} bytes (expected {base_expected})",
                    base.len()
                )));
            }
            let sub = if split.sub_comp.is_empty() {
                vec![0u8; split.frames * SUBCHANNEL_SIZE]
            } else {
                inflate_exact(split.sub_comp, split.frames * SUBCHANNEL_SIZE)?
            };
            reassemble_cd_frames(&base, &sub, Some(split.ecc_bitmap), split.frames, dest)
        }
        ChdCodec::CdFlac => {
            if !hunk_bytes.is_multiple_of(RAW_SECTOR_WITH_SUB_SIZE) {
                return Err(CdError::InvalidFormat(format!(
                    "CD-FLAC hunk_bytes {hunk_bytes} is not a multiple of 2448"
                )));
            }
            let frames = hunk_bytes / RAW_SECTOR_WITH_SUB_SIZE;
            let mut base = vec![0u8; frames * RAW_SECTOR_SIZE];
            let flac_consumed = decode_flac_pcm_bytes(src, &mut base, true)?;
            let sub_comp = &src[flac_consumed..];
            let sub = if sub_comp.is_empty() {
                vec![0u8; frames * SUBCHANNEL_SIZE]
            } else {
                inflate_exact(sub_comp, frames * SUBCHANNEL_SIZE)?
            };
            reassemble_cd_frames(&base, &sub, None, frames, dest)
        }
        ChdCodec::Unknown(tag) => Err(CdError::UnsupportedCodec(format!(
            "unknown CHD codec tag {:02X?}",
            tag
        ))),
    }
}

/// Clean-room CHD v4 / v5 disc image implementing [`CdImage`] over synchronous [`BlockStorage`].
pub struct ChdImage<S: BlockStorage> {
    storage: S,
    header: ChdHeader,
    map: Vec<HunkEntry>,
    metadata: Vec<ChdMetadataEntry>,
    toc: DiscToc,
    cache: HunkLruCache,
    comp_scratch: Vec<u8>,
    fingerprint: [u8; 32],
}

impl<S: BlockStorage> ChdImage<S> {
    /// Opens a CHD v4 or v5 image using the default LRU hunk cache capacity.
    pub fn open(storage: S) -> Result<Self, CdError> {
        Self::open_with_cache_capacity(storage, DEFAULT_CHD_CACHE_HUNKS)
    }

    /// Opens a CHD v4 or v5 image with an explicit LRU hunk cache size (in hunks).
    pub fn open_with_cache_capacity(mut storage: S, cache_hunks: usize) -> Result<Self, CdError> {
        let header = parse_chd_header(&mut storage)?;
        let metadata = parse_chd_metadata(&mut storage, header.meta_offset)?;
        let map = match header.version {
            ChdVersion::V4 => parse_v4_map(&mut storage, &header)?,
            ChdVersion::V5 => parse_v5_map(&mut storage, &header)?,
        };
        let toc = build_toc_from_chd_metadata(&header, &metadata)?;
        let hunk_bytes = header.hunk_bytes as usize;
        let cache = HunkLruCache::new(hunk_bytes, cache_hunks);

        let mut img = Self {
            storage,
            header,
            map,
            metadata,
            toc,
            cache,
            comp_scratch: Vec::with_capacity(hunk_bytes),
            fingerprint: [0u8; 32],
        };
        let sha1_copy = img.header.sha1;
        img.fingerprint = compute_disc_fingerprint(&mut img, &sha1_copy);
        Ok(img)
    }

    /// Returns the parsed CHD v4/v5 header.
    #[inline]
    pub fn header(&self) -> &ChdHeader {
        &self.header
    }

    /// Returns all parsed CHD metadata entries.
    #[inline]
    pub fn metadata(&self) -> &[ChdMetadataEntry] {
        &self.metadata
    }

    /// Returns `(hits, misses)` for the internal LRU hunk cache.
    #[inline]
    pub fn cache_stats(&self) -> (u64, u64) {
        (self.cache.hits, self.cache.misses)
    }

    /// Reads and caches hunk `hunk_idx`, returning the LRU slot index.
    fn load_hunk_slot(&mut self, hunk_idx: u32, depth: u8) -> Result<usize, CdError> {
        if depth > 16 {
            return Err(CdError::CorruptedData(String::from(
                "CHD self-hunk reference cycle detected",
            )));
        }
        if let Some(slot) = self.cache.get_slot(hunk_idx) {
            return Ok(slot);
        }
        let entry = *self
            .map
            .get(hunk_idx as usize)
            .ok_or(CdError::OutOfBounds {
                lba: hunk_idx,
                total_sectors: self.header.hunk_count,
            })?;

        let hunk_bytes = self.header.hunk_bytes as usize;

        match entry {
            HunkEntry::Zero => {
                let slot = self.cache.allocate_slot(hunk_idx);
                self.cache.slot_data_mut(slot).fill(0);
                Ok(slot)
            }
            HunkEntry::Mini { pattern } => {
                let slot = self.cache.allocate_slot(hunk_idx);
                let dst = self.cache.slot_data_mut(slot);
                for chunk in dst.chunks_mut(8) {
                    let n = chunk.len();
                    chunk.copy_from_slice(&pattern[..n]);
                }
                Ok(slot)
            }
            HunkEntry::SelfHunk { hunk_index: target } => {
                let src_slot = self.load_hunk_slot(target, depth + 1)?;
                let copy = self.cache.slot_data(src_slot).to_vec();
                let slot = self.cache.allocate_slot(hunk_idx);
                self.cache.slot_data_mut(slot).copy_from_slice(&copy);
                Ok(slot)
            }
            HunkEntry::ParentUnit { .. } => Err(CdError::ParentChdRequired),
            HunkEntry::Uncompressed {
                offset,
                crc_v4,
                crc_v5,
            } => {
                self.comp_scratch.resize(hunk_bytes, 0);
                self.storage.read_exact_at(offset, &mut self.comp_scratch)?;
                verify_hunk_crc(&self.comp_scratch, crc_v4, crc_v5, hunk_idx)?;
                let slot = self.cache.allocate_slot(hunk_idx);
                self.cache
                    .slot_data_mut(slot)
                    .copy_from_slice(&self.comp_scratch);
                Ok(slot)
            }
            HunkEntry::Compressed {
                codec_idx,
                offset,
                comp_len,
                crc_v4,
                crc_v5,
            } => {
                let codec = *self.header.codecs.get(codec_idx as usize).ok_or_else(|| {
                    CdError::CorruptedData(format!("invalid CHD codec slot {codec_idx}"))
                })?;
                let clen = comp_len as usize;
                self.comp_scratch.resize(clen, 0);
                self.storage.read_exact_at(offset, &mut self.comp_scratch)?;
                let mut decoded = vec![0u8; hunk_bytes];
                decompress_hunk_payload(codec, &self.comp_scratch, &mut decoded)?;
                verify_hunk_crc(&decoded, crc_v4, crc_v5, hunk_idx)?;
                let slot = self.cache.allocate_slot(hunk_idx);
                self.cache.slot_data_mut(slot).copy_from_slice(&decoded);
                Ok(slot)
            }
        }
    }

    /// Reads raw uncompressed hunk `hunk_idx` into `out` (`out.len() == header.hunk_bytes`).
    pub fn read_raw_hunk(&mut self, hunk_idx: u32, out: &mut [u8]) -> Result<(), CdError> {
        if out.len() != self.header.hunk_bytes as usize {
            return Err(CdError::InvalidFormat(format!(
                "hunk output slice length {} != {}",
                out.len(),
                self.header.hunk_bytes
            )));
        }
        let slot = self.load_hunk_slot(hunk_idx, 0)?;
        out.copy_from_slice(self.cache.slot_data(slot));
        Ok(())
    }

    /// Resolves `(slot, in_hunk_offset)` for a backed sector of `track` at disc `lba`.
    fn locate_sector_in_hunk(
        &mut self,
        track: &TrackDescriptor,
        lba: u32,
    ) -> Result<Option<(usize, usize)>, CdError> {
        let rel = lba.saturating_sub(track.start_lba);
        if rel < track.virtual_pregap {
            return Ok(None);
        }
        let backed_idx = rel - track.virtual_pregap;
        if backed_idx >= track.backed_sectors {
            return Ok(None);
        }
        let logical_off = track
            .file_byte_offset
            .checked_add(backed_idx as u64 * track.sector_stride as u64)
            .ok_or_else(|| CdError::InvalidFormat(String::from("CHD logical offset overflow")))?;
        let hunk_bytes = self.header.hunk_bytes as u64;
        let hunk_idx = (logical_off / hunk_bytes) as u32;
        let in_hunk = (logical_off % hunk_bytes) as usize;
        let slot = self.load_hunk_slot(hunk_idx, 0)?;
        Ok(Some((slot, in_hunk)))
    }
}

fn verify_hunk_crc(
    data: &[u8],
    crc_v4: Option<u32>,
    crc_v5: Option<u16>,
    hunk_idx: u32,
) -> Result<(), CdError> {
    if let Some(expected) = crc_v4 {
        let actual = crc32_ieee(data);
        if actual != expected {
            return Err(CdError::CorruptedData(format!(
                "CHD v4 hunk {hunk_idx} CRC-32 mismatch: expected 0x{expected:08X}, got 0x{actual:08X}"
            )));
        }
    }
    if let Some(expected) = crc_v5 {
        let actual = crc16_ccitt(data);
        if actual != expected {
            return Err(CdError::CorruptedData(format!(
                "CHD v5 hunk {hunk_idx} CRC-16 mismatch: expected 0x{expected:04X}, got 0x{actual:04X}"
            )));
        }
    }
    Ok(())
}

impl<S: BlockStorage> CdImage for ChdImage<S> {
    fn read_sector_2352(
        &mut self,
        lba: u32,
        out: &mut [u8; RAW_SECTOR_SIZE],
    ) -> Result<(), CdError> {
        if lba >= self.toc.total_sectors {
            return Err(CdError::OutOfBounds {
                lba,
                total_sectors: self.toc.total_sectors,
            });
        }
        let Some(track) = self.toc.track_at_lba(lba).cloned() else {
            out.fill(0);
            return Ok(());
        };
        let Some((slot, in_hunk)) = self.locate_sector_in_hunk(&track, lba)? else {
            synthesize_pregap_sector(lba, track.mode, out);
            return Ok(());
        };

        let hunk = self.cache.slot_data(slot);
        let need = track.mode.sector_size();
        if in_hunk + need > hunk.len() {
            return Err(CdError::CorruptedData(String::from(
                "CHD sector spans past hunk boundary",
            )));
        }
        let src = &hunk[in_hunk..in_hunk + need];
        match track.mode {
            TrackMode::Audio => {
                out.copy_from_slice(src);
                if track.swap_audio_bytes {
                    for pair in out.chunks_exact_mut(2) {
                        pair.swap(0, 1);
                    }
                }
            }
            TrackMode::Mode1_2352 | TrackMode::Mode2_2352 => {
                out.copy_from_slice(src);
            }
            TrackMode::Mode1_2048 | TrackMode::Mode2_2048 => {
                let data: &[u8; USER_DATA_SIZE] = src.try_into().expect("2048B slice");
                synthesize_sector_from_2048(lba, data, track.mode, out);
            }
            TrackMode::Mode2_2336 => {
                let data: &[u8; MODE2_RAW_SIZE] = src.try_into().expect("2336B slice");
                synthesize_sector_from_2336(lba, data, out);
            }
            TrackMode::Mode2_2324 => {
                let data: &[u8; MODE2_FORM2_DATA_SIZE] = src.try_into().expect("2324B slice");
                synthesize_sector_from_2324(lba, data, out);
            }
        }
        Ok(())
    }

    fn read_sector_subchannel(
        &mut self,
        lba: u32,
        out: &mut [u8; SUBCHANNEL_SIZE],
    ) -> Result<(), CdError> {
        if lba >= self.toc.total_sectors {
            return Err(CdError::OutOfBounds {
                lba,
                total_sectors: self.toc.total_sectors,
            });
        }
        let Some(track) = self.toc.track_at_lba(lba).cloned() else {
            out.fill(0);
            return Ok(());
        };
        if track.subchannel_size < SUBCHANNEL_SIZE || track.sector_stride < RAW_SECTOR_WITH_SUB_SIZE
        {
            out.fill(0);
            return Ok(());
        }
        let Some((slot, in_hunk)) = self.locate_sector_in_hunk(&track, lba)? else {
            out.fill(0);
            return Ok(());
        };
        let hunk = self.cache.slot_data(slot);
        let sub_start = in_hunk + RAW_SECTOR_SIZE;
        if sub_start + SUBCHANNEL_SIZE <= hunk.len() {
            out.copy_from_slice(&hunk[sub_start..sub_start + SUBCHANNEL_SIZE]);
        } else {
            out.fill(0);
        }
        Ok(())
    }

    #[inline]
    fn toc(&self) -> &DiscToc {
        &self.toc
    }

    #[inline]
    fn disc_fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }
}

/// Converts a CHD codec 4CC into a printable string for diagnostics.
pub fn format_chd_codec(codec: ChdCodec) -> String {
    match codec {
        ChdCodec::None => String::from("none"),
        ChdCodec::Zlib => String::from("zlib"),
        ChdCodec::Lzma => String::from("lzma"),
        ChdCodec::Lz4 => String::from("lz4"),
        ChdCodec::Flac => String::from("flac"),
        ChdCodec::CdZlib => String::from("cdzl"),
        ChdCodec::CdLzma => String::from("cdlz"),
        ChdCodec::CdLz4 => String::from("cdl4"),
        ChdCodec::CdFlac => String::from("cdfl"),
        ChdCodec::Unknown(tag) => format!("{tag:02X?}"),
    }
}
