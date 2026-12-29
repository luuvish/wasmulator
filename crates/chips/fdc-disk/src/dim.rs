// SPDX-License-Identifier: MIT
//! Clean-room writable Sharp X68000 `.dim` (DIFC.X) floppy disk image container.
//!
//! Binary layout:
//! - `256`-byte (`0x100`) header followed sequentially by raw sector payloads for every track
//!   whose presence byte in `0x01..=0xAA` is non-zero (`1` = present, `0` = absent/unformatted).
//! - Header byte `0x00`: media type (`0x00` = `2HD`, `0x01` = `2HS`, `0x02` = `2HC`,
//!   `0x03` = `2HDE`, `0x09` = `2HQ`).
//! - Header bytes `0x01..=0xAA` (`170` bytes): per-track presence map (`track = cylinder * 2 + head`,
//!   covering up to `85` cylinders × `2` heads including overtracks).
//! - Header bytes `0xAB..=0xB7`: 13-byte ASCII signature `"DIFC HEADER  "`.
//! - Header bytes `0xB8..=0xFF`: NUL terminator, date/time, 60-byte comment, overtrack flag
//!   (`0xFD`), and trailing metadata — preserved verbatim for byte-exact re-serialization.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, StorageError};

use crate::disk::{DiskError, DiskGeometry, FloppyDisk};

/// Exact `.dim` binary header size in bytes (`0x100`).
pub const DIM_HEADER_SIZE: usize = 256;
/// Number of track presence flag bytes in the `.dim` header (`0x01..=0xAA`, 85 cyls × 2 heads).
pub const DIM_MAX_TRACKS: usize = 170;
/// Byte offset of the `"DIFC HEADER  "` ASCII signature inside the 256-byte `.dim` header.
pub const DIM_SIGNATURE_OFFSET: usize = 0xAB;
/// Canonical 13-byte ASCII signature stored at header offsets `0xAB..=0xB7`.
pub const DIM_SIGNATURE: [u8; 13] = *b"DIFC HEADER  ";
/// Required 11-byte signature prefix (`"DIFC HEADER"`) accepted during heuristic/parser probing.
const DIM_SIGNATURE_PREFIX: [u8; 11] = *b"DIFC HEADER";
/// Byte length of the preserved header tail (`0xAB..=0xFF`).
const DIM_HEADER_TAIL_LEN: usize = DIM_HEADER_SIZE - DIM_SIGNATURE_OFFSET;
/// Offset of the overtrack flag byte relative to `header_tail` (`0xFD - 0xAB`).
const DIM_OVERTRACK_TAIL_OFFSET: usize = 0xFD - DIM_SIGNATURE_OFFSET;
/// Offset of the 60-byte comment field relative to `header_tail` (`0xC1 - 0xAB`).
const DIM_COMMENT_TAIL_OFFSET: usize = 0xC1 - DIM_SIGNATURE_OFFSET;
/// Length of the comment field (`0xC1..=0xFC`).
const DIM_COMMENT_LEN: usize = 60;

/// Supported Sharp X68000 `.dim` floppy media types (header byte `0x00`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum DimMediaType {
    /// `2HD` (`0x00`): 77 cylinders × 2 heads × 8 sectors × 1024 B (1,261,568 B payload).
    TwoHd = 0x00,
    /// `2HS` (`0x01`): 80 cylinders × 2 heads × 9 sectors × 1024 B (1,474,560 B payload;
    /// track 0 uses `R = 1, 10..=17`, tracks `>= 1` use `R = 10..=18`).
    TwoHs = 0x01,
    /// `2HC` (`0x02`): 80 cylinders × 2 heads × 15 sectors × 512 B (1,228,800 B payload).
    TwoHc = 0x02,
    /// `2HDE` (`0x03`): 80 cylinders × 2 heads × 9 sectors × 1024 B (1,474,560 B payload; `R = 1..=9`).
    TwoHde = 0x03,
    /// `2HQ` (`0x09`): 80 cylinders × 2 heads × 18 sectors × 512 B (1,474,560 B payload).
    TwoHq = 0x09,
}

impl DimMediaType {
    /// Decodes a `.dim` header byte `0x00` into a [`DimMediaType`].
    #[inline]
    pub const fn from_byte(val: u8) -> Option<Self> {
        match val {
            0x00 => Some(Self::TwoHd),
            0x01 => Some(Self::TwoHs),
            0x02 => Some(Self::TwoHc),
            0x03 => Some(Self::TwoHde),
            0x09 => Some(Self::TwoHq),
            _ => None,
        }
    }

    /// Encodes this media type into the `.dim` header byte `0x00`.
    #[inline]
    pub const fn to_byte(self) -> u8 {
        self as u8
    }

    /// Standard cylinder count per side (`77` for 2HD, `80` for 2HS/2HC/2HDE/2HQ).
    #[inline]
    pub const fn cylinders(self) -> u8 {
        match self {
            Self::TwoHd => 77,
            Self::TwoHs | Self::TwoHc | Self::TwoHde | Self::TwoHq => 80,
        }
    }

    /// Physical head / side count (all X68000 `.dim` formats are double-sided).
    #[inline]
    pub const fn heads(self) -> u8 {
        2
    }

    /// Standard number of single-sided tracks (`cylinders * 2`).
    #[inline]
    pub const fn standard_tracks(self) -> usize {
        (self.cylinders() as usize) * (self.heads() as usize)
    }

    /// Sectors per track (`8`, `9`, `15`, or `18`).
    #[inline]
    pub const fn sectors_per_track(self) -> u8 {
        match self {
            Self::TwoHd => 8,
            Self::TwoHs | Self::TwoHde => 9,
            Self::TwoHc => 15,
            Self::TwoHq => 18,
        }
    }

    /// Bytes per sector (`512` or `1024`).
    #[inline]
    pub const fn sector_size(self) -> u16 {
        match self {
            Self::TwoHd | Self::TwoHs | Self::TwoHde => 1024,
            Self::TwoHc | Self::TwoHq => 512,
        }
    }

    /// FDC sector size code `N` (`2` for 512 B, `3` for 1024 B).
    #[inline]
    pub const fn sector_size_code(self) -> u8 {
        match self {
            Self::TwoHd | Self::TwoHs | Self::TwoHde => 3,
            Self::TwoHc | Self::TwoHq => 2,
        }
    }

    /// Byte length of one present track (`sectors_per_track * sector_size`).
    #[inline]
    pub const fn track_bytes(self) -> usize {
        (self.sectors_per_track() as usize) * (self.sector_size() as usize)
    }

    /// Nominal physical [`DiskGeometry`] for this media type.
    #[inline]
    pub const fn geometry(self) -> DiskGeometry {
        DiskGeometry {
            tracks: self.cylinders(),
            sides: self.heads(),
            sectors_per_track: self.sectors_per_track(),
            sector_size: self.sector_size(),
        }
    }

    /// Returns `true` if this media type is double-sided.
    #[inline]
    pub const fn is_two_sided(self) -> bool {
        true
    }

    /// Returns `true` if this media type is high-density (500 kbps / 360 RPM).
    #[inline]
    pub const fn is_high_density(self) -> bool {
        true
    }

    /// Maps a 0-based physical sector slot (`0..sectors_per_track`) on `track_index` to its
    /// NEC uPD765A sector ID `R`.
    ///
    /// - `2HD`, `2HC`, `2HDE`, `2HQ`: `R = slot + 1` (`1..=spt`)
    /// - `2HS`: track 0 (C=0, H=0) uses `R = 1` for slot 0 and `10..=17` for slots `1..=8`;
    ///   tracks `>= 1` use `R = 10..=18`.
    #[inline]
    pub const fn sector_id_for_slot(self, track_index: usize, slot: usize) -> Option<u8> {
        if slot >= (self.sectors_per_track() as usize) {
            return None;
        }
        match self {
            Self::TwoHs => {
                if track_index == 0 {
                    if slot == 0 {
                        Some(1)
                    } else {
                        Some((9 + slot) as u8)
                    }
                } else {
                    Some((10 + slot) as u8)
                }
            }
            Self::TwoHd | Self::TwoHc | Self::TwoHde | Self::TwoHq => Some((slot as u8) + 1),
        }
    }

    /// Maps a NEC uPD765A sector ID `R` on `track_index` to its 0-based physical sector slot.
    #[inline]
    pub const fn slot_for_sector_id(self, track_index: usize, sector_id: u8) -> Option<usize> {
        match self {
            Self::TwoHs => {
                if track_index == 0 {
                    if sector_id == 1 {
                        Some(0)
                    } else if sector_id >= 10 && sector_id <= 17 {
                        Some((sector_id - 9) as usize)
                    } else {
                        None
                    }
                } else if sector_id >= 10 && sector_id <= 18 {
                    Some((sector_id - 10) as usize)
                } else {
                    None
                }
            }
            Self::TwoHd | Self::TwoHc | Self::TwoHde | Self::TwoHq => {
                if sector_id >= 1 && sector_id <= self.sectors_per_track() {
                    Some((sector_id - 1) as usize)
                } else {
                    None
                }
            }
        }
    }
}

/// Errors produced when parsing, mutating, or flushing a `.dim` container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DimError {
    /// Input buffer is shorter than the 256-byte `.dim` header.
    TruncatedHeader { actual: usize, expected: usize },
    /// Missing `"DIFC HEADER"` ASCII signature at header offset `0xAB`.
    InvalidSignature,
    /// Unrecognized media type byte at header offset `0x00`.
    InvalidMediaType(u8),
    /// Track presence map entry at `0x01 + track` is not `0x00` or `0x01`.
    InvalidTrackFlag { track: usize, flag: u8 },
    /// Total file size does not match `256 + present_tracks * track_bytes`.
    InvalidImageSize { actual: usize, expected: usize },
    /// Track index exceeds `0..DIM_MAX_TRACKS`.
    InvalidTrackIndex(usize),
    /// Requested track is absent (unformatted) in the `.dim` track presence bitmap.
    TrackNotPresent { cylinder: u8, head: u8 },
    /// Requested sector ID or slot does not exist on this media type / track.
    SectorNotFound { cylinder: u8, head: u8, sector: u8 },
    /// Provided sector buffer length does not match `media_type.sector_size()`.
    InvalidSectorLength { actual: usize, expected: usize },
    /// Attempted write or format on a write-protected `.dim` image.
    WriteProtected,
    /// Underlying [`BlockStorage`] error.
    Storage(StorageError),
}

impl fmt::Display for DimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader { actual, expected } => {
                write!(
                    f,
                    "truncated .dim header: got {actual} bytes, need at least {expected}"
                )
            }
            Self::InvalidSignature => f.write_str("missing 'DIFC HEADER' signature in .dim header"),
            Self::InvalidMediaType(m) => write!(f, "invalid .dim media type byte: 0x{m:02X}"),
            Self::InvalidTrackFlag { track, flag } => {
                write!(
                    f,
                    "invalid .dim track {track} presence flag 0x{flag:02X} (expected 0x00 or 0x01)"
                )
            }
            Self::InvalidImageSize { actual, expected } => {
                write!(
                    f,
                    "invalid .dim image size: got {actual} bytes, expected {expected}"
                )
            }
            Self::InvalidTrackIndex(t) => {
                write!(f, "invalid .dim track index {t} (max {DIM_MAX_TRACKS})")
            }
            Self::TrackNotPresent { cylinder, head } => {
                write!(f, ".dim track C={cylinder} H={head} is absent/unformatted")
            }
            Self::SectorNotFound {
                cylinder,
                head,
                sector,
            } => write!(f, ".dim sector not found: C={cylinder} H={head} R={sector}"),
            Self::InvalidSectorLength { actual, expected } => write!(
                f,
                "invalid .dim sector length: got {actual} bytes, expected {expected}"
            ),
            Self::WriteProtected => f.write_str(".dim disk image is write-protected"),
            Self::Storage(e) => write!(f, ".dim storage error: {e}"),
        }
    }
}

impl From<StorageError> for DimError {
    fn from(value: StorageError) -> Self {
        Self::Storage(value)
    }
}

impl From<DimError> for DiskError {
    fn from(value: DimError) -> Self {
        match value {
            DimError::TruncatedHeader { actual, .. }
            | DimError::InvalidImageSize { actual, .. } => {
                DiskError::InvalidImageSize(actual as u64)
            }
            DimError::InvalidSignature
            | DimError::InvalidMediaType(_)
            | DimError::InvalidTrackFlag { .. }
            | DimError::InvalidTrackIndex(_) => DiskError::InvalidImageSize(0),
            DimError::TrackNotPresent { cylinder, head } => DiskError::SectorNotFound {
                cylinder,
                head,
                sector: 1,
            },
            DimError::SectorNotFound {
                cylinder,
                head,
                sector,
            } => DiskError::SectorNotFound {
                cylinder,
                head,
                sector,
            },
            DimError::InvalidSectorLength { actual, expected } => {
                DiskError::InvalidSectorLength { actual, expected }
            }
            DimError::WriteProtected => DiskError::WriteProtected,
            DimError::Storage(e) => DiskError::Storage(e),
        }
    }
}

/// Clean-room writable Sharp X68000 `.dim` (DIFC.X) floppy disk container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DimImage {
    media_type: DimMediaType,
    /// Exact preserved bytes `0xAB..=0xFF` (signature, NUL, date, time, comment, overtrack, extra).
    header_tail: [u8; DIM_HEADER_TAIL_LEN],
    /// 170 track slots (`track_index = cylinder * 2 + head`); `Some(bytes)` when present in bitmap.
    tracks: Vec<Option<Vec<u8>>>,
    write_protected: bool,
    dirty: bool,
}

impl DimImage {
    /// Creates a standard canonical `header_tail` with `"DIFC HEADER  \0"` at `0xAB..=0xB8`.
    fn default_header_tail() -> [u8; DIM_HEADER_TAIL_LEN] {
        let mut tail = [0u8; DIM_HEADER_TAIL_LEN];
        tail[..DIM_SIGNATURE.len()].copy_from_slice(&DIM_SIGNATURE);
        tail
    }

    /// Creates a blank formatted `.dim` image with all `media_type.standard_tracks()` populated
    /// with `filler` (typically `0xE5` or `0x00`).
    pub fn new_blank(media_type: DimMediaType, filler: u8) -> Self {
        let std_tracks = media_type.standard_tracks();
        let track_len = media_type.track_bytes();
        let mut tracks = Vec::with_capacity(DIM_MAX_TRACKS);
        for t in 0..DIM_MAX_TRACKS {
            if t < std_tracks {
                tracks.push(Some(vec![filler; track_len]));
            } else {
                tracks.push(None);
            }
        }
        Self {
            media_type,
            header_tail: Self::default_header_tail(),
            tracks,
            write_protected: false,
            dirty: false,
        }
    }

    /// Creates an empty sparse `.dim` image with zero present tracks (all bitmap flags `0x00`).
    pub fn new_sparse(media_type: DimMediaType) -> Self {
        Self {
            media_type,
            header_tail: Self::default_header_tail(),
            tracks: vec![None; DIM_MAX_TRACKS],
            write_protected: false,
            dirty: false,
        }
    }

    /// Returns `true` if `header` starts with a structurally plausible 256-byte `.dim` header.
    pub fn looks_like_dim_header(header: &[u8]) -> bool {
        if header.len() < DIM_HEADER_SIZE {
            return false;
        }
        if DimMediaType::from_byte(header[0]).is_none() {
            return false;
        }
        if header[DIM_SIGNATURE_OFFSET..DIM_SIGNATURE_OFFSET + DIM_SIGNATURE_PREFIX.len()]
            != DIM_SIGNATURE_PREFIX
        {
            return false;
        }
        // Bytes 0xB6..=0xB7 after "DIFC HEADER" are spaces or NULs.
        let pad0 = header[DIM_SIGNATURE_OFFSET + 11];
        let pad1 = header[DIM_SIGNATURE_OFFSET + 12];
        if !((pad0 == b' ' || pad0 == 0) && (pad1 == b' ' || pad1 == 0)) {
            return false;
        }
        header[1..=DIM_MAX_TRACKS]
            .iter()
            .all(|&flag| flag == 0 || flag == 1)
    }

    /// Heuristic + structural probe returning `true` when `bytes` is a valid `.dim` image,
    /// without false-positiving on raw `.xdf`/`.dsk` or `.d88` containers.
    pub fn looks_like_dim(bytes: &[u8]) -> bool {
        if !Self::looks_like_dim_header(bytes) {
            return false;
        }
        let Some(media_type) = DimMediaType::from_byte(bytes[0]) else {
            return false;
        };
        let present = bytes[1..=DIM_MAX_TRACKS]
            .iter()
            .filter(|&&flag| flag != 0)
            .count();
        let expected = DIM_HEADER_SIZE + present * media_type.track_bytes();
        bytes.len() == expected
    }

    /// Parses a complete `.dim` binary image, preserving all 256 header bytes for byte-exact
    /// re-serialization.
    pub fn parse(bytes: &[u8]) -> Result<Self, DimError> {
        if bytes.len() < DIM_HEADER_SIZE {
            return Err(DimError::TruncatedHeader {
                actual: bytes.len(),
                expected: DIM_HEADER_SIZE,
            });
        }
        let media_type =
            DimMediaType::from_byte(bytes[0]).ok_or(DimError::InvalidMediaType(bytes[0]))?;

        if bytes[DIM_SIGNATURE_OFFSET..DIM_SIGNATURE_OFFSET + DIM_SIGNATURE_PREFIX.len()]
            != DIM_SIGNATURE_PREFIX
        {
            return Err(DimError::InvalidSignature);
        }
        let pad0 = bytes[DIM_SIGNATURE_OFFSET + 11];
        let pad1 = bytes[DIM_SIGNATURE_OFFSET + 12];
        if !((pad0 == b' ' || pad0 == 0) && (pad1 == b' ' || pad1 == 0)) {
            return Err(DimError::InvalidSignature);
        }

        let mut present_count = 0usize;
        for t in 0..DIM_MAX_TRACKS {
            let flag = bytes[1 + t];
            match flag {
                0 => {}
                1 => present_count += 1,
                other => {
                    return Err(DimError::InvalidTrackFlag {
                        track: t,
                        flag: other,
                    })
                }
            }
        }

        let track_len = media_type.track_bytes();
        let expected = DIM_HEADER_SIZE + present_count * track_len;
        if bytes.len() != expected {
            return Err(DimError::InvalidImageSize {
                actual: bytes.len(),
                expected,
            });
        }

        let mut header_tail = [0u8; DIM_HEADER_TAIL_LEN];
        header_tail.copy_from_slice(&bytes[DIM_SIGNATURE_OFFSET..DIM_HEADER_SIZE]);

        let mut tracks = Vec::with_capacity(DIM_MAX_TRACKS);
        let mut cursor = DIM_HEADER_SIZE;
        for t in 0..DIM_MAX_TRACKS {
            if bytes[1 + t] != 0 {
                tracks.push(Some(bytes[cursor..cursor + track_len].to_vec()));
                cursor += track_len;
            } else {
                tracks.push(None);
            }
        }

        Ok(Self {
            media_type,
            header_tail,
            tracks,
            write_protected: false,
            dirty: false,
        })
    }

    /// Loads and parses a `.dim` container from a [`BlockStorage`] backend.
    pub fn from_storage(storage: &mut dyn BlockStorage) -> Result<Self, DimError> {
        let bytes = storage.read_all()?;
        let mut img = Self::parse(&bytes)?;
        img.write_protected = !storage.is_writable();
        Ok(img)
    }

    /// Computes linear `.dim` track index (`cylinder * 2 + head`).
    #[inline]
    pub const fn track_index(cylinder: u8, head: u8) -> usize {
        (cylinder as usize) * 2 + (head as usize)
    }

    /// Returns this disk's [`DimMediaType`] (`2HD`/`2HS`/`2HC`/`2HDE`/`2HQ`).
    #[inline]
    pub const fn media_type(&self) -> DimMediaType {
        self.media_type
    }

    /// Returns the nominal [`DiskGeometry`] for this `.dim` image.
    #[inline]
    pub const fn geometry(&self) -> DiskGeometry {
        self.media_type.geometry()
    }

    /// Returns `true` if track `(cylinder, head)` is present in the `.dim` track bitmap.
    #[inline]
    pub fn is_track_present(&self, cylinder: u8, head: u8) -> bool {
        if head >= 2 {
            return false;
        }
        let idx = Self::track_index(cylinder, head);
        self.tracks.get(idx).is_some_and(Option::is_some)
    }

    /// Number of present (allocated) tracks in this `.dim` image.
    #[inline]
    pub fn present_track_count(&self) -> usize {
        self.tracks.iter().filter(|t| t.is_some()).count()
    }

    /// Returns the 170-byte track presence bitmap (`0x01` = present, `0x00` = absent).
    pub fn track_bitmap(&self) -> [u8; DIM_MAX_TRACKS] {
        let mut map = [0u8; DIM_MAX_TRACKS];
        for (i, slot) in self.tracks.iter().enumerate() {
            if slot.is_some() {
                map[i] = 1;
            }
        }
        map
    }

    /// Borrows the raw 60-byte comment field (`0xC1..=0xFC`).
    #[inline]
    pub fn comment_bytes(&self) -> &[u8] {
        &self.header_tail[DIM_COMMENT_TAIL_OFFSET..DIM_COMMENT_TAIL_OFFSET + DIM_COMMENT_LEN]
    }

    /// Sets the 60-byte comment field (truncating and zero-padding) and marks dirty.
    pub fn set_comment(&mut self, comment: &[u8]) {
        let dst = &mut self.header_tail
            [DIM_COMMENT_TAIL_OFFSET..DIM_COMMENT_TAIL_OFFSET + DIM_COMMENT_LEN];
        dst.fill(0);
        let n = comment.len().min(dst.len());
        dst[..n].copy_from_slice(&comment[..n]);
        self.dirty = true;
    }

    /// Borrows sector payload by hardware FDC sector ID `sector_id` (`R`).
    pub fn read_sector(&self, cylinder: u8, head: u8, sector_id: u8) -> Result<&[u8], DimError> {
        if head >= 2 {
            return Err(DimError::SectorNotFound {
                cylinder,
                head,
                sector: sector_id,
            });
        }
        let tidx = Self::track_index(cylinder, head);
        if tidx >= DIM_MAX_TRACKS {
            return Err(DimError::InvalidTrackIndex(tidx));
        }
        let track = self.tracks[tidx]
            .as_deref()
            .ok_or(DimError::TrackNotPresent { cylinder, head })?;
        let slot = self.media_type.slot_for_sector_id(tidx, sector_id).ok_or(
            DimError::SectorNotFound {
                cylinder,
                head,
                sector: sector_id,
            },
        )?;
        let sec_len = usize::from(self.media_type.sector_size());
        let off = slot * sec_len;
        Ok(&track[off..off + sec_len])
    }

    /// Borrows sector payload by 0-based physical sector slot (`0..sectors_per_track`).
    pub fn read_sector_by_slot(
        &self,
        cylinder: u8,
        head: u8,
        slot: usize,
    ) -> Result<&[u8], DimError> {
        if head >= 2 {
            return Err(DimError::SectorNotFound {
                cylinder,
                head,
                sector: slot as u8,
            });
        }
        let tidx = Self::track_index(cylinder, head);
        if tidx >= DIM_MAX_TRACKS {
            return Err(DimError::InvalidTrackIndex(tidx));
        }
        if slot >= usize::from(self.media_type.sectors_per_track()) {
            return Err(DimError::SectorNotFound {
                cylinder,
                head,
                sector: slot as u8,
            });
        }
        let track = self.tracks[tidx]
            .as_deref()
            .ok_or(DimError::TrackNotPresent { cylinder, head })?;
        let sec_len = usize::from(self.media_type.sector_size());
        let off = slot * sec_len;
        Ok(&track[off..off + sec_len])
    }

    /// Overwrites a sector by hardware FDC sector ID `sector_id` (`R`) and marks dirty.
    pub fn write_sector(
        &mut self,
        cylinder: u8,
        head: u8,
        sector_id: u8,
        data: &[u8],
    ) -> Result<(), DimError> {
        if self.write_protected {
            return Err(DimError::WriteProtected);
        }
        let sec_len = usize::from(self.media_type.sector_size());
        if data.len() != sec_len {
            return Err(DimError::InvalidSectorLength {
                actual: data.len(),
                expected: sec_len,
            });
        }
        if head >= 2 {
            return Err(DimError::SectorNotFound {
                cylinder,
                head,
                sector: sector_id,
            });
        }
        let tidx = Self::track_index(cylinder, head);
        if tidx >= DIM_MAX_TRACKS {
            return Err(DimError::InvalidTrackIndex(tidx));
        }
        let slot = self.media_type.slot_for_sector_id(tidx, sector_id).ok_or(
            DimError::SectorNotFound {
                cylinder,
                head,
                sector: sector_id,
            },
        )?;
        let track = self.tracks[tidx]
            .as_deref_mut()
            .ok_or(DimError::TrackNotPresent { cylinder, head })?;
        let off = slot * sec_len;
        track[off..off + sec_len].copy_from_slice(data);
        self.dirty = true;
        Ok(())
    }

    /// Overwrites a sector by 0-based physical sector slot (`0..sectors_per_track`) and marks dirty.
    pub fn write_sector_by_slot(
        &mut self,
        cylinder: u8,
        head: u8,
        slot: usize,
        data: &[u8],
    ) -> Result<(), DimError> {
        if self.write_protected {
            return Err(DimError::WriteProtected);
        }
        let sec_len = usize::from(self.media_type.sector_size());
        if data.len() != sec_len {
            return Err(DimError::InvalidSectorLength {
                actual: data.len(),
                expected: sec_len,
            });
        }
        if head >= 2 {
            return Err(DimError::SectorNotFound {
                cylinder,
                head,
                sector: slot as u8,
            });
        }
        let tidx = Self::track_index(cylinder, head);
        if tidx >= DIM_MAX_TRACKS {
            return Err(DimError::InvalidTrackIndex(tidx));
        }
        if slot >= usize::from(self.media_type.sectors_per_track()) {
            return Err(DimError::SectorNotFound {
                cylinder,
                head,
                sector: slot as u8,
            });
        }
        let track = self.tracks[tidx]
            .as_deref_mut()
            .ok_or(DimError::TrackNotPresent { cylinder, head })?;
        let off = slot * sec_len;
        track[off..off + sec_len].copy_from_slice(data);
        self.dirty = true;
        Ok(())
    }

    /// Formats track `(cylinder, head)` with `filler`, allocating the track in the presence
    /// bitmap if previously absent (and marking the overtrack byte when formatting beyond
    /// `standard_tracks()`).
    pub fn format_track(&mut self, cylinder: u8, head: u8, filler: u8) -> Result<(), DimError> {
        if self.write_protected {
            return Err(DimError::WriteProtected);
        }
        if head >= 2 {
            return Err(DimError::InvalidTrackIndex(Self::track_index(
                cylinder, head,
            )));
        }
        let tidx = Self::track_index(cylinder, head);
        if tidx >= DIM_MAX_TRACKS {
            return Err(DimError::InvalidTrackIndex(tidx));
        }
        let track_len = self.media_type.track_bytes();
        match self.tracks[tidx].as_mut() {
            Some(buf) => buf.fill(filler),
            None => self.tracks[tidx] = Some(vec![filler; track_len]),
        }
        if tidx >= self.media_type.standard_tracks() {
            self.header_tail[DIM_OVERTRACK_TAIL_OFFSET] = 1;
        }
        self.dirty = true;
        Ok(())
    }

    /// Returns `true` if this image is write-protected.
    #[inline]
    pub const fn is_write_protected(&self) -> bool {
        self.write_protected
    }

    /// Sets or clears the write-protect flag.
    #[inline]
    pub fn set_write_protected(&mut self, protect: bool) {
        self.write_protected = protect;
    }

    /// Returns `true` if unflushed mutations exist.
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Manually marks this image as dirty.
    #[inline]
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Clears the dirty flag without writing to storage.
    #[inline]
    pub fn mark_clean(&mut self) {
        self.dirty = false;
    }

    /// Exact serialized byte length (`256 + present_track_count * track_bytes`).
    #[inline]
    pub fn serialized_size(&self) -> usize {
        DIM_HEADER_SIZE + self.present_track_count() * self.media_type.track_bytes()
    }

    /// Serializes this `.dim` image byte-for-byte into its 256-byte header + track payloads.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.serialized_size());
        out.push(self.media_type.to_byte());
        for slot in &self.tracks {
            out.push(if slot.is_some() { 1 } else { 0 });
        }
        out.extend_from_slice(&self.header_tail);
        debug_assert_eq!(out.len(), DIM_HEADER_SIZE);

        for slot in self.tracks.iter().flatten() {
            out.extend_from_slice(slot);
        }
        out
    }

    /// Serializes and writes the `.dim` image back to `storage`, flushing and clearing `dirty`.
    pub fn flush_to_storage(&mut self, storage: &mut dyn BlockStorage) -> Result<(), DimError> {
        if !self.dirty && !storage.is_dirty() {
            return Ok(());
        }
        if !storage.is_writable() {
            return Err(DimError::Storage(StorageError::ReadOnly));
        }

        let bytes = self.to_bytes();
        let total = storage.len();
        let mut done = 0usize;
        while done < bytes.len() {
            let n = storage.write_at(done as u64, &bytes[done..])?;
            if n == 0 {
                return Err(DimError::Storage(StorageError::OutOfBounds {
                    offset: done as u64,
                    len: bytes.len() - done,
                    capacity: total,
                }));
            }
            done += n;
        }
        storage.flush()?;
        self.dirty = false;
        Ok(())
    }
}

impl FloppyDisk for DimImage {
    #[inline]
    fn geometry(&self) -> DiskGeometry {
        self.media_type.geometry()
    }

    #[inline]
    fn is_write_protected(&self) -> bool {
        self.write_protected
    }

    #[inline]
    fn set_write_protected(&mut self, protect: bool) {
        self.write_protected = protect;
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.dirty
    }

    #[inline]
    fn mark_clean(&mut self) {
        self.dirty = false;
    }

    fn read_sector(
        &self,
        cylinder: u8,
        head: u8,
        sector: u8,
        out: &mut [u8],
    ) -> Result<usize, DiskError> {
        let sec_len = usize::from(self.media_type.sector_size());
        if out.len() < sec_len {
            return Err(DiskError::InvalidSectorLength {
                actual: out.len(),
                expected: sec_len,
            });
        }
        let sec = DimImage::read_sector(self, cylinder, head, sector)?;
        out[..sec_len].copy_from_slice(sec);
        Ok(sec_len)
    }

    fn write_sector(
        &mut self,
        cylinder: u8,
        head: u8,
        sector: u8,
        data: &[u8],
    ) -> Result<(), DiskError> {
        DimImage::write_sector(self, cylinder, head, sector, data).map_err(Into::into)
    }

    fn format_track(&mut self, cylinder: u8, head: u8, filler: u8) -> Result<(), DiskError> {
        DimImage::format_track(self, cylinder, head, filler).map_err(Into::into)
    }

    fn to_bytes(&self) -> Vec<u8> {
        DimImage::to_bytes(self)
    }

    fn flush_to_storage(&mut self, storage: &mut dyn BlockStorage) -> Result<(), DiskError> {
        DimImage::flush_to_storage(self, storage).map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::MemoryBlockStorage;

    #[test]
    fn dim_all_five_media_types_round_trip_byte_exact() {
        for (media, expected_code, expected_tracks, expected_spt, expected_sec_sz) in [
            (DimMediaType::TwoHd, 0x00u8, 154usize, 8u8, 1024u16),
            (DimMediaType::TwoHs, 0x01u8, 160usize, 9u8, 1024u16),
            (DimMediaType::TwoHc, 0x02u8, 160usize, 15u8, 512u16),
            (DimMediaType::TwoHde, 0x03u8, 160usize, 9u8, 1024u16),
            (DimMediaType::TwoHq, 0x09u8, 160usize, 18u8, 512u16),
        ] {
            assert_eq!(media.to_byte(), expected_code);
            assert_eq!(DimMediaType::from_byte(expected_code), Some(media));
            assert_eq!(media.standard_tracks(), expected_tracks);
            assert_eq!(media.sectors_per_track(), expected_spt);
            assert_eq!(media.sector_size(), expected_sec_sz);

            let mut img = DimImage::new_blank(media, 0xE5);
            img.set_comment(b"X68K-DIM-TEST");
            img.mark_clean();

            let raw = img.to_bytes();
            assert_eq!(raw[0], expected_code);
            assert_eq!(&raw[0xAB..0xB8], &DIM_SIGNATURE);
            assert_eq!(
                raw.len(),
                DIM_HEADER_SIZE
                    + expected_tracks * usize::from(expected_spt) * usize::from(expected_sec_sz)
            );
            assert!(DimImage::looks_like_dim(&raw));

            let parsed = DimImage::parse(&raw).unwrap();
            assert_eq!(parsed, img);
            assert_eq!(parsed.to_bytes(), raw);
        }
    }

    #[test]
    fn dim_sparse_bitmap_2hs_sector_ids_rw_dirty_flush_and_validation() {
        // Build a sparse 2HS DIM with only Track 0 (C=0,H=0) and Track 5 (C=2,H=1) present,
        // plus custom date/time/comment bytes in the header tail to verify byte-exact preservation.
        let mut raw = vec![0u8; DIM_HEADER_SIZE];
        raw[0] = DimMediaType::TwoHs.to_byte();
        raw[1] = 1; // Track 0: C=0, H=0
        raw[1 + 5] = 1; // Track 5: C=2, H=1
        raw[DIM_SIGNATURE_OFFSET..DIM_SIGNATURE_OFFSET + DIM_SIGNATURE.len()]
            .copy_from_slice(&DIM_SIGNATURE);
        raw[0xB9..0xBD].copy_from_slice(&[0x19, 0x91, 0x05, 0x20]); // date metadata
        raw[0xBD..0xC1].copy_from_slice(&[0x12, 0x34, 0x56, 0x00]); // time metadata
        raw[0xC1..0xCD].copy_from_slice(b"SPARSE-2HS!!");

        let track_len = DimMediaType::TwoHs.track_bytes(); // 9 * 1024 = 9216
        let track0: Vec<u8> = (0..track_len).map(|i| ((i ^ 0x11) & 0xFF) as u8).collect();
        let track5: Vec<u8> = (0..track_len).map(|i| ((i * 5 + 7) & 0xFF) as u8).collect();
        raw.extend_from_slice(&track0);
        raw.extend_from_slice(&track5);

        assert!(DimImage::looks_like_dim(&raw));
        let mut img = DimImage::parse(&raw).unwrap();
        assert_eq!(img.present_track_count(), 2);
        assert!(img.is_track_present(0, 0));
        assert!(!img.is_track_present(0, 1));
        assert!(img.is_track_present(2, 1));
        assert_eq!(img.to_bytes(), raw); // byte-exact including date/time/comment!

        // Verify 2HS sector ID mapping: Track 0 -> R=1 (slot 0), R=10..=17 (slots 1..=8).
        assert_eq!(img.read_sector(0, 0, 1).unwrap(), &track0[0..1024]);
        assert_eq!(img.read_sector(0, 0, 10).unwrap(), &track0[1024..2048]);
        assert_eq!(
            img.read_sector(0, 0, 17).unwrap(),
            &track0[8 * 1024..9 * 1024]
        );
        assert!(matches!(
            img.read_sector(0, 0, 2),
            Err(DimError::SectorNotFound { .. })
        ));
        // Track 5 (C=2, H=1) -> R=10..=18 (slots 0..=8).
        assert_eq!(img.read_sector(2, 1, 10).unwrap(), &track5[0..1024]);
        assert_eq!(
            img.read_sector(2, 1, 18).unwrap(),
            &track5[8 * 1024..9 * 1024]
        );
        // Absent track (C=0, H=1) returns TrackNotPresent.
        assert_eq!(
            img.read_sector(0, 1, 10),
            Err(DimError::TrackNotPresent {
                cylinder: 0,
                head: 1
            })
        );

        // Mutate Track 5 Sector R=14 via FloppyDisk trait and flush back to storage.
        let new_sec = vec![0xA5u8; 1024];
        assert!(!img.is_dirty());
        FloppyDisk::write_sector(&mut img, 2, 1, 14, &new_sec).unwrap();
        assert!(img.is_dirty());
        let mut check_buf = [0u8; 1024];
        assert_eq!(
            FloppyDisk::read_sector(&img, 2, 1, 14, &mut check_buf).unwrap(),
            1024
        );
        assert_eq!(&check_buf[..], &new_sec[..]);

        let mut store = MemoryBlockStorage::new_writable(raw.clone());
        img.flush_to_storage(&mut store).unwrap();
        assert!(!img.is_dirty());
        let reloaded = DimImage::from_storage(&mut store).unwrap();
        assert_eq!(reloaded, img);

        // Format a previously absent overtrack (C=80, H=0 -> track 160): allocates track & sets overtrack flag.
        img.format_track(80, 0, 0xCC).unwrap();
        assert!(img.is_dirty());
        assert!(img.is_track_present(80, 0));
        assert_eq!(img.present_track_count(), 3);
        let serialized_ot = img.to_bytes();
        assert_eq!(serialized_ot[1 + 160], 1);
        assert_eq!(serialized_ot[0xFD], 1);
        img.mark_clean();
        assert_eq!(DimImage::parse(&serialized_ot).unwrap(), img);

        // Reject malformed images cleanly.
        assert!(matches!(
            DimImage::parse(&raw[..100]),
            Err(DimError::TruncatedHeader { .. })
        ));
        let mut bad_sig = raw.clone();
        bad_sig[DIM_SIGNATURE_OFFSET] = b'X';
        assert_eq!(DimImage::parse(&bad_sig), Err(DimError::InvalidSignature));
        let mut bad_media = raw.clone();
        bad_media[0] = 0x77;
        assert_eq!(
            DimImage::parse(&bad_media),
            Err(DimError::InvalidMediaType(0x77))
        );
        let mut bad_flag = raw.clone();
        bad_flag[5] = 0x02;
        assert!(matches!(
            DimImage::parse(&bad_flag),
            Err(DimError::InvalidTrackFlag { track: 4, flag: 2 })
        ));
        assert!(matches!(
            DimImage::parse(&raw[..raw.len() - 1]),
            Err(DimError::InvalidImageSize { .. })
        ));
    }
}
