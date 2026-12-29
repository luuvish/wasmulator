// SPDX-License-Identifier: MIT
//! Clean-room parser, in-memory track/sector store, and serializer for Japanese `.d88` / `.d77`
//! floppy disk container images (NEC PC-8801, PC-9801, Sharp X68000, Fujitsu FM-7).
//!
//! Supports:
//! - Standard 688-byte (`0x2B0`) disk headers with 164-entry track offset tables (and legacy
//!   672-byte / 160-track headers on read).
//! - All standard media types: 2D (`0x00`), 2DD (`0x10`), 2HD (`0x20`), 1D (`0x30`), 1DD (`0x40`).
//! - Multi-disk `.d88` archives (concatenated disks with [`D88Image::disk_count`] and
//!   [`D88Image::select_disk`]).
//! - Copy-protected / non-standard sector layouts: arbitrary `(C, H, R, N)` IDs, mixed sector
//!   sizes, FM (`0x40`) and MFM (`0x00`) density flags, Deleted Data Address Marks (`0x10`),
//!   ID/Data CRC and missing address mark status codes, and rotational `Read ID` cycling.
//! - Writable sector updates, track formatting, dirty tracking, and full binary serialization
//!   via [`D88Image::to_bytes`] and [`D88Image::flush_to_storage`].

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, StorageError};

use crate::disk::{DiskError, DiskGeometry, FloppyDisk};

/// Standard `.d88` disk header size in bytes (17B name + 9B reserved + 1B WP + 1B media + 4B size
/// + 164 × 4B track offset table = `0x2B0`).
pub const D88_HEADER_SIZE: usize = 688;

/// Legacy `.d88` disk header size in bytes with 160 track offset entries (`0x2A0`).
pub const D88_LEGACY_HEADER_SIZE: usize = 672;

/// Maximum number of tracks stored in a standard `.d88` track offset table (`82 cyls × 2 sides`).
pub const D88_MAX_TRACKS: usize = 164;

/// Legacy track table length (`80 cyls × 2 sides`).
pub const D88_LEGACY_MAX_TRACKS: usize = 160;

/// Per-sector header size in bytes inside a `.d88` track.
pub const D88_SECTOR_HEADER_SIZE: usize = 16;

/// Disk name field length in bytes (`$00..=$10`).
pub const D88_NAME_LEN: usize = 17;

/// Write-protect flag byte at header offset `$1A` indicating write-protected media.
pub const D88_WRITE_PROTECT_FLAG: u8 = 0x10;

/// Recording density byte in sector header (`$06`): Double Density (MFM).
pub const D88_DENSITY_MFM: u8 = 0x00;

/// Recording density byte in sector header (`$06`): Single Density (FM).
pub const D88_DENSITY_FM: u8 = 0x40;

/// Recording density byte in sector header (`$06`): High Density MFM (alternate marker).
pub const D88_DENSITY_HD: u8 = 0x01;

/// Deleted Data Address Mark flag byte in sector header (`$07`).
pub const D88_DELETED_DAM_FLAG: u8 = 0x10;

/// Sector FDC status byte (`$08`) constants defined by the `.d88` specification.
pub mod sector_status {
    /// Normal completion (no error).
    pub const OK: u8 = 0x00;
    /// Normal completion with Deleted Data Address Mark.
    pub const DELETED_DAM: u8 = 0x10;
    /// ID field CRC error (`ST1.DE`).
    pub const ID_CRC_ERROR: u8 = 0xA0;
    /// Data field CRC error (`ST1.DE | ST2.DD`).
    pub const DATA_CRC_ERROR: u8 = 0xB0;
    /// Missing Address Mark in ID field (`ST1.MA`).
    pub const MISSING_AM: u8 = 0xE0;
    /// Missing Address Mark in Data field (`ST1.MA | ST2.MD`).
    pub const MISSING_DAM: u8 = 0xF0;
}

/// Standard `.d88` floppy media types stored at header offset `$1B`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum D88MediaType {
    /// 2D: 5.25" double-sided, double-density, 40 cylinders/side (PC-8801 standard: 320 KiB).
    TwoD = 0x00,
    /// 2DD: double-sided, double-density, 80 cylinders/side (640 KiB / 720 KiB).
    TwoDd = 0x10,
    /// 2HD: double-sided, high-density, 77 cylinders/side (1.2 MiB: 8×1024 or 15×512).
    TwoHd = 0x20,
    /// 1D: single-sided, double-density, 40 cylinders (160 KiB).
    OneD = 0x30,
    /// 1DD: single-sided, double-density, 80 cylinders (320 KiB).
    OneDd = 0x40,
}

impl D88MediaType {
    /// Decodes a `.d88` header `$1B` media type byte.
    #[inline]
    pub const fn from_byte(val: u8) -> Option<Self> {
        match val {
            0x00 => Some(Self::TwoD),
            0x10 => Some(Self::TwoDd),
            0x20 => Some(Self::TwoHd),
            0x30 => Some(Self::OneD),
            0x40 => Some(Self::OneDd),
            _ => None,
        }
    }

    /// Encodes this media type into the `.d88` header `$1B` byte.
    #[inline]
    pub const fn to_byte(self) -> u8 {
        self as u8
    }

    /// Number of physical sides (1 or 2).
    #[inline]
    pub const fn sides(self) -> u8 {
        match self {
            Self::TwoD | Self::TwoDd | Self::TwoHd => 2,
            Self::OneD | Self::OneDd => 1,
        }
    }

    /// Returns `true` if this media type is double-sided.
    #[inline]
    pub const fn is_two_sided(self) -> bool {
        self.sides() == 2
    }

    /// Returns `true` if this media type is high-density (500 kbps / 360 RPM).
    #[inline]
    pub const fn is_high_density(self) -> bool {
        matches!(self, Self::TwoHd)
    }

    /// Default cylinder count per side for this media type.
    #[inline]
    pub const fn default_cylinders(self) -> u8 {
        match self {
            Self::TwoD | Self::OneD => 40,
            Self::TwoDd | Self::OneDd => 80,
            Self::TwoHd => 77,
        }
    }

    /// Default blank formatting geometry `(cylinders, sides, sectors_per_track, n)`.
    ///
    /// - `TwoD`: `40 × 2 × 16 × 256` (320 KiB, PC-8801 standard)
    /// - `TwoDd`: `80 × 2 × 16 × 256` (640 KiB)
    /// - `TwoHd`: `77 × 2 × 8 × 1024` (~1.2 MiB, PC-9801 / X68000 standard)
    /// - `OneD`: `40 × 1 × 16 × 256` (160 KiB)
    /// - `OneDd`: `80 × 1 × 16 × 256` (320 KiB)
    #[inline]
    pub const fn default_format_params(self) -> (u8, u8, u8, u8) {
        match self {
            Self::TwoD => (40, 2, 16, 1),
            Self::TwoDd => (80, 2, 16, 1),
            Self::TwoHd => (77, 2, 8, 3),
            Self::OneD => (40, 1, 16, 1),
            Self::OneDd => (80, 1, 16, 1),
        }
    }
}

/// Errors produced when parsing, mutating, or flushing a `.d88` / `.d77` container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum D88Error {
    /// Input buffer is shorter than a valid `.d88` header.
    TruncatedHeader { actual: usize, expected: usize },
    /// Unrecognized media type byte at header offset `$1B`.
    InvalidMediaType(u8),
    /// Declared disk size in header (`$1C..=$1F`) is invalid or exceeds input bounds.
    InvalidDiskSize { declared: u32, available: usize },
    /// Track offset table entry points outside the disk image bounds.
    InvalidTrackOffset {
        track: usize,
        offset: u32,
        disk_size: usize,
    },
    /// Sector header or payload extends past the track or disk boundary.
    TruncatedSector { track: usize, sector: usize },
    /// Track index exceeds `0..D88_MAX_TRACKS`.
    InvalidTrackIndex(usize),
    /// Multi-disk archive index is out of range.
    InvalidDiskIndex { index: usize, count: usize },
    /// Requested sector `(C, H, R, N)` or sector index was not found on the track.
    SectorNotFound,
    /// Attempted write or format on a write-protected `.d88` disk.
    WriteProtected,
    /// Track sector count or sector payload size exceeds `.d88` 16-bit header fields.
    LimitExceeded,
    /// Archive contains zero disks.
    EmptyArchive,
    /// Underlying [`BlockStorage`] error.
    Storage(StorageError),
}

impl fmt::Display for D88Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader { actual, expected } => {
                write!(
                    f,
                    "truncated .d88 header: got {actual} bytes, need at least {expected}"
                )
            }
            Self::InvalidMediaType(m) => write!(f, "invalid .d88 media type byte: 0x{m:02X}"),
            Self::InvalidDiskSize {
                declared,
                available,
            } => {
                write!(
                    f,
                    "invalid .d88 disk size {declared} (available: {available})"
                )
            }
            Self::InvalidTrackOffset {
                track,
                offset,
                disk_size,
            } => write!(
                f,
                "invalid .d88 track {track} offset {offset} (disk_size={disk_size})"
            ),
            Self::TruncatedSector { track, sector } => {
                write!(f, "truncated .d88 sector {sector} in track {track}")
            }
            Self::InvalidTrackIndex(t) => {
                write!(f, "invalid .d88 track index {t} (max {D88_MAX_TRACKS})")
            }
            Self::InvalidDiskIndex { index, count } => {
                write!(
                    f,
                    "invalid .d88 disk index {index} (archive has {count} disks)"
                )
            }
            Self::SectorNotFound => f.write_str("sector not found in .d88 track"),
            Self::WriteProtected => f.write_str(".d88 disk image is write-protected"),
            Self::LimitExceeded => f.write_str(".d88 16-bit sector count or data length exceeded"),
            Self::EmptyArchive => f.write_str(".d88 archive contains no disks"),
            Self::Storage(e) => write!(f, ".d88 storage error: {e}"),
        }
    }
}

impl From<StorageError> for D88Error {
    fn from(value: StorageError) -> Self {
        Self::Storage(value)
    }
}

/// One physical sector stored inside a [`D88Track`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct D88Sector {
    /// Cylinder ID (`C`) recorded in the sector's ID field.
    pub c: u8,
    /// Head ID (`H`) recorded in the sector's ID field.
    pub h: u8,
    /// Sector Record number (`R`) recorded in the sector's ID field.
    pub r: u8,
    /// Sector size code (`N`; nominal size `128 << N`).
    pub n: u8,
    /// Recording density flag (`0x00` = MFM, `0x40` = FM, `0x01` = HD MFM).
    pub density: u8,
    /// `true` if this sector carries a Deleted Data Address Mark (`$07 == 0x10`).
    pub deleted: bool,
    /// `.d88` FDC status byte (`$08`; see [`sector_status`]).
    pub status: u8,
    /// Reserved bytes (`$09..=$0D`) preserved verbatim across parse/serialize round-trips.
    pub reserved: [u8; 5],
    /// Raw sector data payload (`data_size` bytes).
    pub data: Vec<u8>,
}

impl D88Sector {
    /// Creates a normal formatted sector filled with `filler` bytes of size `128 << n.min(6)`.
    pub fn new_formatted(c: u8, h: u8, r: u8, n: u8, density: u8, filler: u8) -> Self {
        let len = Self::nominal_size_for_code(n);
        Self {
            c,
            h,
            r,
            n,
            density,
            deleted: false,
            status: sector_status::OK,
            reserved: [0u8; 5],
            data: vec![filler; len],
        }
    }

    /// Computes nominal sector length `128 << n` for `n <= 6` (capped at 8192 bytes).
    #[inline]
    pub const fn nominal_size_for_code(n: u8) -> usize {
        let shift = if n > 6 { 6 } else { n };
        128usize << shift
    }

    /// Nominal byte size implied by this sector's `N` code (`128 << N`, capped at 8192).
    #[inline]
    pub const fn nominal_size(&self) -> usize {
        Self::nominal_size_for_code(self.n)
    }

    /// Returns `true` if this sector was recorded in single density (FM, bit 6 = `0x40`).
    #[inline]
    pub const fn is_fm(&self) -> bool {
        (self.density & D88_DENSITY_FM) != 0
    }

    /// Returns `true` if this sector was recorded in double/high density (MFM, bit 6 = `0`).
    #[inline]
    pub const fn is_mfm(&self) -> bool {
        (self.density & D88_DENSITY_FM) == 0
    }

    /// Returns `true` if this sector carries a Deleted Data Address Mark.
    #[inline]
    pub const fn is_deleted(&self) -> bool {
        self.deleted || self.status == sector_status::DELETED_DAM
    }

    /// Returns `true` if the sector header flags an ID field CRC error (`0xA0`).
    #[inline]
    pub const fn has_id_crc_error(&self) -> bool {
        self.status == sector_status::ID_CRC_ERROR
    }

    /// Returns `true` if the sector header flags a Data field CRC error (`0xB0`).
    #[inline]
    pub const fn has_data_crc_error(&self) -> bool {
        self.status == sector_status::DATA_CRC_ERROR
    }

    /// Returns `true` if the sector header flags a Missing Address Mark in the ID field (`0xE0`).
    #[inline]
    pub const fn has_missing_am(&self) -> bool {
        self.status == sector_status::MISSING_AM
    }

    /// Returns `true` if the sector header flags a Missing Data Address Mark (`0xF0`).
    #[inline]
    pub const fn has_missing_dam(&self) -> bool {
        self.status == sector_status::MISSING_DAM
    }
}

/// All sectors recorded on a single physical track `(cylinder * 2 + head)` of a [`D88Disk`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct D88Track {
    /// Physical sectors in rotational order after the index hole.
    pub sectors: Vec<D88Sector>,
}

impl D88Track {
    /// Creates an empty (unformatted) track.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sectors: Vec::new(),
        }
    }

    /// Returns `true` if this track has no formatted sectors.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sectors.is_empty()
    }

    /// Number of sectors on this track.
    #[inline]
    pub fn len(&self) -> usize {
        self.sectors.len()
    }

    /// Finds the first sector matching `(c, h, r, n)` starting at `start_index` (wrapping around),
    /// optionally filtering by recording density (`Some(true)` = MFM, `Some(false)` = FM,
    /// `None` = any density).
    pub fn find_sector_from(
        &self,
        c: u8,
        h: u8,
        r: u8,
        n: u8,
        mfm: Option<bool>,
        start_index: usize,
    ) -> Option<(usize, &D88Sector)> {
        let count = self.sectors.len();
        if count == 0 {
            return None;
        }
        let base = start_index % count;
        for step in 0..count {
            let idx = (base + step) % count;
            let sec = &self.sectors[idx];
            if sec.c == c
                && sec.h == h
                && sec.r == r
                && sec.n == n
                && mfm.is_none_or(|want_mfm| sec.is_mfm() == want_mfm)
            {
                return Some((idx, sec));
            }
        }
        None
    }

    /// Finds the next formatted sector matching `mfm` density starting from `*rotational_index`,
    /// advancing `*rotational_index` past the returned sector for `Read ID` rotational cycling.
    pub fn next_sector_id(
        &self,
        rotational_index: &mut usize,
        mfm: Option<bool>,
    ) -> Option<(usize, &D88Sector)> {
        let count = self.sectors.len();
        if count == 0 {
            return None;
        }
        let base = *rotational_index % count;
        for step in 0..count {
            let idx = (base + step) % count;
            let sec = &self.sectors[idx];
            if mfm.is_none_or(|want_mfm| sec.is_mfm() == want_mfm) {
                *rotational_index = (idx + 1) % count;
                return Some((idx, sec));
            }
        }
        None
    }

    /// Returns `true` if at least one sector on this track matches the requested density.
    pub fn has_density(&self, mfm: bool) -> bool {
        self.sectors.iter().any(|s| s.is_mfm() == mfm)
    }

    /// Serialized byte length of this track (0 if empty).
    pub fn serialized_size(&self) -> usize {
        self.sectors
            .iter()
            .map(|s| D88_SECTOR_HEADER_SIZE + s.data.len())
            .sum()
    }
}

/// One individual floppy disk inside a `.d88` / `.d77` container archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct D88Disk {
    name: [u8; D88_NAME_LEN],
    reserved: [u8; 9],
    write_protected: bool,
    media_type: D88MediaType,
    tracks: Vec<D88Track>,
}

impl D88Disk {
    /// Computes the standard `.d88` track table index for `(cylinder, head)`.
    #[inline]
    pub const fn track_index(cylinder: u8, head: u8) -> usize {
        (cylinder as usize) * 2 + ((head & 0x01) as usize)
    }

    /// Creates a blank unformatted `.d88` disk with 164 empty tracks.
    pub fn new_unformatted(media_type: D88MediaType, name: &str) -> Self {
        let mut disk = Self {
            name: [0u8; D88_NAME_LEN],
            reserved: [0u8; 9],
            write_protected: false,
            media_type,
            tracks: vec![D88Track::new(); D88_MAX_TRACKS],
        };
        disk.set_name(name);
        disk
    }

    /// Creates a standard blank formatted `.d88` disk using [`D88MediaType::default_format_params`]
    /// and standard IBM/NEC filler byte `0xE5`.
    pub fn new_blank(media_type: D88MediaType, name: &str) -> Self {
        let (cylinders, _sides, sectors_per_track, n) = media_type.default_format_params();
        Self::new_blank_with_format(media_type, name, cylinders, sectors_per_track, n, 0xE5)
    }

    /// Creates a blank formatted 2HD 15-sector (`77 × 2 × 15 × 512` = 1.2 MiB) `.d88` disk.
    pub fn new_blank_2hd_15sec(name: &str) -> Self {
        Self::new_blank_with_format(D88MediaType::TwoHd, name, 77, 15, 2, 0xE5)
    }

    /// Creates a blank formatted `.d88` disk with explicit `(cylinders, sectors_per_track, n, filler)`.
    pub fn new_blank_with_format(
        media_type: D88MediaType,
        name: &str,
        cylinders: u8,
        sectors_per_track: u8,
        n: u8,
        filler: u8,
    ) -> Self {
        let mut disk = Self::new_unformatted(media_type, name);
        let sides = media_type.sides();
        let max_cyls = cylinders.min((D88_MAX_TRACKS / 2) as u8);
        for cyl in 0..max_cyls {
            for head in 0..sides {
                let tidx = Self::track_index(cyl, head);
                let mut sectors = Vec::with_capacity(usize::from(sectors_per_track));
                for r in 1..=sectors_per_track {
                    sectors.push(D88Sector::new_formatted(
                        cyl,
                        head,
                        r,
                        n,
                        D88_DENSITY_MFM,
                        filler,
                    ));
                }
                disk.tracks[tidx].sectors = sectors;
            }
        }
        disk
    }

    /// Parses one single `.d88` disk starting at `bytes[0]`, returning `(disk, consumed_bytes)`.
    pub fn parse_one(bytes: &[u8]) -> Result<(Self, usize), D88Error> {
        if bytes.len() < D88_LEGACY_HEADER_SIZE {
            return Err(D88Error::TruncatedHeader {
                actual: bytes.len(),
                expected: D88_HEADER_SIZE,
            });
        }

        let mut name = [0u8; D88_NAME_LEN];
        name.copy_from_slice(&bytes[0x00..0x11]);

        let mut reserved = [0u8; 9];
        reserved.copy_from_slice(&bytes[0x11..0x1A]);

        let write_protected = bytes[0x1A] != 0;
        let media_type =
            D88MediaType::from_byte(bytes[0x1B]).ok_or(D88Error::InvalidMediaType(bytes[0x1B]))?;

        let declared_size =
            u32::from_le_bytes([bytes[0x1C], bytes[0x1D], bytes[0x1E], bytes[0x1F]]);
        let disk_size = declared_size as usize;
        if disk_size < D88_LEGACY_HEADER_SIZE || disk_size > bytes.len() {
            return Err(D88Error::InvalidDiskSize {
                declared: declared_size,
                available: bytes.len(),
            });
        }

        // Determine whether this disk uses the standard 164-track (688 B) header or legacy
        // 160-track (672 B) header by inspecting the smallest non-zero track offset in 0..160.
        let mut min_nonzero_offset = disk_size;
        for t in 0..D88_LEGACY_MAX_TRACKS {
            let off_pos = 0x20 + t * 4;
            let off = u32::from_le_bytes([
                bytes[off_pos],
                bytes[off_pos + 1],
                bytes[off_pos + 2],
                bytes[off_pos + 3],
            ]) as usize;
            if off != 0 && off < min_nonzero_offset {
                min_nonzero_offset = off;
            }
        }

        let (header_size, table_entries) =
            if disk_size < D88_HEADER_SIZE || min_nonzero_offset == D88_LEGACY_HEADER_SIZE {
                (D88_LEGACY_HEADER_SIZE, D88_LEGACY_MAX_TRACKS)
            } else {
                (D88_HEADER_SIZE, D88_MAX_TRACKS)
            };

        let mut track_offsets = [0usize; D88_MAX_TRACKS];
        let mut valid_track_count = 0usize;
        let mut saw_trailing_oob = false;
        for (t, slot) in track_offsets.iter_mut().enumerate().take(table_entries) {
            let off_pos = 0x20 + t * 4;
            let off = u32::from_le_bytes([
                bytes[off_pos],
                bytes[off_pos + 1],
                bytes[off_pos + 2],
                bytes[off_pos + 3],
            ]);
            let off_usize = off as usize;
            if off_usize == 0 {
                *slot = 0;
            } else if off_usize < header_size {
                return Err(D88Error::InvalidTrackOffset {
                    track: t,
                    offset: off,
                    disk_size,
                });
            } else if off_usize >= disk_size {
                // Legacy 2D `.d88` imagers sometimes left extrapolated offsets `>= disk_size`
                // in unused trailing track slots (e.g. 80..159 on a 40-cylinder 2D disk).
                // Treat those unused trailing slots as empty once valid tracks exist.
                if valid_track_count > 0 {
                    saw_trailing_oob = true;
                    *slot = 0;
                } else {
                    return Err(D88Error::InvalidTrackOffset {
                        track: t,
                        offset: off,
                        disk_size,
                    });
                }
            } else {
                if saw_trailing_oob {
                    return Err(D88Error::InvalidTrackOffset {
                        track: t,
                        offset: off,
                        disk_size,
                    });
                }
                valid_track_count += 1;
                *slot = off_usize;
            }
        }

        let disk_slice = &bytes[..disk_size];
        let mut tracks = vec![D88Track::new(); D88_MAX_TRACKS];

        for t in 0..table_entries {
            let start = track_offsets[t];
            if start == 0 {
                continue;
            }

            // Compute upper bound as the smallest track offset strictly greater than `start`.
            let mut end = disk_size;
            for &other in &track_offsets[..table_entries] {
                if other > start && other < end {
                    end = other;
                }
            }

            if start + D88_SECTOR_HEADER_SIZE > end {
                return Err(D88Error::TruncatedSector {
                    track: t,
                    sector: 0,
                });
            }

            let sector_count = usize::from(u16::from_le_bytes([
                disk_slice[start + 4],
                disk_slice[start + 5],
            ]));
            let mut sectors = Vec::with_capacity(sector_count);
            let mut pos = start;

            for s_idx in 0..sector_count {
                if pos + D88_SECTOR_HEADER_SIZE > end {
                    return Err(D88Error::TruncatedSector {
                        track: t,
                        sector: s_idx,
                    });
                }
                let hdr = &disk_slice[pos..pos + D88_SECTOR_HEADER_SIZE];
                let c = hdr[0];
                let h = hdr[1];
                let r = hdr[2];
                let n = hdr[3];
                let density = hdr[6];
                let deleted = hdr[7] != 0;
                let status = hdr[8];
                let mut sec_reserved = [0u8; 5];
                sec_reserved.copy_from_slice(&hdr[9..14]);
                let data_len = usize::from(u16::from_le_bytes([hdr[14], hdr[15]]));

                let data_start = pos + D88_SECTOR_HEADER_SIZE;
                let data_end = data_start + data_len;
                if data_end > end {
                    return Err(D88Error::TruncatedSector {
                        track: t,
                        sector: s_idx,
                    });
                }

                let data = disk_slice[data_start..data_end].to_vec();
                sectors.push(D88Sector {
                    c,
                    h,
                    r,
                    n,
                    density,
                    deleted,
                    status,
                    reserved: sec_reserved,
                    data,
                });
                pos = data_end;
            }

            tracks[t].sectors = sectors;
        }

        Ok((
            Self {
                name,
                reserved,
                write_protected,
                media_type,
                tracks,
            },
            disk_size,
        ))
    }

    /// Raw 17-byte disk name buffer (`$00..=$10`).
    #[inline]
    pub const fn name_bytes(&self) -> &[u8; D88_NAME_LEN] {
        &self.name
    }

    /// Disk name decoded as UTF-8 up to the first NUL byte (returns `""` if non-UTF-8).
    pub fn name_str(&self) -> &str {
        let len = self
            .name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(D88_NAME_LEN);
        core::str::from_utf8(&self.name[..len]).unwrap_or("")
    }

    /// Sets the 17-byte disk name (truncating to 17 bytes and zero-padding the remainder).
    pub fn set_name(&mut self, name: &str) {
        self.name = [0u8; D88_NAME_LEN];
        let src = name.as_bytes();
        let copy_len = src.len().min(D88_NAME_LEN);
        self.name[..copy_len].copy_from_slice(&src[..copy_len]);
    }

    /// Returns `true` if the `.d88` write-protect flag (`$1A`) is set.
    #[inline]
    pub const fn is_write_protected(&self) -> bool {
        self.write_protected
    }

    /// Sets or clears the `.d88` write-protect flag (`$1A`).
    #[inline]
    pub fn set_write_protected(&mut self, protect: bool) {
        self.write_protected = protect;
    }

    /// Returns this disk's [`D88MediaType`] (`$1B`).
    #[inline]
    pub const fn media_type(&self) -> D88MediaType {
        self.media_type
    }

    /// Borrows all 164 tracks.
    #[inline]
    pub fn tracks(&self) -> &[D88Track] {
        &self.tracks
    }

    /// Borrows track `track_index` (`0..D88_MAX_TRACKS`).
    #[inline]
    pub fn track(&self, track_index: usize) -> Option<&D88Track> {
        self.tracks.get(track_index)
    }

    /// Mutably borrows track `track_index` (`0..D88_MAX_TRACKS`).
    #[inline]
    pub fn track_mut(&mut self, track_index: usize) -> Option<&mut D88Track> {
        self.tracks.get_mut(track_index)
    }

    /// Finds the first sector matching `(c, h, r, n)` on `track_index`.
    #[inline]
    pub fn find_sector(
        &self,
        track_index: usize,
        c: u8,
        h: u8,
        r: u8,
        n: u8,
    ) -> Option<(usize, &D88Sector)> {
        self.tracks
            .get(track_index)?
            .find_sector_from(c, h, r, n, None, 0)
    }

    /// Finds a sector matching `(c, h, r, n)` with optional density filter and rotational start.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn find_sector_from(
        &self,
        track_index: usize,
        c: u8,
        h: u8,
        r: u8,
        n: u8,
        mfm: Option<bool>,
        start_index: usize,
    ) -> Option<(usize, &D88Sector)> {
        self.tracks
            .get(track_index)?
            .find_sector_from(c, h, r, n, mfm, start_index)
    }

    /// Returns a sector by physical rotational index on `track_index`.
    #[inline]
    pub fn sector_by_index(&self, track_index: usize, sector_index: usize) -> Option<&D88Sector> {
        self.tracks.get(track_index)?.sectors.get(sector_index)
    }

    /// Returns the next sector ID on `track_index` matching `mfm`, advancing `*rotational_index`.
    #[inline]
    pub fn next_sector_id(
        &self,
        track_index: usize,
        rotational_index: &mut usize,
        mfm: Option<bool>,
    ) -> Option<(usize, &D88Sector)> {
        self.tracks
            .get(track_index)?
            .next_sector_id(rotational_index, mfm)
    }

    /// Overwrites sector data matching `(track_index, c, h, r, n)` (respecting write protection).
    ///
    /// Returns the matched sector index on success.
    #[allow(clippy::too_many_arguments)]
    pub fn write_sector_data(
        &mut self,
        track_index: usize,
        c: u8,
        h: u8,
        r: u8,
        n: u8,
        data: &[u8],
        deleted: bool,
    ) -> Result<usize, D88Error> {
        if self.write_protected {
            return Err(D88Error::WriteProtected);
        }
        if data.len() > usize::from(u16::MAX) {
            return Err(D88Error::LimitExceeded);
        }
        let track = self
            .tracks
            .get_mut(track_index)
            .ok_or(D88Error::InvalidTrackIndex(track_index))?;
        let Some((idx, _)) = track.find_sector_from(c, h, r, n, None, 0) else {
            return Err(D88Error::SectorNotFound);
        };
        Self::overwrite_sector(&mut track.sectors[idx], data, deleted);
        Ok(idx)
    }

    /// Overwrites a sector directly by `(track_index, sector_index)` (zero heap allocation when
    /// `data.len() == sector.data.len()`).
    pub fn write_sector_by_index(
        &mut self,
        track_index: usize,
        sector_index: usize,
        data: &[u8],
        deleted: bool,
    ) -> Result<(), D88Error> {
        if self.write_protected {
            return Err(D88Error::WriteProtected);
        }
        if data.len() > usize::from(u16::MAX) {
            return Err(D88Error::LimitExceeded);
        }
        let track = self
            .tracks
            .get_mut(track_index)
            .ok_or(D88Error::InvalidTrackIndex(track_index))?;
        let sec = track
            .sectors
            .get_mut(sector_index)
            .ok_or(D88Error::SectorNotFound)?;
        Self::overwrite_sector(sec, data, deleted);
        Ok(())
    }

    #[inline]
    fn overwrite_sector(sec: &mut D88Sector, data: &[u8], deleted: bool) {
        if sec.data.len() == data.len() {
            sec.data.copy_from_slice(data);
        } else {
            sec.data.clear();
            sec.data.extend_from_slice(data);
        }
        sec.deleted = deleted;
        sec.status = if deleted {
            sector_status::DELETED_DAM
        } else {
            sector_status::OK
        };
    }

    /// Replaces all sectors on `track_index` with `sectors` (respecting write protection).
    pub fn format_track(
        &mut self,
        track_index: usize,
        sectors: Vec<D88Sector>,
    ) -> Result<(), D88Error> {
        if self.write_protected {
            return Err(D88Error::WriteProtected);
        }
        if sectors.len() > usize::from(u16::MAX)
            || sectors.iter().any(|s| s.data.len() > usize::from(u16::MAX))
        {
            return Err(D88Error::LimitExceeded);
        }
        let track = self
            .tracks
            .get_mut(track_index)
            .ok_or(D88Error::InvalidTrackIndex(track_index))?;
        track.sectors = sectors;
        Ok(())
    }

    /// Formats `track_index` from a list of `(C, H, R, N)` tuples, density byte, and filler byte.
    pub fn format_track_from_ids(
        &mut self,
        track_index: usize,
        ids: &[(u8, u8, u8, u8)],
        density: u8,
        filler: u8,
    ) -> Result<(), D88Error> {
        if self.write_protected {
            return Err(D88Error::WriteProtected);
        }
        if ids.len() > usize::from(u16::MAX) {
            return Err(D88Error::LimitExceeded);
        }
        if track_index >= self.tracks.len() {
            return Err(D88Error::InvalidTrackIndex(track_index));
        }
        let mut sectors = Vec::with_capacity(ids.len());
        for &(c, h, r, n) in ids {
            sectors.push(D88Sector::new_formatted(c, h, r, n, density, filler));
        }
        self.tracks[track_index].sectors = sectors;
        Ok(())
    }

    /// Exact byte length of this disk when serialized to `.d88` format.
    pub fn serialized_size(&self) -> usize {
        let track_bytes: usize = self.tracks.iter().map(D88Track::serialized_size).sum();
        D88_HEADER_SIZE + track_bytes
    }

    /// Appends the serialized `.d88` binary representation of this disk to `out`.
    pub fn write_to_vec(&self, out: &mut Vec<u8>) {
        let total_size = self.serialized_size();
        out.reserve(total_size);

        // 1. 17-byte disk name + 9-byte reserved.
        out.extend_from_slice(&self.name);
        out.extend_from_slice(&self.reserved);

        // 2. Write-protect ($1A), media type ($1B), total disk size ($1C..=$1F).
        out.push(if self.write_protected {
            D88_WRITE_PROTECT_FLAG
        } else {
            0x00
        });
        out.push(self.media_type.to_byte());
        out.extend_from_slice(&(total_size as u32).to_le_bytes());

        // 3. 164-entry 32-bit LE track offset table ($20..=$2AF).
        let mut cursor = D88_HEADER_SIZE as u32;
        for track in self.tracks.iter().take(D88_MAX_TRACKS) {
            if track.sectors.is_empty() {
                out.extend_from_slice(&0u32.to_le_bytes());
            } else {
                out.extend_from_slice(&cursor.to_le_bytes());
                cursor = cursor.wrapping_add(track.serialized_size() as u32);
            }
        }
        // Pad if fewer than D88_MAX_TRACKS tracks ever existed.
        for _ in self.tracks.len()..D88_MAX_TRACKS {
            out.extend_from_slice(&0u32.to_le_bytes());
        }

        // 4. Track & sector payloads.
        for track in self.tracks.iter().take(D88_MAX_TRACKS) {
            if track.sectors.is_empty() {
                continue;
            }
            let sec_count = (track.sectors.len() as u16).to_le_bytes();
            for sec in &track.sectors {
                let data_len = (sec.data.len() as u16).to_le_bytes();
                out.push(sec.c);
                out.push(sec.h);
                out.push(sec.r);
                out.push(sec.n);
                out.extend_from_slice(&sec_count);
                out.push(sec.density);
                out.push(if sec.deleted {
                    D88_DELETED_DAM_FLAG
                } else {
                    0x00
                });
                out.push(sec.status);
                out.extend_from_slice(&sec.reserved);
                out.extend_from_slice(&data_len);
                out.extend_from_slice(&sec.data);
            }
        }
    }

    /// Serializes this single disk into a `.d88` byte vector.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.serialized_size());
        self.write_to_vec(&mut out);
        out
    }
}

/// Writable `.d88` / `.d77` floppy disk container supporting single- and multi-disk archives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct D88Image {
    disks: Vec<D88Disk>,
    selected: usize,
    dirty: bool,
}

impl D88Image {
    /// Creates a blank formatted single-disk `.d88` image using standard defaults for `media_type`:
    /// - [`D88MediaType::TwoD`]: 40×2×16×256 = 320 KiB (PC-8801 standard)
    /// - [`D88MediaType::TwoDd`]: 80×2×16×256 = 640 KiB
    /// - [`D88MediaType::TwoHd`]: 77×2×8×1024 = 1.2 MiB (X68000 / PC-9801 standard)
    /// - [`D88MediaType::OneD`]: 40×1×16×256 = 160 KiB
    /// - [`D88MediaType::OneDd`]: 80×1×16×256 = 320 KiB
    pub fn new_blank(media_type: D88MediaType, name: &str) -> Self {
        Self {
            disks: vec![D88Disk::new_blank(media_type, name)],
            selected: 0,
            dirty: false,
        }
    }

    /// Creates a blank formatted 2HD 15-sector (`77 × 2 × 15 × 512` = 1.2 MiB) `.d88` image.
    pub fn new_blank_2hd_15sec(name: &str) -> Self {
        Self {
            disks: vec![D88Disk::new_blank_2hd_15sec(name)],
            selected: 0,
            dirty: false,
        }
    }

    /// Creates a blank formatted `.d88` image with explicit `(cylinders, sectors_per_track, n, filler)`.
    pub fn new_blank_with_format(
        media_type: D88MediaType,
        name: &str,
        cylinders: u8,
        sectors_per_track: u8,
        n: u8,
        filler: u8,
    ) -> Self {
        Self {
            disks: vec![D88Disk::new_blank_with_format(
                media_type,
                name,
                cylinders,
                sectors_per_track,
                n,
                filler,
            )],
            selected: 0,
            dirty: false,
        }
    }

    /// Wraps one or more [`D88Disk`] instances as a multi-disk `.d88` archive.
    pub fn from_disks(disks: Vec<D88Disk>) -> Result<Self, D88Error> {
        if disks.is_empty() {
            return Err(D88Error::EmptyArchive);
        }
        Ok(Self {
            disks,
            selected: 0,
            dirty: false,
        })
    }

    /// Heuristic + structural probe returning `true` when `bytes` is a valid `.d88` / `.d77`
    /// container (single- or multi-disk), without false-positiving on raw `.dsk`/`.xdf` images.
    pub fn looks_like_d88(bytes: &[u8]) -> bool {
        if bytes.len() < D88_LEGACY_HEADER_SIZE {
            return false;
        }
        let mut offset = 0usize;
        let mut disk_count = 0usize;
        while offset < bytes.len() {
            let rem = &bytes[offset..];
            if disk_count > 0 && rem.iter().all(|&b| b == 0) {
                break;
            }
            if rem.len() < D88_LEGACY_HEADER_SIZE {
                return false;
            }
            // Write-protect flag is 0x00 or 0x10; media type must be a defined D88MediaType.
            let wp = rem[0x1A];
            if wp != 0x00 && wp != D88_WRITE_PROTECT_FLAG {
                return false;
            }
            if D88MediaType::from_byte(rem[0x1B]).is_none() {
                return false;
            }
            let declared_size = u32::from_le_bytes([rem[0x1C], rem[0x1D], rem[0x1E], rem[0x1F]]);
            let disk_size = declared_size as usize;
            if disk_size < D88_LEGACY_HEADER_SIZE || disk_size > rem.len() {
                return false;
            }

            // Validate track offsets against header/disk bounds.
            let mut min_nonzero = disk_size;
            for t in 0..D88_LEGACY_MAX_TRACKS {
                let p = 0x20 + t * 4;
                let off = u32::from_le_bytes([rem[p], rem[p + 1], rem[p + 2], rem[p + 3]]) as usize;
                if off != 0 && off < min_nonzero {
                    min_nonzero = off;
                }
            }
            let (hdr_sz, entries) =
                if disk_size < D88_HEADER_SIZE || min_nonzero == D88_LEGACY_HEADER_SIZE {
                    (D88_LEGACY_HEADER_SIZE, D88_LEGACY_MAX_TRACKS)
                } else {
                    (D88_HEADER_SIZE, D88_MAX_TRACKS)
                };

            let mut first_track_off = None;
            let mut saw_trailing_oob = false;
            for t in 0..entries {
                let p = 0x20 + t * 4;
                let off = u32::from_le_bytes([rem[p], rem[p + 1], rem[p + 2], rem[p + 3]]) as usize;
                if off != 0 {
                    if off < hdr_sz {
                        return false;
                    }
                    if off >= disk_size {
                        if first_track_off.is_some() {
                            saw_trailing_oob = true;
                            continue;
                        }
                        return false;
                    }
                    if saw_trailing_oob {
                        return false;
                    }
                    if first_track_off.is_none() {
                        first_track_off = Some(off);
                    }
                }
            }

            // If at least one track is formatted, verify the first sector header fits inside disk.
            if let Some(off) = first_track_off {
                if off + D88_SECTOR_HEADER_SIZE > disk_size {
                    return false;
                }
                let data_len = usize::from(u16::from_le_bytes([rem[off + 14], rem[off + 15]]));
                if off + D88_SECTOR_HEADER_SIZE + data_len > disk_size {
                    return false;
                }
            } else {
                // Unformatted disk: reserved bytes $11..$19 must be zero and disk_size == hdr_sz.
                if rem[0x11..0x1A].iter().any(|&b| b != 0) || disk_size != hdr_sz {
                    return false;
                }
            }

            offset += disk_size;
            disk_count += 1;
        }
        disk_count > 0
    }

    /// Parses a complete `.d88` / `.d77` binary archive (single or concatenated multi-disk).
    pub fn parse(bytes: &[u8]) -> Result<Self, D88Error> {
        if bytes.len() < D88_LEGACY_HEADER_SIZE {
            return Err(D88Error::TruncatedHeader {
                actual: bytes.len(),
                expected: D88_HEADER_SIZE,
            });
        }
        let mut disks = Vec::new();
        let mut offset = 0usize;
        while offset < bytes.len() {
            let rem = &bytes[offset..];
            // Ignore trailing NUL padding left when a shrunk .d88 is flushed to fixed storage.
            if !disks.is_empty() && rem.iter().all(|&b| b == 0) {
                break;
            }
            let (disk, consumed) = D88Disk::parse_one(rem)?;
            disks.push(disk);
            offset += consumed;
        }
        if disks.is_empty() {
            return Err(D88Error::EmptyArchive);
        }
        Ok(Self {
            disks,
            selected: 0,
            dirty: false,
        })
    }

    /// Loads and parses a `.d88` archive from a [`BlockStorage`] backend.
    pub fn from_storage(storage: &mut dyn BlockStorage) -> Result<Self, D88Error> {
        let bytes = storage.read_all()?;
        Self::parse(&bytes)
    }

    /// Total number of disks contained in this `.d88` archive (`>= 1`).
    #[inline]
    pub fn disk_count(&self) -> usize {
        self.disks.len()
    }

    /// Currently active disk index (`0..self.disk_count()`).
    #[inline]
    pub const fn selected_disk_index(&self) -> usize {
        self.selected
    }

    /// Selects the active disk inside a multi-disk `.d88` archive.
    pub fn select_disk(&mut self, idx: usize) -> Result<(), D88Error> {
        if idx >= self.disks.len() {
            return Err(D88Error::InvalidDiskIndex {
                index: idx,
                count: self.disks.len(),
            });
        }
        self.selected = idx;
        Ok(())
    }

    /// Borrows the currently selected [`D88Disk`].
    #[inline]
    pub fn active_disk(&self) -> &D88Disk {
        &self.disks[self.selected]
    }

    /// Mutably borrows the currently selected [`D88Disk`].
    #[inline]
    pub fn active_disk_mut(&mut self) -> &mut D88Disk {
        &mut self.disks[self.selected]
    }

    /// Borrows disk `idx` in the archive, if in range.
    #[inline]
    pub fn disk(&self, idx: usize) -> Option<&D88Disk> {
        self.disks.get(idx)
    }

    /// Mutably borrows disk `idx` in the archive, if in range.
    #[inline]
    pub fn disk_mut(&mut self, idx: usize) -> Option<&mut D88Disk> {
        self.disks.get_mut(idx)
    }

    /// Name of the currently selected disk.
    #[inline]
    pub fn name_str(&self) -> &str {
        self.active_disk().name_str()
    }

    /// Media type of the currently selected disk.
    #[inline]
    pub fn media_type(&self) -> D88MediaType {
        self.active_disk().media_type()
    }

    /// Returns `true` if the currently selected disk is write-protected.
    #[inline]
    pub fn is_write_protected(&self) -> bool {
        self.active_disk().is_write_protected()
    }

    /// Updates the write-protect flag on the currently selected disk and marks the image dirty.
    pub fn set_write_protected(&mut self, protect: bool) {
        let disk = self.active_disk_mut();
        if disk.is_write_protected() != protect {
            disk.set_write_protected(protect);
            self.dirty = true;
        }
    }

    /// Finds the first sector matching `(track_index, c, h, r, n)` on the currently selected disk.
    #[inline]
    pub fn find_sector(
        &self,
        track_index: usize,
        c: u8,
        h: u8,
        r: u8,
        n: u8,
    ) -> Option<(usize, &D88Sector)> {
        self.active_disk().find_sector(track_index, c, h, r, n)
    }

    /// Finds a sector matching `(track_index, c, h, r, n)` with optional density and rotational start.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn find_sector_from(
        &self,
        track_index: usize,
        c: u8,
        h: u8,
        r: u8,
        n: u8,
        mfm: Option<bool>,
        start_index: usize,
    ) -> Option<(usize, &D88Sector)> {
        self.active_disk()
            .find_sector_from(track_index, c, h, r, n, mfm, start_index)
    }

    /// Returns a sector by physical rotational index on the currently selected disk.
    #[inline]
    pub fn sector_by_index(&self, track_index: usize, sector_index: usize) -> Option<&D88Sector> {
        self.active_disk()
            .sector_by_index(track_index, sector_index)
    }

    /// Returns the next sector ID on `track_index`, advancing `*rotational_index`.
    #[inline]
    pub fn next_sector_id(
        &self,
        track_index: usize,
        rotational_index: &mut usize,
        mfm: Option<bool>,
    ) -> Option<(usize, &D88Sector)> {
        self.active_disk()
            .next_sector_id(track_index, rotational_index, mfm)
    }

    /// Writes sector payload matching `(track_index, c, h, r, n)` on the selected disk and marks
    /// the image dirty.
    #[allow(clippy::too_many_arguments)]
    pub fn write_sector_data(
        &mut self,
        track_index: usize,
        c: u8,
        h: u8,
        r: u8,
        n: u8,
        data: &[u8],
        deleted: bool,
    ) -> Result<usize, D88Error> {
        let idx =
            self.active_disk_mut()
                .write_sector_data(track_index, c, h, r, n, data, deleted)?;
        self.dirty = true;
        Ok(idx)
    }

    /// Writes sector payload directly by `(track_index, sector_index)` on the selected disk and
    /// marks the image dirty.
    pub fn write_sector_by_index(
        &mut self,
        track_index: usize,
        sector_index: usize,
        data: &[u8],
        deleted: bool,
    ) -> Result<(), D88Error> {
        self.active_disk_mut()
            .write_sector_by_index(track_index, sector_index, data, deleted)?;
        self.dirty = true;
        Ok(())
    }

    /// Replaces all sectors on `track_index` of the selected disk and marks the image dirty.
    pub fn format_track(
        &mut self,
        track_index: usize,
        sectors: Vec<D88Sector>,
    ) -> Result<(), D88Error> {
        self.active_disk_mut().format_track(track_index, sectors)?;
        self.dirty = true;
        Ok(())
    }

    /// Formats `track_index` on the selected disk from `(C, H, R, N)` IDs and marks the image dirty.
    pub fn format_track_from_ids(
        &mut self,
        track_index: usize,
        ids: &[(u8, u8, u8, u8)],
        density: u8,
        filler: u8,
    ) -> Result<(), D88Error> {
        self.active_disk_mut()
            .format_track_from_ids(track_index, ids, density, filler)?;
        self.dirty = true;
        Ok(())
    }

    /// Returns `true` if any disk in this archive has unflushed mutations.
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

    /// Exact total serialized byte length across all disks in this archive.
    pub fn serialized_size(&self) -> usize {
        self.disks.iter().map(D88Disk::serialized_size).sum()
    }

    /// Serializes the entire `.d88` archive (all concatenated disks) into an exact binary buffer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.serialized_size());
        for disk in &self.disks {
            disk.write_to_vec(&mut out);
        }
        out
    }

    /// Serializes and writes the `.d88` archive back to `storage`, flushing and clearing `dirty`.
    ///
    /// If the serialized archive is smaller than a fixed-capacity `storage`, trailing bytes are
    /// zero-filled so stale bytes cannot be misread as an extra concatenated disk on reload.
    pub fn flush_to_storage(&mut self, storage: &mut dyn BlockStorage) -> Result<(), D88Error> {
        if !self.dirty && !storage.is_dirty() {
            return Ok(());
        }
        if !storage.is_writable() {
            return Err(D88Error::Storage(StorageError::ReadOnly));
        }

        let bytes = self.to_bytes();
        write_all_at(storage, 0, &bytes)?;

        let capacity = storage.len();
        let written = bytes.len() as u64;
        if written < capacity {
            let zero_chunk = [0u8; 512];
            let mut pos = written;
            while pos < capacity {
                let rem = (capacity - pos).min(zero_chunk.len() as u64) as usize;
                write_all_at(storage, pos, &zero_chunk[..rem])?;
                pos += rem as u64;
            }
        }

        storage.flush()?;
        self.dirty = false;
        Ok(())
    }
}

/// Writes all bytes of `data` to `storage` starting at `offset`, handling partial writes cleanly.
fn write_all_at(
    storage: &mut dyn BlockStorage,
    offset: u64,
    data: &[u8],
) -> Result<(), StorageError> {
    let total = storage.len();
    let mut done = 0usize;
    while done < data.len() {
        let n = storage.write_at(offset + (done as u64), &data[done..])?;
        if n == 0 {
            return Err(StorageError::OutOfBounds {
                offset: offset + (done as u64),
                len: data.len() - done,
                capacity: total,
            });
        }
        done += n;
    }
    Ok(())
}

impl From<D88Error> for DiskError {
    fn from(value: D88Error) -> Self {
        match value {
            D88Error::WriteProtected => DiskError::WriteProtected,
            D88Error::SectorNotFound => DiskError::SectorNotFound {
                cylinder: 0,
                head: 0,
                sector: 0,
            },
            D88Error::Storage(e) => DiskError::Storage(e),
            D88Error::TruncatedHeader { actual, .. } => DiskError::InvalidImageSize(actual as u64),
            _ => DiskError::InvalidImageSize(0),
        }
    }
}

impl FloppyDisk for D88Image {
    fn geometry(&self) -> DiskGeometry {
        let media = self.media_type();
        let (cyls, sides, def_spt, def_n) = media.default_format_params();
        if let Some(track0) = self.active_disk().track(0) {
            if let Some(first) = track0.sectors.first() {
                let spt = track0.sectors.len().clamp(1, 36) as u8;
                let sec_size = DiskGeometry::sector_size_from_code(first.n).unwrap_or(512);
                return DiskGeometry {
                    tracks: cyls,
                    sides,
                    sectors_per_track: spt,
                    sector_size: sec_size,
                };
            }
        }
        DiskGeometry {
            tracks: cyls,
            sides,
            sectors_per_track: def_spt,
            sector_size: DiskGeometry::sector_size_from_code(def_n).unwrap_or(512),
        }
    }

    #[inline]
    fn is_write_protected(&self) -> bool {
        D88Image::is_write_protected(self)
    }

    #[inline]
    fn set_write_protected(&mut self, protect: bool) {
        D88Image::set_write_protected(self, protect);
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        D88Image::is_dirty(self)
    }

    #[inline]
    fn mark_clean(&mut self) {
        D88Image::mark_clean(self);
    }

    fn read_sector(
        &self,
        cylinder: u8,
        head: u8,
        sector: u8,
        out: &mut [u8],
    ) -> Result<usize, DiskError> {
        let tidx = D88Disk::track_index(cylinder, head);
        let n = self.geometry().sector_size_code();
        let (_, sec) =
            self.find_sector(tidx, cylinder, head, sector, n)
                .ok_or(DiskError::SectorNotFound {
                    cylinder,
                    head,
                    sector,
                })?;
        if out.len() < sec.data.len() {
            return Err(DiskError::InvalidSectorLength {
                actual: out.len(),
                expected: sec.data.len(),
            });
        }
        out[..sec.data.len()].copy_from_slice(&sec.data);
        Ok(sec.data.len())
    }

    fn write_sector(
        &mut self,
        cylinder: u8,
        head: u8,
        sector: u8,
        data: &[u8],
    ) -> Result<(), DiskError> {
        let tidx = D88Disk::track_index(cylinder, head);
        let n = self.geometry().sector_size_code();
        self.write_sector_data(tidx, cylinder, head, sector, n, data, false)
            .map(|_| ())
            .map_err(|e| match e {
                D88Error::SectorNotFound => DiskError::SectorNotFound {
                    cylinder,
                    head,
                    sector,
                },
                other => other.into(),
            })
    }

    fn format_track(&mut self, cylinder: u8, head: u8, filler: u8) -> Result<(), DiskError> {
        let tidx = D88Disk::track_index(cylinder, head);
        let geom = self.geometry();
        let n = geom.sector_size_code();
        let mut ids = Vec::with_capacity(usize::from(geom.sectors_per_track));
        for r in 1..=geom.sectors_per_track {
            ids.push((cylinder, head, r, n));
        }
        self.format_track_from_ids(tidx, &ids, D88_DENSITY_MFM, filler)
            .map_err(Into::into)
    }

    fn to_bytes(&self) -> Vec<u8> {
        D88Image::to_bytes(self)
    }

    fn flush_to_storage(&mut self, storage: &mut dyn BlockStorage) -> Result<(), DiskError> {
        D88Image::flush_to_storage(self, storage).map_err(Into::into)
    }
}
