// SPDX-License-Identifier: MIT
//! Raw MSX `.dsk` disk geometry detection, BPB parsing, and dual floppy drive management.
//!
//! Supports 720 KiB double-sided 80-track 9-sector, 360 KiB single-sided 80-track (1DD)
//! and double-sided 40-track (2D), plus other standard FAT12/MSX-DOS raw disk geometries
//! backed synchronously by `Box<dyn wasmulator_core_api::BlockStorage>`.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, StorageError};

/// Number of supported physical floppy drives (Drive A = 0, Drive B = 1).
pub const MAX_DRIVES: usize = 2;

/// Maximum supported sector size in bytes (`N = 3` -> 1024 bytes).
pub const MAX_SECTOR_SIZE: usize = 1024;

/// Standard MSX `.dsk` sector size in bytes (`N = 2` -> 512 bytes).
pub const STANDARD_SECTOR_SIZE: u16 = 512;

/// Maximum physical track number supported by stepper mechanics (`0..=85`).
pub const MAX_PHYSICAL_TRACK: u8 = 85;

/// Capacity of the fixed-size deleted-DAM sector bitset (`32 * 64 = 2048` sectors).
const DELETED_BITSET_WORDS: usize = 32;

/// Errors produced by floppy disk mounting, geometry detection, or I/O.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiskError {
    /// Drive index outside `0..MAX_DRIVES`.
    InvalidDrive(usize),
    /// Disk image is too small or invalid for raw `.dsk` sector access.
    InvalidImageSize(u64),
    /// Explicit geometry does not fit within or is incompatible with the storage medium.
    InvalidGeometry(DiskGeometry),
    /// Attempted write or format on a write-protected disk image.
    WriteProtected,
    /// Requested `(cylinder, head, sector)` does not exist on this disk image.
    SectorNotFound { cylinder: u8, head: u8, sector: u8 },
    /// Sector read/write buffer length does not match the disk's sector size.
    InvalidSectorLength { actual: usize, expected: usize },
    /// Underlying [`BlockStorage`] error.
    Storage(StorageError),
}

impl fmt::Display for DiskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDrive(d) => write!(f, "invalid floppy drive index {d} (valid: 0..2)"),
            Self::InvalidImageSize(sz) => {
                write!(f, "invalid raw .dsk image size: {sz} bytes")
            }
            Self::InvalidGeometry(g) => write!(
                f,
                "invalid floppy geometry: {}T/{}H/{}S/{}B",
                g.tracks, g.sides, g.sectors_per_track, g.sector_size
            ),
            Self::WriteProtected => f.write_str("floppy disk image is write-protected"),
            Self::SectorNotFound {
                cylinder,
                head,
                sector,
            } => write!(
                f,
                "floppy sector not found: C={cylinder} H={head} R={sector}"
            ),
            Self::InvalidSectorLength { actual, expected } => write!(
                f,
                "invalid floppy sector buffer length: got {actual} bytes, expected {expected}"
            ),
            Self::Storage(e) => write!(f, "floppy storage error: {e}"),
        }
    }
}

impl From<StorageError> for DiskError {
    fn from(value: StorageError) -> Self {
        Self::Storage(value)
    }
}

/// Physical CHS geometry of a raw `.dsk` floppy disk image.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskGeometry {
    /// Number of tracks (cylinders) per side (typically 40 or 80).
    pub tracks: u8,
    /// Number of heads / sides (1 or 2).
    pub sides: u8,
    /// Sectors per track (typically 8, 9, 10, or 18).
    pub sectors_per_track: u8,
    /// Bytes per sector (128, 256, 512, or 1024; standard MSX is 512).
    pub sector_size: u16,
}

impl DiskGeometry {
    /// Standard 720 KiB MSX2 2DD floppy (80 tracks, 2 sides, 9 sectors/track, 512 B/sec).
    pub const MSX_720K: Self = Self {
        tracks: 80,
        sides: 2,
        sectors_per_track: 9,
        sector_size: 512,
    };

    /// Standard 360 KiB MSX1 1DD floppy (80 tracks, 1 side, 9 sectors/track, 512 B/sec).
    pub const MSX_360K_SS80: Self = Self {
        tracks: 80,
        sides: 1,
        sectors_per_track: 9,
        sector_size: 512,
    };

    /// Standard 360 KiB 2D floppy (40 tracks, 2 sides, 9 sectors/track, 512 B/sec).
    pub const MSX_360K_DS40: Self = Self {
        tracks: 40,
        sides: 2,
        sectors_per_track: 9,
        sector_size: 512,
    };

    /// Standard 180 KiB 1D floppy (40 tracks, 1 side, 9 sectors/track, 512 B/sec).
    pub const MSX_180K_SS40: Self = Self {
        tracks: 40,
        sides: 1,
        sectors_per_track: 9,
        sector_size: 512,
    };

    /// Standard 640 KiB 2DD 8-sector floppy (80 tracks, 2 sides, 8 sectors/track, 512 B/sec).
    pub const MSX_640K: Self = Self {
        tracks: 80,
        sides: 2,
        sectors_per_track: 8,
        sector_size: 512,
    };

    /// Standard 320 KiB 1DD 8-sector floppy (80 tracks, 1 side, 8 sectors/track, 512 B/sec).
    pub const MSX_320K_SS80: Self = Self {
        tracks: 80,
        sides: 1,
        sectors_per_track: 8,
        sector_size: 512,
    };

    /// Standard 320 KiB 2D 8-sector floppy (40 tracks, 2 sides, 8 sectors/track, 512 B/sec).
    pub const MSX_320K_DS40: Self = Self {
        tracks: 40,
        sides: 2,
        sectors_per_track: 8,
        sector_size: 512,
    };

    /// Standard 160 KiB 1D 8-sector floppy (40 tracks, 1 side, 8 sectors/track, 512 B/sec).
    pub const MSX_160K_SS40: Self = Self {
        tracks: 40,
        sides: 1,
        sectors_per_track: 8,
        sector_size: 512,
    };

    /// 800 KiB extended 10-sector floppy (80 tracks, 2 sides, 10 sectors/track, 512 B/sec).
    pub const MSX_800K: Self = Self {
        tracks: 80,
        sides: 2,
        sectors_per_track: 10,
        sector_size: 512,
    };

    /// 1440 KiB HD floppy (80 tracks, 2 sides, 18 sectors/track, 512 B/sec).
    pub const MSX_1440K: Self = Self {
        tracks: 80,
        sides: 2,
        sectors_per_track: 18,
        sector_size: 512,
    };

    /// Standard IBM PC / MS-DOS 160 KiB 5.25" SS/DD floppy (`40 × 1 × 8 × 512`).
    pub const DOS_160K: Self = Self::MSX_160K_SS40;

    /// Standard IBM PC / MS-DOS 180 KiB 5.25" SS/DD floppy (`40 × 1 × 9 × 512`).
    pub const DOS_180K: Self = Self::MSX_180K_SS40;

    /// Standard IBM PC / MS-DOS 320 KiB 5.25" DS/DD floppy (`40 × 2 × 8 × 512`).
    pub const DOS_320K: Self = Self::MSX_320K_DS40;

    /// Standard IBM PC / MS-DOS 360 KiB 5.25" DS/DD floppy (`40 × 2 × 9 × 512`).
    pub const DOS_360K: Self = Self::MSX_360K_DS40;

    /// Standard IBM PC / MS-DOS 720 KiB 3.5" DS/DD floppy (`80 × 2 × 9 × 512`).
    pub const DOS_720K: Self = Self::MSX_720K;

    /// Standard IBM PC / MS-DOS 1.2 MiB 5.25" DS/HD floppy (`80 × 2 × 15 × 512`).
    pub const DOS_1200K: Self = Self {
        tracks: 80,
        sides: 2,
        sectors_per_track: 15,
        sector_size: 512,
    };

    /// Standard IBM PC / MS-DOS 1.44 MiB 3.5" DS/HD floppy (`80 × 2 × 18 × 512`).
    pub const DOS_1440K: Self = Self::MSX_1440K;

    /// Standard IBM PC / MS-DOS 2.88 MiB 3.5" DS/ED floppy (`80 × 2 × 36 × 512`).
    pub const DOS_2880K: Self = Self {
        tracks: 80,
        sides: 2,
        sectors_per_track: 36,
        sector_size: 512,
    };

    /// Standard Fujitsu FM Towns 1.23 MiB 3.5" 2HD floppy (`77 × 2 × 8 × 1024`).
    pub const FMTOWNS_1230K: Self = Self {
        tracks: 77,
        sides: 2,
        sectors_per_track: 8,
        sector_size: 1024,
    };

    /// Standard Fujitsu FM Towns / PC-98 1.18 MiB 2HD floppy (`77 × 2 × 15 × 512` = 1,182,720 B).
    pub const FMTOWNS_1180K: Self = Self {
        tracks: 77,
        sides: 2,
        sectors_per_track: 15,
        sector_size: 512,
    };

    /// Alias for the Japanese 77-track 15-sector 2HD geometry (`77 × 2 × 15 × 512` = 1,182,720 B).
    pub const PC98_2HD_1200K: Self = Self::FMTOWNS_1180K;

    /// Standard Fujitsu FM Towns 1.44 MiB 3.5" 2HD floppy (`80 × 2 × 18 × 512`).
    pub const FMTOWNS_1440K: Self = Self::DOS_1440K;

    /// Returns `true` if all geometry parameters are internally valid.
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.tracks >= 1
            && self.tracks <= (MAX_PHYSICAL_TRACK + 1)
            && (self.sides == 1 || self.sides == 2)
            && self.sectors_per_track >= 1
            && self.sectors_per_track <= 36
            && matches!(self.sector_size, 128 | 256 | 512 | 1024)
    }

    /// Total number of logical sectors on the disk.
    #[inline]
    pub const fn total_sectors(&self) -> u32 {
        (self.tracks as u32) * (self.sides as u32) * (self.sectors_per_track as u32)
    }

    /// Total byte length of this disk geometry.
    #[inline]
    pub const fn byte_len(&self) -> u64 {
        (self.total_sectors() as u64) * (self.sector_size as u64)
    }

    /// Returns the FDC sector size code `N` (`128 << N == sector_size`).
    #[inline]
    pub const fn sector_size_code(&self) -> u8 {
        match self.sector_size {
            128 => 0,
            256 => 1,
            512 => 2,
            1024 => 3,
            _ => 2,
        }
    }

    /// Converts an FDC sector size code `N` to byte count, if supported (`0..=3`).
    #[inline]
    pub const fn sector_size_from_code(code: u8) -> Option<u16> {
        match code {
            0 => Some(128),
            1 => Some(256),
            2 => Some(512),
            3 => Some(1024),
            _ => None,
        }
    }

    /// Computes linear logical block address (`0`-based) from CHS (`sector` is `1`-based).
    #[inline]
    pub const fn chs_to_lba(&self, track: u8, side: u8, sector: u8) -> Option<u32> {
        if track >= self.tracks
            || side >= self.sides
            || sector == 0
            || sector > self.sectors_per_track
        {
            return None;
        }
        let track_side = (track as u32) * (self.sides as u32) + (side as u32);
        Some(track_side * (self.sectors_per_track as u32) + ((sector - 1) as u32))
    }

    /// Computes byte offset within the raw `.dsk` image for `(track, side, sector)`.
    #[inline]
    pub const fn chs_to_offset(&self, track: u8, side: u8, sector: u8) -> Option<u64> {
        match self.chs_to_lba(track, side, sector) {
            Some(lba) => Some((lba as u64) * (self.sector_size as u64)),
            None => None,
        }
    }

    /// Maps an MSX-DOS / FAT12 media descriptor byte to its canonical floppy geometry.
    pub const fn from_media_descriptor(media: u8) -> Option<Self> {
        match media {
            0xF0 => Some(Self::MSX_1440K),
            0xF8 => Some(Self::MSX_360K_SS80),
            0xF9 => Some(Self::MSX_720K),
            0xFA => Some(Self::MSX_320K_SS80),
            0xFB => Some(Self::MSX_640K),
            0xFC => Some(Self::MSX_180K_SS40),
            0xFD => Some(Self::MSX_360K_DS40),
            0xFE => Some(Self::MSX_160K_SS40),
            0xFF => Some(Self::MSX_320K_DS40),
            _ => None,
        }
    }

    /// Detects geometry from sector 0 BPB (and optional FAT sector 1 media byte),
    /// falling back safely to standard MSX geometries inferred from `image_len`.
    pub fn detect(sector0: &[u8], fat_media_byte: Option<u8>, image_len: u64) -> Option<Self> {
        if image_len < 128 {
            return None;
        }

        // 1. Try parsing DOS/MSX-DOS BIOS Parameter Block from sector 0 (bytes 0x0B..0x1C).
        if sector0.len() >= 0x1C {
            let bps = u16::from_le_bytes([sector0[0x0B], sector0[0x0C]]);
            let total_sectors = u16::from_le_bytes([sector0[0x13], sector0[0x14]]);
            let spt = u16::from_le_bytes([sector0[0x18], sector0[0x19]]);
            let heads = u16::from_le_bytes([sector0[0x1A], sector0[0x1B]]);

            if matches!(bps, 128 | 256 | 512 | 1024)
                && (heads == 1 || heads == 2)
                && (1..=36).contains(&spt)
                && total_sectors > 0
            {
                let per_cyl = heads * spt;
                if total_sectors.is_multiple_of(per_cyl) {
                    let tracks = total_sectors / per_cyl;
                    if tracks >= 1 && tracks <= u16::from(MAX_PHYSICAL_TRACK) + 1 {
                        let candidate = Self {
                            tracks: tracks as u8,
                            sides: heads as u8,
                            sectors_per_track: spt as u8,
                            sector_size: bps,
                        };
                        let expected_bytes = candidate.byte_len();
                        let one_track_bytes = u64::from(per_cyl) * u64::from(bps);
                        // Accept exact match or small trailing padding (< 1 cylinder).
                        if expected_bytes <= image_len
                            && (image_len - expected_bytes) < one_track_bytes
                        {
                            return Some(candidate);
                        }
                    }
                }
            }

            // 2. Check boot-sector media descriptor byte (offset 0x15) against exact image length.
            if let Some(geom) = Self::from_media_descriptor(sector0[0x15]) {
                if geom.byte_len() == image_len {
                    return Some(geom);
                }
            }
        }

        // 3. MSX-DOS 1 disks without a full boot BPB place the media descriptor in FAT byte 0.
        if let Some(media) = fat_media_byte {
            if let Some(geom) = Self::from_media_descriptor(media) {
                if geom.byte_len() == image_len {
                    return Some(geom);
                }
            }
        }

        // 4. Safe fallback inferred directly from raw image length.
        Self::from_image_len(image_len)
    }

    /// Infers a safe default MSX/standard floppy geometry purely from the raw byte length.
    pub const fn from_image_len(image_len: u64) -> Option<Self> {
        match image_len {
            737_280 => Some(Self::MSX_720K),
            368_640 => Some(Self::MSX_360K_SS80),
            655_360 => Some(Self::MSX_640K),
            327_680 => Some(Self::MSX_320K_SS80),
            184_320 => Some(Self::MSX_180K_SS40),
            163_840 => Some(Self::MSX_160K_SS40),
            819_200 => Some(Self::MSX_800K),
            1_182_720 => Some(Self::FMTOWNS_1180K),
            1_228_800 => Some(Self::DOS_1200K),
            1_261_568 => Some(Self::FMTOWNS_1230K),
            1_474_560 => Some(Self::MSX_1440K),
            2_949_120 => Some(Self::DOS_2880K),
            _ => {
                if image_len < 512 || !image_len.is_multiple_of(512) {
                    return None;
                }
                let total_secs = image_len / 512;
                let (sides, spt) = if total_secs <= 720 {
                    (1u8, 9u8)
                } else {
                    (2u8, 9u8)
                };
                let per_cyl = (sides as u64) * (spt as u64);
                let tracks = total_secs / per_cyl;
                if tracks == 0 || tracks > (MAX_PHYSICAL_TRACK as u64) + 1 {
                    return None;
                }
                Some(Self {
                    tracks: tracks as u8,
                    sides,
                    sectors_per_track: spt,
                    sector_size: 512,
                })
            }
        }
    }

    /// Infers a standard IBM PC / MS-DOS / FM Towns flat raw floppy geometry from byte length:
    /// `160K`, `180K`, `320K` (`40×2×8×512`), `360K` (`40×2×9×512`), `720K`, `1.18M` (`77×2×15×512`),
    /// `1.2M`, `1.23M` (`77×2×8×1024`), `1.44M`, and `2.88M`.
    pub const fn from_pc_image_len(image_len: u64) -> Option<Self> {
        match image_len {
            163_840 => Some(Self::DOS_160K),
            184_320 => Some(Self::DOS_180K),
            327_680 => Some(Self::DOS_320K),
            368_640 => Some(Self::DOS_360K),
            737_280 => Some(Self::DOS_720K),
            1_182_720 => Some(Self::FMTOWNS_1180K),
            1_228_800 => Some(Self::DOS_1200K),
            1_261_568 => Some(Self::FMTOWNS_1230K),
            1_474_560 => Some(Self::DOS_1440K),
            2_949_120 => Some(Self::DOS_2880K),
            _ => Self::from_image_len(image_len),
        }
    }

    /// Detects IBM PC / MS-DOS `.img`/`.ima` geometry from Sector 0 BPB and media descriptor,
    /// falling back to canonical PC geometries (`320K = 40×2×8×512`, `360K = 40×2×9×512`,
    /// `1.2M = 80×2×15×512`, `1.44M = 80×2×18×512`, `2.88M = 80×2×36×512`) for headerless
    /// booter disk images.
    pub fn detect_pc(sector0: &[u8], fat_media_byte: Option<u8>, image_len: u64) -> Option<Self> {
        if image_len < 128 {
            return None;
        }
        // 1. Valid DOS/FAT12 BPB in Sector 0 takes highest priority.
        if sector0.len() >= 0x1C {
            let bps = u16::from_le_bytes([sector0[0x0B], sector0[0x0C]]);
            let total_sectors = u16::from_le_bytes([sector0[0x13], sector0[0x14]]);
            let spt = u16::from_le_bytes([sector0[0x18], sector0[0x19]]);
            let heads = u16::from_le_bytes([sector0[0x1A], sector0[0x1B]]);
            if matches!(bps, 128 | 256 | 512 | 1024)
                && (heads == 1 || heads == 2)
                && (1..=36).contains(&spt)
                && total_sectors > 0
            {
                let per_cyl = heads * spt;
                if total_sectors.is_multiple_of(per_cyl) {
                    let tracks = total_sectors / per_cyl;
                    if tracks >= 1 && tracks <= u16::from(MAX_PHYSICAL_TRACK) + 1 {
                        let candidate = Self {
                            tracks: tracks as u8,
                            sides: heads as u8,
                            sectors_per_track: spt as u8,
                            sector_size: bps,
                        };
                        let expected_bytes = candidate.byte_len();
                        let one_track_bytes = u64::from(per_cyl) * u64::from(bps);
                        if expected_bytes <= image_len
                            && (image_len - expected_bytes) < one_track_bytes
                        {
                            return Some(candidate);
                        }
                    }
                }
            }
            if let Some(geom) = Self::from_media_descriptor(sector0[0x15]) {
                if geom.byte_len() == image_len {
                    return Some(geom);
                }
            }
        }
        if let Some(media) = fat_media_byte {
            if let Some(geom) = Self::from_media_descriptor(media) {
                if geom.byte_len() == image_len {
                    return Some(geom);
                }
            }
        }
        Self::from_pc_image_len(image_len)
    }
}

/// Serializable mechanical/metadata state for one floppy drive (excludes the `.dsk` image).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriveSnapshot {
    pub current_track: u8,
    pub disk_changed: bool,
    pub force_write_protect: bool,
    pub deleted_sectors: Vec<u16>,
}

/// A single physical floppy disk drive backed by an optional [`BlockStorage`].
pub struct FloppyDrive {
    storage: Option<Box<dyn BlockStorage>>,
    geometry: Option<DiskGeometry>,
    current_track: u8,
    disk_changed: bool,
    force_write_protect: bool,
    dirty: bool,
    deleted_marks: [u64; DELETED_BITSET_WORDS],
}

impl Default for FloppyDrive {
    fn default() -> Self {
        Self::new()
    }
}

impl FloppyDrive {
    /// Creates an empty floppy drive positioned at Track 0.
    pub const fn new() -> Self {
        Self {
            storage: None,
            geometry: None,
            current_track: 0,
            disk_changed: false,
            force_write_protect: false,
            dirty: false,
            deleted_marks: [0u64; DELETED_BITSET_WORDS],
        }
    }

    /// Mounts a raw `.dsk` disk image, automatically detecting its geometry from BPB or length.
    ///
    /// If a disk was previously mounted, it is flushed before being replaced.
    pub fn mount(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<DiskGeometry, DiskError> {
        let len = storage.len();
        if len < 128 {
            return Err(DiskError::InvalidImageSize(len));
        }

        let mut sec0 = [0u8; 512];
        let to_read = (len as usize).min(sec0.len());
        storage.read_exact_at(0, &mut sec0[..to_read])?;

        let fat_media = if len >= 513 {
            let mut b = [0u8; 1];
            storage.read_exact_at(512, &mut b)?;
            Some(b[0])
        } else {
            None
        };

        let geometry = DiskGeometry::detect(&sec0[..to_read], fat_media, len)
            .ok_or(DiskError::InvalidImageSize(len))?;

        let _ = self.flush();
        self.dirty = storage.is_dirty();
        self.storage = Some(storage);
        self.geometry = Some(geometry);
        self.disk_changed = true;
        self.deleted_marks = [0u64; DELETED_BITSET_WORDS];
        Ok(geometry)
    }

    /// Mounts a raw IBM PC / FM Towns flat floppy image using [`DiskGeometry::detect_pc`].
    pub fn mount_pc(
        &mut self,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<DiskGeometry, DiskError> {
        let len = storage.len();
        if len < 128 {
            return Err(DiskError::InvalidImageSize(len));
        }
        let mut sec0 = [0u8; 512];
        let to_read = (len as usize).min(sec0.len());
        storage.read_exact_at(0, &mut sec0[..to_read])?;

        let fat_media = if len >= 513 {
            let mut b = [0u8; 1];
            storage.read_exact_at(512, &mut b)?;
            Some(b[0])
        } else {
            None
        };

        let geometry = DiskGeometry::detect_pc(&sec0[..to_read], fat_media, len)
            .ok_or(DiskError::InvalidImageSize(len))?;

        let _ = self.flush();
        self.dirty = storage.is_dirty();
        self.storage = Some(storage);
        self.geometry = Some(geometry);
        self.disk_changed = true;
        self.deleted_marks = [0u64; DELETED_BITSET_WORDS];
        Ok(geometry)
    }

    /// Mounts a raw `.dsk` disk image with an explicit caller-provided [`DiskGeometry`].
    pub fn mount_with_geometry(
        &mut self,
        storage: Box<dyn BlockStorage>,
        geometry: DiskGeometry,
    ) -> Result<(), DiskError> {
        if !geometry.is_valid() || storage.len() < geometry.byte_len() {
            return Err(DiskError::InvalidGeometry(geometry));
        }
        let _ = self.flush();
        self.dirty = storage.is_dirty();
        self.storage = Some(storage);
        self.geometry = Some(geometry);
        self.disk_changed = true;
        self.deleted_marks = [0u64; DELETED_BITSET_WORDS];
        Ok(())
    }

    /// Ejects the currently mounted disk (flushing pending writes first) and returns its storage.
    pub fn eject(&mut self) -> Option<Box<dyn BlockStorage>> {
        if self.dirty {
            let _ = self.flush();
        }
        self.geometry = None;
        self.dirty = false;
        self.disk_changed = true;
        self.deleted_marks = [0u64; DELETED_BITSET_WORDS];
        self.storage.take()
    }

    /// Returns `true` if a disk image is currently mounted in this drive.
    #[inline]
    pub fn is_mounted(&self) -> bool {
        self.storage.is_some()
    }

    /// Returns the detected or configured [`DiskGeometry`] of the mounted disk, if any.
    #[inline]
    pub const fn geometry(&self) -> Option<DiskGeometry> {
        self.geometry
    }

    /// Re-runs BPB geometry detection on the currently mounted disk (e.g. after formatting).
    pub fn refresh_geometry(&mut self) -> Result<Option<DiskGeometry>, DiskError> {
        let Some(storage) = self.storage.as_mut() else {
            return Ok(None);
        };
        let len = storage.len();
        let mut sec0 = [0u8; 512];
        let to_read = (len as usize).min(sec0.len());
        storage.read_exact_at(0, &mut sec0[..to_read])?;
        let fat_media = if len >= 513 {
            let mut b = [0u8; 1];
            storage.read_exact_at(512, &mut b)?;
            Some(b[0])
        } else {
            None
        };
        if let Some(geom) = DiskGeometry::detect(&sec0[..to_read], fat_media, len) {
            self.geometry = Some(geom);
        }
        Ok(self.geometry)
    }

    /// Returns `true` if the mounted disk is write-protected (read-only storage or forced tab).
    #[inline]
    pub fn is_write_protected(&self) -> bool {
        match self.storage.as_ref() {
            Some(s) => !s.is_writable() || self.force_write_protect,
            None => false,
        }
    }

    /// Toggles a virtual write-protect tab override on this drive.
    #[inline]
    pub fn set_write_protected(&mut self, protect: bool) {
        self.force_write_protect = protect;
    }

    /// Returns `true` if unflushed sector writes exist on this drive.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty || self.storage.as_ref().is_some_and(|s| s.is_dirty())
    }

    /// Flushes any modified sectors to the underlying [`BlockStorage`].
    pub fn flush(&mut self) -> Result<(), DiskError> {
        if let Some(storage) = self.storage.as_mut() {
            storage.flush()?;
        }
        self.dirty = false;
        Ok(())
    }

    /// Clears the drive dirty flag, flushing the backing [`BlockStorage`] if mounted.
    pub fn clear_dirty(&mut self) {
        if let Some(storage) = self.storage.as_mut() {
            let _ = storage.flush();
        }
        self.dirty = false;
    }

    /// Exports the live complete disk image bytes from the mounted [`BlockStorage`].
    pub fn export_image(&mut self) -> Option<Vec<u8>> {
        self.storage.as_mut()?.read_all().ok()
    }

    /// Borrows the underlying [`BlockStorage`], if mounted.
    #[inline]
    pub fn storage(&self) -> Option<&dyn BlockStorage> {
        self.storage.as_deref()
    }

    /// Mutably borrows the underlying [`BlockStorage`], if mounted.
    #[inline]
    pub fn storage_mut(&mut self) -> Option<&mut (dyn BlockStorage + 'static)> {
        self.storage.as_deref_mut()
    }

    /// Current physical track (`0..=MAX_PHYSICAL_TRACK`).
    #[inline]
    pub const fn current_track(&self) -> u8 {
        self.current_track
    }

    /// Sets the physical head track directly (clamped to `0..=MAX_PHYSICAL_TRACK`).
    #[inline]
    pub fn set_track(&mut self, track: u8) {
        self.current_track = track.min(MAX_PHYSICAL_TRACK);
    }

    /// Returns `true` when the head is mechanically at Track 00.
    #[inline]
    pub const fn at_track0(&self) -> bool {
        self.current_track == 0
    }

    /// Steps the head inward (+1) or outward (-1), clearing `disk_changed` when a disk is mounted.
    pub fn step_head(&mut self, inward: bool) {
        if inward {
            if self.current_track < MAX_PHYSICAL_TRACK {
                self.current_track += 1;
            }
        } else {
            self.current_track = self.current_track.saturating_sub(1);
        }
        if self.storage.is_some() {
            self.disk_changed = false;
        }
    }

    /// Returns `true` if a disk hot-swap/eject occurred since the last head step.
    #[inline]
    pub const fn disk_changed(&self) -> bool {
        self.disk_changed
    }

    /// Clears the `disk_changed` latch.
    #[inline]
    pub fn clear_disk_changed(&mut self) {
        self.disk_changed = false;
    }

    /// Returns `true` if the sector at `(track, side, sector)` carries a Deleted Data Mark.
    #[inline]
    pub fn is_sector_deleted(&self, track: u8, side: u8, sector: u8) -> bool {
        let Some(geom) = self.geometry else {
            return false;
        };
        let Some(lba) = geom.chs_to_lba(track, side, sector) else {
            return false;
        };
        let idx = lba as usize;
        let word = idx / 64;
        if word < DELETED_BITSET_WORDS {
            (self.deleted_marks[word] & (1u64 << (idx % 64))) != 0
        } else {
            false
        }
    }

    /// Sets or clears the Deleted Data Mark flag for `(track, side, sector)`.
    #[inline]
    pub fn set_sector_deleted(&mut self, track: u8, side: u8, sector: u8, deleted: bool) {
        let Some(geom) = self.geometry else {
            return;
        };
        let Some(lba) = geom.chs_to_lba(track, side, sector) else {
            return;
        };
        let idx = lba as usize;
        let word = idx / 64;
        if word < DELETED_BITSET_WORDS {
            let mask = 1u64 << (idx % 64);
            if deleted {
                self.deleted_marks[word] |= mask;
            } else {
                self.deleted_marks[word] &= !mask;
            }
        }
    }

    /// Reads one sector into `out[..sector_size]`, returning the byte count read (`None` if RNF).
    ///
    /// Performs zero heap allocation.
    pub fn read_sector(
        &mut self,
        track: u8,
        side: u8,
        sector: u8,
        out: &mut [u8],
    ) -> Option<usize> {
        let geom = self.geometry?;
        let sector_size = usize::from(geom.sector_size);
        if out.len() < sector_size {
            return None;
        }
        let offset = geom.chs_to_offset(track, side, sector)?;
        let storage = self.storage.as_mut()?;
        if storage
            .read_exact_at(offset, &mut out[..sector_size])
            .is_ok()
        {
            Some(sector_size)
        } else {
            None
        }
    }

    /// Writes one sector from `data[..sector_size]` into backing storage and marks the drive dirty.
    ///
    /// Performs zero heap allocation. Returns `Err(StorageError::ReadOnly)` if write-protected,
    /// or `Ok(false)` if `(track, side, sector)` is out of geometry bounds (RNF).
    pub fn write_sector(
        &mut self,
        track: u8,
        side: u8,
        sector: u8,
        data: &[u8],
    ) -> Result<bool, StorageError> {
        if self.is_write_protected() {
            return Err(StorageError::ReadOnly);
        }
        let Some(geom) = self.geometry else {
            return Ok(false);
        };
        let sector_size = usize::from(geom.sector_size);
        if data.len() < sector_size {
            return Ok(false);
        }
        let Some(offset) = geom.chs_to_offset(track, side, sector) else {
            return Ok(false);
        };
        let Some(storage) = self.storage.as_mut() else {
            return Ok(false);
        };
        write_exact_at(storage.as_mut(), offset, &data[..sector_size])?;
        self.dirty = true;
        Ok(true)
    }

    /// Captures a SaveState snapshot of this drive's mechanical/metadata state (without disk bytes).
    pub fn save_snapshot(&self) -> DriveSnapshot {
        let mut deleted_sectors = Vec::new();
        for (word_idx, &word) in self.deleted_marks.iter().enumerate() {
            if word == 0 {
                continue;
            }
            for bit in 0..64 {
                if (word & (1u64 << bit)) != 0 {
                    deleted_sectors.push((word_idx * 64 + bit) as u16);
                }
            }
        }
        DriveSnapshot {
            current_track: self.current_track,
            disk_changed: self.disk_changed,
            force_write_protect: self.force_write_protect,
            deleted_sectors,
        }
    }

    /// Restores mechanical/metadata state from a SaveState snapshot while preserving mounted storage.
    pub fn load_snapshot(&mut self, snap: &DriveSnapshot) {
        self.current_track = snap.current_track.min(MAX_PHYSICAL_TRACK);
        self.disk_changed = snap.disk_changed;
        self.force_write_protect = snap.force_write_protect;
        self.deleted_marks = [0u64; DELETED_BITSET_WORDS];
        for &lba in &snap.deleted_sectors {
            let idx = usize::from(lba);
            let word = idx / 64;
            if word < DELETED_BITSET_WORDS {
                self.deleted_marks[word] |= 1u64 << (idx % 64);
            }
        }
    }
}

/// Writes all bytes of `data` to `storage` starting at `offset`, handling partial writes cleanly.
fn write_exact_at(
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

/// Dual floppy drive bank (Drive A = 0, Drive B = 1) shared by WD2793 and TC8566AF.
pub struct FloppyDriveSet {
    drives: [FloppyDrive; MAX_DRIVES],
}

impl Default for FloppyDriveSet {
    fn default() -> Self {
        Self::new()
    }
}

impl FloppyDriveSet {
    /// Creates an empty 2-drive set (Drive A and Drive B).
    pub const fn new() -> Self {
        Self {
            drives: [FloppyDrive::new(), FloppyDrive::new()],
        }
    }

    /// Borrows drive `index` (`0` = Drive A, `1` = Drive B).
    #[inline]
    pub fn get(&self, index: usize) -> Option<&FloppyDrive> {
        self.drives.get(index)
    }

    /// Mutably borrows drive `index` (`0` = Drive A, `1` = Drive B).
    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut FloppyDrive> {
        self.drives.get_mut(index)
    }

    /// Mounts a disk image into Drive A (`0`) or Drive B (`1`).
    pub fn mount(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
    ) -> Result<DiskGeometry, DiskError> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(DiskError::InvalidDrive(drive))?;
        slot.mount(storage)
    }

    /// Mounts a raw IBM PC / FM Towns disk image into Drive A (`0`) or Drive B (`1`).
    pub fn mount_pc(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
    ) -> Result<DiskGeometry, DiskError> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(DiskError::InvalidDrive(drive))?;
        slot.mount_pc(storage)
    }

    /// Mounts a disk image with an explicit geometry into Drive A (`0`) or Drive B (`1`).
    pub fn mount_with_geometry(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
        geometry: DiskGeometry,
    ) -> Result<(), DiskError> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(DiskError::InvalidDrive(drive))?;
        slot.mount_with_geometry(storage, geometry)
    }

    /// Ejects the disk in `drive`, flushing pending writes before returning its storage.
    pub fn eject(&mut self, drive: usize) -> Option<Box<dyn BlockStorage>> {
        self.drives.get_mut(drive)?.eject()
    }

    /// Returns `true` if any mounted drive has unflushed writes.
    #[inline]
    pub fn is_any_dirty(&self) -> bool {
        self.drives[0].is_dirty() || self.drives[1].is_dirty()
    }

    /// Returns `true` if `drive` has unflushed writes.
    #[inline]
    pub fn is_dirty(&self, drive: usize) -> bool {
        self.drives.get(drive).is_some_and(FloppyDrive::is_dirty)
    }

    /// Flushes a single drive.
    pub fn flush_drive(&mut self, drive: usize) -> Result<(), DiskError> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(DiskError::InvalidDrive(drive))?;
        slot.flush()
    }

    /// Flushes all mounted drives.
    pub fn flush_all(&mut self) -> Result<(), DiskError> {
        for drv in &mut self.drives {
            drv.flush()?;
        }
        Ok(())
    }

    /// Clears the dirty flag on a single drive (flushing its backing storage).
    pub fn clear_drive_dirty(&mut self, drive: usize) {
        if let Some(slot) = self.drives.get_mut(drive) {
            slot.clear_dirty();
        }
    }

    /// Exports the live disk image bytes for `drive`, if mounted.
    pub fn export_drive_image(&mut self, drive: usize) -> Option<Vec<u8>> {
        self.drives.get_mut(drive)?.export_image()
    }

    /// Captures snapshots for both drives (without disk image bytes).
    pub fn save_snapshots(&self) -> [DriveSnapshot; MAX_DRIVES] {
        [
            self.drives[0].save_snapshot(),
            self.drives[1].save_snapshot(),
        ]
    }

    /// Restores snapshots for both drives while keeping mounted storage attached.
    pub fn load_snapshots(&mut self, snaps: &[DriveSnapshot; MAX_DRIVES]) {
        self.drives[0].load_snapshot(&snaps[0]);
        self.drives[1].load_snapshot(&snaps[1]);
    }
}

/// Common writable sector-level floppy disk image interface implemented by `.xdf`, `.dim`,
/// and `.d88` containers.
pub trait FloppyDisk: Send {
    /// Nominal physical CHS geometry of the disk image.
    fn geometry(&self) -> DiskGeometry;

    /// Returns `true` if the disk image is currently write-protected.
    fn is_write_protected(&self) -> bool;

    /// Sets or clears the disk image write-protect flag.
    fn set_write_protected(&mut self, protect: bool);

    /// Returns `true` if unflushed sector or format mutations exist.
    fn is_dirty(&self) -> bool;

    /// Clears the dirty flag without writing back to storage.
    fn mark_clean(&mut self);

    /// Reads the sector identified by `(cylinder, head, sector)` into `out`, returning the
    /// number of bytes copied.
    fn read_sector(
        &self,
        cylinder: u8,
        head: u8,
        sector: u8,
        out: &mut [u8],
    ) -> Result<usize, DiskError>;

    /// Writes `data` to the sector identified by `(cylinder, head, sector)` and marks dirty.
    fn write_sector(
        &mut self,
        cylinder: u8,
        head: u8,
        sector: u8,
        data: &[u8],
    ) -> Result<(), DiskError>;

    /// Formats all sectors on `(cylinder, head)` with `filler` and marks dirty.
    fn format_track(&mut self, cylinder: u8, head: u8, filler: u8) -> Result<(), DiskError>;

    /// Serializes the full disk image back into its canonical binary container representation.
    fn to_bytes(&self) -> Vec<u8>;

    /// Flushes dirty modifications back to `storage` and clears the dirty flag.
    fn flush_to_storage(&mut self, storage: &mut dyn BlockStorage) -> Result<(), DiskError>;
}
