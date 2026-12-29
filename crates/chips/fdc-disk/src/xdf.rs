// SPDX-License-Identifier: MIT
//! Clean-room writable Sharp X68000 `.xdf` floppy disk image container.
//!
//! Standard X68000 2HD `.xdf` layout:
//! - `77` cylinders × `2` heads × `8` sectors/track × `1024` bytes/sector (`N = 3`)
//! - Exact image length: `1,261,568` bytes (`154` tracks × `8,192` bytes/track)
//! - Linear sector order: `track_index = cylinder * 2 + head`, `sector` 1-based (`1..=8`)
//! - Zero-copy in-place sector reads/writes, dirty tracking, write-protect enforcement,
//!   [`FloppyDisk`] trait implementation, and byte-exact re-serialization / [`BlockStorage`] flush.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use wasmulator_core_api::{BlockStorage, StorageError};

use crate::d88::D88Image;
use crate::dim::DimImage;
use crate::disk::{DiskError, DiskGeometry, FloppyDisk};

/// Standard X68000 2HD cylinder count (`0..77`).
pub const XDF_CYLINDERS: u8 = 77;
/// Standard X68000 2HD head / side count (`0..2`).
pub const XDF_HEADS: u8 = 2;
/// Standard X68000 2HD sectors per track (`R = 1..=8`).
pub const XDF_SECTORS_PER_TRACK: u8 = 8;
/// Standard X68000 2HD sector size in bytes (`128 << 3 = 1024`).
pub const XDF_SECTOR_SIZE: usize = 1024;
/// FDC sector size code `N` for 1024-byte sectors (`128 << 3`).
pub const XDF_SECTOR_SIZE_CODE: u8 = 3;
/// Bytes per single-sided X68000 2HD track (`8 × 1024 = 8192`).
pub const XDF_TRACK_SIZE: usize = (XDF_SECTORS_PER_TRACK as usize) * XDF_SECTOR_SIZE;
/// Total single-sided tracks in a standard X68000 `.xdf` image (`77 × 2 = 154`).
pub const XDF_TRACK_COUNT: usize = (XDF_CYLINDERS as usize) * (XDF_HEADS as usize);
/// Exact byte length of a standard Sharp X68000 2HD `.xdf` image (`1,261,568` bytes).
pub const XDF_IMAGE_SIZE: usize = XDF_TRACK_COUNT * XDF_TRACK_SIZE;

/// Canonical [`DiskGeometry`] for Sharp X68000 2HD `.xdf` disks.
pub const XDF_GEOMETRY: DiskGeometry = DiskGeometry {
    tracks: XDF_CYLINDERS,
    sides: XDF_HEADS,
    sectors_per_track: XDF_SECTORS_PER_TRACK,
    sector_size: XDF_SECTOR_SIZE as u16,
};

/// Errors produced when parsing, accessing, or flushing an `.xdf` disk image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum XdfError {
    /// Input byte length does not equal [`XDF_IMAGE_SIZE`] (`1,261,568` bytes).
    InvalidImageSize { actual: usize, expected: usize },
    /// Sector CHS address is outside `C=0..77, H=0..2, R=1..=8`.
    InvalidAddress { cylinder: u8, head: u8, sector: u8 },
    /// Sector buffer length does not equal [`XDF_SECTOR_SIZE`] (`1024` bytes).
    InvalidSectorLength { actual: usize, expected: usize },
    /// Attempted write or format on a write-protected `.xdf` image.
    WriteProtected,
    /// Underlying [`BlockStorage`] error.
    Storage(StorageError),
}

impl fmt::Display for XdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidImageSize { actual, expected } => {
                write!(
                    f,
                    "invalid .xdf image size: got {actual} bytes, expected {expected}"
                )
            }
            Self::InvalidAddress {
                cylinder,
                head,
                sector,
            } => write!(
                f,
                "invalid .xdf sector address: C={cylinder} H={head} R={sector}"
            ),
            Self::InvalidSectorLength { actual, expected } => {
                write!(
                    f,
                    "invalid .xdf sector length: got {actual} bytes, expected {expected}"
                )
            }
            Self::WriteProtected => f.write_str(".xdf disk image is write-protected"),
            Self::Storage(e) => write!(f, ".xdf storage error: {e}"),
        }
    }
}

impl From<StorageError> for XdfError {
    fn from(value: StorageError) -> Self {
        Self::Storage(value)
    }
}

impl From<XdfError> for DiskError {
    fn from(value: XdfError) -> Self {
        match value {
            XdfError::InvalidImageSize { actual, .. } => DiskError::InvalidImageSize(actual as u64),
            XdfError::InvalidAddress {
                cylinder,
                head,
                sector,
            } => DiskError::SectorNotFound {
                cylinder,
                head,
                sector,
            },
            XdfError::InvalidSectorLength { actual, expected } => {
                DiskError::InvalidSectorLength { actual, expected }
            }
            XdfError::WriteProtected => DiskError::WriteProtected,
            XdfError::Storage(e) => DiskError::Storage(e),
        }
    }
}

/// Clean-room writable Sharp X68000 2HD `.xdf` floppy disk image (`1,261,568` bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XdfImage {
    data: Vec<u8>,
    write_protected: bool,
    dirty: bool,
}

impl XdfImage {
    /// Creates a blank formatted 2HD `.xdf` image filled with `filler` (typically `0xE5` or `0x00`).
    pub fn new_blank(filler: u8) -> Self {
        Self {
            data: vec![filler; XDF_IMAGE_SIZE],
            write_protected: false,
            dirty: false,
        }
    }

    /// Creates a zero-filled 2HD `.xdf` image (`1,261,568` zero bytes).
    pub fn new_blank_zeroed() -> Self {
        Self::new_blank(0x00)
    }

    /// Returns `true` when `bytes` has exact `.xdf` length (`1,261,568` bytes) and is not a
    /// structured `.d88` or `.dim` container.
    pub fn looks_like_xdf(bytes: &[u8]) -> bool {
        bytes.len() == XDF_IMAGE_SIZE
            && !D88Image::looks_like_d88(bytes)
            && !DimImage::looks_like_dim(bytes)
    }

    /// Parses an exact `1,261,568`-byte Sharp X68000 `.xdf` disk image.
    pub fn parse(bytes: &[u8]) -> Result<Self, XdfError> {
        if bytes.len() != XDF_IMAGE_SIZE {
            return Err(XdfError::InvalidImageSize {
                actual: bytes.len(),
                expected: XDF_IMAGE_SIZE,
            });
        }
        Ok(Self {
            data: bytes.to_vec(),
            write_protected: false,
            dirty: false,
        })
    }

    /// Loads an `.xdf` image from a [`BlockStorage`] backend, honoring its read-only state.
    pub fn from_storage(storage: &mut dyn BlockStorage) -> Result<Self, XdfError> {
        let len = storage.len();
        if len != XDF_IMAGE_SIZE as u64 {
            return Err(XdfError::InvalidImageSize {
                actual: usize::try_from(len).unwrap_or(usize::MAX),
                expected: XDF_IMAGE_SIZE,
            });
        }
        let bytes = storage.read_all()?;
        let mut img = Self::parse(&bytes)?;
        img.write_protected = !storage.is_writable();
        Ok(img)
    }

    /// Returns the canonical X68000 2HD [`DiskGeometry`] (`77 × 2 × 8 × 1024`).
    #[inline]
    pub const fn geometry(&self) -> DiskGeometry {
        XDF_GEOMETRY
    }

    /// Computes the linear byte offset of sector `(cylinder, head, sector)` (`sector` is 1-based).
    #[inline]
    pub const fn sector_offset(cylinder: u8, head: u8, sector: u8) -> Option<usize> {
        if cylinder >= XDF_CYLINDERS
            || head >= XDF_HEADS
            || sector == 0
            || sector > XDF_SECTORS_PER_TRACK
        {
            return None;
        }
        let track_idx = (cylinder as usize) * (XDF_HEADS as usize) + (head as usize);
        let lba = track_idx * (XDF_SECTORS_PER_TRACK as usize) + ((sector - 1) as usize);
        Some(lba * XDF_SECTOR_SIZE)
    }

    /// Computes the linear byte offset of track `(cylinder, head)`.
    #[inline]
    pub const fn track_offset(cylinder: u8, head: u8) -> Option<usize> {
        if cylinder >= XDF_CYLINDERS || head >= XDF_HEADS {
            return None;
        }
        let track_idx = (cylinder as usize) * (XDF_HEADS as usize) + (head as usize);
        Some(track_idx * XDF_TRACK_SIZE)
    }

    /// Borrows the 1024-byte sector at `(cylinder, head, sector)` (`sector` in `1..=8`).
    pub fn read_sector(&self, cylinder: u8, head: u8, sector: u8) -> Result<&[u8], XdfError> {
        let off = Self::sector_offset(cylinder, head, sector).ok_or(XdfError::InvalidAddress {
            cylinder,
            head,
            sector,
        })?;
        Ok(&self.data[off..off + XDF_SECTOR_SIZE])
    }

    /// Overwrites the 1024-byte sector at `(cylinder, head, sector)` and marks the image dirty.
    pub fn write_sector(
        &mut self,
        cylinder: u8,
        head: u8,
        sector: u8,
        data: &[u8],
    ) -> Result<(), XdfError> {
        if self.write_protected {
            return Err(XdfError::WriteProtected);
        }
        if data.len() != XDF_SECTOR_SIZE {
            return Err(XdfError::InvalidSectorLength {
                actual: data.len(),
                expected: XDF_SECTOR_SIZE,
            });
        }
        let off = Self::sector_offset(cylinder, head, sector).ok_or(XdfError::InvalidAddress {
            cylinder,
            head,
            sector,
        })?;
        self.data[off..off + XDF_SECTOR_SIZE].copy_from_slice(data);
        self.dirty = true;
        Ok(())
    }

    /// Formats all 8 sectors on `(cylinder, head)` with `filler` and marks the image dirty.
    pub fn format_track(&mut self, cylinder: u8, head: u8, filler: u8) -> Result<(), XdfError> {
        if self.write_protected {
            return Err(XdfError::WriteProtected);
        }
        let off = Self::track_offset(cylinder, head).ok_or(XdfError::InvalidAddress {
            cylinder,
            head,
            sector: 1,
        })?;
        self.data[off..off + XDF_TRACK_SIZE].fill(filler);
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

    /// Returns `true` if unflushed sector/track writes exist.
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Manually marks this image as dirty.
    #[inline]
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Clears the dirty flag without touching backing storage.
    #[inline]
    pub fn mark_clean(&mut self) {
        self.dirty = false;
    }

    /// Borrows the exact `1,261,568`-byte raw `.xdf` payload.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Returns an exact `1,261,568`-byte serialized copy of the `.xdf` disk image.
    #[inline]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.data.clone()
    }

    /// Writes modified `.xdf` contents back to `storage`, flushes it, and clears `dirty`.
    pub fn flush_to_storage(&mut self, storage: &mut dyn BlockStorage) -> Result<(), XdfError> {
        if !self.dirty && !storage.is_dirty() {
            return Ok(());
        }
        if !storage.is_writable() {
            return Err(XdfError::Storage(StorageError::ReadOnly));
        }
        let total = storage.len();
        let mut done = 0usize;
        while done < self.data.len() {
            let n = storage.write_at(done as u64, &self.data[done..])?;
            if n == 0 {
                return Err(XdfError::Storage(StorageError::OutOfBounds {
                    offset: done as u64,
                    len: self.data.len() - done,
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

impl FloppyDisk for XdfImage {
    #[inline]
    fn geometry(&self) -> DiskGeometry {
        XDF_GEOMETRY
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
        if out.len() < XDF_SECTOR_SIZE {
            return Err(DiskError::InvalidSectorLength {
                actual: out.len(),
                expected: XDF_SECTOR_SIZE,
            });
        }
        let sec = XdfImage::read_sector(self, cylinder, head, sector)?;
        out[..XDF_SECTOR_SIZE].copy_from_slice(sec);
        Ok(XDF_SECTOR_SIZE)
    }

    fn write_sector(
        &mut self,
        cylinder: u8,
        head: u8,
        sector: u8,
        data: &[u8],
    ) -> Result<(), DiskError> {
        XdfImage::write_sector(self, cylinder, head, sector, data).map_err(Into::into)
    }

    fn format_track(&mut self, cylinder: u8, head: u8, filler: u8) -> Result<(), DiskError> {
        XdfImage::format_track(self, cylinder, head, filler).map_err(Into::into)
    }

    fn to_bytes(&self) -> Vec<u8> {
        XdfImage::to_bytes(self)
    }

    fn flush_to_storage(&mut self, storage: &mut dyn BlockStorage) -> Result<(), DiskError> {
        XdfImage::flush_to_storage(self, storage).map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::MemoryBlockStorage;

    #[test]
    fn xdf_parse_rw_dirty_flush_and_byte_exact_reserialization() {
        let mut raw = vec![0u8; XDF_IMAGE_SIZE];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(19) ^ (i >> 10)) & 0xFF) as u8;
        }
        assert!(XdfImage::looks_like_xdf(&raw));
        assert!(!XdfImage::looks_like_xdf(&raw[..XDF_IMAGE_SIZE - 1]));

        let mut img = XdfImage::parse(&raw).unwrap();
        assert_eq!(img.geometry(), XDF_GEOMETRY);
        assert_eq!(img.geometry().byte_len(), XDF_IMAGE_SIZE as u64);
        assert!(!img.is_dirty());
        assert!(!img.is_write_protected());

        // Byte-exact round-trip before mutation.
        assert_eq!(img.to_bytes(), raw);

        // Verify sector read at (C=0,H=0,R=1) and last sector (C=76,H=1,R=8).
        assert_eq!(img.read_sector(0, 0, 1).unwrap(), &raw[0..1024]);
        let last_off = XDF_IMAGE_SIZE - 1024;
        assert_eq!(img.read_sector(76, 1, 8).unwrap(), &raw[last_off..]);

        // Invalid CHS addresses rejected cleanly.
        assert!(matches!(
            img.read_sector(77, 0, 1),
            Err(XdfError::InvalidAddress { .. })
        ));
        assert!(matches!(
            img.read_sector(0, 2, 1),
            Err(XdfError::InvalidAddress { .. })
        ));
        assert!(matches!(
            img.read_sector(0, 0, 0),
            Err(XdfError::InvalidAddress { .. })
        ));
        assert!(matches!(
            img.read_sector(0, 0, 9),
            Err(XdfError::InvalidAddress { .. })
        ));

        // Write sector (C=12, H=1, R=5) via FloppyDisk trait and verify dirty tracking.
        let payload: Vec<u8> = (0..1024).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
        FloppyDisk::write_sector(&mut img, 12, 1, 5, &payload).unwrap();
        assert!(img.is_dirty());

        let mut read_back = [0u8; 1024];
        assert_eq!(
            FloppyDisk::read_sector(&img, 12, 1, 5, &mut read_back).unwrap(),
            1024
        );
        assert_eq!(&read_back[..], &payload[..]);

        // Format track (C=20, H=0) with 0xE5 and check all 8 sectors.
        img.format_track(20, 0, 0xE5).unwrap();
        for r in 1..=8 {
            assert!(img
                .read_sector(20, 0, r)
                .unwrap()
                .iter()
                .all(|&b| b == 0xE5));
        }

        // Flush to BlockStorage and verify byte-exact re-parse.
        let mut store = MemoryBlockStorage::new_writable(raw.clone());
        img.flush_to_storage(&mut store).unwrap();
        assert!(!img.is_dirty());
        assert_eq!(store.as_slice(), img.to_bytes().as_slice());

        let reloaded = XdfImage::from_storage(&mut store).unwrap();
        assert_eq!(reloaded, img);

        // Write-protect blocks writes and formats.
        img.set_write_protected(true);
        assert_eq!(
            img.write_sector(0, 0, 1, &payload),
            Err(XdfError::WriteProtected)
        );
        assert_eq!(img.format_track(0, 0, 0x00), Err(XdfError::WriteProtected));
    }
}
