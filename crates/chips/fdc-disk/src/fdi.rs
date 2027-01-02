// SPDX-License-Identifier: MIT
//! Clean-room writable Anex86 `.fdi` floppy disk image container (Fujitsu FM Towns & NEC PC-9801).
//!
//! Anex86 `.fdi` layout:
//! - Fixed `4096`-byte (`0x1000`) little-endian header:
//!   - `0x00..0x04`: `u32` dummy (`0`)
//!   - `0x04..0x08`: `u32` FDD media type (`0x10` 2DD 640K, `0x30` 2DD 720K, `0x90` 2HD 1.23M,
//!     `0xF0` 2HD 1.44M)
//!   - `0x08..0x0C`: `u32` header size in bytes (`4096`)
//!   - `0x0C..0x10`: `u32` raw FDD data payload size in bytes (`cyls * heads * spt * sector_size`)
//!   - `0x10..0x14`: `u32` bytes per sector (`128`, `256`, `512`, or `1024`)
//!   - `0x14..0x18`: `u32` sectors per track (`1..=36`)
//!   - `0x18..0x1C`: `u32` surfaces / heads (`1` or `2`)
//!   - `0x1C..0x20`: `u32` cylinders / tracks (`1..=86`)
//!   - `0x20..0x1000`: reserved/comment padding preserved verbatim across serialize/flush round-trips
//! - Immediately followed by `fdd_size` bytes of linear CHS sector payload (`C * sides + H`,
//!   sectors `1..=sectors_per_track`).

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, StorageError};

use crate::disk::{DiskError, DiskGeometry, FloppyDisk};

/// Standard Anex86 `.fdi` header byte length (`4096` bytes).
pub const FDI_HEADER_SIZE: usize = 4096;

/// Anex86 `.fdi` media type code: 640 KiB 2DD (`80 × 2 × 8 × 512`).
pub const FDI_TYPE_2DD_640K: u32 = 0x10;
/// Anex86 `.fdi` media type code: 720 KiB 2DD (`80 × 2 × 9 × 512`).
pub const FDI_TYPE_2DD_720K: u32 = 0x30;
/// Anex86 `.fdi` media type code: 1.23 MiB 2HD (`77 × 2 × 8 × 1024`, FM Towns / PC-9801).
pub const FDI_TYPE_2HD_1230K: u32 = 0x90;
/// Anex86 `.fdi` media type code: 1.44 MiB 2HD (`80 × 2 × 18 × 512`, FM Towns / PC-9821 / IBM PC).
pub const FDI_TYPE_2HD_1440K: u32 = 0xF0;

/// Decoded Anex86 `.fdi` 32-byte header descriptor.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FdiHeader {
    /// Anex86 FDD media type code (`$04..=$07`).
    pub fdd_type: u32,
    /// Header length in bytes (`$08..=$0B`; standard `4096`).
    pub header_size: u32,
    /// Linear sector data payload size in bytes (`$0C..=$0F`).
    pub fdd_size: u32,
    /// Physical CHS geometry decoded from `$10..=$1F`.
    pub geometry: DiskGeometry,
}

impl FdiHeader {
    /// Parses and strictly validates an Anex86 `.fdi` header from its leading `>= 32` bytes and
    /// total container length `total_len`.
    pub fn parse(prefix: &[u8], total_len: u64) -> Option<Self> {
        if prefix.len() < 32 || total_len < (FDI_HEADER_SIZE as u64) + 128 {
            return None;
        }
        let dummy = u32::from_le_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]);
        let fdd_type = u32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]);
        let header_size = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]);
        let fdd_size = u32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]);
        let sector_size = u32::from_le_bytes([prefix[16], prefix[17], prefix[18], prefix[19]]);
        let sectors = u32::from_le_bytes([prefix[20], prefix[21], prefix[22], prefix[23]]);
        let surfaces = u32::from_le_bytes([prefix[24], prefix[25], prefix[26], prefix[27]]);
        let cylinders = u32::from_le_bytes([prefix[28], prefix[29], prefix[30], prefix[31]]);

        if dummy != 0 || header_size != (FDI_HEADER_SIZE as u32) || fdd_size == 0 {
            return None;
        }
        let sector_size_u16 = u16::try_from(sector_size).ok()?;
        let sectors_u8 = u8::try_from(sectors).ok()?;
        let surfaces_u8 = u8::try_from(surfaces).ok()?;
        let cylinders_u8 = u8::try_from(cylinders).ok()?;

        let geometry = DiskGeometry {
            tracks: cylinders_u8,
            sides: surfaces_u8,
            sectors_per_track: sectors_u8,
            sector_size: sector_size_u16,
        };
        if !geometry.is_valid() || geometry.byte_len() != u64::from(fdd_size) {
            return None;
        }
        let total_needed = u64::from(header_size).checked_add(u64::from(fdd_size))?;
        if total_needed > total_len {
            return None;
        }
        Some(Self {
            fdd_type,
            header_size,
            fdd_size,
            geometry,
        })
    }

    /// Serializes this header descriptor into a clean `4096`-byte Anex86 `.fdi` header block.
    pub fn to_header_bytes(&self) -> Vec<u8> {
        let mut hdr = vec![0u8; self.header_size as usize];
        hdr[0..4].copy_from_slice(&0u32.to_le_bytes());
        hdr[4..8].copy_from_slice(&self.fdd_type.to_le_bytes());
        hdr[8..12].copy_from_slice(&self.header_size.to_le_bytes());
        hdr[12..16].copy_from_slice(&self.fdd_size.to_le_bytes());
        hdr[16..20].copy_from_slice(&u32::from(self.geometry.sector_size).to_le_bytes());
        hdr[20..24].copy_from_slice(&u32::from(self.geometry.sectors_per_track).to_le_bytes());
        hdr[24..28].copy_from_slice(&u32::from(self.geometry.sides).to_le_bytes());
        hdr[28..32].copy_from_slice(&u32::from(self.geometry.tracks).to_le_bytes());
        hdr
    }
}

/// Errors produced when parsing, mutating, or flushing an Anex86 `.fdi` image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FdiError {
    /// Input does not begin with a valid `4096`-byte Anex86 `.fdi` header.
    InvalidHeader,
    /// Provided geometry is invalid for an `.fdi` container.
    InvalidGeometry(DiskGeometry),
    /// Sector CHS address is outside the image geometry.
    InvalidAddress { cylinder: u8, head: u8, sector: u8 },
    /// Sector buffer length does not match the image's sector size.
    InvalidSectorLength { actual: usize, expected: usize },
    /// Attempted write or format on a write-protected `.fdi` image.
    WriteProtected,
    /// Underlying [`BlockStorage`] error.
    Storage(StorageError),
}

impl fmt::Display for FdiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => f.write_str("invalid Anex86 .fdi header or truncated image"),
            Self::InvalidGeometry(g) => write!(
                f,
                "invalid .fdi geometry: {}T/{}H/{}S/{}B",
                g.tracks, g.sides, g.sectors_per_track, g.sector_size
            ),
            Self::InvalidAddress {
                cylinder,
                head,
                sector,
            } => write!(
                f,
                "invalid .fdi sector address: C={cylinder} H={head} R={sector}"
            ),
            Self::InvalidSectorLength { actual, expected } => write!(
                f,
                "invalid .fdi sector length: got {actual} bytes, expected {expected}"
            ),
            Self::WriteProtected => f.write_str(".fdi disk image is write-protected"),
            Self::Storage(e) => write!(f, ".fdi storage error: {e}"),
        }
    }
}

impl From<StorageError> for FdiError {
    fn from(value: StorageError) -> Self {
        Self::Storage(value)
    }
}

impl From<FdiError> for DiskError {
    fn from(value: FdiError) -> Self {
        match value {
            FdiError::InvalidHeader => DiskError::InvalidImageSize(0),
            FdiError::InvalidGeometry(g) => DiskError::InvalidGeometry(g),
            FdiError::InvalidAddress {
                cylinder,
                head,
                sector,
            } => DiskError::SectorNotFound {
                cylinder,
                head,
                sector,
            },
            FdiError::InvalidSectorLength { actual, expected } => {
                DiskError::InvalidSectorLength { actual, expected }
            }
            FdiError::WriteProtected => DiskError::WriteProtected,
            FdiError::Storage(e) => DiskError::Storage(e),
        }
    }
}

/// Clean-room writable Anex86 `.fdi` floppy disk container preserving its `4096`-byte header
/// verbatim across sector writes and `flush_to_storage` round-trips.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FdiImage {
    info: FdiHeader,
    header_bytes: Vec<u8>,
    data: Vec<u8>,
    write_protected: bool,
    dirty: bool,
}

impl FdiImage {
    /// Creates a blank formatted `.fdi` image with `geometry`, `fdd_type`, and `filler` byte.
    pub fn new_blank(geometry: DiskGeometry, fdd_type: u32, filler: u8) -> Result<Self, FdiError> {
        if !geometry.is_valid() {
            return Err(FdiError::InvalidGeometry(geometry));
        }
        let fdd_size = geometry.byte_len() as u32;
        let info = FdiHeader {
            fdd_type,
            header_size: FDI_HEADER_SIZE as u32,
            fdd_size,
            geometry,
        };
        let header_bytes = info.to_header_bytes();
        Ok(Self {
            info,
            header_bytes,
            data: vec![filler; fdd_size as usize],
            write_protected: false,
            dirty: false,
        })
    }

    /// Returns `true` when `bytes` begins with a valid Anex86 `.fdi` header matching its payload.
    pub fn looks_like_fdi(bytes: &[u8]) -> bool {
        FdiHeader::parse(bytes, bytes.len() as u64).is_some()
    }

    /// Parses an Anex86 `.fdi` container image from bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self, FdiError> {
        let info = FdiHeader::parse(bytes, bytes.len() as u64).ok_or(FdiError::InvalidHeader)?;
        let hdr_len = info.header_size as usize;
        let data_len = info.fdd_size as usize;
        Ok(Self {
            info,
            header_bytes: bytes[..hdr_len].to_vec(),
            data: bytes[hdr_len..hdr_len + data_len].to_vec(),
            write_protected: false,
            dirty: false,
        })
    }

    /// Loads an `.fdi` image from a [`BlockStorage`] backend, honoring its read-only state.
    pub fn from_storage(storage: &mut dyn BlockStorage) -> Result<Self, FdiError> {
        let bytes = storage.read_all()?;
        let mut img = Self::parse(&bytes)?;
        img.write_protected = !storage.is_writable();
        Ok(img)
    }

    /// Returns the decoded [`FdiHeader`] metadata.
    #[inline]
    pub const fn header(&self) -> FdiHeader {
        self.info
    }

    /// Borrows the preserved `4096`-byte raw `.fdi` header.
    #[inline]
    pub fn header_bytes(&self) -> &[u8] {
        &self.header_bytes
    }

    /// Borrows the raw linear sector payload (`fdd_size` bytes).
    #[inline]
    pub fn data_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Returns this `.fdi` image's physical [`DiskGeometry`].
    #[inline]
    pub const fn geometry(&self) -> DiskGeometry {
        self.info.geometry
    }

    /// Borrows the sector at `(cylinder, head, sector)` (`sector` is 1-based).
    pub fn read_sector(&self, cylinder: u8, head: u8, sector: u8) -> Result<&[u8], FdiError> {
        let off = self
            .info
            .geometry
            .chs_to_offset(cylinder, head, sector)
            .ok_or(FdiError::InvalidAddress {
                cylinder,
                head,
                sector,
            })? as usize;
        let sec_size = usize::from(self.info.geometry.sector_size);
        Ok(&self.data[off..off + sec_size])
    }

    /// Overwrites the sector at `(cylinder, head, sector)` and marks the image dirty.
    pub fn write_sector(
        &mut self,
        cylinder: u8,
        head: u8,
        sector: u8,
        data: &[u8],
    ) -> Result<(), FdiError> {
        if self.write_protected {
            return Err(FdiError::WriteProtected);
        }
        let sec_size = usize::from(self.info.geometry.sector_size);
        if data.len() != sec_size {
            return Err(FdiError::InvalidSectorLength {
                actual: data.len(),
                expected: sec_size,
            });
        }
        let off = self
            .info
            .geometry
            .chs_to_offset(cylinder, head, sector)
            .ok_or(FdiError::InvalidAddress {
                cylinder,
                head,
                sector,
            })? as usize;
        self.data[off..off + sec_size].copy_from_slice(data);
        self.dirty = true;
        Ok(())
    }

    /// Formats all sectors on `(cylinder, head)` with `filler` and marks the image dirty.
    pub fn format_track(&mut self, cylinder: u8, head: u8, filler: u8) -> Result<(), FdiError> {
        if self.write_protected {
            return Err(FdiError::WriteProtected);
        }
        let g = self.info.geometry;
        if cylinder >= g.tracks || head >= g.sides {
            return Err(FdiError::InvalidAddress {
                cylinder,
                head,
                sector: 1,
            });
        }
        let off = g
            .chs_to_offset(cylinder, head, 1)
            .ok_or(FdiError::InvalidAddress {
                cylinder,
                head,
                sector: 1,
            })? as usize;
        let track_len = usize::from(g.sectors_per_track) * usize::from(g.sector_size);
        self.data[off..off + track_len].fill(filler);
        self.dirty = true;
        Ok(())
    }

    #[inline]
    pub const fn is_write_protected(&self) -> bool {
        self.write_protected
    }

    #[inline]
    pub fn set_write_protected(&mut self, protect: bool) {
        self.write_protected = protect;
    }

    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    #[inline]
    pub fn mark_clean(&mut self) {
        self.dirty = false;
    }

    /// Serializes the preserved `4096`-byte header + linear sector data back to `.fdi` bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.header_bytes.len() + self.data.len());
        out.extend_from_slice(&self.header_bytes);
        out.extend_from_slice(&self.data);
        out
    }

    /// Writes modified `.fdi` contents back to `storage`, flushes it, and clears `dirty`.
    pub fn flush_to_storage(&mut self, storage: &mut dyn BlockStorage) -> Result<(), FdiError> {
        if !self.dirty && !storage.is_dirty() {
            return Ok(());
        }
        if !storage.is_writable() {
            return Err(FdiError::Storage(StorageError::ReadOnly));
        }
        let bytes = self.to_bytes();
        let total = storage.len();
        let mut done = 0usize;
        while done < bytes.len() {
            let n = storage.write_at(done as u64, &bytes[done..])?;
            if n == 0 {
                return Err(FdiError::Storage(StorageError::OutOfBounds {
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

impl FloppyDisk for FdiImage {
    #[inline]
    fn geometry(&self) -> DiskGeometry {
        self.info.geometry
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
        let sec_size = usize::from(self.info.geometry.sector_size);
        if out.len() < sec_size {
            return Err(DiskError::InvalidSectorLength {
                actual: out.len(),
                expected: sec_size,
            });
        }
        let sec = FdiImage::read_sector(self, cylinder, head, sector)?;
        out[..sec_size].copy_from_slice(sec);
        Ok(sec_size)
    }

    fn write_sector(
        &mut self,
        cylinder: u8,
        head: u8,
        sector: u8,
        data: &[u8],
    ) -> Result<(), DiskError> {
        FdiImage::write_sector(self, cylinder, head, sector, data).map_err(Into::into)
    }

    fn format_track(&mut self, cylinder: u8, head: u8, filler: u8) -> Result<(), DiskError> {
        FdiImage::format_track(self, cylinder, head, filler).map_err(Into::into)
    }

    fn to_bytes(&self) -> Vec<u8> {
        FdiImage::to_bytes(self)
    }

    fn flush_to_storage(&mut self, storage: &mut dyn BlockStorage) -> Result<(), DiskError> {
        FdiImage::flush_to_storage(self, storage).map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::MemoryBlockStorage;

    #[test]
    fn fdi_1230k_and_1440k_parse_rw_format_and_preserve_header() {
        // 1. FM Towns 1.23M 2HD (77 x 2 x 8 x 1024)
        let mut img =
            FdiImage::new_blank(DiskGeometry::FMTOWNS_1230K, FDI_TYPE_2HD_1230K, 0xE5).unwrap();
        assert_eq!(img.geometry(), DiskGeometry::FMTOWNS_1230K);
        assert_eq!(img.header().header_size, FDI_HEADER_SIZE as u32);
        assert_eq!(img.header().fdd_size, 1_261_568);
        assert_eq!(img.to_bytes().len(), FDI_HEADER_SIZE + 1_261_568);
        assert!(FdiImage::looks_like_fdi(&img.to_bytes()));

        let sec_payload: Vec<u8> = (0..1024).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect();
        img.write_sector(10, 1, 6, &sec_payload).unwrap();
        assert!(img.is_dirty());
        assert_eq!(img.read_sector(10, 1, 6).unwrap(), &sec_payload[..]);

        // Preserve custom comment bytes inside the 4096-byte header across parse/flush.
        let mut raw = img.to_bytes();
        raw[0x40..0x48].copy_from_slice(b"FMTOWNS!");
        let mut store = MemoryBlockStorage::new_writable(raw);
        let mut parsed = FdiImage::from_storage(&mut store).unwrap();
        assert_eq!(&parsed.header_bytes()[0x40..0x48], b"FMTOWNS!");
        assert_eq!(parsed.read_sector(10, 1, 6).unwrap(), &sec_payload[..]);

        parsed.format_track(12, 0, 0x5A).unwrap();
        parsed.flush_to_storage(&mut store).unwrap();
        assert!(!parsed.is_dirty());
        assert_eq!(&store.as_slice()[0x40..0x48], b"FMTOWNS!");

        // Write-protect enforcement
        parsed.set_write_protected(true);
        assert_eq!(
            parsed.write_sector(0, 0, 1, &sec_payload),
            Err(FdiError::WriteProtected)
        );
        assert_eq!(
            parsed.format_track(0, 0, 0x00),
            Err(FdiError::WriteProtected)
        );

        // 2. FM Towns / PC 1.44M 2HD (80 x 2 x 18 x 512)
        let img144 =
            FdiImage::new_blank(DiskGeometry::DOS_1440K, FDI_TYPE_2HD_1440K, 0x00).unwrap();
        assert_eq!(img144.to_bytes().len(), FDI_HEADER_SIZE + 1_474_560);
        let parsed144 = FdiImage::parse(&img144.to_bytes()).unwrap();
        assert_eq!(parsed144.geometry(), DiskGeometry::DOS_1440K);
        assert_eq!(parsed144.header().fdd_type, FDI_TYPE_2HD_1440K);
    }
}
