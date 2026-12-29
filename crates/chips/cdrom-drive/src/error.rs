// SPDX-License-Identifier: MIT
//! Error types returned by optical disc parsers, codecs, filesystems, and drive trays.

use alloc::string::String;
use core::fmt;
use wasmulator_core_api::StorageError;

/// Unified error type for `wasmulator-cdrom-drive`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CdError {
    /// Underlying [`wasmulator_core_api::BlockStorage`] error.
    Storage(StorageError),
    /// Requested logical block address is outside the disc's addressable range.
    OutOfBounds { lba: u32, total_sectors: u32 },
    /// Malformed or unrecognized container, cue sheet, GDI, header, or metadata.
    InvalidFormat(String),
    /// Container requests an unsupported compression codec.
    UnsupportedCodec(String),
    /// Compressed stream, checksum, or sector structure is corrupted.
    CorruptedData(String),
    /// Requested track number does not exist on the disc.
    InvalidTrack(u8),
    /// Sector at `lba` does not carry 2048-byte Mode 1 / Mode 2 Form 1 user data.
    NotDataSector { lba: u32 },
    /// File or directory path not found in ISO9660 filesystem.
    NotFound(String),
    /// No disc is mounted in the tray.
    NoDisc,
    /// Drive lid is currently open; media cannot be read until closed.
    LidOpen,
    /// CHD image requires a parent diff image that was not supplied.
    ParentChdRequired,
    /// Invalid disc slot index in multi-disc tray.
    InvalidSlot { slot: usize, count: usize },
}

impl From<StorageError> for CdError {
    #[inline]
    fn from(err: StorageError) -> Self {
        Self::Storage(err)
    }
}

impl fmt::Display for CdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(e) => write!(f, "CD storage error: {e}"),
            Self::OutOfBounds { lba, total_sectors } => {
                write!(
                    f,
                    "CD LBA {lba} out of bounds (total_sectors={total_sectors})"
                )
            }
            Self::InvalidFormat(msg) => write!(f, "invalid CD image format: {msg}"),
            Self::UnsupportedCodec(msg) => write!(f, "unsupported CHD codec: {msg}"),
            Self::CorruptedData(msg) => write!(f, "corrupted CD/CHD data: {msg}"),
            Self::InvalidTrack(t) => write!(f, "invalid CD track number: {t}"),
            Self::NotDataSector { lba } => {
                write!(f, "sector at LBA {lba} is not a 2048-byte data sector")
            }
            Self::NotFound(path) => write!(f, "ISO9660 entry not found: {path}"),
            Self::NoDisc => f.write_str("no disc inserted in CD tray"),
            Self::LidOpen => f.write_str("CD drive lid is open"),
            Self::ParentChdRequired => f.write_str("CHD delta image requires a parent CHD"),
            Self::InvalidSlot { slot, count } => {
                write!(f, "invalid disc tray slot {slot} (disc count={count})")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for CdError {}
