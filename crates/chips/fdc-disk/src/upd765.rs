// SPDX-License-Identifier: MIT
//! Clean-room standalone NEC uPD765A / Intel 8272A Floppy Disk Controller.
//!
//! Designed for direct reuse across Japanese retro PC systems:
//! - NEC PC-8801 Sub-CPU (`$FA`/`$FB`, Non-DMA mode with per-byte `INT` and 2× 5.25" drives)
//! - Sharp X68000 (DMA mode with 2HD `.xdf`/`.d88` drives)
//! - NEC PC-9801 (DMA mode with up to 4× 2HD/2DD drives)
//!
//! Features:
//! - `#![no_std]` (`extern crate alloc`), `#![forbid(unsafe_code)]`, zero heap allocation in hot
//!   register, DMA, and clock-stepping loops.
//! - Supports up to 4 drives (`0..4`), mounting writable `.dim` (Sharp X68000 DIFC),
//!   `.d88`/`.d77` archives (auto-detected by header/structure), or raw `.dsk`/`.xdf` images via
//!   `Box<dyn BlockStorage>`, with hot-swap, virtual write-protect, multi-disk `.d88` selection,
//!   and `flush()` persistence.
//! - Complete NEC uPD765A / Intel 8272A command set (15 commands + Invalid):
//!   `Read Diagnostic (0x02)`, `Specify (0x03)`, `Sense Drive Status (0x04)`,
//!   `Write Data (0x05)`, `Read Data (0x06)`, `Recalibrate (0x07)`,
//!   `Sense Interrupt Status (0x08)`, `Write Deleted Data (0x09)`, `Read ID (0x0A)`,
//!   `Read Deleted Data (0x0C)`, `Format Track (0x0D)`, `Seek (0x0F)`,
//!   `Scan Equal (0x11)`, `Scan Low or Equal (0x19)`, `Scan High or Equal (0x1D)`.
//! - Authentic DMA (`DRQ` + `dma_read_byte`/`dma_write_byte`) and Non-DMA (`EXM` + per-byte
//!   `IRQ` when `ND=1` in `Specify`) execution, `TC` termination, realistic seek/rotation timing,
//!   and compact deterministic `serde` SaveState snapshots ([`Upd765Snapshot`]) excluding raw disk
//!   image bytes.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, StorageError};

use crate::d88::{
    sector_status, D88Disk, D88Error, D88Image, D88MediaType, D88Sector, D88_DENSITY_FM,
    D88_DENSITY_MFM, D88_LEGACY_HEADER_SIZE, D88_WRITE_PROTECT_FLAG,
};
use crate::dim::{DimError, DimImage, DimMediaType, DIM_HEADER_SIZE};
use crate::disk::{DiskError, DiskGeometry, MAX_PHYSICAL_TRACK};
use crate::fdi::{FdiHeader, FDI_HEADER_SIZE};
use crate::wd2793::MotorState;
use crate::xdf::{XdfError, XdfImage, XDF_GEOMETRY};
use crate::SnapshotError;

/// Maximum number of drives supported by NEC uPD765A / Intel 8272A (`US = 0..=3`).
pub const MAX_UPD765_DRIVES: usize = 4;

/// Maximum sector byte size supported in the zero-allocation transfer buffer (`N = 0..=6`: 8 KiB).
pub const MAX_UPD765_SECTOR_SIZE: usize = 8192;

/// Default controller clock frequency in Hz (`4.0 MHz`, PC-8801 Sub-CPU Z80).
pub const UPD765_DEFAULT_CLOCK_HZ: u32 = 4_000_000;

/// Maximum step pulses issued by a single uPD765A `Recalibrate` command.
pub const RECALIBRATE_MAX_STEPS: u8 = 77;

/// Maximum number of sectors formatted in one `Format Track` command (fixed zero-alloc staging).
const MAX_FORMAT_SECTORS: usize = 64;

/// Capacity of the raw-disk deleted-DAM bitset (`96 * 64 = 6144` sectors; covers up to 2.88M ED 5760).
const RAW_DELETED_BITSET_WORDS: usize = 96;

/// Upper size guard for auto-probing `.d88` archives via `read_all()` (32 MiB).
const MAX_D88_ARCHIVE_BYTES: u64 = 32 * 1024 * 1024;

/// Standard Japanese X68000 / PC-9801 2HD `.xdf` geometry (`77 × 2 × 8 × 1024` = 1,261,568 B).
pub const GEOM_XDF_2HD_1250K: DiskGeometry = DiskGeometry {
    tracks: 77,
    sides: 2,
    sectors_per_track: 8,
    sector_size: 1024,
};

/// Standard PC-8801 / PC-9801 77-track 15-sector 2HD geometry (`77 × 2 × 15 × 512` = 1,182,720 B).
pub const GEOM_2HD_77X15: DiskGeometry = DiskGeometry {
    tracks: 77,
    sides: 2,
    sectors_per_track: 15,
    sector_size: 512,
};

/// Standard 80-track 15-sector 2HD geometry (`80 × 2 × 15 × 512` = 1,228,800 B).
pub const GEOM_2HD_80X15: DiskGeometry = DiskGeometry {
    tracks: 80,
    sides: 2,
    sectors_per_track: 15,
    sector_size: 512,
};

/// Standard PC-8801 2D raw geometry (`40 × 2 × 16 × 256` = 327,680 B).
pub const GEOM_PC88_2D_320K: DiskGeometry = DiskGeometry {
    tracks: 40,
    sides: 2,
    sectors_per_track: 16,
    sector_size: 256,
};

/// Standard PC-8801 2DD raw geometry (`80 × 2 × 16 × 256` = 655,360 B).
pub const GEOM_PC88_2DD_640K: DiskGeometry = DiskGeometry {
    tracks: 80,
    sides: 2,
    sectors_per_track: 16,
    sector_size: 256,
};

/// Standard IBM PC / MS-DOS 160 KiB `.img`/`.ima` geometry (`40 × 1 × 8 × 512` = 163,840 B).
pub const GEOM_DOS_160K: DiskGeometry = DiskGeometry::DOS_160K;
/// Standard IBM PC / MS-DOS 180 KiB `.img`/`.ima` geometry (`40 × 1 × 9 × 512` = 184,320 B).
pub const GEOM_DOS_180K: DiskGeometry = DiskGeometry::DOS_180K;
/// Standard IBM PC / MS-DOS 320 KiB `.img`/`.ima` geometry (`40 × 2 × 8 × 512` = 327,680 B).
pub const GEOM_DOS_320K: DiskGeometry = DiskGeometry::DOS_320K;
/// Standard IBM PC / MS-DOS 360 KiB `.img`/`.ima` geometry (`40 × 2 × 9 × 512` = 368,640 B).
pub const GEOM_DOS_360K: DiskGeometry = DiskGeometry::DOS_360K;
/// Standard IBM PC / MS-DOS 720 KiB `.img`/`.ima` geometry (`80 × 2 × 9 × 512` = 737,280 B).
pub const GEOM_DOS_720K: DiskGeometry = DiskGeometry::DOS_720K;
/// Standard IBM PC / MS-DOS 1.2 MiB `.img`/`.ima` geometry (`80 × 2 × 15 × 512` = 1,228,800 B).
pub const GEOM_DOS_1200K: DiskGeometry = DiskGeometry::DOS_1200K;
/// Standard IBM PC / MS-DOS 1.44 MiB `.img`/`.ima` geometry (`80 × 2 × 18 × 512` = 1,474,560 B).
pub const GEOM_DOS_1440K: DiskGeometry = DiskGeometry::DOS_1440K;
/// Standard IBM PC / MS-DOS 2.88 MiB `.img`/`.ima` geometry (`80 × 2 × 36 × 512` = 2,949,120 B).
pub const GEOM_DOS_2880K: DiskGeometry = DiskGeometry::DOS_2880K;
/// Standard Fujitsu FM Towns 1.23 MiB `.bin` 2HD geometry (`77 × 2 × 8 × 1024` = 1,261,568 B).
pub const GEOM_FMTOWNS_1230K: DiskGeometry = DiskGeometry::FMTOWNS_1230K;
/// Standard Fujitsu FM Towns 1.18 MiB `.bin` 2HD geometry (`77 × 2 × 15 × 512` = 1,182,720 B).
pub const GEOM_FMTOWNS_1180K: DiskGeometry = DiskGeometry::FMTOWNS_1180K;
/// Standard Fujitsu FM Towns 1.44 MiB `.bin` 2HD geometry (`80 × 2 × 18 × 512` = 1,474,560 B).
pub const GEOM_FMTOWNS_1440K: DiskGeometry = DiskGeometry::FMTOWNS_1440K;

/// Main Status Register (`MSR`) bitmasks.
pub mod msr {
    /// Bit 0: Drive 0 busy (in seek / recalibrate).
    pub const D0_BUSY: u8 = 0x01;
    /// Bit 1: Drive 1 busy (in seek / recalibrate).
    pub const D1_BUSY: u8 = 0x02;
    /// Bit 2: Drive 2 busy (in seek / recalibrate).
    pub const D2_BUSY: u8 = 0x04;
    /// Bit 3: Drive 3 busy (in seek / recalibrate).
    pub const D3_BUSY: u8 = 0x08;
    /// Bit 4: FDC Command Busy (command / execution / result phase active).
    pub const CB: u8 = 0x10;
    /// Bit 5: Non-DMA Execution Mode active.
    pub const EXM: u8 = 0x20;
    /// Bit 6: Data Input/Output direction (`1` = FDC -> CPU, `0` = CPU -> FDC).
    pub const DIO: u8 = 0x40;
    /// Bit 7: Request for Master (Data register ready for CPU transfer).
    pub const RQM: u8 = 0x80;
}

/// Status Register 0 (`ST0`) bitmasks.
pub mod st0 {
    /// Bits 7..=6 = `00`: Normal termination of command.
    pub const IC_NORMAL: u8 = 0x00;
    /// Bits 7..=6 = `01`: Abnormal termination of command.
    pub const IC_ABNORMAL: u8 = 0x40;
    /// Bits 7..=6 = `10`: Invalid command issued.
    pub const IC_INVALID: u8 = 0x80;
    /// Bits 7..=6 = `11`: Abnormal termination due to Ready state change.
    pub const IC_READY_CHANGE: u8 = 0xC0;
    /// Bit 5: Seek End.
    pub const SE: u8 = 0x20;
    /// Bit 4: Equipment Check (Track 00 not reached within 77 steps).
    pub const EC: u8 = 0x10;
    /// Bit 3: Not Ready.
    pub const NR: u8 = 0x08;
    /// Bit 2: Head Address at interrupt.
    pub const HD: u8 = 0x04;
}

/// Status Register 1 (`ST1`) bitmasks.
pub mod st1 {
    /// Bit 7: End of Cylinder (sector exceeded `EOT` without Terminal Count).
    pub const EN: u8 = 0x80;
    /// Bit 5: Data Error (CRC error in ID or Data field).
    pub const DE: u8 = 0x20;
    /// Bit 4: Overrun / Underrun.
    pub const OR: u8 = 0x10;
    /// Bit 2: No Data (requested sector ID not found).
    pub const ND: u8 = 0x04;
    /// Bit 1: Not Writable (write-protected disk).
    pub const NW: u8 = 0x02;
    /// Bit 0: Missing Address Mark.
    pub const MA: u8 = 0x01;
}

/// Status Register 2 (`ST2`) bitmasks.
pub mod st2 {
    /// Bit 6: Control Mark (deleted DAM during Read Data or normal DAM during Read Deleted).
    pub const CM: u8 = 0x40;
    /// Bit 5: Data Error in Data field (CRC error in data field).
    pub const DD: u8 = 0x20;
    /// Bit 4: Wrong Cylinder (track ID `C` differs from command `C`).
    pub const WC: u8 = 0x10;
    /// Bit 3: Scan Equal Hit (all non-`0xFF` bytes matched identically).
    pub const SH: u8 = 0x08;
    /// Bit 2: Scan Not Satisfied.
    pub const SN: u8 = 0x04;
    /// Bit 1: Bad Cylinder (cylinder ID `0xFF` encountered).
    pub const BC: u8 = 0x02;
    /// Bit 0: Missing Address Mark in Data field.
    pub const MD: u8 = 0x01;
}

/// Status Register 3 (`ST3`) bitmasks.
pub mod st3 {
    /// Bit 7: Fault.
    pub const FT: u8 = 0x80;
    /// Bit 6: Write Protected.
    pub const WP: u8 = 0x40;
    /// Bit 5: Ready.
    pub const RY: u8 = 0x20;
    /// Bit 4: Track 00.
    pub const T0: u8 = 0x10;
    /// Bit 3: Two-Sided.
    pub const TS: u8 = 0x08;
    /// Bit 2: Head Address.
    pub const HD: u8 = 0x04;
}

/// Errors returned by [`Upd765`] drive mount, media selection, and flush operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Upd765Error {
    /// Drive index outside `0..MAX_UPD765_DRIVES`.
    InvalidDrive(usize),
    /// Drive does not contain a `.d88` image (e.g. when selecting a multi-disk slot).
    NotD88Media(usize),
    /// `.d88` container parse, mutation, or flush error.
    D88(D88Error),
    /// `.dim` container parse, mutation, or flush error.
    Dim(DimError),
    /// `.xdf` container parse, mutation, or flush error.
    Xdf(XdfError),
    /// Raw `.dsk`/`.xdf` geometry or storage error.
    Disk(DiskError),
}

impl fmt::Display for Upd765Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDrive(d) => write!(f, "invalid uPD765A drive index {d} (valid: 0..4)"),
            Self::NotD88Media(d) => write!(f, "drive {d} does not contain a .d88 archive"),
            Self::D88(e) => write!(f, "uPD765A .d88 error: {e}"),
            Self::Dim(e) => write!(f, "uPD765A .dim error: {e}"),
            Self::Xdf(e) => write!(f, "uPD765A .xdf error: {e}"),
            Self::Disk(e) => write!(f, "uPD765A disk error: {e}"),
        }
    }
}

impl From<D88Error> for Upd765Error {
    fn from(value: D88Error) -> Self {
        Self::D88(value)
    }
}

impl From<DimError> for Upd765Error {
    fn from(value: DimError) -> Self {
        Self::Dim(value)
    }
}

impl From<XdfError> for Upd765Error {
    fn from(value: XdfError) -> Self {
        Self::Xdf(value)
    }
}

impl From<DiskError> for Upd765Error {
    fn from(value: DiskError) -> Self {
        Self::Disk(value)
    }
}

impl From<StorageError> for Upd765Error {
    fn from(value: StorageError) -> Self {
        Self::Disk(DiskError::Storage(value))
    }
}

/// Detected media format mounted in a [`Upd765`] drive slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Upd765MediaKind {
    /// Writable `.d88`/`.d77` track/sector container.
    D88(D88MediaType),
    /// Writable Sharp X68000 `.dim` (DIFC.X) container.
    Dim(DimMediaType),
    /// Writable Sharp X68000 2HD `.xdf` container.
    Xdf,
    /// Raw sector-sequential `.dsk`/`.xdf` image with fixed CHS geometry.
    Raw(DiskGeometry),
}

struct RawDriveMedia {
    storage: Box<dyn BlockStorage>,
    geometry: DiskGeometry,
    /// Byte offset to sector 0 (`0` for flat raw `.img`/`.ima`/`.bin`/`.dsk`, `4096` for `.fdi`).
    data_offset: u64,
    /// Parsed Anex86 `.fdi` header when backed by an `.fdi` container.
    fdi_header: Option<FdiHeader>,
    deleted_marks: [u64; RAW_DELETED_BITSET_WORDS],
    dirty: bool,
}

enum DriveMedia {
    D88 {
        image: D88Image,
        storage: Option<Box<dyn BlockStorage>>,
    },
    Dim {
        image: DimImage,
        storage: Option<Box<dyn BlockStorage>>,
        deleted_marks: [u64; RAW_DELETED_BITSET_WORDS],
    },
    Xdf {
        image: XdfImage,
        storage: Option<Box<dyn BlockStorage>>,
        deleted_marks: [u64; RAW_DELETED_BITSET_WORDS],
    },
    Raw(Box<RawDriveMedia>),
}

/// Serializable mechanical/metadata state for one [`Upd765`] drive (excludes disk image bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Upd765DriveSnapshot {
    pub current_track: u8,
    pub rotational_index: u16,
    pub disk_changed: bool,
    pub force_write_protect: bool,
    pub selected_d88_disk: u16,
    pub raw_deleted_sectors: Vec<u16>,
}

struct Upd765Drive {
    media: Option<DriveMedia>,
    current_track: u8,
    rotational_index: usize,
    disk_changed: bool,
    force_write_protect: bool,
}

impl Upd765Drive {
    const fn new() -> Self {
        Self {
            media: None,
            current_track: 0,
            rotational_index: 0,
            disk_changed: false,
            force_write_protect: false,
        }
    }

    #[inline]
    fn is_mounted(&self) -> bool {
        self.media.is_some()
    }

    #[inline]
    fn media_kind(&self) -> Option<Upd765MediaKind> {
        match self.media.as_ref()? {
            DriveMedia::D88 { image, .. } => Some(Upd765MediaKind::D88(image.media_type())),
            DriveMedia::Dim { image, .. } => Some(Upd765MediaKind::Dim(image.media_type())),
            DriveMedia::Xdf { .. } => Some(Upd765MediaKind::Xdf),
            DriveMedia::Raw(raw) => Some(Upd765MediaKind::Raw(raw.geometry)),
        }
    }

    #[inline]
    fn is_high_density(&self) -> bool {
        match self.media.as_ref() {
            Some(DriveMedia::D88 { image, .. }) => image.media_type().is_high_density(),
            Some(DriveMedia::Dim { image, .. }) => image.media_type().is_high_density(),
            Some(DriveMedia::Xdf { .. }) => true,
            Some(DriveMedia::Raw(raw)) => raw.geometry.byte_len() >= 1_000_000,
            None => false,
        }
    }

    #[inline]
    fn is_extra_high_density(&self) -> bool {
        matches!(
            self.media.as_ref(),
            Some(DriveMedia::Raw(raw)) if raw.geometry.byte_len() >= 2_000_000
        )
    }

    #[inline]
    fn is_two_sided(&self) -> bool {
        match self.media.as_ref() {
            Some(DriveMedia::D88 { image, .. }) => image.media_type().is_two_sided(),
            Some(DriveMedia::Dim { image, .. }) => image.media_type().is_two_sided(),
            Some(DriveMedia::Xdf { .. }) => true,
            Some(DriveMedia::Raw(raw)) => raw.geometry.sides >= 2,
            None => false,
        }
    }

    #[inline]
    fn is_write_protected(&self) -> bool {
        if self.force_write_protect {
            return true;
        }
        match self.media.as_ref() {
            Some(DriveMedia::D88 { image, storage }) => {
                image.is_write_protected() || storage.as_ref().is_some_and(|s| !s.is_writable())
            }
            Some(DriveMedia::Dim { image, storage, .. }) => {
                image.is_write_protected() || storage.as_ref().is_some_and(|s| !s.is_writable())
            }
            Some(DriveMedia::Xdf { image, storage, .. }) => {
                image.is_write_protected() || storage.as_ref().is_some_and(|s| !s.is_writable())
            }
            Some(DriveMedia::Raw(raw)) => !raw.storage.is_writable(),
            None => false,
        }
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        match self.media.as_ref() {
            Some(DriveMedia::D88 { image, storage }) => {
                image.is_dirty() || storage.as_ref().is_some_and(|s| s.is_dirty())
            }
            Some(DriveMedia::Dim { image, storage, .. }) => {
                image.is_dirty() || storage.as_ref().is_some_and(|s| s.is_dirty())
            }
            Some(DriveMedia::Xdf { image, storage, .. }) => {
                image.is_dirty() || storage.as_ref().is_some_and(|s| s.is_dirty())
            }
            Some(DriveMedia::Raw(raw)) => raw.dirty || raw.storage.is_dirty(),
            None => false,
        }
    }

    fn flush(&mut self) -> Result<(), Upd765Error> {
        match self.media.as_mut() {
            Some(DriveMedia::D88 { image, storage }) => {
                if let Some(store) = storage.as_mut() {
                    image.flush_to_storage(store.as_mut())?;
                }
                Ok(())
            }
            Some(DriveMedia::Dim { image, storage, .. }) => {
                if let Some(store) = storage.as_mut() {
                    image.flush_to_storage(store.as_mut())?;
                }
                Ok(())
            }
            Some(DriveMedia::Xdf { image, storage, .. }) => {
                if let Some(store) = storage.as_mut() {
                    image.flush_to_storage(store.as_mut())?;
                }
                Ok(())
            }
            Some(DriveMedia::Raw(raw)) => {
                raw.storage.flush()?;
                raw.dirty = false;
                Ok(())
            }
            None => Ok(()),
        }
    }

    fn eject(&mut self) -> Option<Box<dyn BlockStorage>> {
        if self.is_dirty() {
            let _ = self.flush();
        }
        self.disk_changed = true;
        self.rotational_index = 0;
        match self.media.take() {
            Some(DriveMedia::D88 { storage, .. }) => storage,
            Some(DriveMedia::Dim { storage, .. }) => storage,
            Some(DriveMedia::Xdf { storage, .. }) => storage,
            Some(DriveMedia::Raw(raw)) => Some(raw.storage),
            None => None,
        }
    }

    #[inline]
    const fn at_track0(&self) -> bool {
        self.current_track == 0
    }

    fn step_head(&mut self, inward: bool) {
        if inward {
            if self.current_track < MAX_PHYSICAL_TRACK {
                self.current_track += 1;
            }
        } else {
            self.current_track = self.current_track.saturating_sub(1);
        }
        if self.media.is_some() {
            self.disk_changed = false;
        }
    }

    #[inline]
    fn bitset_get(marks: &[u64; RAW_DELETED_BITSET_WORDS], idx: usize) -> bool {
        let word = idx / 64;
        if word < RAW_DELETED_BITSET_WORDS {
            (marks[word] & (1u64 << (idx % 64))) != 0
        } else {
            false
        }
    }

    #[inline]
    fn bitset_set(marks: &mut [u64; RAW_DELETED_BITSET_WORDS], idx: usize, deleted: bool) {
        let word = idx / 64;
        if word < RAW_DELETED_BITSET_WORDS {
            let mask = 1u64 << (idx % 64);
            if deleted {
                marks[word] |= mask;
            } else {
                marks[word] &= !mask;
            }
        }
    }

    fn raw_is_deleted(
        geometry: DiskGeometry,
        deleted_marks: &[u64; RAW_DELETED_BITSET_WORDS],
        track: u8,
        side: u8,
        sector: u8,
    ) -> bool {
        let Some(lba) = geometry.chs_to_lba(track, side, sector) else {
            return false;
        };
        Self::bitset_get(deleted_marks, lba as usize)
    }

    fn raw_set_deleted(
        geometry: DiskGeometry,
        deleted_marks: &mut [u64; RAW_DELETED_BITSET_WORDS],
        track: u8,
        side: u8,
        sector: u8,
        deleted: bool,
    ) {
        let Some(lba) = geometry.chs_to_lba(track, side, sector) else {
            return;
        };
        Self::bitset_set(deleted_marks, lba as usize, deleted);
    }

    fn save_snapshot(&self) -> Upd765DriveSnapshot {
        let mut selected_d88_disk = 0u16;
        let mut raw_deleted_sectors = Vec::new();
        let mut collect_marks = |marks: &[u64; RAW_DELETED_BITSET_WORDS]| {
            for (w_idx, &word) in marks.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                for bit in 0..64 {
                    if (word & (1u64 << bit)) != 0 {
                        raw_deleted_sectors.push((w_idx * 64 + bit) as u16);
                    }
                }
            }
        };
        match self.media.as_ref() {
            Some(DriveMedia::D88 { image, .. }) => {
                selected_d88_disk = image.selected_disk_index().min(usize::from(u16::MAX)) as u16;
            }
            Some(DriveMedia::Dim { deleted_marks, .. }) => collect_marks(deleted_marks),
            Some(DriveMedia::Xdf { deleted_marks, .. }) => collect_marks(deleted_marks),
            Some(DriveMedia::Raw(raw)) => collect_marks(&raw.deleted_marks),
            None => {}
        }
        Upd765DriveSnapshot {
            current_track: self.current_track,
            rotational_index: self.rotational_index.min(usize::from(u16::MAX)) as u16,
            disk_changed: self.disk_changed,
            force_write_protect: self.force_write_protect,
            selected_d88_disk,
            raw_deleted_sectors,
        }
    }

    fn load_snapshot(&mut self, snap: &Upd765DriveSnapshot) {
        self.current_track = snap.current_track.min(MAX_PHYSICAL_TRACK);
        self.rotational_index = usize::from(snap.rotational_index);
        self.disk_changed = snap.disk_changed;
        self.force_write_protect = snap.force_write_protect;
        let restore_marks = |marks: &mut [u64; RAW_DELETED_BITSET_WORDS]| {
            *marks = [0u64; RAW_DELETED_BITSET_WORDS];
            for &lba in &snap.raw_deleted_sectors {
                Self::bitset_set(marks, usize::from(lba), true);
            }
        };
        match self.media.as_mut() {
            Some(DriveMedia::D88 { image, .. }) => {
                let idx = usize::from(snap.selected_d88_disk);
                if idx < image.disk_count() {
                    let _ = image.select_disk(idx);
                }
            }
            Some(DriveMedia::Dim { deleted_marks, .. }) => restore_marks(deleted_marks),
            Some(DriveMedia::Xdf { deleted_marks, .. }) => restore_marks(deleted_marks),
            Some(DriveMedia::Raw(raw)) => restore_marks(&mut raw.deleted_marks),
            None => {}
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Upd765Phase {
    Idle,
    Command,
    Execution,
    Result,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SeekOp {
    recalibrate: bool,
    head: u8,
    target_track: u8,
    steps_remaining: u8,
    timer: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum ScanMode {
    Equal,
    LowOrEqual,
    HighOrEqual,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum ScanRelation {
    Equal,
    DiskLess,
    DiskGreater,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum ExecKind {
    ReadData { deleted_cmd: bool },
    ReadDiagnostic,
    WriteData { deleted_cmd: bool },
    ReadId,
    FormatTrack,
    Scan { mode: ScanMode },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ExecState {
    kind: ExecKind,
    mt: bool,
    mf: bool,
    sk: bool,
    unit: u8,
    head: u8,
    c: u8,
    h: u8,
    r: u8,
    n: u8,
    eot: u8,
    gpl: u8,
    dtl: u8,
    format_n: u8,
    format_sc: u8,
    format_filler: u8,
    format_id_buf: [u8; 4],
    format_id_pos: u8,
    format_id_count: u8,
    /// Matched physical sector index on `.d88` for direct in-place writes.
    matched_sector_idx: u16,
    /// Rotational cursor and counter for `Read Diagnostic`.
    diag_sector_idx: u16,
    diag_sectors_done: u16,
    /// Byte-stream comparison state for `Scan` commands.
    scan_rel: ScanRelation,
    sectors_transferred: u16,
    waiting_spinup: bool,
    byte_ready: bool,
    in_sector_gap: bool,
    tc_latched: bool,
    stop_after_sector: bool,
    pending_data_crc_error: bool,
    byte_timer: u32,
    overrun_timer: u32,
    st0: u8,
    st1: u8,
    st2: u8,
}

impl ExecState {
    #[inline]
    const fn is_fdc_to_host(&self) -> bool {
        matches!(
            self.kind,
            ExecKind::ReadData { .. } | ExecKind::ReadDiagnostic
        )
    }
}

/// Complete deterministic SaveState snapshot for [`Upd765`] (excludes mounted disk image bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Upd765Snapshot {
    pub clock_hz: u32,
    pub active_drives: u8,
    pub srt: u8,
    pub hut: u8,
    pub hlt: u8,
    pub non_dma: bool,
    pub pcn: [u8; MAX_UPD765_DRIVES],
    pub drive_busy: u8,
    seek_ops: [Option<SeekOp>; MAX_UPD765_DRIVES],
    pub int_queue: Vec<(u8, u8)>,
    pub data_irq: bool,
    pub result_irq: bool,
    pub seek_irq: bool,
    pub motor_states: [MotorState; MAX_UPD765_DRIVES],
    pub motor_spinup_cycles: u32,
    pub index_cycle_counter: u32,
    phase: Upd765Phase,
    pub cmd_buf: [u8; 9],
    pub cmd_len: u8,
    pub cmd_expected: u8,
    pub res_buf: [u8; 7],
    pub res_pos: u8,
    pub res_len: u8,
    exec: Option<ExecState>,
    pub format_ids: Vec<[u8; 4]>,
    pub transfer_buf: Vec<u8>,
    pub transfer_pos: usize,
    pub transfer_len: usize,
    pub drives: [Upd765DriveSnapshot; MAX_UPD765_DRIVES],
}

/// Standalone clean-room NEC uPD765A / Intel 8272A Floppy Disk Controller.
pub struct Upd765 {
    clock_hz: u32,
    active_drives: usize,
    srt: u8,
    hut: u8,
    hlt: u8,
    non_dma: bool,
    pcn: [u8; MAX_UPD765_DRIVES],
    drive_busy: u8,
    seek_ops: [Option<SeekOp>; MAX_UPD765_DRIVES],
    /// Fixed-size FIFO of up to 4 pending `(ST0, PCN)` interrupts (zero heap alloc).
    int_queue: [(u8, u8); MAX_UPD765_DRIVES],
    int_queue_len: u8,
    /// Per-byte IRQ raised when `RQM=1` in Non-DMA Execution Phase (`ND=1`).
    data_irq: bool,
    /// Completion IRQ raised upon entering Result Phase of data/ID/format/scan commands.
    result_irq: bool,
    /// Async Seek / Recalibrate / Reset interrupt pending until drained by `Sense Interrupt Status`.
    seek_irq: bool,
    motor_states: [MotorState; MAX_UPD765_DRIVES],
    motor_spinup_cycles: u32,
    index_cycle_counter: u32,
    phase: Upd765Phase,
    cmd_buf: [u8; 9],
    cmd_len: u8,
    cmd_expected: u8,
    res_buf: [u8; 7],
    res_pos: u8,
    res_len: u8,
    exec: Option<ExecState>,
    format_ids: [[u8; 4]; MAX_FORMAT_SECTORS],
    transfer_buf: [u8; MAX_UPD765_SECTOR_SIZE],
    transfer_pos: usize,
    transfer_len: usize,
    drives: [Upd765Drive; MAX_UPD765_DRIVES],
}

impl Default for Upd765 {
    fn default() -> Self {
        Self::new()
    }
}

impl Upd765 {
    /// Creates a new NEC uPD765A controller clocked at `4.0 MHz` with 4 active drive slots.
    pub fn new() -> Self {
        Self::with_config(UPD765_DEFAULT_CLOCK_HZ, MAX_UPD765_DRIVES)
    }

    /// Creates a new NEC uPD765A controller with an explicit clock frequency (in Hz) and 4 drives.
    pub fn with_clock(clock_hz: u32) -> Self {
        Self::with_config(clock_hz, MAX_UPD765_DRIVES)
    }

    /// Creates a new NEC uPD765A controller with explicit clock frequency and active drive count
    /// (`1..=4`; e.g., `2` for PC-8801 dual 5.25" FDD unit, `4` for X68000 / PC-9801).
    pub fn with_config(clock_hz: u32, active_drives: usize) -> Self {
        let clk = clock_hz.max(100_000);
        let drv_count = active_drives.clamp(1, MAX_UPD765_DRIVES);
        Self {
            clock_hz: clk,
            active_drives: drv_count,
            srt: 0x0D, // 3 ms default step rate
            hut: 0x0F,
            hlt: 0x01,
            non_dma: false, // Power-on silicon default: DMA mode until Specify(ND=1)
            pcn: [0; MAX_UPD765_DRIVES],
            drive_busy: 0,
            seek_ops: [None; MAX_UPD765_DRIVES],
            int_queue: [(0, 0); MAX_UPD765_DRIVES],
            int_queue_len: 0,
            data_irq: false,
            result_irq: false,
            seek_irq: false,
            motor_states: [MotorState::Off; MAX_UPD765_DRIVES],
            motor_spinup_cycles: ms_to_cycles(clk, 5),
            index_cycle_counter: 0,
            phase: Upd765Phase::Idle,
            cmd_buf: [0; 9],
            cmd_len: 0,
            cmd_expected: 0,
            res_buf: [0; 7],
            res_pos: 0,
            res_len: 0,
            exec: None,
            format_ids: [[0; 4]; MAX_FORMAT_SECTORS],
            transfer_buf: [0; MAX_UPD765_SECTOR_SIZE],
            transfer_pos: 0,
            transfer_len: 0,
            drives: [
                Upd765Drive::new(),
                Upd765Drive::new(),
                Upd765Drive::new(),
                Upd765Drive::new(),
            ],
        }
    }

    /// Performs a clean controller reset to idle while preserving mounted disks.
    pub fn reset(&mut self) {
        self.srt = 0x0D;
        self.hut = 0x0F;
        self.hlt = 0x01;
        self.non_dma = false;
        self.pcn = [0; MAX_UPD765_DRIVES];
        self.drive_busy = 0;
        self.seek_ops = [None; MAX_UPD765_DRIVES];
        self.int_queue = [(0, 0); MAX_UPD765_DRIVES];
        self.int_queue_len = 0;
        self.data_irq = false;
        self.result_irq = false;
        self.seek_irq = false;
        self.motor_states = [MotorState::Off; MAX_UPD765_DRIVES];
        self.index_cycle_counter = 0;
        self.phase = Upd765Phase::Idle;
        self.cmd_len = 0;
        self.cmd_expected = 0;
        self.res_pos = 0;
        self.res_len = 0;
        self.exec = None;
        self.transfer_pos = 0;
        self.transfer_len = 0;
    }

    /// Pulses the hardware `/RESET` pin: resets controller state and queues the 4 uPD765A
    /// drive-polling ready-change interrupts (`0xC0..=0xC3`) with `IRQ` asserted.
    pub fn hardware_reset(&mut self) {
        self.reset();
        for u in 0..MAX_UPD765_DRIVES {
            self.push_interrupt(st0::IC_READY_CHANGE | (u as u8), 0);
        }
        self.seek_irq = true;
    }

    /// Configures per-drive motor spin-up duration in clock cycles (`0` for instant spin-up).
    #[inline]
    pub fn set_motor_spinup_cycles(&mut self, cycles: u32) {
        self.motor_spinup_cycles = cycles;
    }

    /// Returns the number of physically active drive slots (`1..=4`).
    #[inline]
    pub const fn active_drives(&self) -> usize {
        self.active_drives
    }

    /// Returns `true` if `Specify` configured Non-DMA mode (`ND = 1`).
    #[inline]
    pub const fn is_non_dma(&self) -> bool {
        self.non_dma
    }

    /// Returns the FDC's Present Cylinder Number (`PCN`) for logical unit `0..=3`.
    #[inline]
    pub fn pcn(&self, unit: usize) -> Option<u8> {
        self.pcn.get(unit).copied()
    }

    /// Returns the physical head cylinder position for `drive` (`0..=3`).
    #[inline]
    pub fn physical_track(&self, drive: usize) -> Option<u8> {
        self.drives.get(drive).map(|d| d.current_track)
    }

    /// Returns the current spindle motor state for `drive` (`0..=3`).
    #[inline]
    pub fn motor_state(&self, drive: usize) -> Option<MotorState> {
        self.motor_states.get(drive).copied()
    }

    /// Turns the spindle motor on or off for a single `drive` (`0..4`).
    pub fn set_motor(&mut self, drive: usize, on: bool) {
        if drive >= MAX_UPD765_DRIVES {
            return;
        }
        if on {
            if matches!(self.motor_states[drive], MotorState::Off) {
                if self.motor_spinup_cycles == 0 {
                    self.motor_states[drive] = MotorState::Running(0);
                } else {
                    self.motor_states[drive] = MotorState::SpinningUp(self.motor_spinup_cycles);
                }
            }
        } else {
            self.motor_states[drive] = MotorState::Off;
        }
    }

    /// Sets spindle motor states across drives `0..4` from a 4-bit bitmask (bit `i` = drive `i`).
    pub fn set_motors(&mut self, mask: u8) {
        for drive in 0..MAX_UPD765_DRIVES {
            self.set_motor(drive, (mask & (1u8 << drive)) != 0);
        }
    }

    /// Returns `true` when the NEC uPD765A `INT` output pin is asserted.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.data_irq || self.result_irq || self.seek_irq
    }

    /// Returns `true` when the NEC uPD765A `DRQ` output pin is asserted (DMA mode execution only).
    #[inline]
    pub fn drq_pending(&self) -> bool {
        !self.non_dma
            && self.phase == Upd765Phase::Execution
            && self.exec.is_some_and(|ex| ex.byte_ready)
    }

    // ---- Drive & Media Management ----

    /// Mounts a floppy disk image into `drive` (`0..4`), auto-detecting `.dim` (X68000 DIFC),
    /// `.d88`/`.d77` containers, and raw `.dsk`/`.xdf` sector images.
    ///
    /// Any previously mounted dirty disk in `drive` is flushed before replacement.
    pub fn mount_disk(
        &mut self,
        drive: usize,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<Upd765MediaKind, Upd765Error> {
        if drive >= MAX_UPD765_DRIVES {
            return Err(Upd765Error::InvalidDrive(drive));
        }
        let len = storage.len();
        if len < 128 {
            return Err(Upd765Error::Disk(DiskError::InvalidImageSize(len)));
        }

        // 1. Fast header probe for Sharp X68000 .dim (DIFC.X) containers.
        if len >= (DIM_HEADER_SIZE as u64) && len <= MAX_D88_ARCHIVE_BYTES {
            let mut dim_hdr = [0u8; DIM_HEADER_SIZE];
            storage.read_exact_at(0, &mut dim_hdr)?;
            if DimImage::looks_like_dim_header(&dim_hdr) {
                let all_bytes = storage.read_all()?;
                if DimImage::looks_like_dim(&all_bytes) {
                    let image = DimImage::parse(&all_bytes)?;
                    let media_type = image.media_type();
                    let slot = &mut self.drives[drive];
                    let _ = slot.flush();
                    slot.media = Some(DriveMedia::Dim {
                        image,
                        storage: Some(storage),
                        deleted_marks: [0u64; RAW_DELETED_BITSET_WORDS],
                    });
                    slot.disk_changed = true;
                    slot.rotational_index = 0;
                    return Ok(Upd765MediaKind::Dim(media_type));
                }
            }
        }

        // 1b. Fast header probe for Anex86 `.fdi` containers (FM Towns / PC-9801 4096-byte header).
        if len >= (FDI_HEADER_SIZE as u64) + 128 {
            let mut fdi_prefix = [0u8; 32];
            storage.read_exact_at(0, &mut fdi_prefix)?;
            if let Some(hdr) = FdiHeader::parse(&fdi_prefix, len) {
                let dirty = storage.is_dirty();
                let geom = hdr.geometry;
                let slot = &mut self.drives[drive];
                let _ = slot.flush();
                slot.media = Some(DriveMedia::Raw(Box::new(RawDriveMedia {
                    storage,
                    geometry: geom,
                    data_offset: u64::from(hdr.header_size),
                    fdi_header: Some(hdr),
                    deleted_marks: [0u64; RAW_DELETED_BITSET_WORDS],
                    dirty,
                })));
                slot.disk_changed = true;
                slot.rotational_index = 0;
                return Ok(Upd765MediaKind::Raw(geom));
            }
        }

        // 2. Fast header probe before deciding whether to load the whole image as a .d88 archive.
        let mut looks_d88_header = false;
        if len >= (D88_LEGACY_HEADER_SIZE as u64) && len <= MAX_D88_ARCHIVE_BYTES {
            let mut hdr = [0u8; 32];
            storage.read_exact_at(0, &mut hdr)?;
            let wp = hdr[0x1A];
            let declared = u32::from_le_bytes([hdr[0x1C], hdr[0x1D], hdr[0x1E], hdr[0x1F]]);
            if (wp == 0x00 || wp == D88_WRITE_PROTECT_FLAG)
                && D88MediaType::from_byte(hdr[0x1B]).is_some()
                && declared >= (D88_LEGACY_HEADER_SIZE as u32)
                && u64::from(declared) <= len
            {
                looks_d88_header = true;
            }
        }

        if looks_d88_header {
            let all_bytes = storage.read_all()?;
            if D88Image::looks_like_d88(&all_bytes) {
                let image = D88Image::parse(&all_bytes)?;
                let media_type = image.media_type();
                let slot = &mut self.drives[drive];
                let _ = slot.flush();
                slot.media = Some(DriveMedia::D88 {
                    image,
                    storage: Some(storage),
                });
                slot.disk_changed = true;
                slot.rotational_index = 0;
                return Ok(Upd765MediaKind::D88(media_type));
            }
        }

        // 3. Fallback: raw .dsk / .xdf / .img / .ima / .bin disk image with geometry auto-detection.
        let geometry = detect_raw_geometry(storage.as_mut())?;
        let dirty = storage.is_dirty();
        let slot = &mut self.drives[drive];
        let _ = slot.flush();
        slot.media = Some(DriveMedia::Raw(Box::new(RawDriveMedia {
            storage,
            geometry,
            data_offset: 0,
            fdi_header: None,
            deleted_marks: [0u64; RAW_DELETED_BITSET_WORDS],
            dirty,
        })));
        slot.disk_changed = true;
        slot.rotational_index = 0;
        Ok(Upd765MediaKind::Raw(geometry))
    }

    /// Mounts an IBM PC / MS-DOS floppy image (`.img`/`.ima` flat raw geometries `160K`, `180K`,
    /// `320K`, `360K`, `720K`, `1.2M`, `1.44M`, `2.88M`, plus `.fdi`/`.d88` if supplied),
    /// resolving headerless 320K (`40×2×8×512`) and 360K (`40×2×9×512`) images using canonical
    /// IBM PC geometries rather than PC-88 / MSX1 defaults.
    pub fn mount_pc_disk(
        &mut self,
        drive: usize,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<Upd765MediaKind, Upd765Error> {
        if drive >= MAX_UPD765_DRIVES {
            return Err(Upd765Error::InvalidDrive(drive));
        }
        let len = storage.len();
        if len < 128 {
            return Err(Upd765Error::Disk(DiskError::InvalidImageSize(len)));
        }

        // 1. Auto-detect Anex86 `.fdi` containers.
        if len >= (FDI_HEADER_SIZE as u64) + 128 {
            let mut fdi_prefix = [0u8; 32];
            storage.read_exact_at(0, &mut fdi_prefix)?;
            if let Some(hdr) = FdiHeader::parse(&fdi_prefix, len) {
                let dirty = storage.is_dirty();
                let geom = hdr.geometry;
                let slot = &mut self.drives[drive];
                let _ = slot.flush();
                slot.media = Some(DriveMedia::Raw(Box::new(RawDriveMedia {
                    storage,
                    geometry: geom,
                    data_offset: u64::from(hdr.header_size),
                    fdi_header: Some(hdr),
                    deleted_marks: [0u64; RAW_DELETED_BITSET_WORDS],
                    dirty,
                })));
                slot.disk_changed = true;
                slot.rotational_index = 0;
                return Ok(Upd765MediaKind::Raw(geom));
            }
        }

        // 2. Auto-detect `.d88` containers if provided.
        if len >= (D88_LEGACY_HEADER_SIZE as u64) && len <= MAX_D88_ARCHIVE_BYTES {
            let mut hdr = [0u8; 32];
            storage.read_exact_at(0, &mut hdr)?;
            let wp = hdr[0x1A];
            let declared = u32::from_le_bytes([hdr[0x1C], hdr[0x1D], hdr[0x1E], hdr[0x1F]]);
            if (wp == 0x00 || wp == D88_WRITE_PROTECT_FLAG)
                && D88MediaType::from_byte(hdr[0x1B]).is_some()
                && declared >= (D88_LEGACY_HEADER_SIZE as u32)
                && u64::from(declared) <= len
            {
                let all_bytes = storage.read_all()?;
                if D88Image::looks_like_d88(&all_bytes) {
                    let image = D88Image::parse(&all_bytes)?;
                    let media_type = image.media_type();
                    let slot = &mut self.drives[drive];
                    let _ = slot.flush();
                    slot.media = Some(DriveMedia::D88 {
                        image,
                        storage: Some(storage),
                    });
                    slot.disk_changed = true;
                    slot.rotational_index = 0;
                    return Ok(Upd765MediaKind::D88(media_type));
                }
            }
        }

        // 3. Canonical IBM PC / MS-DOS flat raw geometry detection (160K..2.88M).
        let geometry = detect_pc_raw_geometry(storage.as_mut())?;
        let dirty = storage.is_dirty();
        let slot = &mut self.drives[drive];
        let _ = slot.flush();
        slot.media = Some(DriveMedia::Raw(Box::new(RawDriveMedia {
            storage,
            geometry,
            data_offset: 0,
            fdi_header: None,
            deleted_marks: [0u64; RAW_DELETED_BITSET_WORDS],
            dirty,
        })));
        slot.disk_changed = true;
        slot.rotational_index = 0;
        Ok(Upd765MediaKind::Raw(geometry))
    }

    /// Mounts a parsed or freshly created [`D88Image`] directly into `drive`, with an optional
    /// backing [`BlockStorage`] for `flush()` persistence.
    pub fn mount_d88(
        &mut self,
        drive: usize,
        image: D88Image,
        storage: Option<Box<dyn BlockStorage>>,
    ) -> Result<(), Upd765Error> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(Upd765Error::InvalidDrive(drive))?;
        let _ = slot.flush();
        slot.media = Some(DriveMedia::D88 { image, storage });
        slot.disk_changed = true;
        slot.rotational_index = 0;
        Ok(())
    }

    /// Mounts a parsed or freshly created Sharp X68000 [`DimImage`] directly into `drive`, with an
    /// optional backing [`BlockStorage`] for `flush()` persistence.
    pub fn mount_dim(
        &mut self,
        drive: usize,
        image: DimImage,
        storage: Option<Box<dyn BlockStorage>>,
    ) -> Result<(), Upd765Error> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(Upd765Error::InvalidDrive(drive))?;
        let _ = slot.flush();
        slot.media = Some(DriveMedia::Dim {
            image,
            storage,
            deleted_marks: [0u64; RAW_DELETED_BITSET_WORDS],
        });
        slot.disk_changed = true;
        slot.rotational_index = 0;
        Ok(())
    }

    /// Mounts a parsed or freshly created Sharp X68000 [`XdfImage`] directly into `drive`, with an
    /// optional backing [`BlockStorage`] for `flush()` persistence.
    pub fn mount_xdf(
        &mut self,
        drive: usize,
        image: XdfImage,
        storage: Option<Box<dyn BlockStorage>>,
    ) -> Result<(), Upd765Error> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(Upd765Error::InvalidDrive(drive))?;
        let _ = slot.flush();
        slot.media = Some(DriveMedia::Xdf {
            image,
            storage,
            deleted_marks: [0u64; RAW_DELETED_BITSET_WORDS],
        });
        slot.disk_changed = true;
        slot.rotational_index = 0;
        Ok(())
    }

    /// Mounts a raw `.dsk`/`.xdf` [`BlockStorage`] with an explicit [`DiskGeometry`].
    pub fn mount_raw_with_geometry(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
        geometry: DiskGeometry,
    ) -> Result<(), Upd765Error> {
        if !geometry.is_valid() || storage.len() < geometry.byte_len() {
            return Err(Upd765Error::Disk(DiskError::InvalidGeometry(geometry)));
        }
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(Upd765Error::InvalidDrive(drive))?;
        let _ = slot.flush();
        let dirty = storage.is_dirty();
        slot.media = Some(DriveMedia::Raw(Box::new(RawDriveMedia {
            storage,
            geometry,
            data_offset: 0,
            fdi_header: None,
            deleted_marks: [0u64; RAW_DELETED_BITSET_WORDS],
            dirty,
        })));
        slot.disk_changed = true;
        slot.rotational_index = 0;
        Ok(())
    }

    /// Ejects the disk from `drive` (flushing pending writes first) and returns its backing storage.
    pub fn eject_disk(&mut self, drive: usize) -> Option<Box<dyn BlockStorage>> {
        self.drives.get_mut(drive)?.eject()
    }

    /// Returns `true` if a disk is mounted in `drive`.
    #[inline]
    pub fn is_disk_mounted(&self, drive: usize) -> bool {
        self.drives.get(drive).is_some_and(Upd765Drive::is_mounted)
    }

    /// Returns the mounted media kind (`.d88` or raw geometry) of `drive`, if mounted.
    #[inline]
    pub fn media_kind(&self, drive: usize) -> Option<Upd765MediaKind> {
        self.drives.get(drive)?.media_kind()
    }

    /// Returns `true` if `drive` has experienced a media mount/eject since the last head step
    /// (used by IBM PC/AT Digital Input Register `$3F7` bit 7).
    #[inline]
    pub fn disk_changed(&self, drive: usize) -> bool {
        self.drives.get(drive).is_some_and(|d| d.disk_changed)
    }

    /// Returns the decoded Anex86 `.fdi` header if `drive` holds an `.fdi` container.
    #[inline]
    pub fn fdi_header(&self, drive: usize) -> Option<FdiHeader> {
        match self.drives.get(drive)?.media.as_ref()? {
            DriveMedia::Raw(raw) => raw.fdi_header,
            _ => None,
        }
    }

    /// Returns the byte offset to sector 0 for a raw/`.fdi` drive (`4096` for `.fdi`, `0` otherwise).
    #[inline]
    pub fn raw_data_offset(&self, drive: usize) -> u64 {
        match self.drives.get(drive).and_then(|d| d.media.as_ref()) {
            Some(DriveMedia::Raw(raw)) => raw.data_offset,
            _ => 0,
        }
    }

    /// Returns the fixed [`DiskGeometry`] of `drive` when backed by raw/`.fdi`/`.xdf`/`.dim`
    /// media (returns `None` for unmounted drives or variable-format `.d88` containers).
    #[inline]
    pub fn drive_geometry(&self, drive: usize) -> Option<DiskGeometry> {
        match self.drives.get(drive)?.media.as_ref()? {
            DriveMedia::Raw(raw) => Some(raw.geometry),
            DriveMedia::Xdf { .. } => Some(XDF_GEOMETRY),
            DriveMedia::Dim { image, .. } => Some(image.media_type().geometry()),
            DriveMedia::D88 { .. } => None,
        }
    }

    /// Returns the number of disks in a mounted multi-disk `.d88` archive on `drive`.
    #[inline]
    pub fn d88_disk_count(&self, drive: usize) -> Option<usize> {
        match self.drives.get(drive)?.media.as_ref()? {
            DriveMedia::D88 { image, .. } => Some(image.disk_count()),
            _ => None,
        }
    }

    /// Selects active disk `disk_index` inside a multi-disk `.d88` archive mounted on `drive`.
    pub fn select_d88_disk(&mut self, drive: usize, disk_index: usize) -> Result<(), Upd765Error> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(Upd765Error::InvalidDrive(drive))?;
        match slot.media.as_mut() {
            Some(DriveMedia::D88 { image, .. }) => {
                image.select_disk(disk_index)?;
                slot.disk_changed = true;
                slot.rotational_index = 0;
                Ok(())
            }
            _ => Err(Upd765Error::NotD88Media(drive)),
        }
    }

    /// Borrows the mounted [`D88Image`] in `drive`, if any.
    #[inline]
    pub fn d88_image(&self, drive: usize) -> Option<&D88Image> {
        match self.drives.get(drive)?.media.as_ref()? {
            DriveMedia::D88 { image, .. } => Some(image),
            _ => None,
        }
    }

    /// Mutably borrows the mounted [`D88Image`] in `drive`, if any.
    #[inline]
    pub fn d88_image_mut(&mut self, drive: usize) -> Option<&mut D88Image> {
        match self.drives.get_mut(drive)?.media.as_mut()? {
            DriveMedia::D88 { image, .. } => Some(image),
            _ => None,
        }
    }

    /// Borrows the mounted [`DimImage`] in `drive`, if any.
    #[inline]
    pub fn dim_image(&self, drive: usize) -> Option<&DimImage> {
        match self.drives.get(drive)?.media.as_ref()? {
            DriveMedia::Dim { image, .. } => Some(image),
            _ => None,
        }
    }

    /// Mutably borrows the mounted [`DimImage`] in `drive`, if any.
    #[inline]
    pub fn dim_image_mut(&mut self, drive: usize) -> Option<&mut DimImage> {
        match self.drives.get_mut(drive)?.media.as_mut()? {
            DriveMedia::Dim { image, .. } => Some(image),
            _ => None,
        }
    }

    /// Borrows the mounted [`XdfImage`] in `drive`, if any.
    #[inline]
    pub fn xdf_image(&self, drive: usize) -> Option<&XdfImage> {
        match self.drives.get(drive)?.media.as_ref()? {
            DriveMedia::Xdf { image, .. } => Some(image),
            _ => None,
        }
    }

    /// Mutably borrows the mounted [`XdfImage`] in `drive`, if any.
    #[inline]
    pub fn xdf_image_mut(&mut self, drive: usize) -> Option<&mut XdfImage> {
        match self.drives.get_mut(drive)?.media.as_mut()? {
            DriveMedia::Xdf { image, .. } => Some(image),
            _ => None,
        }
    }

    /// Returns `true` if `drive` is currently write-protected (header flag, read-only storage,
    /// or virtual write-protect tab override).
    #[inline]
    pub fn is_write_protected(&self, drive: usize) -> bool {
        self.drives
            .get(drive)
            .is_some_and(Upd765Drive::is_write_protected)
    }

    /// Toggles the virtual write-protect tab override on `drive`.
    #[inline]
    pub fn set_write_protected(&mut self, drive: usize, protect: bool) {
        if let Some(d) = self.drives.get_mut(drive) {
            d.force_write_protect = protect;
        }
    }

    /// Returns `true` if any mounted drive has unflushed writes.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.drives.iter().any(Upd765Drive::is_dirty)
    }

    /// Returns `true` if `drive` has unflushed writes.
    #[inline]
    pub fn is_drive_dirty(&self, drive: usize) -> bool {
        self.drives.get(drive).is_some_and(Upd765Drive::is_dirty)
    }

    /// Alias for [`Self::is_drive_dirty`]: returns `true` if `drive` has unflushed writes.
    #[inline]
    pub fn drive_dirty(&self, drive: usize) -> bool {
        self.is_drive_dirty(drive)
    }

    /// Clears dirty state on `drive`, flushing buffered writes to its backing [`BlockStorage`].
    pub fn clear_drive_dirty(&mut self, drive: usize) {
        if let Some(slot) = self.drives.get_mut(drive) {
            let _ = slot.flush();
            match slot.media.as_mut() {
                Some(DriveMedia::D88 { image, .. }) => image.mark_clean(),
                Some(DriveMedia::Dim { image, .. }) => image.mark_clean(),
                Some(DriveMedia::Xdf { image, .. }) => image.mark_clean(),
                Some(DriveMedia::Raw(raw)) => raw.dirty = false,
                None => {}
            }
        }
    }

    /// Flushes all modified drives back to their backing [`BlockStorage`].
    pub fn flush(&mut self) -> Result<(), Upd765Error> {
        for drv in &mut self.drives {
            drv.flush()?;
        }
        Ok(())
    }

    /// Flushes a single drive back to its backing [`BlockStorage`].
    pub fn flush_drive(&mut self, drive: usize) -> Result<(), Upd765Error> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(Upd765Error::InvalidDrive(drive))?;
        slot.flush()
    }

    /// Exports the complete live disk image bytes for `drive` (`.img`/`.ima`/`.bin`/`.fdi`/`.d88`/
    /// `.dim`/`.xdf`), reflecting all hardware FDC DMA/PIO writes and direct [`Self::write_drive_chs`]
    /// mutations. Returns `None` if `drive` is invalid or unmounted.
    pub fn export_drive_image(&mut self, drive: usize) -> Option<Vec<u8>> {
        let slot = self.drives.get_mut(drive)?;
        match slot.media.as_mut()? {
            DriveMedia::D88 { image, .. } => Some(image.to_bytes()),
            DriveMedia::Dim { image, .. } => Some(image.to_bytes()),
            DriveMedia::Xdf { image, .. } => Some(image.to_bytes()),
            DriveMedia::Raw(raw) => raw.storage.read_all().ok(),
        }
    }

    /// Borrows the live backing [`BlockStorage`] attached to `drive`, if any.
    #[inline]
    pub fn drive_storage(&self, drive: usize) -> Option<&dyn BlockStorage> {
        match self.drives.get(drive)?.media.as_ref()? {
            DriveMedia::D88 { storage, .. }
            | DriveMedia::Dim { storage, .. }
            | DriveMedia::Xdf { storage, .. } => storage.as_deref(),
            DriveMedia::Raw(raw) => Some(raw.storage.as_ref()),
        }
    }

    /// Mutably borrows the live backing [`BlockStorage`] attached to `drive`, if any.
    #[inline]
    pub fn drive_storage_mut(&mut self, drive: usize) -> Option<&mut (dyn BlockStorage + 'static)> {
        match self.drives.get_mut(drive)?.media.as_mut()? {
            DriveMedia::D88 { storage, .. }
            | DriveMedia::Dim { storage, .. }
            | DriveMedia::Xdf { storage, .. } => storage.as_deref_mut(),
            DriveMedia::Raw(raw) => Some(raw.storage.as_mut()),
        }
    }

    /// Directly reads a single sector at CHS `(cylinder, head, sector)` (`sector` is `1`-based)
    /// from the live media mounted in `drive` without altering FDC hardware phase or head state.
    ///
    /// Shares the single live backing storage with hardware FDC DMA/PIO transfers (and handles
    /// `.fdi` 4096-byte headers, `.d88`, `.dim`, `.xdf`, and raw `.img`/`.ima`/`.bin` seamlessly).
    pub fn read_drive_chs(
        &mut self,
        drive: usize,
        cylinder: u8,
        head: u8,
        sector: u8,
        out: &mut [u8],
    ) -> Result<usize, Upd765Error> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(Upd765Error::InvalidDrive(drive))?;
        let rnf = || {
            Upd765Error::Disk(DiskError::SectorNotFound {
                cylinder,
                head,
                sector,
            })
        };
        match slot.media.as_mut() {
            Some(DriveMedia::Raw(raw)) => {
                let geom = raw.geometry;
                let sec_size = usize::from(geom.sector_size);
                let rel_offset = geom.chs_to_offset(cylinder, head, sector).ok_or_else(rnf)?;
                if out.len() < sec_size {
                    return Err(Upd765Error::Disk(DiskError::InvalidSectorLength {
                        actual: out.len(),
                        expected: sec_size,
                    }));
                }
                let offset = raw.data_offset.saturating_add(rel_offset);
                raw.storage.read_exact_at(offset, &mut out[..sec_size])?;
                Ok(sec_size)
            }
            Some(DriveMedia::D88 { image, .. }) => {
                let tidx = D88Disk::track_index(cylinder, head);
                let track = image.active_disk().track(tidx).ok_or_else(rnf)?;
                let sec = track
                    .sectors
                    .iter()
                    .find(|s| s.c == cylinder && s.h == head && s.r == sector)
                    .ok_or_else(rnf)?;
                let sec_size = sec.data.len();
                if out.len() < sec_size {
                    return Err(Upd765Error::Disk(DiskError::InvalidSectorLength {
                        actual: out.len(),
                        expected: sec_size,
                    }));
                }
                out[..sec_size].copy_from_slice(&sec.data);
                Ok(sec_size)
            }
            Some(DriveMedia::Dim { image, .. }) => {
                let media = image.media_type();
                let tidx = DimImage::track_index(cylinder, head);
                let slot_idx = media.slot_for_sector_id(tidx, sector).ok_or_else(rnf)?;
                let sec_data = image
                    .read_sector_by_slot(cylinder, head, slot_idx)
                    .map_err(|_| rnf())?;
                let sec_size = sec_data.len();
                if out.len() < sec_size {
                    return Err(Upd765Error::Disk(DiskError::InvalidSectorLength {
                        actual: out.len(),
                        expected: sec_size,
                    }));
                }
                out[..sec_size].copy_from_slice(sec_data);
                Ok(sec_size)
            }
            Some(DriveMedia::Xdf { image, .. }) => {
                let sec_data = image
                    .read_sector(cylinder, head, sector)
                    .map_err(|_| rnf())?;
                let sec_size = sec_data.len();
                if out.len() < sec_size {
                    return Err(Upd765Error::Disk(DiskError::InvalidSectorLength {
                        actual: out.len(),
                        expected: sec_size,
                    }));
                }
                out[..sec_size].copy_from_slice(sec_data);
                Ok(sec_size)
            }
            None => Err(rnf()),
        }
    }

    /// Directly writes a single sector at CHS `(cylinder, head, sector)` (`sector` is `1`-based)
    /// into the live media mounted in `drive` without altering FDC hardware phase or replacing
    /// the underlying [`BlockStorage`].
    ///
    /// Honors write-protection and marks `drive` dirty so subsequent hardware FDC reads,
    /// [`Self::export_drive_image`], and [`Self::flush_drive`] all observe the exact same data.
    pub fn write_drive_chs(
        &mut self,
        drive: usize,
        cylinder: u8,
        head: u8,
        sector: u8,
        data: &[u8],
    ) -> Result<usize, Upd765Error> {
        if drive >= MAX_UPD765_DRIVES {
            return Err(Upd765Error::InvalidDrive(drive));
        }
        if self.is_write_protected(drive) {
            return Err(Upd765Error::Disk(DiskError::WriteProtected));
        }
        let slot = &mut self.drives[drive];
        let rnf = || {
            Upd765Error::Disk(DiskError::SectorNotFound {
                cylinder,
                head,
                sector,
            })
        };
        match slot.media.as_mut() {
            Some(DriveMedia::Raw(raw)) => {
                let geom = raw.geometry;
                let sec_size = usize::from(geom.sector_size);
                let rel_offset = geom.chs_to_offset(cylinder, head, sector).ok_or_else(rnf)?;
                if data.len() < sec_size {
                    return Err(Upd765Error::Disk(DiskError::InvalidSectorLength {
                        actual: data.len(),
                        expected: sec_size,
                    }));
                }
                let offset = raw.data_offset.saturating_add(rel_offset);
                write_exact_raw(raw.storage.as_mut(), offset, &data[..sec_size])?;
                raw.dirty = true;
                Upd765Drive::raw_set_deleted(
                    geom,
                    &mut raw.deleted_marks,
                    cylinder,
                    head,
                    sector,
                    false,
                );
                Ok(sec_size)
            }
            Some(DriveMedia::D88 { image, .. }) => {
                let tidx = D88Disk::track_index(cylinder, head);
                let (sidx, sec_size) = {
                    let track = image.active_disk().track(tidx).ok_or_else(rnf)?;
                    track
                        .sectors
                        .iter()
                        .enumerate()
                        .find(|(_, s)| s.c == cylinder && s.h == head && s.r == sector)
                        .map(|(i, s)| (i, s.data.len()))
                        .ok_or_else(rnf)?
                };
                if data.len() < sec_size {
                    return Err(Upd765Error::Disk(DiskError::InvalidSectorLength {
                        actual: data.len(),
                        expected: sec_size,
                    }));
                }
                image.write_sector_by_index(tidx, sidx, &data[..sec_size], false)?;
                Ok(sec_size)
            }
            Some(DriveMedia::Dim {
                image,
                deleted_marks,
                ..
            }) => {
                let media = image.media_type();
                let sec_size = usize::from(media.sector_size());
                let tidx = DimImage::track_index(cylinder, head);
                let slot_idx = media.slot_for_sector_id(tidx, sector).ok_or_else(rnf)?;
                if data.len() < sec_size {
                    return Err(Upd765Error::Disk(DiskError::InvalidSectorLength {
                        actual: data.len(),
                        expected: sec_size,
                    }));
                }
                image.write_sector_by_slot(cylinder, head, slot_idx, &data[..sec_size])?;
                let mark_idx = tidx * usize::from(media.sectors_per_track()) + slot_idx;
                Upd765Drive::bitset_set(deleted_marks, mark_idx, false);
                Ok(sec_size)
            }
            Some(DriveMedia::Xdf {
                image,
                deleted_marks,
                ..
            }) => {
                let geom = XDF_GEOMETRY;
                let sec_size = usize::from(geom.sector_size);
                if data.len() < sec_size {
                    return Err(Upd765Error::Disk(DiskError::InvalidSectorLength {
                        actual: data.len(),
                        expected: sec_size,
                    }));
                }
                image.write_sector(cylinder, head, sector, &data[..sec_size])?;
                Upd765Drive::raw_set_deleted(geom, deleted_marks, cylinder, head, sector, false);
                Ok(sec_size)
            }
            None => Err(rnf()),
        }
    }

    // ---- Direct Hardware Register & DMA Bus Interface ----

    /// Reads the Main Status Register (`MSR`: `$FA` on PC-8801 Sub-CPU).
    ///
    /// Performs zero heap allocation.
    #[inline]
    pub fn read_msr(&self) -> u8 {
        let mut val = self.drive_busy & 0x0F;
        match self.phase {
            Upd765Phase::Idle => {
                val |= msr::RQM;
            }
            Upd765Phase::Command => {
                val |= msr::RQM | msr::CB;
            }
            Upd765Phase::Execution => {
                val |= msr::CB;
                if self.non_dma {
                    val |= msr::EXM;
                    if let Some(ex) = self.exec {
                        if ex.is_fdc_to_host() {
                            val |= msr::DIO;
                        }
                        if ex.byte_ready {
                            val |= msr::RQM;
                        }
                    }
                }
            }
            Upd765Phase::Result => {
                val |= msr::RQM | msr::DIO | msr::CB;
            }
        }
        val
    }

    /// Reads one byte from the Data Register (`$FB` on PC-8801 Sub-CPU):
    /// - In Result Phase: returns next result byte (`ST0..N`), clearing `result_irq` on the first
    ///   byte read and returning to Idle after the last byte.
    /// - In Non-DMA Execution Phase (`ND = 1`): returns next sector byte, clearing `RQM` and
    ///   per-byte `data_irq`.
    ///
    /// Performs zero heap allocation.
    pub fn read_data(&mut self) -> u8 {
        match self.phase {
            Upd765Phase::Result => {
                self.result_irq = false;
                let idx = usize::from(self.res_pos);
                let byte = if idx < usize::from(self.res_len) {
                    self.res_buf[idx]
                } else {
                    0xFF
                };
                self.res_pos += 1;
                if self.res_pos >= self.res_len {
                    self.phase = Upd765Phase::Idle;
                    self.res_pos = 0;
                    self.res_len = 0;
                }
                byte
            }
            Upd765Phase::Execution => {
                if !self.non_dma {
                    return 0xFF;
                }
                self.pull_execution_read_byte().unwrap_or(0xFF)
            }
            _ => 0xFF,
        }
    }

    /// Writes one byte to the Data Register (`$FB` on PC-8801 Sub-CPU):
    /// - In Idle / Command Phase: pushes command opcode and parameter bytes.
    /// - In Non-DMA Execution Phase (`ND = 1`): accepts write/format/scan data byte, clearing
    ///   `RQM` and per-byte `data_irq`.
    ///
    /// Performs zero heap allocation in hot loops.
    pub fn write_data(&mut self, val: u8) {
        match self.phase {
            Upd765Phase::Idle => {
                self.cmd_buf[0] = val;
                self.cmd_len = 1;
                self.cmd_expected = Self::command_length(val);
                if self.cmd_expected == 1 {
                    self.execute_command();
                } else {
                    self.phase = Upd765Phase::Command;
                }
            }
            Upd765Phase::Command => {
                let idx = usize::from(self.cmd_len);
                if idx < self.cmd_buf.len() {
                    self.cmd_buf[idx] = val;
                    self.cmd_len += 1;
                }
                if self.cmd_len >= self.cmd_expected {
                    self.execute_command();
                }
            }
            Upd765Phase::Execution => {
                if !self.non_dma {
                    return;
                }
                let _ = self.push_execution_write_byte(val);
            }
            Upd765Phase::Result => {}
        }
    }

    /// Reads one byte via DMA (`DACK` + `/RD`) when in DMA Execution read phase (`drq_pending()`).
    ///
    /// Returns `None` if not in DMA read execution or no byte is currently ready.
    /// Performs zero heap allocation.
    pub fn dma_read_byte(&mut self) -> Option<u8> {
        if self.non_dma || self.phase != Upd765Phase::Execution {
            return None;
        }
        self.pull_execution_read_byte()
    }

    /// Writes one byte via DMA (`DACK` + `/WR`) when in DMA Execution write/format/scan phase
    /// (`drq_pending()`).
    ///
    /// Returns `true` if accepted, `false` otherwise. Performs zero heap allocation in hot loops.
    pub fn dma_write_byte(&mut self, val: u8) -> bool {
        if self.non_dma || self.phase != Upd765Phase::Execution {
            return false;
        }
        self.push_execution_write_byte(val)
    }

    /// Pulses the Terminal Count (`TC`) input pin to cleanly terminate an active read/write/format/scan
    /// transfer and transition into Result Phase with normal completion status.
    pub fn terminal_count(&mut self) {
        if self.phase != Upd765Phase::Execution {
            return;
        }
        let Some(mut ex) = self.exec else {
            return;
        };

        match ex.kind {
            ExecKind::ReadData { .. } => {
                if ex.waiting_spinup {
                    ex.tc_latched = true;
                    self.exec = Some(ex);
                    return;
                }
                if ex.in_sector_gap {
                    let hd = ex.head;
                    self.advance_sector_address(&mut ex);
                    ex.st0 = st0::IC_NORMAL | (hd << 2) | ex.unit;
                    self.enter_result_from_exec(ex);
                } else if self.transfer_pos > 0 {
                    // Mid-sector TC: discard rest of current sector and advance address.
                    let hd = ex.head;
                    self.advance_sector_address(&mut ex);
                    ex.st0 = st0::IC_NORMAL | (hd << 2) | ex.unit;
                    self.enter_result_from_exec(ex);
                } else if ex.sectors_transferred > 0 {
                    // Previous sector already completed and next sector's first byte wasn't read.
                    ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
                    self.enter_result_from_exec(ex);
                } else {
                    // TC asserted before first byte read (e.g. 1-byte DMA): latch for next byte.
                    ex.tc_latched = true;
                    self.exec = Some(ex);
                }
            }
            ExecKind::ReadDiagnostic => {
                if ex.waiting_spinup {
                    ex.tc_latched = true;
                    self.exec = Some(ex);
                    return;
                }
                if ex.in_sector_gap || self.transfer_pos > 0 || ex.sectors_transferred > 0 {
                    ex.st0 = self.diag_termination_st0(&ex);
                    self.enter_result_from_exec(ex);
                } else {
                    ex.tc_latched = true;
                    self.exec = Some(ex);
                }
            }
            ExecKind::WriteData { deleted_cmd } => {
                if ex.waiting_spinup {
                    ex.tc_latched = true;
                    self.exec = Some(ex);
                    return;
                }
                if ex.in_sector_gap {
                    let hd = ex.head;
                    self.advance_sector_address(&mut ex);
                    ex.st0 = st0::IC_NORMAL | (hd << 2) | ex.unit;
                    self.enter_result_from_exec(ex);
                } else if self.transfer_pos > 0 {
                    // Per uPD765A spec: zero-pad remainder of sector, commit write, finish normal.
                    let hd = ex.head;
                    if self.transfer_pos < self.transfer_len {
                        self.transfer_buf[self.transfer_pos..self.transfer_len].fill(0);
                    }
                    self.commit_write_sector(&mut ex, deleted_cmd);
                    self.advance_sector_address(&mut ex);
                    ex.st0 = if ex.st1 != 0 {
                        st0::IC_ABNORMAL
                    } else {
                        st0::IC_NORMAL
                    } | (hd << 2)
                        | ex.unit;
                    self.enter_result_from_exec(ex);
                } else if ex.sectors_transferred > 0 {
                    ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
                    self.enter_result_from_exec(ex);
                } else {
                    ex.tc_latched = true;
                    self.exec = Some(ex);
                }
            }
            ExecKind::FormatTrack => {
                if ex.format_id_count > 0 {
                    self.commit_format_track(&mut ex);
                }
                ex.st0 = if ex.st1 != 0 {
                    st0::IC_ABNORMAL
                } else {
                    st0::IC_NORMAL
                } | (ex.head << 2)
                    | ex.unit;
                self.enter_result_from_exec(ex);
            }
            ExecKind::Scan { .. } => {
                if ex.waiting_spinup {
                    ex.tc_latched = true;
                    self.exec = Some(ex);
                    return;
                }
                if ex.in_sector_gap || self.transfer_pos > 0 || ex.sectors_transferred > 0 {
                    ex.st2 |= st2::SN;
                    ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
                    self.enter_result_from_exec(ex);
                } else {
                    ex.tc_latched = true;
                    self.exec = Some(ex);
                }
            }
            ExecKind::ReadId => {}
        }
    }

    // ---- Execution Byte Transfer Core (Shared by Non-DMA & DMA) ----

    fn pull_execution_read_byte(&mut self) -> Option<u8> {
        let mut ex = self.exec?;
        if !ex.is_fdc_to_host() || !ex.byte_ready {
            return None;
        }
        let byte = if self.transfer_pos < self.transfer_len {
            self.transfer_buf[self.transfer_pos]
        } else {
            0xFF
        };
        ex.byte_ready = false;
        self.data_irq = false;
        let u = usize::from(ex.unit);
        ex.overrun_timer = self.overrun_cycles(u, ex.mf);
        self.transfer_pos += 1;

        if self.transfer_pos >= self.transfer_len {
            self.transfer_pos = 0;
            self.on_read_sector_complete(ex);
        } else if ex.tc_latched {
            // TC was pre-asserted before transferring this byte.
            match ex.kind {
                ExecKind::ReadData { .. } => {
                    self.advance_sector_address(&mut ex);
                    ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
                }
                ExecKind::ReadDiagnostic => {
                    ex.st0 = self.diag_termination_st0(&ex);
                }
                _ => {}
            }
            self.enter_result_from_exec(ex);
        } else {
            ex.byte_timer = self.byte_cycles(u, ex.mf);
            self.exec = Some(ex);
        }
        Some(byte)
    }

    fn push_execution_write_byte(&mut self, val: u8) -> bool {
        let Some(mut ex) = self.exec else {
            return false;
        };
        if ex.is_fdc_to_host() || !ex.byte_ready {
            return false;
        }
        ex.byte_ready = false;
        self.data_irq = false;
        let u = usize::from(ex.unit);
        ex.overrun_timer = self.overrun_cycles(u, ex.mf);

        match ex.kind {
            ExecKind::WriteData { deleted_cmd } => {
                if self.transfer_pos < self.transfer_len {
                    self.transfer_buf[self.transfer_pos] = val;
                    self.transfer_pos += 1;
                }
                if self.transfer_pos >= self.transfer_len {
                    self.transfer_pos = 0;
                    self.commit_write_sector(&mut ex, deleted_cmd);
                    self.on_write_sector_complete(ex);
                } else if ex.tc_latched {
                    self.transfer_buf[self.transfer_pos..self.transfer_len].fill(0);
                    self.transfer_pos = 0;
                    self.commit_write_sector(&mut ex, deleted_cmd);
                    self.advance_sector_address(&mut ex);
                    ex.st0 = if ex.st1 != 0 {
                        st0::IC_ABNORMAL
                    } else {
                        st0::IC_NORMAL
                    } | (ex.head << 2)
                        | ex.unit;
                    self.enter_result_from_exec(ex);
                } else {
                    ex.byte_timer = self.byte_cycles(u, ex.mf);
                    self.exec = Some(ex);
                }
                true
            }
            ExecKind::FormatTrack => {
                let id_pos = usize::from(ex.format_id_pos);
                ex.format_id_buf[id_pos] = val;
                ex.format_id_pos += 1;
                if ex.format_id_pos >= 4 {
                    ex.format_id_pos = 0;
                    let slot = usize::from(ex.format_id_count);
                    if slot < MAX_FORMAT_SECTORS {
                        self.format_ids[slot] = ex.format_id_buf;
                        ex.format_id_count += 1;
                    }
                    ex.c = ex.format_id_buf[0];
                    ex.h = ex.format_id_buf[1];
                    ex.r = ex.format_id_buf[2];
                    ex.n = ex.format_id_buf[3];
                    if ex.format_id_count >= ex.format_sc
                        || usize::from(ex.format_id_count) >= MAX_FORMAT_SECTORS
                        || ex.tc_latched
                    {
                        self.commit_format_track(&mut ex);
                        ex.st0 = if ex.st1 != 0 {
                            st0::IC_ABNORMAL
                        } else {
                            st0::IC_NORMAL
                        } | (ex.head << 2)
                            | ex.unit;
                        self.enter_result_from_exec(ex);
                        return true;
                    }
                }
                ex.byte_timer = self.byte_cycles(u, ex.mf);
                self.exec = Some(ex);
                true
            }
            ExecKind::Scan { mode } => {
                if self.transfer_pos < self.transfer_len {
                    let disk_val = self.transfer_buf[self.transfer_pos];
                    // 0xFF from CPU/DMA acts as a wildcard (always matches equal).
                    if val != 0xFF && ex.scan_rel == ScanRelation::Equal {
                        if disk_val < val {
                            ex.scan_rel = ScanRelation::DiskLess;
                        } else if disk_val > val {
                            ex.scan_rel = ScanRelation::DiskGreater;
                        }
                    }
                    self.transfer_pos += 1;
                }
                if self.transfer_pos >= self.transfer_len {
                    self.transfer_pos = 0;
                    self.on_scan_sector_complete(ex, mode);
                } else if ex.tc_latched {
                    ex.st2 |= st2::SN;
                    ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
                    self.enter_result_from_exec(ex);
                } else {
                    ex.byte_timer = self.byte_cycles(u, ex.mf);
                    self.exec = Some(ex);
                }
                true
            }
            _ => false,
        }
    }

    // ---- Clock Stepping (Zero Allocation) ----

    /// Advances internal motor, rotation, seek, and data transfer timers by `micros` microseconds.
    pub fn step_us(&mut self, micros: u32) {
        let cycles = ((u64::from(self.clock_hz) * u64::from(micros)) / 1_000_000) as u32;
        self.step_cycles(cycles.max(1));
    }

    /// Advances internal motor, rotation, seek, and data transfer timers by `cycles` clock cycles.
    ///
    /// Performs zero heap allocation.
    pub fn step_cycles(&mut self, mut cycles: u32) {
        while cycles > 0 {
            let chunk = self.next_event_chunk(cycles);
            cycles -= chunk;
            self.advance_timers(chunk);
        }
    }

    fn next_event_chunk(&self, max_cycles: u32) -> u32 {
        let mut step = max_cycles;
        for state in &self.motor_states {
            if let MotorState::SpinningUp(rem) = *state {
                if rem > 0 {
                    step = step.min(rem);
                }
            }
        }
        for op in self.seek_ops.iter().flatten() {
            step = step.min(op.timer.max(1));
        }
        if self.phase == Upd765Phase::Execution {
            if let Some(ex) = self.exec {
                if ex.waiting_spinup {
                    let u = usize::from(ex.unit);
                    if u >= MAX_UPD765_DRIVES
                        || !matches!(self.motor_states[u], MotorState::SpinningUp(_))
                    {
                        step = step.min(1);
                    }
                } else if ex.byte_ready {
                    step = step.min(ex.overrun_timer.max(1));
                } else {
                    step = step.min(ex.byte_timer.max(1));
                }
            }
        }
        step.max(1).min(max_cycles)
    }

    fn advance_timers(&mut self, delta: u32) {
        // 1. Motor spin-up timers.
        for state in &mut self.motor_states {
            if let MotorState::SpinningUp(rem) = *state {
                if delta >= rem {
                    *state = MotorState::Running(0);
                } else {
                    *state = MotorState::SpinningUp(rem - delta);
                }
            }
        }

        // 2. Nominal spindle rotation counter (300 RPM = 200 ms revolution).
        let rev = (self.clock_hz / 5).max(10);
        self.index_cycle_counter = (self.index_cycle_counter + delta) % rev;

        // 3. Asynchronous Seek / Recalibrate steppers across all 4 units.
        for unit in 0..MAX_UPD765_DRIVES {
            self.step_seek_unit(unit, delta);
        }

        // 4. Execution Phase byte pacing and overrun detection.
        if self.phase == Upd765Phase::Execution {
            self.step_execution(delta);
        }
    }

    fn step_seek_unit(&mut self, unit: usize, delta: u32) {
        let Some(mut op) = self.seek_ops[unit] else {
            return;
        };
        if delta < op.timer {
            op.timer -= delta;
            self.seek_ops[unit] = Some(op);
            return;
        }

        // Physically absent drive (unit >= active_drives) fails with Not Ready (+ EC on Recalibrate).
        if unit >= self.active_drives {
            self.seek_ops[unit] = None;
            self.drive_busy &= !(1 << unit);
            let s0 = st0::IC_ABNORMAL
                | st0::SE
                | st0::NR
                | (if op.recalibrate { st0::EC } else { 0 })
                | ((op.head & 1) << 2)
                | (unit as u8);
            self.push_interrupt(s0, self.pcn[unit]);
            self.seek_irq = true;
            return;
        }

        let step_cycles = self.step_rate_cycles(unit);
        if op.recalibrate {
            if self.drives[unit].at_track0() {
                self.pcn[unit] = 0;
                self.seek_ops[unit] = None;
                self.drive_busy &= !(1 << unit);
                self.push_interrupt(st0::IC_NORMAL | st0::SE | (unit as u8), 0);
                self.seek_irq = true;
                return;
            }
            if op.steps_remaining == 0 {
                // Failed to find Track 00 within 77 steps -> Equipment Check (EC).
                self.pcn[unit] = 0;
                self.seek_ops[unit] = None;
                self.drive_busy &= !(1 << unit);
                self.push_interrupt(st0::IC_ABNORMAL | st0::SE | st0::EC | (unit as u8), 0);
                self.seek_irq = true;
                return;
            }
            self.drives[unit].step_head(false);
            op.steps_remaining -= 1;
            if self.drives[unit].at_track0() {
                self.pcn[unit] = 0;
                self.seek_ops[unit] = None;
                self.drive_busy &= !(1 << unit);
                self.push_interrupt(st0::IC_NORMAL | st0::SE | (unit as u8), 0);
                self.seek_irq = true;
            } else {
                op.timer = step_cycles;
                self.seek_ops[unit] = Some(op);
            }
        } else {
            if self.pcn[unit] == op.target_track {
                self.seek_ops[unit] = None;
                self.drive_busy &= !(1 << unit);
                // Per NEC uPD765A spec, Seek Sense Interrupt Status clears HD (bit 2 = 0).
                let s0 = st0::IC_NORMAL | st0::SE | (unit as u8);
                self.push_interrupt(s0, self.pcn[unit]);
                self.seek_irq = true;
                return;
            }
            let inward = op.target_track > self.pcn[unit];
            if inward {
                self.pcn[unit] = self.pcn[unit].saturating_add(1);
                self.drives[unit].step_head(true);
            } else {
                self.pcn[unit] = self.pcn[unit].saturating_sub(1);
                self.drives[unit].step_head(false);
            }
            if self.pcn[unit] == op.target_track {
                self.seek_ops[unit] = None;
                self.drive_busy &= !(1 << unit);
                // Per NEC uPD765A spec, Seek Sense Interrupt Status clears HD (bit 2 = 0).
                let s0 = st0::IC_NORMAL | st0::SE | (unit as u8);
                self.push_interrupt(s0, self.pcn[unit]);
                self.seek_irq = true;
            } else {
                op.timer = step_cycles;
                self.seek_ops[unit] = Some(op);
            }
        }
    }

    fn step_execution(&mut self, delta: u32) {
        let Some(mut ex) = self.exec else {
            return;
        };

        if ex.waiting_spinup {
            let u = usize::from(ex.unit);
            if u < MAX_UPD765_DRIVES && matches!(self.motor_states[u], MotorState::SpinningUp(_)) {
                return;
            }
            ex.waiting_spinup = false;
            self.start_exec_after_spinup(ex);
            return;
        }

        if ex.byte_ready {
            if delta >= ex.overrun_timer {
                if ex.tc_latched {
                    if let ExecKind::WriteData { deleted_cmd } = ex.kind {
                        if self.transfer_pos < self.transfer_len {
                            self.transfer_buf[self.transfer_pos..self.transfer_len].fill(0);
                        }
                        self.commit_write_sector(&mut ex, deleted_cmd);
                    }
                    ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
                    self.advance_sector_address(&mut ex);
                    self.enter_result_from_exec(ex);
                } else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::OR;
                    self.enter_result_from_exec(ex);
                }
            } else {
                ex.overrun_timer -= delta;
                self.exec = Some(ex);
            }
            return;
        }

        if delta < ex.byte_timer {
            ex.byte_timer -= delta;
            self.exec = Some(ex);
            return;
        }

        // Byte timer expired: either transition between sectors or raise ready for next byte.
        if ex.in_sector_gap {
            ex.in_sector_gap = false;
            self.advance_after_sector_gap(ex);
            return;
        }

        self.set_byte_ready(ex);
    }

    fn advance_after_sector_gap(&mut self, mut ex: ExecState) {
        match ex.kind {
            ExecKind::ReadData { deleted_cmd } => {
                if ex.r < ex.eot {
                    ex.r = ex.r.wrapping_add(1);
                    self.prepare_next_read_sector(ex, deleted_cmd);
                } else if ex.mt && ex.h == 0 {
                    ex.h = 1;
                    ex.head = 1;
                    ex.r = 1;
                    self.prepare_next_read_sector(ex, deleted_cmd);
                } else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::EN;
                    self.enter_result_from_exec(ex);
                }
            }
            ExecKind::ReadDiagnostic => {
                if ex.diag_sectors_done >= u16::from(ex.eot) {
                    ex.st0 = self.diag_termination_st0(&ex);
                    self.enter_result_from_exec(ex);
                } else {
                    self.prepare_next_diag_sector(ex);
                }
            }
            ExecKind::WriteData { .. } => {
                if ex.r < ex.eot {
                    ex.r = ex.r.wrapping_add(1);
                    self.prepare_next_write_sector(ex);
                } else if ex.mt && ex.h == 0 {
                    ex.h = 1;
                    ex.head = 1;
                    ex.r = 1;
                    self.prepare_next_write_sector(ex);
                } else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::EN;
                    self.enter_result_from_exec(ex);
                }
            }
            ExecKind::Scan { .. } => {
                let step = if ex.dtl == 0 { 1 } else { ex.dtl };
                if ex.r.checked_add(step).is_some_and(|nr| nr <= ex.eot) {
                    ex.r += step;
                    self.prepare_next_scan_sector(ex);
                } else if ex.mt && ex.h == 0 {
                    ex.h = 1;
                    ex.head = 1;
                    ex.r = 1;
                    self.prepare_next_scan_sector(ex);
                } else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::EN;
                    ex.st2 |= st2::SN;
                    self.enter_result_from_exec(ex);
                }
            }
            ExecKind::FormatTrack | ExecKind::ReadId => {}
        }
    }

    // ---- Command Decoding & Dispatch ----

    const fn command_length(cmd: u8) -> u8 {
        match cmd & 0x1F {
            0x02 => 9, // Read Diagnostic (Read Track)
            0x03 => 3, // Specify
            0x04 => 2, // Sense Drive Status
            0x05 => 9, // Write Data
            0x06 => 9, // Read Data
            0x07 => 2, // Recalibrate
            0x08 => 1, // Sense Interrupt Status
            0x09 => 9, // Write Deleted Data
            0x0A => 2, // Read ID
            0x0C => 9, // Read Deleted Data
            0x0D => 6, // Format Track
            0x0F => 3, // Seek
            0x11 => 9, // Scan Equal
            0x19 => 9, // Scan Low or Equal
            0x1D => 9, // Scan High or Equal
            _ => 1,    // Invalid Command
        }
    }

    fn execute_command(&mut self) {
        let cmd = self.cmd_buf[0];
        let opcode = cmd & 0x1F;
        self.cmd_len = 0;
        self.cmd_expected = 0;

        match opcode {
            0x02 => self.cmd_data_9byte(ExecKind::ReadDiagnostic),
            0x03 => self.cmd_specify(),
            0x04 => self.cmd_sense_drive_status(),
            0x05 => self.cmd_data_9byte(ExecKind::WriteData { deleted_cmd: false }),
            0x06 => self.cmd_data_9byte(ExecKind::ReadData { deleted_cmd: false }),
            0x07 => self.cmd_recalibrate(),
            0x08 => self.cmd_sense_interrupt_status(),
            0x09 => self.cmd_data_9byte(ExecKind::WriteData { deleted_cmd: true }),
            0x0A => self.cmd_read_id(),
            0x0C => self.cmd_data_9byte(ExecKind::ReadData { deleted_cmd: true }),
            0x0D => self.cmd_format_track(),
            0x0F => self.cmd_seek(),
            0x11 => self.cmd_data_9byte(ExecKind::Scan {
                mode: ScanMode::Equal,
            }),
            0x19 => self.cmd_data_9byte(ExecKind::Scan {
                mode: ScanMode::LowOrEqual,
            }),
            0x1D => self.cmd_data_9byte(ExecKind::Scan {
                mode: ScanMode::HighOrEqual,
            }),
            _ => {
                // Invalid command: 1-byte result [ST0 = 0x80], no IRQ.
                self.enter_result(&[st0::IC_INVALID], false);
            }
        }
    }

    fn cmd_specify(&mut self) {
        let b1 = self.cmd_buf[1];
        let b2 = self.cmd_buf[2];
        self.srt = (b1 >> 4) & 0x0F;
        self.hut = b1 & 0x0F;
        self.hlt = (b2 >> 1) & 0x7F;
        self.non_dma = (b2 & 0x01) != 0;
        self.phase = Upd765Phase::Idle;
    }

    fn cmd_sense_drive_status(&mut self) {
        let b1 = self.cmd_buf[1];
        let unit = b1 & 0x03;
        let head = (b1 >> 2) & 0x01;
        let mut s3 = (head << 2) | unit;

        let u = usize::from(unit);
        if u < self.active_drives {
            let drv = &self.drives[u];
            if drv.at_track0() {
                s3 |= st3::T0;
            }
            if drv.is_write_protected() {
                s3 |= st3::WP;
            }
            if self.is_drive_ready(u) {
                s3 |= st3::RY;
            }
            if drv.is_two_sided() {
                s3 |= st3::TS;
            }
        }
        self.enter_result(&[s3], false);
    }

    fn cmd_sense_interrupt_status(&mut self) {
        if let Some((s0, pcn)) = self.pop_interrupt() {
            if self.int_queue_len == 0 {
                self.seek_irq = false;
            }
            self.enter_result(&[s0, pcn], false);
        } else {
            self.enter_result(&[st0::IC_INVALID], false);
        }
    }

    fn cmd_recalibrate(&mut self) {
        let unit = usize::from(self.cmd_buf[1] & 0x03);
        self.drive_busy |= 1 << unit;
        self.seek_ops[unit] = Some(SeekOp {
            recalibrate: true,
            head: 0,
            target_track: 0,
            steps_remaining: RECALIBRATE_MAX_STEPS,
            timer: self.step_rate_cycles(unit),
        });
        self.phase = Upd765Phase::Idle;
    }

    fn cmd_seek(&mut self) {
        let unit = usize::from(self.cmd_buf[1] & 0x03);
        let head = (self.cmd_buf[1] >> 2) & 0x01;
        let ncn = self.cmd_buf[2];
        self.drive_busy |= 1 << unit;
        self.seek_ops[unit] = Some(SeekOp {
            recalibrate: false,
            head,
            target_track: ncn,
            steps_remaining: 0,
            timer: self.step_rate_cycles(unit),
        });
        self.phase = Upd765Phase::Idle;
    }

    fn cmd_read_id(&mut self) {
        let cmd = self.cmd_buf[0];
        let b1 = self.cmd_buf[1];
        let unit = b1 & 0x03;
        let head = (b1 >> 2) & 0x01;
        let mf = (cmd & 0x40) != 0;

        let mut ex = self.make_exec_state(ExecKind::ReadId, false, mf, false, unit, head);
        let u = usize::from(unit);
        if !self.is_drive_mounted_and_powered(u) {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (head << 2) | unit;
            self.enter_result_from_exec(ex);
            return;
        }
        if matches!(self.motor_states[u], MotorState::SpinningUp(_)) {
            ex.waiting_spinup = true;
            self.exec = Some(ex);
            self.phase = Upd765Phase::Execution;
            return;
        }
        self.finish_read_id(ex);
    }

    fn finish_read_id(&mut self, mut ex: ExecState) {
        let u = usize::from(ex.unit);
        if !self.is_drive_ready(u) {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
            self.enter_result_from_exec(ex);
            return;
        }

        let drv = &mut self.drives[u];
        let track = drv.current_track;
        match drv.media.as_ref() {
            Some(DriveMedia::D88 { image, .. }) => {
                let tidx = D88Disk::track_index(track, ex.head);
                if let Some((_, sec)) =
                    image.next_sector_id(tidx, &mut drv.rotational_index, Some(ex.mf))
                {
                    ex.c = sec.c;
                    ex.h = sec.h;
                    ex.r = sec.r;
                    ex.n = sec.n;
                    if sec.has_missing_am() {
                        ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                        ex.st1 = st1::MA;
                    } else if sec.has_id_crc_error() {
                        ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                        ex.st1 = st1::DE;
                    } else {
                        ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
                    }
                } else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 = st1::MA;
                }
            }
            Some(DriveMedia::Dim { image, .. }) => {
                if !image.is_track_present(track, ex.head) {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 = st1::MA;
                } else {
                    let media = image.media_type();
                    let spt = usize::from(media.sectors_per_track());
                    let idx = drv.rotational_index % spt;
                    drv.rotational_index = (idx + 1) % spt;
                    let tidx = DimImage::track_index(track, ex.head);
                    ex.c = track;
                    ex.h = ex.head;
                    ex.r = media.sector_id_for_slot(tidx, idx).unwrap_or(1);
                    ex.n = media.sector_size_code();
                    ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
                }
            }
            Some(DriveMedia::Xdf { .. }) => {
                let geometry = XDF_GEOMETRY;
                if track >= geometry.tracks || ex.head >= geometry.sides {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 = st1::MA;
                } else {
                    let spt = usize::from(geometry.sectors_per_track);
                    let idx = drv.rotational_index % spt;
                    drv.rotational_index = (idx + 1) % spt;
                    ex.c = track;
                    ex.h = ex.head;
                    ex.r = (idx as u8) + 1;
                    ex.n = geometry.sector_size_code();
                    ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
                }
            }
            Some(DriveMedia::Raw(raw)) => {
                let geometry = &raw.geometry;
                if track >= geometry.tracks || ex.head >= geometry.sides {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 = st1::MA;
                } else {
                    let spt = usize::from(geometry.sectors_per_track);
                    let idx = drv.rotational_index % spt;
                    drv.rotational_index = (idx + 1) % spt;
                    ex.c = track;
                    ex.h = ex.head;
                    ex.r = (idx as u8) + 1;
                    ex.n = geometry.sector_size_code();
                    ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
                }
            }
            None => {
                ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
            }
        }
        self.enter_result_from_exec(ex);
    }

    fn cmd_data_9byte(&mut self, kind: ExecKind) {
        let cmd = self.cmd_buf[0];
        let b1 = self.cmd_buf[1];
        let unit = b1 & 0x03;
        let head = (b1 >> 2) & 0x01;
        let mt = (cmd & 0x80) != 0 && !matches!(kind, ExecKind::ReadDiagnostic);
        let mf = (cmd & 0x40) != 0;
        let sk = (cmd & 0x20) != 0;

        let mut ex = self.make_exec_state(kind, mt, mf, sk, unit, head);
        ex.c = self.cmd_buf[2];
        ex.h = self.cmd_buf[3];
        ex.r = self.cmd_buf[4];
        ex.n = self.cmd_buf[5];
        ex.eot = self.cmd_buf[6];
        ex.gpl = self.cmd_buf[7];
        ex.dtl = self.cmd_buf[8];

        let u = usize::from(unit);
        if !self.is_drive_mounted_and_powered(u) {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (head << 2) | unit;
            self.enter_result_from_exec(ex);
            return;
        }

        if matches!(kind, ExecKind::WriteData { .. }) && self.is_write_protected(u) {
            ex.st0 = st0::IC_ABNORMAL | (head << 2) | unit;
            ex.st1 = st1::NW;
            self.enter_result_from_exec(ex);
            return;
        }

        if matches!(kind, ExecKind::ReadDiagnostic) {
            // Read Diagnostic starts with ND set; cleared once any sector ID matches (C,H,R,N).
            ex.st1 |= st1::ND;
            if ex.eot == 0 {
                ex.st0 = st0::IC_NORMAL | (head << 2) | unit;
                self.enter_result_from_exec(ex);
                return;
            }
        }

        if matches!(self.motor_states[u], MotorState::SpinningUp(_)) {
            ex.waiting_spinup = true;
            self.exec = Some(ex);
            self.phase = Upd765Phase::Execution;
            return;
        }

        self.start_exec_after_spinup(ex);
    }

    fn cmd_format_track(&mut self) {
        let cmd = self.cmd_buf[0];
        let b1 = self.cmd_buf[1];
        let unit = b1 & 0x03;
        let head = (b1 >> 2) & 0x01;
        let mf = (cmd & 0x40) != 0;
        let n = self.cmd_buf[2];
        let sc = self.cmd_buf[3];
        let gpl = self.cmd_buf[4];
        let filler = self.cmd_buf[5];

        let mut ex = self.make_exec_state(ExecKind::FormatTrack, false, mf, false, unit, head);
        ex.c = self.pcn[usize::from(unit)];
        ex.h = head;
        ex.r = 1;
        ex.n = n;
        ex.eot = sc;
        ex.gpl = gpl;
        ex.format_n = n;
        ex.format_sc = sc;
        ex.format_filler = filler;

        let u = usize::from(unit);
        if !self.is_drive_mounted_and_powered(u) {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (head << 2) | unit;
            self.enter_result_from_exec(ex);
            return;
        }
        if self.is_write_protected(u) {
            ex.st0 = st0::IC_ABNORMAL | (head << 2) | unit;
            ex.st1 = st1::NW;
            self.enter_result_from_exec(ex);
            return;
        }
        if sc == 0 {
            ex.st0 = st0::IC_NORMAL | (head << 2) | unit;
            self.enter_result_from_exec(ex);
            return;
        }
        if matches!(self.motor_states[u], MotorState::SpinningUp(_)) {
            ex.waiting_spinup = true;
            self.exec = Some(ex);
            self.phase = Upd765Phase::Execution;
            return;
        }
        self.start_exec_after_spinup(ex);
    }

    fn make_exec_state(
        &self,
        kind: ExecKind,
        mt: bool,
        mf: bool,
        sk: bool,
        unit: u8,
        head: u8,
    ) -> ExecState {
        let u = usize::from(unit);
        ExecState {
            kind,
            mt,
            mf,
            sk,
            unit,
            head,
            c: 0,
            h: head,
            r: 0,
            n: 0,
            eot: 0,
            gpl: 0,
            dtl: 0,
            format_n: 0,
            format_sc: 0,
            format_filler: 0,
            format_id_buf: [0; 4],
            format_id_pos: 0,
            format_id_count: 0,
            matched_sector_idx: 0,
            diag_sector_idx: 0,
            diag_sectors_done: 0,
            scan_rel: ScanRelation::Equal,
            sectors_transferred: 0,
            waiting_spinup: false,
            byte_ready: false,
            in_sector_gap: false,
            tc_latched: false,
            stop_after_sector: false,
            pending_data_crc_error: false,
            byte_timer: self.byte_cycles(u, mf),
            overrun_timer: self.overrun_cycles(u, mf),
            st0: (head << 2) | unit,
            st1: 0,
            st2: 0,
        }
    }

    fn start_exec_after_spinup(&mut self, ex: ExecState) {
        self.transfer_pos = 0;
        self.transfer_len = 0;
        match ex.kind {
            ExecKind::ReadId => self.finish_read_id(ex),
            ExecKind::ReadData { deleted_cmd } => self.prepare_next_read_sector(ex, deleted_cmd),
            ExecKind::ReadDiagnostic => self.prepare_next_diag_sector(ex),
            ExecKind::WriteData { .. } => self.prepare_next_write_sector(ex),
            ExecKind::FormatTrack => self.set_byte_ready(ex),
            ExecKind::Scan { .. } => self.prepare_next_scan_sector(ex),
        }
    }

    fn set_byte_ready(&mut self, mut ex: ExecState) {
        let u = usize::from(ex.unit);
        ex.byte_ready = true;
        ex.overrun_timer = self.overrun_cycles(u, ex.mf);
        self.exec = Some(ex);
        self.phase = Upd765Phase::Execution;
        // In Non-DMA mode (ND=1), every RQM byte transition asserts INT!
        if self.non_dma {
            self.data_irq = true;
        }
    }

    // ---- Sector Lookup & Loading (Zero Heap Allocation) ----

    /// Computes transfer byte count for `(N, DTL)` per uPD765A spec.
    #[inline]
    fn sector_transfer_len(n: u8, dtl: u8) -> usize {
        if n == 0 {
            if dtl == 0 || dtl >= 128 {
                128
            } else {
                usize::from(dtl)
            }
        } else {
            let shift = n.min(6);
            (128usize << shift).min(MAX_UPD765_SECTOR_SIZE)
        }
    }

    /// Loads sector `(C, H, R, N)` into `self.transfer_buf[..transfer_len]` for Read or Scan.
    ///
    /// Returns `Ok(is_deleted)` on match, or `Err(())` with `ex.st0/st1/st2` populated on error.
    fn load_sector_for_read(&mut self, ex: &mut ExecState) -> Result<bool, ()> {
        let u = usize::from(ex.unit);
        if !self.is_drive_ready(u) {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
            return Err(());
        }
        let req_len = Self::sector_transfer_len(ex.n, ex.dtl);
        let drv = &mut self.drives[u];
        let phys_track = drv.current_track;

        match drv.media.as_mut() {
            Some(DriveMedia::D88 { image, .. }) => {
                let tidx = D88Disk::track_index(phys_track, ex.head);
                let Some(track) = image.active_disk().track(tidx) else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    return Err(());
                };
                if !track.has_density(ex.mf) {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    return Err(());
                }
                let Some((sec_idx, sec)) = track.find_sector_from(
                    ex.c,
                    ex.h,
                    ex.r,
                    ex.n,
                    Some(ex.mf),
                    drv.rotational_index,
                ) else {
                    Self::classify_d88_id_miss(track, ex);
                    return Err(());
                };

                drv.rotational_index = (sec_idx + 1) % track.sectors.len();
                ex.matched_sector_idx = sec_idx as u16;

                if sec.has_missing_am() {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    return Err(());
                }
                if sec.has_id_crc_error() {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::DE;
                    return Err(());
                }
                if sec.has_missing_dam() {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    ex.st2 |= st2::MD;
                    return Err(());
                }

                ex.pending_data_crc_error = sec.has_data_crc_error();
                let is_deleted = sec.is_deleted();

                let copy_len = req_len.min(sec.data.len());
                self.transfer_buf[..copy_len].copy_from_slice(&sec.data[..copy_len]);
                if copy_len < req_len {
                    self.transfer_buf[copy_len..req_len].fill(0);
                }
                self.transfer_len = req_len;
                self.transfer_pos = 0;
                Ok(is_deleted)
            }
            Some(DriveMedia::Dim {
                image,
                deleted_marks,
                ..
            }) => {
                let media = image.media_type();
                if !image.is_track_present(phys_track, ex.head) {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    return Err(());
                }
                if phys_track != ex.c {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::ND;
                    ex.st2 |= st2::WC;
                    return Err(());
                }
                let tidx = DimImage::track_index(phys_track, ex.head);
                let Some(slot) = (if ex.h == ex.head && ex.n == media.sector_size_code() {
                    media.slot_for_sector_id(tidx, ex.r)
                } else {
                    None
                }) else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::ND;
                    return Err(());
                };
                let Ok(sec_data) = image.read_sector_by_slot(phys_track, ex.head, slot) else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::ND;
                    return Err(());
                };
                let sec_size = sec_data.len();
                self.transfer_buf[..sec_size].copy_from_slice(sec_data);
                ex.pending_data_crc_error = false;
                self.transfer_len = req_len.min(sec_size);
                self.transfer_pos = 0;
                let mark_idx = tidx * usize::from(media.sectors_per_track()) + slot;
                Ok(Upd765Drive::bitset_get(deleted_marks, mark_idx))
            }
            Some(DriveMedia::Xdf {
                image,
                deleted_marks,
                ..
            }) => {
                let geom = XDF_GEOMETRY;
                if !Self::validate_raw_id(geom, phys_track, ex) {
                    return Err(());
                }
                let Ok(sec_data) = image.read_sector(ex.c, ex.h, ex.r) else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::ND;
                    return Err(());
                };
                let sec_size = sec_data.len();
                self.transfer_buf[..sec_size].copy_from_slice(sec_data);
                ex.pending_data_crc_error = false;
                self.transfer_len = req_len.min(sec_size);
                self.transfer_pos = 0;
                Ok(Upd765Drive::raw_is_deleted(
                    geom,
                    deleted_marks,
                    ex.c,
                    ex.h,
                    ex.r,
                ))
            }
            Some(DriveMedia::Raw(raw)) => {
                let geom = raw.geometry;
                if !Self::validate_raw_id(geom, phys_track, ex) {
                    return Err(());
                }
                let Some(rel_offset) = geom.chs_to_offset(ex.c, ex.h, ex.r) else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::ND;
                    return Err(());
                };
                let offset = raw.data_offset.saturating_add(rel_offset);
                let sec_size = usize::from(geom.sector_size);
                if raw
                    .storage
                    .read_exact_at(offset, &mut self.transfer_buf[..sec_size])
                    .is_err()
                {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::ND;
                    return Err(());
                }
                ex.pending_data_crc_error = false;
                self.transfer_len = req_len.min(sec_size);
                self.transfer_pos = 0;
                Ok(Upd765Drive::raw_is_deleted(
                    geom,
                    &raw.deleted_marks,
                    ex.c,
                    ex.h,
                    ex.r,
                ))
            }
            None => {
                ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
                Err(())
            }
        }
    }

    fn classify_d88_id_miss(track: &crate::d88::D88Track, ex: &mut ExecState) {
        ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
        ex.st1 |= st1::ND;
        let mut any_matching_cyl = false;
        let mut all_bad_cyl = true;
        let mut saw_any = false;
        for sec in &track.sectors {
            if sec.is_mfm() != ex.mf {
                continue;
            }
            saw_any = true;
            if sec.c == ex.c {
                any_matching_cyl = true;
            }
            if sec.c != 0xFF {
                all_bad_cyl = false;
            }
        }
        if saw_any && !any_matching_cyl {
            ex.st2 |= st2::WC;
            if all_bad_cyl && ex.c != 0xFF {
                ex.st2 |= st2::BC;
            }
        }
    }

    fn validate_raw_id(geom: DiskGeometry, phys_track: u8, ex: &mut ExecState) -> bool {
        if phys_track >= geom.tracks || ex.head >= geom.sides {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 |= st1::MA;
            return false;
        }
        if phys_track != ex.c {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 |= st1::ND;
            ex.st2 |= st2::WC;
            return false;
        }
        if ex.h != ex.head || ex.n != geom.sector_size_code() {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 |= st1::ND;
            return false;
        }
        if geom.chs_to_offset(ex.c, ex.h, ex.r).is_none() {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 |= st1::ND;
            return false;
        }
        true
    }

    fn prepare_next_read_sector(&mut self, mut ex: ExecState, deleted_cmd: bool) {
        loop {
            let Ok(is_deleted) = self.load_sector_for_read(&mut ex) else {
                self.enter_result_from_exec(ex);
                return;
            };
            let mark_mismatch = is_deleted != deleted_cmd;
            if mark_mismatch && ex.sk {
                ex.st2 |= st2::CM;
                if ex.r < ex.eot {
                    ex.r = ex.r.wrapping_add(1);
                    continue;
                } else if ex.mt && ex.h == 0 {
                    ex.h = 1;
                    ex.head = 1;
                    ex.r = 1;
                    continue;
                } else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::EN | st1::ND;
                    self.enter_result_from_exec(ex);
                    return;
                }
            }
            if mark_mismatch {
                ex.st2 |= st2::CM;
                ex.stop_after_sector = true;
            }
            self.set_byte_ready(ex);
            return;
        }
    }

    fn prepare_next_diag_sector(&mut self, mut ex: ExecState) {
        let u = usize::from(ex.unit);
        if !self.is_drive_ready(u) {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
            self.enter_result_from_exec(ex);
            return;
        }

        let req_len = Self::sector_transfer_len(ex.n, ex.dtl);
        let drv = &mut self.drives[u];
        let phys_track = drv.current_track;

        match drv.media.as_mut() {
            Some(DriveMedia::D88 { image, .. }) => {
                let tidx = D88Disk::track_index(phys_track, ex.head);
                let Some(track) = image.active_disk().track(tidx) else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                };
                if !track.has_density(ex.mf) {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                }

                // Find next physical sector on track matching density starting at diag_sector_idx.
                let count = track.sectors.len();
                let mut idx = usize::from(ex.diag_sector_idx) % count;
                let mut found = None;
                for _ in 0..count {
                    let sec = &track.sectors[idx];
                    if sec.is_mfm() == ex.mf {
                        found = Some((idx, sec));
                        break;
                    }
                    idx = (idx + 1) % count;
                }
                let Some((sec_idx, sec)) = found else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                };

                ex.diag_sector_idx = ((sec_idx + 1) % count) as u16;
                if sec.c == ex.c && sec.h == ex.h && sec.r == ex.r && sec.n == ex.n {
                    ex.st1 &= !st1::ND;
                }
                if sec.has_id_crc_error() {
                    ex.st1 |= st1::DE;
                }
                if sec.has_data_crc_error() {
                    ex.st1 |= st1::DE;
                    ex.st2 |= st2::DD;
                }
                if sec.is_deleted() {
                    ex.st2 |= st2::CM;
                }

                let copy_len = req_len.min(sec.data.len());
                self.transfer_buf[..copy_len].copy_from_slice(&sec.data[..copy_len]);
                if copy_len < req_len {
                    self.transfer_buf[copy_len..req_len].fill(0);
                }
                self.transfer_len = req_len;
                self.transfer_pos = 0;
                self.set_byte_ready(ex);
            }
            Some(DriveMedia::Dim {
                image,
                deleted_marks,
                ..
            }) => {
                if !image.is_track_present(phys_track, ex.head) {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                }
                let media = image.media_type();
                let spt = usize::from(media.sectors_per_track());
                let idx = usize::from(ex.diag_sector_idx) % spt;
                let tidx = DimImage::track_index(phys_track, ex.head);
                let phys_r = media.sector_id_for_slot(tidx, idx).unwrap_or(1);
                ex.diag_sector_idx = ((idx + 1) % spt) as u16;

                if phys_track == ex.c
                    && ex.head == ex.h
                    && phys_r == ex.r
                    && media.sector_size_code() == ex.n
                {
                    ex.st1 &= !st1::ND;
                }
                let mark_idx = tidx * spt + idx;
                if Upd765Drive::bitset_get(deleted_marks, mark_idx) {
                    ex.st2 |= st2::CM;
                }
                let Ok(sec_data) = image.read_sector_by_slot(phys_track, ex.head, idx) else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                };
                let sec_size = sec_data.len();
                self.transfer_buf[..sec_size].copy_from_slice(sec_data);
                if req_len > sec_size {
                    self.transfer_buf[sec_size..req_len].fill(0);
                }
                self.transfer_len = req_len;
                self.transfer_pos = 0;
                self.set_byte_ready(ex);
            }
            Some(DriveMedia::Xdf {
                image,
                deleted_marks,
                ..
            }) => {
                let geom = XDF_GEOMETRY;
                if phys_track >= geom.tracks || ex.head >= geom.sides {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                }
                let spt = usize::from(geom.sectors_per_track);
                let idx = usize::from(ex.diag_sector_idx) % spt;
                let phys_r = (idx as u8) + 1;
                ex.diag_sector_idx = ((idx + 1) % spt) as u16;

                if phys_track == ex.c
                    && ex.head == ex.h
                    && phys_r == ex.r
                    && geom.sector_size_code() == ex.n
                {
                    ex.st1 &= !st1::ND;
                }
                if Upd765Drive::raw_is_deleted(geom, deleted_marks, phys_track, ex.head, phys_r) {
                    ex.st2 |= st2::CM;
                }
                let Ok(sec_data) = image.read_sector(phys_track, ex.head, phys_r) else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                };
                let sec_size = sec_data.len();
                self.transfer_buf[..sec_size].copy_from_slice(sec_data);
                if req_len > sec_size {
                    self.transfer_buf[sec_size..req_len].fill(0);
                }
                self.transfer_len = req_len;
                self.transfer_pos = 0;
                self.set_byte_ready(ex);
            }
            Some(DriveMedia::Raw(raw)) => {
                let geom = raw.geometry;
                if phys_track >= geom.tracks || ex.head >= geom.sides {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                }
                let spt = usize::from(geom.sectors_per_track);
                let idx = usize::from(ex.diag_sector_idx) % spt;
                let phys_r = (idx as u8) + 1;
                ex.diag_sector_idx = ((idx + 1) % spt) as u16;

                if phys_track == ex.c
                    && ex.head == ex.h
                    && phys_r == ex.r
                    && geom.sector_size_code() == ex.n
                {
                    ex.st1 &= !st1::ND;
                }
                if Upd765Drive::raw_is_deleted(
                    geom,
                    &raw.deleted_marks,
                    phys_track,
                    ex.head,
                    phys_r,
                ) {
                    ex.st2 |= st2::CM;
                }

                let sec_size = usize::from(geom.sector_size);
                let Some(rel_offset) = geom.chs_to_offset(phys_track, ex.head, phys_r) else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                };
                let offset = raw.data_offset.saturating_add(rel_offset);
                if raw
                    .storage
                    .read_exact_at(offset, &mut self.transfer_buf[..sec_size])
                    .is_err()
                {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                }
                if req_len > sec_size {
                    self.transfer_buf[sec_size..req_len].fill(0);
                }
                self.transfer_len = req_len;
                self.transfer_pos = 0;
                self.set_byte_ready(ex);
            }
            None => {
                ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
                self.enter_result_from_exec(ex);
            }
        }
    }

    fn prepare_next_write_sector(&mut self, mut ex: ExecState) {
        let u = usize::from(ex.unit);
        if !self.is_drive_ready(u) {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
            self.enter_result_from_exec(ex);
            return;
        }
        if self.is_write_protected(u) {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 |= st1::NW;
            self.enter_result_from_exec(ex);
            return;
        }

        let req_len = Self::sector_transfer_len(ex.n, ex.dtl);
        let drv = &mut self.drives[u];
        let phys_track = drv.current_track;

        match drv.media.as_ref() {
            Some(DriveMedia::D88 { image, .. }) => {
                let tidx = D88Disk::track_index(phys_track, ex.head);
                let Some(track) = image.active_disk().track(tidx) else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                };
                if !track.has_density(ex.mf) {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                }
                let Some((sec_idx, sec)) = track.find_sector_from(
                    ex.c,
                    ex.h,
                    ex.r,
                    ex.n,
                    Some(ex.mf),
                    drv.rotational_index,
                ) else {
                    Self::classify_d88_id_miss(track, &mut ex);
                    self.enter_result_from_exec(ex);
                    return;
                };
                if sec.has_id_crc_error() {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::DE;
                    self.enter_result_from_exec(ex);
                    return;
                }
                drv.rotational_index = (sec_idx + 1) % track.sectors.len();
                ex.matched_sector_idx = sec_idx as u16;
                self.transfer_len = req_len;
                self.transfer_pos = 0;
                self.set_byte_ready(ex);
            }
            Some(DriveMedia::Dim { image, .. }) => {
                let media = image.media_type();
                if !image.is_track_present(phys_track, ex.head) {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::MA;
                    self.enter_result_from_exec(ex);
                    return;
                }
                if phys_track != ex.c {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::ND;
                    ex.st2 |= st2::WC;
                    self.enter_result_from_exec(ex);
                    return;
                }
                let tidx = DimImage::track_index(phys_track, ex.head);
                if ex.h != ex.head
                    || ex.n != media.sector_size_code()
                    || media.slot_for_sector_id(tidx, ex.r).is_none()
                {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::ND;
                    self.enter_result_from_exec(ex);
                    return;
                }
                self.transfer_len = req_len.min(usize::from(media.sector_size()));
                self.transfer_pos = 0;
                self.set_byte_ready(ex);
            }
            Some(DriveMedia::Xdf { .. }) => {
                if !Self::validate_raw_id(XDF_GEOMETRY, phys_track, &mut ex) {
                    self.enter_result_from_exec(ex);
                    return;
                }
                self.transfer_len = req_len.min(usize::from(XDF_GEOMETRY.sector_size));
                self.transfer_pos = 0;
                self.set_byte_ready(ex);
            }
            Some(DriveMedia::Raw(raw)) => {
                if !Self::validate_raw_id(raw.geometry, phys_track, &mut ex) {
                    self.enter_result_from_exec(ex);
                    return;
                }
                self.transfer_len = req_len.min(usize::from(raw.geometry.sector_size));
                self.transfer_pos = 0;
                self.set_byte_ready(ex);
            }
            None => {
                ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
                self.enter_result_from_exec(ex);
            }
        }
    }

    fn prepare_next_scan_sector(&mut self, mut ex: ExecState) {
        loop {
            let Ok(is_deleted) = self.load_sector_for_read(&mut ex) else {
                self.enter_result_from_exec(ex);
                return;
            };
            if is_deleted && ex.sk {
                ex.st2 |= st2::CM;
                let step = if ex.dtl == 0 { 1 } else { ex.dtl };
                if ex.r.checked_add(step).is_some_and(|nr| nr <= ex.eot) {
                    ex.r += step;
                    continue;
                } else if ex.mt && ex.h == 0 {
                    ex.h = 1;
                    ex.head = 1;
                    ex.r = 1;
                    continue;
                } else {
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::EN;
                    ex.st2 |= st2::SN;
                    self.enter_result_from_exec(ex);
                    return;
                }
            }
            if is_deleted {
                ex.st2 |= st2::CM;
            }
            ex.scan_rel = ScanRelation::Equal;
            self.set_byte_ready(ex);
            return;
        }
    }

    // ---- Post-Sector Completion Handlers ----

    fn on_read_sector_complete(&mut self, mut ex: ExecState) {
        ex.sectors_transferred = ex.sectors_transferred.saturating_add(1);
        let u = usize::from(ex.unit);

        if matches!(ex.kind, ExecKind::ReadDiagnostic) {
            ex.diag_sectors_done = ex.diag_sectors_done.saturating_add(1);
            if ex.tc_latched {
                ex.st0 = self.diag_termination_st0(&ex);
                self.enter_result_from_exec(ex);
                return;
            }
            ex.in_sector_gap = true;
            ex.byte_timer = self.byte_cycles(u, ex.mf);
            self.exec = Some(ex);
            return;
        }

        if ex.pending_data_crc_error {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 |= st1::DE;
            ex.st2 |= st2::DD;
            self.enter_result_from_exec(ex);
            return;
        }

        if ex.stop_after_sector {
            ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
            self.enter_result_from_exec(ex);
            return;
        }

        if ex.tc_latched {
            self.advance_sector_address(&mut ex);
            ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
            self.enter_result_from_exec(ex);
            return;
        }

        // Wait one byte interval in inter-sector gap so immediate TC terminates cleanly.
        ex.in_sector_gap = true;
        ex.byte_timer = self.byte_cycles(u, ex.mf);
        self.exec = Some(ex);
    }

    fn on_write_sector_complete(&mut self, mut ex: ExecState) {
        ex.sectors_transferred = ex.sectors_transferred.saturating_add(1);
        let u = usize::from(ex.unit);

        if ex.st1 != 0 {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            self.enter_result_from_exec(ex);
            return;
        }
        if ex.tc_latched {
            self.advance_sector_address(&mut ex);
            ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
            self.enter_result_from_exec(ex);
            return;
        }
        ex.in_sector_gap = true;
        ex.byte_timer = self.byte_cycles(u, ex.mf);
        self.exec = Some(ex);
    }

    fn on_scan_sector_complete(&mut self, mut ex: ExecState, mode: ScanMode) {
        ex.sectors_transferred = ex.sectors_transferred.saturating_add(1);
        let u = usize::from(ex.unit);

        let satisfied = match mode {
            ScanMode::Equal => ex.scan_rel == ScanRelation::Equal,
            ScanMode::LowOrEqual => {
                matches!(ex.scan_rel, ScanRelation::Equal | ScanRelation::DiskLess)
            }
            ScanMode::HighOrEqual => {
                matches!(ex.scan_rel, ScanRelation::Equal | ScanRelation::DiskGreater)
            }
        };

        if satisfied {
            ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
            ex.st2 &= !st2::SN;
            if ex.scan_rel == ScanRelation::Equal {
                ex.st2 |= st2::SH;
            } else {
                ex.st2 &= !st2::SH;
            }
            self.enter_result_from_exec(ex);
            return;
        }

        if ex.tc_latched {
            ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
            ex.st2 |= st2::SN;
            ex.st2 &= !st2::SH;
            self.enter_result_from_exec(ex);
            return;
        }

        ex.in_sector_gap = true;
        ex.byte_timer = self.byte_cycles(u, ex.mf);
        self.exec = Some(ex);
    }

    #[inline]
    fn diag_termination_st0(&self, ex: &ExecState) -> u8 {
        let ic = if (ex.st1 & (st1::DE | st1::OR | st1::MA)) != 0 {
            st0::IC_ABNORMAL
        } else {
            st0::IC_NORMAL
        };
        ic | (ex.head << 2) | ex.unit
    }

    // ---- Media Mutations (Write Sector / Format Track) ----

    fn commit_write_sector(&mut self, ex: &mut ExecState, deleted_cmd: bool) {
        let u = usize::from(ex.unit);
        let len = self.transfer_len;
        let drv = &mut self.drives[u];
        let phys_track = drv.current_track;

        match drv.media.as_mut() {
            Some(DriveMedia::D88 { image, .. }) => {
                let tidx = D88Disk::track_index(phys_track, ex.head);
                let sidx = usize::from(ex.matched_sector_idx);
                // When N == 0 and DTL < 128, pad written sector to full 128 bytes.
                let write_len = if ex.n == 0 && len < 128 {
                    self.transfer_buf[len..128].fill(0);
                    128
                } else {
                    len
                };
                match image.write_sector_by_index(
                    tidx,
                    sidx,
                    &self.transfer_buf[..write_len],
                    deleted_cmd,
                ) {
                    Ok(()) => {}
                    Err(D88Error::WriteProtected) => ex.st1 |= st1::NW,
                    Err(_) => ex.st1 |= st1::ND,
                }
            }
            Some(DriveMedia::Dim {
                image,
                deleted_marks,
                ..
            }) => {
                let media = image.media_type();
                let sec_size = usize::from(media.sector_size());
                if len < sec_size {
                    self.transfer_buf[len..sec_size].fill(0);
                }
                let tidx = DimImage::track_index(ex.c, ex.h);
                let Some(slot) = media.slot_for_sector_id(tidx, ex.r) else {
                    ex.st1 |= st1::ND;
                    return;
                };
                match image.write_sector_by_slot(ex.c, ex.h, slot, &self.transfer_buf[..sec_size]) {
                    Ok(()) => {
                        let mark_idx = tidx * usize::from(media.sectors_per_track()) + slot;
                        Upd765Drive::bitset_set(deleted_marks, mark_idx, deleted_cmd);
                    }
                    Err(DimError::WriteProtected) => ex.st1 |= st1::NW,
                    Err(_) => ex.st1 |= st1::ND,
                }
            }
            Some(DriveMedia::Xdf {
                image,
                deleted_marks,
                ..
            }) => {
                let geom = XDF_GEOMETRY;
                let sec_size = usize::from(geom.sector_size);
                if len < sec_size {
                    self.transfer_buf[len..sec_size].fill(0);
                }
                match image.write_sector(ex.c, ex.h, ex.r, &self.transfer_buf[..sec_size]) {
                    Ok(()) => {
                        Upd765Drive::raw_set_deleted(
                            geom,
                            deleted_marks,
                            ex.c,
                            ex.h,
                            ex.r,
                            deleted_cmd,
                        );
                    }
                    Err(XdfError::WriteProtected) => ex.st1 |= st1::NW,
                    Err(_) => ex.st1 |= st1::ND,
                }
            }
            Some(DriveMedia::Raw(raw)) => {
                let geom = raw.geometry;
                let sec_size = usize::from(geom.sector_size);
                if len < sec_size {
                    self.transfer_buf[len..sec_size].fill(0);
                }
                let Some(rel_offset) = geom.chs_to_offset(ex.c, ex.h, ex.r) else {
                    ex.st1 |= st1::ND;
                    return;
                };
                let offset = raw.data_offset.saturating_add(rel_offset);
                match write_exact_raw(raw.storage.as_mut(), offset, &self.transfer_buf[..sec_size])
                {
                    Ok(()) => {
                        raw.dirty = true;
                        Upd765Drive::raw_set_deleted(
                            geom,
                            &mut raw.deleted_marks,
                            ex.c,
                            ex.h,
                            ex.r,
                            deleted_cmd,
                        );
                    }
                    Err(StorageError::ReadOnly) => ex.st1 |= st1::NW,
                    Err(_) => ex.st1 |= st1::ND,
                }
            }
            None => ex.st0 |= st0::NR,
        }
    }

    fn commit_format_track(&mut self, ex: &mut ExecState) {
        let u = usize::from(ex.unit);
        let count = usize::from(ex.format_id_count).min(MAX_FORMAT_SECTORS);
        let filler = ex.format_filler;
        let density = if ex.mf {
            D88_DENSITY_MFM
        } else {
            D88_DENSITY_FM
        };
        let drv = &mut self.drives[u];
        let phys_track = drv.current_track;

        match drv.media.as_mut() {
            Some(DriveMedia::D88 { image, .. }) => {
                let tidx = D88Disk::track_index(phys_track, ex.head);
                let data_len = D88Sector::nominal_size_for_code(ex.format_n);
                let mut sectors = Vec::with_capacity(count);
                for id in &self.format_ids[..count] {
                    sectors.push(D88Sector {
                        c: id[0],
                        h: id[1],
                        r: id[2],
                        n: id[3],
                        density,
                        deleted: false,
                        status: sector_status::OK,
                        reserved: [0u8; 5],
                        data: alloc::vec![filler; data_len],
                    });
                }
                match image.format_track(tidx, sectors) {
                    Ok(()) => {}
                    Err(D88Error::WriteProtected) => ex.st1 |= st1::NW,
                    Err(_) => ex.st1 |= st1::ND,
                }
            }
            Some(DriveMedia::Dim {
                image,
                deleted_marks,
                ..
            }) => {
                let media = image.media_type();
                match image.format_track(phys_track, ex.head, filler) {
                    Ok(()) => {
                        let tidx = DimImage::track_index(phys_track, ex.head);
                        let spt = usize::from(media.sectors_per_track());
                        for slot in 0..spt {
                            Upd765Drive::bitset_set(deleted_marks, tidx * spt + slot, false);
                        }
                    }
                    Err(DimError::WriteProtected) => ex.st1 |= st1::NW,
                    Err(_) => ex.st1 |= st1::ND,
                }
            }
            Some(DriveMedia::Xdf {
                image,
                deleted_marks,
                ..
            }) => match image.format_track(phys_track, ex.head, filler) {
                Ok(()) => {
                    for r in 1..=XDF_GEOMETRY.sectors_per_track {
                        Upd765Drive::raw_set_deleted(
                            XDF_GEOMETRY,
                            deleted_marks,
                            phys_track,
                            ex.head,
                            r,
                            false,
                        );
                    }
                }
                Err(XdfError::WriteProtected) => ex.st1 |= st1::NW,
                Err(_) => ex.st1 |= st1::ND,
            },
            Some(DriveMedia::Raw(raw)) => {
                let geom = raw.geometry;
                let sec_size = usize::from(geom.sector_size);
                self.transfer_buf[..sec_size].fill(filler);
                for id in &self.format_ids[..count] {
                    let r = id[2];
                    if let Some(rel_offset) = geom.chs_to_offset(phys_track, ex.head, r) {
                        let offset = raw.data_offset.saturating_add(rel_offset);
                        match write_exact_raw(
                            raw.storage.as_mut(),
                            offset,
                            &self.transfer_buf[..sec_size],
                        ) {
                            Ok(()) => {
                                raw.dirty = true;
                                Upd765Drive::raw_set_deleted(
                                    geom,
                                    &mut raw.deleted_marks,
                                    phys_track,
                                    ex.head,
                                    r,
                                    false,
                                );
                            }
                            Err(StorageError::ReadOnly) => {
                                ex.st1 |= st1::NW;
                                break;
                            }
                            Err(_) => {}
                        }
                    }
                }
            }
            None => ex.st0 |= st0::NR,
        }
    }

    /// Advances `(C, H, R)` upon clean sector completion / TC per NEC uPD765A rules.
    fn advance_sector_address(&self, ex: &mut ExecState) {
        if ex.r < ex.eot {
            ex.r = ex.r.wrapping_add(1);
        } else if ex.mt && ex.h == 0 {
            ex.h = 1;
            ex.head = 1;
            ex.r = 1;
        } else {
            ex.c = ex.c.wrapping_add(1);
            if ex.mt {
                ex.h = 0;
                ex.head = 0;
            }
            ex.r = 1;
        }
    }

    fn enter_result_from_exec(&mut self, ex: ExecState) {
        self.exec = None;
        self.data_irq = false;
        self.transfer_pos = 0;
        self.transfer_len = 0;
        let bytes = [ex.st0, ex.st1, ex.st2, ex.c, ex.h, ex.r, ex.n];
        self.enter_result(&bytes, true);
    }

    fn enter_result(&mut self, bytes: &[u8], assert_irq: bool) {
        let len = bytes.len().min(self.res_buf.len());
        self.res_buf[..len].copy_from_slice(&bytes[..len]);
        self.res_pos = 0;
        self.res_len = len as u8;
        self.phase = Upd765Phase::Result;
        if assert_irq {
            self.result_irq = true;
        }
    }

    // ---- Interrupt Queue (Fixed-Size, Zero Allocation) ----

    fn push_interrupt(&mut self, s0: u8, pcn: u8) {
        let unit = s0 & 0x03;
        let len = usize::from(self.int_queue_len);
        for i in 0..len {
            if (self.int_queue[i].0 & 0x03) == unit {
                self.int_queue[i] = (s0, pcn);
                return;
            }
        }
        if len < MAX_UPD765_DRIVES {
            self.int_queue[len] = (s0, pcn);
            self.int_queue_len += 1;
        }
    }

    fn pop_interrupt(&mut self) -> Option<(u8, u8)> {
        if self.int_queue_len == 0 {
            return None;
        }
        let item = self.int_queue[0];
        let len = usize::from(self.int_queue_len);
        for i in 1..len {
            self.int_queue[i - 1] = self.int_queue[i];
        }
        self.int_queue_len -= 1;
        Some(item)
    }

    // ---- Readiness & Hardware Timing Helpers ----

    #[inline]
    fn is_drive_mounted_and_powered(&self, unit: usize) -> bool {
        unit < self.active_drives
            && self.drives[unit].is_mounted()
            && !matches!(self.motor_states[unit], MotorState::Off)
    }

    #[inline]
    fn is_drive_ready(&self, unit: usize) -> bool {
        unit < self.active_drives
            && self.drives[unit].is_mounted()
            && matches!(self.motor_states[unit], MotorState::Running(_))
    }

    #[inline]
    fn byte_cycles(&self, unit: usize, mfm: bool) -> u32 {
        let ed = unit < MAX_UPD765_DRIVES && self.drives[unit].is_extra_high_density();
        let hd = unit < MAX_UPD765_DRIVES && self.drives[unit].is_high_density();
        // Bytes/sec: 2ED MFM=125000 (8us), 2HD MFM=62500 (16us), 2HD FM / 2D-2DD MFM=31250 (32us),
        // 2D-2DD FM=15625 (64us).
        let bytes_per_sec = match (ed, hd, mfm) {
            (true, _, true) => 125_000,
            (_, true, true) => 62_500,
            (_, true, false) | (_, false, true) => 31_250,
            (_, false, false) => 15_625,
        };
        (self.clock_hz / bytes_per_sec).max(1)
    }

    #[inline]
    fn overrun_cycles(&self, unit: usize, mfm: bool) -> u32 {
        self.byte_cycles(unit, mfm).saturating_mul(4)
    }

    #[inline]
    fn step_rate_cycles(&self, unit: usize) -> u32 {
        let hd = unit < MAX_UPD765_DRIVES && self.drives[unit].is_high_density();
        let base_ms = u32::from(16u8.saturating_sub(self.srt & 0x0F)).max(1);
        let ms = if hd { base_ms } else { base_ms * 2 };
        ms_to_cycles(self.clock_hz, ms).max(1)
    }

    // ---- Deterministic SaveState ----

    /// Captures a compact deterministic SaveState snapshot (excludes mounted disk image bytes).
    pub fn save_snapshot(&self) -> Upd765Snapshot {
        let active_len = if self.phase == Upd765Phase::Execution {
            self.transfer_len.min(MAX_UPD765_SECTOR_SIZE)
        } else {
            0
        };
        let format_ids = if let Some(ex) = self.exec {
            if matches!(ex.kind, ExecKind::FormatTrack) {
                let cnt = usize::from(ex.format_id_count).min(MAX_FORMAT_SECTORS);
                self.format_ids[..cnt].to_vec()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let qlen = usize::from(self.int_queue_len).min(MAX_UPD765_DRIVES);

        Upd765Snapshot {
            clock_hz: self.clock_hz,
            active_drives: self.active_drives as u8,
            srt: self.srt,
            hut: self.hut,
            hlt: self.hlt,
            non_dma: self.non_dma,
            pcn: self.pcn,
            drive_busy: self.drive_busy,
            seek_ops: self.seek_ops,
            int_queue: self.int_queue[..qlen].to_vec(),
            data_irq: self.data_irq,
            result_irq: self.result_irq,
            seek_irq: self.seek_irq,
            motor_states: self.motor_states,
            motor_spinup_cycles: self.motor_spinup_cycles,
            index_cycle_counter: self.index_cycle_counter,
            phase: self.phase,
            cmd_buf: self.cmd_buf,
            cmd_len: self.cmd_len,
            cmd_expected: self.cmd_expected,
            res_buf: self.res_buf,
            res_pos: self.res_pos,
            res_len: self.res_len,
            exec: self.exec,
            format_ids,
            transfer_buf: self.transfer_buf[..active_len].to_vec(),
            transfer_pos: self.transfer_pos,
            transfer_len: self.transfer_len,
            drives: [
                self.drives[0].save_snapshot(),
                self.drives[1].save_snapshot(),
                self.drives[2].save_snapshot(),
                self.drives[3].save_snapshot(),
            ],
        }
    }

    /// Restores controller state deterministically from a [`Upd765Snapshot`] while preserving
    /// currently mounted disk images.
    pub fn load_snapshot(&mut self, snap: &Upd765Snapshot) -> Result<(), SnapshotError> {
        if snap.active_drives == 0 || usize::from(snap.active_drives) > MAX_UPD765_DRIVES {
            return Err(SnapshotError::InvalidDriveIndex(snap.active_drives));
        }
        if snap.transfer_buf.len() > MAX_UPD765_SECTOR_SIZE
            || snap.transfer_len > MAX_UPD765_SECTOR_SIZE
            || snap.transfer_pos > MAX_UPD765_SECTOR_SIZE
        {
            return Err(SnapshotError::InvalidBufferLength(snap.transfer_buf.len()));
        }
        if snap.int_queue.len() > MAX_UPD765_DRIVES || snap.format_ids.len() > MAX_FORMAT_SECTORS {
            return Err(SnapshotError::InvalidBufferLength(snap.int_queue.len()));
        }
        if usize::from(snap.cmd_len) > self.cmd_buf.len()
            || usize::from(snap.res_len) > self.res_buf.len()
            || snap.res_pos > snap.res_len
        {
            return Err(SnapshotError::InvalidBufferLength(usize::from(
                snap.res_len,
            )));
        }

        self.clock_hz = snap.clock_hz.max(100_000);
        self.active_drives = usize::from(snap.active_drives);
        self.srt = snap.srt;
        self.hut = snap.hut;
        self.hlt = snap.hlt;
        self.non_dma = snap.non_dma;
        self.pcn = snap.pcn;
        self.drive_busy = snap.drive_busy;
        self.seek_ops = snap.seek_ops;
        self.int_queue = [(0, 0); MAX_UPD765_DRIVES];
        for (i, &entry) in snap.int_queue.iter().enumerate() {
            self.int_queue[i] = entry;
        }
        self.int_queue_len = snap.int_queue.len() as u8;
        self.data_irq = snap.data_irq;
        self.result_irq = snap.result_irq;
        self.seek_irq = snap.seek_irq;
        self.motor_states = snap.motor_states;
        self.motor_spinup_cycles = snap.motor_spinup_cycles;
        self.index_cycle_counter = snap.index_cycle_counter;
        self.phase = snap.phase;
        self.cmd_buf = snap.cmd_buf;
        self.cmd_len = snap.cmd_len;
        self.cmd_expected = snap.cmd_expected;
        self.res_buf = snap.res_buf;
        self.res_pos = snap.res_pos;
        self.res_len = snap.res_len;
        self.exec = snap.exec;
        self.format_ids = [[0; 4]; MAX_FORMAT_SECTORS];
        for (i, &id) in snap.format_ids.iter().enumerate() {
            self.format_ids[i] = id;
        }
        self.transfer_buf.fill(0);
        self.transfer_buf[..snap.transfer_buf.len()].copy_from_slice(&snap.transfer_buf);
        self.transfer_pos = snap.transfer_pos;
        self.transfer_len = snap.transfer_len;
        for (drv, drv_snap) in self.drives.iter_mut().zip(snap.drives.iter()) {
            drv.load_snapshot(drv_snap);
        }
        Ok(())
    }
}

/// Detects raw `.dsk`/`.xdf` geometry with support for PC-8801, X68000, PC-9801, and MSX/DOS sizes.
fn detect_raw_geometry(storage: &mut dyn BlockStorage) -> Result<DiskGeometry, Upd765Error> {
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

    // 1. Explicit valid DOS/FAT12 BPB in Sector 0 takes highest priority.
    if to_read >= 0x1C {
        let bps = u16::from_le_bytes([sec0[0x0B], sec0[0x0C]]);
        let total_sectors = u16::from_le_bytes([sec0[0x13], sec0[0x14]]);
        let spt = u16::from_le_bytes([sec0[0x18], sec0[0x19]]);
        let heads = u16::from_le_bytes([sec0[0x1A], sec0[0x1B]]);
        if matches!(bps, 128 | 256 | 512 | 1024)
            && (heads == 1 || heads == 2)
            && (1..=36).contains(&spt)
            && total_sectors > 0
        {
            let per_cyl = heads * spt;
            if total_sectors.is_multiple_of(per_cyl) {
                let tracks = total_sectors / per_cyl;
                if tracks >= 1 && tracks <= u16::from(MAX_PHYSICAL_TRACK) + 1 {
                    let cand = DiskGeometry {
                        tracks: tracks as u8,
                        sides: heads as u8,
                        sectors_per_track: spt as u8,
                        sector_size: bps,
                    };
                    let expected = cand.byte_len();
                    let one_cyl = u64::from(per_cyl) * u64::from(bps);
                    if expected <= len && (len - expected) < one_cyl {
                        return Ok(cand);
                    }
                }
            }
        }
    }

    // 2. Japanese 2HD (.xdf / FM Towns 1.23M / PC-98 / PC-88) and standard IBM PC / MS-DOS sizes.
    match len {
        2_949_120 => return Ok(GEOM_DOS_2880K),
        1_474_560 => return Ok(GEOM_DOS_1440K),
        1_261_568 => return Ok(GEOM_XDF_2HD_1250K),
        1_228_800 => return Ok(GEOM_2HD_80X15),
        1_182_720 => return Ok(GEOM_2HD_77X15),
        655_360 => {
            if sec0[0x15] == 0xFB || fat_media == Some(0xFB) {
                return Ok(DiskGeometry::MSX_640K);
            }
            return Ok(GEOM_PC88_2DD_640K);
        }
        368_640 => {
            if sec0[0x15] == 0xFD || fat_media == Some(0xFD) {
                return Ok(GEOM_DOS_360K);
            }
            return Ok(DiskGeometry::MSX_360K_SS80);
        }
        327_680 => {
            if sec0[0x15] == 0xFA || fat_media == Some(0xFA) {
                return Ok(DiskGeometry::MSX_320K_SS80);
            }
            if sec0[0x15] == 0xFF || fat_media == Some(0xFF) {
                return Ok(DiskGeometry::MSX_320K_DS40);
            }
            return Ok(GEOM_PC88_2D_320K);
        }
        _ => {}
    }

    // 3. Fallback to standard MSX/FAT12 geometry detection.
    DiskGeometry::detect(&sec0[..to_read], fat_media, len)
        .ok_or(Upd765Error::Disk(DiskError::InvalidImageSize(len)))
}

/// Detects canonical IBM PC / MS-DOS `.img`/`.ima` flat raw geometry (`160K`, `180K`, `320K`,
/// `360K`, `720K`, `1.2M`, `1.44M`, `2.88M`) prioritizing Sector 0 BPB and PC length defaults.
fn detect_pc_raw_geometry(storage: &mut dyn BlockStorage) -> Result<DiskGeometry, Upd765Error> {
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

    DiskGeometry::detect_pc(&sec0[..to_read], fat_media, len)
        .ok_or(Upd765Error::Disk(DiskError::InvalidImageSize(len)))
}

fn write_exact_raw(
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

#[inline]
const fn ms_to_cycles(clock_hz: u32, ms: u32) -> u32 {
    (((clock_hz as u64) * (ms as u64)) / 1000) as u32
}
