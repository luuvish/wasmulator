// SPDX-License-Identifier: MIT
//! Clean-room Floppy Disk Controller chip crate (`WD2793`, `TC8566AF`, and standalone
//! `NEC uPD765A` / `Intel 8272A`) plus writable `.d88`/`.d77`, `.xdf`, `.dim`, and `.fdi`
//! container support for wasmulator.
//!
//! Designed for MSX1/MSX2/MSX2+, NEC PC-8801, Sharp X68000, NEC PC-9801, IBM PC/MS-DOS, and
//! Fujitsu FM Towns disk interfaces with `#![no_std]` (`extern crate alloc`),
//! `#![forbid(unsafe_code)]`, zero heap allocation in hot register/byte-transfer loops, raw
//! `.dsk`/`.img`/`.ima`/`.bin` and writable `.d88`/`.d77`, `.xdf`, `.dim`, and `.fdi` images
//! backed by `wasmulator_core_api::BlockStorage`, multi-drive mount/eject/hot-swap + dirty/flush
//! persistence, and deterministic `serde` SaveStates.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod crc;
pub mod d88;
pub mod dim;
pub mod disk;
pub mod fdi;
pub mod tc8566;
pub mod upd765;
pub mod wd2793;
pub mod xdf;

use alloc::boxed::Box;
use core::fmt;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::BlockStorage;

pub use d88::{
    D88Disk, D88Error, D88Image, D88MediaType, D88Sector, D88Track, D88_DENSITY_FM, D88_DENSITY_HD,
    D88_DENSITY_MFM, D88_HEADER_SIZE, D88_MAX_TRACKS, D88_SECTOR_HEADER_SIZE,
    D88_WRITE_PROTECT_FLAG,
};
pub use dim::{
    DimError, DimImage, DimMediaType, DIM_HEADER_SIZE, DIM_MAX_TRACKS, DIM_SIGNATURE,
    DIM_SIGNATURE_OFFSET,
};
pub use disk::{
    DiskError, DiskGeometry, DriveSnapshot, FloppyDisk, FloppyDrive, FloppyDriveSet, MAX_DRIVES,
    MAX_PHYSICAL_TRACK, MAX_SECTOR_SIZE, STANDARD_SECTOR_SIZE,
};
pub use fdi::{
    FdiError, FdiHeader, FdiImage, FDI_HEADER_SIZE, FDI_TYPE_2DD_640K, FDI_TYPE_2DD_720K,
    FDI_TYPE_2HD_1230K, FDI_TYPE_2HD_1440K,
};
pub use tc8566::{Tc8566, Tc8566BusLayout, Tc8566Snapshot};
pub use upd765::{
    Upd765, Upd765DriveSnapshot, Upd765Error, Upd765MediaKind, Upd765Snapshot, GEOM_2HD_77X15,
    GEOM_2HD_80X15, GEOM_DOS_1200K, GEOM_DOS_1440K, GEOM_DOS_160K, GEOM_DOS_180K, GEOM_DOS_2880K,
    GEOM_DOS_320K, GEOM_DOS_360K, GEOM_DOS_720K, GEOM_FMTOWNS_1180K, GEOM_FMTOWNS_1230K,
    GEOM_FMTOWNS_1440K, GEOM_PC88_2DD_640K, GEOM_PC88_2D_320K, GEOM_XDF_2HD_1250K,
    MAX_UPD765_DRIVES, MAX_UPD765_SECTOR_SIZE, UPD765_DEFAULT_CLOCK_HZ,
};
pub use wd2793::{
    MotorState, Wd2793, Wd2793BusLayout, Wd2793Snapshot, DEFAULT_CLOCK_HZ, MAX_TRACK_BYTES,
    TRACK_BYTES,
};
pub use xdf::{
    XdfError, XdfImage, XDF_CYLINDERS, XDF_GEOMETRY, XDF_HEADS, XDF_IMAGE_SIZE,
    XDF_SECTORS_PER_TRACK, XDF_SECTOR_SIZE, XDF_SECTOR_SIZE_CODE, XDF_TRACK_COUNT, XDF_TRACK_SIZE,
};

/// Convenience alias for [`Upd765`] (standalone NEC uPD765A / Intel 8272A FDC).
pub type Upd765Fdc = Upd765;

/// Errors returned when restoring a controller from a SaveState snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SnapshotError {
    /// Snapshot controller variant does not match the target [`FdcController`].
    ControllerMismatch,
    /// Snapshot buffer length exceeds hardware bounds.
    InvalidBufferLength(usize),
    /// Snapshot drive index exceeds `0..MAX_DRIVES`.
    InvalidDriveIndex(u8),
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ControllerMismatch => {
                f.write_str("FDC savestate snapshot variant does not match controller type")
            }
            Self::InvalidBufferLength(n) => {
                write!(f, "invalid FDC savestate transfer buffer length: {n}")
            }
            Self::InvalidDriveIndex(d) => {
                write!(f, "invalid FDC savestate drive index: {d}")
            }
        }
    }
}

/// Unified serializable SaveState snapshot for [`FdcController`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FdcSnapshot {
    Wd2793(Wd2793Snapshot),
    Tc8566(Tc8566Snapshot),
}

/// Unified Floppy Disk Controller wrapper selecting between [`Wd2793`] and [`Tc8566`].
pub enum FdcController {
    /// Western Digital WD2793 (Philips/Sony/Panasonic/National MSX Disk ROMs).
    Wd2793(Box<Wd2793>),
    /// Toshiba TC8566AF (NEC uPD765A-compatible MSX2/MSX2+/turboR Disk ROMs).
    Tc8566(Box<Tc8566>),
}

impl FdcController {
    /// Creates a new WD2793 controller with standard `$7FF8..=$7FFF` MSX layout.
    pub fn new_wd2793() -> Self {
        Self::Wd2793(Box::default())
    }

    /// Creates a new WD2793 controller with an explicit MSX bus layout (`Standard7FF8`,
    /// `National7FB8`, or `MicrosolIoD0`).
    pub fn new_wd2793_with_layout(layout: Wd2793BusLayout) -> Self {
        Self::Wd2793(Box::new(Wd2793::with_layout(layout, DEFAULT_CLOCK_HZ)))
    }

    /// Creates a new TC8566AF controller with standard `$7FF2..=$7FF5` MSX layout.
    pub fn new_tc8566() -> Self {
        Self::Tc8566(Box::default())
    }

    /// Creates a new TC8566AF controller with an explicit MSX bus layout.
    pub fn new_tc8566_with_layout(layout: Tc8566BusLayout) -> Self {
        Self::Tc8566(Box::new(Tc8566::with_layout(layout, DEFAULT_CLOCK_HZ)))
    }

    /// Returns `true` when the active controller is a Microsol I/O-mapped WD2793 (`$D0..=$D4`).
    #[inline]
    pub fn uses_microsol_io(&self) -> bool {
        matches!(self, Self::Wd2793(wd) if wd.bus_layout() == Wd2793BusLayout::MicrosolIoD0)
    }

    /// Resets the active controller while keeping mounted disks attached.
    pub fn reset(&mut self) {
        match self {
            Self::Wd2793(c) => c.reset(),
            Self::Tc8566(c) => c.reset(),
        }
    }

    /// Reads from the active controller's memory-mapped MSX register window.
    #[inline]
    pub fn read_mem(&mut self, addr: u16) -> u8 {
        match self {
            Self::Wd2793(c) => c.read_mem(addr),
            Self::Tc8566(c) => c.read_mem(addr),
        }
    }

    /// Writes to the active controller's memory-mapped MSX register window.
    #[inline]
    pub fn write_mem(&mut self, addr: u16, val: u8) {
        match self {
            Self::Wd2793(c) => c.write_mem(addr, val),
            Self::Tc8566(c) => c.write_mem(addr, val),
        }
    }

    /// Advances controller timers by `cycles` CPU cycles.
    #[inline]
    pub fn step_cycles(&mut self, cycles: u32) {
        match self {
            Self::Wd2793(c) => c.step_cycles(cycles),
            Self::Tc8566(c) => c.step_cycles(cycles),
        }
    }

    /// Advances controller timers by `micros` microseconds.
    #[inline]
    pub fn step_us(&mut self, micros: u32) {
        match self {
            Self::Wd2793(c) => c.step_us(micros),
            Self::Tc8566(c) => c.step_us(micros),
        }
    }

    /// Mounts a raw `.dsk` image into Drive A (`0`) or Drive B (`1`).
    pub fn mount_disk(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
    ) -> Result<DiskGeometry, DiskError> {
        match self {
            Self::Wd2793(c) => c.mount_disk(drive, storage),
            Self::Tc8566(c) => c.mount_disk(drive, storage),
        }
    }

    /// Mounts a raw `.dsk` image with explicit [`DiskGeometry`] into `drive`.
    pub fn mount_disk_with_geometry(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
        geometry: DiskGeometry,
    ) -> Result<(), DiskError> {
        match self {
            Self::Wd2793(c) => c.mount_disk_with_geometry(drive, storage, geometry),
            Self::Tc8566(c) => c.mount_disk_with_geometry(drive, storage, geometry),
        }
    }

    /// Ejects the disk from `drive`, flushing pending writes first.
    pub fn eject_disk(&mut self, drive: usize) -> Option<Box<dyn BlockStorage>> {
        match self {
            Self::Wd2793(c) => c.eject_disk(drive),
            Self::Tc8566(c) => c.eject_disk(drive),
        }
    }

    /// Returns `true` if a disk is mounted in `drive`.
    #[inline]
    pub fn is_disk_mounted(&self, drive: usize) -> bool {
        match self {
            Self::Wd2793(c) => c.is_disk_mounted(drive),
            Self::Tc8566(c) => c.is_disk_mounted(drive),
        }
    }

    /// Returns the detected geometry of `drive`, if mounted.
    #[inline]
    pub fn disk_geometry(&self, drive: usize) -> Option<DiskGeometry> {
        match self {
            Self::Wd2793(c) => c.disk_geometry(drive),
            Self::Tc8566(c) => c.disk_geometry(drive),
        }
    }

    /// Returns `true` if `drive` is write-protected.
    #[inline]
    pub fn is_write_protected(&self, drive: usize) -> bool {
        match self {
            Self::Wd2793(c) => c.is_write_protected(drive),
            Self::Tc8566(c) => c.is_write_protected(drive),
        }
    }

    /// Toggles the virtual write-protect tab override on `drive`.
    #[inline]
    pub fn set_write_protected(&mut self, drive: usize, protect: bool) {
        match self {
            Self::Wd2793(c) => c.set_write_protected(drive, protect),
            Self::Tc8566(c) => c.set_write_protected(drive, protect),
        }
    }

    /// Returns `true` if any mounted drive has unflushed writes.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        match self {
            Self::Wd2793(c) => c.is_dirty(),
            Self::Tc8566(c) => c.is_dirty(),
        }
    }

    /// Returns `true` if `drive` has unflushed writes.
    #[inline]
    pub fn is_drive_dirty(&self, drive: usize) -> bool {
        match self {
            Self::Wd2793(c) => c.is_drive_dirty(drive),
            Self::Tc8566(c) => c.is_drive_dirty(drive),
        }
    }

    /// Flushes all modified sectors across all mounted drives back to [`BlockStorage`].
    pub fn flush(&mut self) -> Result<(), DiskError> {
        match self {
            Self::Wd2793(c) => c.flush(),
            Self::Tc8566(c) => c.flush(),
        }
    }

    /// Flushes modified sectors for a single drive back to [`BlockStorage`].
    pub fn flush_drive(&mut self, drive: usize) -> Result<(), DiskError> {
        match self {
            Self::Wd2793(c) => c.flush_drive(drive),
            Self::Tc8566(c) => c.flush_drive(drive),
        }
    }

    /// Captures a deterministic SaveState snapshot without embedding disk image data.
    pub fn save_snapshot(&self) -> FdcSnapshot {
        match self {
            Self::Wd2793(c) => FdcSnapshot::Wd2793(c.save_snapshot()),
            Self::Tc8566(c) => FdcSnapshot::Tc8566(c.save_snapshot()),
        }
    }

    /// Restores controller state deterministically from an [`FdcSnapshot`].
    pub fn load_snapshot(&mut self, snap: &FdcSnapshot) -> Result<(), SnapshotError> {
        match (self, snap) {
            (Self::Wd2793(c), FdcSnapshot::Wd2793(s)) => c.load_snapshot(s),
            (Self::Tc8566(c), FdcSnapshot::Tc8566(s)) => c.load_snapshot(s),
            _ => Err(SnapshotError::ControllerMismatch),
        }
    }
}
