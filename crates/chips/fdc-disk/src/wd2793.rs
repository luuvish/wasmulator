// SPDX-License-Identifier: MIT
//! Clean-room Western Digital WD2793 Floppy Disk Controller implementation for MSX.
//!
//! Supports the full WD2793 command set (Type I, II, III, IV), cycle-accurate DRQ/INTRQ
//! and motor spin-up/timeout timing, dual drives (A/B), standard MSX memory-mapped FDC
//! ports (`$7FF8..=$7FFF` and optional National `$7FB8..=$7FBF`), and deterministic
//! `serde` SaveState snapshots without embedding disk images.

use alloc::boxed::Box;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, StorageError};

use crate::crc::crc16_mfm_field;
use crate::disk::{DiskError, DiskGeometry, DriveSnapshot, FloppyDriveSet, MAX_DRIVES};
use crate::SnapshotError;

/// Default MSX Z80A clock frequency in Hz (`3.579545 MHz`).
pub const DEFAULT_CLOCK_HZ: u32 = 3_579_545;

/// Nominal raw MFM double-density track byte length (250 kbps @ 300 RPM = 6250 bytes).
pub const TRACK_BYTES: usize = 6250;

/// Fixed internal transfer buffer capacity (zero heap allocation in hot loops).
pub const MAX_TRACK_BYTES: usize = 6656;

/// WD2793 Status Register bitmasks.
pub mod status {
    /// Bit 0: Controller is executing a command.
    pub const BUSY: u8 = 0x01;
    /// Bit 1 (Type I): Index mark detected on spinning disk.
    pub const INDEX: u8 = 0x02;
    /// Bit 1 (Type II/III): Data Request — CPU must read/write Data register.
    pub const DRQ: u8 = 0x02;
    /// Bit 2 (Type I): Head is positioned at physical Track 00.
    pub const TRACK0: u8 = 0x04;
    /// Bit 2 (Type II/III): CPU failed to service DRQ before the next byte arrived.
    pub const LOST_DATA: u8 = 0x04;
    /// Bit 3: CRC error detected in ID or Data field.
    pub const CRC_ERROR: u8 = 0x08;
    /// Bit 4 (Type I): Track verification failed or Track 00 not found.
    pub const SEEK_ERROR: u8 = 0x10;
    /// Bit 4 (Type II/III): Record Not Found (track/side/sector not located).
    pub const RNF: u8 = 0x10;
    /// Bit 5 (Type I): Head is loaded and engaged.
    pub const HEAD_LOADED: u8 = 0x20;
    /// Bit 5 (Type II Read): Deleted Data Address Mark encountered (Type II/III Write: Write Fault).
    pub const RECORD_TYPE: u8 = 0x20;
    /// Bit 6 (Type I / Type II-III Write): Disk is write-protected.
    pub const WRITE_PROTECT: u8 = 0x40;
    /// Bit 7: Selected drive is not ready (unselected, empty, or motor stopped/spinning up).
    pub const NOT_READY: u8 = 0x80;
}

/// Memory-mapped or I/O-mapped MSX interface wiring for WD2793.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Wd2793BusLayout {
    /// Standard Philips / Sony / Panasonic / Sanyo MSX layout (`$7FF8..=$7FFF`).
    /// - `$7FF8..=$7FFB`: WD2793 Status/Command, Track, Sector, Data
    /// - `$7FFC`: Side select (bit 0)
    /// - `$7FFD`: Drive select (bits 0..1), LED (bit 6), Motor ON (bit 7)
    /// - `$7FFF` (Read): Bit 7 = `!DRQ` (0 = active), Bit 6 = `!INTRQ` (0 = active)
    #[default]
    Standard7FF8,
    /// National CF-3300 / FS-4000 / Spectravideo SVI-738 layout (`$7FB8..=$7FBF`).
    /// - `$7FB8..=$7FBB`: WD2793 Status/Command, Track, Sector, Data
    /// - `$7FBC` (Write): Bit 0 = Drive A, Bit 1 = Drive B, Bit 2 = Side, Bit 3 = Motor ON
    /// - `$7FBC` (Read): Bit 7 = `INTRQ` (1 = active), Bit 6 = `!DRQ` (0 = active)
    National7FB8,
    /// Microsol CDX-2 / Gradiente / DDX-30 Z80 I/O-mapped layout (ports `$D0..=$D4`).
    /// - `$D0..=$D3`: WD2793 Status/Command, Track, Sector, Data
    /// - `$D4` (Write): Bit 0 = Drive A, Bit 1 = Drive B, Bit 4 = Side, Bit 5 = Motor ON
    /// - `$D4` (Read): Bit 7 = `INTRQ` (active-high), Bit 6 = `DRQ` (active-high)
    MicrosolIoD0,
}

/// Spindle motor operational state for WD2793 drives.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MotorState {
    /// Motor is stopped.
    Off,
    /// Motor was switched on and is spinning up (`remaining_cycles` until ready).
    SpinningUp(u32),
    /// Motor is at full 300 RPM speed (`timeout_cycles` idle until auto-off).
    Running(u32),
}

/// Stateful IBM System 34 MFM parser used during WD2793 `Write Track` (Format).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum FormatParseState {
    Scanning { sync_seen: bool },
    ReadingId { idx: u8 },
    ReadingData { idx: u16, len: u16, deleted: bool },
}

/// Internal active command state machine for WD2793.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Wd2793Op {
    Idle,
    /// Type I positioning (Restore / Seek / Step / Step-In / Step-Out).
    Type1 {
        kind: Type1Kind,
        update_track: bool,
        verify: bool,
        step_cycles: u32,
        timer: u32,
        steps_left: u16,
        waiting_verify: bool,
    },
    /// Head settling / motor spin-up wait before Type II/III execution.
    WaitingStart {
        kind: DataOpKind,
        timer: u32,
    },
    /// Active Read Sector (single or multi).
    ReadSector {
        multi: bool,
        side_cmp: bool,
        side_val: u8,
        byte_timer: u32,
    },
    /// Active Write Sector (single or multi).
    WriteSector {
        multi: bool,
        side_cmp: bool,
        side_val: u8,
        deleted_dam: bool,
        byte_timer: u32,
    },
    /// Active Read Address (6-byte ID field).
    ReadAddress {
        byte_timer: u32,
    },
    /// Active Read Track (raw MFM track image).
    ReadTrack {
        byte_timer: u32,
    },
    /// Active Write Track (Format).
    WriteTrack {
        byte_timer: u32,
        track_written: u16,
        parse_state: FormatParseState,
        pending_id: [u8; 4],
        has_pending_id: bool,
    },
    /// Post-sector CRC window before advancing multi-sector or raising INTRQ.
    PostSector {
        timer: u32,
        next_multi: Option<MultiNext>,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Type1Kind {
    Restore,
    Seek,
    Step,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum DataOpKind {
    ReadSector {
        multi: bool,
        side_cmp: bool,
        side_val: u8,
    },
    WriteSector {
        multi: bool,
        side_cmp: bool,
        side_val: u8,
        deleted_dam: bool,
    },
    ReadAddress,
    ReadTrack,
    WriteTrack,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum MultiNext {
    Read {
        side_cmp: bool,
        side_val: u8,
    },
    Write {
        side_cmp: bool,
        side_val: u8,
        deleted_dam: bool,
    },
}

/// Complete deterministic SaveState snapshot for [`Wd2793`] (excludes disk image bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Wd2793Snapshot {
    pub bus_layout: Wd2793BusLayout,
    pub clock_hz: u32,
    pub status: u8,
    pub status_is_type1: bool,
    pub command: u8,
    pub track_reg: u8,
    pub sector_reg: u8,
    pub data_reg: u8,
    pub side: u8,
    pub selected_drive: Option<u8>,
    pub control_latch: u8,
    pub drq: bool,
    pub intrq: bool,
    pub step_dir_in: bool,
    pub head_loaded: bool,
    pub force_int_flags: u8,
    pub prev_ready: bool,
    pub prev_index: bool,
    pub motor_state: MotorState,
    pub motor_spinup_cycles: u32,
    pub motor_timeout_cycles: u32,
    pub index_cycle_counter: u32,
    pub rotational_sector: u8,
    active_op: Wd2793Op,
    pub transfer_buf: Vec<u8>,
    pub transfer_pos: usize,
    pub transfer_len: usize,
    pub drives: [DriveSnapshot; MAX_DRIVES],
}

/// Clean-room Western Digital WD2793 Floppy Disk Controller.
pub struct Wd2793 {
    bus_layout: Wd2793BusLayout,
    clock_hz: u32,
    status: u8,
    status_is_type1: bool,
    command: u8,
    track_reg: u8,
    sector_reg: u8,
    data_reg: u8,
    side: u8,
    selected_drive: Option<usize>,
    control_latch: u8,
    drq: bool,
    intrq: bool,
    step_dir_in: bool,
    head_loaded: bool,
    force_int_flags: u8,
    prev_ready: bool,
    prev_index: bool,
    motor_state: MotorState,
    motor_spinup_cycles: u32,
    motor_timeout_cycles: u32,
    index_cycle_counter: u32,
    rotational_sector: u8,
    active_op: Wd2793Op,
    transfer_buf: [u8; MAX_TRACK_BYTES],
    transfer_pos: usize,
    transfer_len: usize,
    drives: FloppyDriveSet,
}

impl Default for Wd2793 {
    fn default() -> Self {
        Self::new()
    }
}

impl Wd2793 {
    /// Creates a new WD2793 controller using the standard MSX `$7FF8..=$7FFF` bus layout.
    pub fn new() -> Self {
        Self::with_layout(Wd2793BusLayout::Standard7FF8, DEFAULT_CLOCK_HZ)
    }

    /// Creates a new WD2793 controller with an explicit bus layout and clock frequency.
    pub fn with_layout(bus_layout: Wd2793BusLayout, clock_hz: u32) -> Self {
        let clk = clock_hz.max(100_000);
        Self {
            bus_layout,
            clock_hz: clk,
            status: status::TRACK0 | status::NOT_READY,
            status_is_type1: true,
            command: 0,
            track_reg: 0,
            sector_reg: 1,
            data_reg: 0,
            side: 0,
            selected_drive: Some(0),
            control_latch: 0,
            drq: false,
            intrq: false,
            step_dir_in: false,
            head_loaded: false,
            force_int_flags: 0,
            prev_ready: false,
            prev_index: false,
            motor_state: MotorState::Off,
            motor_spinup_cycles: ms_to_cycles(clk, 50),
            motor_timeout_cycles: clk.saturating_mul(3),
            index_cycle_counter: 0,
            rotational_sector: 1,
            active_op: Wd2793Op::Idle,
            transfer_buf: [0u8; MAX_TRACK_BYTES],
            transfer_pos: 0,
            transfer_len: 0,
            drives: FloppyDriveSet::new(),
        }
    }

    /// Resets controller registers and internal state while preserving mounted disks.
    pub fn reset(&mut self) {
        self.status = status::NOT_READY;
        self.status_is_type1 = true;
        self.command = 0;
        self.track_reg = 0;
        self.sector_reg = 1;
        self.data_reg = 0;
        self.side = 0;
        self.selected_drive = Some(0);
        self.control_latch = 0;
        self.drq = false;
        self.intrq = false;
        self.step_dir_in = false;
        self.head_loaded = false;
        self.force_int_flags = 0;
        self.prev_ready = false;
        self.prev_index = false;
        self.motor_state = MotorState::Off;
        self.index_cycle_counter = 0;
        self.rotational_sector = 1;
        self.active_op = Wd2793Op::Idle;
        self.transfer_pos = 0;
        self.transfer_len = 0;
        self.update_type1_live_bits();
    }

    /// Returns the configured MSX memory-mapped bus layout.
    #[inline]
    pub const fn bus_layout(&self) -> Wd2793BusLayout {
        self.bus_layout
    }

    /// Configures motor spin-up duration in CPU clock cycles.
    #[inline]
    pub fn set_motor_spinup_cycles(&mut self, cycles: u32) {
        self.motor_spinup_cycles = cycles;
    }

    /// Configures idle motor auto-off timeout duration in CPU clock cycles.
    #[inline]
    pub fn set_motor_timeout_cycles(&mut self, cycles: u32) {
        self.motor_timeout_cycles = cycles;
    }

    /// Returns the current spindle motor state.
    #[inline]
    pub const fn motor_state(&self) -> MotorState {
        self.motor_state
    }

    /// Returns `true` if the motor is on (spinning up or running).
    #[inline]
    pub const fn is_motor_on(&self) -> bool {
        !matches!(self.motor_state, MotorState::Off)
    }

    /// Returns `true` if the motor has completed spin-up and is at operating speed.
    #[inline]
    pub const fn is_motor_ready(&self) -> bool {
        matches!(self.motor_state, MotorState::Running(_))
    }

    /// Turns the spindle motor on or off directly.
    pub fn set_motor(&mut self, on: bool) {
        if on {
            match self.motor_state {
                MotorState::Off => {
                    if self.motor_spinup_cycles == 0 {
                        self.motor_state = MotorState::Running(self.motor_timeout_cycles);
                    } else {
                        self.motor_state = MotorState::SpinningUp(self.motor_spinup_cycles);
                    }
                }
                MotorState::SpinningUp(_) => {}
                MotorState::Running(_) => {
                    self.motor_state = MotorState::Running(self.motor_timeout_cycles);
                }
            }
        } else {
            self.motor_state = MotorState::Off;
        }
        self.check_ready_index_interrupts();
    }

    /// Selects the active drive (`Some(0)` = Drive A, `Some(1)` = Drive B, `None` = deselected).
    pub fn set_drive_select(&mut self, drive: Option<usize>) {
        self.selected_drive = drive.filter(|&d| d < MAX_DRIVES);
        self.check_ready_index_interrupts();
    }

    /// Returns the currently selected drive index (`0` = A, `1` = B), if any.
    #[inline]
    pub const fn selected_drive(&self) -> Option<usize> {
        self.selected_drive
    }

    /// Selects the active floppy side (`0` or `1`).
    #[inline]
    pub fn set_side(&mut self, side: u8) {
        self.side = side & 0x01;
    }

    /// Returns the currently selected floppy side (`0` or `1`).
    #[inline]
    pub const fn side(&self) -> u8 {
        self.side
    }

    /// Returns `true` when the WD2793 `DRQ` line is asserted.
    #[inline]
    pub const fn drq(&self) -> bool {
        self.drq
    }

    /// Returns `true` when the WD2793 `INTRQ` line is asserted.
    #[inline]
    pub const fn intrq(&self) -> bool {
        self.intrq
    }

    /// Returns `true` when the controller is currently executing a command.
    #[inline]
    pub const fn is_busy(&self) -> bool {
        !matches!(self.active_op, Wd2793Op::Idle)
    }

    /// Returns the current physical head track of `drive` (`0` = A, `1` = B).
    #[inline]
    pub fn physical_track(&self, drive: usize) -> Option<u8> {
        self.drives.get(drive).map(|d| d.current_track())
    }

    // ---- Drive & Storage Management ----

    /// Mounts a raw `.dsk` image into `drive` (`0` = Drive A, `1` = Drive B).
    pub fn mount_disk(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
    ) -> Result<DiskGeometry, DiskError> {
        let geom = self.drives.mount(drive, storage)?;
        self.check_ready_index_interrupts();
        Ok(geom)
    }

    /// Mounts a raw IBM PC / FM Towns flat floppy image into `drive` using
    /// [`DiskGeometry::detect_pc`] (including 1.23M `77×2×8×1024` and 1.18M `77×2×15×512`).
    pub fn mount_pc_disk(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
    ) -> Result<DiskGeometry, DiskError> {
        let geom = self.drives.mount_pc(drive, storage)?;
        self.check_ready_index_interrupts();
        Ok(geom)
    }

    /// Mounts a raw `.dsk` image with explicit [`DiskGeometry`] into `drive`.
    pub fn mount_disk_with_geometry(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
        geometry: DiskGeometry,
    ) -> Result<(), DiskError> {
        self.drives.mount_with_geometry(drive, storage, geometry)?;
        self.check_ready_index_interrupts();
        Ok(())
    }

    /// Ejects the disk from `drive` (flushing pending writes first) and returns its storage.
    pub fn eject_disk(&mut self, drive: usize) -> Option<Box<dyn BlockStorage>> {
        let ejected = self.drives.eject(drive);
        self.check_ready_index_interrupts();
        ejected
    }

    /// Returns `true` if a disk is mounted in `drive`.
    #[inline]
    pub fn is_disk_mounted(&self, drive: usize) -> bool {
        self.drives.get(drive).is_some_and(|d| d.is_mounted())
    }

    /// Returns the geometry of the disk mounted in `drive`, if any.
    #[inline]
    pub fn disk_geometry(&self, drive: usize) -> Option<DiskGeometry> {
        self.drives.get(drive).and_then(|d| d.geometry())
    }

    /// Returns `true` if `drive` is write-protected.
    #[inline]
    pub fn is_write_protected(&self, drive: usize) -> bool {
        self.drives
            .get(drive)
            .is_some_and(|d| d.is_write_protected())
    }

    /// Sets or clears the virtual write-protect tab override on `drive`.
    #[inline]
    pub fn set_write_protected(&mut self, drive: usize, protect: bool) {
        if let Some(d) = self.drives.get_mut(drive) {
            d.set_write_protected(protect);
        }
    }

    /// Returns `true` if any mounted drive has unflushed sector writes.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.drives.is_any_dirty()
    }

    /// Returns `true` if `drive` has unflushed sector writes.
    #[inline]
    pub fn is_drive_dirty(&self, drive: usize) -> bool {
        self.drives.is_dirty(drive)
    }

    /// Alias for [`Self::is_drive_dirty`]: returns `true` if `drive` has unflushed sector writes.
    #[inline]
    pub fn drive_dirty(&self, drive: usize) -> bool {
        self.drives.is_dirty(drive)
    }

    /// Clears the dirty flag on `drive` (flushing its backing [`BlockStorage`]).
    pub fn clear_drive_dirty(&mut self, drive: usize) {
        self.drives.clear_drive_dirty(drive);
    }

    /// Flushes all modified sectors across all drives back to [`BlockStorage`].
    pub fn flush(&mut self) -> Result<(), DiskError> {
        self.drives.flush_all()
    }

    /// Flushes modified sectors for a single drive back to [`BlockStorage`].
    pub fn flush_drive(&mut self, drive: usize) -> Result<(), DiskError> {
        self.drives.flush_drive(drive)
    }

    /// Exports the live complete disk image bytes for `drive`, reflecting all hardware WD2793
    /// and direct CHS writes. Returns `None` if `drive` is invalid or unmounted.
    pub fn export_drive_image(&mut self, drive: usize) -> Option<Vec<u8>> {
        self.drives.export_drive_image(drive)
    }

    /// Borrows the live backing [`BlockStorage`] for `drive`, if mounted.
    #[inline]
    pub fn drive_storage(&self, drive: usize) -> Option<&dyn BlockStorage> {
        self.drives.get(drive)?.storage()
    }

    /// Mutably borrows the live backing [`BlockStorage`] for `drive`, if mounted.
    #[inline]
    pub fn drive_storage_mut(&mut self, drive: usize) -> Option<&mut (dyn BlockStorage + 'static)> {
        self.drives.get_mut(drive)?.storage_mut()
    }

    /// Directly reads a single sector at CHS `(cylinder, head, sector)` (`sector` is `1`-based)
    /// from the live media mounted in `drive` without altering controller register state.
    pub fn read_drive_chs(
        &mut self,
        drive: usize,
        cylinder: u8,
        head: u8,
        sector: u8,
        out: &mut [u8],
    ) -> Result<usize, DiskError> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(DiskError::InvalidDrive(drive))?;
        let geom = slot.geometry().ok_or(DiskError::SectorNotFound {
            cylinder,
            head,
            sector,
        })?;
        let expected = usize::from(geom.sector_size);
        if out.len() < expected {
            return Err(DiskError::InvalidSectorLength {
                actual: out.len(),
                expected,
            });
        }
        slot.read_sector(cylinder, head, sector, out)
            .ok_or(DiskError::SectorNotFound {
                cylinder,
                head,
                sector,
            })
    }

    /// Directly writes a single sector at CHS `(cylinder, head, sector)` (`sector` is `1`-based)
    /// to the live media mounted in `drive`, honoring write-protection and marking `drive` dirty.
    pub fn write_drive_chs(
        &mut self,
        drive: usize,
        cylinder: u8,
        head: u8,
        sector: u8,
        data: &[u8],
    ) -> Result<usize, DiskError> {
        let slot = self
            .drives
            .get_mut(drive)
            .ok_or(DiskError::InvalidDrive(drive))?;
        if slot.is_write_protected() {
            return Err(DiskError::WriteProtected);
        }
        let geom = slot.geometry().ok_or(DiskError::SectorNotFound {
            cylinder,
            head,
            sector,
        })?;
        let expected = usize::from(geom.sector_size);
        if data.len() < expected {
            return Err(DiskError::InvalidSectorLength {
                actual: data.len(),
                expected,
            });
        }
        match slot.write_sector(cylinder, head, sector, data) {
            Ok(true) => Ok(expected),
            Ok(false) => Err(DiskError::SectorNotFound {
                cylinder,
                head,
                sector,
            }),
            Err(StorageError::ReadOnly) => Err(DiskError::WriteProtected),
            Err(e) => Err(DiskError::Storage(e)),
        }
    }

    /// Borrows the underlying dual drive set.
    #[inline]
    pub fn drives(&self) -> &FloppyDriveSet {
        &self.drives
    }

    /// Mutably borrows the underlying dual drive set.
    #[inline]
    pub fn drives_mut(&mut self) -> &mut FloppyDriveSet {
        &mut self.drives
    }

    // ---- Direct Chip Register API ----

    /// Reads the WD2793 Status Register (clears `INTRQ` as a hardware side effect).
    pub fn read_status(&mut self) -> u8 {
        self.intrq = false;
        self.peek_status()
    }

    /// Inspects the WD2793 Status Register without clearing `INTRQ`.
    pub fn peek_status(&self) -> u8 {
        let mut st = self.status;
        if self.is_busy() {
            st |= status::BUSY;
        } else {
            st &= !status::BUSY;
        }
        if self.status_is_type1 {
            // Live Type I sensor bits.
            st &= !(status::NOT_READY
                | status::WRITE_PROTECT
                | status::HEAD_LOADED
                | status::TRACK0
                | status::INDEX);
            if !self.is_selected_drive_ready() {
                st |= status::NOT_READY;
            }
            if let Some(drv) = self.selected_drive_ref() {
                if drv.is_write_protected() {
                    st |= status::WRITE_PROTECT;
                }
                if drv.at_track0() {
                    st |= status::TRACK0;
                }
            }
            if self.head_loaded {
                st |= status::HEAD_LOADED;
            }
            if self.index_pulse_active() {
                st |= status::INDEX;
            }
        } else {
            // Type II/III: bit 1 is DRQ, bit 7 reflects latched/live not-ready when not spinning up.
            if self.drq {
                st |= status::DRQ;
            } else {
                st &= !status::DRQ;
            }
            if !self.is_selected_drive_ready()
                && !matches!(self.active_op, Wd2793Op::WaitingStart { .. })
            {
                st |= status::NOT_READY;
            }
        }
        st
    }

    /// Reads the WD2793 Track Register (`$7FF9`).
    #[inline]
    pub const fn read_track(&self) -> u8 {
        self.track_reg
    }

    /// Writes the WD2793 Track Register (`$7FF9`). Ignored while controller is busy.
    #[inline]
    pub fn write_track(&mut self, val: u8) {
        if !self.is_busy() {
            self.track_reg = val;
        }
    }

    /// Reads the WD2793 Sector Register (`$7FFA`).
    #[inline]
    pub const fn read_sector(&self) -> u8 {
        self.sector_reg
    }

    /// Writes the WD2793 Sector Register (`$7FFA`). Ignored while controller is busy.
    #[inline]
    pub fn write_sector(&mut self, val: u8) {
        if !self.is_busy() {
            self.sector_reg = val;
        }
    }

    /// Reads the WD2793 Data Register (`$7FFB`), clearing `DRQ` during read transfers.
    pub fn read_data(&mut self) -> u8 {
        let byte = self.data_reg;
        if !self.drq {
            return byte;
        }
        match self.active_op {
            Wd2793Op::ReadSector {
                multi,
                side_cmp,
                side_val,
                ..
            } => {
                self.drq = false;
                self.refresh_motor_timeout();
                self.transfer_pos += 1;
                if self.transfer_pos >= self.transfer_len {
                    let next_multi = if multi {
                        Some(MultiNext::Read { side_cmp, side_val })
                    } else {
                        None
                    };
                    self.active_op = Wd2793Op::PostSector {
                        timer: self.byte_cycles().saturating_mul(2),
                        next_multi,
                    };
                }
            }
            Wd2793Op::ReadAddress { .. } | Wd2793Op::ReadTrack { .. } => {
                self.drq = false;
                self.refresh_motor_timeout();
                self.transfer_pos += 1;
                if self.transfer_pos >= self.transfer_len {
                    self.active_op = Wd2793Op::PostSector {
                        timer: self.byte_cycles().saturating_mul(2),
                        next_multi: None,
                    };
                }
            }
            _ => {}
        }
        byte
    }

    /// Writes the WD2793 Data Register (`$7FFB`), clearing `DRQ` during write/format transfers.
    pub fn write_data(&mut self, val: u8) {
        self.data_reg = val;
        if !self.drq {
            return;
        }
        match self.active_op {
            Wd2793Op::WriteSector {
                multi,
                side_cmp,
                side_val,
                deleted_dam,
                ..
            } => {
                self.drq = false;
                self.refresh_motor_timeout();
                if self.transfer_pos < self.transfer_len {
                    self.transfer_buf[self.transfer_pos] = val;
                    self.transfer_pos += 1;
                }
                if self.transfer_pos >= self.transfer_len {
                    self.commit_write_sector(deleted_dam);
                    let had_error = (self.status & (status::WRITE_PROTECT | status::RNF)) != 0;
                    let next_multi = if multi && !had_error {
                        Some(MultiNext::Write {
                            side_cmp,
                            side_val,
                            deleted_dam,
                        })
                    } else {
                        None
                    };
                    self.active_op = Wd2793Op::PostSector {
                        timer: self.byte_cycles().saturating_mul(2),
                        next_multi,
                    };
                }
            }
            Wd2793Op::WriteTrack { .. } => {
                self.drq = false;
                self.refresh_motor_timeout();
                self.consume_write_track_byte(val);
            }
            _ => {}
        }
    }

    /// Writes the WD2793 Command Register (`$7FF8`).
    pub fn write_command(&mut self, cmd: u8) {
        // Type IV (Force Interrupt) is ALWAYS accepted, even while BUSY.
        if (cmd & 0xF0) == 0xD0 {
            self.exec_force_interrupt(cmd);
            return;
        }

        // All other commands are ignored while BUSY.
        if self.is_busy() {
            return;
        }

        self.command = cmd;
        self.intrq = false;
        self.drq = false;
        self.force_int_flags = 0;
        self.refresh_motor_timeout();

        let hi = cmd >> 4;
        match hi {
            0x0..=0x7 => self.start_type1_command(cmd),
            0x8 | 0x9 => self.start_read_sector(cmd),
            0xA | 0xB => self.start_write_sector(cmd),
            0xC => self.start_type3_command(DataOpKind::ReadAddress, (cmd & 0x04) != 0, false),
            0xE => self.start_type3_command(DataOpKind::ReadTrack, (cmd & 0x04) != 0, false),
            0xF => self.start_type3_command(DataOpKind::WriteTrack, (cmd & 0x04) != 0, true),
            _ => {}
        }
    }

    /// Reads the MSX DRQ/INTRQ handshake status byte (`$7FFF` in `Standard7FF8`, `$7FBC` in `National7FB8`).
    #[inline]
    pub fn read_irq_drq_port(&self) -> u8 {
        match self.bus_layout {
            Wd2793BusLayout::Standard7FF8 => {
                // Standard MSX Philips/Sony layout: Bit 7 = !DRQ (active low), Bit 6 = !INTRQ (active low).
                let mut val = 0x3F;
                if !self.drq {
                    val |= 0x80;
                }
                if !self.intrq {
                    val |= 0x40;
                }
                val
            }
            Wd2793BusLayout::National7FB8 => {
                // National CF-3300 / SVI-738 layout: Bit 7 = INTRQ (active high), Bit 6 = !DRQ (active low).
                let mut val = 0x3F;
                if self.intrq {
                    val |= 0x80;
                }
                if !self.drq {
                    val |= 0x40;
                }
                val
            }
            Wd2793BusLayout::MicrosolIoD0 => {
                // Microsol CDX-2 / Gradiente / DDX-30 I/O port $D4:
                // Bit 7 = INTRQ (active high), Bit 6 = DRQ (active high).
                let mut val = 0x00;
                if self.intrq {
                    val |= 0x80;
                }
                if self.drq {
                    val |= 0x40;
                }
                val
            }
        }
    }

    // ---- MSX Memory-Mapped / I/O-Mapped Bus API ----

    /// Reads a register by 0-based offset (`0..=7`) according to the configured bus layout.
    #[inline]
    pub fn read_port(&mut self, offset: u8) -> u8 {
        match self.bus_layout {
            Wd2793BusLayout::Standard7FF8 => match offset & 0x07 {
                0 => self.read_status(),
                1 => self.read_track(),
                2 => self.read_sector(),
                3 => self.read_data(),
                4 => 0xFE | (self.side & 0x01),
                5 => 0x3C | (self.control_latch & 0xC3),
                6 => 0xFF,
                7 => self.read_irq_drq_port(),
                _ => 0xFF,
            },
            Wd2793BusLayout::National7FB8 | Wd2793BusLayout::MicrosolIoD0 => match offset & 0x07 {
                0 => self.read_status(),
                1 => self.read_track(),
                2 => self.read_sector(),
                3 => self.read_data(),
                4 => self.read_irq_drq_port(),
                _ => 0xFF,
            },
        }
    }

    /// Writes a register by 0-based offset (`0..=7`) according to the configured bus layout.
    #[inline]
    pub fn write_port(&mut self, offset: u8, val: u8) {
        match self.bus_layout {
            Wd2793BusLayout::Standard7FF8 => match offset & 0x07 {
                0 => self.write_command(val),
                1 => self.write_track(val),
                2 => self.write_sector(val),
                3 => self.write_data(val),
                4 => self.set_side(val & 0x01),
                5 => {
                    self.control_latch = val;
                    let drive = match val & 0x03 {
                        0 => Some(0),
                        1 => Some(1),
                        _ => None,
                    };
                    self.set_drive_select(drive);
                    self.set_motor((val & 0x80) != 0);
                }
                _ => {}
            },
            Wd2793BusLayout::National7FB8 => match offset & 0x07 {
                0 => self.write_command(val),
                1 => self.write_track(val),
                2 => self.write_sector(val),
                3 => self.write_data(val),
                4 => {
                    self.control_latch = val;
                    let drive = if (val & 0x01) != 0 {
                        Some(0)
                    } else if (val & 0x02) != 0 {
                        Some(1)
                    } else {
                        None
                    };
                    self.set_drive_select(drive);
                    self.set_side((val >> 2) & 0x01);
                    self.set_motor((val & 0x08) != 0);
                }
                _ => {}
            },
            Wd2793BusLayout::MicrosolIoD0 => match offset & 0x07 {
                0 => self.write_command(val),
                1 => self.write_track(val),
                2 => self.write_sector(val),
                3 => self.write_data(val),
                4 => {
                    self.control_latch = val;
                    let drive = if (val & 0x01) != 0 {
                        Some(0)
                    } else if (val & 0x02) != 0 {
                        Some(1)
                    } else {
                        None
                    };
                    self.set_drive_select(drive);
                    self.set_side((val >> 4) & 0x01);
                    self.set_motor((val & 0x20) != 0);
                }
                _ => {}
            },
        }
    }

    /// Reads from the MSX memory-mapped WD2793 address space (`$7FF8..=$7FFF` or `$7FB8..=$7FBF`).
    pub fn read_mem(&mut self, addr: u16) -> u8 {
        self.read_port((addr & 0x07) as u8)
    }

    /// Writes to the MSX memory-mapped WD2793 address space (`$7FF8..=$7FFF` or `$7FB8..=$7FBF`).
    pub fn write_mem(&mut self, addr: u16, val: u8) {
        self.write_port((addr & 0x07) as u8, val);
    }

    // ---- Clock Stepping ----

    /// Advances internal motor, index pulse, seek, and byte transfer timers by `micros` microseconds.
    pub fn step_us(&mut self, micros: u32) {
        let cycles = ((u64::from(self.clock_hz) * u64::from(micros)) / 1_000_000) as u32;
        self.step_cycles(cycles.max(1));
    }

    /// Advances internal motor, index pulse, seek, and byte transfer timers by `cycles` CPU cycles.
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
        match self.motor_state {
            MotorState::SpinningUp(rem) if rem > 0 => step = step.min(rem),
            MotorState::Running(rem) if rem > 0 && !self.is_busy() => step = step.min(rem),
            _ => {}
        }
        match self.active_op {
            Wd2793Op::Idle => {}
            Wd2793Op::Type1 { timer, .. }
            | Wd2793Op::WaitingStart { timer, .. }
            | Wd2793Op::PostSector { timer, .. } => {
                if timer > 0 {
                    step = step.min(timer);
                } else {
                    step = step.min(1);
                }
            }
            Wd2793Op::ReadSector { byte_timer, .. }
            | Wd2793Op::WriteSector { byte_timer, .. }
            | Wd2793Op::ReadAddress { byte_timer }
            | Wd2793Op::ReadTrack { byte_timer }
            | Wd2793Op::WriteTrack { byte_timer, .. } => {
                if byte_timer > 0 {
                    step = step.min(byte_timer);
                } else {
                    step = step.min(1);
                }
            }
        }
        // Keep index edge transitions visible when Force Interrupt I2 is armed.
        if (self.force_int_flags & 0x04) != 0 && self.is_motor_ready() {
            let rev = self.revolution_cycles();
            let pulse = self.index_pulse_cycles();
            let to_edge = if self.index_cycle_counter < pulse {
                pulse - self.index_cycle_counter
            } else {
                rev - self.index_cycle_counter
            };
            if to_edge > 0 {
                step = step.min(to_edge);
            }
        }
        step.max(1).min(max_cycles)
    }

    fn advance_timers(&mut self, delta: u32) {
        // 1. Motor spin-up / idle auto-timeout.
        match self.motor_state {
            MotorState::Off => {}
            MotorState::SpinningUp(rem) => {
                if delta >= rem {
                    self.motor_state = MotorState::Running(self.motor_timeout_cycles);
                } else {
                    self.motor_state = MotorState::SpinningUp(rem - delta);
                }
            }
            MotorState::Running(rem) => {
                if !self.is_busy() {
                    if delta >= rem {
                        self.motor_state = MotorState::Off;
                    } else {
                        self.motor_state = MotorState::Running(rem - delta);
                    }
                }
            }
        }

        // 2. Disk rotation / Index pulse (300 RPM when motor running & disk mounted).
        if self.is_motor_ready() && self.selected_drive_mounted() {
            let rev = self.revolution_cycles();
            self.index_cycle_counter = (self.index_cycle_counter + delta) % rev;
        }

        // 3. Force Interrupt ready/index transition checks.
        self.check_ready_index_interrupts();

        // 4. Advance active command state machine.
        match self.active_op {
            Wd2793Op::Idle => {}
            Wd2793Op::Type1 { .. } => self.step_type1(delta),
            Wd2793Op::WaitingStart { .. } => self.step_waiting_start(delta),
            Wd2793Op::ReadSector { .. } => self.step_read_transfer(delta),
            Wd2793Op::WriteSector { .. } => self.step_write_sector(delta),
            Wd2793Op::ReadAddress { .. } | Wd2793Op::ReadTrack { .. } => {
                self.step_read_transfer(delta);
            }
            Wd2793Op::WriteTrack { .. } => self.step_write_track(delta),
            Wd2793Op::PostSector { .. } => self.step_post_sector(delta),
        }
    }

    // ---- Command Execution Internals ----

    fn start_type1_command(&mut self, cmd: u8) {
        self.status_is_type1 = true;
        self.status = status::BUSY;
        self.head_loaded = (cmd & 0x08) != 0;

        let verify = (cmd & 0x04) != 0;
        let step_ms = match cmd & 0x03 {
            0 => 3,
            1 => 6,
            2 => 10,
            _ => 15,
        };
        let step_cycles = ms_to_cycles(self.clock_hz, step_ms).max(1);

        let hi = cmd >> 4;
        let (kind, update_track, steps_left) = match hi {
            0x0 => {
                // Restore
                self.step_dir_in = false;
                self.track_reg = 0xFF;
                (Type1Kind::Restore, true, 255)
            }
            0x1 => {
                // Seek
                if self.data_reg == self.track_reg {
                    (Type1Kind::Seek, true, 0)
                } else {
                    self.step_dir_in = self.data_reg > self.track_reg;
                    (Type1Kind::Seek, true, 255)
                }
            }
            0x2 | 0x3 => {
                // Step in previous direction
                (Type1Kind::Step, (cmd & 0x10) != 0, 1)
            }
            0x4 | 0x5 => {
                // Step-In
                self.step_dir_in = true;
                (Type1Kind::Step, (cmd & 0x10) != 0, 1)
            }
            0x6 | 0x7 => {
                // Step-Out
                self.step_dir_in = false;
                (Type1Kind::Step, (cmd & 0x10) != 0, 1)
            }
            _ => return,
        };

        // Check immediate completion conditions (Restore/Step-Out already at Track 0, or Seek delta == 0).
        let at_t0 = self.selected_drive_ref().is_some_and(|d| d.at_track0());
        let immediate = match kind {
            Type1Kind::Restore => at_t0,
            Type1Kind::Seek => steps_left == 0,
            Type1Kind::Step => !self.step_dir_in && at_t0,
        };

        if immediate {
            if matches!(kind, Type1Kind::Restore)
                || (matches!(kind, Type1Kind::Step) && update_track)
            {
                self.track_reg = 0;
            }
            if verify {
                self.active_op = Wd2793Op::Type1 {
                    kind,
                    update_track,
                    verify: true,
                    step_cycles,
                    timer: self.byte_cycles(),
                    steps_left: 0,
                    waiting_verify: true,
                };
            } else {
                self.finish_type1(false);
            }
            return;
        }

        self.active_op = Wd2793Op::Type1 {
            kind,
            update_track,
            verify,
            step_cycles,
            timer: step_cycles,
            steps_left,
            waiting_verify: false,
        };
    }

    fn step_type1(&mut self, delta: u32) {
        let Wd2793Op::Type1 {
            kind,
            update_track,
            verify,
            step_cycles,
            mut timer,
            mut steps_left,
            waiting_verify,
        } = self.active_op
        else {
            return;
        };

        if delta < timer {
            timer -= delta;
            self.active_op = Wd2793Op::Type1 {
                kind,
                update_track,
                verify,
                step_cycles,
                timer,
                steps_left,
                waiting_verify,
            };
            return;
        }

        if waiting_verify {
            // If motor is actively spinning up, wait until ready before verifying.
            if let MotorState::SpinningUp(rem) = self.motor_state {
                self.active_op = Wd2793Op::Type1 {
                    kind,
                    update_track,
                    verify,
                    step_cycles,
                    timer: rem.max(1),
                    steps_left: 0,
                    waiting_verify: true,
                };
                return;
            }
            let seek_err = !self.verify_current_track();
            self.finish_type1(seek_err);
            return;
        }

        // Perform one mechanical head step.
        match kind {
            Type1Kind::Restore => {
                if let Some(drv) = self.selected_drive_mut() {
                    drv.step_head(false);
                    if drv.at_track0() {
                        self.track_reg = 0;
                        self.complete_or_verify_type1(
                            kind,
                            update_track,
                            verify,
                            step_cycles,
                            false,
                        );
                        return;
                    }
                }
                steps_left = steps_left.saturating_sub(1);
                if steps_left == 0 {
                    // Track 00 not reached within 255 steps -> Seek Error.
                    self.finish_type1(true);
                    return;
                }
            }
            Type1Kind::Seek => {
                if self.step_dir_in {
                    self.track_reg = self.track_reg.wrapping_add(1);
                    if let Some(drv) = self.selected_drive_mut() {
                        drv.step_head(true);
                    }
                } else {
                    if self.selected_drive_ref().is_some_and(|d| d.at_track0()) {
                        self.track_reg = 0;
                        let mismatch = self.data_reg != 0;
                        self.complete_or_verify_type1(
                            kind,
                            update_track,
                            verify,
                            step_cycles,
                            verify && mismatch,
                        );
                        return;
                    }
                    self.track_reg = self.track_reg.wrapping_sub(1);
                    if let Some(drv) = self.selected_drive_mut() {
                        drv.step_head(false);
                    }
                }
                if self.track_reg == self.data_reg {
                    self.complete_or_verify_type1(kind, update_track, verify, step_cycles, false);
                    return;
                }
                steps_left = steps_left.saturating_sub(1);
                if steps_left == 0 {
                    self.finish_type1(true);
                    return;
                }
            }
            Type1Kind::Step => {
                if self.step_dir_in {
                    if update_track {
                        self.track_reg = self.track_reg.wrapping_add(1);
                    }
                    if let Some(drv) = self.selected_drive_mut() {
                        drv.step_head(true);
                    }
                } else if self.selected_drive_ref().is_some_and(|d| d.at_track0()) {
                    if update_track {
                        self.track_reg = 0;
                    }
                } else {
                    if update_track {
                        self.track_reg = self.track_reg.wrapping_sub(1);
                    }
                    if let Some(drv) = self.selected_drive_mut() {
                        drv.step_head(false);
                    }
                }
                self.complete_or_verify_type1(kind, update_track, verify, step_cycles, false);
                return;
            }
        }

        self.active_op = Wd2793Op::Type1 {
            kind,
            update_track,
            verify,
            step_cycles,
            timer: step_cycles,
            steps_left,
            waiting_verify: false,
        };
    }

    fn complete_or_verify_type1(
        &mut self,
        kind: Type1Kind,
        update_track: bool,
        verify: bool,
        step_cycles: u32,
        pre_error: bool,
    ) {
        if pre_error {
            self.finish_type1(true);
        } else if verify {
            self.active_op = Wd2793Op::Type1 {
                kind,
                update_track,
                verify: true,
                step_cycles,
                timer: self.byte_cycles(),
                steps_left: 0,
                waiting_verify: true,
            };
        } else {
            self.finish_type1(false);
        }
    }

    fn verify_current_track(&self) -> bool {
        if !self.is_selected_drive_ready() {
            return false;
        }
        let Some(drv) = self.selected_drive_ref() else {
            return false;
        };
        let Some(geom) = drv.geometry() else {
            return false;
        };
        drv.current_track() == self.track_reg
            && drv.current_track() < geom.tracks
            && self.side < geom.sides
    }

    fn finish_type1(&mut self, seek_error: bool) {
        self.active_op = Wd2793Op::Idle;
        self.status_is_type1 = true;
        self.status = if seek_error { status::SEEK_ERROR } else { 0 };
        self.update_type1_live_bits();
        self.intrq = true;
    }

    fn update_type1_live_bits(&mut self) {
        if self.status_is_type1 {
            self.status = self.peek_status();
        }
    }

    fn start_read_sector(&mut self, cmd: u8) {
        let multi = (cmd & 0x10) != 0;
        let side_val = (cmd >> 3) & 0x01;
        let settle = (cmd & 0x04) != 0;
        let side_cmp = (cmd & 0x02) != 0;
        self.start_type3_command(
            DataOpKind::ReadSector {
                multi,
                side_cmp,
                side_val,
            },
            settle,
            false,
        );
    }

    fn start_write_sector(&mut self, cmd: u8) {
        let multi = (cmd & 0x10) != 0;
        let side_val = (cmd >> 3) & 0x01;
        let settle = (cmd & 0x04) != 0;
        let side_cmp = (cmd & 0x02) != 0;
        let deleted_dam = (cmd & 0x01) != 0;
        self.start_type3_command(
            DataOpKind::WriteSector {
                multi,
                side_cmp,
                side_val,
                deleted_dam,
            },
            settle,
            true,
        );
    }

    fn start_type3_command(&mut self, kind: DataOpKind, settle: bool, is_write: bool) {
        self.status_is_type1 = false;
        self.head_loaded = true;
        self.status = status::BUSY;
        self.drq = false;

        // Abort immediately if no drive selected, no disk mounted, or motor is stopped.
        if !self.selected_drive_mounted() || matches!(self.motor_state, MotorState::Off) {
            self.abort_data_op(status::NOT_READY);
            return;
        }

        // Write commands abort immediately on write-protected media.
        if is_write
            && self
                .selected_drive_ref()
                .is_some_and(|d| d.is_write_protected())
        {
            self.abort_data_op(status::WRITE_PROTECT);
            return;
        }

        // When head settle (`E`) is clear, still model a realistic IBM System 34 MFM Gap 2
        // (22 B) + Sync (12 B) + 3×A1 + DAM (1 B) + 2 B margin (~40 byte periods ≈ 4,560 Z80
        // cycles) so real Disk BIOS loops (e.g. National $7FB8 / cbios_disk.rom) reach their
        // first DRQ poll without triggering spurious LOST_DATA.
        let delay = if settle {
            ms_to_cycles(self.clock_hz, 15).max(1)
        } else {
            self.byte_cycles().saturating_mul(40)
        };
        self.active_op = Wd2793Op::WaitingStart { kind, timer: delay };
    }

    fn step_waiting_start(&mut self, delta: u32) {
        let Wd2793Op::WaitingStart { kind, mut timer } = self.active_op else {
            return;
        };

        if delta < timer {
            timer -= delta;
            self.active_op = Wd2793Op::WaitingStart { kind, timer };
            return;
        }

        // Wait for motor spin-up if motor was turned on right before the command.
        if let MotorState::SpinningUp(rem) = self.motor_state {
            self.active_op = Wd2793Op::WaitingStart {
                kind,
                timer: rem.max(1),
            };
            return;
        }

        if !self.is_selected_drive_ready() {
            self.abort_data_op(status::NOT_READY);
            return;
        }

        match kind {
            DataOpKind::ReadSector {
                multi,
                side_cmp,
                side_val,
            } => self.begin_read_sector(multi, side_cmp, side_val),
            DataOpKind::WriteSector {
                multi,
                side_cmp,
                side_val,
                deleted_dam,
            } => self.begin_write_sector(multi, side_cmp, side_val, deleted_dam),
            DataOpKind::ReadAddress => self.begin_read_address(),
            DataOpKind::ReadTrack => self.begin_read_track(),
            DataOpKind::WriteTrack => self.begin_write_track(),
        }
    }

    fn begin_read_sector(&mut self, multi: bool, side_cmp: bool, side_val: u8) {
        if !self.is_selected_drive_ready() {
            self.abort_data_op(status::NOT_READY);
            return;
        }
        if side_cmp && side_val != self.side {
            self.abort_data_op(status::RNF);
            return;
        }

        let track = self.track_reg;
        let side = self.side;
        let sector = self.sector_reg;

        let Some(drv_idx) = self.selected_drive else {
            self.abort_data_op(status::NOT_READY);
            return;
        };
        let Some(drv) = self.drives.get_mut(drv_idx) else {
            self.abort_data_op(status::NOT_READY);
            return;
        };
        if drv.current_track() != track {
            self.abort_data_op(status::RNF);
            return;
        }
        let Some(len) = drv.read_sector(track, side, sector, &mut self.transfer_buf) else {
            self.abort_data_op(status::RNF);
            return;
        };
        let deleted = drv.is_sector_deleted(track, side, sector);

        if deleted {
            self.status |= status::RECORD_TYPE;
        } else {
            self.status &= !status::RECORD_TYPE;
        }

        self.transfer_pos = 0;
        self.transfer_len = len;
        self.data_reg = self.transfer_buf[0];
        self.drq = true;
        self.active_op = Wd2793Op::ReadSector {
            multi,
            side_cmp,
            side_val,
            byte_timer: self.byte_cycles(),
        };
    }

    fn begin_write_sector(&mut self, multi: bool, side_cmp: bool, side_val: u8, deleted_dam: bool) {
        if !self.is_selected_drive_ready() {
            self.abort_data_op(status::NOT_READY);
            return;
        }
        if self
            .selected_drive_ref()
            .is_some_and(|d| d.is_write_protected())
        {
            self.abort_data_op(status::WRITE_PROTECT);
            return;
        }
        if side_cmp && side_val != self.side {
            self.abort_data_op(status::RNF);
            return;
        }

        let track = self.track_reg;
        let side = self.side;
        let sector = self.sector_reg;
        let Some(drv) = self.selected_drive_ref() else {
            self.abort_data_op(status::NOT_READY);
            return;
        };
        let Some(geom) = drv.geometry() else {
            self.abort_data_op(status::NOT_READY);
            return;
        };
        if drv.current_track() != track || geom.chs_to_offset(track, side, sector).is_none() {
            self.abort_data_op(status::RNF);
            return;
        }

        self.transfer_pos = 0;
        self.transfer_len = usize::from(geom.sector_size);
        self.drq = true;
        self.active_op = Wd2793Op::WriteSector {
            multi,
            side_cmp,
            side_val,
            deleted_dam,
            byte_timer: self.byte_cycles(),
        };
    }

    fn begin_read_address(&mut self) {
        let Some(drv) = self.selected_drive_ref() else {
            self.abort_data_op(status::NOT_READY);
            return;
        };
        let Some(geom) = drv.geometry() else {
            self.abort_data_op(status::NOT_READY);
            return;
        };
        let track = drv.current_track();
        let side = self.side;
        if track >= geom.tracks || side >= geom.sides {
            self.abort_data_op(status::RNF);
            return;
        }

        let sec = if self.rotational_sector == 0 || self.rotational_sector > geom.sectors_per_track
        {
            1
        } else {
            self.rotational_sector
        };
        self.rotational_sector = if sec >= geom.sectors_per_track {
            1
        } else {
            sec + 1
        };

        let size_code = geom.sector_size_code();
        let id = [track, side, sec, size_code];
        let crc = crc16_mfm_field(0xFE, &id);

        self.transfer_buf[0] = track;
        self.transfer_buf[1] = side;
        self.transfer_buf[2] = sec;
        self.transfer_buf[3] = size_code;
        self.transfer_buf[4] = (crc >> 8) as u8;
        self.transfer_buf[5] = crc as u8;
        self.transfer_pos = 0;
        self.transfer_len = 6;
        // Per WD2793 datasheet, the Track field of the ID is also copied to the Sector Register.
        self.sector_reg = track;
        self.data_reg = self.transfer_buf[0];
        self.drq = true;
        self.active_op = Wd2793Op::ReadAddress {
            byte_timer: self.byte_cycles(),
        };
    }

    fn begin_read_track(&mut self) {
        let Some(drv_idx) = self.selected_drive else {
            self.abort_data_op(status::NOT_READY);
            return;
        };
        let Some(drv) = self.drives.get_mut(drv_idx) else {
            self.abort_data_op(status::NOT_READY);
            return;
        };
        let Some(geom) = drv.geometry() else {
            self.abort_data_op(status::NOT_READY);
            return;
        };
        let track = drv.current_track();
        let side = self.side;
        if track >= geom.tracks || side >= geom.sides {
            self.abort_data_op(status::RNF);
            return;
        }

        // Synthesize standard IBM System 34 MFM track bytes into self.transfer_buf (zero alloc).
        fn push_repeat(buf: &mut [u8], cur: &mut usize, val: u8, count: usize) {
            let n = count.min(TRACK_BYTES.saturating_sub(*cur));
            buf[*cur..*cur + n].fill(val);
            *cur += n;
        }
        fn push_slice(buf: &mut [u8], cur: &mut usize, src: &[u8]) {
            let n = src.len().min(TRACK_BYTES.saturating_sub(*cur));
            buf[*cur..*cur + n].copy_from_slice(&src[..n]);
            *cur += n;
        }

        let mut cur = 0usize;
        push_repeat(&mut self.transfer_buf, &mut cur, 0x4E, 80); // Gap 4a
        push_repeat(&mut self.transfer_buf, &mut cur, 0x00, 12); // Sync
        push_repeat(&mut self.transfer_buf, &mut cur, 0xC2, 3); // IAM sync
        push_repeat(&mut self.transfer_buf, &mut cur, 0xFC, 1); // IAM
        push_repeat(&mut self.transfer_buf, &mut cur, 0x4E, 50); // Gap 1

        let sec_size = usize::from(geom.sector_size);
        let size_code = geom.sector_size_code();
        let gap3 = if geom.sectors_per_track <= 9 { 54 } else { 24 };
        let mut sec_buf = [0u8; crate::disk::MAX_SECTOR_SIZE];

        for sec in 1..=geom.sectors_per_track {
            if cur >= TRACK_BYTES {
                break;
            }
            push_repeat(&mut self.transfer_buf, &mut cur, 0x00, 12);
            push_repeat(&mut self.transfer_buf, &mut cur, 0xA1, 3);
            push_repeat(&mut self.transfer_buf, &mut cur, 0xFE, 1);
            let id = [track, side, sec, size_code];
            let id_crc = crc16_mfm_field(0xFE, &id);
            let id_block = [
                id[0],
                id[1],
                id[2],
                id[3],
                (id_crc >> 8) as u8,
                id_crc as u8,
            ];
            push_slice(&mut self.transfer_buf, &mut cur, &id_block);

            push_repeat(&mut self.transfer_buf, &mut cur, 0x4E, 22); // Gap 2
            push_repeat(&mut self.transfer_buf, &mut cur, 0x00, 12);
            push_repeat(&mut self.transfer_buf, &mut cur, 0xA1, 3);
            let dam = if drv.is_sector_deleted(track, side, sec) {
                0xF8
            } else {
                0xFB
            };
            push_repeat(&mut self.transfer_buf, &mut cur, dam, 1);

            if drv.read_sector(track, side, sec, &mut sec_buf).is_none() {
                sec_buf[..sec_size].fill(0);
            }
            let data_crc = crc16_mfm_field(dam, &sec_buf[..sec_size]);
            push_slice(&mut self.transfer_buf, &mut cur, &sec_buf[..sec_size]);

            let crc_bytes = [(data_crc >> 8) as u8, data_crc as u8];
            push_slice(&mut self.transfer_buf, &mut cur, &crc_bytes);

            push_repeat(&mut self.transfer_buf, &mut cur, 0x4E, gap3); // Gap 3
        }

        // Fill remaining track bytes (Gap 4b) to TRACK_BYTES.
        if cur < TRACK_BYTES {
            self.transfer_buf[cur..TRACK_BYTES].fill(0x4E);
        }

        self.transfer_pos = 0;
        self.transfer_len = TRACK_BYTES;
        self.data_reg = self.transfer_buf[0];
        self.drq = true;
        self.active_op = Wd2793Op::ReadTrack {
            byte_timer: self.byte_cycles(),
        };
    }

    fn begin_write_track(&mut self) {
        if !self.is_selected_drive_ready() {
            self.abort_data_op(status::NOT_READY);
            return;
        }
        if self
            .selected_drive_ref()
            .is_some_and(|d| d.is_write_protected())
        {
            self.abort_data_op(status::WRITE_PROTECT);
            return;
        }
        self.transfer_pos = 0;
        self.transfer_len = 0;
        self.drq = true;
        self.active_op = Wd2793Op::WriteTrack {
            byte_timer: self.byte_cycles(),
            track_written: 0,
            parse_state: FormatParseState::Scanning { sync_seen: false },
            pending_id: [0; 4],
            has_pending_id: false,
        };
    }

    fn step_read_transfer(&mut self, delta: u32) {
        if !self.is_selected_drive_ready() {
            self.abort_data_op(status::NOT_READY);
            return;
        }
        let byte_cycles = self.byte_cycles();
        let (timer_ref, next_multi) = match &mut self.active_op {
            Wd2793Op::ReadSector {
                multi,
                side_cmp,
                side_val,
                byte_timer,
            } => {
                let nm = if *multi {
                    Some(MultiNext::Read {
                        side_cmp: *side_cmp,
                        side_val: *side_val,
                    })
                } else {
                    None
                };
                (byte_timer, nm)
            }
            Wd2793Op::ReadAddress { byte_timer } | Wd2793Op::ReadTrack { byte_timer } => {
                (byte_timer, None)
            }
            _ => return,
        };

        if delta < *timer_ref {
            *timer_ref -= delta;
            return;
        }
        *timer_ref = byte_cycles;

        if self.drq {
            // CPU did not read previous byte before next byte arrived -> Lost Data.
            self.status |= status::LOST_DATA;
            self.transfer_pos += 1;
        }

        if self.transfer_pos >= self.transfer_len {
            self.drq = false;
            self.active_op = Wd2793Op::PostSector {
                timer: byte_cycles.saturating_mul(2),
                next_multi,
            };
        } else {
            self.data_reg = self.transfer_buf[self.transfer_pos];
            self.drq = true;
        }
    }

    fn step_write_sector(&mut self, delta: u32) {
        if !self.is_selected_drive_ready() {
            self.abort_data_op(status::NOT_READY);
            return;
        }
        let byte_cycles = self.byte_cycles();
        let Wd2793Op::WriteSector {
            multi,
            side_cmp,
            side_val,
            deleted_dam,
            mut byte_timer,
        } = self.active_op
        else {
            return;
        };

        if delta < byte_timer {
            byte_timer -= delta;
            self.active_op = Wd2793Op::WriteSector {
                multi,
                side_cmp,
                side_val,
                deleted_dam,
                byte_timer,
            };
            return;
        }

        if self.drq {
            // CPU failed to write next byte in time -> Lost Data, pad 0x00.
            self.status |= status::LOST_DATA;
            if self.transfer_pos < self.transfer_len {
                self.transfer_buf[self.transfer_pos] = 0x00;
                self.transfer_pos += 1;
            }
        }

        if self.transfer_pos >= self.transfer_len {
            self.drq = false;
            self.commit_write_sector(deleted_dam);
            let had_error = (self.status & (status::WRITE_PROTECT | status::RNF)) != 0;
            let next_multi = if multi && !had_error {
                Some(MultiNext::Write {
                    side_cmp,
                    side_val,
                    deleted_dam,
                })
            } else {
                None
            };
            self.active_op = Wd2793Op::PostSector {
                timer: byte_cycles.saturating_mul(2),
                next_multi,
            };
        } else {
            self.drq = true;
            self.active_op = Wd2793Op::WriteSector {
                multi,
                side_cmp,
                side_val,
                deleted_dam,
                byte_timer: byte_cycles,
            };
        }
    }

    fn commit_write_sector(&mut self, deleted_dam: bool) {
        let track = self.track_reg;
        let side = self.side;
        let sector = self.sector_reg;
        let len = self.transfer_len;
        if let Some(drv_idx) = self.selected_drive {
            if let Some(drv) = self.drives.get_mut(drv_idx) {
                match drv.write_sector(track, side, sector, &self.transfer_buf[..len]) {
                    Ok(true) => drv.set_sector_deleted(track, side, sector, deleted_dam),
                    Ok(false) => self.status |= status::RNF,
                    Err(_) => self.status |= status::WRITE_PROTECT,
                }
            }
        }
    }

    fn step_write_track(&mut self, delta: u32) {
        if !self.is_selected_drive_ready() {
            self.abort_data_op(status::NOT_READY);
            return;
        }
        let byte_cycles = self.byte_cycles();
        let Wd2793Op::WriteTrack {
            mut byte_timer,
            track_written,
            parse_state,
            pending_id,
            has_pending_id,
        } = self.active_op
        else {
            return;
        };

        if delta < byte_timer {
            byte_timer -= delta;
            self.active_op = Wd2793Op::WriteTrack {
                byte_timer,
                track_written,
                parse_state,
                pending_id,
                has_pending_id,
            };
            return;
        }

        if self.drq {
            self.status |= status::LOST_DATA;
            self.consume_write_track_byte(0x00);
        }

        // If still in WriteTrack (not yet finished), assert DRQ for next byte.
        if let Wd2793Op::WriteTrack { byte_timer, .. } = &mut self.active_op {
            *byte_timer = byte_cycles;
            self.drq = true;
        }
    }

    fn consume_write_track_byte(&mut self, val: u8) {
        let Wd2793Op::WriteTrack {
            byte_timer,
            mut track_written,
            mut parse_state,
            mut pending_id,
            mut has_pending_id,
        } = self.active_op
        else {
            return;
        };

        // 0xF7 writes 2 CRC bytes on the physical track; other bytes write 1 byte.
        let physical_inc: u16 = if val == 0xF7 { 2 } else { 1 };
        track_written = track_written.saturating_add(physical_inc);

        match parse_state {
            FormatParseState::Scanning { sync_seen } => {
                if val == 0xF5 {
                    parse_state = FormatParseState::Scanning { sync_seen: true };
                } else if sync_seen && val == 0xFE {
                    parse_state = FormatParseState::ReadingId { idx: 0 };
                } else if sync_seen && (val == 0xFB || val == 0xF8) && has_pending_id {
                    let len = DiskGeometry::sector_size_from_code(pending_id[3]).unwrap_or(512);
                    parse_state = FormatParseState::ReadingData {
                        idx: 0,
                        len,
                        deleted: val == 0xF8,
                    };
                } else {
                    parse_state = FormatParseState::Scanning { sync_seen: false };
                }
            }
            FormatParseState::ReadingId { idx } => {
                pending_id[usize::from(idx)] = val;
                if idx + 1 >= 4 {
                    has_pending_id = true;
                    parse_state = FormatParseState::Scanning { sync_seen: false };
                } else {
                    parse_state = FormatParseState::ReadingId { idx: idx + 1 };
                }
            }
            FormatParseState::ReadingData { idx, len, deleted } => {
                let i = usize::from(idx);
                if i < self.transfer_buf.len() {
                    self.transfer_buf[i] = val;
                }
                let next_idx = idx + 1;
                if next_idx >= len {
                    // Commit formatted sector directly to backing BlockStorage.
                    let sec_len = usize::from(len);
                    let sector_num = pending_id[2];
                    let side = self.side;
                    if let Some(drv_idx) = self.selected_drive {
                        if let Some(drv) = self.drives.get_mut(drv_idx) {
                            let track = drv.current_track();
                            if drv
                                .write_sector(
                                    track,
                                    side,
                                    sector_num,
                                    &self.transfer_buf[..sec_len],
                                )
                                .is_ok_and(|ok| ok)
                            {
                                drv.set_sector_deleted(track, side, sector_num, deleted);
                            }
                        }
                    }
                    has_pending_id = false;
                    parse_state = FormatParseState::Scanning { sync_seen: false };
                } else {
                    parse_state = FormatParseState::ReadingData {
                        idx: next_idx,
                        len,
                        deleted,
                    };
                }
            }
        }

        if usize::from(track_written) >= TRACK_BYTES {
            self.active_op = Wd2793Op::Idle;
            self.drq = false;
            self.status &= !status::BUSY;
            self.intrq = true;
        } else {
            self.active_op = Wd2793Op::WriteTrack {
                byte_timer,
                track_written,
                parse_state,
                pending_id,
                has_pending_id,
            };
        }
    }

    fn step_post_sector(&mut self, delta: u32) {
        let Wd2793Op::PostSector {
            mut timer,
            next_multi,
        } = self.active_op
        else {
            return;
        };

        if delta < timer {
            timer -= delta;
            self.active_op = Wd2793Op::PostSector { timer, next_multi };
            return;
        }

        match next_multi {
            Some(MultiNext::Read { side_cmp, side_val }) => {
                self.sector_reg = self.sector_reg.wrapping_add(1);
                self.begin_read_sector(true, side_cmp, side_val);
            }
            Some(MultiNext::Write {
                side_cmp,
                side_val,
                deleted_dam,
            }) => {
                self.sector_reg = self.sector_reg.wrapping_add(1);
                self.begin_write_sector(true, side_cmp, side_val, deleted_dam);
            }
            None => {
                self.active_op = Wd2793Op::Idle;
                self.drq = false;
                self.status &= !status::BUSY;
                self.intrq = true;
            }
        }
    }

    fn exec_force_interrupt(&mut self, cmd: u8) {
        let was_busy = self.is_busy();
        self.command = cmd;
        self.active_op = Wd2793Op::Idle;
        self.drq = false;
        self.status &= !status::BUSY;

        // Per WD2793 datasheet: if idle when Force Interrupt is issued, switch status to Type I.
        if !was_busy {
            self.status_is_type1 = true;
            self.status = 0;
            self.update_type1_live_bits();
        }

        let flags = cmd & 0x0F;
        if flags == 0 {
            self.force_int_flags = 0;
            self.intrq = false;
        } else if (flags & 0x08) != 0 {
            // Immediate interrupt (I3 = 1).
            self.force_int_flags = 0;
            self.intrq = true;
        } else {
            self.force_int_flags = flags;
            self.prev_ready = self.is_selected_drive_ready();
            self.prev_index = self.index_pulse_active();
        }
    }

    fn abort_data_op(&mut self, error_bits: u8) {
        self.active_op = Wd2793Op::Idle;
        self.drq = false;
        self.status = (self.status & !status::BUSY) | error_bits;
        self.intrq = true;
    }

    fn check_ready_index_interrupts(&mut self) {
        let now_ready = self.is_selected_drive_ready();
        let now_index = self.index_pulse_active();

        if self.force_int_flags != 0 {
            if (self.force_int_flags & 0x01) != 0 && !self.prev_ready && now_ready {
                self.intrq = true;
            }
            if (self.force_int_flags & 0x02) != 0 && self.prev_ready && !now_ready {
                self.intrq = true;
            }
            if (self.force_int_flags & 0x04) != 0 && !self.prev_index && now_index {
                self.intrq = true;
            }
        }

        self.prev_ready = now_ready;
        self.prev_index = now_index;
    }

    // ---- Helper Methods ----

    #[inline]
    fn selected_drive_ref(&self) -> Option<&crate::disk::FloppyDrive> {
        self.selected_drive.and_then(|d| self.drives.get(d))
    }

    #[inline]
    fn selected_drive_mut(&mut self) -> Option<&mut crate::disk::FloppyDrive> {
        self.selected_drive.and_then(|d| self.drives.get_mut(d))
    }

    #[inline]
    fn selected_drive_mounted(&self) -> bool {
        self.selected_drive_ref().is_some_and(|d| d.is_mounted())
    }

    #[inline]
    fn is_selected_drive_ready(&self) -> bool {
        self.selected_drive_mounted() && self.is_motor_ready()
    }

    #[inline]
    fn refresh_motor_timeout(&mut self) {
        if let MotorState::Running(_) = self.motor_state {
            self.motor_state = MotorState::Running(self.motor_timeout_cycles);
        }
    }

    #[inline]
    fn byte_cycles(&self) -> u32 {
        (self.clock_hz / 31_250).max(1)
    }

    #[inline]
    fn revolution_cycles(&self) -> u32 {
        (self.clock_hz / 5).max(10)
    }

    #[inline]
    fn index_pulse_cycles(&self) -> u32 {
        ms_to_cycles(self.clock_hz, 4).max(1)
    }

    #[inline]
    fn index_pulse_active(&self) -> bool {
        self.is_motor_ready()
            && self.selected_drive_mounted()
            && self.index_cycle_counter < self.index_pulse_cycles()
    }

    // ---- SaveState ----

    /// Captures a deterministic SaveState snapshot (excludes mounted disk image bytes).
    pub fn save_snapshot(&self) -> Wd2793Snapshot {
        let active_len = match self.active_op {
            Wd2793Op::Idle | Wd2793Op::Type1 { .. } | Wd2793Op::WaitingStart { .. } => 0,
            Wd2793Op::WriteTrack {
                parse_state: FormatParseState::ReadingData { idx, .. },
                ..
            } => usize::from(idx),
            Wd2793Op::WriteTrack { .. } => 0,
            _ => self.transfer_len.min(MAX_TRACK_BYTES),
        };
        Wd2793Snapshot {
            bus_layout: self.bus_layout,
            clock_hz: self.clock_hz,
            status: self.status,
            status_is_type1: self.status_is_type1,
            command: self.command,
            track_reg: self.track_reg,
            sector_reg: self.sector_reg,
            data_reg: self.data_reg,
            side: self.side,
            selected_drive: self.selected_drive.map(|d| d as u8),
            control_latch: self.control_latch,
            drq: self.drq,
            intrq: self.intrq,
            step_dir_in: self.step_dir_in,
            head_loaded: self.head_loaded,
            force_int_flags: self.force_int_flags,
            prev_ready: self.prev_ready,
            prev_index: self.prev_index,
            motor_state: self.motor_state,
            motor_spinup_cycles: self.motor_spinup_cycles,
            motor_timeout_cycles: self.motor_timeout_cycles,
            index_cycle_counter: self.index_cycle_counter,
            rotational_sector: self.rotational_sector,
            active_op: self.active_op,
            transfer_buf: self.transfer_buf[..active_len].to_vec(),
            transfer_pos: self.transfer_pos,
            transfer_len: self.transfer_len,
            drives: self.drives.save_snapshots(),
        }
    }

    /// Restores controller state deterministically from a [`Wd2793Snapshot`].
    ///
    /// Preserves currently mounted [`BlockStorage`] drives while restoring head tracks,
    /// registers, motor/timing state, and active transfer buffers.
    pub fn load_snapshot(&mut self, snap: &Wd2793Snapshot) -> Result<(), SnapshotError> {
        if snap.transfer_buf.len() > MAX_TRACK_BYTES
            || snap.transfer_len > MAX_TRACK_BYTES
            || snap.transfer_pos > MAX_TRACK_BYTES
        {
            return Err(SnapshotError::InvalidBufferLength(snap.transfer_buf.len()));
        }
        if let Some(d) = snap.selected_drive {
            if usize::from(d) >= MAX_DRIVES {
                return Err(SnapshotError::InvalidDriveIndex(d));
            }
        }

        self.bus_layout = snap.bus_layout;
        self.clock_hz = snap.clock_hz.max(100_000);
        self.status = snap.status;
        self.status_is_type1 = snap.status_is_type1;
        self.command = snap.command;
        self.track_reg = snap.track_reg;
        self.sector_reg = snap.sector_reg;
        self.data_reg = snap.data_reg;
        self.side = snap.side & 0x01;
        self.selected_drive = snap.selected_drive.map(usize::from);
        self.control_latch = snap.control_latch;
        self.drq = snap.drq;
        self.intrq = snap.intrq;
        self.step_dir_in = snap.step_dir_in;
        self.head_loaded = snap.head_loaded;
        self.force_int_flags = snap.force_int_flags;
        self.prev_ready = snap.prev_ready;
        self.prev_index = snap.prev_index;
        self.motor_state = snap.motor_state;
        self.motor_spinup_cycles = snap.motor_spinup_cycles;
        self.motor_timeout_cycles = snap.motor_timeout_cycles;
        self.index_cycle_counter = snap.index_cycle_counter;
        self.rotational_sector = snap.rotational_sector;
        self.active_op = snap.active_op;
        self.transfer_buf.fill(0);
        self.transfer_buf[..snap.transfer_buf.len()].copy_from_slice(&snap.transfer_buf);
        self.transfer_pos = snap.transfer_pos;
        self.transfer_len = snap.transfer_len;
        self.drives.load_snapshots(&snap.drives);
        Ok(())
    }
}

#[inline]
const fn ms_to_cycles(clock_hz: u32, ms: u32) -> u32 {
    (((clock_hz as u64) * (ms as u64)) / 1000) as u32
}
