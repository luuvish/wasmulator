// SPDX-License-Identifier: MIT
//! Clean-room Toshiba TC8566AF (NEC uPD765A-compatible) Floppy Disk Controller for MSX2/turboR.
//!
//! Implements the Main Status Register (MSR), Data FIFO, Digital Output Register (CR0/DOR),
//! Control Register 1 (CR1 with software Terminal Count), core uPD765 commands
//! (Specify, Sense Drive Status, Sense Interrupt Status, Recalibrate, Seek, Read Data,
//! Write Data, Read Deleted Data, Write Deleted Data, Read ID, Format Track, Invalid),
//! full ST0..ST3 + C/H/R/N result phase, and deterministic `serde` SaveState snapshots.

use alloc::boxed::Box;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::BlockStorage;

use crate::disk::{
    DiskError, DiskGeometry, DriveSnapshot, FloppyDriveSet, MAX_DRIVES, MAX_SECTOR_SIZE,
};
use crate::wd2793::{MotorState, DEFAULT_CLOCK_HZ};
use crate::SnapshotError;

/// Maximum number of logical drive units tracked by uPD765A/TC8566AF (`0..=3`).
const MAX_UNITS: usize = 4;

/// Maximum number of steps issued by a single uPD765A/TC8566AF Recalibrate command.
const RECALIBRATE_MAX_STEPS: u8 = 77;

/// Main Status Register (`MSR`) bitmasks.
pub mod msr {
    /// Bit 0: Drive 0 busy (in seek/recalibrate).
    pub const D0_BUSY: u8 = 0x01;
    /// Bit 1: Drive 1 busy (in seek/recalibrate).
    pub const D1_BUSY: u8 = 0x02;
    /// Bit 2: Drive 2 busy (in seek/recalibrate).
    pub const D2_BUSY: u8 = 0x04;
    /// Bit 3: Drive 3 busy (in seek/recalibrate).
    pub const D3_BUSY: u8 = 0x08;
    /// Bit 4: FDC Command Busy (command/execution/result phase active).
    pub const CB: u8 = 0x10;
    /// Bit 5: Non-DMA Execution Mode active.
    pub const EXM: u8 = 0x20;
    /// Bit 6: Data Input/Output direction (`1` = FDC -> CPU, `0` = CPU -> FDC).
    pub const DIO: u8 = 0x40;
    /// Bit 7: Request for Master (Data register ready).
    pub const RQM: u8 = 0x80;
}

/// Digital Output Register (`CR0` / `DOR`) bitmasks.
pub mod dor {
    /// Bits 0..=1: Drive select mask.
    pub const DRIVE_MASK: u8 = 0x03;
    /// Bit 2: Active-low hardware reset (`0` = reset, `1` = normal operation).
    pub const NOT_RESET: u8 = 0x04;
    /// Bit 3: DMA / Interrupt gate enable.
    pub const DMA_INT_EN: u8 = 0x08;
    /// Bit 4: Motor 0 (Drive A) enable.
    pub const MOTOR_0: u8 = 0x10;
    /// Bit 5: Motor 1 (Drive B) enable.
    pub const MOTOR_1: u8 = 0x20;
    /// Bit 6: Motor 2 enable.
    pub const MOTOR_2: u8 = 0x40;
    /// Bit 7: Motor 3 enable.
    pub const MOTOR_3: u8 = 0x80;
}

/// Control Register 1 (`CR1`) bitmasks.
pub mod cr1 {
    /// Bit 0: Software Terminal Count (`TC`) pulse to terminate data transfer cleanly.
    pub const TC: u8 = 0x01;
    /// Bit 1: Low-power standby mode.
    pub const STANDBY: u8 = 0x02;
}

/// Status Register 0 (`ST0`) bitmasks.
pub mod st0 {
    /// Bits 7..=6 = `00`: Normal termination.
    pub const IC_NORMAL: u8 = 0x00;
    /// Bits 7..=6 = `01`: Abnormal termination.
    pub const IC_ABNORMAL: u8 = 0x40;
    /// Bits 7..=6 = `10`: Invalid command.
    pub const IC_INVALID: u8 = 0x80;
    /// Bits 7..=6 = `11`: Abnormal termination due to Ready change (e.g. reset).
    pub const IC_READY_CHANGE: u8 = 0xC0;
    /// Bit 5: Seek End.
    pub const SE: u8 = 0x20;
    /// Bit 4: Equipment Check (Track 00 not found within 77 steps).
    pub const EC: u8 = 0x10;
    /// Bit 3: Not Ready.
    pub const NR: u8 = 0x08;
    /// Bit 2: Head address at interrupt.
    pub const HD: u8 = 0x04;
}

/// Status Register 1 (`ST1`) bitmasks.
pub mod st1 {
    /// Bit 7: End of Cylinder (reached beyond EOT without Terminal Count).
    pub const EN: u8 = 0x80;
    /// Bit 5: Data Error (CRC error).
    pub const DE: u8 = 0x20;
    /// Bit 4: Overrun / Underrun.
    pub const OR: u8 = 0x10;
    /// Bit 2: No Data (sector not found).
    pub const ND: u8 = 0x04;
    /// Bit 1: Not Writable (write-protected disk).
    pub const NW: u8 = 0x02;
    /// Bit 0: Missing Address Mark.
    pub const MA: u8 = 0x01;
}

/// Status Register 2 (`ST2`) bitmasks.
pub mod st2 {
    /// Bit 6: Control Mark (deleted mark during Read Data or normal mark during Read Deleted).
    pub const CM: u8 = 0x40;
    /// Bit 5: Data Error in Data field.
    pub const DD: u8 = 0x20;
    /// Bit 4: Wrong Cylinder.
    pub const WC: u8 = 0x10;
    /// Bit 1: Bad Cylinder.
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

/// Memory-mapped MSX register layout for TC8566AF.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tc8566BusLayout {
    /// Panasonic MSX2+ / turboR layout (`$7FF2..=$7FF5`):
    /// - `$7FF2`: CR0 / DOR (W)
    /// - `$7FF3`: CR1 (W)
    /// - `$7FF4`: MSR (R)
    /// - `$7FF5`: Data FIFO (R/W)
    #[default]
    Msx7FF2,
    /// Alternate MSX layout (`$7FF8..=$7FFB`) with offsets 0..3 = CR0, CR1, MSR, Data.
    Msx7FF8,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Tc8566Phase {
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
enum ExecKind {
    ReadData { deleted_cmd: bool },
    WriteData { deleted_cmd: bool },
    ReadId,
    FormatTrack,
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
    format_sc: u8,
    format_filler: u8,
    format_id_buf: [u8; 4],
    format_id_pos: u8,
    format_sector_idx: u8,
    waiting_spinup: bool,
    rqm: bool,
    tc_latched: bool,
    stop_after_sector: bool,
    finishing_eot: bool,
    byte_timer: u32,
    overrun_timer: u32,
    st0: u8,
    st1: u8,
    st2: u8,
}

impl ExecState {
    #[inline]
    const fn is_read(&self) -> bool {
        matches!(self.kind, ExecKind::ReadData { .. })
    }
}

/// Complete deterministic SaveState snapshot for [`Tc8566`] (excludes disk image bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tc8566Snapshot {
    pub bus_layout: Tc8566BusLayout,
    pub clock_hz: u32,
    pub dor: u8,
    pub cr1: u8,
    pub in_reset: bool,
    pub srt: u8,
    pub hut: u8,
    pub hlt: u8,
    pub non_dma: bool,
    pub pcn: [u8; MAX_UNITS],
    pub drive_busy: u8,
    seek_ops: [Option<SeekOp>; MAX_UNITS],
    pub int_queue: Vec<(u8, u8)>,
    pub irq: bool,
    pub motor_states: [MotorState; MAX_DRIVES],
    pub motor_spinup_cycles: u32,
    pub rotational_sector: u8,
    pub index_cycle_counter: u32,
    phase: Tc8566Phase,
    pub cmd_buf: [u8; 9],
    pub cmd_len: u8,
    pub cmd_expected: u8,
    pub res_buf: [u8; 7],
    pub res_pos: u8,
    pub res_len: u8,
    exec: Option<ExecState>,
    pub transfer_buf: Vec<u8>,
    pub transfer_pos: usize,
    pub transfer_len: usize,
    pub drives: [DriveSnapshot; MAX_DRIVES],
}

/// Clean-room Toshiba TC8566AF (NEC uPD765A-compatible) Floppy Disk Controller.
pub struct Tc8566 {
    bus_layout: Tc8566BusLayout,
    clock_hz: u32,
    dor: u8,
    cr1: u8,
    in_reset: bool,
    srt: u8,
    hut: u8,
    hlt: u8,
    non_dma: bool,
    pcn: [u8; MAX_UNITS],
    drive_busy: u8,
    seek_ops: [Option<SeekOp>; MAX_UNITS],
    /// Fixed-size FIFO of up to 4 pending `(ST0, PCN)` interrupts (zero heap allocation).
    int_queue: [(u8, u8); MAX_UNITS],
    int_queue_len: u8,
    irq: bool,
    motor_states: [MotorState; MAX_DRIVES],
    motor_spinup_cycles: u32,
    rotational_sector: u8,
    index_cycle_counter: u32,
    phase: Tc8566Phase,
    cmd_buf: [u8; 9],
    cmd_len: u8,
    cmd_expected: u8,
    res_buf: [u8; 7],
    res_pos: u8,
    res_len: u8,
    exec: Option<ExecState>,
    transfer_buf: [u8; MAX_SECTOR_SIZE],
    transfer_pos: usize,
    transfer_len: usize,
    drives: FloppyDriveSet,
}

impl Default for Tc8566 {
    fn default() -> Self {
        Self::new()
    }
}

impl Tc8566 {
    /// Creates a new TC8566AF controller using the standard MSX2+/turboR `$7FF2..=$7FF5` layout.
    pub fn new() -> Self {
        Self::with_layout(Tc8566BusLayout::Msx7FF2, DEFAULT_CLOCK_HZ)
    }

    /// Creates a new TC8566AF controller with an explicit MSX bus layout and clock frequency.
    pub fn with_layout(bus_layout: Tc8566BusLayout, clock_hz: u32) -> Self {
        let clk = clock_hz.max(100_000);
        Self {
            bus_layout,
            clock_hz: clk,
            dor: dor::NOT_RESET,
            cr1: 0,
            in_reset: false,
            srt: 0x0D, // 3 ms default step rate (16 - 13 = 3 ms)
            hut: 0x0F,
            hlt: 0x01,
            non_dma: true, // MSX operates TC8566AF in Non-DMA PIO mode by default
            pcn: [0; MAX_UNITS],
            drive_busy: 0,
            seek_ops: [None; MAX_UNITS],
            int_queue: [(0, 0); MAX_UNITS],
            int_queue_len: 0,
            irq: false,
            motor_states: [MotorState::Off; MAX_DRIVES],
            motor_spinup_cycles: ms_to_cycles(clk, 5),
            rotational_sector: 1,
            index_cycle_counter: 0,
            phase: Tc8566Phase::Idle,
            cmd_buf: [0; 9],
            cmd_len: 0,
            cmd_expected: 0,
            res_buf: [0; 7],
            res_pos: 0,
            res_len: 0,
            exec: None,
            transfer_buf: [0; MAX_SECTOR_SIZE],
            transfer_pos: 0,
            transfer_len: 0,
            drives: FloppyDriveSet::new(),
        }
    }

    /// Performs a cold controller reset while preserving mounted disks.
    pub fn reset(&mut self) {
        self.dor = dor::NOT_RESET;
        self.cr1 = 0;
        self.in_reset = false;
        self.srt = 0x0D;
        self.hut = 0x0F;
        self.hlt = 0x01;
        self.non_dma = true;
        self.pcn = [0; MAX_UNITS];
        self.drive_busy = 0;
        self.seek_ops = [None; MAX_UNITS];
        self.int_queue = [(0, 0); MAX_UNITS];
        self.int_queue_len = 0;
        self.irq = false;
        self.motor_states = [MotorState::Off; MAX_DRIVES];
        self.rotational_sector = 1;
        self.index_cycle_counter = 0;
        self.phase = Tc8566Phase::Idle;
        self.cmd_len = 0;
        self.cmd_expected = 0;
        self.res_pos = 0;
        self.res_len = 0;
        self.exec = None;
        self.transfer_pos = 0;
        self.transfer_len = 0;
    }

    /// Returns the configured MSX memory-mapped bus layout.
    #[inline]
    pub const fn bus_layout(&self) -> Tc8566BusLayout {
        self.bus_layout
    }

    /// Configures per-drive motor spin-up duration in CPU cycles.
    #[inline]
    pub fn set_motor_spinup_cycles(&mut self, cycles: u32) {
        self.motor_spinup_cycles = cycles;
    }

    /// Returns the current value of Control Register 0 / Digital Output Register (`DOR`).
    #[inline]
    pub const fn dor(&self) -> u8 {
        self.dor
    }

    /// Returns the current value of Control Register 1 (`CR1`).
    #[inline]
    pub const fn cr1(&self) -> u8 {
        self.cr1
    }

    /// Returns `true` when the TC8566AF interrupt line is asserted.
    #[inline]
    pub const fn irq(&self) -> bool {
        self.irq
    }

    /// Returns the current motor state for `drive` (`0` = Drive A, `1` = Drive B).
    #[inline]
    pub fn motor_state(&self, drive: usize) -> Option<MotorState> {
        self.motor_states.get(drive).copied()
    }

    /// Returns the FDC's Present Cylinder Number (`PCN`) for logical unit `0..=3`.
    #[inline]
    pub fn pcn(&self, unit: usize) -> Option<u8> {
        self.pcn.get(unit).copied()
    }

    /// Returns the physical drive head track for `drive` (`0` = A, `1` = B).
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
        self.drives.mount(drive, storage)
    }

    /// Mounts a raw `.dsk` image with explicit [`DiskGeometry`] into `drive`.
    pub fn mount_disk_with_geometry(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
        geometry: DiskGeometry,
    ) -> Result<(), DiskError> {
        self.drives.mount_with_geometry(drive, storage, geometry)
    }

    /// Ejects the disk from `drive` (flushing pending writes first) and returns its storage.
    pub fn eject_disk(&mut self, drive: usize) -> Option<Box<dyn BlockStorage>> {
        self.drives.eject(drive)
    }

    /// Returns `true` if a disk is mounted in `drive`.
    #[inline]
    pub fn is_disk_mounted(&self, drive: usize) -> bool {
        self.drives.get(drive).is_some_and(|d| d.is_mounted())
    }

    /// Returns the detected geometry of `drive`, if mounted.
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

    /// Flushes all modified sectors across all drives back to [`BlockStorage`].
    pub fn flush(&mut self) -> Result<(), DiskError> {
        self.drives.flush_all()
    }

    /// Flushes modified sectors for a single drive back to [`BlockStorage`].
    pub fn flush_drive(&mut self, drive: usize) -> Result<(), DiskError> {
        self.drives.flush_drive(drive)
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

    /// Writes Control Register 0 / Digital Output Register (`DOR`).
    pub fn write_dor(&mut self, val: u8) {
        let was_reset = self.in_reset;
        self.dor = val;

        // Update Drive A (bit 4) and Drive B (bit 5) spindle motors.
        for drv in 0..MAX_DRIVES {
            let on = (val & (dor::MOTOR_0 << drv)) != 0;
            if on {
                if matches!(self.motor_states[drv], MotorState::Off) {
                    if self.motor_spinup_cycles == 0 {
                        self.motor_states[drv] = MotorState::Running(0);
                    } else {
                        self.motor_states[drv] = MotorState::SpinningUp(self.motor_spinup_cycles);
                    }
                }
            } else {
                self.motor_states[drv] = MotorState::Off;
            }
        }

        let now_reset = (val & dor::NOT_RESET) == 0;
        if now_reset {
            self.in_reset = true;
            self.phase = Tc8566Phase::Idle;
            self.exec = None;
            self.drive_busy = 0;
            self.seek_ops = [None; MAX_UNITS];
            self.cmd_len = 0;
            self.cmd_expected = 0;
            self.res_pos = 0;
            self.res_len = 0;
            self.int_queue_len = 0;
            self.irq = false;
        } else if was_reset {
            // 0 -> 1 on /RESET: release controller and queue 4 drive polling interrupts.
            self.in_reset = false;
            self.pcn = [0; MAX_UNITS];
            self.int_queue_len = 0;
            for u in 0..MAX_UNITS {
                self.push_interrupt(st0::IC_READY_CHANGE | (u as u8), 0);
            }
            self.irq = true;
        }
    }

    /// Writes Control Register 1 (`CR1`). Bit 0 triggers software Terminal Count (`TC`).
    pub fn write_cr1(&mut self, val: u8) {
        let prev_tc = (self.cr1 & cr1::TC) != 0;
        self.cr1 = val;
        if (val & cr1::TC) != 0 && !prev_tc {
            self.pulse_tc();
        }
    }

    /// Asserts Terminal Count (`TC`) to cleanly terminate an active Execution Phase transfer.
    pub fn pulse_tc(&mut self) {
        if self.phase != Tc8566Phase::Execution {
            return;
        }
        let Some(mut ex) = self.exec else {
            return;
        };

        match ex.kind {
            ExecKind::ReadData { .. } | ExecKind::WriteData { .. } => {
                // If waiting between sectors or in the post-EOT CRC window (pos == 0 and !rqm),
                // terminate cleanly right away with Normal status.
                if self.transfer_pos == 0 && !ex.rqm && !ex.waiting_spinup {
                    ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
                    if ex.finishing_eot {
                        self.advance_sector_address(&mut ex);
                    }
                    self.enter_result_from_exec(ex);
                } else {
                    // Latch TC so the current byte/sector finishes cleanly (or completes on next tick).
                    ex.tc_latched = true;
                    self.exec = Some(ex);
                }
            }
            ExecKind::FormatTrack => {
                ex.st0 = (ex.head << 2) | ex.unit;
                self.enter_result_from_exec(ex);
            }
            ExecKind::ReadId => {}
        }
    }

    /// Reads the Main Status Register (`MSR`).
    pub fn read_msr(&self) -> u8 {
        if self.in_reset {
            return 0x00;
        }
        let mut val = self.drive_busy & 0x0F;
        match self.phase {
            Tc8566Phase::Idle => {
                val |= msr::RQM;
            }
            Tc8566Phase::Command => {
                val |= msr::RQM | msr::CB;
            }
            Tc8566Phase::Execution => {
                val |= msr::CB;
                if self.non_dma {
                    val |= msr::EXM;
                }
                if let Some(ex) = self.exec {
                    if ex.is_read() {
                        val |= msr::DIO;
                    }
                    if ex.rqm {
                        val |= msr::RQM;
                    }
                }
            }
            Tc8566Phase::Result => {
                val |= msr::RQM | msr::DIO | msr::CB;
            }
        }
        val
    }

    /// Reads one byte from the TC8566AF Data FIFO (Execution read or Result phase).
    pub fn read_data(&mut self) -> u8 {
        if self.in_reset {
            return 0xFF;
        }
        match self.phase {
            Tc8566Phase::Result => {
                let idx = usize::from(self.res_pos);
                let byte = if idx < usize::from(self.res_len) {
                    self.res_buf[idx]
                } else {
                    0xFF
                };
                self.res_pos += 1;
                if self.res_pos >= self.res_len {
                    self.phase = Tc8566Phase::Idle;
                    self.res_pos = 0;
                    self.res_len = 0;
                    if self.int_queue_len == 0 {
                        self.irq = false;
                    }
                }
                byte
            }
            Tc8566Phase::Execution => {
                let Some(mut ex) = self.exec else {
                    return 0xFF;
                };
                if !ex.is_read() || !ex.rqm {
                    return 0xFF;
                }
                let byte = if self.transfer_pos < self.transfer_len {
                    self.transfer_buf[self.transfer_pos]
                } else {
                    0xFF
                };
                ex.rqm = false;
                ex.overrun_timer = self.overrun_cycles();
                self.transfer_pos += 1;

                if self.transfer_pos >= self.transfer_len {
                    self.transfer_pos = 0;
                    self.on_read_sector_complete(ex);
                } else {
                    ex.byte_timer = self.byte_cycles();
                    self.exec = Some(ex);
                }
                byte
            }
            _ => 0xFF,
        }
    }

    /// Writes one byte to the TC8566AF Data FIFO (Command phase or Execution write/format).
    pub fn write_data(&mut self, val: u8) {
        if self.in_reset {
            return;
        }
        match self.phase {
            Tc8566Phase::Idle => {
                self.cmd_buf[0] = val;
                self.cmd_len = 1;
                self.cmd_expected = Self::command_length(val);
                if self.cmd_expected == 1 {
                    self.execute_command();
                } else {
                    self.phase = Tc8566Phase::Command;
                }
            }
            Tc8566Phase::Command => {
                let idx = usize::from(self.cmd_len);
                if idx < self.cmd_buf.len() {
                    self.cmd_buf[idx] = val;
                    self.cmd_len += 1;
                }
                if self.cmd_len >= self.cmd_expected {
                    self.execute_command();
                }
            }
            Tc8566Phase::Execution => {
                let Some(mut ex) = self.exec else {
                    return;
                };
                if ex.is_read() || !ex.rqm {
                    return;
                }
                ex.rqm = false;
                ex.overrun_timer = self.overrun_cycles();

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
                        } else {
                            ex.byte_timer = self.byte_cycles();
                            self.exec = Some(ex);
                        }
                    }
                    ExecKind::FormatTrack => {
                        let id_pos = usize::from(ex.format_id_pos);
                        ex.format_id_buf[id_pos] = val;
                        ex.format_id_pos += 1;
                        if ex.format_id_pos >= 4 {
                            ex.format_id_pos = 0;
                            ex.c = ex.format_id_buf[0];
                            ex.h = ex.format_id_buf[1];
                            ex.r = ex.format_id_buf[2];
                            ex.n = ex.format_id_buf[3];
                            self.commit_format_sector(&mut ex);
                            ex.format_sector_idx += 1;
                            if ex.format_sector_idx >= ex.format_sc || ex.tc_latched {
                                ex.st0 = (ex.head << 2) | ex.unit;
                                self.enter_result_from_exec(ex);
                                return;
                            }
                        }
                        ex.byte_timer = self.byte_cycles();
                        self.exec = Some(ex);
                    }
                    _ => {}
                }
            }
            Tc8566Phase::Result => {}
        }
    }

    // ---- MSX Memory-Mapped Bus API ----

    /// Reads a TC8566AF register by 0-based port offset (`0`=CR0, `1`=CR1, `2`=MSR, `3`=DATA).
    #[inline]
    pub fn read_port(&mut self, offset: u8) -> u8 {
        match offset & 0x03 {
            2 => self.read_msr(),
            3 => self.read_data(),
            _ => 0xFF,
        }
    }

    /// Writes a TC8566AF register by 0-based port offset (`0`=CR0/DOR, `1`=CR1, `3`=DATA).
    #[inline]
    pub fn write_port(&mut self, offset: u8, val: u8) {
        match offset & 0x03 {
            0 => self.write_dor(val),
            1 => self.write_cr1(val),
            3 => self.write_data(val),
            _ => {}
        }
    }

    /// Reads from the MSX memory-mapped TC8566AF registers (`$7FF2..=$7FF5` or `$7FF8..=$7FFB`).
    pub fn read_mem(&mut self, addr: u16) -> u8 {
        let base = match self.bus_layout {
            Tc8566BusLayout::Msx7FF2 => 0x7FF2,
            Tc8566BusLayout::Msx7FF8 => 0x7FF8,
        };
        let offset = (addr.wrapping_sub(base) & 0x03) as u8;
        self.read_port(offset)
    }

    /// Writes to the MSX memory-mapped TC8566AF registers (`$7FF2..=$7FF5` or `$7FF8..=$7FFB`).
    pub fn write_mem(&mut self, addr: u16, val: u8) {
        let base = match self.bus_layout {
            Tc8566BusLayout::Msx7FF2 => 0x7FF2,
            Tc8566BusLayout::Msx7FF8 => 0x7FF8,
        };
        let offset = (addr.wrapping_sub(base) & 0x03) as u8;
        self.write_port(offset, val);
    }

    // ---- Clock Stepping ----

    /// Advances internal motor, seek, and data transfer timers by `micros` microseconds.
    pub fn step_us(&mut self, micros: u32) {
        let cycles = ((u64::from(self.clock_hz) * u64::from(micros)) / 1_000_000) as u32;
        self.step_cycles(cycles.max(1));
    }

    /// Advances internal motor, seek, and data transfer timers by `cycles` CPU cycles.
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
            if op.timer > 0 {
                step = step.min(op.timer);
            } else {
                step = step.min(1);
            }
        }
        if self.phase == Tc8566Phase::Execution {
            if let Some(ex) = self.exec {
                if ex.waiting_spinup {
                    let u = usize::from(ex.unit);
                    if u >= MAX_DRIVES || !matches!(self.motor_states[u], MotorState::SpinningUp(_))
                    {
                        step = step.min(1);
                    }
                } else if ex.rqm {
                    if ex.overrun_timer > 0 {
                        step = step.min(ex.overrun_timer);
                    } else {
                        step = step.min(1);
                    }
                } else if ex.byte_timer > 0 {
                    step = step.min(ex.byte_timer);
                } else {
                    step = step.min(1);
                }
            }
        }
        step.max(1).min(max_cycles)
    }

    fn advance_timers(&mut self, delta: u32) {
        // 1. Motor spin-up per drive.
        for state in &mut self.motor_states {
            if let MotorState::SpinningUp(rem) = *state {
                if delta >= rem {
                    *state = MotorState::Running(0);
                } else {
                    *state = MotorState::SpinningUp(rem - delta);
                }
            }
        }

        // 2. Rotation counter.
        let rev = (self.clock_hz / 5).max(10);
        self.index_cycle_counter = (self.index_cycle_counter + delta) % rev;

        if self.in_reset {
            return;
        }

        // 3. Asynchronous Seek / Recalibrate operations across all 4 logical units.
        for unit in 0..MAX_UNITS {
            self.step_seek_unit(unit, delta);
        }

        // 4. Execution Phase byte pacing & overrun tracking.
        if self.phase == Tc8566Phase::Execution {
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

        // Physical drive check (only units 0..2 exist physically).
        if unit >= MAX_DRIVES {
            self.seek_ops[unit] = None;
            self.drive_busy &= !(1 << unit);
            let status0 = st0::IC_ABNORMAL
                | st0::SE
                | st0::NR
                | (if op.recalibrate { st0::EC } else { 0 })
                | ((op.head & 1) << 2)
                | (unit as u8);
            self.push_interrupt(status0, self.pcn[unit]);
            self.irq = true;
            return;
        }

        let step_cycles = self.step_rate_cycles();
        if op.recalibrate {
            let at_t0 = self.drives.get(unit).is_some_and(|d| d.at_track0());
            if at_t0 {
                self.pcn[unit] = 0;
                self.seek_ops[unit] = None;
                self.drive_busy &= !(1 << unit);
                let status0 = st0::IC_NORMAL | st0::SE | (unit as u8);
                self.push_interrupt(status0, 0);
                self.irq = true;
                return;
            }
            if op.steps_remaining == 0 {
                // Failed to find Track 00 within 77 steps -> Equipment Check (EC).
                self.pcn[unit] = 0;
                self.seek_ops[unit] = None;
                self.drive_busy &= !(1 << unit);
                let status0 = st0::IC_ABNORMAL | st0::SE | st0::EC | (unit as u8);
                self.push_interrupt(status0, 0);
                self.irq = true;
                return;
            }
            if let Some(drv) = self.drives.get_mut(unit) {
                drv.step_head(false);
            }
            op.steps_remaining -= 1;
            let now_t0 = self.drives.get(unit).is_some_and(|d| d.at_track0());
            if now_t0 {
                self.pcn[unit] = 0;
                self.seek_ops[unit] = None;
                self.drive_busy &= !(1 << unit);
                let status0 = st0::IC_NORMAL | st0::SE | (unit as u8);
                self.push_interrupt(status0, 0);
                self.irq = true;
            } else {
                op.timer = step_cycles;
                self.seek_ops[unit] = Some(op);
            }
        } else {
            // Seek toward target_track.
            if self.pcn[unit] == op.target_track {
                self.seek_ops[unit] = None;
                self.drive_busy &= !(1 << unit);
                let status0 = st0::IC_NORMAL | st0::SE | ((op.head & 1) << 2) | (unit as u8);
                self.push_interrupt(status0, self.pcn[unit]);
                self.irq = true;
                return;
            }
            let inward = op.target_track > self.pcn[unit];
            if inward {
                self.pcn[unit] = self.pcn[unit].saturating_add(1);
                if let Some(drv) = self.drives.get_mut(unit) {
                    drv.step_head(true);
                }
            } else {
                self.pcn[unit] = self.pcn[unit].saturating_sub(1);
                if let Some(drv) = self.drives.get_mut(unit) {
                    drv.step_head(false);
                }
            }
            if self.pcn[unit] == op.target_track {
                self.seek_ops[unit] = None;
                self.drive_busy &= !(1 << unit);
                let status0 = st0::IC_NORMAL | st0::SE | ((op.head & 1) << 2) | (unit as u8);
                self.push_interrupt(status0, self.pcn[unit]);
                self.irq = true;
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

        // Wait for motor spin-up if still spinning up.
        if ex.waiting_spinup {
            let unit = usize::from(ex.unit);
            if unit < MAX_DRIVES && matches!(self.motor_states[unit], MotorState::SpinningUp(_)) {
                return;
            }
            ex.waiting_spinup = false;
            self.start_exec_after_spinup(ex);
            return;
        }

        if ex.rqm {
            if delta >= ex.overrun_timer {
                if ex.tc_latched {
                    // TC was asserted mid-sector and host stopped transferring bytes:
                    // finish cleanly (zero-padding remaining bytes on write).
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
                    // CPU failed to read/write Data register before overrun timeout.
                    ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                    ex.st1 |= st1::OR;
                    self.enter_result_from_exec(ex);
                }
            } else {
                ex.overrun_timer -= delta;
                self.exec = Some(ex);
            }
        } else if delta >= ex.byte_timer {
            if ex.finishing_eot {
                // Post-EOT CRC window elapsed without TC -> End of Cylinder (EN).
                ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                ex.st1 |= st1::EN;
                self.advance_sector_address(&mut ex);
                self.enter_result_from_exec(ex);
                return;
            }
            // Next byte ready for transfer.
            if self.transfer_pos == 0 {
                match ex.kind {
                    ExecKind::ReadData { deleted_cmd } => {
                        self.prepare_next_read_sector(ex, deleted_cmd);
                        return;
                    }
                    ExecKind::WriteData { .. } => {
                        if !self.validate_sector_for_exec(&mut ex) {
                            self.enter_result_from_exec(ex);
                            return;
                        }
                    }
                    ExecKind::FormatTrack | ExecKind::ReadId => {}
                }
            }
            ex.rqm = true;
            ex.overrun_timer = self.overrun_cycles();
            self.exec = Some(ex);
        } else {
            ex.byte_timer -= delta;
            self.exec = Some(ex);
        }
    }

    // ---- Command Decoding & Dispatch ----

    const fn command_length(cmd: u8) -> u8 {
        match cmd & 0x1F {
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
            _ => 1,    // Invalid Command
        }
    }

    fn execute_command(&mut self) {
        let cmd = self.cmd_buf[0];
        let opcode = cmd & 0x1F;
        self.cmd_len = 0;
        self.cmd_expected = 0;

        match opcode {
            0x03 => self.cmd_specify(),
            0x04 => self.cmd_sense_drive_status(),
            0x05 => self.cmd_read_write_data(ExecKind::WriteData { deleted_cmd: false }),
            0x06 => self.cmd_read_write_data(ExecKind::ReadData { deleted_cmd: false }),
            0x07 => self.cmd_recalibrate(),
            0x08 => self.cmd_sense_interrupt_status(),
            0x09 => self.cmd_read_write_data(ExecKind::WriteData { deleted_cmd: true }),
            0x0A => self.cmd_read_id(),
            0x0C => self.cmd_read_write_data(ExecKind::ReadData { deleted_cmd: true }),
            0x0D => self.cmd_format_track(),
            0x0F => self.cmd_seek(),
            _ => {
                // Invalid command: 1-byte result [0x80], no IRQ.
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
        self.phase = Tc8566Phase::Idle;
    }

    fn cmd_sense_drive_status(&mut self) {
        let b1 = self.cmd_buf[1];
        let unit = b1 & 0x03;
        let head = (b1 >> 2) & 0x01;
        let mut s3 = (head << 2) | unit;

        if usize::from(unit) < MAX_DRIVES {
            let u = usize::from(unit);
            if let Some(drv) = self.drives.get(u) {
                if drv.at_track0() {
                    s3 |= st3::T0;
                }
                if drv.is_write_protected() {
                    s3 |= st3::WP;
                }
                if self.is_drive_ready(u) {
                    s3 |= st3::RY;
                }
                if drv.geometry().is_some_and(|g| g.sides >= 2) {
                    s3 |= st3::TS;
                }
            }
        }
        self.enter_result(&[s3], false);
    }

    fn cmd_sense_interrupt_status(&mut self) {
        if let Some((s0, pcn)) = self.pop_interrupt() {
            if self.int_queue_len == 0 {
                self.irq = false;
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
            timer: self.step_rate_cycles(),
        });
        self.phase = Tc8566Phase::Idle;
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
            timer: self.step_rate_cycles(),
        });
        self.phase = Tc8566Phase::Idle;
    }

    fn cmd_read_id(&mut self) {
        let cmd = self.cmd_buf[0];
        let b1 = self.cmd_buf[1];
        let unit = b1 & 0x03;
        let head = (b1 >> 2) & 0x01;

        let mut ex = ExecState {
            kind: ExecKind::ReadId,
            mt: false,
            mf: (cmd & 0x40) != 0,
            sk: false,
            unit,
            head,
            c: 0,
            h: head,
            r: 0,
            n: 0,
            eot: 0,
            gpl: 0,
            dtl: 0,
            format_sc: 0,
            format_filler: 0,
            format_id_buf: [0; 4],
            format_id_pos: 0,
            format_sector_idx: 0,
            waiting_spinup: false,
            rqm: false,
            tc_latched: false,
            stop_after_sector: false,
            finishing_eot: false,
            byte_timer: 0,
            overrun_timer: 0,
            st0: (head << 2) | unit,
            st1: 0,
            st2: 0,
        };

        let u = usize::from(unit);
        if u >= MAX_DRIVES
            || !self.is_disk_mounted(u)
            || matches!(self.motor_states[u], MotorState::Off)
        {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (head << 2) | unit;
            self.enter_result_from_exec(ex);
            return;
        }

        if matches!(self.motor_states[u], MotorState::SpinningUp(_)) {
            ex.waiting_spinup = true;
            self.exec = Some(ex);
            self.phase = Tc8566Phase::Execution;
            return;
        }

        self.finish_read_id(ex);
    }

    fn finish_read_id(&mut self, mut ex: ExecState) {
        let u = usize::from(ex.unit);
        let Some(drv) = self.drives.get(u) else {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
            self.enter_result_from_exec(ex);
            return;
        };
        let Some(geom) = drv.geometry() else {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
            self.enter_result_from_exec(ex);
            return;
        };
        let track = drv.current_track();
        if track >= geom.tracks || ex.head >= geom.sides {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 = st1::MA;
            self.enter_result_from_exec(ex);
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
        ex.c = track;
        ex.h = ex.head;
        ex.r = sec;
        ex.n = geom.sector_size_code();
        ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
        self.enter_result_from_exec(ex);
    }

    fn cmd_read_write_data(&mut self, kind: ExecKind) {
        let cmd = self.cmd_buf[0];
        let b1 = self.cmd_buf[1];
        let unit = b1 & 0x03;
        let head = (b1 >> 2) & 0x01;

        let mut ex = ExecState {
            kind,
            mt: (cmd & 0x80) != 0,
            mf: (cmd & 0x40) != 0,
            sk: (cmd & 0x20) != 0,
            unit,
            head,
            c: self.cmd_buf[2],
            h: self.cmd_buf[3],
            r: self.cmd_buf[4],
            n: self.cmd_buf[5],
            eot: self.cmd_buf[6],
            gpl: self.cmd_buf[7],
            dtl: self.cmd_buf[8],
            format_sc: 0,
            format_filler: 0,
            format_id_buf: [0; 4],
            format_id_pos: 0,
            format_sector_idx: 0,
            waiting_spinup: false,
            rqm: false,
            tc_latched: false,
            stop_after_sector: false,
            finishing_eot: false,
            byte_timer: self.byte_cycles(),
            overrun_timer: self.overrun_cycles(),
            st0: (head << 2) | unit,
            st1: 0,
            st2: 0,
        };

        let u = usize::from(unit);
        if u >= MAX_DRIVES
            || !self.is_disk_mounted(u)
            || matches!(self.motor_states[u], MotorState::Off)
        {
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

        if matches!(self.motor_states[u], MotorState::SpinningUp(_)) {
            ex.waiting_spinup = true;
            self.exec = Some(ex);
            self.phase = Tc8566Phase::Execution;
            return;
        }

        self.start_exec_after_spinup(ex);
    }

    fn cmd_format_track(&mut self) {
        let cmd = self.cmd_buf[0];
        let b1 = self.cmd_buf[1];
        let unit = b1 & 0x03;
        let head = (b1 >> 2) & 0x01;
        let n = self.cmd_buf[2];
        let sc = self.cmd_buf[3];
        let gpl = self.cmd_buf[4];
        let filler = self.cmd_buf[5];

        let mut ex = ExecState {
            kind: ExecKind::FormatTrack,
            mt: false,
            mf: (cmd & 0x40) != 0,
            sk: false,
            unit,
            head,
            c: self.pcn[usize::from(unit)],
            h: head,
            r: 1,
            n,
            eot: sc,
            gpl,
            dtl: 0,
            format_sc: sc,
            format_filler: filler,
            format_id_buf: [0; 4],
            format_id_pos: 0,
            format_sector_idx: 0,
            waiting_spinup: false,
            rqm: false,
            tc_latched: false,
            stop_after_sector: false,
            finishing_eot: false,
            byte_timer: self.byte_cycles(),
            overrun_timer: self.overrun_cycles(),
            st0: (head << 2) | unit,
            st1: 0,
            st2: 0,
        };

        let u = usize::from(unit);
        if u >= MAX_DRIVES
            || !self.is_disk_mounted(u)
            || matches!(self.motor_states[u], MotorState::Off)
        {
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
            self.phase = Tc8566Phase::Execution;
            return;
        }

        self.start_exec_after_spinup(ex);
    }

    fn start_exec_after_spinup(&mut self, mut ex: ExecState) {
        self.transfer_pos = 0;
        self.transfer_len = 0;
        match ex.kind {
            ExecKind::ReadId => self.finish_read_id(ex),
            ExecKind::ReadData { deleted_cmd } => {
                self.prepare_next_read_sector(ex, deleted_cmd);
            }
            ExecKind::WriteData { .. } => {
                if !self.validate_sector_for_exec(&mut ex) {
                    self.enter_result_from_exec(ex);
                    return;
                }
                ex.rqm = true;
                ex.overrun_timer = self.overrun_cycles();
                self.exec = Some(ex);
                self.phase = Tc8566Phase::Execution;
            }
            ExecKind::FormatTrack => {
                ex.rqm = true;
                ex.overrun_timer = self.overrun_cycles();
                self.exec = Some(ex);
                self.phase = Tc8566Phase::Execution;
            }
        }
    }

    fn validate_sector_for_exec(&mut self, ex: &mut ExecState) -> bool {
        let u = usize::from(ex.unit);
        if !self.is_drive_ready(u) {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
            return false;
        }
        let Some(drv) = self.drives.get(u) else {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
            return false;
        };
        let Some(geom) = drv.geometry() else {
            ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
            return false;
        };
        if drv.current_track() != ex.c {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 |= st1::ND;
            ex.st2 |= st2::WC;
            return false;
        }
        if ex.h != ex.head || ex.head >= geom.sides {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 |= st1::ND;
            return false;
        }
        if ex.n != geom.sector_size_code() {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 |= st1::ND;
            return false;
        }
        if geom.chs_to_offset(ex.c, ex.h, ex.r).is_none() {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 |= st1::ND;
            return false;
        }
        self.transfer_len = usize::from(geom.sector_size);
        true
    }

    fn prepare_next_read_sector(&mut self, mut ex: ExecState, deleted_cmd: bool) {
        loop {
            if !self.validate_sector_for_exec(&mut ex) {
                self.enter_result_from_exec(ex);
                return;
            }
            let u = usize::from(ex.unit);
            let Some(drv) = self.drives.get_mut(u) else {
                ex.st0 = st0::IC_ABNORMAL | st0::NR | (ex.head << 2) | ex.unit;
                self.enter_result_from_exec(ex);
                return;
            };
            let is_deleted = drv.is_sector_deleted(ex.c, ex.h, ex.r);
            let mark_mismatch = is_deleted != deleted_cmd;

            if mark_mismatch && ex.sk {
                // Skip mismatched DAM when SK = 1.
                ex.st2 |= st2::CM;
                if !self.try_advance_or_finish_skip(&mut ex) {
                    self.enter_result_from_exec(ex);
                    return;
                }
                continue;
            }

            if drv
                .read_sector(ex.c, ex.h, ex.r, &mut self.transfer_buf)
                .is_none()
            {
                ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
                ex.st1 |= st1::ND;
                self.enter_result_from_exec(ex);
                return;
            }

            if mark_mismatch {
                // Per uPD765A spec: when SK=0 and mark mismatches, read this sector, set CM, and stop.
                ex.st2 |= st2::CM;
                ex.stop_after_sector = true;
            }

            self.transfer_pos = 0;
            ex.rqm = true;
            ex.overrun_timer = self.overrun_cycles();
            self.exec = Some(ex);
            self.phase = Tc8566Phase::Execution;
            return;
        }
    }

    fn try_advance_or_finish_skip(&self, ex: &mut ExecState) -> bool {
        if ex.r < ex.eot {
            ex.r = ex.r.wrapping_add(1);
            true
        } else if ex.mt && ex.h == 0 {
            ex.h = 1;
            ex.head = 1;
            ex.r = 1;
            true
        } else {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            ex.st1 |= st1::EN | st1::ND;
            false
        }
    }

    fn on_read_sector_complete(&mut self, mut ex: ExecState) {
        if ex.stop_after_sector {
            ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
            self.enter_result_from_exec(ex);
            return;
        }
        if ex.tc_latched {
            ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
            self.advance_sector_address(&mut ex);
            self.enter_result_from_exec(ex);
            return;
        }

        if ex.r < ex.eot {
            ex.r = ex.r.wrapping_add(1);
            ex.byte_timer = self.byte_cycles();
            self.exec = Some(ex);
        } else if ex.mt && ex.h == 0 {
            ex.h = 1;
            ex.head = 1;
            ex.r = 1;
            ex.byte_timer = self.byte_cycles();
            self.exec = Some(ex);
        } else {
            // Reached end of EOT without TC yet -> enter post-EOT CRC window so host can pulse TC.
            ex.finishing_eot = true;
            ex.byte_timer = self.byte_cycles();
            self.exec = Some(ex);
        }
    }

    fn on_write_sector_complete(&mut self, mut ex: ExecState) {
        if ex.st1 != 0 {
            ex.st0 = st0::IC_ABNORMAL | (ex.head << 2) | ex.unit;
            self.enter_result_from_exec(ex);
            return;
        }
        if ex.tc_latched {
            ex.st0 = st0::IC_NORMAL | (ex.head << 2) | ex.unit;
            self.advance_sector_address(&mut ex);
            self.enter_result_from_exec(ex);
            return;
        }
        if ex.r < ex.eot {
            ex.r = ex.r.wrapping_add(1);
            ex.byte_timer = self.byte_cycles();
            self.exec = Some(ex);
        } else if ex.mt && ex.h == 0 {
            ex.h = 1;
            ex.head = 1;
            ex.r = 1;
            ex.byte_timer = self.byte_cycles();
            self.exec = Some(ex);
        } else {
            // Reached end of EOT without TC yet -> enter post-EOT CRC window so host can pulse TC.
            ex.finishing_eot = true;
            ex.byte_timer = self.byte_cycles();
            self.exec = Some(ex);
        }
    }

    fn commit_write_sector(&mut self, ex: &mut ExecState, deleted_cmd: bool) {
        let u = usize::from(ex.unit);
        let len = self.transfer_len;
        if let Some(drv) = self.drives.get_mut(u) {
            match drv.write_sector(ex.c, ex.h, ex.r, &self.transfer_buf[..len]) {
                Ok(true) => drv.set_sector_deleted(ex.c, ex.h, ex.r, deleted_cmd),
                Ok(false) => ex.st1 |= st1::ND,
                Err(_) => ex.st1 |= st1::NW,
            }
        }
    }

    fn commit_format_sector(&mut self, ex: &mut ExecState) {
        let u = usize::from(ex.unit);
        let Some(sec_size) = DiskGeometry::sector_size_from_code(ex.n) else {
            return;
        };
        let len = usize::from(sec_size);
        self.transfer_buf[..len].fill(ex.format_filler);
        if let Some(drv) = self.drives.get_mut(u) {
            let track = drv.current_track();
            match drv.write_sector(track, ex.head, ex.r, &self.transfer_buf[..len]) {
                Ok(true) => drv.set_sector_deleted(track, ex.head, ex.r, false),
                Ok(false) => {}
                Err(_) => ex.st1 |= st1::NW,
            }
        }
    }

    /// Advances `(C, H, R)` after completing a sector according to uPD765A rules.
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
        self.phase = Tc8566Phase::Result;
        if assert_irq {
            self.irq = true;
        }
    }

    // ---- Interrupt Queue Helpers (Fixed-Size, Zero Alloc) ----

    fn push_interrupt(&mut self, s0: u8, pcn: u8) {
        let unit = s0 & 0x03;
        // Overwrite any existing queued entry for the same unit so the 4-slot queue never overflows.
        let len = usize::from(self.int_queue_len);
        for i in 0..len {
            if (self.int_queue[i].0 & 0x03) == unit {
                self.int_queue[i] = (s0, pcn);
                return;
            }
        }
        if len < MAX_UNITS {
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

    // ---- Timing & Readiness Helpers ----

    #[inline]
    fn is_drive_ready(&self, unit: usize) -> bool {
        unit < MAX_DRIVES
            && self.is_disk_mounted(unit)
            && matches!(self.motor_states[unit], MotorState::Running(_))
    }

    #[inline]
    fn byte_cycles(&self) -> u32 {
        (self.clock_hz / 31_250).max(1)
    }

    #[inline]
    fn overrun_cycles(&self) -> u32 {
        self.byte_cycles().saturating_mul(4)
    }

    #[inline]
    fn step_rate_cycles(&self) -> u32 {
        // uPD765A DD step rate: (16 - SRT) * 2 ms (or 1 ms in 500 kbps); 1..=16 ms.
        let ms = u32::from(16u8.saturating_sub(self.srt & 0x0F)).max(1);
        ms_to_cycles(self.clock_hz, ms).max(1)
    }

    // ---- SaveState ----

    /// Captures a deterministic SaveState snapshot (excludes mounted disk image bytes).
    pub fn save_snapshot(&self) -> Tc8566Snapshot {
        let active_len = if self.phase == Tc8566Phase::Execution {
            self.transfer_len.min(MAX_SECTOR_SIZE)
        } else {
            0
        };
        let queue_len = usize::from(self.int_queue_len).min(MAX_UNITS);
        Tc8566Snapshot {
            bus_layout: self.bus_layout,
            clock_hz: self.clock_hz,
            dor: self.dor,
            cr1: self.cr1,
            in_reset: self.in_reset,
            srt: self.srt,
            hut: self.hut,
            hlt: self.hlt,
            non_dma: self.non_dma,
            pcn: self.pcn,
            drive_busy: self.drive_busy,
            seek_ops: self.seek_ops,
            int_queue: self.int_queue[..queue_len].to_vec(),
            irq: self.irq,
            motor_states: self.motor_states,
            motor_spinup_cycles: self.motor_spinup_cycles,
            rotational_sector: self.rotational_sector,
            index_cycle_counter: self.index_cycle_counter,
            phase: self.phase,
            cmd_buf: self.cmd_buf,
            cmd_len: self.cmd_len,
            cmd_expected: self.cmd_expected,
            res_buf: self.res_buf,
            res_pos: self.res_pos,
            res_len: self.res_len,
            exec: self.exec,
            transfer_buf: self.transfer_buf[..active_len].to_vec(),
            transfer_pos: self.transfer_pos,
            transfer_len: self.transfer_len,
            drives: self.drives.save_snapshots(),
        }
    }

    /// Restores controller state deterministically from a [`Tc8566Snapshot`].
    ///
    /// Preserves currently mounted [`BlockStorage`] drives while restoring registers,
    /// head positions, pending interrupts, and active transfer state.
    pub fn load_snapshot(&mut self, snap: &Tc8566Snapshot) -> Result<(), SnapshotError> {
        if snap.transfer_buf.len() > MAX_SECTOR_SIZE
            || snap.transfer_len > MAX_SECTOR_SIZE
            || snap.transfer_pos > MAX_SECTOR_SIZE
        {
            return Err(SnapshotError::InvalidBufferLength(snap.transfer_buf.len()));
        }
        if snap.int_queue.len() > MAX_UNITS {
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

        self.bus_layout = snap.bus_layout;
        self.clock_hz = snap.clock_hz.max(100_000);
        self.dor = snap.dor;
        self.cr1 = snap.cr1;
        self.in_reset = snap.in_reset;
        self.srt = snap.srt;
        self.hut = snap.hut;
        self.hlt = snap.hlt;
        self.non_dma = snap.non_dma;
        self.pcn = snap.pcn;
        self.drive_busy = snap.drive_busy;
        self.seek_ops = snap.seek_ops;
        self.int_queue = [(0, 0); MAX_UNITS];
        for (i, &entry) in snap.int_queue.iter().enumerate() {
            self.int_queue[i] = entry;
        }
        self.int_queue_len = snap.int_queue.len() as u8;
        self.irq = snap.irq;
        self.motor_states = snap.motor_states;
        self.motor_spinup_cycles = snap.motor_spinup_cycles;
        self.rotational_sector = snap.rotational_sector;
        self.index_cycle_counter = snap.index_cycle_counter;
        self.phase = snap.phase;
        self.cmd_buf = snap.cmd_buf;
        self.cmd_len = snap.cmd_len;
        self.cmd_expected = snap.cmd_expected;
        self.res_buf = snap.res_buf;
        self.res_pos = snap.res_pos;
        self.res_len = snap.res_len;
        self.exec = snap.exec;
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
