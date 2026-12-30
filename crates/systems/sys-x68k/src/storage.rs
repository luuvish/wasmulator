// SPDX-License-Identifier: MIT
//! Sharp X68000 / X68030 Storage Controllers:
//! - Dual 5.25" 2HD Floppy Drives (`FDD0`, `FDD1`) via `wasmulator-fdc-disk::Upd765`
//!   supporting writable `.xdf`, `.dim`, and `.d88` images with live hot-swap & export.
//! - SASI (`$E96000..$E9600F`) & Fujitsu MB89352 SCSI SPC (`$EA0000..$EA1FFF`) HDD controller
//!   wrapping ANY mounted `HDD0` (`Box<dyn BlockStorage>`) inside `runtime-common::CowBlockStorage`
//!   so >64 MiB `.hdf`/`.hds` images boot with zero base-image RAM duplication and persist sparse
//!   dirty 4 KiB blocks in the canonical 32-byte-header `WCOV` v1 format.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError, StorageError};
use wasmulator_fdc_disk::{
    Upd765, Upd765Error, Upd765MediaKind, Upd765Snapshot, XdfImage, XDF_IMAGE_SIZE,
};
use wasmulator_runtime_common::{CowBlockStorage, DEFAULT_COW_BLOCK_SIZE};

use crate::profile::{X68K_PERIPH_CLOCK_HZ, X68K_SCSI_ROM_BYTES};

/// Standard Sharp X68000 SASI sector size in bytes (`256` B).
pub const SASI_SECTOR_SIZE: usize = 256;

// =============================================================================
// Sharp X68000 Floppy Disk Interface (`$E94000..$E94007`)
// =============================================================================

/// Serializable SaveState snapshot of [`X68kFdc`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct X68kFdcSaveState {
    pub upd765: Upd765Snapshot,
    pub drive_ctrl: u8,
    pub drive_status: [u8; 2],
    pub selected_drive: u8,
    pub blink_mask: u8,
}

/// Sharp X68000 dual-drive Floppy Disk Controller wrapping `wasmulator_fdc_disk::Upd765`.
pub struct X68kFdc {
    pub fdc: Upd765,
    pub drive_ctrl: u8,
    pub drive_status: [u8; 2],
    pub selected_drive: u8,
    pub blink_mask: u8,
}

impl Default for X68kFdc {
    fn default() -> Self {
        Self::new()
    }
}

impl X68kFdc {
    pub fn new() -> Self {
        let mut fdc = Upd765::with_config(X68K_PERIPH_CLOCK_HZ, 2);
        // Immediate motor spin-up for snappy deterministic boot & IOCS access
        fdc.set_motor_spinup_cycles(0);
        Self {
            fdc,
            drive_ctrl: 0,
            drive_status: [0; 2],
            selected_drive: 0,
            blink_mask: 0,
        }
    }

    pub fn reset(&mut self) {
        self.fdc.reset();
        self.drive_ctrl = 0;
        self.selected_drive = 0;
        self.blink_mask = 0;
    }

    /// Mounts a `.xdf`, `.dim`, `.d88`, or raw 2HD floppy image into `drive` (`0 = FDD0`, `1 = FDD1`).
    pub fn mount_disk(
        &mut self,
        drive: usize,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<Upd765MediaKind, CoreError> {
        if drive >= 2 {
            return Err(CoreError::InvalidSlot(drive as u8));
        }
        let kind = if storage.len() == XDF_IMAGE_SIZE as u64 {
            let xdf = XdfImage::from_storage(storage.as_mut()).map_err(|e| {
                CoreError::InvalidMedia(format!("X68k FDD{drive} .xdf parse failed: {e}"))
            })?;
            self.fdc.mount_xdf(drive, xdf, Some(storage)).map_err(|e| {
                CoreError::InvalidMedia(format!("X68k FDD{drive} .xdf mount failed: {e}"))
            })?;
            Upd765MediaKind::Xdf
        } else {
            self.fdc.mount_disk(drive, storage).map_err(|e| {
                CoreError::InvalidMedia(format!("X68k FDD{drive} mount failed: {e}"))
            })?
        };
        self.fdc.set_motor(drive, true);
        self.drive_status[drive] = 0x80; // Disk inserted
        Ok(kind)
    }

    /// Ejects floppy `drive` (`0` or `1`), flushing pending writes first.
    pub fn eject_disk(&mut self, drive: usize) -> Option<Box<dyn BlockStorage>> {
        if drive >= 2 {
            return None;
        }
        self.drive_status[drive] = 0x00;
        self.fdc.eject_disk(drive)
    }

    #[inline]
    pub fn is_mounted(&self, drive: usize) -> bool {
        drive < 2 && self.fdc.is_disk_mounted(drive)
    }

    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.fdc.is_dirty()
    }

    pub fn flush(&mut self) -> Result<(), Upd765Error> {
        self.fdc.flush()
    }

    /// Exports the current serialized bytes of floppy `drive` (`.xdf`, `.dim`, `.d88`, or raw).
    pub fn export_drive_bytes(&mut self, drive: usize) -> Vec<u8> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Vec::new();
        }
        let _ = self.fdc.flush_drive(drive);
        if let Some(xdf) = self.fdc.xdf_image(drive) {
            return xdf.as_bytes().to_vec();
        }
        if let Some(dim) = self.fdc.dim_image(drive) {
            return dim.to_bytes();
        }
        if let Some(d88) = self.fdc.d88_image(drive) {
            return d88.to_bytes();
        }
        Vec::new()
    }

    /// Direct clean-room sector read used by HLE IPL & IOCS `_B_READ` (preserving FDC state).
    pub fn read_sector_chs(
        &self,
        drive: usize,
        cyl: u8,
        head: u8,
        sector_r: u8,
        out: &mut [u8],
    ) -> Result<usize, CoreError> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Err(CoreError::InvalidMedia(format!("FDD{drive} not mounted")));
        }
        if let Some(xdf) = self.fdc.xdf_image(drive) {
            let sec = xdf
                .read_sector(cyl, head, sector_r)
                .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
            let n = out.len().min(sec.len());
            out[..n].copy_from_slice(&sec[..n]);
            return Ok(n);
        }
        if let Some(dim) = self.fdc.dim_image(drive) {
            let sec = dim
                .read_sector(cyl, head, sector_r)
                .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
            let n = out.len().min(sec.len());
            out[..n].copy_from_slice(&sec[..n]);
            return Ok(n);
        }
        if let Some(d88) = self.fdc.d88_image(drive) {
            let disk = d88.active_disk();
            let track_idx = usize::from(cyl) * 2 + usize::from(head);
            let (_, sec) = disk
                .find_sector(track_idx, cyl, head, sector_r, 3)
                .or_else(|| disk.find_sector(track_idx, cyl, head, sector_r, 2))
                .ok_or_else(|| CoreError::InvalidMedia(String::from("D88 sector not found")))?;
            let n = out.len().min(sec.data.len());
            out[..n].copy_from_slice(&sec.data[..n]);
            return Ok(n);
        }
        Err(CoreError::InvalidMedia(format!(
            "FDD{drive} unsupported media backing"
        )))
    }

    /// Direct clean-room sector write used by HLE IOCS `_B_WRITE` (marks FDD image dirty!).
    pub fn write_sector_chs(
        &mut self,
        drive: usize,
        cyl: u8,
        head: u8,
        sector_r: u8,
        data: &[u8],
    ) -> Result<usize, CoreError> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Err(CoreError::InvalidMedia(format!("FDD{drive} not mounted")));
        }
        if let Some(xdf) = self.fdc.xdf_image_mut(drive) {
            let mut buf = [0u8; 1024];
            let n = data.len().min(buf.len());
            buf[..n].copy_from_slice(&data[..n]);
            xdf.write_sector(cyl, head, sector_r, &buf)
                .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
            return Ok(n);
        }
        if let Some(dim) = self.fdc.dim_image_mut(drive) {
            let sec_len = usize::from(dim.media_type().sector_size());
            let mut buf = vec![0u8; sec_len];
            let n = data.len().min(buf.len());
            buf[..n].copy_from_slice(&data[..n]);
            dim.write_sector(cyl, head, sector_r, &buf)
                .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
            return Ok(n);
        }
        Err(CoreError::InvalidMedia(format!(
            "FDD{drive} unsupported write backing"
        )))
    }

    /// Reads X68000 FDC MMIO register (`offset = addr & 0x07`, odd bytes `$E94001..$E94007`).
    pub fn read8(&mut self, offset: u8) -> u8 {
        match offset & 0x07 {
            0x01 => self.fdc.read_msr(),
            0x03 => self.fdc.read_data(),
            0x05 => {
                // Drive status register: bit 7 = disk inserted, bit 6 = insert error.
                // `$E94005` write selects drives via one-hot bitmask in bits 3..0.
                let mask = self.blink_mask & 0x0F;
                let inserted = if mask != 0 {
                    (0..2usize).any(|d| ((mask >> d) & 1) != 0 && self.is_mounted(d))
                } else {
                    let d = usize::from(self.selected_drive);
                    d < 2 && self.is_mounted(d)
                };
                if inserted {
                    0x80
                } else {
                    0x00
                }
            }
            0x07 => self.drive_ctrl,
            _ => 0xFF,
        }
    }

    /// Writes X68000 FDC MMIO register (`offset = addr & 0x07`).
    pub fn write8(&mut self, offset: u8, val: u8) {
        match offset & 0x07 {
            0x01 => {
                // Option / reset register on uPD72065 (bit 7 = software reset)
                if (val & 0x80) != 0 {
                    self.fdc.reset();
                }
            }
            0x03 => self.fdc.write_data(val),
            0x05 => {
                // Drive blink / eject control
                self.blink_mask = val;
            }
            0x07 => {
                // Drive select & motor control: bits 1..0 = drive, bit 7 = motor ON
                self.drive_ctrl = val;
                self.selected_drive = val & 0x03;
                let motor_on = (val & 0x80) != 0;
                if self.selected_drive < 2 {
                    self.fdc
                        .set_motor(usize::from(self.selected_drive), motor_on);
                }
            }
            _ => {}
        }
    }

    #[inline]
    pub fn step_cycles(&mut self, periph_cycles: u32) {
        self.fdc.step_cycles(periph_cycles);
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.fdc.irq_pending()
    }

    #[inline]
    pub fn drq_pending(&self) -> bool {
        self.fdc.drq_pending()
    }

    pub fn save_state(&self) -> X68kFdcSaveState {
        X68kFdcSaveState {
            upd765: self.fdc.save_snapshot(),
            drive_ctrl: self.drive_ctrl,
            drive_status: self.drive_status,
            selected_drive: self.selected_drive,
            blink_mask: self.blink_mask,
        }
    }

    pub fn load_state(&mut self, state: &X68kFdcSaveState) -> Result<(), CoreError> {
        self.fdc
            .load_snapshot(&state.upd765)
            .map_err(|e| CoreError::InvalidState(e.to_string()))?;
        self.drive_ctrl = state.drive_ctrl;
        self.drive_status = state.drive_status;
        self.selected_drive = state.selected_drive;
        self.blink_mask = state.blink_mask;
        Ok(())
    }
}

// =============================================================================
// SASI (`$E96000`) & Fujitsu MB89352 SCSI SPC (`$EA0000`) + CoW HDD Overlay
// =============================================================================

/// SASI bus phase machine (`$E96000..$E9600F`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SasiPhase {
    #[default]
    BusFree,
    Selection,
    Command,
    DataIn,
    DataOut,
    Status,
    MessageIn,
}

/// Serializable state of the SASI/SCSI controller registers (excludes base HDD image).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct X68kHddSaveState {
    pub sasi_phase: SasiPhase,
    pub sasi_cmd: [u8; 10],
    pub sasi_cmd_len: u8,
    pub sasi_cmd_idx: u8,
    pub sasi_status: u8,
    pub sasi_sense: u8,
    pub sasi_lba: u32,
    pub sasi_blocks_rem: u32,
    pub sasi_buf: Vec<u8>,
    pub sasi_buf_pos: usize,
    pub sasi_irq: bool,
    pub spc_regs: [u8; 16],
}

/// Sharp X68000 SASI + MB89352 SCSI controller owning `CowBlockStorage` for `HDD0`.
pub struct X68kHddController {
    /// Mounted SASI/SCSI HDD wrapped in a sparse Copy-on-Write (`WCOV`) overlay.
    cow: Option<CowBlockStorage>,
    /// Optional 8 KiB BYO SCSI Boot ROM (`x68k-scsi`, mapped at `$EA0020..$EA1FFF`).
    byo_scsi_rom: Option<Vec<u8>>,
    pub sasi_phase: SasiPhase,
    pub sasi_cmd: [u8; 10],
    pub sasi_cmd_len: u8,
    pub sasi_cmd_idx: u8,
    pub sasi_status: u8,
    pub sasi_sense: u8,
    pub sasi_lba: u32,
    pub sasi_blocks_rem: u32,
    pub sasi_buf: Vec<u8>,
    pub sasi_buf_pos: usize,
    pub sasi_irq: bool,
    /// Fujitsu MB89352 SPC registers (`0..=15` mapped to odd bytes `$EA0001..$EA001F`).
    pub spc_regs: [u8; 16],
}

impl Default for X68kHddController {
    fn default() -> Self {
        Self::new()
    }
}

impl X68kHddController {
    pub fn new() -> Self {
        let mut spc_regs = [0u8; 16];
        spc_regs[0x00] = 0x80; // BDID = Initiator ID 7 (bit 7 = 1 << 7)
        spc_regs[0x01] = 0x80; // SCTL = Reset/Disable
        spc_regs[0x06] = 0x01; // SSTS = DREG empty
        Self {
            cow: None,
            byo_scsi_rom: None,
            sasi_phase: SasiPhase::BusFree,
            sasi_cmd: [0; 10],
            sasi_cmd_len: 6,
            sasi_cmd_idx: 0,
            sasi_status: 0,
            sasi_sense: 0,
            sasi_lba: 0,
            sasi_blocks_rem: 0,
            sasi_buf: Vec::new(),
            sasi_buf_pos: 0,
            sasi_irq: false,
            spc_regs,
        }
    }

    pub fn reset(&mut self) {
        self.sasi_phase = SasiPhase::BusFree;
        self.sasi_cmd = [0; 10];
        self.sasi_cmd_len = 6;
        self.sasi_cmd_idx = 0;
        self.sasi_status = 0;
        self.sasi_sense = 0;
        self.sasi_lba = 0;
        self.sasi_blocks_rem = 0;
        self.sasi_buf.clear();
        self.sasi_buf_pos = 0;
        self.sasi_irq = false;
        self.spc_regs = [0u8; 16];
        self.spc_regs[0x00] = 0x80;
        self.spc_regs[0x01] = 0x80;
        self.spc_regs[0x06] = 0x01;
    }

    /// Mounts any [`BlockStorage`] (RAM or >64 MiB Host/File/LRU) wrapped in `CowBlockStorage`.
    pub fn mount_hdd(&mut self, storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let cow = CowBlockStorage::with_block_size(storage, DEFAULT_COW_BLOCK_SIZE)
            .map_err(|e| CoreError::InvalidMedia(format!("X68k HDD0 CoW mount failed: {e}")))?;
        self.cow = Some(cow);
        Ok(())
    }

    pub fn eject_hdd(&mut self) -> Option<Box<dyn BlockStorage>> {
        self.cow.take().map(CowBlockStorage::into_base)
    }

    #[inline]
    pub fn is_mounted(&self) -> bool {
        self.cow.is_some()
    }

    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.cow.as_ref().is_some_and(BlockStorage::is_dirty)
    }

    pub fn flush(&mut self) -> Result<(), StorageError> {
        if let Some(cow) = self.cow.as_mut() {
            cow.flush()?;
        }
        Ok(())
    }

    pub fn mount_byo_scsi_rom(&mut self, bytes: Vec<u8>) {
        debug_assert_eq!(bytes.len(), X68K_SCSI_ROM_BYTES);
        self.byo_scsi_rom = Some(bytes);
    }

    pub fn clear_byo_scsi_rom(&mut self) {
        self.byo_scsi_rom = None;
    }

    #[inline]
    pub fn has_byo_scsi_rom(&self) -> bool {
        self.byo_scsi_rom.is_some()
    }

    /// Returns JSON CoW overlay telemetry matching `apps/web/src/abi/wasm-loader.ts`.
    pub fn cow_stats_json(&self) -> String {
        if let Some(cow) = self.cow.as_ref() {
            format!(
                "{{\"mounted\":true,\"hdd_name\":null,\"block_size_bytes\":{},\"base_byte_length\":{},\"dirty_block_count\":{},\"overlay_bytes\":{},\"dirty\":{}}}",
                cow.block_size(),
                cow.base_len(),
                cow.dirty_block_count(),
                cow.overlay_bytes(),
                cow.is_dirty()
            )
        } else {
            String::from(
                "{\"mounted\":false,\"hdd_name\":null,\"block_size_bytes\":4096,\"base_byte_length\":0,\"dirty_block_count\":0,\"overlay_bytes\":0,\"dirty\":false}",
            )
        }
    }

    /// Exports the sparse `WCOV` v1 binary overlay and marks it persisted.
    pub fn export_cow_overlay(&mut self) -> Vec<u8> {
        let Some(cow) = self.cow.as_mut() else {
            return Vec::new();
        };
        let bytes = cow.export_overlay();
        cow.mark_persisted();
        bytes
    }

    /// Imports a `WCOV` v1 binary overlay onto the mounted HDD.
    pub fn import_cow_overlay(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let Some(cow) = self.cow.as_mut() else {
            return Err(CoreError::InvalidMedia(String::from(
                "cannot import WCOV overlay: no X68k HDD0 mounted",
            )));
        };
        cow.import_overlay(bytes).map_err(CoreError::Storage)
    }

    /// Resets all CoW overlay blocks, reverting HDD0 back to its immutable base image.
    pub fn reset_cow_overlay(&mut self) {
        if let Some(cow) = self.cow.as_mut() {
            cow.reset_overlay();
        }
    }

    /// Direct byte read from mounted HDD0 through `CowBlockStorage` (used by HLE IPL & IOCS).
    pub fn read_bytes_at(&mut self, offset: u64, out: &mut [u8]) -> Result<(), CoreError> {
        let Some(cow) = self.cow.as_mut() else {
            return Err(CoreError::InvalidMedia(String::from("HDD0 not mounted")));
        };
        cow.read_exact_at(offset, out).map_err(CoreError::Storage)
    }

    /// Direct byte write to mounted HDD0 through `CowBlockStorage` (allocates sparse 4 KiB blocks).
    pub fn write_bytes_at(&mut self, offset: u64, data: &[u8]) -> Result<(), CoreError> {
        let Some(cow) = self.cow.as_mut() else {
            return Err(CoreError::InvalidMedia(String::from("HDD0 not mounted")));
        };
        cow.write_at(offset, data)
            .map(|_| ())
            .map_err(CoreError::Storage)
    }

    /// Returns true if SASI currently has a pending DMA byte request (for HD63450 Ch1).
    #[inline]
    pub fn sasi_dma_request(&self) -> bool {
        matches!(self.sasi_phase, SasiPhase::DataIn | SasiPhase::DataOut)
            && self.sasi_buf_pos < self.sasi_buf.len()
    }

    /// Reads SASI MMIO port (`$E96001` Data, `$E96003` Status).
    pub fn sasi_read8(&mut self, offset: u8) -> u8 {
        match offset & 0x07 {
            0x01 => self.sasi_read_data(),
            0x03 => self.sasi_read_status(),
            _ => 0xFF,
        }
    }

    /// Writes SASI MMIO port (`$E96001` Data, `$E96003` Release `/SEL`, `$E96005` Reset, `$E96007` Assert `/SEL` with ID).
    pub fn sasi_write8(&mut self, offset: u8, val: u8) {
        match offset & 0x07 {
            0x01 => self.sasi_write_data(val),
            0x03 => {
                // Release /SEL: transitions Selection -> Command phase (`BSY|C/D|REQ = 0x0B`).
                if self.sasi_phase == SasiPhase::Selection {
                    self.sasi_phase = SasiPhase::Command;
                    self.sasi_cmd_idx = 0;
                    self.sasi_cmd_len = 6;
                    self.sasi_irq = false;
                } else if self.sasi_phase == SasiPhase::BusFree
                    && self.is_mounted()
                    && (val & 0x01) != 0
                {
                    // Legacy direct selection write compatibility
                    self.sasi_phase = SasiPhase::Command;
                    self.sasi_cmd_idx = 0;
                    self.sasi_cmd_len = 6;
                    self.sasi_irq = false;
                }
            }
            0x05 => {
                // SASI Reset (`/RST`)
                self.sasi_phase = SasiPhase::BusFree;
                self.sasi_buf.clear();
                self.sasi_buf_pos = 0;
                self.sasi_irq = false;
            }
            0x07 => {
                // SASI Selection start: target ID bitmask written on data bus (ID 0 = bit 0).
                if self.is_mounted() && (val & 0x01) != 0 {
                    self.sasi_phase = SasiPhase::Selection;
                    self.sasi_cmd_idx = 0;
                    self.sasi_cmd_len = 6;
                    self.sasi_irq = false;
                } else {
                    self.sasi_phase = SasiPhase::BusFree;
                }
            }
            _ => {}
        }
    }

    /// SASI Status Register (`$E96003`): bit 4=MSG, bit 3=C/D, bit 2=I/O, bit 1=BSY, bit 0=REQ.
    fn sasi_read_status(&self) -> u8 {
        match self.sasi_phase {
            SasiPhase::BusFree => 0x00,
            SasiPhase::Selection => 0x02,
            SasiPhase::Command => 0x0B,   // BSY | C/D | REQ
            SasiPhase::DataIn => 0x07,    // BSY | I/O | REQ
            SasiPhase::DataOut => 0x03,   // BSY | REQ
            SasiPhase::Status => 0x0F,    // BSY | C/D | I/O | REQ
            SasiPhase::MessageIn => 0x1F, // MSG | C/D | I/O | BSY | REQ
        }
    }

    pub fn sasi_read_data(&mut self) -> u8 {
        match self.sasi_phase {
            SasiPhase::DataIn => {
                if self.sasi_buf_pos < self.sasi_buf.len() {
                    let b = self.sasi_buf[self.sasi_buf_pos];
                    self.sasi_buf_pos += 1;
                    if self.sasi_buf_pos >= self.sasi_buf.len() {
                        self.sasi_phase = SasiPhase::Status;
                        self.sasi_status = 0x00;
                        self.sasi_irq = true;
                    }
                    b
                } else {
                    self.sasi_phase = SasiPhase::Status;
                    0x00
                }
            }
            SasiPhase::Status => {
                self.sasi_phase = SasiPhase::MessageIn;
                self.sasi_status
            }
            SasiPhase::MessageIn => {
                self.sasi_phase = SasiPhase::BusFree;
                self.sasi_irq = false;
                0x00
            }
            _ => 0x00,
        }
    }

    pub fn sasi_write_data(&mut self, val: u8) {
        match self.sasi_phase {
            SasiPhase::Command => {
                if usize::from(self.sasi_cmd_idx) < self.sasi_cmd.len() {
                    self.sasi_cmd[usize::from(self.sasi_cmd_idx)] = val;
                    if self.sasi_cmd_idx == 0 {
                        // Group 1 (0x20..0x3F) uses 10-byte CDB; Group 0 / 6 uses 6-byte CDB.
                        self.sasi_cmd_len = if (val & 0xE0) == 0x20 { 10 } else { 6 };
                    }
                    self.sasi_cmd_idx += 1;
                }
                if self.sasi_cmd_idx >= self.sasi_cmd_len {
                    self.execute_sasi_command();
                }
            }
            SasiPhase::DataOut if self.sasi_buf_pos < self.sasi_buf.len() => {
                self.sasi_buf[self.sasi_buf_pos] = val;
                self.sasi_buf_pos += 1;
                if self.sasi_buf_pos >= self.sasi_buf.len() {
                    if self.sasi_cmd[0] == 0xC2 {
                        // SASI Specify (`0xC2`) 10-byte drive parameter block accepted cleanly.
                        self.sasi_status = 0x00;
                        self.sasi_sense = 0x00;
                    } else {
                        let byte_off = u64::from(self.sasi_lba) * (SASI_SECTOR_SIZE as u64);
                        if let Some(cow) = self.cow.as_mut() {
                            if cow.write_at(byte_off, &self.sasi_buf).is_ok() {
                                self.sasi_status = 0x00;
                                self.sasi_sense = 0x00;
                            } else {
                                self.sasi_status = 0x02;
                                self.sasi_sense = 0x21;
                            }
                        }
                    }
                    self.sasi_phase = SasiPhase::Status;
                    self.sasi_irq = true;
                }
            }
            _ => {}
        }
    }

    fn execute_sasi_command(&mut self) {
        let opcode = self.sasi_cmd[0];
        let lba6 = (u32::from(self.sasi_cmd[1] & 0x1F) << 16)
            | (u32::from(self.sasi_cmd[2]) << 8)
            | u32::from(self.sasi_cmd[3]);
        let blocks6 = if self.sasi_cmd[4] == 0 {
            256u32
        } else {
            u32::from(self.sasi_cmd[4])
        };

        match opcode {
            0x00 | 0x01 | 0x0B => {
                // Test Unit Ready / Recalibrate / Seek
                self.sasi_status = if self.is_mounted() { 0x00 } else { 0x02 };
                self.sasi_sense = 0x00;
                self.sasi_phase = SasiPhase::Status;
                self.sasi_irq = true;
            }
            0xC2 => {
                // SASI Specify / Assign Drive: expects 10 drive parameter bytes in DataOut phase.
                self.sasi_buf.clear();
                self.sasi_buf.resize(10, 0);
                self.sasi_buf_pos = 0;
                self.sasi_status = 0x00;
                self.sasi_sense = 0x00;
                self.sasi_phase = SasiPhase::DataOut;
            }
            0x03 => {
                // Request Sense (4 bytes)
                self.sasi_buf.clear();
                self.sasi_buf.extend_from_slice(&[self.sasi_sense, 0, 0, 0]);
                self.sasi_buf_pos = 0;
                self.sasi_phase = SasiPhase::DataIn;
            }
            0x08 => {
                // Read(6)
                let len = (blocks6 as usize) * SASI_SECTOR_SIZE;
                self.sasi_lba = lba6;
                self.sasi_blocks_rem = blocks6;
                self.sasi_buf.resize(len, 0);
                self.sasi_buf_pos = 0;
                let byte_off = u64::from(lba6) * (SASI_SECTOR_SIZE as u64);
                let ok = self
                    .cow
                    .as_mut()
                    .is_some_and(|c| c.read_exact_at(byte_off, &mut self.sasi_buf).is_ok());
                if ok {
                    self.sasi_status = 0x00;
                    self.sasi_phase = SasiPhase::DataIn;
                } else {
                    self.sasi_status = 0x02;
                    self.sasi_sense = 0x21;
                    self.sasi_phase = SasiPhase::Status;
                    self.sasi_irq = true;
                }
            }
            0x0A => {
                // Write(6)
                let len = (blocks6 as usize) * SASI_SECTOR_SIZE;
                self.sasi_lba = lba6;
                self.sasi_blocks_rem = blocks6;
                self.sasi_buf.resize(len, 0);
                self.sasi_buf_pos = 0;
                self.sasi_phase = SasiPhase::DataOut;
            }
            0x12 => {
                // Inquiry
                let alloc_len = usize::from(self.sasi_cmd[4]).max(36);
                self.sasi_buf.clear();
                self.sasi_buf.resize(alloc_len, 0);
                self.sasi_buf[0] = 0x00; // Direct-access block device
                self.sasi_buf[2] = 0x01; // SCSI-1
                self.sasi_buf[4] = 31;
                self.sasi_buf[8..16].copy_from_slice(b"WASMUL  ");
                self.sasi_buf[16..32].copy_from_slice(b"X68K COW HDD    ");
                self.sasi_buf[32..36].copy_from_slice(b"0100");
                self.sasi_buf_pos = 0;
                self.sasi_phase = SasiPhase::DataIn;
            }
            0x25 => {
                // Read Capacity(10)
                let sectors = self
                    .cow
                    .as_ref()
                    .map_or(0u32, |c| (c.len() / (SASI_SECTOR_SIZE as u64)) as u32);
                let last_lba = sectors.saturating_sub(1);
                self.sasi_buf.clear();
                self.sasi_buf.extend_from_slice(&last_lba.to_be_bytes());
                self.sasi_buf
                    .extend_from_slice(&(SASI_SECTOR_SIZE as u32).to_be_bytes());
                self.sasi_buf_pos = 0;
                self.sasi_phase = SasiPhase::DataIn;
            }
            _ => {
                self.sasi_status = 0x00;
                self.sasi_phase = SasiPhase::Status;
                self.sasi_irq = true;
            }
        }
    }

    /// Reads Fujitsu MB89352 SCSI SPC register (`$EA0001..$EA001F` odd bytes) or SCSI Boot ROM (`$EA0020..$EA1FFF`).
    pub fn scsi_read8(&mut self, offset: usize) -> u8 {
        if offset < 0x20 {
            let reg = (offset >> 1) & 0x0F;
            return match reg {
                0x00 => self.spc_regs[0x00], // BDID (decoded bitmask)
                0x01 => self.spc_regs[0x01], // SCTL
                0x02 => self.spc_regs[0x02], // SCMD
                0x03 => self.spc_regs[0x03], // TMOD
                0x04 => self.spc_regs[0x04], // INTS
                0x05 => 0x00,                // PSNS (bus idle)
                0x06 => self.spc_regs[0x06], // SSTS
                0x07 => self.spc_regs[0x07], // SERR
                0x08 => self.spc_regs[0x08], // PCTL
                0x09 => 0x00,                // MBC
                0x0A => self.spc_regs[0x0A], // DREG
                0x0B => self.spc_regs[0x0B], // TEMP
                0x0C => self.spc_regs[0x0C], // TCH
                0x0D => self.spc_regs[0x0D], // TCM
                0x0E => self.spc_regs[0x0E], // TCL
                _ => 0x00,
            };
        }
        if offset < X68K_SCSI_ROM_BYTES {
            if let Some(rom) = self.byo_scsi_rom.as_deref() {
                return rom[offset];
            }
        }
        0xFF
    }

    /// Writes Fujitsu MB89352 SCSI SPC register (`$EA0001..$EA001F` odd bytes).
    pub fn scsi_write8(&mut self, offset: usize, val: u8) {
        if offset >= 0x20 {
            return;
        }
        let reg = (offset >> 1) & 0x0F;
        match reg {
            0x00 => {
                // Writing 3-bit ID encodes `1 << (val & 7)` on readback on real MB89352!
                self.spc_regs[0x00] = 1u8 << (val & 0x07);
            }
            0x01 => {
                self.spc_regs[0x01] = val;
                if (val & 0x80) != 0 {
                    // Reset SPC state
                    self.spc_regs[0x04] = 0;
                    self.spc_regs[0x06] = 0x01; // DREG empty
                    self.spc_regs[0x07] = 0;
                }
            }
            0x02 => {
                self.spc_regs[0x02] = val;
                let cmd = (val >> 5) & 0x07;
                if cmd == 0x02 {
                    // Select command -> if no target responds, signal Timeout (INTS bit 1)
                    if !self.is_mounted() {
                        self.spc_regs[0x04] |= 0x02;
                    } else {
                        self.spc_regs[0x04] |= 0x10; // Command Complete
                    }
                }
            }
            0x04 => {
                // Writing 1-bits clears INTS flags
                self.spc_regs[0x04] &= !val;
            }
            0x08 => self.spc_regs[0x08] = val & 0x87,
            0x0A..=0x0E => {
                self.spc_regs[reg] = val;
            }
            _ => {
                self.spc_regs[reg] = val;
            }
        }
    }

    pub fn save_state(&self) -> X68kHddSaveState {
        X68kHddSaveState {
            sasi_phase: self.sasi_phase,
            sasi_cmd: self.sasi_cmd,
            sasi_cmd_len: self.sasi_cmd_len,
            sasi_cmd_idx: self.sasi_cmd_idx,
            sasi_status: self.sasi_status,
            sasi_sense: self.sasi_sense,
            sasi_lba: self.sasi_lba,
            sasi_blocks_rem: self.sasi_blocks_rem,
            sasi_buf: self.sasi_buf.clone(),
            sasi_buf_pos: self.sasi_buf_pos,
            sasi_irq: self.sasi_irq,
            spc_regs: self.spc_regs,
        }
    }

    pub fn load_state(&mut self, state: &X68kHddSaveState) {
        self.sasi_phase = state.sasi_phase;
        self.sasi_cmd = state.sasi_cmd;
        self.sasi_cmd_len = state.sasi_cmd_len;
        self.sasi_cmd_idx = state.sasi_cmd_idx;
        self.sasi_status = state.sasi_status;
        self.sasi_sense = state.sasi_sense;
        self.sasi_lba = state.sasi_lba;
        self.sasi_blocks_rem = state.sasi_blocks_rem;
        self.sasi_buf = state.sasi_buf.clone();
        self.sasi_buf_pos = state.sasi_buf_pos;
        self.sasi_irq = state.sasi_irq;
        self.spc_regs = state.spc_regs;
    }
}
