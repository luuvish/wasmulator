// SPDX-License-Identifier: MIT
//! Complete clean-room IBM PC / MS-DOS storage subsystem (`#![forbid(unsafe_code)]`):
//! - **Dual FDD (`0 = FDD_A`, `1 = FDD_B`)**: Reuses `wasmulator-fdc-disk::Upd765::mount_pc_disk`
//!   for `.img` / `.ima` (160K..2.88M), IBM PC FDC ports (`$3F2/$3F4/$3F5/$3F7`), DMA Ch 2,
//!   IRQ 6, and HLE `INT 13h` sector R/W + dirty tracking & raw export.
//! - **IDE HDD (`2 = HDD_C`)**: Wraps immutable `.img` / `.vhd` (auto-detecting Fixed VHD 512 B
//!   `"conectix"` footer) inside sparse 4 KiB [`CowBlockStorage`] (`WCOV` v1) + Primary IDE/ATA
//!   task file (`$1F0..=$1F7`, `$3F6`, IRQ 14) + HLE `INT 13h` (CHS & LBA Extensions).
//! - **IDE ATAPI CD-ROM (`3 = CDROM`)**: Reuses `wasmulator-cdrom-drive::{DiscTray, OpenedDisc,
//!   parse_cue, decode_cdda_sector_stereo}` for `.cue/.bin`, `.chd`, `.iso` + Secondary IDE/ATAPI
//!   (`$170..=$177`, `$376`, IRQ 15) + Red Book CD-DA `44.1 kHz` stereo playback + ISO-9660 reader.
//! - **Direct Executable Mount (`4 = EXEC`)**: Standalone `.exe` / `.com` mounted directly onto
//!   the emulated `C:\` FAT VFS (`C:\APP.EXE` / `C:\APP.COM`) with zero disk preparation.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{
    decode_cdda_sector_stereo, parse_cue, DiscTray, Iso9660Fs, OpenedDisc, TrackMode,
    CDDA_STEREO_SAMPLES_PER_SECTOR, RAW_SECTOR_SIZE, USER_DATA_SIZE,
};
use wasmulator_core_api::{BlockStorage, CoreError, MemoryBlockStorage, StorageError};
use wasmulator_fdc_disk::{DiskGeometry, Upd765, Upd765Snapshot, GEOM_DOS_1440K};

use crate::cow::{CowBlockStorage, CowOverlayStats};
use crate::profile::media_slots;

/// Standard IBM PC IDE hard disk CHS geometry + data span (excluding optional VHD footer).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DosHddGeometry {
    pub data_bytes: u64,
    pub cylinders: u16,
    pub heads: u16,
    pub sectors_per_track: u16,
    pub is_vhd: bool,
}

impl DosHddGeometry {
    #[inline]
    pub const fn total_sectors(&self) -> u64 {
        self.data_bytes / 512
    }

    #[inline]
    pub const fn chs_to_lba(&self, cyl: u16, head: u8, sec_1based: u8) -> Option<u64> {
        if self.heads == 0 || self.sectors_per_track == 0 || sec_1based == 0 {
            return None;
        }
        let lba = ((cyl as u64) * (self.heads as u64) + (head as u64))
            * (self.sectors_per_track as u64)
            + ((sec_1based - 1) as u64);
        if lba < self.total_sectors() {
            Some(lba)
        } else {
            None
        }
    }
}

/// Probes an `.img` or Fixed `.vhd` (`"conectix"` 512-byte footer) hard disk image.
pub fn probe_dos_hdd_geometry(storage: &mut dyn BlockStorage) -> Result<DosHddGeometry, CoreError> {
    let total = storage.len();
    if total < 512 {
        return Err(CoreError::InvalidMedia(format!(
            "DOS HDD image too small ({total} bytes)"
        )));
    }
    let mut is_vhd = false;
    let mut data_bytes = total;
    let mut cyls = 0u16;
    let mut heads = 0u16;
    let mut spt = 0u16;

    if total >= 1024 {
        let mut footer = [0u8; 512];
        if storage.read_exact_at(total - 512, &mut footer).is_ok() && &footer[0..8] == b"conectix" {
            is_vhd = true;
            data_bytes = total - 512;
            // VHD footer CHS fields (big-endian at offset 0x38: u16 cyls, u8 heads, u8 spt)
            cyls = u16::from_be_bytes([footer[0x38], footer[0x39]]);
            heads = u16::from(footer[0x3A]);
            spt = u16::from(footer[0x3B]);
        }
    }

    if cyls == 0 || heads == 0 || spt == 0 {
        let total_secs = data_bytes / 512;
        heads = 16;
        spt = 63;
        cyls = (total_secs / u64::from(heads * spt)).clamp(1, 16_383) as u16;
    }

    Ok(DosHddGeometry {
        data_bytes,
        cylinders: cyls,
        heads,
        sectors_per_track: spt,
        is_vhd,
    })
}

/// Primary IDE/ATA task file registers (`$1F0..=$1F7`, `$3F6`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeAtaController {
    pub features: u8,
    pub sector_count: u8,
    pub sector_num: u8,
    pub cyl_lo: u8,
    pub cyl_hi: u8,
    pub drive_head: u8,
    pub status: u8,
    pub error: u8,
    pub dev_ctrl: u8,
    pub irq_pending: bool,
    pub data_buf: Vec<u8>,
    pub data_pos: usize,
    pub writing: bool,
    pub write_lba: u64,
    pub write_sectors_left: u16,
}

impl Default for IdeAtaController {
    fn default() -> Self {
        Self::new()
    }
}

impl IdeAtaController {
    pub fn new() -> Self {
        Self {
            features: 0,
            sector_count: 1,
            sector_num: 1,
            cyl_lo: 0,
            cyl_hi: 0,
            drive_head: 0xA0,
            status: 0x50, // DRDY | DSC
            error: 0,
            dev_ctrl: 0,
            irq_pending: false,
            data_buf: Vec::new(),
            data_pos: 0,
            writing: false,
            write_lba: 0,
            write_sectors_left: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    fn current_lba(&self, geom: &DosHddGeometry) -> Option<u64> {
        if (self.drive_head & 0x40) != 0 {
            let lba = u64::from(self.sector_num)
                | (u64::from(self.cyl_lo) << 8)
                | (u64::from(self.cyl_hi) << 16)
                | (u64::from(self.drive_head & 0x0F) << 24);
            if lba < geom.total_sectors() {
                Some(lba)
            } else {
                None
            }
        } else {
            let cyl = u16::from(self.cyl_lo) | (u16::from(self.cyl_hi) << 8);
            geom.chs_to_lba(cyl, self.drive_head & 0x0F, self.sector_num)
        }
    }
}

/// Secondary IDE/ATAPI CD-ROM controller (`$170..=$177`, `$376`) + Red Book CD-DA streamer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeAtapiController {
    pub features: u8,
    pub int_reason: u8,
    pub byte_count_lo: u8,
    pub byte_count_hi: u8,
    pub drive_sel: u8,
    pub status: u8,
    pub error: u8,
    pub dev_ctrl: u8,
    pub irq_pending: bool,
    pub packet_phase: bool,
    pub packet_buf: [u8; 12],
    pub packet_pos: usize,
    pub data_buf: Vec<u8>,
    pub data_pos: usize,
    // Red Book CD-DA playback state
    pub cdda_playing: bool,
    pub cdda_paused: bool,
    pub cdda_lba: u32,
    pub cdda_end_lba: u32,
    pub cdda_sample_idx: usize,
}

impl Default for IdeAtapiController {
    fn default() -> Self {
        Self::new()
    }
}

impl IdeAtapiController {
    pub fn new() -> Self {
        Self {
            features: 0,
            int_reason: 0x01,
            byte_count_lo: 0x14, // ATAPI signature 0xEB14
            byte_count_hi: 0xEB,
            drive_sel: 0xA0,
            status: 0x50,
            error: 0,
            dev_ctrl: 0,
            irq_pending: false,
            packet_phase: false,
            packet_buf: [0; 12],
            packet_pos: 0,
            data_buf: Vec::new(),
            data_pos: 0,
            cdda_playing: false,
            cdda_paused: false,
            cdda_lba: 0,
            cdda_end_lba: 0,
            cdda_sample_idx: CDDA_STEREO_SAMPLES_PER_SECTOR,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

/// Serializable SaveState snapshot of [`DosStorage`] (excludes immutable base disk/CD images).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DosStorageState {
    pub fdc: Upd765Snapshot,
    pub fdc_dor: u8,
    pub fdc_ccr: u8,
    pub fdc_irq_prev: bool,
    pub hdd_geom: Option<DosHddGeometry>,
    pub ide: IdeAtaController,
    pub atapi: IdeAtapiController,
    pub last_disk_status: u8,
    pub exec_name: Option<String>,
    pub exec_bytes: Option<Vec<u8>>,
}

/// Complete IBM PC / MS-DOS storage subsystem.
pub struct DosStorage {
    pub fdc: Upd765,
    pub fdc_dor: u8,
    pub fdc_ccr: u8,
    pub fdc_irq_prev: bool,
    pub fdd_raw_cache: [Option<Vec<u8>>; 2],
    pub fdd_dirty: [bool; 2],

    pub hdd: Option<CowBlockStorage>,
    pub hdd_geom: Option<DosHddGeometry>,
    pub ide: IdeAtaController,

    pub cdrom: DiscTray,
    pub atapi: IdeAtapiController,
    cdda_sector_pcm: Box<[(i16, i16); CDDA_STEREO_SAMPLES_PER_SECTOR]>,
    pub staged_cue_tracks: BTreeMap<String, Vec<u8>>,

    /// Standalone `.exe` / `.com` mounted on slot 4 (`EXEC`).
    pub exec_name: Option<String>,
    pub exec_bytes: Option<Vec<u8>>,

    pub last_disk_status: u8,
}

impl Default for DosStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl DosStorage {
    pub fn new() -> Self {
        let mut fdc = Upd765::with_config(8_000_000, 2);
        fdc.set_motor_spinup_cycles(0);
        Self {
            fdc,
            fdc_dor: 0x0C, // DMA/IRQ enabled, controller out of reset
            fdc_ccr: 0x00, // 500 kbps HD
            fdc_irq_prev: false,
            fdd_raw_cache: [None, None],
            fdd_dirty: [false, false],
            hdd: None,
            hdd_geom: None,
            ide: IdeAtaController::new(),
            cdrom: DiscTray::new(),
            atapi: IdeAtapiController::new(),
            cdda_sector_pcm: Box::new([(0, 0); CDDA_STEREO_SAMPLES_PER_SECTOR]),
            staged_cue_tracks: BTreeMap::new(),
            exec_name: None,
            exec_bytes: None,
            last_disk_status: 0,
        }
    }

    pub fn reset(&mut self) {
        self.fdc.reset();
        self.fdc_dor = 0x0C;
        self.fdc_ccr = 0x00;
        self.fdc_irq_prev = false;
        self.ide.reset();
        self.atapi.reset();
        self.last_disk_status = 0;
    }

    // ========================================================================
    // Media Mount / Eject / Export / CoW Overlay APIs
    // ========================================================================

    pub fn mount_fdd(
        &mut self,
        drive: usize,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        if drive >= 2 {
            return Err(CoreError::InvalidSlot(drive as u8));
        }
        let raw = storage.read_all()?;
        if raw.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "DOS floppy image is empty",
            )));
        }
        self.fdd_raw_cache[drive] = Some(raw.clone());
        self.fdd_dirty[drive] = false;
        let mem = Box::new(MemoryBlockStorage::new_writable(raw));
        self.fdc
            .mount_pc_disk(drive, mem)
            .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
        self.fdc.set_motor(drive, true);
        Ok(())
    }

    pub fn eject_fdd(&mut self, drive: usize) {
        if drive < 2 {
            let _ = self.fdc.flush_drive(drive);
            let _ = self.fdc.eject_disk(drive);
            self.fdd_raw_cache[drive] = None;
            self.fdd_dirty[drive] = false;
        }
    }

    pub fn mount_hdd(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let geom = probe_dos_hdd_geometry(storage.as_mut())?;
        self.hdd = Some(CowBlockStorage::new(storage));
        self.hdd_geom = Some(geom);
        self.ide.reset();
        Ok(())
    }

    pub fn eject_hdd(&mut self) {
        self.hdd = None;
        self.hdd_geom = None;
        self.ide.reset();
    }

    pub fn mount_cdrom(&mut self, storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let disc = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("invalid DOS CD-ROM image: {e}")))?;
        self.cdrom = DiscTray::with_disc(Box::new(disc));
        self.atapi.reset();
        Ok(())
    }

    pub fn swap_cdrom(&mut self, storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let disc = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("invalid DOS CD-ROM image: {e}")))?;
        self.cdrom.mount_hot_swap(Box::new(disc));
        self.atapi.cdda_playing = false;
        self.atapi.cdda_paused = false;
        Ok(())
    }

    pub fn mount_cue_track(&mut self, name: &str, bytes: Vec<u8>) {
        let key = name.trim().to_ascii_lowercase();
        self.staged_cue_tracks.insert(key, bytes);
    }

    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        let sheet = parse_cue(cue_text)
            .map_err(|e| CoreError::InvalidMedia(format!("invalid .cue sheet: {e}")))?;
        let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(sheet.files.len());
        for f in &sheet.files {
            let base = f
                .filename
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(&f.filename)
                .to_ascii_lowercase();
            let bytes = self
                .staged_cue_tracks
                .get(&base)
                .or_else(|| self.staged_cue_tracks.get(&f.filename.to_ascii_lowercase()))
                .ok_or_else(|| {
                    CoreError::InvalidMedia(format!("missing staged .cue track '{}'", f.filename))
                })?
                .clone();
            files.push(Box::new(MemoryBlockStorage::new_read_only(bytes)));
        }
        let disc = OpenedDisc::open_cue(cue_text, files)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open .cue disc: {e}")))?;
        self.cdrom = DiscTray::with_disc(Box::new(disc));
        self.atapi.reset();
        Ok(())
    }

    pub fn eject_cdrom(&mut self) {
        self.cdrom.eject();
        self.atapi.reset();
    }

    pub fn mount_exec(&mut self, name: Option<&str>, bytes: Vec<u8>) -> Result<(), CoreError> {
        if bytes.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "DOS executable image is empty",
            )));
        }
        let is_mz = bytes.len() >= 28 && (&bytes[0..2] == b"MZ" || &bytes[0..2] == b"ZM");
        let default_name = if is_mz { "APP.EXE" } else { "APP.COM" };
        self.exec_name = Some(name.unwrap_or(default_name).to_ascii_uppercase());
        self.exec_bytes = Some(bytes);
        Ok(())
    }

    pub fn eject_exec(&mut self) {
        self.exec_name = None;
        self.exec_bytes = None;
    }

    pub fn is_slot_dirty(&self, slot_id: u8) -> bool {
        match slot_id {
            media_slots::FDD_A => self.fdd_dirty[0] || self.fdc.is_drive_dirty(0),
            media_slots::FDD_B => self.fdd_dirty[1] || self.fdc.is_drive_dirty(1),
            media_slots::HDD_C => self.hdd.as_ref().is_some_and(BlockStorage::is_dirty),
            _ => false,
        }
    }

    pub fn any_dirty(&self) -> bool {
        self.is_slot_dirty(media_slots::FDD_A)
            || self.is_slot_dirty(media_slots::FDD_B)
            || self.is_slot_dirty(media_slots::HDD_C)
    }

    pub fn flush_all(&mut self) -> Result<(), CoreError> {
        let _ = self.fdc.flush();
        if let Some(hdd) = &mut self.hdd {
            hdd.flush()?;
        }
        Ok(())
    }

    pub fn export_fdd_bytes(&mut self, drive: usize) -> Vec<u8> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Vec::new();
        }
        let _ = self.fdc.flush_drive(drive);
        self.fdd_dirty[drive] = false;
        self.fdd_raw_cache[drive].clone().unwrap_or_default()
    }

    pub fn hdd_cow_stats(&self) -> CowOverlayStats {
        match &self.hdd {
            Some(cow) => cow.stats(),
            None => CowOverlayStats::default(),
        }
    }

    pub fn export_hdd_overlay(&self) -> Vec<u8> {
        self.hdd
            .as_ref()
            .map_or_else(Vec::new, CowBlockStorage::export_overlay_bytes)
    }

    pub fn import_hdd_overlay(&mut self, bytes: &[u8]) -> Result<(), StorageError> {
        let Some(hdd) = &mut self.hdd else {
            return Err(StorageError::Io(String::from("no DOS HDD C: mounted")));
        };
        hdd.import_overlay_bytes(bytes)
    }

    // ========================================================================
    // Hardware FDC ($3F2..=$3F7) & HLE INT 13h Sector I/O
    // ========================================================================

    pub fn read_fdc_port(&mut self, port: u16) -> u8 {
        match port {
            0x3F2 => self.fdc_dor,
            0x3F4 => self.fdc.read_msr(),
            0x3F5 => self.fdc.read_data(),
            0x3F7 => {
                let drv = usize::from(self.fdc_dor & 0x03);
                if drv < 2 && self.fdc.disk_changed(drv) {
                    0x80
                } else {
                    0x00
                }
            }
            _ => 0xFF,
        }
    }

    pub fn write_fdc_port(&mut self, port: u16, val: u8) {
        match port {
            0x3F2 => {
                let prev_reset = (self.fdc_dor & 0x04) == 0;
                let now_reset = (val & 0x04) == 0;
                self.fdc_dor = val;
                if now_reset || prev_reset {
                    self.fdc.reset();
                }
                self.fdc.set_motor(0, (val & 0x10) != 0);
                self.fdc.set_motor(1, (val & 0x20) != 0);
            }
            0x3F5 => self.fdc.write_data(val),
            0x3F7 => self.fdc_ccr = val & 0x03,
            _ => {}
        }
    }

    pub fn fdd_geometry(&self, drive: usize) -> DiskGeometry {
        self.fdc.drive_geometry(drive).unwrap_or(GEOM_DOS_1440K)
    }

    /// Reads `count` 512-byte sectors from FDD `drive` (`0` or `1`) at CHS `(cyl, head, sec_1based)`.
    pub fn fdd_read_chs(
        &mut self,
        drive: usize,
        cyl: u16,
        head: u8,
        sec_1based: u8,
        count: usize,
        out: &mut [u8],
    ) -> Result<usize, u8> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            self.last_disk_status = 0x80; // Timeout / Not ready
            return Err(0x80);
        }
        let geom = self.fdd_geometry(drive);
        let Some(raw) = &self.fdd_raw_cache[drive] else {
            self.last_disk_status = 0x80;
            return Err(0x80);
        };
        if sec_1based == 0 || head >= geom.sides || cyl >= u16::from(geom.tracks) {
            self.last_disk_status = 0x04; // Sector not found
            return Err(0x04);
        }
        let sec_size = usize::from(geom.sector_size);
        let lba = ((usize::from(cyl) * usize::from(geom.sides)) + usize::from(head))
            * usize::from(geom.sectors_per_track)
            + usize::from(sec_1based - 1);
        let byte_off = lba * sec_size;
        let to_read = (count * sec_size).min(out.len());
        if byte_off + to_read > raw.len() {
            self.last_disk_status = 0x04;
            return Err(0x04);
        }
        out[..to_read].copy_from_slice(&raw[byte_off..byte_off + to_read]);
        self.last_disk_status = 0;
        Ok(to_read)
    }

    /// Writes `count` 512-byte sectors to FDD `drive` (`0` or `1`) at CHS `(cyl, head, sec_1based)`,
    /// updating both the mounted `Upd765` drive and exportable raw cache cleanly.
    pub fn fdd_write_chs(
        &mut self,
        drive: usize,
        cyl: u16,
        head: u8,
        sec_1based: u8,
        count: usize,
        data: &[u8],
    ) -> Result<usize, u8> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            self.last_disk_status = 0x80;
            return Err(0x80);
        }
        if self.fdc.is_write_protected(drive) {
            self.last_disk_status = 0x03; // Write protected
            return Err(0x03);
        }
        let geom = self.fdd_geometry(drive);
        if sec_1based == 0 || head >= geom.sides || cyl >= u16::from(geom.tracks) {
            self.last_disk_status = 0x04;
            return Err(0x04);
        }
        let sec_size = usize::from(geom.sector_size);
        let lba = ((usize::from(cyl) * usize::from(geom.sides)) + usize::from(head))
            * usize::from(geom.sectors_per_track)
            + usize::from(sec_1based - 1);
        let byte_off = lba * sec_size;
        let to_write = (count * sec_size).min(data.len());
        let Some(raw) = &mut self.fdd_raw_cache[drive] else {
            self.last_disk_status = 0x80;
            return Err(0x80);
        };
        if byte_off + to_write > raw.len() {
            self.last_disk_status = 0x04;
            return Err(0x04);
        }
        raw[byte_off..byte_off + to_write].copy_from_slice(&data[..to_write]);
        self.fdd_dirty[drive] = true;
        // Re-sync into Upd765 backing storage so hardware FDC reads observe HLE writes too
        let updated = raw.clone();
        let _ = self
            .fdc
            .mount_pc_disk(drive, Box::new(MemoryBlockStorage::new_writable(updated)));
        self.fdc.set_motor(drive, true);
        self.last_disk_status = 0;
        Ok(to_write)
    }

    // ========================================================================
    // CoW HDD LBA / CHS Sector I/O + Primary IDE ATA Ports ($1F0..=$1F7/$3F6)
    // ========================================================================

    pub fn hdd_read_lba(&mut self, lba: u64, count: usize, out: &mut [u8]) -> Result<usize, u8> {
        let Some(geom) = self.hdd_geom else {
            self.last_disk_status = 0x80;
            return Err(0x80);
        };
        let Some(hdd) = &mut self.hdd else {
            self.last_disk_status = 0x80;
            return Err(0x80);
        };
        let byte_off = lba.saturating_mul(512);
        let to_read = (count * 512).min(out.len());
        if byte_off.saturating_add(to_read as u64) > geom.data_bytes {
            self.last_disk_status = 0x04;
            return Err(0x04);
        }
        hdd.read_exact_at(byte_off, &mut out[..to_read])
            .map_err(|_| {
                self.last_disk_status = 0x20;
                0x20u8
            })?;
        self.last_disk_status = 0;
        Ok(to_read)
    }

    pub fn hdd_write_lba(&mut self, lba: u64, count: usize, data: &[u8]) -> Result<usize, u8> {
        let Some(geom) = self.hdd_geom else {
            self.last_disk_status = 0x80;
            return Err(0x80);
        };
        let Some(hdd) = &mut self.hdd else {
            self.last_disk_status = 0x80;
            return Err(0x80);
        };
        let byte_off = lba.saturating_mul(512);
        let to_write = (count * 512).min(data.len());
        if byte_off.saturating_add(to_write as u64) > geom.data_bytes {
            self.last_disk_status = 0x04;
            return Err(0x04);
        }
        let mut written = 0usize;
        while written < to_write {
            let n = hdd
                .write_at(byte_off + written as u64, &data[written..to_write])
                .map_err(|_| {
                    self.last_disk_status = 0x20;
                    0x20u8
                })?;
            if n == 0 {
                self.last_disk_status = 0x20;
                return Err(0x20);
            }
            written += n;
        }
        self.last_disk_status = 0;
        Ok(to_write)
    }

    pub fn read_ide_port8(&mut self, port: u16) -> u8 {
        match port {
            0x1F0 => self.ide_read_data_byte(),
            0x1F1 => self.ide.error,
            0x1F2 => self.ide.sector_count,
            0x1F3 => self.ide.sector_num,
            0x1F4 => self.ide.cyl_lo,
            0x1F5 => self.ide.cyl_hi,
            0x1F6 => self.ide.drive_head,
            0x1F7 => {
                self.ide.irq_pending = false;
                if self.hdd.is_some() {
                    self.ide.status
                } else {
                    0x00
                }
            }
            0x3F6 => {
                if self.hdd.is_some() {
                    self.ide.status
                } else {
                    0x00
                }
            }
            _ => 0xFF,
        }
    }

    pub fn read_ide_port16(&mut self, port: u16) -> u16 {
        if port == 0x1F0 {
            let lo = self.ide_read_data_byte();
            let hi = self.ide_read_data_byte();
            u16::from_le_bytes([lo, hi])
        } else {
            u16::from(self.read_ide_port8(port))
        }
    }

    fn ide_read_data_byte(&mut self) -> u8 {
        if self.ide.data_pos < self.ide.data_buf.len() {
            let b = self.ide.data_buf[self.ide.data_pos];
            self.ide.data_pos += 1;
            if self.ide.data_pos >= self.ide.data_buf.len() {
                self.ide.status = 0x50; // DRDY | DSC, DRQ clear
            }
            b
        } else {
            0x00
        }
    }

    pub fn write_ide_port8(&mut self, port: u16, val: u8) {
        match port {
            0x1F0 => self.ide_write_data_byte(val),
            0x1F1 => self.ide.features = val,
            0x1F2 => self.ide.sector_count = val,
            0x1F3 => self.ide.sector_num = val,
            0x1F4 => self.ide.cyl_lo = val,
            0x1F5 => self.ide.cyl_hi = val,
            0x1F6 => self.ide.drive_head = val,
            0x1F7 => self.ide_execute_cmd(val),
            0x3F6 => {
                let prev_srst = (self.ide.dev_ctrl & 0x04) != 0;
                self.ide.dev_ctrl = val;
                if prev_srst && (val & 0x04) == 0 {
                    self.ide.reset();
                }
            }
            _ => {}
        }
    }

    pub fn write_ide_port16(&mut self, port: u16, val: u16) {
        if port == 0x1F0 {
            let [lo, hi] = val.to_le_bytes();
            self.ide_write_data_byte(lo);
            self.ide_write_data_byte(hi);
        } else {
            self.write_ide_port8(port, val as u8);
        }
    }

    fn ide_write_data_byte(&mut self, val: u8) {
        if !self.ide.writing {
            return;
        }
        self.ide.data_buf.push(val);
        if self.ide.data_buf.len() >= 512 {
            let sec = self.ide.data_buf.clone();
            self.ide.data_buf.clear();
            let lba = self.ide.write_lba;
            let _ = self.hdd_write_lba(lba, 1, &sec);
            self.ide.write_lba = lba.saturating_add(1);
            self.ide.write_sectors_left = self.ide.write_sectors_left.saturating_sub(1);
            if self.ide.write_sectors_left == 0 {
                self.ide.writing = false;
                self.ide.status = 0x50;
                if (self.ide.dev_ctrl & 0x02) == 0 {
                    self.ide.irq_pending = true;
                }
            }
        }
    }

    fn ide_execute_cmd(&mut self, cmd: u8) {
        let Some(geom) = self.hdd_geom else {
            self.ide.status = 0x51; // ERR
            self.ide.error = 0x04; // ABRT
            return;
        };
        let count = if self.ide.sector_count == 0 {
            256usize
        } else {
            usize::from(self.ide.sector_count)
        };
        self.ide.error = 0;
        self.ide.writing = false;

        match cmd {
            0x20 | 0x21 => {
                // READ SECTORS
                let Some(lba) = self.ide.current_lba(&geom) else {
                    self.ide.status = 0x51;
                    self.ide.error = 0x10;
                    return;
                };
                let mut buf = vec![0u8; count * 512];
                if self.hdd_read_lba(lba, count, &mut buf).is_ok() {
                    self.ide.data_buf = buf;
                    self.ide.data_pos = 0;
                    self.ide.status = 0x58; // DRDY | DSC | DRQ
                    if (self.ide.dev_ctrl & 0x02) == 0 {
                        self.ide.irq_pending = true;
                    }
                } else {
                    self.ide.status = 0x51;
                    self.ide.error = 0x10;
                }
            }
            0x30 | 0x31 => {
                // WRITE SECTORS
                let Some(lba) = self.ide.current_lba(&geom) else {
                    self.ide.status = 0x51;
                    self.ide.error = 0x10;
                    return;
                };
                self.ide.writing = true;
                self.ide.write_lba = lba;
                self.ide.write_sectors_left = count as u16;
                self.ide.data_buf.clear();
                self.ide.status = 0x58; // DRDY | DSC | DRQ
            }
            0xEC => {
                // IDENTIFY DEVICE (512 bytes)
                let mut id = [0u16; 256];
                id[0] = 0x0040;
                id[1] = geom.cylinders;
                id[3] = geom.heads;
                id[6] = geom.sectors_per_track;
                id[49] = 0x0200; // LBA supported
                let total_lba = geom.total_sectors().min(u64::from(u32::MAX)) as u32;
                id[60] = (total_lba & 0xFFFF) as u16;
                id[61] = (total_lba >> 16) as u16;
                let mut bytes = Vec::with_capacity(512);
                for w in id {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                self.ide.data_buf = bytes;
                self.ide.data_pos = 0;
                self.ide.status = 0x58;
                if (self.ide.dev_ctrl & 0x02) == 0 {
                    self.ide.irq_pending = true;
                }
            }
            0x90 => {
                // EXECUTE DEVICE DIAGNOSTIC
                self.ide.error = 0x01;
                self.ide.status = 0x50;
            }
            0x91 | 0xEF | 0xE7 => {
                self.ide.status = 0x50;
                if (self.ide.dev_ctrl & 0x02) == 0 {
                    self.ide.irq_pending = true;
                }
            }
            _ => {
                self.ide.status = 0x51;
                self.ide.error = 0x04;
            }
        }
    }

    // ========================================================================
    // Secondary IDE/ATAPI CD-ROM ($170..=$177, $376) + Red Book CD-DA + ISO-9660
    // ========================================================================

    pub fn read_atapi_port8(&mut self, port: u16) -> u8 {
        match port {
            0x170 => self.atapi_read_data_byte(),
            0x171 => self.atapi.error,
            0x172 => self.atapi.int_reason,
            0x174 => self.atapi.byte_count_lo,
            0x175 => self.atapi.byte_count_hi,
            0x176 => self.atapi.drive_sel,
            0x177 => {
                self.atapi.irq_pending = false;
                if self.cdrom.has_disc() {
                    self.atapi.status
                } else {
                    0x00
                }
            }
            0x376 => {
                if self.cdrom.has_disc() {
                    self.atapi.status
                } else {
                    0x00
                }
            }
            _ => 0xFF,
        }
    }

    pub fn read_atapi_port16(&mut self, port: u16) -> u16 {
        if port == 0x170 {
            let lo = self.atapi_read_data_byte();
            let hi = self.atapi_read_data_byte();
            u16::from_le_bytes([lo, hi])
        } else {
            u16::from(self.read_atapi_port8(port))
        }
    }

    fn atapi_read_data_byte(&mut self) -> u8 {
        if self.atapi.data_pos < self.atapi.data_buf.len() {
            let b = self.atapi.data_buf[self.atapi.data_pos];
            self.atapi.data_pos += 1;
            if self.atapi.data_pos >= self.atapi.data_buf.len() {
                self.atapi.status = 0x50;
                self.atapi.int_reason = 0x03;
            }
            b
        } else {
            0x00
        }
    }

    pub fn write_atapi_port8(&mut self, port: u16, val: u8) {
        match port {
            0x170 => self.atapi_write_packet_byte(val),
            0x171 => self.atapi.features = val,
            0x174 => self.atapi.byte_count_lo = val,
            0x175 => self.atapi.byte_count_hi = val,
            0x176 => self.atapi.drive_sel = val,
            0x177 => self.atapi_execute_ata_cmd(val),
            0x376 => self.atapi.dev_ctrl = val,
            _ => {}
        }
    }

    pub fn write_atapi_port16(&mut self, port: u16, val: u16) {
        if port == 0x170 {
            let [lo, hi] = val.to_le_bytes();
            self.atapi_write_packet_byte(lo);
            self.atapi_write_packet_byte(hi);
        } else {
            self.write_atapi_port8(port, val as u8);
        }
    }

    fn atapi_execute_ata_cmd(&mut self, cmd: u8) {
        match cmd {
            0x08 => {
                // ATAPI DEVICE RESET
                self.atapi.byte_count_lo = 0x14;
                self.atapi.byte_count_hi = 0xEB;
                self.atapi.status = 0x50;
                self.atapi.error = 0x01;
            }
            0xA0 => {
                // PACKET
                self.atapi.packet_phase = true;
                self.atapi.packet_pos = 0;
                self.atapi.int_reason = 0x01;
                self.atapi.status = 0x58; // DRDY | DSC | DRQ
            }
            0xA1 => {
                // IDENTIFY PACKET DEVICE
                let mut id = [0u16; 256];
                id[0] = 0x8580; // ATAPI CD-ROM, 12-byte packets
                let mut bytes = Vec::with_capacity(512);
                for w in id {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                self.atapi.data_buf = bytes;
                self.atapi.data_pos = 0;
                self.atapi.byte_count_lo = 0x00;
                self.atapi.byte_count_hi = 0x02;
                self.atapi.status = 0x58;
                self.atapi.irq_pending = true;
            }
            _ => {
                self.atapi.status = 0x51;
                self.atapi.error = 0x04;
            }
        }
    }

    fn atapi_write_packet_byte(&mut self, val: u8) {
        if !self.atapi.packet_phase {
            return;
        }
        self.atapi.packet_buf[self.atapi.packet_pos] = val;
        self.atapi.packet_pos += 1;
        if self.atapi.packet_pos < 12 {
            return;
        }
        self.atapi.packet_phase = false;
        let pkt = self.atapi.packet_buf;
        self.atapi.data_buf.clear();
        self.atapi.data_pos = 0;

        match pkt[0] {
            0x00 => {
                // TEST UNIT READY
                self.atapi.status = if self.cdrom.has_disc() { 0x50 } else { 0x51 };
                self.atapi.int_reason = 0x03;
            }
            0x12 => {
                // INQUIRY
                let mut resp = vec![0u8; 36];
                resp[0] = 0x05; // CD-ROM
                resp[1] = 0x80; // Removable
                resp[4] = 31;
                resp[8..16].copy_from_slice(b"WASMULTR");
                resp[16..32].copy_from_slice(b"DOS ATAPI CDROM ");
                self.set_atapi_response(resp);
            }
            0x25 => {
                // READ CAPACITY(10)
                let total = self
                    .cdrom
                    .active_disc()
                    .map(|d| d.total_sectors().saturating_sub(1))
                    .unwrap_or(0);
                let mut resp = Vec::with_capacity(8);
                resp.extend_from_slice(&total.to_be_bytes());
                resp.extend_from_slice(&(USER_DATA_SIZE as u32).to_be_bytes());
                self.set_atapi_response(resp);
            }
            0x28 => {
                // READ(10)
                let lba = u32::from_be_bytes([pkt[2], pkt[3], pkt[4], pkt[5]]);
                let blocks = usize::from(u16::from_be_bytes([pkt[7], pkt[8]])).min(32);
                let mut out = vec![0u8; blocks * USER_DATA_SIZE];
                for i in 0..blocks {
                    let mut sec = [0u8; USER_DATA_SIZE];
                    if self
                        .cdrom
                        .read_sector_data(lba.saturating_add(i as u32), &mut sec)
                        .is_ok()
                    {
                        out[i * USER_DATA_SIZE..(i + 1) * USER_DATA_SIZE].copy_from_slice(&sec);
                    }
                }
                self.set_atapi_response(out);
            }
            0x47 => {
                // PLAY AUDIO MSF
                let start_lba =
                    (u32::from(pkt[3]) * 60 + u32::from(pkt[4])) * 75 + u32::from(pkt[5]);
                let end_lba = (u32::from(pkt[6]) * 60 + u32::from(pkt[7])) * 75 + u32::from(pkt[8]);
                self.start_cdda(start_lba.saturating_sub(150), end_lba.saturating_sub(150));
                self.atapi.status = 0x50;
                self.atapi.int_reason = 0x03;
            }
            0x4B => {
                // PAUSE / RESUME
                self.atapi.cdda_paused = (pkt[8] & 1) == 0;
                self.atapi.status = 0x50;
                self.atapi.int_reason = 0x03;
            }
            _ => {
                self.atapi.status = 0x50;
                self.atapi.int_reason = 0x03;
            }
        }
        if (self.atapi.dev_ctrl & 0x02) == 0 {
            self.atapi.irq_pending = true;
        }
    }

    fn set_atapi_response(&mut self, resp: Vec<u8>) {
        let len = resp.len().min(0xFFFF) as u16;
        self.atapi.byte_count_lo = (len & 0xFF) as u8;
        self.atapi.byte_count_hi = (len >> 8) as u8;
        self.atapi.data_buf = resp;
        self.atapi.data_pos = 0;
        self.atapi.int_reason = 0x02; // IO = 1 (to host)
        self.atapi.status = 0x58; // DRDY | DSC | DRQ
    }

    /// Starts Red Book CD-DA playback over `[start_lba, end_lba)`.
    pub fn start_cdda(&mut self, start_lba: u32, end_lba: u32) {
        if !self.cdrom.has_disc() || end_lba <= start_lba {
            self.atapi.cdda_playing = false;
            return;
        }
        self.atapi.cdda_lba = start_lba;
        self.atapi.cdda_end_lba = end_lba;
        self.atapi.cdda_sample_idx = CDDA_STEREO_SAMPLES_PER_SECTOR;
        self.atapi.cdda_playing = true;
        self.atapi.cdda_paused = false;
    }

    pub fn stop_cdda(&mut self) {
        self.atapi.cdda_playing = false;
        self.atapi.cdda_paused = false;
    }

    /// Pulls 1 stereo Red Book CD-DA sample (`44,100 Hz`) in `[-1.0, 1.0]`.
    #[inline]
    pub fn next_cdda_sample(&mut self) -> (f32, f32) {
        if !self.atapi.cdda_playing || self.atapi.cdda_paused {
            return (0.0, 0.0);
        }
        if self.atapi.cdda_sample_idx >= CDDA_STEREO_SAMPLES_PER_SECTOR {
            if self.atapi.cdda_lba >= self.atapi.cdda_end_lba {
                self.atapi.cdda_playing = false;
                return (0.0, 0.0);
            }
            let mut raw = [0u8; RAW_SECTOR_SIZE];
            let ok = self
                .cdrom
                .active_disc()
                .ok()
                .and_then(|d| d.track_at_lba(self.atapi.cdda_lba))
                .is_none_or(|t| t.mode == TrackMode::Audio)
                && self
                    .cdrom
                    .read_sector_2352(self.atapi.cdda_lba, &mut raw)
                    .is_ok();
            self.atapi.cdda_lba = self.atapi.cdda_lba.saturating_add(1);
            if !ok {
                self.atapi.cdda_playing = false;
                return (0.0, 0.0);
            }
            decode_cdda_sector_stereo(&raw, &mut self.cdda_sector_pcm);
            self.atapi.cdda_sample_idx = 0;
        }
        let (l, r) = self.cdda_sector_pcm[self.atapi.cdda_sample_idx];
        self.atapi.cdda_sample_idx += 1;
        (f32::from(l) / 32_768.0, f32::from(r) / 32_768.0)
    }

    /// Reads an ISO-9660 file by path from the mounted CD-ROM drive (`D:\`) if present.
    pub fn read_cdrom_iso_file(&mut self, path: &str) -> Option<Vec<u8>> {
        let disc = self.cdrom.active_disc_mut().ok()?;
        let clean = path.trim_start_matches(['\\', '/']);
        Iso9660Fs::read_file(disc, clean).ok()
    }

    pub fn save_state(&self) -> DosStorageState {
        DosStorageState {
            fdc: self.fdc.save_snapshot(),
            fdc_dor: self.fdc_dor,
            fdc_ccr: self.fdc_ccr,
            fdc_irq_prev: self.fdc_irq_prev,
            hdd_geom: self.hdd_geom,
            ide: self.ide.clone(),
            atapi: self.atapi.clone(),
            last_disk_status: self.last_disk_status,
            exec_name: self.exec_name.clone(),
            exec_bytes: self.exec_bytes.clone(),
        }
    }

    pub fn load_state(&mut self, st: &DosStorageState) -> Result<(), CoreError> {
        self.fdc
            .load_snapshot(&st.fdc)
            .map_err(|e| CoreError::InvalidState(e.to_string()))?;
        self.fdc_dor = st.fdc_dor;
        self.fdc_ccr = st.fdc_ccr;
        self.fdc_irq_prev = st.fdc_irq_prev;
        self.hdd_geom = st.hdd_geom;
        self.ide = st.ide.clone();
        self.atapi = st.atapi.clone();
        self.last_disk_status = st.last_disk_status;
        self.exec_name = st.exec_name.clone();
        self.exec_bytes = st.exec_bytes.clone();
        self.atapi.cdda_sample_idx = CDDA_STEREO_SAMPLES_PER_SECTOR;
        Ok(())
    }
}
