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
            let disk_type =
                u32::from_be_bytes([footer[0x3C], footer[0x3D], footer[0x3E], footer[0x3F]]);
            if disk_type != 2 {
                return Err(CoreError::InvalidMedia(format!(
                    "unsupported VHD disk_type {disk_type} (only Fixed VHD disk_type=2 is supported)"
                )));
            }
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
    #[serde(default)]
    pub read_lba: u64,
    #[serde(default)]
    pub read_sectors_left: u16,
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
            read_lba: 0,
            read_sectors_left: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub const fn master_selected(&self) -> bool {
        (self.drive_head & 0x10) == 0
    }

    fn update_taskfile_for_lba(&mut self, lba: u64, geom: &DosHddGeometry) {
        if (self.drive_head & 0x40) != 0 {
            self.sector_num = (lba & 0xFF) as u8;
            self.cyl_lo = ((lba >> 8) & 0xFF) as u8;
            self.cyl_hi = ((lba >> 16) & 0xFF) as u8;
            self.drive_head = (self.drive_head & 0xF0) | (((lba >> 24) & 0x0F) as u8);
        } else {
            let spt = u64::from(geom.sectors_per_track.max(1));
            let heads = u64::from(geom.heads.max(1));
            let sec = (lba % spt) as u8 + 1;
            let track = lba / spt;
            let head = (track % heads) as u8;
            let cyl = (track / heads) as u16;
            self.sector_num = sec;
            self.cyl_lo = (cyl & 0xFF) as u8;
            self.cyl_hi = (cyl >> 8) as u8;
            self.drive_head = (self.drive_head & 0xF0) | (head & 0x0F);
        }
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
    // SCSI sense state (`REQUEST SENSE` 0x03)
    #[serde(default)]
    pub sense_key: u8,
    #[serde(default)]
    pub asc: u8,
    #[serde(default)]
    pub ascq: u8,
    // Red Book CD-DA playback state
    pub cdda_playing: bool,
    pub cdda_paused: bool,
    #[serde(default)]
    pub cdda_completed: bool,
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
            status: 0x00, // ATAPI DRDY is clear after reset
            error: 0x01,
            dev_ctrl: 0,
            irq_pending: false,
            packet_phase: false,
            packet_buf: [0; 12],
            packet_pos: 0,
            data_buf: Vec::new(),
            data_pos: 0,
            sense_key: 0,
            asc: 0,
            ascq: 0,
            cdda_playing: false,
            cdda_paused: false,
            cdda_completed: false,
            cdda_lba: 0,
            cdda_end_lba: 0,
            cdda_sample_idx: CDDA_STEREO_SAMPLES_PER_SECTOR,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub const fn master_selected(&self) -> bool {
        (self.drive_sel & 0x10) == 0
    }
}

/// Serializable SaveState snapshot of [`DosStorage`] (excludes immutable base disk/CD images).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DosStorageState {
    pub fdc: Upd765Snapshot,
    pub fdc_dor: u8,
    pub fdc_ccr: u8,
    pub fdc_irq_prev: bool,
    #[serde(default)]
    pub fdc_cycle_accum: u64,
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
    pub fdc_cycle_accum: u64,
    /// Mirrored per-drive dirty flags (kept synced with `Upd765::drive_dirty`).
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
            fdc_cycle_accum: 0,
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
        self.fdc_cycle_accum = 0;
        self.ide.reset();
        self.atapi.reset();
        self.last_disk_status = 0;
    }

    /// Synchronizes `self.fdd_dirty` from live `Upd765::drive_dirty`.
    #[inline]
    pub fn sync_fdd_dirty(&mut self) {
        self.fdd_dirty[0] = self.fdc.drive_dirty(0);
        self.fdd_dirty[1] = self.fdc.drive_dirty(1);
    }

    /// Returns `true` when the uPD765A FDC is out of reset and executing a command or seek.
    #[inline]
    pub fn fdc_is_active(&self) -> bool {
        (self.fdc_dor & 0x04) != 0 && (self.fdc.read_msr() & 0x1F) != 0
    }

    // ========================================================================
    // Media Mount / Eject / Export / CoW Overlay APIs
    // ========================================================================

    pub fn mount_fdd(
        &mut self,
        drive: usize,
        storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        if drive >= 2 {
            return Err(CoreError::InvalidSlot(drive as u8));
        }
        if storage.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "DOS floppy image is empty",
            )));
        }
        // Share ONE live `BlockStorage` inside `Upd765` (preserving host file backing & HW/HLE sync!)
        self.fdc
            .mount_pc_disk(drive, storage)
            .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
        self.fdc.set_motor(drive, true);
        self.fdd_dirty[drive] = self.fdc.drive_dirty(drive);
        Ok(())
    }

    pub fn eject_fdd(&mut self, drive: usize) {
        if drive < 2 {
            let _ = self.fdc.flush_drive(drive);
            self.fdc.clear_drive_dirty(drive);
            let _ = self.fdc.eject_disk(drive);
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

    pub fn mount_cdrom(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        if storage_looks_like_cue_text(storage.as_mut()) {
            return Err(CoreError::InvalidMedia(String::from(
                "standalone .cue sheet requires companion .bin track files (use mount_cue_track + load_cue_manifest)",
            )));
        }
        let disc = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("invalid DOS CD-ROM image: {e}")))?;
        self.cdrom = DiscTray::with_disc(Box::new(disc));
        self.atapi.reset();
        Ok(())
    }

    pub fn swap_cdrom(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        if storage_looks_like_cue_text(storage.as_mut()) {
            return Err(CoreError::InvalidMedia(String::from(
                "standalone .cue sheet requires companion .bin track files (use mount_cue_track + swap_cue_manifest)",
            )));
        }
        let disc = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("invalid DOS CD-ROM image: {e}")))?;
        self.cdrom.mount_hot_swap(Box::new(disc));
        self.atapi.cdda_playing = false;
        self.atapi.cdda_paused = false;
        self.atapi.cdda_completed = false;
        Ok(())
    }

    pub fn mount_cue_track(&mut self, name: &str, bytes: Vec<u8>) {
        let key = name.trim().to_ascii_lowercase();
        self.staged_cue_tracks.insert(key, bytes);
    }

    fn open_staged_cue_disc(&mut self, cue_text: &str) -> Result<OpenedDisc, CoreError> {
        let sheet = parse_cue(cue_text)
            .map_err(|e| CoreError::InvalidMedia(format!("invalid .cue sheet: {e}")))?;

        // Resolve and verify all referenced tracks before draining `staged_cue_tracks`.
        let mut resolved_keys: Vec<String> = Vec::with_capacity(sheet.files.len());
        let mut use_counts: BTreeMap<String, usize> = BTreeMap::new();
        for f in &sheet.files {
            let base = f
                .filename
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(&f.filename)
                .to_ascii_lowercase();
            let full = f.filename.to_ascii_lowercase();
            let key = if self.staged_cue_tracks.contains_key(&base) {
                base
            } else if self.staged_cue_tracks.contains_key(&full) {
                full
            } else {
                return Err(CoreError::InvalidMedia(format!(
                    "missing staged .cue track '{}'",
                    f.filename
                )));
            };
            *use_counts.entry(key.clone()).or_insert(0) += 1;
            resolved_keys.push(key);
        }

        // Drain staged track buffers via `core::mem::take` so WASM linear memory isn't doubled!
        let mut staged = core::mem::take(&mut self.staged_cue_tracks);
        let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(resolved_keys.len());
        for key in resolved_keys {
            let rem = use_counts.get_mut(&key).map(|c| {
                *c = c.saturating_sub(1);
                *c
            });
            let bytes = if rem == Some(0) {
                staged.remove(&key).unwrap_or_default()
            } else {
                staged.get(&key).cloned().unwrap_or_default()
            };
            files.push(Box::new(MemoryBlockStorage::new_read_only(bytes)));
        }

        OpenedDisc::open_cue(cue_text, files)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open .cue disc: {e}")))
    }

    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        let disc = self.open_staged_cue_disc(cue_text)?;
        self.cdrom = DiscTray::with_disc(Box::new(disc));
        self.atapi.reset();
        Ok(())
    }

    /// Hot-swaps a multi-file `.cue`+`.bin` disc without resetting ATAPI/guest RAM state.
    pub fn swap_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        let disc = self.open_staged_cue_disc(cue_text)?;
        self.cdrom.mount_hot_swap(Box::new(disc));
        self.atapi.cdda_playing = false;
        self.atapi.cdda_paused = false;
        self.atapi.cdda_completed = false;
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
            media_slots::FDD_A => self.fdc.drive_dirty(0) || self.fdd_dirty[0],
            media_slots::FDD_B => self.fdc.drive_dirty(1) || self.fdd_dirty[1],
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
        for drive in 0..2 {
            if self.fdc.is_disk_mounted(drive) {
                self.fdc
                    .flush_drive(drive)
                    .map_err(|e| CoreError::InvalidState(e.to_string()))?;
                self.fdc.clear_drive_dirty(drive);
                self.fdd_dirty[drive] = false;
            }
        }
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
        let bytes = self.fdc.export_drive_image(drive).unwrap_or_default();
        self.fdc.clear_drive_dirty(drive);
        self.fdd_dirty[drive] = false;
        bytes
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
            0x3F4 => {
                if (self.fdc_dor & 0x04) == 0 {
                    0x00 // Controller held in reset
                } else {
                    self.fdc.read_msr()
                }
            }
            0x3F5 => {
                if (self.fdc_dor & 0x04) == 0 {
                    0x00
                } else {
                    self.fdc.read_data()
                }
            }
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
                let was_reset = (self.fdc_dor & 0x04) == 0;
                let now_reset = (val & 0x04) == 0;
                self.fdc_dor = val;
                if now_reset {
                    // Hold controller in reset while DOR bit 2 == 0
                    self.fdc.reset();
                } else if was_reset {
                    // DOR bit 2 transitioned 0 -> 1: hardware /RESET release fires IRQ 6 + 4x 0xC0..=0xC3!
                    self.fdc.hardware_reset();
                }
                self.fdc.set_motor(0, (val & 0x10) != 0);
                self.fdc.set_motor(1, (val & 0x20) != 0);
            }
            0x3F5 => {
                if (self.fdc_dor & 0x04) != 0 {
                    self.fdc.write_data(val);
                    self.sync_fdd_dirty();
                }
            }
            0x3F7 => self.fdc_ccr = val & 0x03,
            _ => {}
        }
    }

    pub fn fdd_geometry(&self, drive: usize) -> DiskGeometry {
        self.fdc.drive_geometry(drive).unwrap_or(GEOM_DOS_1440K)
    }

    /// Reads `count` sectors from FDD `drive` (`0` or `1`) at CHS `(cyl, head, sec_1based)`
    /// directly from the live `BlockStorage` inside `Upd765`.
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
        if sec_1based == 0
            || sec_1based > geom.sectors_per_track
            || head >= geom.sides
            || cyl >= u16::from(geom.tracks)
        {
            self.last_disk_status = 0x04; // Sector not found
            return Err(0x04);
        }
        let sec_size = usize::from(geom.sector_size);
        let spt = usize::from(geom.sectors_per_track);
        let sides = usize::from(geom.sides);
        let total_secs = usize::from(geom.tracks) * sides * spt;
        let start_lba =
            ((usize::from(cyl) * sides) + usize::from(head)) * spt + usize::from(sec_1based - 1);
        let max_by_buf = out.len() / sec_size;
        let sectors_to_read = count.min(max_by_buf);
        if start_lba + sectors_to_read > total_secs {
            self.last_disk_status = 0x04;
            return Err(0x04);
        }
        for k in 0..sectors_to_read {
            let lba = start_lba + k;
            let s = (lba % spt) as u8 + 1;
            let track_side = lba / spt;
            let h = (track_side % sides) as u8;
            let c = (track_side / sides) as u8;
            self.fdc
                .read_drive_chs(drive, c, h, s, &mut out[k * sec_size..(k + 1) * sec_size])
                .map_err(|_| {
                    self.last_disk_status = 0x04;
                    0x04u8
                })?;
        }
        self.last_disk_status = 0;
        Ok(sectors_to_read * sec_size)
    }

    /// Writes `count` sectors to FDD `drive` (`0` or `1`) at CHS `(cyl, head, sec_1based)`
    /// directly into the live `BlockStorage` inside `Upd765` (100% synced with hardware FDC!).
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
        if sec_1based == 0
            || sec_1based > geom.sectors_per_track
            || head >= geom.sides
            || cyl >= u16::from(geom.tracks)
        {
            self.last_disk_status = 0x04;
            return Err(0x04);
        }
        let sec_size = usize::from(geom.sector_size);
        let spt = usize::from(geom.sectors_per_track);
        let sides = usize::from(geom.sides);
        let total_secs = usize::from(geom.tracks) * sides * spt;
        let start_lba =
            ((usize::from(cyl) * sides) + usize::from(head)) * spt + usize::from(sec_1based - 1);
        let max_by_buf = data.len() / sec_size;
        let sectors_to_write = count.min(max_by_buf);
        if start_lba + sectors_to_write > total_secs {
            self.last_disk_status = 0x04;
            return Err(0x04);
        }
        for k in 0..sectors_to_write {
            let lba = start_lba + k;
            let s = (lba % spt) as u8 + 1;
            let track_side = lba / spt;
            let h = (track_side % sides) as u8;
            let c = (track_side / sides) as u8;
            self.fdc
                .write_drive_chs(drive, c, h, s, &data[k * sec_size..(k + 1) * sec_size])
                .map_err(|_| {
                    self.last_disk_status = 0x04;
                    0x04u8
                })?;
        }
        self.fdd_dirty[drive] = self.fdc.drive_dirty(drive);
        self.last_disk_status = 0;
        Ok(sectors_to_write * sec_size)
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
        let present = self.hdd.is_some() && self.ide.master_selected();
        match port {
            0x1F0 => {
                if present {
                    self.ide_read_data_byte()
                } else {
                    0xFF
                }
            }
            0x1F1 => {
                if present {
                    self.ide.error
                } else {
                    0x00
                }
            }
            0x1F2 => self.ide.sector_count,
            0x1F3 => self.ide.sector_num,
            0x1F4 => self.ide.cyl_lo,
            0x1F5 => self.ide.cyl_hi,
            0x1F6 => self.ide.drive_head,
            0x1F7 => {
                self.ide.irq_pending = false;
                if present {
                    self.ide.status
                } else {
                    0x00
                }
            }
            0x3F6 => {
                if present {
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
            let lo = self.read_ide_port8(0x1F0);
            let hi = self.read_ide_port8(0x1F0);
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
                if self.ide.read_sectors_left > 0 {
                    self.ide.read_sectors_left -= 1;
                    self.ide.sector_count = self.ide.sector_count.wrapping_sub(1);
                    if self.ide.read_sectors_left > 0 {
                        let next_lba = self.ide.read_lba.saturating_add(1);
                        self.ide.read_lba = next_lba;
                        if let Some(geom) = self.hdd_geom {
                            self.ide.update_taskfile_for_lba(next_lba, &geom);
                        }
                        let mut sec = vec![0u8; 512];
                        if self.hdd_read_lba(next_lba, 1, &mut sec).is_ok() {
                            self.ide.data_buf = sec;
                            self.ide.data_pos = 0;
                            self.ide.status = 0x58; // DRDY | DSC | DRQ
                            if (self.ide.dev_ctrl & 0x02) == 0 {
                                self.ide.irq_pending = true;
                            }
                        } else {
                            self.ide.read_sectors_left = 0;
                            self.ide.status = 0x51;
                            self.ide.error = 0x10;
                        }
                    } else {
                        self.ide.status = 0x50; // DRDY | DSC, DRQ clear
                    }
                } else {
                    self.ide.status = 0x50; // DRDY | DSC, DRQ clear
                }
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
        if !self.ide.writing || !self.ide.master_selected() {
            return;
        }
        self.ide.data_buf.push(val);
        if self.ide.data_buf.len() >= 512 {
            let sec = core::mem::take(&mut self.ide.data_buf);
            let lba = self.ide.write_lba;
            let _ = self.hdd_write_lba(lba, 1, &sec);
            self.ide.write_sectors_left = self.ide.write_sectors_left.saturating_sub(1);
            self.ide.sector_count = self.ide.sector_count.wrapping_sub(1);
            if self.ide.write_sectors_left > 0 {
                let next_lba = lba.saturating_add(1);
                self.ide.write_lba = next_lba;
                if let Some(geom) = self.hdd_geom {
                    self.ide.update_taskfile_for_lba(next_lba, &geom);
                }
                self.ide.status = 0x58; // DRDY | DSC | DRQ ready for next 512 B sector
            } else {
                self.ide.writing = false;
                self.ide.status = 0x50;
            }
            // ATA PIO raises IRQ 14 once after EVERY 512 B sector!
            if (self.ide.dev_ctrl & 0x02) == 0 {
                self.ide.irq_pending = true;
            }
        }
    }

    fn ide_execute_cmd(&mut self, cmd: u8) {
        // Gate all Primary IDE commands on Master bit (no phantom Slave!)
        if !self.ide.master_selected() {
            return;
        }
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
        self.ide.read_sectors_left = 0;

        match cmd {
            0x20 | 0x21 => {
                // READ SECTORS (multi-sector PIO: 1 sector + 1 IRQ 14 per 512 B!)
                let Some(lba) = self.ide.current_lba(&geom) else {
                    self.ide.status = 0x51;
                    self.ide.error = 0x10;
                    return;
                };
                let mut buf = vec![0u8; 512];
                if self.hdd_read_lba(lba, 1, &mut buf).is_ok() {
                    self.ide.data_buf = buf;
                    self.ide.data_pos = 0;
                    self.ide.read_lba = lba;
                    self.ide.read_sectors_left = count as u16;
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
                // WRITE SECTORS (multi-sector PIO: 1 IRQ 14 per completed 512 B sector)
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
        let master = self.atapi.master_selected();
        match port {
            0x170 => {
                if master {
                    self.atapi_read_data_byte()
                } else {
                    0xFF
                }
            }
            0x171 => {
                if master {
                    self.atapi.error
                } else {
                    0x00
                }
            }
            0x172 => self.atapi.int_reason,
            0x174 => {
                if master {
                    self.atapi.byte_count_lo
                } else {
                    0x00
                }
            }
            0x175 => {
                if master {
                    self.atapi.byte_count_hi
                } else {
                    0x00
                }
            }
            0x176 => self.atapi.drive_sel,
            0x177 => {
                self.atapi.irq_pending = false;
                // Keep Master ATAPI CD-ROM visible even when tray is empty; Slave returns 0x00!
                if master {
                    self.atapi.status
                } else {
                    0x00
                }
            }
            0x376 => {
                if master {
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
            let lo = self.read_atapi_port8(0x170);
            let hi = self.read_atapi_port8(0x170);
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
            0x376 => {
                let prev_srst = (self.atapi.dev_ctrl & 0x04) != 0;
                self.atapi.dev_ctrl = val;
                if prev_srst && (val & 0x04) == 0 {
                    self.atapi.byte_count_lo = 0x14;
                    self.atapi.byte_count_hi = 0xEB;
                    self.atapi.int_reason = 0x01;
                    self.atapi.status = 0x00;
                    self.atapi.error = 0x01;
                    self.atapi.packet_phase = false;
                }
            }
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
        if !self.atapi.master_selected() {
            return;
        }
        match cmd {
            0x08 => {
                // ATAPI DEVICE RESET: signature 0x14/0xEB and status = 0x00 (DRDY clear!)
                self.atapi.byte_count_lo = 0x14;
                self.atapi.byte_count_hi = 0xEB;
                self.atapi.int_reason = 0x01;
                self.atapi.status = 0x00;
                self.atapi.error = 0x01;
                self.atapi.packet_phase = false;
                self.atapi.packet_pos = 0;
                self.atapi.data_buf.clear();
                self.atapi.data_pos = 0;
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
                if (self.atapi.dev_ctrl & 0x02) == 0 {
                    self.atapi.irq_pending = true;
                }
            }
            0xEC => {
                // ATA IDENTIFY DEVICE on ATAPI aborts with signature 0x14/0xEB
                self.atapi.byte_count_lo = 0x14;
                self.atapi.byte_count_hi = 0xEB;
                self.atapi.status = 0x51;
                self.atapi.error = 0x04;
            }
            _ => {
                self.atapi.status = 0x51;
                self.atapi.error = 0x04;
            }
        }
    }

    fn set_atapi_sense(&mut self, key: u8, asc: u8, ascq: u8) {
        self.atapi.sense_key = key;
        self.atapi.asc = asc;
        self.atapi.ascq = ascq;
        self.atapi.error = ((key & 0x0F) << 4) | 0x04;
        self.atapi.status = 0x51; // DRDY | DSC | ERR
        self.atapi.int_reason = 0x03;
    }

    fn clear_atapi_sense(&mut self) {
        self.atapi.sense_key = 0;
        self.atapi.asc = 0;
        self.atapi.ascq = 0;
        self.atapi.error = 0;
    }

    fn atapi_write_packet_byte(&mut self, val: u8) {
        if !self.atapi.packet_phase || !self.atapi.master_selected() {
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
                if self.cdrom.has_disc() {
                    self.clear_atapi_sense();
                    self.atapi.status = 0x50;
                    self.atapi.int_reason = 0x03;
                } else {
                    self.set_atapi_sense(0x02, 0x3A, 0x00); // NOT READY / MEDIUM NOT PRESENT
                }
            }
            0x03 => {
                // REQUEST SENSE
                let mut resp = vec![0u8; 18];
                resp[0] = 0x70; // Current error, fixed format
                resp[2] = self.atapi.sense_key & 0x0F;
                resp[7] = 10; // Additional sense length
                resp[12] = self.atapi.asc;
                resp[13] = self.atapi.ascq;
                self.clear_atapi_sense();
                let alloc_len = usize::from(pkt[4]);
                if alloc_len > 0 && alloc_len < resp.len() {
                    resp.truncate(alloc_len);
                }
                self.set_atapi_response(resp);
            }
            0x12 => {
                // INQUIRY
                let mut resp = vec![0u8; 36];
                resp[0] = 0x05; // CD-ROM
                resp[1] = 0x80; // Removable
                resp[4] = 31;
                resp[8..16].copy_from_slice(b"WASMULTR");
                resp[16..32].copy_from_slice(b"DOS ATAPI CDROM ");
                let alloc_len = usize::from(pkt[4]);
                if alloc_len > 0 && alloc_len < resp.len() {
                    resp.truncate(alloc_len);
                }
                self.clear_atapi_sense();
                self.set_atapi_response(resp);
            }
            0x25 => {
                // READ CAPACITY(10)
                if !self.cdrom.has_disc() {
                    self.set_atapi_sense(0x02, 0x3A, 0x00);
                } else {
                    let total = self
                        .cdrom
                        .active_disc()
                        .map(|d| d.total_sectors().saturating_sub(1))
                        .unwrap_or(0);
                    let mut resp = Vec::with_capacity(8);
                    resp.extend_from_slice(&total.to_be_bytes());
                    resp.extend_from_slice(&(USER_DATA_SIZE as u32).to_be_bytes());
                    self.clear_atapi_sense();
                    self.set_atapi_response(resp);
                }
            }
            0x28 => {
                // READ(10)
                if !self.cdrom.has_disc() {
                    self.set_atapi_sense(0x02, 0x3A, 0x00);
                } else {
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
                    self.clear_atapi_sense();
                    self.set_atapi_response(out);
                }
            }
            0x42 => {
                // READ SUB-CHANNEL (CD Current Position format 0x01)
                if !self.cdrom.has_disc() {
                    self.set_atapi_sense(0x02, 0x3A, 0x00);
                } else {
                    let msf = (pkt[1] & 0x02) != 0;
                    let subq = (pkt[2] & 0x40) != 0;
                    let alloc_len = usize::from(u16::from_be_bytes([pkt[7], pkt[8]]));
                    let audio_status = if self.atapi.cdda_playing {
                        if self.atapi.cdda_paused {
                            0x12
                        } else {
                            0x11
                        }
                    } else if self.atapi.cdda_completed {
                        0x13
                    } else {
                        0x15
                    };
                    let mut resp = if subq {
                        let mut r = vec![0u8; 16];
                        r[1] = audio_status;
                        r[2..4].copy_from_slice(&12u16.to_be_bytes());
                        r[4] = 0x01; // CD Current Position
                        let cur_lba = self.atapi.cdda_lba;
                        let (adr_ctrl, trk_num, rel_lba) = self
                            .cdrom
                            .active_disc()
                            .ok()
                            .and_then(|d| d.track_at_lba(cur_lba))
                            .map(|t| {
                                let ac = if t.mode == TrackMode::Audio {
                                    0x10
                                } else {
                                    0x14
                                };
                                (ac, t.number, cur_lba.saturating_sub(t.index1_lba))
                            })
                            .unwrap_or((0x10, 1, 0));
                        r[5] = adr_ctrl;
                        r[6] = trk_num;
                        r[7] = 1; // index 1
                        r[8..12].copy_from_slice(&encode_scsi_addr(cur_lba, msf, true));
                        r[12..16].copy_from_slice(&encode_scsi_addr(rel_lba, msf, false));
                        r
                    } else {
                        vec![0x00, audio_status, 0x00, 0x00]
                    };
                    if alloc_len > 0 && alloc_len < resp.len() {
                        resp.truncate(alloc_len);
                    }
                    self.clear_atapi_sense();
                    self.set_atapi_response(resp);
                }
            }
            0x43 => {
                // READ TOC / PMA / ATIP
                let Ok(disc) = self.cdrom.active_disc() else {
                    self.set_atapi_sense(0x02, 0x3A, 0x00);
                    if (self.atapi.dev_ctrl & 0x02) == 0 {
                        self.atapi.irq_pending = true;
                    }
                    return;
                };
                let msf = (pkt[1] & 0x02) != 0;
                let start_track = pkt[6];
                let alloc_len = usize::from(u16::from_be_bytes([pkt[7], pkt[8]]));
                let toc = disc.toc();
                let mut entries: Vec<[u8; 8]> = Vec::new();
                for trk in toc.tracks() {
                    if start_track == 0 || trk.number >= start_track {
                        let ac = if trk.mode == TrackMode::Audio {
                            0x10
                        } else {
                            0x14
                        };
                        let addr = encode_scsi_addr(trk.index1_lba, msf, true);
                        entries.push([
                            0x00, ac, trk.number, 0x00, addr[0], addr[1], addr[2], addr[3],
                        ]);
                    }
                }
                // Lead-Out descriptor (`0xAA`)
                let lo_addr = encode_scsi_addr(toc.total_sectors, msf, true);
                entries.push([
                    0x00, 0x10, 0xAA, 0x00, lo_addr[0], lo_addr[1], lo_addr[2], lo_addr[3],
                ]);
                let data_len = (2 + entries.len() * 8) as u16;
                let mut resp = Vec::with_capacity(4 + entries.len() * 8);
                resp.extend_from_slice(&data_len.to_be_bytes());
                resp.push(toc.first_track());
                resp.push(toc.last_track());
                for e in entries {
                    resp.extend_from_slice(&e);
                }
                if alloc_len > 0 && alloc_len < resp.len() {
                    resp.truncate(alloc_len);
                }
                self.clear_atapi_sense();
                self.set_atapi_response(resp);
            }
            0x47 => {
                // PLAY AUDIO MSF
                if !self.cdrom.has_disc() {
                    self.set_atapi_sense(0x02, 0x3A, 0x00);
                } else {
                    let start_lba =
                        (u32::from(pkt[3]) * 60 + u32::from(pkt[4])) * 75 + u32::from(pkt[5]);
                    let end_lba =
                        (u32::from(pkt[6]) * 60 + u32::from(pkt[7])) * 75 + u32::from(pkt[8]);
                    self.start_cdda(start_lba.saturating_sub(150), end_lba.saturating_sub(150));
                    self.clear_atapi_sense();
                    self.atapi.status = 0x50;
                    self.atapi.int_reason = 0x03;
                }
            }
            0x4B => {
                // PAUSE / RESUME
                self.atapi.cdda_paused = (pkt[8] & 1) == 0;
                self.clear_atapi_sense();
                self.atapi.status = 0x50;
                self.atapi.int_reason = 0x03;
            }
            _ => {
                self.set_atapi_sense(0x05, 0x20, 0x00); // ILLEGAL REQUEST / INVALID COMMAND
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
        self.atapi.cdda_completed = false;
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
                self.atapi.cdda_completed = true;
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
            fdc_cycle_accum: self.fdc_cycle_accum,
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
        self.fdc_cycle_accum = st.fdc_cycle_accum;
        self.hdd_geom = st.hdd_geom;
        self.ide = st.ide.clone();
        self.atapi = st.atapi.clone();
        self.last_disk_status = st.last_disk_status;
        self.exec_name = st.exec_name.clone();
        self.exec_bytes = st.exec_bytes.clone();
        self.sync_fdd_dirty();

        // Preserve `cdda_sample_idx` and re-decode the currently active CD-DA sector for bit-exact split-run audio!
        if (self.atapi.cdda_playing || self.atapi.cdda_paused)
            && self.atapi.cdda_sample_idx < CDDA_STEREO_SAMPLES_PER_SECTOR
        {
            let cur_lba = self.atapi.cdda_lba.saturating_sub(1);
            let mut raw = [0u8; RAW_SECTOR_SIZE];
            let ok = self
                .cdrom
                .active_disc()
                .ok()
                .and_then(|d| d.track_at_lba(cur_lba))
                .is_none_or(|t| t.mode == TrackMode::Audio)
                && self.cdrom.read_sector_2352(cur_lba, &mut raw).is_ok();
            if ok {
                decode_cdda_sector_stereo(&raw, &mut self.cdda_sector_pcm);
            } else {
                self.cdda_sector_pcm.fill((0, 0));
                self.atapi.cdda_sample_idx = CDDA_STEREO_SAMPLES_PER_SECTOR;
            }
        }
        Ok(())
    }
}

#[inline]
fn encode_scsi_addr(lba: u32, msf: bool, add_pregap: bool) -> [u8; 4] {
    if msf {
        let total = if add_pregap {
            lba.saturating_add(150)
        } else {
            lba
        };
        let f = (total % 75) as u8;
        let s = ((total / 75) % 60) as u8;
        let m = (total / (75 * 60)).min(255) as u8;
        [0x00, m, s, f]
    } else {
        lba.to_be_bytes()
    }
}

/// Detects standalone `.cue` text sheets so `mount_cdrom`/`swap_cdrom` never silently treat a
/// 2048-byte-multiple `.cue` file as a raw ISO image (`WH-14b`).
fn storage_looks_like_cue_text(storage: &mut dyn BlockStorage) -> bool {
    let len = storage.len();
    if len == 0 || len > 65_536 {
        return false;
    }
    let mut sample = vec![0u8; (len as usize).min(4096)];
    if storage.read_at(0, &mut sample).is_err() {
        return false;
    }
    let trimmed = sample.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&sample);
    let Ok(text) = core::str::from_utf8(trimmed) else {
        return false;
    };
    let mut has_file = false;
    let mut has_track = false;
    for line in text.lines() {
        let up = line.trim_start().to_ascii_uppercase();
        if up.starts_with("FILE ") {
            has_file = true;
        } else if up.starts_with("TRACK ") {
            has_track = true;
        }
    }
    has_file && has_track
}
