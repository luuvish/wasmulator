// SPDX-License-Identifier: MIT
//! Complete clean-room Fujitsu FM Towns storage subsystem:
//! - **Slot `0` (CD-ROM)**: Towns CDC Command Controller (`$04C0..=$04CE`) reusing
//!   `wasmulator-cdrom-drive::{DiscTray, OpenedDisc, parse_cue, read_cdda_sector_stereo}`
//!   supporting `.cue`/`.bin`, `.chd`, `.iso`, Mode 1/2/Raw reads, TOC, SubQ, Red Book CD-DA,
//!   and runtime hot-swap.
//! - **Slots `1` & `2` (FDD0 / FDD1)**: Dual 3.5" Floppy Drives (`$0200..=$0208`) reusing
//!   `wasmulator-fdc-disk::Upd765::mount_pc_disk` for writable `.bin` (`1.23 MiB` / `1.44 MiB` /
//!   `720 KiB` / `640 KiB`), `.d88` (multi-disk), and `.fdi` (Anex86 4096 B header).
//! - **Slot `3` (SCSI HDD0)**: MB89352-compatible SCSI controller (`$0C30..=$0C36`) backed by
//!   immutable base + sparse 4 KiB [`CowBlockStorage`] (`WCOV` v1) supporting `.hdi` (Anex86
//!   4096 B header) and raw `.hd0` hard disk images.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{
    bcd_to_u8, parse_cue, read_cdda_sector_stereo, u8_to_bcd, DiscTray, Msf, OpenedDisc,
    TraySnapshot, CDDA_STEREO_SAMPLES_PER_SECTOR, RAW_SECTOR_SIZE, USER_DATA_SIZE,
};
use wasmulator_core_api::{BlockStorage, CoreError, MemoryBlockStorage, StorageError};
use wasmulator_fdc_disk::{Upd765, Upd765MediaKind, Upd765Snapshot, GEOM_FMTOWNS_1230K};

use crate::cow::{CowBlockStorage, CowOverlayStats};
use crate::profile::media_slots;

/// SCSI HDD geometry and container header offset (`.hdi` Anex86 4096 B vs raw `.hd0`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScsiHddGeometry {
    pub header_bytes: u64,
    pub data_bytes: u64,
    pub sector_size: u16,
    pub total_sectors: u64,
}

/// Probes Anex86 `.hdi` (4096 B header) or raw `.hd0` SCSI hard disk image geometry.
pub fn probe_scsi_hdd_geometry(
    storage: &mut dyn BlockStorage,
) -> Result<ScsiHddGeometry, CoreError> {
    let total = storage.len();
    if total < 512 {
        return Err(CoreError::InvalidMedia(format!(
            "SCSI HDD image too small ({total} bytes)"
        )));
    }

    let mut hdr = [0u8; 32];
    storage.read_exact_at(0, &mut hdr)?;

    // Anex86 `.hdi`: dummy=0, header_size=4096, LE u32 fields at 0x00..0x20
    if total >= 4096 + 512 {
        let dummy = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let header_size = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as u64;
        let hdd_size = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as u64;
        let sector_size = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as u16;
        if dummy == 0
            && header_size == 4096
            && (sector_size == 256
                || sector_size == 512
                || sector_size == 1024
                || sector_size == 2048)
            && header_size + hdd_size <= total
        {
            let data_bytes = if hdd_size > 0 {
                hdd_size
            } else {
                total - header_size
            };
            return Ok(ScsiHddGeometry {
                header_bytes: header_size,
                data_bytes,
                sector_size,
                total_sectors: data_bytes / u64::from(sector_size),
            });
        }
    }

    // Raw `.hd0` (512-byte sectors)
    let sector_size = 512u16;
    Ok(ScsiHddGeometry {
        header_bytes: 0,
        data_bytes: (total / 512) * 512,
        sector_size,
        total_sectors: total / 512,
    })
}

/// Towns CDC Controller SaveState snapshot (excludes mounted disc bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TownsCdcSnapshot {
    pub tray: TraySnapshot,
    pub param_fifo: Vec<u8>,
    pub status_fifo: Vec<u8>,
    pub data_fifo: Vec<u8>,
    pub data_pos: usize,
    pub irq_enable: bool,
    pub dma_enable: bool,
    pub mei_flag: bool,
    pub dei_flag: bool,
    pub dma_ready: bool,
    pub cur_lba: u32,
    pub end_lba: u32,
    pub read_raw: bool,
    pub cdda_playing: bool,
    pub cdda_paused: bool,
    pub cdda_lba: u32,
    pub cdda_end_lba: u32,
    pub cdda_sample_idx: usize,
    pub cdda_sector_valid: bool,
}

/// Clean-room Fujitsu FM Towns CD-ROM CDC Controller (`$04C0..=$04CE`).
pub struct TownsCdc {
    pub tray: DiscTray,
    pub staged_cue_tracks: Vec<(String, Vec<u8>)>,
    pub param_fifo: VecDeque<u8>,
    pub status_fifo: VecDeque<u8>,
    pub data_fifo: Vec<u8>,
    pub data_pos: usize,
    pub irq_enable: bool,
    pub dma_enable: bool,
    pub mei_flag: bool,
    pub dei_flag: bool,
    pub dma_ready: bool,
    pub cur_lba: u32,
    pub end_lba: u32,
    pub read_raw: bool,
    pub cdda_playing: bool,
    pub cdda_paused: bool,
    pub cdda_lba: u32,
    pub cdda_end_lba: u32,
    pub cdda_sector_buf: [(i16, i16); CDDA_STEREO_SAMPLES_PER_SECTOR],
    pub cdda_sample_idx: usize,
    pub cdda_sector_valid: bool,
}

impl Default for TownsCdc {
    fn default() -> Self {
        Self::new()
    }
}

impl TownsCdc {
    pub fn new() -> Self {
        Self {
            tray: DiscTray::new(),
            staged_cue_tracks: Vec::new(),
            param_fifo: VecDeque::with_capacity(16),
            status_fifo: VecDeque::with_capacity(32),
            data_fifo: Vec::new(),
            data_pos: 0,
            irq_enable: true,
            dma_enable: false,
            mei_flag: false,
            dei_flag: false,
            dma_ready: false,
            cur_lba: 0,
            end_lba: 0,
            read_raw: false,
            cdda_playing: false,
            cdda_paused: false,
            cdda_lba: 0,
            cdda_end_lba: 0,
            cdda_sector_buf: [(0i16, 0i16); CDDA_STEREO_SAMPLES_PER_SECTOR],
            cdda_sample_idx: 0,
            cdda_sector_valid: false,
        }
    }

    pub fn reset(&mut self) {
        self.param_fifo.clear();
        self.status_fifo.clear();
        self.data_fifo.clear();
        self.data_pos = 0;
        self.irq_enable = true;
        self.dma_enable = false;
        self.mei_flag = false;
        self.dei_flag = false;
        self.dma_ready = false;
        self.cur_lba = 0;
        self.end_lba = 0;
        self.read_raw = false;
        self.cdda_playing = false;
        self.cdda_paused = false;
        self.cdda_lba = 0;
        self.cdda_end_lba = 0;
        self.cdda_sample_idx = 0;
        self.cdda_sector_valid = false;
    }

    #[inline]
    pub fn has_disc(&self) -> bool {
        self.tray.has_disc()
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.irq_enable && (self.mei_flag || self.dei_flag)
    }

    #[inline]
    pub const fn drq_pending(&self) -> bool {
        self.dma_ready && self.data_pos < self.data_fifo.len()
    }

    pub fn mount_storage(&mut self, storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let disc = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("FM Towns CD-ROM open failed: {e}")))?;
        self.tray = DiscTray::with_disc(Box::new(disc));
        self.cdda_playing = false;
        self.cdda_sector_valid = false;
        Ok(())
    }

    pub fn swap_storage(&mut self, storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let disc = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("FM Towns CD-ROM swap failed: {e}")))?;
        self.tray.mount_hot_swap(Box::new(disc));
        self.cdda_playing = false;
        self.cdda_sector_valid = false;
        Ok(())
    }

    pub fn stage_cue_track(&mut self, name: String, bytes: Vec<u8>) {
        if let Some(entry) = self
            .staged_cue_tracks
            .iter_mut()
            .find(|(n, _)| n.eq_ignore_ascii_case(&name))
        {
            entry.1 = bytes;
        } else {
            self.staged_cue_tracks.push((name, bytes));
        }
    }

    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        let sheet = parse_cue(cue_text)
            .map_err(|e| CoreError::InvalidMedia(format!("invalid FM Towns .cue sheet: {e}")))?;
        let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(sheet.files.len());
        for cue_file in &sheet.files {
            let fname = cue_file
                .filename
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(&cue_file.filename);
            let found = self
                .staged_cue_tracks
                .iter()
                .find(|(n, _)| {
                    let base = n.rsplit(['/', '\\']).next().unwrap_or(n);
                    base.eq_ignore_ascii_case(fname) || n.eq_ignore_ascii_case(&cue_file.filename)
                })
                .ok_or_else(|| {
                    CoreError::InvalidMedia(format!(
                        "missing staged FM Towns .cue track file '{fname}'"
                    ))
                })?;
            files.push(Box::new(MemoryBlockStorage::new_read_only(found.1.clone())));
        }
        let disc = OpenedDisc::open_cue(cue_text, files)
            .map_err(|e| CoreError::InvalidMedia(format!("FM Towns .cue load failed: {e}")))?;
        self.tray = DiscTray::with_disc(Box::new(disc));
        self.cdda_playing = false;
        self.cdda_sector_valid = false;
        Ok(())
    }

    pub fn eject(&mut self) {
        self.tray.eject();
        self.cdda_playing = false;
        self.cdda_sector_valid = false;
    }

    /// Reads 1 user-data sector (`2048` B) directly (used by HLE BIOS IPL & `INT 93h`).
    pub fn read_sector_2048(
        &mut self,
        lba: u32,
        out: &mut [u8; USER_DATA_SIZE],
    ) -> Result<(), CoreError> {
        self.tray
            .read_sector_data(lba, out)
            .map_err(|e| CoreError::InvalidMedia(format!("CD-ROM read LBA {lba} failed: {e}")))
    }

    /// Pulls the next stereo Red Book CD-DA `i16` sample pair at `44,100 Hz` (zero allocation).
    pub fn next_cdda_sample(&mut self) -> (i16, i16) {
        if !self.cdda_playing || self.cdda_paused || !self.tray.has_disc() {
            return (0, 0);
        }
        if !self.cdda_sector_valid || self.cdda_sample_idx >= CDDA_STEREO_SAMPLES_PER_SECTOR {
            if self.cdda_lba > self.cdda_end_lba {
                self.cdda_playing = false;
                self.cdda_sector_valid = false;
                return (0, 0);
            }
            let lba = self.cdda_lba;
            let loaded = match self.tray.active_disc_mut() {
                Ok(disc) => read_cdda_sector_stereo(disc, lba, &mut self.cdda_sector_buf).is_ok(),
                Err(_) => false,
            };
            if !loaded {
                self.cdda_playing = false;
                self.cdda_sector_valid = false;
                return (0, 0);
            }
            self.cdda_lba = self.cdda_lba.wrapping_add(1);
            self.cdda_sample_idx = 0;
            self.cdda_sector_valid = true;
        }
        let sample = self.cdda_sector_buf[self.cdda_sample_idx];
        self.cdda_sample_idx += 1;
        sample
    }

    /// Reads one byte from CDC data FIFO (for DMAC Ch3 or PIO).
    #[inline]
    pub fn dma_read_byte(&mut self) -> Option<u8> {
        if self.data_pos < self.data_fifo.len() {
            let b = self.data_fifo[self.data_pos];
            self.data_pos += 1;
            if self.data_pos >= self.data_fifo.len() {
                self.dma_ready = false;
                self.dei_flag = true;
            }
            Some(b)
        } else {
            self.dma_ready = false;
            None
        }
    }

    fn push_status(&mut self, s0: u8, s1: u8, s2: u8, s3: u8) {
        self.status_fifo.clear();
        self.status_fifo.push_back(s0);
        self.status_fifo.push_back(s1);
        self.status_fifo.push_back(s2);
        self.status_fifo.push_back(s3);
        self.mei_flag = true;
    }

    fn parse_bcd_msf(m: u8, s: u8, f: u8) -> u32 {
        let min = bcd_to_u8(m).unwrap_or(m);
        let sec = bcd_to_u8(s).unwrap_or(s);
        let frm = bcd_to_u8(f).unwrap_or(f);
        Msf::new(min, sec, frm)
            .ok()
            .and_then(Msf::to_lba)
            .unwrap_or(0)
    }

    fn exec_command(&mut self, cmd: u8) {
        let mut p = [0u8; 8];
        for slot in &mut p {
            *slot = self.param_fifo.pop_front().unwrap_or(0);
        }
        let op = cmd & 0x9F;
        match op {
            0x00 => {
                // Seek MSF
                self.cur_lba = Self::parse_bcd_msf(p[0], p[1], p[2]);
                self.push_status(0x00, 0x00, 0x00, 0x00);
            }
            0x01..=0x03 => {
                // Read Mode 2 / Mode 1 / Raw
                let start_lba = Self::parse_bcd_msf(p[0], p[1], p[2]);
                let end_lba = Self::parse_bcd_msf(p[3], p[4], p[5]).max(start_lba);
                let count = (end_lba - start_lba + 1).min(32); // Guard single transfer <= 64 KiB
                self.cur_lba = start_lba;
                self.end_lba = start_lba + count - 1;
                self.read_raw = op == 0x03;

                self.data_fifo.clear();
                self.data_pos = 0;

                if !self.tray.has_disc() {
                    self.push_status(0x21, 0x08, 0x00, 0x00); // Drive not ready / no disc
                    return;
                }

                let mut ok = true;
                for lba in start_lba..=self.end_lba {
                    if self.read_raw {
                        let mut raw = [0u8; RAW_SECTOR_SIZE];
                        if self.tray.read_sector_2352(lba, &mut raw).is_ok() {
                            self.data_fifo.extend_from_slice(&raw);
                        } else {
                            ok = false;
                            break;
                        }
                    } else {
                        let mut sec = [0u8; USER_DATA_SIZE];
                        if self.tray.read_sector_data(lba, &mut sec).is_ok() {
                            self.data_fifo.extend_from_slice(&sec);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    self.dma_ready = !self.data_fifo.is_empty();
                    self.push_status(0x00, 0x00, 0x00, 0x00);
                } else {
                    self.push_status(0x21, 0x02, 0x00, 0x00); // Read error
                }
            }
            0x04 => {
                // Play Red Book CD-DA Audio
                if !self.tray.has_disc() {
                    self.push_status(0x21, 0x08, 0x00, 0x00);
                    return;
                }
                let start = Self::parse_bcd_msf(p[0], p[1], p[2]);
                let end = Self::parse_bcd_msf(p[3], p[4], p[5]).max(start);
                self.cdda_lba = start;
                self.cdda_end_lba = end;
                self.cdda_playing = true;
                self.cdda_paused = false;
                self.cdda_sector_valid = false;
                self.cdda_sample_idx = 0;
                self.push_status(0x00, 0x03, 0x00, 0x00); // Playing CD-DA
            }
            0x05 => {
                // Read TOC summary
                if let Ok(disc) = self.tray.active_disc() {
                    let toc = disc.toc();
                    let first = toc.tracks.first().map_or(1, |t| t.number);
                    let last = toc.tracks.last().map_or(1, |t| t.number);
                    let total = Msf::from_lba(toc.total_sectors);
                    self.push_status(
                        0x16,
                        u8_to_bcd(first).unwrap_or(1),
                        u8_to_bcd(last).unwrap_or(1),
                        u8_to_bcd(total.minute).unwrap_or(0),
                    );
                } else {
                    self.push_status(0x21, 0x08, 0x00, 0x00);
                }
            }
            0x06 => {
                // Read CD-DA SubQ position
                let msf = Msf::from_lba(self.cdda_lba);
                self.push_status(
                    if self.cdda_playing { 0x07 } else { 0x00 },
                    u8_to_bcd(msf.minute).unwrap_or(0),
                    u8_to_bcd(msf.second).unwrap_or(0),
                    u8_to_bcd(msf.frame).unwrap_or(0),
                );
            }
            0x80 | 0xA0 => {
                // Drive status
                if self.tray.has_disc() {
                    let st1 = if self.cdda_playing { 0x03 } else { 0x00 };
                    self.push_status(0x00, st1, 0x00, 0x00);
                } else {
                    self.push_status(0x00, 0x08, 0x00, 0x00);
                }
            }
            0x84 => {
                // Pause CD-DA
                self.cdda_paused = true;
                self.push_status(0x00, 0x01, 0x00, 0x00);
            }
            0x85 => {
                // Resume CD-DA
                self.cdda_paused = false;
                self.push_status(0x00, 0x03, 0x00, 0x00);
            }
            0x87 | 0x9F => {
                // Stop CD-DA
                self.cdda_playing = false;
                self.cdda_paused = false;
                self.push_status(0x00, 0x00, 0x00, 0x00);
            }
            _ => {
                self.push_status(0x00, 0x00, 0x00, 0x00);
            }
        }
    }

    pub fn read_io(&mut self, port: u16) -> u8 {
        match port {
            0x04C0 => {
                // Master Status Register
                let mut st = 0x01u8; // CMD_RDY
                if self.mei_flag {
                    st |= 0x80;
                }
                if self.dei_flag {
                    st |= 0x40;
                }
                if !self.status_fifo.is_empty() {
                    st |= 0x24; // STS | SRQ
                }
                if self.drq_pending() {
                    st |= 0x12; // DTS | DRQ
                }
                if self.tray.has_disc() {
                    st |= 0x08; // DRY
                }
                st
            }
            0x04C2 => self.status_fifo.pop_front().unwrap_or(0x00),
            0x04C4 => self.dma_read_byte().unwrap_or(0x00),
            0x04CC => u8::from(self.cdda_playing) | (u8::from(self.cdda_paused) << 1),
            _ => 0xFF,
        }
    }

    pub fn write_io(&mut self, port: u16, val: u8) {
        match port {
            0x04C0 => {
                if (val & 0x80) != 0 {
                    self.mei_flag = false;
                }
                if (val & 0x40) != 0 {
                    self.dei_flag = false;
                }
                if (val & 0x04) != 0 {
                    self.reset();
                }
                self.dma_enable = (val & 0x02) != 0;
                self.irq_enable = (val & 0x01) != 0;
            }
            0x04C2 => self.exec_command(val),
            0x04C4 => {
                if self.param_fifo.len() < 16 {
                    self.param_fifo.push_back(val);
                }
            }
            0x04C6 if (val & 0x10) != 0 && self.data_pos < self.data_fifo.len() => {
                self.dma_ready = true;
            }
            _ => {}
        }
    }

    pub fn save_state(&self) -> TownsCdcSnapshot {
        TownsCdcSnapshot {
            tray: self.tray.save_snapshot(),
            param_fifo: self.param_fifo.iter().copied().collect(),
            status_fifo: self.status_fifo.iter().copied().collect(),
            data_fifo: self.data_fifo.clone(),
            data_pos: self.data_pos,
            irq_enable: self.irq_enable,
            dma_enable: self.dma_enable,
            mei_flag: self.mei_flag,
            dei_flag: self.dei_flag,
            dma_ready: self.dma_ready,
            cur_lba: self.cur_lba,
            end_lba: self.end_lba,
            read_raw: self.read_raw,
            cdda_playing: self.cdda_playing,
            cdda_paused: self.cdda_paused,
            cdda_lba: self.cdda_lba,
            cdda_end_lba: self.cdda_end_lba,
            cdda_sample_idx: self.cdda_sample_idx,
            cdda_sector_valid: false, // Re-fetched deterministically from disc on next CD-DA sample
        }
    }

    pub fn load_state(&mut self, snap: &TownsCdcSnapshot) {
        let _ = self.tray.restore_snapshot(&snap.tray);
        self.param_fifo = snap.param_fifo.iter().copied().collect();
        self.status_fifo = snap.status_fifo.iter().copied().collect();
        self.data_fifo = snap.data_fifo.clone();
        self.data_pos = snap.data_pos.min(self.data_fifo.len());
        self.irq_enable = snap.irq_enable;
        self.dma_enable = snap.dma_enable;
        self.mei_flag = snap.mei_flag;
        self.dei_flag = snap.dei_flag;
        self.dma_ready = snap.dma_ready;
        self.cur_lba = snap.cur_lba;
        self.end_lba = snap.end_lba;
        self.read_raw = snap.read_raw;
        self.cdda_playing = snap.cdda_playing;
        self.cdda_paused = snap.cdda_paused;
        self.cdda_lba = snap.cdda_lba;
        self.cdda_end_lba = snap.cdda_end_lba;
        self.cdda_sample_idx = snap.cdda_sample_idx;
        self.cdda_sector_valid = false;
    }
}

// ============================================================================
// FM Towns MB89352-compatible SCSI HDD Controller ($0C30..=$0C36) + CoW Overlay
// ============================================================================

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScsiPhase {
    #[default]
    BusFree = 0,
    Command = 1,
    DataIn = 2,
    DataOut = 3,
    Status = 4,
    MessageIn = 5,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TownsScsiSnapshot {
    pub phase: ScsiPhase,
    pub target_id: u8,
    pub ctrl_reg: u8,
    pub irq_pending: bool,
    pub cdb: Vec<u8>,
    pub cdb_expected: usize,
    pub data_buf: Vec<u8>,
    pub data_pos: usize,
    pub write_lba: u64,
    pub write_blocks: u32,
    pub status_byte: u8,
    pub sense_key: u8,
    pub hdd_geom: Option<ScsiHddGeometry>,
}

/// Clean-room Fujitsu FM Towns SCSI Controller (`$0C30..=$0C36`) backed by [`CowBlockStorage`].
pub struct TownsScsi {
    pub hdd: Option<CowBlockStorage>,
    pub hdd_geom: Option<ScsiHddGeometry>,
    pub phase: ScsiPhase,
    pub target_id: u8,
    pub ctrl_reg: u8,
    pub irq_pending: bool,
    pub cdb: Vec<u8>,
    pub cdb_expected: usize,
    pub data_buf: Vec<u8>,
    pub data_pos: usize,
    pub write_lba: u64,
    pub write_blocks: u32,
    pub status_byte: u8,
    pub sense_key: u8,
}

impl Default for TownsScsi {
    fn default() -> Self {
        Self::new()
    }
}

impl TownsScsi {
    pub fn new() -> Self {
        Self {
            hdd: None,
            hdd_geom: None,
            phase: ScsiPhase::BusFree,
            target_id: 0,
            ctrl_reg: 0,
            irq_pending: false,
            cdb: Vec::with_capacity(12),
            cdb_expected: 0,
            data_buf: Vec::new(),
            data_pos: 0,
            write_lba: 0,
            write_blocks: 0,
            status_byte: 0,
            sense_key: 0,
        }
    }

    pub fn reset(&mut self) {
        self.phase = ScsiPhase::BusFree;
        self.ctrl_reg = 0;
        self.irq_pending = false;
        self.cdb.clear();
        self.cdb_expected = 0;
        self.data_buf.clear();
        self.data_pos = 0;
        self.write_lba = 0;
        self.write_blocks = 0;
        self.status_byte = 0;
        self.sense_key = 0;
    }

    pub fn mount_hdd(&mut self, mut base: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let geom = probe_scsi_hdd_geometry(base.as_mut())?;
        self.hdd = Some(CowBlockStorage::new(base));
        self.hdd_geom = Some(geom);
        Ok(())
    }

    pub fn eject_hdd(&mut self) {
        self.hdd = None;
        self.hdd_geom = None;
        self.reset();
    }

    #[inline]
    pub fn is_mounted(&self) -> bool {
        self.hdd.is_some()
    }

    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.hdd.as_ref().is_some_and(BlockStorage::is_dirty)
    }

    pub fn cow_stats(&self) -> CowOverlayStats {
        self.hdd
            .as_ref()
            .map(CowBlockStorage::stats)
            .unwrap_or_default()
    }

    pub fn export_overlay(&self) -> Vec<u8> {
        self.hdd
            .as_ref()
            .map(CowBlockStorage::export_overlay_bytes)
            .unwrap_or_default()
    }

    pub fn import_overlay(&mut self, bytes: &[u8]) -> Result<(), StorageError> {
        let Some(hdd) = self.hdd.as_mut() else {
            if bytes.is_empty() {
                return Ok(());
            }
            return Err(StorageError::Io(String::from(
                "cannot import CoW overlay: no FM Towns SCSI HDD mounted in slot 3",
            )));
        };
        hdd.import_overlay_bytes(bytes)
    }

    pub fn flush(&mut self) -> Result<(), CoreError> {
        if let Some(hdd) = self.hdd.as_mut() {
            hdd.flush()?;
        }
        Ok(())
    }

    /// Reads `count` sectors from SCSI HDD starting at `lba` into `out`.
    pub fn read_sectors(
        &mut self,
        lba: u64,
        count: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), CoreError> {
        let (Some(hdd), Some(geom)) = (self.hdd.as_mut(), self.hdd_geom) else {
            return Err(CoreError::InvalidState(String::from("no SCSI HDD mounted")));
        };
        let sec_size = u64::from(geom.sector_size.max(512));
        if lba.saturating_add(u64::from(count)) > geom.total_sectors {
            return Err(CoreError::InvalidMedia(format!(
                "SCSI read LBA {lba}+{count} exceeds capacity {}",
                geom.total_sectors
            )));
        }
        let byte_len = (u64::from(count) * sec_size) as usize;
        out.resize(byte_len, 0);
        let offset = geom.header_bytes + lba * sec_size;
        hdd.read_exact_at(offset, out)?;
        Ok(())
    }

    /// Writes `data` to SCSI HDD starting at `lba` (mutating only the sparse CoW overlay).
    pub fn write_sectors(&mut self, lba: u64, data: &[u8]) -> Result<(), CoreError> {
        let (Some(hdd), Some(geom)) = (self.hdd.as_mut(), self.hdd_geom) else {
            return Err(CoreError::InvalidState(String::from("no SCSI HDD mounted")));
        };
        let sec_size = u64::from(geom.sector_size.max(512));
        let sectors = (data.len() as u64).div_ceil(sec_size);
        if lba.saturating_add(sectors) > geom.total_sectors {
            return Err(CoreError::InvalidMedia(format!(
                "SCSI write LBA {lba}+{sectors} exceeds capacity {}",
                geom.total_sectors
            )));
        }
        let mut off = geom.header_bytes + lba * sec_size;
        let mut rem = data;
        while !rem.is_empty() {
            let n = hdd.write_at(off, rem)?;
            if n == 0 {
                return Err(CoreError::InvalidMedia(String::from(
                    "SCSI HDD short write (0 bytes written)",
                )));
            }
            off += n as u64;
            rem = &rem[n..];
        }
        Ok(())
    }

    #[inline]
    pub const fn drq_in_pending(&self) -> bool {
        matches!(self.phase, ScsiPhase::DataIn) && self.data_pos < self.data_buf.len()
    }

    #[inline]
    pub const fn drq_out_pending(&self) -> bool {
        matches!(self.phase, ScsiPhase::DataOut) && self.data_pos < self.data_buf.len()
    }

    pub fn dma_read_byte(&mut self) -> Option<u8> {
        if !matches!(self.phase, ScsiPhase::DataIn) || self.data_pos >= self.data_buf.len() {
            return None;
        }
        let b = self.data_buf[self.data_pos];
        self.data_pos += 1;
        if self.data_pos >= self.data_buf.len() {
            self.phase = ScsiPhase::Status;
            self.irq_pending = true;
        }
        Some(b)
    }

    pub fn dma_write_byte(&mut self, val: u8) -> bool {
        if !matches!(self.phase, ScsiPhase::DataOut) || self.data_pos >= self.data_buf.len() {
            return false;
        }
        self.data_buf[self.data_pos] = val;
        self.data_pos += 1;
        if self.data_pos >= self.data_buf.len() {
            let lba = self.write_lba;
            let buf = self.data_buf.clone();
            self.status_byte = if self.write_sectors(lba, &buf).is_ok() {
                0x00
            } else {
                self.sense_key = 0x05;
                0x02
            };
            self.phase = ScsiPhase::Status;
            self.irq_pending = true;
        }
        true
    }

    fn execute_cdb(&mut self) {
        let op = self.cdb.first().copied().unwrap_or(0);
        self.data_buf.clear();
        self.data_pos = 0;
        self.status_byte = 0x00;

        if self.hdd.is_none() || self.target_id != 0 {
            self.sense_key = 0x02; // Not ready
            self.status_byte = 0x02; // CHECK CONDITION
            self.phase = ScsiPhase::Status;
            self.irq_pending = true;
            return;
        }

        match op {
            0x00 => {
                // TEST UNIT READY
                self.phase = ScsiPhase::Status;
            }
            0x03 => {
                // REQUEST SENSE (18 bytes)
                let mut sense = vec![0u8; 18];
                sense[0] = 0x70;
                sense[2] = self.sense_key;
                sense[7] = 10;
                self.sense_key = 0;
                self.data_buf = sense;
                self.phase = ScsiPhase::DataIn;
            }
            0x12 => {
                // INQUIRY (36 bytes)
                let mut inq = vec![0u8; 36];
                inq[0] = 0x00; // Direct-access block device
                inq[2] = 0x02; // SCSI-2
                inq[4] = 31;
                inq[8..16].copy_from_slice(b"WASMULAT");
                inq[16..32].copy_from_slice(b"FMTOWNS SCSI HDD");
                inq[32..36].copy_from_slice(b"0001");
                self.data_buf = inq;
                self.phase = ScsiPhase::DataIn;
            }
            0x25 => {
                // READ CAPACITY(10) (8 bytes BE: last_lba, block_len)
                let geom = self.hdd_geom.unwrap_or_default();
                let last_lba = geom.total_sectors.saturating_sub(1) as u32;
                let blk_len = u32::from(geom.sector_size.max(512));
                self.data_buf.extend_from_slice(&last_lba.to_be_bytes());
                self.data_buf.extend_from_slice(&blk_len.to_be_bytes());
                self.phase = ScsiPhase::DataIn;
            }
            0x08 => {
                // READ(6)
                let lba = (u64::from(self.cdb[1] & 0x1F) << 16)
                    | (u64::from(self.cdb[2]) << 8)
                    | u64::from(self.cdb[3]);
                let blocks = if self.cdb[4] == 0 {
                    256u32
                } else {
                    u32::from(self.cdb[4])
                };
                let mut buf = Vec::new();
                if self.read_sectors(lba, blocks.min(128), &mut buf).is_ok() {
                    self.data_buf = buf;
                    self.phase = ScsiPhase::DataIn;
                } else {
                    self.sense_key = 0x05;
                    self.status_byte = 0x02;
                    self.phase = ScsiPhase::Status;
                }
            }
            0x28 => {
                // READ(10)
                let lba = u64::from(u32::from_be_bytes([
                    self.cdb[2],
                    self.cdb[3],
                    self.cdb[4],
                    self.cdb[5],
                ]));
                let blocks = u32::from(u16::from_be_bytes([self.cdb[7], self.cdb[8]])).min(128);
                let mut buf = Vec::new();
                if blocks == 0 {
                    self.phase = ScsiPhase::Status;
                } else if self.read_sectors(lba, blocks, &mut buf).is_ok() {
                    self.data_buf = buf;
                    self.phase = ScsiPhase::DataIn;
                } else {
                    self.sense_key = 0x05;
                    self.status_byte = 0x02;
                    self.phase = ScsiPhase::Status;
                }
            }
            0x0A => {
                // WRITE(6)
                let lba = (u64::from(self.cdb[1] & 0x1F) << 16)
                    | (u64::from(self.cdb[2]) << 8)
                    | u64::from(self.cdb[3]);
                let blocks = if self.cdb[4] == 0 {
                    256u32
                } else {
                    u32::from(self.cdb[4])
                }
                .min(128);
                let sec_size = usize::from(self.hdd_geom.map_or(512, |g| g.sector_size.max(512)));
                self.write_lba = lba;
                self.write_blocks = blocks;
                self.data_buf = vec![0u8; (blocks as usize) * sec_size];
                self.phase = ScsiPhase::DataOut;
            }
            0x2A => {
                // WRITE(10)
                let lba = u64::from(u32::from_be_bytes([
                    self.cdb[2],
                    self.cdb[3],
                    self.cdb[4],
                    self.cdb[5],
                ]));
                let blocks = u32::from(u16::from_be_bytes([self.cdb[7], self.cdb[8]])).min(128);
                let sec_size = usize::from(self.hdd_geom.map_or(512, |g| g.sector_size.max(512)));
                if blocks == 0 {
                    self.phase = ScsiPhase::Status;
                } else {
                    self.write_lba = lba;
                    self.write_blocks = blocks;
                    self.data_buf = vec![0u8; (blocks as usize) * sec_size];
                    self.phase = ScsiPhase::DataOut;
                }
            }
            _ => {
                self.phase = ScsiPhase::Status;
            }
        }
        self.irq_pending = true;
    }

    pub fn read_io(&mut self, port: u16) -> u8 {
        match port {
            0x0C30 => match self.phase {
                ScsiPhase::DataIn => self.dma_read_byte().unwrap_or(0),
                ScsiPhase::Status => {
                    self.phase = ScsiPhase::MessageIn;
                    self.status_byte
                }
                ScsiPhase::MessageIn => {
                    self.phase = ScsiPhase::BusFree;
                    self.irq_pending = false;
                    0x00
                }
                _ => 0x00,
            },
            0x0C32 => {
                // Status byte: bits 2..0 = phase, bit 3 = BUSY, bit 4 = REQ, bit 5 = IRQ
                let busy = u8::from(self.phase != ScsiPhase::BusFree);
                let req = u8::from(self.phase != ScsiPhase::BusFree);
                let irq = u8::from(self.irq_pending);
                (self.phase as u8 & 7) | (busy << 3) | (req << 4) | (irq << 5)
            }
            0x0C34 => self.target_id,
            _ => 0xFF,
        }
    }

    pub fn write_io(&mut self, port: u16, val: u8) {
        match port {
            0x0C30 => match self.phase {
                ScsiPhase::Command => {
                    if self.cdb.is_empty() {
                        let group = val >> 5;
                        self.cdb_expected = match group {
                            0 => 6,
                            1 | 2 => 10,
                            5 => 12,
                            _ => 6,
                        };
                    }
                    self.cdb.push(val);
                    if self.cdb.len() >= self.cdb_expected {
                        self.execute_cdb();
                    }
                }
                ScsiPhase::DataOut => {
                    let _ = self.dma_write_byte(val);
                }
                _ => {}
            },
            0x0C32 => {
                self.ctrl_reg = val;
                if (val & 0x80) != 0 {
                    // SCSI Bus Reset
                    self.reset();
                } else if (val & 0x01) != 0 {
                    // Select target -> enter Command phase
                    self.cdb.clear();
                    self.cdb_expected = 0;
                    self.phase = ScsiPhase::Command;
                    self.irq_pending = false;
                }
                if (val & 0x20) != 0 {
                    self.irq_pending = false;
                }
            }
            0x0C34 => self.target_id = val & 0x07,
            _ => {}
        }
    }

    pub fn save_state(&self) -> TownsScsiSnapshot {
        TownsScsiSnapshot {
            phase: self.phase,
            target_id: self.target_id,
            ctrl_reg: self.ctrl_reg,
            irq_pending: self.irq_pending,
            cdb: self.cdb.clone(),
            cdb_expected: self.cdb_expected,
            data_buf: self.data_buf.clone(),
            data_pos: self.data_pos,
            write_lba: self.write_lba,
            write_blocks: self.write_blocks,
            status_byte: self.status_byte,
            sense_key: self.sense_key,
            hdd_geom: self.hdd_geom,
        }
    }

    pub fn load_state(&mut self, snap: &TownsScsiSnapshot) {
        self.phase = snap.phase;
        self.target_id = snap.target_id & 7;
        self.ctrl_reg = snap.ctrl_reg;
        self.irq_pending = snap.irq_pending;
        self.cdb = snap.cdb.clone();
        self.cdb_expected = snap.cdb_expected;
        self.data_buf = snap.data_buf.clone();
        self.data_pos = snap.data_pos.min(self.data_buf.len());
        self.write_lba = snap.write_lba;
        self.write_blocks = snap.write_blocks;
        self.status_byte = snap.status_byte;
        self.sense_key = snap.sense_key;
    }
}

// ============================================================================
// Unified FM Towns Storage Controller (CD-ROM + Dual FDD + CoW SCSI HDD)
// ============================================================================

/// Serializable SaveState snapshot for [`FmTownsStorage`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FmTownsStorageState {
    pub cdc: TownsCdcSnapshot,
    pub fdc: Upd765Snapshot,
    pub fdd_drive_ctrl: u8,
    pub fdd_mode_reg: u8,
    pub fdc_irq_prev: bool,
    pub scsi: TownsScsiSnapshot,
}

/// Complete FM Towns storage subsystem combining CDC CD-ROM, Dual uPD765A FDD, and CoW SCSI HDD.
pub struct FmTownsStorage {
    pub cdc: TownsCdc,
    pub fdc: Upd765,
    pub fdd_drive_ctrl: u8,
    pub fdd_mode_reg: u8,
    pub fdc_irq_prev: bool,
    /// Optional local copy of raw floppy backing buffers for lossless `export_media(1/2)`.
    fdd_raw_shadow: [Option<Vec<u8>>; 2],
    pub scsi: TownsScsi,
}

impl Default for FmTownsStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl FmTownsStorage {
    pub fn new() -> Self {
        Self {
            cdc: TownsCdc::new(),
            fdc: Upd765::with_config(8_000_000, 2),
            fdd_drive_ctrl: 0,
            fdd_mode_reg: 0x01, // 2HD default
            fdc_irq_prev: false,
            fdd_raw_shadow: [None, None],
            scsi: TownsScsi::new(),
        }
    }

    pub fn reset(&mut self) {
        self.cdc.reset();
        self.fdc.reset();
        self.fdd_drive_ctrl = 0;
        self.fdd_mode_reg = 0x01;
        self.fdc_irq_prev = false;
        self.scsi.reset();
    }

    /// Mounts a floppy disk (`.bin`, `.d88`, `.fdi`) into FDD0 (`drive=0`) or FDD1 (`drive=1`)
    /// using `Upd765::mount_pc_disk`.
    pub fn mount_fdd(
        &mut self,
        drive: usize,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<Upd765MediaKind, CoreError> {
        if drive >= 2 {
            return Err(CoreError::InvalidSlot((drive + 1) as u8));
        }
        // Snapshot small floppy images (<= 4 MiB) for fast `export_media` readback
        let shadow = if storage.len() <= 4 * 1024 * 1024 {
            storage.read_all().ok()
        } else {
            None
        };
        let len = storage.len();
        let writable = storage.is_writable();
        let backing: Box<dyn BlockStorage> = if let Some(ref bytes) = shadow {
            if writable {
                Box::new(MemoryBlockStorage::new_writable(bytes.clone()))
            } else {
                Box::new(MemoryBlockStorage::new_read_only(bytes.clone()))
            }
        } else {
            storage
        };
        let kind = match self.fdc.mount_pc_disk(drive, backing) {
            Ok(k) => k,
            Err(_) if len == GEOM_FMTOWNS_1230K.byte_len() => {
                // Headerless raw FM Towns 1.23 MiB 2HD `.bin` (`77×2×8×1024`) without DOS BPB
                if let Some(ref bytes) = shadow {
                    let retry: Box<dyn BlockStorage> = if writable {
                        Box::new(MemoryBlockStorage::new_writable(bytes.clone()))
                    } else {
                        Box::new(MemoryBlockStorage::new_read_only(bytes.clone()))
                    };
                    self.fdc
                        .mount_raw_with_geometry(drive, retry, GEOM_FMTOWNS_1230K)
                        .map_err(|e| {
                            CoreError::InvalidMedia(format!(
                                "FM Towns FDD{drive} mount failed: {e}"
                            ))
                        })?;
                    Upd765MediaKind::Raw(GEOM_FMTOWNS_1230K)
                } else {
                    return Err(CoreError::InvalidMedia(format!(
                        "FM Towns FDD{drive} mount failed: unsupported raw image length {len}"
                    )));
                }
            }
            Err(e) => {
                return Err(CoreError::InvalidMedia(format!(
                    "FM Towns FDD{drive} mount failed: {e}"
                )));
            }
        };
        self.fdd_raw_shadow[drive] = shadow;
        self.fdc.set_motor(drive, true);
        Ok(kind)
    }

    pub fn eject_fdd(&mut self, drive: usize) {
        if drive < 2 {
            let _ = self.fdc.eject_disk(drive);
            self.fdd_raw_shadow[drive] = None;
        }
    }

    /// Reads FM Towns FDD ports (`$0200..=$0208`).
    pub fn read_fdd_io(&mut self, port: u16) -> u8 {
        match port {
            0x0200 => self.fdc.read_msr(),
            0x0202 => self.fdc.read_data(),
            0x0204 => {
                let drv = usize::from(self.fdd_drive_ctrl & 1);
                let mut st = 0u8;
                if self.fdc.is_disk_mounted(drv) {
                    st |= 0x01;
                }
                if self.fdc.disk_changed(drv) {
                    st |= 0x80;
                }
                if self.fdc.irq_pending() {
                    st |= 0x40;
                }
                st
            }
            0x0206 => self.fdd_drive_ctrl,
            0x0208 => self.fdd_mode_reg,
            _ => 0xFF,
        }
    }

    /// Writes FM Towns FDD ports (`$0200..=$0208`).
    pub fn write_fdd_io(&mut self, port: u16, val: u8) {
        match port {
            0x0200 => {}
            0x0202 => self.fdc.write_data(val),
            0x0206 => {
                self.fdd_drive_ctrl = val;
                let drv = usize::from(val & 1);
                let motor = (val & 0x10) != 0;
                self.fdc.set_motor(drv, motor);
                if (val & 0x40) != 0 {
                    self.fdc.reset();
                }
            }
            0x0208 => self.fdd_mode_reg = val,
            _ => {}
        }
    }

    /// Direct HLE floppy sector read (`1`-based sector `rec`) through `Upd765`.
    pub fn hle_fdd_read_sector(
        &mut self,
        drive: usize,
        cyl: u8,
        head: u8,
        rec: u8,
        out: &mut Vec<u8>,
    ) -> Result<(), CoreError> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Err(CoreError::InvalidState(format!("FDD{drive} not mounted")));
        }
        let geom = self.fdc.drive_geometry(drive).unwrap_or(GEOM_FMTOWNS_1230K);
        let n_code = match geom.sector_size {
            128 => 0u8,
            256 => 1,
            512 => 2,
            1024 => 3,
            _ => 2,
        };
        let sec_len = usize::from(geom.sector_size);
        out.resize(sec_len, 0);

        self.fdc.set_motor(drive, true);
        self.upd765_seek(drive as u8, cyl);

        let hd_us = ((head & 1) << 2) | (drive as u8 & 3);
        self.fdc.write_data(0x46); // MFM Read Data
        self.fdc.write_data(hd_us);
        self.fdc.write_data(cyl);
        self.fdc.write_data(head & 1);
        self.fdc.write_data(rec);
        self.fdc.write_data(n_code);
        self.fdc.write_data(rec);
        self.fdc.write_data(0x1B);
        self.fdc.write_data(0xFF);

        let mut pos = 0usize;
        for _ in 0..40_000 {
            if self.fdc.drq_pending() {
                if let Some(b) = self.fdc.dma_read_byte() {
                    if pos < out.len() {
                        out[pos] = b;
                        pos += 1;
                    }
                    if pos >= out.len() {
                        self.fdc.terminal_count();
                    }
                }
            } else {
                let msr = self.fdc.read_msr();
                if (msr & 0xD0) == 0xD0 || (msr & 0x10) == 0 {
                    break;
                }
                self.fdc.step_cycles(64);
            }
        }
        self.fdc.terminal_count();

        let mut res = [0u8; 7];
        for b in &mut res {
            if (self.fdc.read_msr() & 0xD0) == 0xD0 {
                *b = self.fdc.read_data();
            }
        }
        self.fdc_irq_prev = self.fdc.irq_pending();

        if (res[0] & 0xC0) == 0 || (res[1] & 0x80) != 0 {
            Ok(())
        } else {
            Err(CoreError::InvalidMedia(format!(
                "FDD{drive} read C={cyl} H={head} R={rec} failed (ST0={:#04X} ST1={:#04X})",
                res[0], res[1]
            )))
        }
    }

    /// Direct HLE floppy sector write (`1`-based sector `rec`) through `Upd765`.
    pub fn hle_fdd_write_sector(
        &mut self,
        drive: usize,
        cyl: u8,
        head: u8,
        rec: u8,
        data: &[u8],
    ) -> Result<(), CoreError> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Err(CoreError::InvalidState(format!("FDD{drive} not mounted")));
        }
        if self.fdc.is_write_protected(drive) {
            return Err(CoreError::InvalidState(format!(
                "FDD{drive} is write-protected"
            )));
        }
        let geom = self.fdc.drive_geometry(drive).unwrap_or(GEOM_FMTOWNS_1230K);
        let n_code = match geom.sector_size {
            128 => 0u8,
            256 => 1,
            512 => 2,
            1024 => 3,
            _ => 2,
        };
        let sec_len = usize::from(geom.sector_size);
        let mut padded = vec![0u8; sec_len];
        let copy = data.len().min(sec_len);
        padded[..copy].copy_from_slice(&data[..copy]);

        self.fdc.set_motor(drive, true);
        self.upd765_seek(drive as u8, cyl);

        let hd_us = ((head & 1) << 2) | (drive as u8 & 3);
        self.fdc.write_data(0x45); // MFM Write Data
        self.fdc.write_data(hd_us);
        self.fdc.write_data(cyl);
        self.fdc.write_data(head & 1);
        self.fdc.write_data(rec);
        self.fdc.write_data(n_code);
        self.fdc.write_data(rec);
        self.fdc.write_data(0x1B);
        self.fdc.write_data(0xFF);

        let mut pos = 0usize;
        for _ in 0..40_000 {
            if self.fdc.drq_pending() {
                let b = padded.get(pos).copied().unwrap_or(0);
                if self.fdc.dma_write_byte(b) {
                    pos += 1;
                    if pos >= padded.len() {
                        self.fdc.terminal_count();
                    }
                }
            } else {
                let msr = self.fdc.read_msr();
                if (msr & 0xD0) == 0xD0 || (msr & 0x10) == 0 {
                    break;
                }
                self.fdc.step_cycles(64);
            }
        }
        self.fdc.terminal_count();

        let mut res = [0u8; 7];
        for b in &mut res {
            if (self.fdc.read_msr() & 0xD0) == 0xD0 {
                *b = self.fdc.read_data();
            }
        }
        self.fdc_irq_prev = self.fdc.irq_pending();

        if (res[0] & 0xC0) == 0 || (res[1] & 0x80) != 0 {
            // Update raw shadow buffer if present so export_fdd_bytes reflects live writes
            if let Some(shadow) = self.fdd_raw_shadow[drive].as_mut() {
                let data_off = self.fdc.raw_data_offset(drive) as usize;
                if let Some(lba) = geom.chs_to_lba(cyl, head, rec) {
                    let byte_off = data_off + (lba as usize) * sec_len;
                    if byte_off + sec_len <= shadow.len() {
                        shadow[byte_off..byte_off + sec_len].copy_from_slice(&padded);
                    }
                }
            }
            Ok(())
        } else {
            Err(CoreError::InvalidMedia(format!(
                "FDD{drive} write C={cyl} H={head} R={rec} failed (ST0={:#04X})",
                res[0]
            )))
        }
    }

    fn upd765_seek(&mut self, drive: u8, cyl: u8) {
        let unit = drive & 3;
        self.fdc.write_data(0x03); // SPECIFY
        self.fdc.write_data(0xDF);
        self.fdc.write_data(0x02);

        self.fdc.write_data(0x0F); // SEEK
        self.fdc.write_data(unit);
        self.fdc.write_data(cyl);

        let busy_bit = 1u8 << unit;
        for _ in 0..1_000 {
            self.fdc.step_us(1_000);
            if (self.fdc.read_msr() & busy_bit) == 0 {
                break;
            }
        }
        self.fdc.write_data(0x08); // SENSE INTERRUPT STATUS
        let _ = self.fdc.read_data();
        let _ = self.fdc.read_data();
    }

    /// Exports current floppy image bytes for FDD0 (`0`) or FDD1 (`1`).
    pub fn export_fdd_bytes(&mut self, drive: usize) -> Vec<u8> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Vec::new();
        }
        if let Some(d88) = self.fdc.d88_image(drive) {
            return d88.to_bytes();
        }
        if let Some(shadow) = self.fdd_raw_shadow[drive].as_ref() {
            return shadow.clone();
        }
        Vec::new()
    }

    pub fn is_slot_dirty(&self, slot_id: u8) -> bool {
        match slot_id {
            media_slots::FDD0 => self.fdc.is_drive_dirty(0),
            media_slots::FDD1 => self.fdc.is_drive_dirty(1),
            media_slots::HDD0 => self.scsi.is_dirty(),
            _ => false,
        }
    }

    pub fn any_dirty(&self) -> bool {
        self.fdc.is_dirty() || self.scsi.is_dirty()
    }

    pub fn flush_all(&mut self) -> Result<(), CoreError> {
        self.fdc
            .flush()
            .map_err(|e| CoreError::InvalidState(format!("FDD flush failed: {e}")))?;
        self.scsi.flush()?;
        Ok(())
    }

    pub fn save_state(&self) -> FmTownsStorageState {
        FmTownsStorageState {
            cdc: self.cdc.save_state(),
            fdc: self.fdc.save_snapshot(),
            fdd_drive_ctrl: self.fdd_drive_ctrl,
            fdd_mode_reg: self.fdd_mode_reg,
            fdc_irq_prev: self.fdc_irq_prev,
            scsi: self.scsi.save_state(),
        }
    }

    pub fn load_state(&mut self, st: &FmTownsStorageState) -> Result<(), CoreError> {
        self.cdc.load_state(&st.cdc);
        self.fdc
            .load_snapshot(&st.fdc)
            .map_err(|e| CoreError::InvalidState(format!("FDC savestate load failed: {e}")))?;
        self.fdd_drive_ctrl = st.fdd_drive_ctrl;
        self.fdd_mode_reg = st.fdd_mode_reg;
        self.fdc_irq_prev = st.fdc_irq_prev;
        self.scsi.load_state(&st.scsi);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_fdc_disk::{
        D88Disk, D88Image, D88MediaType, FDI_HEADER_SIZE, FDI_TYPE_2HD_1230K,
    };

    #[test]
    fn fdd_fdi_d88_and_scsi_inquiry_capacity_unit_checks() {
        let mut st = FmTownsStorage::new();

        // 1. Mount Anex86 `.fdi` container on FDD0
        let mut fdi = vec![0u8; FDI_HEADER_SIZE + 77 * 2 * 8 * 1024];
        fdi[4..8].copy_from_slice(&FDI_TYPE_2HD_1230K.to_le_bytes());
        fdi[8..12].copy_from_slice(&(FDI_HEADER_SIZE as u32).to_le_bytes());
        fdi[12..16].copy_from_slice(&((77 * 2 * 8 * 1024) as u32).to_le_bytes());
        fdi[16..20].copy_from_slice(&1024u32.to_le_bytes());
        fdi[20..24].copy_from_slice(&8u32.to_le_bytes());
        fdi[24..28].copy_from_slice(&2u32.to_le_bytes());
        fdi[28..32].copy_from_slice(&77u32.to_le_bytes());
        fdi[FDI_HEADER_SIZE..FDI_HEADER_SIZE + 4].copy_from_slice(b"FDI!");
        st.mount_fdd(0, Box::new(MemoryBlockStorage::new_writable(fdi)))
            .unwrap();
        let mut sec = Vec::new();
        st.hle_fdd_read_sector(0, 0, 0, 1, &mut sec).unwrap();
        assert_eq!(&sec[0..4], b"FDI!");

        // 2. Mount `.d88` container on FDD1
        let d88_disk = D88Disk::new_unformatted(D88MediaType::TwoHd, "TOWNS-D88");
        let d88_bytes = D88Image::from_disks(vec![d88_disk]).unwrap().to_bytes();
        let kind = st
            .mount_fdd(1, Box::new(MemoryBlockStorage::new_writable(d88_bytes)))
            .unwrap();
        assert!(matches!(kind, Upd765MediaKind::D88(_)));

        // 3. SCSI raw `.hd0` mount + INQUIRY & READ CAPACITY(10)
        let hd0 = vec![0u8; 64 * 512];
        st.scsi
            .mount_hdd(Box::new(MemoryBlockStorage::new_read_only(hd0)))
            .unwrap();
        st.scsi.write_io(0x0C34, 0);
        st.scsi.write_io(0x0C32, 0x01); // Select
        for b in [0x12u8, 0, 0, 0, 36, 0] {
            st.scsi.write_io(0x0C30, b);
        }
        let mut inq = [0u8; 36];
        for slot in &mut inq {
            *slot = st.scsi.read_io(0x0C30);
        }
        assert_eq!(&inq[8..16], b"WASMULAT");
        assert_eq!(st.scsi.read_io(0x0C30), 0x00); // Status
        assert_eq!(st.scsi.read_io(0x0C30), 0x00); // MsgIn

        // READ CAPACITY(10)
        st.scsi.write_io(0x0C32, 0x01);
        for b in [0x25u8, 0, 0, 0, 0, 0, 0, 0, 0, 0] {
            st.scsi.write_io(0x0C30, b);
        }
        let mut cap = [0u8; 8];
        for slot in &mut cap {
            *slot = st.scsi.read_io(0x0C30);
        }
        assert_eq!(u32::from_be_bytes([cap[0], cap[1], cap[2], cap[3]]), 63);
        assert_eq!(u32::from_be_bytes([cap[4], cap[5], cap[6], cap[7]]), 512);
    }
}
