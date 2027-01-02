// SPDX-License-Identifier: MIT
//! Complete clean-room Fujitsu FM Towns storage subsystem:
//! - **Slot `0` (CD-ROM)**: Towns CDC Command Controller (`$04C0..=$04CE`) reusing
//!   `wasmulator-cdrom-drive::{DiscTray, OpenedDisc, parse_cue, read_cdda_sector_stereo}`
//!   supporting `.cue`/`.bin`, `.chd`, `.iso`, Mode 1/2/Raw streaming reads, multi-packet TOC,
//!   3-packet SubQ, bit-exact Red Book CD-DA, and runtime hot-swap.
//! - **Slots `1` & `2` (FDD0 / FDD1)**: Authentic Fujitsu **MB8877A** (`wasmulator-fdc-disk::Wd2793`)
//!   at `$0200` (Cmd/Status), `$0202` (Track), `$0204` (Sector), `$0206` (Data), `$0208` (Drive
//!   Status/Control), `$020C` (Drive Select), `$020E` (Mode) with live shared `BlockStorage`
//!   supporting writable `.bin` (`1.23 MiB` / `1.18 MiB` / `1.44 MiB` / `720 KiB` / `640 KiB`),
//!   `.d88`, and `.fdi` (Anex86 4096 B header).
//! - **Slot `3` (SCSI HDD0)**: Authentic FM Towns SCSI controller (`$0C30`/`$0C32`) backed by
//!   immutable base + sparse 4 KiB [`CowBlockStorage`] (`WCOV` v1) supporting `.hdi` (Anex86
//!   4096 B header, 256/512/1024/2048 B sectors) and raw `.hd0` hard disk images.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{
    bcd_to_u8, parse_cue, read_cdda_sector_stereo, u8_to_bcd, DiscTray, Msf, OpenedDisc,
    TraySnapshot, CDDA_STEREO_SAMPLES_PER_SECTOR, RAW_SECTOR_SIZE, USER_DATA_SIZE,
};
use wasmulator_core_api::{BlockStorage, CoreError, MemoryBlockStorage, StorageError};
use wasmulator_fdc_disk::{
    D88Image, D88MediaType, DiskGeometry, FdiHeader, Upd765MediaKind, Wd2793, Wd2793BusLayout,
    Wd2793Snapshot, D88_DENSITY_MFM, GEOM_DOS_720K, GEOM_FMTOWNS_1230K, GEOM_PC88_2D_320K,
};

use crate::cow::{CowBlockStorage, CowOverlayStats};
use crate::profile::media_slots;

/// Returns `true` when `storage` looks like a standalone ASCII/UTF-8 `.cue` manifest rather than
/// a binary disc image, preventing accidental mounting of a 2048-byte `.cue` as a 1-sector ISO (`WH-14b`).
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
    if total >= 4096 + 256 {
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
    #[serde(default)]
    pub read_active: bool,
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
    pub read_active: bool,
    pub read_raw: bool,
    pub cdda_playing: bool,
    pub cdda_paused: bool,
    /// LBA of the CD-DA sector currently playing (NOT pre-incremented, ensuring bit-exact SaveState reload!).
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
            status_fifo: VecDeque::with_capacity(64),
            data_fifo: Vec::new(),
            data_pos: 0,
            irq_enable: true,
            dma_enable: false,
            mei_flag: false,
            dei_flag: false,
            dma_ready: false,
            cur_lba: 0,
            end_lba: 0,
            read_active: false,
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
        self.read_active = false;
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

    /// Returns `true` when unread sector bytes remain in the current FIFO or streaming read range.
    #[inline]
    pub const fn has_unread_data(&self) -> bool {
        self.data_pos < self.data_fifo.len() || (self.read_active && self.cur_lba <= self.end_lba)
    }

    /// Returns `true` when CDC DMA Ch3 DRQ is asserted (strictly gated on `$04C0` `dma_enable`
    /// AND `$04C6` bit 4 transfer arm `dma_ready` so PIO reads are never stolen by DMAC Ch3).
    #[inline]
    pub const fn drq_pending(&self) -> bool {
        self.dma_enable && self.dma_ready && self.has_unread_data()
    }

    pub fn mount_storage(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        if storage_looks_like_cue_text(storage.as_mut()) {
            return Err(CoreError::InvalidMedia(String::from(
                "FM Towns CD-ROM slot received a standalone .cue manifest without companion .bin tracks; mount via .cue bundle or load_cue_manifest()",
            )));
        }
        let disc = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("FM Towns CD-ROM open failed: {e}")))?;
        self.tray = DiscTray::with_disc(Box::new(disc));
        self.cdda_playing = false;
        self.cdda_sector_valid = false;
        Ok(())
    }

    pub fn swap_storage(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        if storage_looks_like_cue_text(storage.as_mut()) {
            return Err(CoreError::InvalidMedia(String::from(
                "FM Towns CD-ROM hot-swap received a standalone .cue manifest without companion .bin tracks; use swap_cue_manifest()",
            )));
        }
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

    fn load_cue_manifest_inner(&mut self, cue_text: &str, hot_swap: bool) -> Result<(), CoreError> {
        let sheet = parse_cue(cue_text)
            .map_err(|e| CoreError::InvalidMedia(format!("invalid FM Towns .cue sheet: {e}")))?;

        // Match all referenced track files first so a missing-track error doesn't drop staged data.
        let mut match_indices: Vec<usize> = Vec::with_capacity(sheet.files.len());
        let mut use_counts = vec![0usize; self.staged_cue_tracks.len()];
        for cue_file in &sheet.files {
            let fname = cue_file
                .filename
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(&cue_file.filename);
            let idx = self
                .staged_cue_tracks
                .iter()
                .position(|(n, _)| {
                    let base = n.rsplit(['/', '\\']).next().unwrap_or(n);
                    base.eq_ignore_ascii_case(fname) || n.eq_ignore_ascii_case(&cue_file.filename)
                })
                .ok_or_else(|| {
                    CoreError::InvalidMedia(format!(
                        "missing staged FM Towns .cue track file '{fname}'"
                    ))
                })?;
            match_indices.push(idx);
            use_counts[idx] += 1;
        }

        // Drain staged_cue_tracks via core::mem::take so WASM linear memory is never doubled (`WH-12`).
        let mut staged = core::mem::take(&mut self.staged_cue_tracks);
        let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(match_indices.len());
        for idx in match_indices {
            use_counts[idx] -= 1;
            let buf = if use_counts[idx] == 0 {
                core::mem::take(&mut staged[idx].1)
            } else {
                staged[idx].1.clone()
            };
            files.push(Box::new(MemoryBlockStorage::new_read_only(buf)));
        }

        let disc = OpenedDisc::open_cue(cue_text, files)
            .map_err(|e| CoreError::InvalidMedia(format!("FM Towns .cue load failed: {e}")))?;
        if hot_swap {
            self.tray.mount_hot_swap(Box::new(disc));
        } else {
            self.tray = DiscTray::with_disc(Box::new(disc));
        }
        self.cdda_playing = false;
        self.cdda_sector_valid = false;
        Ok(())
    }

    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        self.load_cue_manifest_inner(cue_text, false)
    }

    /// Hot-swaps a multi-track `.cue` manifest using staged tracks without replacing the tray (`WH-05`).
    pub fn swap_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        self.load_cue_manifest_inner(cue_text, true)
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
    ///
    /// Keeps `cdda_lba` pointing to the currently playing sector until all 588 stereo samples are
    /// consumed so SaveState reload (`cdda_sector_valid = false`) re-fetches the exact same sector
    /// and resumes at `cdda_sample_idx` bit-exactly (`FMT-06`).
    pub fn next_cdda_sample(&mut self) -> (i16, i16) {
        if !self.cdda_playing || self.cdda_paused || !self.tray.has_disc() {
            return (0, 0);
        }
        if self.cdda_sample_idx >= CDDA_STEREO_SAMPLES_PER_SECTOR {
            self.cdda_lba = self.cdda_lba.wrapping_add(1);
            self.cdda_sample_idx = 0;
            self.cdda_sector_valid = false;
        }
        if !self.cdda_sector_valid {
            if self.cdda_lba > self.cdda_end_lba {
                self.cdda_playing = false;
                return (0, 0);
            }
            let lba = self.cdda_lba;
            let loaded = match self.tray.active_disc_mut() {
                Ok(disc) => read_cdda_sector_stereo(disc, lba, &mut self.cdda_sector_buf).is_ok(),
                Err(_) => false,
            };
            if !loaded {
                self.cdda_playing = false;
                return (0, 0);
            }
            self.cdda_sector_valid = true;
        }
        let sample = self.cdda_sector_buf[self.cdda_sample_idx];
        self.cdda_sample_idx += 1;
        sample
    }

    /// Loads the next single sector (`cur_lba`) into `data_fifo` for streaming multi-sector reads.
    fn load_next_stream_sector(&mut self) -> bool {
        if !self.read_active || self.cur_lba > self.end_lba || !self.tray.has_disc() {
            self.read_active = false;
            return false;
        }
        let lba = self.cur_lba;
        self.data_fifo.clear();
        self.data_pos = 0;
        if self.read_raw {
            let mut raw = [0u8; RAW_SECTOR_SIZE];
            if self.tray.read_sector_2352(lba, &mut raw).is_ok() {
                self.data_fifo.extend_from_slice(&raw);
                self.cur_lba = self.cur_lba.wrapping_add(1);
                true
            } else {
                self.read_active = false;
                false
            }
        } else {
            let mut sec = [0u8; USER_DATA_SIZE];
            if self.tray.read_sector_data(lba, &mut sec).is_ok() {
                self.data_fifo.extend_from_slice(&sec);
                self.cur_lba = self.cur_lba.wrapping_add(1);
                true
            } else {
                self.read_active = false;
                false
            }
        }
    }

    /// Reads one byte from CDC data FIFO (streaming sector-by-sector up to `end_lba`).
    #[inline]
    pub fn dma_read_byte(&mut self) -> Option<u8> {
        if self.data_pos >= self.data_fifo.len() && !self.load_next_stream_sector() {
            self.dma_ready = false;
            return None;
        }
        let b = self.data_fifo[self.data_pos];
        self.data_pos += 1;
        if self.data_pos >= self.data_fifo.len() {
            if self.read_active && self.cur_lba <= self.end_lba {
                // Stream next sector seamlessly on demand without raising premature dei_flag
                let _ = self.load_next_stream_sector();
            } else {
                self.read_active = false;
                self.dma_ready = false;
                self.dei_flag = true;
            }
        }
        Some(b)
    }

    fn push_status_packet(&mut self, s0: u8, s1: u8, s2: u8, s3: u8) {
        self.status_fifo.push_back(s0);
        self.status_fifo.push_back(s1);
        self.status_fifo.push_back(s2);
        self.status_fifo.push_back(s3);
    }

    fn finish_status(&mut self, want_sts: bool, want_irq: bool, s0: u8, s1: u8, s2: u8, s3: u8) {
        if want_sts {
            self.status_fifo.clear();
            self.push_status_packet(s0, s1, s2, s3);
        }
        if want_irq {
            self.mei_flag = true;
        }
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
        // Clear any residual parameters so leftover bytes never corrupt the next command (`FMT-06`).
        self.param_fifo.clear();

        // Authentic FM Towns CDC command flags:
        // bit 6 (0x40) = IRQ request (assert MEI on completion)
        // bit 5 (0x20) = STS request (emit 4-byte status packet(s) into status_fifo)
        let want_irq = (cmd & 0x40) != 0;
        let want_sts = (cmd & 0x20) != 0;
        let op = cmd & 0x9F;

        match op {
            0x00 => {
                // Seek MSF
                self.cur_lba = Self::parse_bcd_msf(p[0], p[1], p[2]);
                self.finish_status(want_sts, want_irq, 0x00, 0x00, 0x00, 0x00);
            }
            0x01..=0x03 => {
                // Streaming Read Mode 2 / Mode 1 / Raw (supports full start..=end_lba past 32 sectors!)
                let start_lba = Self::parse_bcd_msf(p[0], p[1], p[2]);
                let end_lba = Self::parse_bcd_msf(p[3], p[4], p[5]).max(start_lba);
                self.cur_lba = start_lba;
                self.end_lba = end_lba;
                self.read_raw = op == 0x03;
                self.read_active = false;
                self.dma_ready = false;
                self.dei_flag = false;
                self.data_fifo.clear();
                self.data_pos = 0;

                if !self.tray.has_disc() {
                    self.finish_status(want_sts, want_irq, 0x21, 0x08, 0x00, 0x00);
                    return;
                }

                self.read_active = true;
                if self.load_next_stream_sector() {
                    // Do NOT set dma_ready here: DMA is armed explicitly via $04C6 bit 4 + $04C0 dma_enable!
                    self.finish_status(want_sts, want_irq, 0x00, 0x00, 0x00, 0x00);
                } else {
                    self.finish_status(want_sts, want_irq, 0x21, 0x02, 0x00, 0x00);
                }
            }
            0x04 => {
                // Play Red Book CD-DA Audio
                if !self.tray.has_disc() {
                    self.finish_status(want_sts, want_irq, 0x21, 0x08, 0x00, 0x00);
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
                self.finish_status(want_sts, want_irq, 0x00, 0x03, 0x00, 0x00);
            }
            0x05 => {
                // Full Multi-Packet Read TOC (`0x16`/`0x17` pairs for A0, A1, A2, and every track)
                if let Ok(disc) = self.tray.active_disc() {
                    let toc = disc.toc();
                    let first = toc.tracks.first().map_or(1, |t| t.number);
                    let last = toc.tracks.last().map_or(1, |t| t.number);
                    let lead_out = Msf::from_lba(toc.total_sectors);
                    let tracks: Vec<(u8, u8, Msf)> = toc
                        .tracks
                        .iter()
                        .map(|t| {
                            let ctrl = if t.mode.is_audio() { 0x00u8 } else { 0x40u8 };
                            (ctrl, t.number, Msf::from_lba(t.start_lba))
                        })
                        .collect();

                    if want_sts {
                        self.status_fifo.clear();
                        // First track (Point 0xA0)
                        self.push_status_packet(0x16, 0x00, 0xA0, 0x00);
                        self.push_status_packet(0x17, u8_to_bcd(first).unwrap_or(1), 0x00, 0x00);
                        // Last track (Point 0xA1)
                        self.push_status_packet(0x16, 0x00, 0xA1, 0x00);
                        self.push_status_packet(0x17, u8_to_bcd(last).unwrap_or(1), 0x00, 0x00);
                        // Lead-out MSF (Point 0xA2)
                        self.push_status_packet(0x16, 0x00, 0xA2, 0x00);
                        self.push_status_packet(
                            0x17,
                            u8_to_bcd(lead_out.minute).unwrap_or(0),
                            u8_to_bcd(lead_out.second).unwrap_or(0),
                            u8_to_bcd(lead_out.frame).unwrap_or(0),
                        );
                        // Per-track start MSF entries
                        for (ctrl, num, msf) in tracks {
                            self.push_status_packet(0x16, ctrl, u8_to_bcd(num).unwrap_or(1), 0x00);
                            self.push_status_packet(
                                0x17,
                                u8_to_bcd(msf.minute).unwrap_or(0),
                                u8_to_bcd(msf.second).unwrap_or(0),
                                u8_to_bcd(msf.frame).unwrap_or(0),
                            );
                        }
                        self.push_status_packet(0x00, 0x00, 0x00, 0x00);
                    }
                    if want_irq {
                        self.mei_flag = true;
                    }
                } else {
                    self.finish_status(want_sts, want_irq, 0x21, 0x08, 0x00, 0x00);
                }
            }
            0x06 => {
                // Full 3-Packet Read SubQ (Track/Index, Relative MSF, Absolute MSF)
                if let Ok(disc) = self.tray.active_disc() {
                    let cur = if self.cdda_playing {
                        self.cdda_lba
                    } else {
                        self.cur_lba
                    };
                    let toc = disc.toc();
                    let (ctrl, trk_num, trk_start) = toc
                        .track_at_lba(cur)
                        .map(|t| {
                            let c = if t.mode.is_audio() { 0x00u8 } else { 0x40u8 };
                            (c, t.number, t.start_lba)
                        })
                        .unwrap_or((0x00, 1, 0));
                    let rel_msf = Msf::from_lba(cur.saturating_sub(trk_start));
                    let abs_msf = Msf::from_lba(cur);
                    if want_sts {
                        self.status_fifo.clear();
                        // Packet 0: Control / Track / Index
                        self.push_status_packet(0x18, ctrl, u8_to_bcd(trk_num).unwrap_or(1), 0x01);
                        // Packet 1: Track-relative MSF
                        self.push_status_packet(
                            0x19,
                            u8_to_bcd(rel_msf.minute).unwrap_or(0),
                            u8_to_bcd(rel_msf.second).unwrap_or(0),
                            u8_to_bcd(rel_msf.frame).unwrap_or(0),
                        );
                        // Packet 2: Absolute disc MSF
                        self.push_status_packet(
                            0x19,
                            u8_to_bcd(abs_msf.minute).unwrap_or(0),
                            u8_to_bcd(abs_msf.second).unwrap_or(0),
                            u8_to_bcd(abs_msf.frame).unwrap_or(0),
                        );
                    }
                    if want_irq {
                        self.mei_flag = true;
                    }
                } else {
                    self.finish_status(want_sts, want_irq, 0x21, 0x08, 0x00, 0x00);
                }
            }
            0x80 => {
                // Drive status (`0x80` / `0xA0` with STS / `0xE0` with IRQ+STS)
                if self.tray.has_disc() {
                    let st1 = if self.cdda_playing {
                        if self.cdda_paused {
                            0x01
                        } else {
                            0x03
                        }
                    } else {
                        0x00
                    };
                    self.finish_status(want_sts, want_irq, 0x00, st1, 0x00, 0x00);
                } else {
                    self.finish_status(want_sts, want_irq, 0x00, 0x08, 0x00, 0x00);
                }
            }
            0x84 => {
                // Authentic FM Towns CDC `0x84`: Stop CD-DA
                self.cdda_playing = false;
                self.cdda_paused = false;
                self.cdda_sector_valid = false;
                self.finish_status(want_sts, want_irq, 0x00, 0x00, 0x00, 0x00);
            }
            0x85 => {
                // Authentic FM Towns CDC `0x85`: Pause CD-DA
                if self.cdda_playing {
                    self.cdda_paused = true;
                }
                self.finish_status(want_sts, want_irq, 0x00, 0x01, 0x00, 0x00);
            }
            0x87 => {
                // Authentic FM Towns CDC `0x87`: Resume CD-DA
                if self.cdda_playing {
                    self.cdda_paused = false;
                }
                self.finish_status(want_sts, want_irq, 0x00, 0x03, 0x00, 0x00);
            }
            _ => {
                self.finish_status(want_sts, want_irq, 0x00, 0x00, 0x00, 0x00);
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
                if self.has_unread_data() {
                    st |= 0x10; // DTS (data available for PIO or DMA)
                }
                if self.drq_pending() {
                    st |= 0x02; // DRQ (DMA request active)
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
            0x04C6 => {
                if (val & 0x10) != 0 && self.has_unread_data() {
                    self.dma_ready = true;
                } else if (val & 0x10) == 0 {
                    self.dma_ready = false;
                }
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
            read_active: self.read_active,
            read_raw: self.read_raw,
            cdda_playing: self.cdda_playing,
            cdda_paused: self.cdda_paused,
            cdda_lba: self.cdda_lba,
            cdda_end_lba: self.cdda_end_lba,
            cdda_sample_idx: self.cdda_sample_idx,
            cdda_sector_valid: false, // Re-fetched deterministically from same cdda_lba on next sample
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
        self.read_active = snap.read_active;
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
    #[serde(default)]
    pub id_latch: u8,
    pub ctrl_reg: u8,
    pub irq_pending: bool,
    pub cdb: Vec<u8>,
    pub cdb_expected: usize,
    pub data_buf: Vec<u8>,
    pub data_pos: usize,
    pub write_lba: u64,
    pub write_blocks: u32,
    #[serde(default)]
    pub read_lba: u64,
    #[serde(default)]
    pub read_blocks_rem: u32,
    pub status_byte: u8,
    pub sense_key: u8,
    pub hdd_geom: Option<ScsiHddGeometry>,
}

/// Clean-room Fujitsu FM Towns SCSI Controller (`$0C30`/`$0C32`) backed by [`CowBlockStorage`].
pub struct TownsScsi {
    pub hdd: Option<CowBlockStorage>,
    pub hdd_geom: Option<ScsiHddGeometry>,
    pub phase: ScsiPhase,
    pub target_id: u8,
    /// SCSI bus ID bitmask latched on `$0C30` write while in `BusFree` prior to `SEL`.
    pub id_latch: u8,
    /// Authentic FM Towns `$0C32` control byte (`bit 7=WEN, 6=IMSK, 5=RMSK, 4=ATN, 2=SEL, 1=DMAE, 0=RST`).
    pub ctrl_reg: u8,
    pub irq_pending: bool,
    pub cdb: Vec<u8>,
    pub cdb_expected: usize,
    pub data_buf: Vec<u8>,
    pub data_pos: usize,
    /// Streaming WRITE(6/10) next LBA & remaining sector count.
    pub write_lba: u64,
    pub write_blocks: u32,
    /// Streaming READ(6/10) next LBA & remaining sector count (past the buffered sector).
    pub read_lba: u64,
    pub read_blocks_rem: u32,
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
            id_latch: 0,
            ctrl_reg: 0,
            irq_pending: false,
            cdb: Vec::with_capacity(12),
            cdb_expected: 0,
            data_buf: Vec::new(),
            data_pos: 0,
            write_lba: 0,
            write_blocks: 0,
            read_lba: 0,
            read_blocks_rem: 0,
            status_byte: 0,
            sense_key: 0,
        }
    }

    pub fn reset(&mut self) {
        self.phase = ScsiPhase::BusFree;
        self.id_latch = 0;
        self.ctrl_reg = 0;
        self.irq_pending = false;
        self.cdb.clear();
        self.cdb_expected = 0;
        self.data_buf.clear();
        self.data_pos = 0;
        self.write_lba = 0;
        self.write_blocks = 0;
        self.read_lba = 0;
        self.read_blocks_rem = 0;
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

    /// Returns `true` when SCSI IRQ8 output to PIC is active (`irq_pending && IMSK bit 6`).
    #[inline]
    pub const fn irq_output(&self) -> bool {
        self.irq_pending && (self.ctrl_reg & 0x40) != 0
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

    /// Reads `count` sectors from SCSI HDD starting at `lba` into `out` (honors 256B/512B/1024B/2048B sectors!).
    pub fn read_sectors(
        &mut self,
        lba: u64,
        count: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), CoreError> {
        let (Some(hdd), Some(geom)) = (self.hdd.as_mut(), self.hdd_geom) else {
            return Err(CoreError::InvalidState(String::from("no SCSI HDD mounted")));
        };
        let sec_size = u64::from(geom.sector_size.max(256));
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
        let sec_size = u64::from(geom.sector_size.max(256));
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
    pub const fn dma_enabled(&self) -> bool {
        (self.ctrl_reg & 0x02) != 0
    }

    #[inline]
    pub const fn drq_in_pending(&self) -> bool {
        self.dma_enabled()
            && matches!(self.phase, ScsiPhase::DataIn)
            && (self.data_pos < self.data_buf.len() || self.read_blocks_rem > 0)
    }

    #[inline]
    pub const fn drq_out_pending(&self) -> bool {
        self.dma_enabled()
            && matches!(self.phase, ScsiPhase::DataOut)
            && (self.data_pos < self.data_buf.len() || self.write_blocks > 0)
    }

    fn load_next_read_sector(&mut self) -> bool {
        if self.read_blocks_rem == 0 {
            return false;
        }
        let lba = self.read_lba;
        let mut sec = Vec::new();
        if self.read_sectors(lba, 1, &mut sec).is_ok() {
            self.data_buf = sec;
            self.data_pos = 0;
            self.read_lba = self.read_lba.wrapping_add(1);
            self.read_blocks_rem -= 1;
            true
        } else {
            self.read_blocks_rem = 0;
            self.sense_key = 0x05;
            self.status_byte = 0x02;
            false
        }
    }

    pub fn dma_read_byte(&mut self) -> Option<u8> {
        if !matches!(self.phase, ScsiPhase::DataIn) {
            return None;
        }
        if self.data_pos >= self.data_buf.len() && !self.load_next_read_sector() {
            self.phase = ScsiPhase::Status;
            self.irq_pending = true;
            return None;
        }
        let b = self.data_buf[self.data_pos];
        self.data_pos += 1;
        if self.data_pos >= self.data_buf.len() {
            if self.read_blocks_rem > 0 {
                if !self.load_next_read_sector() {
                    self.phase = ScsiPhase::Status;
                    self.irq_pending = true;
                }
            } else {
                self.phase = ScsiPhase::Status;
                self.irq_pending = true;
            }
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
            if self.write_sectors(lba, &buf).is_ok() {
                self.write_lba = self.write_lba.wrapping_add(1);
                self.write_blocks = self.write_blocks.saturating_sub(1);
                if self.write_blocks > 0 {
                    // Stream next sector cleanly
                    self.data_pos = 0;
                } else {
                    self.status_byte = 0x00;
                    self.phase = ScsiPhase::Status;
                    self.irq_pending = true;
                }
            } else {
                self.write_blocks = 0;
                self.sense_key = 0x05;
                self.status_byte = 0x02;
                self.phase = ScsiPhase::Status;
                self.irq_pending = true;
            }
        }
        true
    }

    fn execute_cdb(&mut self) {
        let op = self.cdb.first().copied().unwrap_or(0);
        self.data_buf.clear();
        self.data_pos = 0;
        self.read_blocks_rem = 0;
        self.write_blocks = 0;
        self.status_byte = 0x00;

        if self.hdd.is_none() || self.target_id != 0 {
            self.sense_key = 0x02; // Not ready
            self.status_byte = 0x02; // CHECK CONDITION
            self.phase = ScsiPhase::Status;
            self.irq_pending = true;
            return;
        }

        let geom = self.hdd_geom.unwrap_or_default();
        let sec_size = usize::from(geom.sector_size.max(256));

        match op {
            0x00 => {
                // TEST UNIT READY
                self.phase = ScsiPhase::Status;
            }
            0x03 => {
                // REQUEST SENSE (honors cdb[4] Allocation Length!)
                let alloc_len = usize::from(self.cdb.get(4).copied().unwrap_or(0));
                let mut sense = vec![0u8; 18];
                sense[0] = 0x70;
                sense[2] = self.sense_key;
                sense[7] = 10;
                self.sense_key = 0;
                if alloc_len == 0 {
                    self.phase = ScsiPhase::Status;
                } else {
                    sense.truncate(alloc_len);
                    self.data_buf = sense;
                    self.phase = ScsiPhase::DataIn;
                }
            }
            0x12 => {
                // INQUIRY (honors cdb[4] Allocation Length!)
                let alloc_len = usize::from(self.cdb.get(4).copied().unwrap_or(0));
                let mut inq = vec![0u8; 36];
                inq[0] = 0x00; // Direct-access block device
                inq[2] = 0x02; // SCSI-2
                inq[4] = 31;
                inq[8..16].copy_from_slice(b"WASMULAT");
                inq[16..32].copy_from_slice(b"FMTOWNS SCSI HDD");
                inq[32..36].copy_from_slice(b"0001");
                if alloc_len == 0 {
                    self.phase = ScsiPhase::Status;
                } else {
                    inq.truncate(alloc_len);
                    self.data_buf = inq;
                    self.phase = ScsiPhase::DataIn;
                }
            }
            0x25 => {
                // READ CAPACITY(10) (8 bytes BE: last_lba, authentic block_len incl. 256B .hdi!)
                let last_lba = geom.total_sectors.saturating_sub(1) as u32;
                let blk_len = u32::from(geom.sector_size.max(256));
                self.data_buf.extend_from_slice(&last_lba.to_be_bytes());
                self.data_buf.extend_from_slice(&blk_len.to_be_bytes());
                self.phase = ScsiPhase::DataIn;
            }
            0x08 | 0x28 => {
                // READ(6) (up to 256 blocks when cdb[4]==0) & READ(10) (up to 65,535 blocks) via streaming!
                let (lba, blocks) = if op == 0x08 {
                    let l = (u64::from(self.cdb[1] & 0x1F) << 16)
                        | (u64::from(self.cdb[2]) << 8)
                        | u64::from(self.cdb[3]);
                    let b = if self.cdb[4] == 0 {
                        256u32
                    } else {
                        u32::from(self.cdb[4])
                    };
                    (l, b)
                } else {
                    let l = u64::from(u32::from_be_bytes([
                        self.cdb[2],
                        self.cdb[3],
                        self.cdb[4],
                        self.cdb[5],
                    ]));
                    let b = u32::from(u16::from_be_bytes([self.cdb[7], self.cdb[8]]));
                    (l, b)
                };
                if blocks == 0 {
                    self.phase = ScsiPhase::Status;
                } else if lba.saturating_add(u64::from(blocks)) > geom.total_sectors {
                    self.sense_key = 0x05;
                    self.status_byte = 0x02;
                    self.phase = ScsiPhase::Status;
                } else {
                    self.read_lba = lba;
                    self.read_blocks_rem = blocks;
                    if self.load_next_read_sector() {
                        self.phase = ScsiPhase::DataIn;
                    } else {
                        self.phase = ScsiPhase::Status;
                    }
                }
            }
            0x0A | 0x2A => {
                // WRITE(6) (up to 256 blocks) & WRITE(10) (up to 65,535 blocks) via streaming!
                let (lba, blocks) = if op == 0x0A {
                    let l = (u64::from(self.cdb[1] & 0x1F) << 16)
                        | (u64::from(self.cdb[2]) << 8)
                        | u64::from(self.cdb[3]);
                    let b = if self.cdb[4] == 0 {
                        256u32
                    } else {
                        u32::from(self.cdb[4])
                    };
                    (l, b)
                } else {
                    let l = u64::from(u32::from_be_bytes([
                        self.cdb[2],
                        self.cdb[3],
                        self.cdb[4],
                        self.cdb[5],
                    ]));
                    let b = u32::from(u16::from_be_bytes([self.cdb[7], self.cdb[8]]));
                    (l, b)
                };
                if blocks == 0 {
                    self.phase = ScsiPhase::Status;
                } else if lba.saturating_add(u64::from(blocks)) > geom.total_sectors {
                    self.sense_key = 0x05;
                    self.status_byte = 0x02;
                    self.phase = ScsiPhase::Status;
                } else {
                    self.write_lba = lba;
                    self.write_blocks = blocks;
                    self.data_buf = vec![0u8; sec_size];
                    self.data_pos = 0;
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
                // Authentic FM Towns SCSI Bus Status Register (`$0C32` Read):
                // bit 7 = REQ, bit 6 = I/O, bit 5 = MSG, bit 4 = C/D, bit 3 = BUSY,
                // bit 1 = INT, bit 0 = PERR
                let mut st = 0u8;
                match self.phase {
                    ScsiPhase::BusFree => {}
                    ScsiPhase::DataOut => st |= 0x88, // REQ | BUSY
                    ScsiPhase::DataIn => st |= 0xC8,  // REQ | IO | BUSY
                    ScsiPhase::Command => st |= 0x98, // REQ | CD | BUSY
                    ScsiPhase::Status => st |= 0xD8,  // REQ | IO | CD | BUSY
                    ScsiPhase::MessageIn => st |= 0xF8, // REQ | IO | MSG | CD | BUSY
                }
                if self.irq_pending {
                    st |= 0x02; // INT
                }
                st
            }
            0x0C34 => 0xFF,
            _ => 0xFF,
        }
    }

    pub fn write_io(&mut self, port: u16, val: u8) {
        match port {
            0x0C30 => match self.phase {
                ScsiPhase::BusFree => {
                    // Latch SCSI target/initiator ID bitmask prior to SEL (`$0C32` bit 2)
                    self.id_latch = val;
                }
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
                // Authentic FM Towns SCSI Control Register (`$0C32` Write):
                // bit 7=WEN, bit 6=IMSK, bit 5=RMSK, bit 4=ATN, bit 2=SEL, bit 1=DMAE, bit 0=RST
                if (val & 0x01) != 0 {
                    self.reset();
                    self.ctrl_reg = val;
                    return;
                }
                let prev_sel = (self.ctrl_reg & 0x04) != 0;
                let next_sel = (val & 0x04) != 0;
                self.ctrl_reg = val;

                if next_sel && !prev_sel && matches!(self.phase, ScsiPhase::BusFree) {
                    // Select target from latched `$0C30` bitmask (bits 6..0; bit 7 = initiator ID 7)
                    let target_bits = self.id_latch & 0x7F;
                    if target_bits != 0 {
                        let tid = target_bits.trailing_zeros() as u8;
                        self.target_id = tid;
                        if tid == 0 && self.hdd.is_some() {
                            self.cdb.clear();
                            self.cdb_expected = 0;
                            self.phase = ScsiPhase::Command;
                            self.irq_pending = false;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub fn save_state(&self) -> TownsScsiSnapshot {
        TownsScsiSnapshot {
            phase: self.phase,
            target_id: self.target_id,
            id_latch: self.id_latch,
            ctrl_reg: self.ctrl_reg,
            irq_pending: self.irq_pending,
            cdb: self.cdb.clone(),
            cdb_expected: self.cdb_expected,
            data_buf: self.data_buf.clone(),
            data_pos: self.data_pos,
            write_lba: self.write_lba,
            write_blocks: self.write_blocks,
            read_lba: self.read_lba,
            read_blocks_rem: self.read_blocks_rem,
            status_byte: self.status_byte,
            sense_key: self.sense_key,
            hdd_geom: self.hdd_geom,
        }
    }

    pub fn load_state(&mut self, snap: &TownsScsiSnapshot) {
        self.phase = snap.phase;
        self.target_id = snap.target_id & 7;
        self.id_latch = snap.id_latch;
        self.ctrl_reg = snap.ctrl_reg;
        self.irq_pending = snap.irq_pending;
        self.cdb = snap.cdb.clone();
        self.cdb_expected = snap.cdb_expected;
        self.data_buf = snap.data_buf.clone();
        self.data_pos = snap.data_pos.min(self.data_buf.len());
        self.write_lba = snap.write_lba;
        self.write_blocks = snap.write_blocks;
        self.read_lba = snap.read_lba;
        self.read_blocks_rem = snap.read_blocks_rem;
        self.status_byte = snap.status_byte;
        self.sense_key = snap.sense_key;
    }
}

// ============================================================================
// Live BlockStorage Adapters for Anex86 `.fdi` and `.d88` on MB8877A (`Wd2793`)
// ============================================================================

/// Live [`BlockStorage`] slice adapter exposing the linear CHS payload after an Anex86 4096B
/// `.fdi` header directly on the caller's underlying [`BlockStorage`], so hardware MB8877A writes
/// and HLE writes mutate and flush the real host `.fdi` file in-place.
struct FdiBackedBlockStorage {
    inner: Box<dyn BlockStorage>,
    header_bytes: u64,
    data_bytes: u64,
}

impl BlockStorage for FdiBackedBlockStorage {
    #[inline]
    fn len(&self) -> u64 {
        self.data_bytes
    }

    #[inline]
    fn is_writable(&self) -> bool {
        self.inner.is_writable()
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset >= self.data_bytes {
            return Ok(0);
        }
        let max = (self.data_bytes - offset).min(out.len() as u64) as usize;
        self.inner
            .read_at(self.header_bytes + offset, &mut out[..max])
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        if !self.inner.is_writable() {
            return Err(StorageError::ReadOnly);
        }
        if offset >= self.data_bytes {
            return Ok(0);
        }
        let max = (self.data_bytes - offset).min(data.len() as u64) as usize;
        self.inner
            .write_at(self.header_bytes + offset, &data[..max])
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.inner.flush()
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.inner.is_dirty()
    }
}

/// Live [`BlockStorage`] adapter bridging a `.d88` container onto `Wd2793`'s linear CHS
/// `FloppyDrive` while flushing serialized `.d88` bytes back to the caller's host `BlockStorage`.
struct D88BackedBlockStorage {
    inner: Box<dyn BlockStorage>,
    d88: D88Image,
    geom: DiskGeometry,
    dirty: bool,
}

impl D88BackedBlockStorage {
    fn infer_geometry(d88: &D88Image) -> DiskGeometry {
        let disk = d88.active_disk();
        for trk in disk.tracks() {
            if !trk.is_empty() {
                let spt = trk.len().clamp(1, 36) as u8;
                let sec_size = trk
                    .sectors
                    .first()
                    .map_or(1024u16, |s| s.data.len().clamp(128, 1024) as u16);
                let tracks = match d88.media_type() {
                    D88MediaType::TwoHd => 77,
                    D88MediaType::TwoDd | D88MediaType::OneDd => 80,
                    D88MediaType::TwoD | D88MediaType::OneD => 40,
                };
                let g = DiskGeometry {
                    tracks,
                    sides: 2,
                    sectors_per_track: spt,
                    sector_size: sec_size,
                };
                if g.is_valid() {
                    return g;
                }
            }
        }
        match d88.media_type() {
            D88MediaType::TwoHd => GEOM_FMTOWNS_1230K,
            D88MediaType::TwoDd | D88MediaType::OneDd => GEOM_DOS_720K,
            D88MediaType::TwoD | D88MediaType::OneD => GEOM_PC88_2D_320K,
        }
    }

    #[inline]
    fn sector_n_code(&self) -> u8 {
        match self.geom.sector_size {
            128 => 0,
            256 => 1,
            512 => 2,
            1024 => 3,
            _ => 2,
        }
    }

    fn offset_to_chs(&self, offset: u64) -> Option<(u8, u8, u8, usize)> {
        let sec_size = u64::from(self.geom.sector_size);
        let lba = offset / sec_size;
        let in_sec = (offset % sec_size) as usize;
        let spt = u64::from(self.geom.sectors_per_track);
        let sides = u64::from(self.geom.sides);
        let rec = (lba % spt) + 1;
        let head = (lba / spt) % sides;
        let cyl = lba / (spt * sides);
        if cyl >= u64::from(self.geom.tracks) {
            return None;
        }
        Some((cyl as u8, head as u8, rec as u8, in_sec))
    }
}

impl BlockStorage for D88BackedBlockStorage {
    #[inline]
    fn len(&self) -> u64 {
        self.geom.byte_len()
    }

    #[inline]
    fn is_writable(&self) -> bool {
        self.inner.is_writable() && !self.d88.is_write_protected()
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        let total = self.len();
        if offset >= total || out.is_empty() {
            return Ok(0);
        }
        let sec_size = usize::from(self.geom.sector_size);
        let mut done = 0usize;
        while done < out.len() {
            let cur = offset + (done as u64);
            let Some((cyl, head, rec, in_sec)) = self.offset_to_chs(cur) else {
                break;
            };
            let take = (sec_size - in_sec).min(out.len() - done);
            let trk_idx = usize::from(cyl) * usize::from(self.geom.sides) + usize::from(head);
            let n_code = self.sector_n_code();
            if let Some((_, sec)) = self.d88.find_sector(trk_idx, cyl, head, rec, n_code) {
                let avail = sec.data.len().saturating_sub(in_sec).min(take);
                out[done..done + avail].copy_from_slice(&sec.data[in_sec..in_sec + avail]);
                if avail < take {
                    out[done + avail..done + take].fill(0);
                }
            } else {
                out[done..done + take].fill(0);
            }
            done += take;
        }
        Ok(done)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        if !self.is_writable() {
            return Err(StorageError::ReadOnly);
        }
        let total = self.len();
        if offset >= total || data.is_empty() {
            return Ok(0);
        }
        let sec_size = usize::from(self.geom.sector_size);
        let n_code = match self.geom.sector_size {
            128 => 0u8,
            256 => 1,
            512 => 2,
            1024 => 3,
            _ => 2,
        };
        let mut done = 0usize;
        while done < data.len() {
            let cur = offset + (done as u64);
            let Some((cyl, head, rec, in_sec)) = self.offset_to_chs(cur) else {
                break;
            };
            let take = (sec_size - in_sec).min(data.len() - done);
            let trk_idx = usize::from(cyl) * usize::from(self.geom.sides) + usize::from(head);
            if self
                .d88
                .find_sector(trk_idx, cyl, head, rec, n_code)
                .is_none()
            {
                // Lazily format track if unformatted D88
                let ids: Vec<(u8, u8, u8, u8)> = (1..=self.geom.sectors_per_track)
                    .map(|r| (cyl, head, r, n_code))
                    .collect();
                let _ = self
                    .d88
                    .format_track_from_ids(trk_idx, &ids, D88_DENSITY_MFM, 0x00);
            }
            let mut sector_buf = vec![0u8; sec_size];
            if let Some((_, existing)) = self.d88.find_sector(trk_idx, cyl, head, rec, n_code) {
                let copy = existing.data.len().min(sec_size);
                sector_buf[..copy].copy_from_slice(&existing.data[..copy]);
            }
            sector_buf[in_sec..in_sec + take].copy_from_slice(&data[done..done + take]);
            let _ = self
                .d88
                .write_sector_data(trk_idx, cyl, head, rec, n_code, &sector_buf, false);
            self.dirty = true;
            done += take;
        }
        Ok(done)
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        if self.dirty && self.inner.is_writable() {
            let bytes = self.d88.to_bytes();
            let mut off = 0u64;
            let mut rem = bytes.as_slice();
            while !rem.is_empty() && off < self.inner.len() {
                let n = self.inner.write_at(off, rem)?;
                if n == 0 {
                    break;
                }
                off += n as u64;
                rem = &rem[n..];
            }
            self.inner.flush()?;
            self.dirty = false;
        }
        Ok(())
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Container metadata for reconstructing `.fdi` / `.d88` exports from live `Wd2793` storage.
enum FddContainer {
    None,
    Raw,
    Fdi {
        header: Vec<u8>,
    },
    D88 {
        template: Box<D88Image>,
        geom: DiskGeometry,
    },
}

// ============================================================================
// Unified FM Towns Storage Controller (CD-ROM + Dual MB8877A FDD + CoW SCSI HDD)
// ============================================================================

/// Serializable SaveState snapshot for [`FmTownsStorage`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FmTownsStorageState {
    pub cdc: TownsCdcSnapshot,
    pub fdc: Wd2793Snapshot,
    pub fdd_drive_ctrl: u8,
    #[serde(default = "default_fdd_drive_sel")]
    pub fdd_drive_sel: u8,
    pub fdd_mode_reg: u8,
    pub fdc_irq_prev: bool,
    #[serde(default)]
    pub fdc_dma_word_phase: bool,
    pub scsi: TownsScsiSnapshot,
}

#[inline]
const fn default_fdd_drive_sel() -> u8 {
    0x01
}

/// Complete FM Towns storage subsystem combining Towns CDC CD-ROM, Dual Fujitsu MB8877A (`Wd2793`)
/// FDD (`$0200..=$020E`), and authentic FM Towns CoW SCSI HDD (`$0C30`/`$0C32`).
pub struct FmTownsStorage {
    pub cdc: TownsCdc,
    /// Authentic Fujitsu MB8877A (WD1793/WD2793-compatible) Floppy Disk Controller.
    pub fdc: Wd2793,
    /// `$0208` Drive Control register (`bit 0=IRQEN, 1=DDEN, 2=SIDE, 4=MOTOR, 5=CLKSEL`).
    pub fdd_drive_ctrl: u8,
    /// `$020C` Drive Select register (`bit 0=FDD0, bit 1=FDD1`).
    pub fdd_drive_sel: u8,
    /// `$020E` FDD Mode / Speed register (`bit 0=2HD/2DD, bit 1=3MODE`).
    pub fdd_mode_reg: u8,
    pub fdc_irq_prev: bool,
    /// Tracks odd/even byte phase when uPD71071 DMAC Ch0 runs in 16-bit word mode.
    pub fdc_dma_word_phase: bool,
    fdd_container: [FddContainer; 2],
    pub scsi: TownsScsi,
}

impl Default for FmTownsStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl FmTownsStorage {
    pub fn new() -> Self {
        let mut fdc = Wd2793::with_layout(Wd2793BusLayout::Standard7FF8, 8_000_000);
        fdc.set_motor_spinup_cycles(0);
        fdc.set_drive_select(Some(0));
        Self {
            cdc: TownsCdc::new(),
            fdc,
            fdd_drive_ctrl: 0x03, // IRQEN + DDEN enabled by default
            fdd_drive_sel: 0x01,  // Drive 0 selected
            fdd_mode_reg: 0x01,   // 2HD default
            fdc_irq_prev: false,
            fdc_dma_word_phase: false,
            fdd_container: [FddContainer::None, FddContainer::None],
            scsi: TownsScsi::new(),
        }
    }

    pub fn reset(&mut self) {
        self.cdc.reset();
        self.fdc.reset();
        self.fdc.set_motor_spinup_cycles(0);
        self.fdc.set_drive_select(Some(0));
        self.fdd_drive_ctrl = 0x03;
        self.fdd_drive_sel = 0x01;
        self.fdd_mode_reg = 0x01;
        self.fdc_irq_prev = false;
        self.fdc_dma_word_phase = false;
        self.scsi.reset();
    }

    /// Returns `true` when FDC IRQ6 is enabled (`$0208` bit 0 `IRQEN`).
    #[inline]
    pub const fn fdd_irq_enabled(&self) -> bool {
        (self.fdd_drive_ctrl & 0x01) != 0
    }

    /// Returns `true` when MB8877A INTRQ should assert PIC IRQ6.
    #[inline]
    pub const fn fdc_irq_active(&self) -> bool {
        self.fdc.intrq() && self.fdd_irq_enabled()
    }

    /// Mounts a writable floppy disk (`.bin` 1.23M/1.18M/1.44M/720K/640K, `.fdi`, `.d88`) into
    /// FDD0 (`drive=0`) or FDD1 (`drive=1`) using live shared `BlockStorage` on `Wd2793`!
    pub fn mount_fdd(
        &mut self,
        drive: usize,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<Upd765MediaKind, CoreError> {
        if drive >= 2 {
            return Err(CoreError::InvalidSlot((drive + 1) as u8));
        }
        let len = storage.len();
        if len < 128 {
            return Err(CoreError::InvalidMedia(format!(
                "FM Towns FDD{drive} image too small ({len} bytes)"
            )));
        }

        let probe_len = (len as usize).min(688);
        let mut prefix = vec![0u8; probe_len];
        storage.read_exact_at(0, &mut prefix)?;

        // 1. Anex86 `.fdi` (4096-byte header + linear payload) backed live by caller's storage
        if let Some(fdi_hdr) = FdiHeader::parse(&prefix, len) {
            let hdr_len = fdi_hdr.header_size as usize;
            let mut header = vec![0u8; hdr_len];
            storage.read_exact_at(0, &mut header)?;
            let wrapper = FdiBackedBlockStorage {
                inner: storage,
                header_bytes: u64::from(fdi_hdr.header_size),
                data_bytes: u64::from(fdi_hdr.fdd_size),
            };
            self.fdc
                .mount_disk_with_geometry(drive, Box::new(wrapper), fdi_hdr.geometry)
                .map_err(|e| {
                    CoreError::InvalidMedia(format!("FM Towns FDD{drive} .fdi mount failed: {e}"))
                })?;
            self.fdd_container[drive] = FddContainer::Fdi { header };
            self.fdc.set_motor(true);
            return Ok(Upd765MediaKind::Raw(fdi_hdr.geometry));
        }

        // 2. `.d88` container backed live by caller's storage
        if len <= 8 * 1024 * 1024 && prefix.len() >= 688 {
            let wp_ok = prefix[0x1A] == 0x00 || prefix[0x1A] == 0x10;
            let media_ok = D88MediaType::from_byte(prefix[0x1B]).is_some();
            let declared_size =
                u32::from_le_bytes([prefix[0x1C], prefix[0x1D], prefix[0x1E], prefix[0x1F]]) as u64;
            if wp_ok && media_ok && declared_size >= 688 && declared_size <= len {
                if let Ok(all_bytes) = storage.read_all() {
                    if D88Image::looks_like_d88(&all_bytes) {
                        if let Ok(d88) = D88Image::parse(&all_bytes) {
                            let geom = D88BackedBlockStorage::infer_geometry(&d88);
                            let media = d88.media_type();
                            let template = Box::new(d88.clone());
                            let wrapper = D88BackedBlockStorage {
                                inner: storage,
                                d88,
                                geom,
                                dirty: false,
                            };
                            self.fdc
                                .mount_disk_with_geometry(drive, Box::new(wrapper), geom)
                                .map_err(|e| {
                                    CoreError::InvalidMedia(format!(
                                        "FM Towns FDD{drive} .d88 mount failed: {e}"
                                    ))
                                })?;
                            self.fdd_container[drive] = FddContainer::D88 { template, geom };
                            self.fdc.set_motor(true);
                            return Ok(Upd765MediaKind::D88(media));
                        }
                    }
                }
            }
        }

        // 3. Raw flat `.bin` (1.23M, 1.18M, 1.44M, 1.2M, 720K, 640K, etc.) directly via Wd2793::mount_pc_disk!
        let geom = self.fdc.mount_pc_disk(drive, storage).map_err(|e| {
            CoreError::InvalidMedia(format!("FM Towns FDD{drive} mount failed: {e}"))
        })?;
        self.fdd_container[drive] = FddContainer::Raw;
        self.fdc.set_motor(true);
        Ok(Upd765MediaKind::Raw(geom))
    }

    pub fn eject_fdd(&mut self, drive: usize) {
        if drive < 2 {
            let _ = self.fdc.eject_disk(drive);
            self.fdd_container[drive] = FddContainer::None;
        }
    }

    /// Reads authentic Fujitsu FM Towns MB8877A FDC ports (`$0200..=$020E`):
    /// - `$0200`: MB8877A Status Register (clears INTRQ)
    /// - `$0202`: MB8877A Track Register
    /// - `$0204`: MB8877A Sector Register
    /// - `$0206`: MB8877A Data Register
    /// - `$0208`: FDD Drive Status (`bit 0=INT, 1=RDY, 2=MOTOR, 3=HISPD, 7=DCHG`)
    /// - `$020C`: Drive Select Register
    /// - `$020E`: Mode / Speed Register
    pub fn read_fdd_io(&mut self, port: u16) -> u8 {
        match port {
            0x0200 => self.fdc.read_status(),
            0x0202 => self.fdc.read_track(),
            0x0204 => self.fdc.read_sector(),
            0x0206 => self.fdc.read_data(),
            0x0208 => {
                let drv = self.fdc.selected_drive().unwrap_or(0);
                let mut st = 0u8;
                if self.fdc.intrq() {
                    st |= 0x01; // FDD_INT
                }
                if self.fdc.is_disk_mounted(drv) {
                    st |= 0x02; // FD_RDY
                }
                if self.fdc.is_motor_on() {
                    st |= 0x04; // FREADY / MOTOR
                }
                if (self.fdd_mode_reg & 0x01) != 0 {
                    st |= 0x08; // HISPD (2HD)
                }
                if self.fdc.drives().get(drv).is_some_and(|d| d.disk_changed()) {
                    st |= 0x80; // DCHG
                }
                st
            }
            0x020C => self.fdd_drive_sel,
            0x020E => self.fdd_mode_reg,
            _ => 0xFF,
        }
    }

    /// Writes authentic Fujitsu FM Towns MB8877A FDC ports (`$0200..=$020E`):
    /// - `$0200`: MB8877A Command Register
    /// - `$0202`: MB8877A Track Register
    /// - `$0204`: MB8877A Sector Register
    /// - `$0206`: MB8877A Data Register
    /// - `$0208`: Drive Control (`bit 0=IRQEN, 1=DDEN, 2=SIDE, 4=MOTOR, 5=CLKSEL`)
    /// - `$020C`: Drive Select (`bit 0=FDD0, bit 1=FDD1`)
    /// - `$020E`: Mode / Speed Register
    pub fn write_fdd_io(&mut self, port: u16, val: u8) {
        match port {
            0x0200 => self.fdc.write_command(val),
            0x0202 => self.fdc.write_track(val),
            0x0204 => self.fdc.write_sector(val),
            0x0206 => self.fdc.write_data(val),
            0x0208 => {
                self.fdd_drive_ctrl = val;
                self.fdc.set_side((val >> 2) & 1);
                self.fdc.set_motor((val & 0x10) != 0);
            }
            0x020C => {
                self.fdd_drive_sel = val;
                let selected = if (val & 0x01) != 0 {
                    Some(0)
                } else if (val & 0x02) != 0 {
                    Some(1)
                } else {
                    None
                };
                self.fdc.set_drive_select(selected);
            }
            0x020E => self.fdd_mode_reg = val,
            _ => {}
        }
    }

    /// Direct HLE floppy sector read (`1`-based sector `rec`) from the shared live `Wd2793` storage.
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
        let geom = self.fdc.disk_geometry(drive).unwrap_or(GEOM_FMTOWNS_1230K);
        let sec_len = usize::from(geom.sector_size);
        out.resize(sec_len, 0);
        self.fdc
            .read_drive_chs(drive, cyl, head, rec, out)
            .map_err(|e| {
                CoreError::InvalidMedia(format!(
                    "FDD{drive} read C={cyl} H={head} R={rec} failed: {e}"
                ))
            })?;
        Ok(())
    }

    /// Direct HLE floppy sector write (`1`-based sector `rec`) into the shared live `Wd2793` storage.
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
        let geom = self.fdc.disk_geometry(drive).unwrap_or(GEOM_FMTOWNS_1230K);
        let sec_len = usize::from(geom.sector_size);
        let mut padded = vec![0u8; sec_len];
        let copy = data.len().min(sec_len);
        padded[..copy].copy_from_slice(&data[..copy]);
        self.fdc
            .write_drive_chs(drive, cyl, head, rec, &padded)
            .map_err(|e| {
                CoreError::InvalidMedia(format!(
                    "FDD{drive} write C={cyl} H={head} R={rec} failed: {e}"
                ))
            })?;
        Ok(())
    }

    /// Exports live floppy image bytes for FDD0 (`0`) or FDD1 (`1`), reflecting BOTH hardware
    /// MB8877A DMA/PIO writes and HLE `INT 93h`/`INT 13h` writes (`WH-03a/b`, `FMT-07`).
    pub fn export_fdd_bytes(&mut self, drive: usize) -> Vec<u8> {
        if drive >= 2 || !self.fdc.is_disk_mounted(drive) {
            return Vec::new();
        }
        let Some(live_raw) = self.fdc.export_drive_image(drive) else {
            return Vec::new();
        };
        match &mut self.fdd_container[drive] {
            FddContainer::Raw => live_raw,
            FddContainer::Fdi { header } => {
                let mut out = Vec::with_capacity(header.len() + live_raw.len());
                out.extend_from_slice(header);
                out.extend_from_slice(&live_raw);
                out
            }
            FddContainer::D88 { template, geom } => {
                let sec_size = usize::from(geom.sector_size);
                let n_code = match geom.sector_size {
                    128 => 0u8,
                    256 => 1,
                    512 => 2,
                    1024 => 3,
                    _ => 2,
                };
                for cyl in 0..geom.tracks {
                    for head in 0..geom.sides {
                        let trk_idx =
                            usize::from(cyl) * usize::from(geom.sides) + usize::from(head);
                        let mut any_nonzero = false;
                        for rec in 1..=geom.sectors_per_track {
                            if let Some(off) = geom.chs_to_offset(cyl, head, rec) {
                                let off = off as usize;
                                if off + sec_size <= live_raw.len()
                                    && live_raw[off..off + sec_size].iter().any(|&b| b != 0)
                                {
                                    any_nonzero = true;
                                    break;
                                }
                            }
                        }
                        if any_nonzero
                            && template
                                .find_sector(trk_idx, cyl, head, 1, n_code)
                                .is_none()
                        {
                            let ids: Vec<(u8, u8, u8, u8)> = (1..=geom.sectors_per_track)
                                .map(|r| (cyl, head, r, n_code))
                                .collect();
                            let _ = template.format_track_from_ids(
                                trk_idx,
                                &ids,
                                D88_DENSITY_MFM,
                                0x00,
                            );
                        }
                        for rec in 1..=geom.sectors_per_track {
                            if let Some(off) = geom.chs_to_offset(cyl, head, rec) {
                                let off = off as usize;
                                if off + sec_size <= live_raw.len()
                                    && template
                                        .find_sector(trk_idx, cyl, head, rec, n_code)
                                        .is_some()
                                {
                                    let _ = template.write_sector_data(
                                        trk_idx,
                                        cyl,
                                        head,
                                        rec,
                                        n_code,
                                        &live_raw[off..off + sec_size],
                                        false,
                                    );
                                }
                            }
                        }
                    }
                }
                template.to_bytes()
            }
            FddContainer::None => Vec::new(),
        }
    }

    pub fn is_slot_dirty(&self, slot_id: u8) -> bool {
        match slot_id {
            media_slots::FDD0 => self.fdc.drive_dirty(0),
            media_slots::FDD1 => self.fdc.drive_dirty(1),
            media_slots::HDD0 => self.scsi.is_dirty(),
            _ => false,
        }
    }

    pub fn any_dirty(&self) -> bool {
        self.fdc.is_dirty() || self.scsi.is_dirty()
    }

    pub fn flush_all(&mut self) -> Result<(), CoreError> {
        self.fdc
            .flush_drive(0)
            .map_err(|e| CoreError::InvalidState(format!("FDD0 flush failed: {e}")))?;
        self.fdc
            .flush_drive(1)
            .map_err(|e| CoreError::InvalidState(format!("FDD1 flush failed: {e}")))?;
        self.fdc.clear_drive_dirty(0);
        self.fdc.clear_drive_dirty(1);
        self.scsi.flush()?;
        Ok(())
    }

    pub fn save_state(&self) -> FmTownsStorageState {
        FmTownsStorageState {
            cdc: self.cdc.save_state(),
            fdc: self.fdc.save_snapshot(),
            fdd_drive_ctrl: self.fdd_drive_ctrl,
            fdd_drive_sel: self.fdd_drive_sel,
            fdd_mode_reg: self.fdd_mode_reg,
            fdc_irq_prev: self.fdc_irq_prev,
            fdc_dma_word_phase: self.fdc_dma_word_phase,
            scsi: self.scsi.save_state(),
        }
    }

    pub fn load_state(&mut self, st: &FmTownsStorageState) -> Result<(), CoreError> {
        self.cdc.load_state(&st.cdc);
        self.fdc
            .load_snapshot(&st.fdc)
            .map_err(|e| CoreError::InvalidState(format!("FDC savestate load failed: {e}")))?;
        self.fdd_drive_ctrl = st.fdd_drive_ctrl;
        self.fdd_drive_sel = st.fdd_drive_sel;
        self.fdd_mode_reg = st.fdd_mode_reg;
        self.fdc_irq_prev = st.fdc_irq_prev;
        self.fdc_dma_word_phase = st.fdc_dma_word_phase;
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

        // 3. SCSI raw `.hd0` mount + authentic `$0C30`/`$0C32` INQUIRY & READ CAPACITY(10)
        let hd0 = vec![0u8; 64 * 512];
        st.scsi
            .mount_hdd(Box::new(MemoryBlockStorage::new_read_only(hd0)))
            .unwrap();
        // Select target 0 via `$0C30 = 0x81` (initiator 7 | target 0) + `$0C32 = 0x04` (SEL)
        st.scsi.write_io(0x0C30, 0x81);
        st.scsi.write_io(0x0C32, 0x04); // SEL -> Command phase (0x98 = REQ|CD|BUSY)
        assert_eq!(st.scsi.read_io(0x0C32) & 0xF8, 0x98);
        st.scsi.write_io(0x0C32, 0x00); // Release SEL
        for b in [0x12u8, 0, 0, 0, 36, 0] {
            st.scsi.write_io(0x0C30, b);
        }
        assert_eq!(st.scsi.read_io(0x0C32) & 0xF8, 0xC8); // DataIn (REQ|IO|BUSY)
        let mut inq = [0u8; 36];
        for slot in &mut inq {
            *slot = st.scsi.read_io(0x0C30);
        }
        assert_eq!(&inq[8..16], b"WASMULAT");
        assert_eq!(st.scsi.read_io(0x0C32) & 0xF8, 0xD8); // Status (REQ|IO|CD|BUSY)
        assert_eq!(st.scsi.read_io(0x0C30), 0x00); // Status
        assert_eq!(st.scsi.read_io(0x0C32) & 0xF8, 0xF8); // MessageIn (REQ|IO|MSG|CD|BUSY)
        assert_eq!(st.scsi.read_io(0x0C30), 0x00); // MsgIn
        assert_eq!(st.scsi.read_io(0x0C32) & 0xF8, 0x00); // BusFree

        // READ CAPACITY(10)
        st.scsi.write_io(0x0C30, 0x81);
        st.scsi.write_io(0x0C32, 0x04);
        st.scsi.write_io(0x0C32, 0x00);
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
